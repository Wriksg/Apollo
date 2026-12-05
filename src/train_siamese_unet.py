import argparse
import json
import os
import random
import time
from pathlib import Path

os.environ["PYTHONHASHSEED"] = "42"
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

try:
    import segmentation_models_pytorch as smp
except ImportError as exc:
    raise ImportError(
        "segmentation_models_pytorch is required. Install with: pip install segmentation-models-pytorch"
    ) from exc


SEED = 42
IGNORE_INDEX = 255
ALLOWED_YEARS = [2019, 2020, 2021, 2022, 2023]


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class ChangeDetectionPatchDataset(Dataset):
    """
    Loads pre-built 6-channel (t1_MNDWI, t1_NDVI, t1_SAR_VV, t2_MNDWI, t2_NDVI, t2_SAR_VV)
    128x128 tensors and uint8 masks {0: stable, 1: erosion, 255: ignore}.
    Applies synchronized D4 dihedral flips/rotations during training.
    """

    def __init__(self, npz_path: Path, augment: bool = False):
        data = np.load(npz_path)
        self.X = data["X"].astype(np.float32)  # (N, 6, 128, 128)
        self.y = data["y"].astype(np.uint8)    # (N, 128, 128)
        assert self.X.ndim == 4 and self.X.shape[1] == 6, f"Unexpected X shape: {self.X.shape}"
        assert self.y.ndim == 3 and self.y.shape[0] == self.X.shape[0], f"Unexpected y shape: {self.y.shape}"
        self.augment = augment

    def __len__(self) -> int:
        return int(self.X.shape[0])

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.X[idx]
        y = self.y[idx]
        if self.augment:
            k = random.randint(0, 3)
            if k > 0:
                x = np.rot90(x, k=k, axes=(1, 2))
                y = np.rot90(y, k=k, axes=(0, 1))
            if random.random() < 0.5:
                x = np.flip(x, axis=2)
                y = np.flip(y, axis=1)
            if random.random() < 0.5:
                x = np.flip(x, axis=1)
                y = np.flip(y, axis=0)
            x = np.ascontiguousarray(x)
            y = np.ascontiguousarray(y)
        return torch.from_numpy(x), torch.from_numpy(y.astype(np.int64))


class SiameseSkipFusion(nn.Module):
    """Fuses [f_t1, f_t2, |f_t2 - f_t1|] back to encoder channel width C via 1x1 conv."""

    def __init__(self, channels: int):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(channels * 3, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, f1: torch.Tensor, f2: torch.Tensor) -> torch.Tensor:
        return self.proj(torch.cat([f1, f2, torch.abs(f2 - f1)], dim=1))


class SiameseResNet18UNet(nn.Module):
    """
    Siamese U-Net with shared ImageNet-pretrained ResNet18 encoder (in_channels=3 per temporal tower),
    multi-scale difference skip fusion, and explicit Dropout2d(p=0.2) in every decoder block
    for Monte Carlo Dropout uncertainty estimation in Part 9.
    """

    def __init__(self, encoder_name: str = "resnet18", encoder_weights: str | None = "imagenet", dropout_p: float = 0.2):
        super().__init__()
        self.encoder_name = encoder_name
        self.dropout_p = dropout_p

        base_unet = smp.Unet(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            in_channels=3,
            classes=1,
        )
        self.encoder = base_unet.encoder
        self.decoder = base_unet.decoder
        self.segmentation_head = base_unet.segmentation_head

        enc_channels = list(self.encoder.out_channels)
        # Skip index 0 is raw input (3 ch); fuse stages 1..5
        self.fusers = nn.ModuleList(
            [nn.Identity()] + [SiameseSkipFusion(ch) for ch in enc_channels[1:]]
        )

        # Inject Dropout2d(p=dropout_p) after every decoder block
        self.decoder_dropouts = nn.ModuleList(
            [nn.Dropout2d(p=dropout_p) for _ in range(len(self.decoder.blocks))]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = x[:, :3, :, :]   # [t1_MNDWI, t1_NDVI, t1_SAR_VV]
        x2 = x[:, 3:6, :, :]  # [t2_MNDWI, t2_NDVI, t2_SAR_VV]

        feats1 = self.encoder(x1)
        feats2 = self.encoder(x2)

        fused_feats = [feats2[0] - feats1[0]]
        for idx in range(1, len(feats1)):
            fused_feats.append(self.fusers[idx](feats1[idx], feats2[idx]))

        # Run SMP UnetDecoder blocks explicitly with Dropout2d(p=0.2) after each block
        head_feat = fused_feats[0]
        skips = fused_feats[1:][::-1]
        x_dec = skips[0]
        for i, decoder_block in enumerate(self.decoder.blocks):
            skip = skips[i + 1] if (i + 1) < len(skips) else None
            x_dec = decoder_block(x_dec, skip)
            x_dec = self.decoder_dropouts[i](x_dec)

        logits = self.segmentation_head(x_dec)
        return logits


class MaskedFocalDiceLoss(nn.Module):
    """
    0.5 * Masked Binary Focal Loss (alpha=0.75, gamma=2.0) + 0.5 * Masked Soft Dice Loss.
    Strictly excludes ignore_index=255 pixels from all loss terms.
    """

    def __init__(self, alpha: float = 0.75, gamma: float = 2.0, smooth: float = 1.0, ignore_index: int = IGNORE_INDEX):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.smooth = smooth
        self.ignore_index = ignore_index

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        logits_flat = logits.squeeze(1).reshape(-1)
        targets_flat = targets.reshape(-1)

        valid = targets_flat != self.ignore_index
        if not torch.any(valid):
            return logits_flat.sum() * 0.0

        valid_logits = logits_flat[valid]
        valid_targets = targets_flat[valid].float()

        # Focal loss on valid pixels
        bce = F.binary_cross_entropy_with_logits(valid_logits, valid_targets, reduction="none")
        probs = torch.sigmoid(valid_logits)
        pt = torch.where(valid_targets == 1.0, probs, 1.0 - probs)
        alpha_t = torch.where(valid_targets == 1.0, self.alpha, 1.0 - self.alpha)
        focal = (alpha_t * ((1.0 - pt) ** self.gamma) * bce).mean()

        # Soft Dice loss on valid pixels
        inter = (probs * valid_targets).sum()
        denom = probs.sum() + valid_targets.sum()
        dice = 1.0 - (2.0 * inter + self.smooth) / (denom + self.smooth)

        return 0.5 * focal + 0.5 * dice


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device, thresh: float = 0.5) -> dict:
    model.eval()
    total_loss = 0.0
    n_batches = 0
    tp = fp = fn = tn = 0

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        logits = model(x)
        loss = criterion(logits, y)
        total_loss += float(loss.item())
        n_batches += 1

        probs = torch.sigmoid(logits.squeeze(1))
        valid = y != IGNORE_INDEX
        preds = (probs >= thresh) & valid
        gt_pos = (y == 1) & valid
        gt_neg = (y == 0) & valid

        tp += int((preds & gt_pos).sum().item())
        fp += int((preds & gt_neg).sum().item())
        fn += int((~preds & gt_pos).sum().item())
        tn += int((~preds & gt_neg).sum().item())

    eps = 1e-7
    iou = tp / (tp + fp + fn + eps)
    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    f1 = (2.0 * precision * recall) / (precision + recall + eps)

    return {
        "loss": total_loss / max(n_batches, 1),
        "iou": float(iou),
        "f1": float(f1),
        "precision": float(precision),
        "recall": float(recall),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def verify_mc_dropout_active(model: nn.Module, device: torch.device) -> float:
    """Confirms Dropout2d(p=0.2) produces stochastic variance > 0 across repeated passes."""
    model.eval()
    for m in model.modules():
        if isinstance(m, nn.Dropout2d):
            m.train()
    dummy = torch.randn(2, 6, 128, 128, device=device)
    with torch.no_grad():
        preds = torch.stack([torch.sigmoid(model(dummy)) for _ in range(5)], dim=0)
    mean_std = float(preds.std(dim=0).mean().item())
    assert mean_std > 1e-5, f"MC Dropout check failed: output std={mean_std} (expected > 0)"
    return mean_std


def save_summary_figure(history: list[dict], model: nn.Module, val_ds: ChangeDetectionPatchDataset, device: torch.device, out_path: Path) -> None:
    epochs = [h["epoch"] for h in history]
    tr_loss = [h["train_loss"] for h in history]
    va_loss = [h["val_loss"] for h in history]
    va_iou = [h["val_iou"] for h in history]
    va_f1 = [h["val_f1"] for h in history]

    # Pick 4 highest-erosion validation patches for visual inspection
    pos_counts = [(int((val_ds.y[i] == 1).sum()), i) for i in range(len(val_ds))]
    top_indices = [idx for _, idx in sorted(pos_counts, reverse=True)[:4]]

    model.eval()
    fig = plt.figure(figsize=(15, 11))
    gs = fig.add_gridspec(3, 4, height_ratios=[1.1, 1.0, 1.0])

    ax_loss = fig.add_subplot(gs[0, :2])
    ax_loss.plot(epochs, tr_loss, label="Train Loss (Focal+Dice)", lw=2)
    ax_loss.plot(epochs, va_loss, label="Val Loss (Focal+Dice)", lw=2)
    ax_loss.set_title("Training vs Validation Masked Loss")
    ax_loss.set_xlabel("Epoch")
    ax_loss.grid(True, alpha=0.3)
    ax_loss.legend()

    ax_iou = fig.add_subplot(gs[0, 2:])
    ax_iou.plot(epochs, va_iou, label="Val Erosion IoU (y!=255)", lw=2, color="tab:green")
    ax_iou.plot(epochs, va_f1, label="Val Erosion F1 (y!=255)", lw=2, color="tab:orange", linestyle="--")
    ax_iou.set_title("Validation Segmentation Metrics (ignore=255 excluded)")
    ax_iou.set_xlabel("Epoch")
    ax_iou.set_ylim(0.0, 1.0)
    ax_iou.grid(True, alpha=0.3)
    ax_iou.legend()

    for col, idx in enumerate(top_indices):
        x_np = val_ds.X[idx]
        y_np = val_ds.y[idx]
        with torch.no_grad():
            prob = torch.sigmoid(model(torch.from_numpy(x_np[None]).to(device))).squeeze().cpu().numpy()

        ax_gt = fig.add_subplot(gs[1, col])
        vis = np.zeros((*y_np.shape, 3), dtype=np.float32)
        vis[y_np == 0] = [0.15, 0.20, 0.25]
        vis[y_np == 1] = [0.95, 0.20, 0.15]
        vis[y_np == 255] = [0.85, 0.85, 0.85]
        ax_gt.imshow(vis)
        ax_gt.set_title(f"Val #{idx} GT (red={int((y_np==1).sum())}px)", fontsize=9)
        ax_gt.axis("off")

        ax_pr = fig.add_subplot(gs[2, col])
        ax_pr.imshow(prob, cmap="magma", vmin=0.0, vmax=1.0)
        ax_pr.set_title(f"Val #{idx} Pred Prob (max={prob.max():.2f})", fontsize=9)
        ax_pr.axis("off")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    set_seed(SEED)

    parser = argparse.ArgumentParser(description="Part 8: Train Siamese ResNet18 U-Net for Riverbank Erosion")
    parser.add_argument("--data-dir", type=Path, default=Path("data/ml"))
    parser.add_argument("--out-dir", type=Path, default=Path("models"))
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--dry-run", action="store_true", help="Verify shapes, loss masking, and MC Dropout without training")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Part 8] Device: {device} | SEED={SEED} | encoder=resnet18 (ImageNet) | dropout={args.dropout}")

    model = SiameseResNet18UNet(encoder_name="resnet18", encoder_weights="imagenet", dropout_p=args.dropout).to(device)
    mc_std = verify_mc_dropout_active(model, device)
    print(f"[Part 8] MC-Dropout verification passed (stochastic pass std={mc_std:.5f} > 0)")

    criterion = MaskedFocalDiceLoss(alpha=0.75, gamma=2.0, ignore_index=IGNORE_INDEX)

    if args.dry_run:
        x_dummy = torch.randn(4, 6, 128, 128, device=device)
        y_dummy = torch.randint(0, 2, (4, 128, 128), device=device)
        y_dummy[:, :16, :] = IGNORE_INDEX
        out = model(x_dummy)
        loss = criterion(out, y_dummy)
        assert out.shape == (4, 1, 128, 128) and torch.isfinite(loss)
        print(f"[Part 8] Dry-run OK: output_shape={tuple(out.shape)}, masked_loss={float(loss.item()):.4f}")
        return

    manifest_path = args.data_dir / "dataset_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        yrs = manifest.get("years_verified_in_patches", [])
        assert max(yrs) <= 2023, f"Temporal leakage check failed: {yrs}"
        print(f"[Part 8] Verified dataset years <= 2023: {yrs}")

    train_ds = ChangeDetectionPatchDataset(args.data_dir / "train_patches.npz", augment=True)
    val_ds = ChangeDetectionPatchDataset(args.data_dir / "val_patches.npz", augment=False)
    print(f"[Part 8] Loaded train={len(train_ds)} patches, val={len(val_ds)} patches")

    g = torch.Generator()
    g.manual_seed(SEED)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=(device.type == "cuda"), generator=g)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=(device.type == "cuda"))

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt_path = args.out_dir / "siamese_unet_best.pt"
    history_path = args.out_dir / "training_history.json"
    figure_path = args.out_dir / "training_curves_and_val_preds.png"

    best_val_iou = -1.0
    best_metrics = {}
    history = []

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        running_loss = 0.0
        n_batches = 0

        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = model(x)
                loss = criterion(logits, y)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += float(loss.item())
            n_batches += 1

        scheduler.step()
        train_loss = running_loss / max(n_batches, 1)
        val_stats = evaluate(model, val_loader, criterion, device)
        dt_sec = time.time() - t0

        row = {
            "epoch": epoch,
            "lr": float(optimizer.param_groups[0]["lr"]),
            "train_loss": round(train_loss, 5),
            "val_loss": round(val_stats["loss"], 5),
            "val_iou": round(val_stats["iou"], 5),
            "val_f1": round(val_stats["f1"], 5),
            "val_precision": round(val_stats["precision"], 5),
            "val_recall": round(val_stats["recall"], 5),
            "epoch_sec": round(dt_sec, 2),
        }
        history.append(row)

        is_best = val_stats["iou"] > best_val_iou
        if is_best:
            best_val_iou = val_stats["iou"]
            best_metrics = row.copy()
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "architecture": {
                        "class": "SiameseResNet18UNet",
                        "encoder_name": "resnet18",
                        "encoder_weights": "imagenet",
                        "in_channels_total": 6,
                        "in_channels_per_tower": 3,
                        "channels": ["t1_MNDWI", "t1_NDVI", "t1_SAR_VV", "t2_MNDWI", "t2_NDVI", "t2_SAR_VV"],
                        "dropout_p": args.dropout,
                        "input_range": [-1.0, 1.0],
                        "sar_vv_norm": "(vv_db + 15.0) / 15.0",
                    },
                    "training_meta": {
                        "seed": SEED,
                        "trained_years": ALLOWED_YEARS,
                        "best_epoch": epoch,
                        "best_val_metrics": best_metrics,
                    },
                },
                best_ckpt_path,
            )

        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} ({dt_sec:.1f}s) | "
            f"train_loss={row['train_loss']:.4f} | val_loss={row['val_loss']:.4f} | "
            f"val_IoU={row['val_iou']:.4f} | val_F1={row['val_f1']:.4f} "
            f"(P={row['val_precision']:.3f}, R={row['val_recall']:.3f})"
            + ("  <-- BEST" if is_best else "")
        )

    # Load best checkpoint to plot final validation predictions
    ckpt = torch.load(best_ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    save_summary_figure(history, model, val_ds, device, figure_path)

    summary = {
        "seed": SEED,
        "device": str(device),
        "best_metrics": best_metrics,
        "history": history,
    }
    history_path.write_text(json.dumps(summary, indent=2))
    print("\n=== PART 8 TRAINING COMPLETE ===")
    print(f"Best checkpoint: {best_ckpt_path} (epoch {best_metrics['epoch']}, val_IoU={best_metrics['val_iou']:.4f}, val_F1={best_metrics['val_f1']:.4f})")
    print(f"Saved history:   {history_path}")
    print(f"Saved figure:    {figure_path}")


if __name__ == "__main__":
    main()
