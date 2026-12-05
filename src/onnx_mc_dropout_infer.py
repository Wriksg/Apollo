import argparse
import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import rasterio

ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT / "data" / "processed"
DEFAULT_MODEL = ROOT / "models" / "siamese_unet_best.onnx"
DEFAULT_OUT = ROOT / "outputs" / "part9_onnx_mc"
PYTORCH_BASELINE_VAR = 0.012951


def load_normalized_stack(aoi: str, year: int) -> tuple[np.ndarray, dict, np.ndarray]:
    base = PROCESSED_DIR / aoi / str(year)
    bands = {}
    profile = None
    for name in ("mndwi.tif", "ndvi.tif", "s1_vv_clean.tif"):
        p = base / name
        assert p.exists(), f"Missing raster: {p}"
        with rasterio.open(p) as src:
            arr = src.read(1).astype(np.float32)
            nodata = src.nodata
            if profile is None:
                profile = src.profile.copy()
        if nodata is not None and not np.isnan(nodata):
            arr = np.where(np.isclose(arr, nodata), np.nan, arr)
        bands[name] = arr

    mndwi_norm = np.clip(bands["mndwi.tif"], -1.0, 1.0)
    ndvi_norm = np.clip(bands["ndvi.tif"], -1.0, 1.0)
    vv_norm = np.clip((bands["s1_vv_clean.tif"] + 15.0) / 15.0, -1.0, 1.0)

    valid = ~(np.isnan(mndwi_norm) | np.isnan(ndvi_norm) | np.isnan(vv_norm))
    stack = np.stack([mndwi_norm, ndvi_norm, vv_norm], axis=0).astype(np.float32)
    stack = np.nan_to_num(stack, nan=0.0, posinf=0.0, neginf=0.0)
    return stack, profile, valid


def build_session(onnx_path: Path) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    return ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])


def verify_step2_variance(sess: ort.InferenceSession, val_npz: Path, mc_passes: int = 10) -> dict:
    data = np.load(val_npz)
    X_val = data["X"].astype(np.float32)
    y_val = data["y"].astype(np.uint8)
    idx = int(np.argmax((y_val == 255).reshape(len(y_val), -1).sum(axis=1)))
    x_patch = X_val[idx : idx + 1]
    y_patch = y_val[idx]

    preds = []
    for _ in range(mc_passes):
        logits = sess.run(["logits"], {"input": x_patch})[0]
        probs = 1.0 / (1.0 + np.exp(-logits[0, 0]))
        preds.append(probs)

    stack = np.stack(preds, axis=0)
    var_map = stack.var(axis=0)
    std_map = stack.std(axis=0)
    ign_var = float(var_map[y_patch == 255].mean())
    ratio = ign_var / PYTORCH_BASELINE_VAR
    res = {
        "val_patch_idx": idx,
        "mc_passes": mc_passes,
        "all_mean_var": float(var_map.mean()),
        "all_max_var": float(var_map.max()),
        "ignore255_mean_var": ign_var,
        "valid_mean_var": float(var_map[y_patch != 255].mean()),
        "ignore255_mean_std": float(std_map[y_patch == 255].mean()),
        "ratio_vs_pytorch_baseline": ratio,
    }
    assert res["all_mean_var"] > 1e-5, f"ONNX MC-Dropout variance collapsed to {res['all_mean_var']}"
    return res


def tile_starts(length: int, patch: int, stride: int) -> list[int]:
    starts = list(range(0, length - patch + 1, stride))
    if starts[-1] != length - patch:
        starts.append(length - patch)
    return starts


def run_full_aoi_mc_inference(
    sess: ort.InferenceSession,
    x_full: np.ndarray,
    patch_size: int = 128,
    stride: int = 64,
    mc_passes: int = 10,
    tile_batch_size: int = 16,
) -> tuple[np.ndarray, np.ndarray, float, int]:
    _, h, w = x_full.shape
    ys = tile_starts(h, patch_size, stride)
    xs = tile_starts(w, patch_size, stride)
    coords = [(y0, x0) for y0 in ys for x0 in xs]
    n_tiles = len(coords)

    w1d = np.hanning(patch_size).astype(np.float32)
    w1d = np.clip(w1d, 0.05, None)
    win2d = np.outer(w1d, w1d).astype(np.float32)

    mean_accum = np.zeros((h, w), dtype=np.float64)
    var_accum = np.zeros((h, w), dtype=np.float64)
    weight_accum = np.zeros((h, w), dtype=np.float64)

    t0 = time.perf_counter()
    for b_start in range(0, n_tiles, tile_batch_size):
        batch_coords = coords[b_start : b_start + tile_batch_size]
        batch_x = np.stack(
            [x_full[:, y0 : y0 + patch_size, x0 : x0 + patch_size] for y0, x0 in batch_coords],
            axis=0,
        ).astype(np.float32)

        pass_probs = []
        for _ in range(mc_passes):
            logits = sess.run(["logits"], {"input": batch_x})[0]
            probs = 1.0 / (1.0 + np.exp(-logits[:, 0, :, :]))
            pass_probs.append(probs)

        mc_stack = np.stack(pass_probs, axis=0)
        tile_mean = mc_stack.mean(axis=0)
        tile_var = mc_stack.var(axis=0)

        for i, (y0, x0) in enumerate(batch_coords):
            mean_accum[y0 : y0 + patch_size, x0 : x0 + patch_size] += tile_mean[i] * win2d
            var_accum[y0 : y0 + patch_size, x0 : x0 + patch_size] += tile_var[i] * win2d
            weight_accum[y0 : y0 + patch_size, x0 : x0 + patch_size] += win2d

    elapsed_sec = time.perf_counter() - t0
    full_mean = (mean_accum / weight_accum).astype(np.float32)
    full_var = (var_accum / weight_accum).astype(np.float32)
    return full_mean, full_var, elapsed_sec, n_tiles


def save_geotiff(path: Path, arr: np.ndarray, profile: dict, dtype: str, nodata: float | int) -> None:
    prof = profile.copy()
    prof.update(count=1, dtype=dtype, nodata=nodata, compress="lzw")
    with rasterio.open(path, "w", **prof) as dst:
        dst.write(arr.astype(dtype), 1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Part 9: ONNX Runtime CPU MC-Dropout Inference")
    parser.add_argument("--onnx", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--aoi", type=str, default="primary_aoi")
    parser.add_argument("--t1", type=int, default=2020)
    parser.add_argument("--t2", type=int, default=2021)
    parser.add_argument("--stride", type=int, default=64)
    parser.add_argument("--mc-passes", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    assert args.onnx.exists(), f"ONNX model not found at {args.onnx}"
    args.out_dir.mkdir(parents=True, exist_ok=True)

    sess = build_session(args.onnx)
    print(f"[Part 9] Loaded ONNX model: {args.onnx} ({args.onnx.stat().st_size:,} bytes) | providers={sess.get_providers()}")

    val_npz = ROOT / "data" / "ml" / "val_patches.npz"
    if val_npz.exists():
        step2 = verify_step2_variance(sess, val_npz, mc_passes=args.mc_passes)
        print(f"[Part 9 Step 2] Local CPU ONNX N={args.mc_passes} variance check (val patch #{step2['val_patch_idx']}):")
        print(
            f"  all_mean_var={step2['all_mean_var']:.6f} | ignore255_mean_var={step2['ignore255_mean_var']:.6f} | "
            f"valid_mean_var={step2['valid_mean_var']:.6f} | ratio_vs_pytorch={step2['ratio_vs_pytorch_baseline']:.4f}x"
        )
        if step2["ratio_vs_pytorch_baseline"] < 0.1:
            print("  WARNING: possible partial dropout collapse in export (ratio < 0.1)!")

    s1, profile, v1 = load_normalized_stack(args.aoi, args.t1)
    s2, _, v2 = load_normalized_stack(args.aoi, args.t2)
    x_full = np.concatenate([s1, s2], axis=0)
    both_valid = v1 & v2

    full_mean, full_var, elapsed_sec, n_tiles = run_full_aoi_mc_inference(
        sess,
        x_full,
        patch_size=128,
        stride=args.stride,
        mc_passes=args.mc_passes,
        tile_batch_size=args.batch_size,
    )

    full_mean_masked = np.where(both_valid, full_mean, np.nan).astype(np.float32)
    full_var_masked = np.where(both_valid, full_var, np.nan).astype(np.float32)
    change_mask = np.where(both_valid, (full_mean >= 0.5).astype(np.uint8), np.uint8(255))

    stem = f"{args.aoi}_{args.t1}_{args.t2}"
    mean_tif = args.out_dir / f"{stem}_mc_prob_mean.tif"
    var_tif = args.out_dir / f"{stem}_mc_uncertainty_var.tif"
    mask_tif = args.out_dir / f"{stem}_mc_change_mask.tif"

    save_geotiff(mean_tif, full_mean_masked, profile, "float32", np.nan)
    save_geotiff(var_tif, full_var_masked, profile, "float32", np.nan)
    save_geotiff(mask_tif, change_mask, profile, "uint8", 255)

    meta = {
        "aoi": args.aoi,
        "t1": args.t1,
        "t2": args.t2,
        "raster_shape": list(both_valid.shape),
        "stride": args.stride,
        "n_tiles": n_tiles,
        "mc_passes": args.mc_passes,
        "total_forward_passes": n_tiles * args.mc_passes,
        "cpu_wall_clock_sec": round(elapsed_sec, 3),
        "erosion_pixels_pred": int((change_mask == 1).sum()),
        "mean_uncertainty_var": float(np.nanmean(full_var_masked)),
        "p95_uncertainty_var": float(np.nanpercentile(full_var_masked, 95)),
        "outputs": {
            "mean_prob_tif": {"path": str(mean_tif), "bytes": mean_tif.stat().st_size},
            "uncertainty_var_tif": {"path": str(var_tif), "bytes": var_tif.stat().st_size},
            "change_mask_tif": {"path": str(mask_tif), "bytes": mask_tif.stat().st_size},
        },
    }
    meta_path = args.out_dir / f"{stem}_inference_report.json"
    meta_path.write_text(json.dumps(meta, indent=2))

    print(f"\n=== PART 9 STEP 3 COMPLETE ({args.aoi} {args.t1}->{args.t2}, shape={both_valid.shape}) ===")
    print(f"Tiles={n_tiles} x {args.mc_passes} MC passes = {n_tiles * args.mc_passes} forward passes")
    print(f"Wall-clock CPU time : {elapsed_sec:.2f} s ({elapsed_sec / n_tiles * 1000:.1f} ms/tile for {args.mc_passes} passes)")
    print(f"Predicted erosion px: {meta['erosion_pixels_pred']:,} | mean_var={meta['mean_uncertainty_var']:.6f} | p95_var={meta['p95_uncertainty_var']:.6f}")
    for k, info in meta["outputs"].items():
        print(f"  {k:20s}: {info['path']} ({info['bytes']:,} bytes)")


if __name__ == "__main__":
    main()
