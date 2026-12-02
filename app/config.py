import random
from pathlib import Path

import yaml

BASE_DIR = Path(__file__).resolve().parent.parent


def load_config():
    with open(BASE_DIR / "config.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


settings = load_config()

# Fixed seed so results are the same every run
random.seed(settings["seed"])