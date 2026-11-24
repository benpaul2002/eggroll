import os
import subprocess
import sys

ENGINE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "llm_engine"))
sys.path.insert(0, ENGINE_DIR)

import model
from cache import Sequence


def engine_commit():
    return subprocess.check_output(["git", "-C", ENGINE_DIR, "describe", "--always", "--dirty"], text=True).strip()


def load(path=model.qwen0_5_snapshot_path, device="cuda"):
    config = model.load_config(path)
    weights = model.load_weights(path)
    cos, sin = model.build_sincos_table(config, device)
    return config, weights, cos, sin
