import hashlib
import json
import os
import random
from pathlib import Path

import numpy as np

DATASET_MARKER = Path("models") / "140k Real and Fake Faces"


def find_project_root(start=None) -> Path:
    start = Path(start or Path.cwd()).resolve()
    for p in [start, *start.parents]:
        if (p / DATASET_MARKER).is_dir():
            return p
    raise FileNotFoundError(
        f"Could not find '{DATASET_MARKER}' in {start} or any parent folder. "
        "Keep this notebook in <project>/notebooks/ with the datasets in <project>/models/."
    )


def set_seed(seed: int = 42) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_config(project_root=None, **overrides) -> dict:
    import torch

    root = Path(project_root) if project_root else find_project_root()
    cuda = torch.cuda.is_available()
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3 if cuda else 0.0
    small = (not cuda) or vram_gb <= 6.5
    cfg = {
        "project_root": root,
        "models_dir": root / "models",
        "package_dir": root / "veriscan",
        "checkpoints_dir": root / "checkpoints",
        "cache_dir": root / "cache",
        "artifacts_dir": root / "artifacts",
        "seed": 42,
        "image_size": 224,
        "margin_frac": None,
        "video_frames": 8,
        "cooc_bins": 32,
        "aug_profile": "clean",
        "ffpp_max_per_type": 200,
        "include_dfd": False,
        "dropout": 0.30,
        "use_gate": True,
        "aux_loss_weight": 0.3,
        "amp_dtype": "bfloat16" if cuda else None,
        "num_workers": max(2, min(6, (os.cpu_count() or 4) // 2)),
        "grad_clip": 5.0,
        "weight_decay": 1e-4,
        "batch_size_stage1": 16 if small else 32,
        "batch_size_stage2": 32 if small else 64,
        "batch_size_stage3": 16 if small else 32,
        "batch_size_eval": 64,
        "epochs_stage1": 20,
        "epochs_stage2": 20,
        "epochs_stage3": 20,
        "early_stopping": False,
        "lr_stage1": 1e-4,
        "lr_stage2": 5e-4,
        "lr_stage3_backbone": 1e-5,
        "lr_stage3_other": 5e-5,
        "patience_stage1": 2,
        "patience_stage2": 3,
        "patience_stage3": 5,
        "probe_steps": 200,
        "fpr_target": 0.044,
        "min_operational_threshold": 0.50,
        "bootstrap_n": 1000,
        "onnx_name": "veriscan_hybrid.onnx",
        "run_tag": "",
        "data_tag": "multi_v2",
        "holdout_datasets": (),
        "video_train_frames": 3,
        "video_train_frames_real": 6,
        "rffd_oversample": 1,
        "gate_balance": 1.0,
        "gate_min_weight": 0.15,
        "branch_drop_p": 0.25,
        "branch_drop_p_stage3": 0.10,
    }
    cfg.update(overrides)
    for key in ("checkpoints_dir", "cache_dir", "artifacts_dir"):
        Path(cfg[key]).mkdir(parents=True, exist_ok=True)
    return cfg


def run_suffix(cfg: dict) -> str:
    tag = cfg.get("run_tag", "")
    return f"_{tag}" if tag else ""


def tagged(cfg: dict, name: str) -> str:
    suf = run_suffix(cfg)
    if not suf:
        return name
    p = Path(name)
    return f"{p.stem}{suf}{p.suffix}" if p.suffix else f"{name}{suf}"


def cfg_hash(cfg: dict, keys) -> str:
    payload = json.dumps({k: cfg.get(k) for k in keys}, sort_keys=True, default=str)
    return hashlib.sha1(payload.encode()).hexdigest()[:10]
