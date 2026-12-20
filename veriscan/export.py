import hashlib
import json
from datetime import date
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

from .config import tagged

INPUT_NAMES = ["image"]
OUTPUT_NAMES = ["logits", "attention_weights", "branch_logits"]


def export_onnx(model, sample_batch, cfg: dict) -> Path:
    out_path = Path(cfg["artifacts_dir"]) / tagged(cfg, cfg["onnx_name"])
    device = next(model.parameters()).device
    model.eval().cpu()
    img = sample_batch[0][:8].cpu().float()
    torch.onnx.export(model, (img[:1],), str(out_path), opset_version=17, dynamo=False,
                      input_names=INPUT_NAMES, output_names=OUTPUT_NAMES,
                      dynamic_axes={n: {0: "batch"} for n in INPUT_NAMES + OUTPUT_NAMES})
    onnx.checker.check_model(onnx.load(str(out_path)))
    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    with torch.no_grad():
        ref = [t.numpy() for t in model(img)]
    got = sess.run(None, {"image": img.numpy()})
    report = {}
    for name, a, b in zip(OUTPUT_NAMES, ref, got):
        report[name] = float(np.abs(a - b).max())
        if report[name] >= 1e-3:
            raise AssertionError(f"ONNX parity failed for {name}: max abs diff {report[name]:.2e}")
    n = img.shape[0]
    assert got[0].shape == (n, 2) and got[1].shape == (n, 3) and got[2].shape == (n, 3, 2)
    assert np.allclose(got[1].sum(axis=1), 1.0, atol=1e-5)
    single = sess.run(None, {"image": img[:1].numpy()})
    assert single[0].shape == (1, 2)
    model.to(device)
    (Path(cfg["artifacts_dir"]) / tagged(cfg, "onnx_parity.json")).write_text(json.dumps(report, indent=2))
    return out_path


def save_final_checkpoint(model, cfg: dict) -> Path:
    path = Path(cfg["checkpoints_dir"]) / tagged(cfg, "veriscan_final.pt")
    torch.save({"model": model.state_dict(), "use_gate": model.fusion.use_gate,
                "config": {k: str(v) if isinstance(v, Path) else v for k, v in cfg.items()}}, path)
    return path


def write_meta(cfg: dict, onnx_path: Path, temperature: float, threshold: float, headline_metrics: dict) -> dict:
    sha = hashlib.sha256(Path(onnx_path).read_bytes()).hexdigest()
    meta = {"model_version": f"veriscan-hybrid-{date.today().isoformat()}-{cfg['aug_profile']}{('_' + cfg['run_tag']) if cfg.get('run_tag') else ''}",
            "onnx_file": Path(onnx_path).name, "onnx_sha256": sha,
            "temperature": temperature, "threshold": threshold, "margin_frac": cfg["margin_frac"],
            "image_size": cfg["image_size"], "image_mean": [0.485, 0.456, 0.406], "image_std": [0.229, 0.224, 0.225],
            "cooc": {"type": "in_graph_srm_residual", "filters": 3, "clamp": [-3.0, 3.0]},
            "n_frames": cfg["video_frames"], "aug_profile": cfg["aug_profile"],
            "run_tag": cfg.get("run_tag", ""), "holdout_datasets": list(cfg.get("holdout_datasets", ())),
            "headline_metrics": headline_metrics}
    (Path(cfg["artifacts_dir"]) / tagged(cfg, "veriscan_meta.json")).write_text(json.dumps(meta, indent=2))
    return meta
