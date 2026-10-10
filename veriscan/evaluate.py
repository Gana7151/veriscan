import contextlib
import hashlib
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, roc_curve
from tqdm.auto import tqdm

from .data import make_loader
from .preprocess import FaceCropper, sample_frames, to_model_tensors

VARIANTS = ("semantic", "texture", "cooc", "avg3", "hybrid")


def autocast_ctx(cfg: dict, device):
    if device.type == "cuda" and cfg.get("amp_dtype"):
        return torch.autocast("cuda", dtype=getattr(torch, cfg["amp_dtype"]))
    return contextlib.nullcontext()


@torch.no_grad()
def predict(model, loader, cfg: dict, desc: str = "predict") -> dict:
    device = next(model.parameters()).device
    model.eval()
    ys, logits, branch, weights = [], [], [], []
    for batch in tqdm(loader, desc=desc, leave=False):
        if batch is None:
            continue
        img, cooc, y = batch
        with autocast_ctx(cfg, device):
            lg, w, bl = model(img.to(device, non_blocking=True), cooc.to(device, non_blocking=True))
        ys.append(y.numpy())
        logits.append(lg.float().cpu().numpy())
        branch.append(torch.softmax(bl.float(), dim=-1)[..., 1].cpu().numpy())
        weights.append(w.float().cpu().numpy())
    return {"y": np.concatenate(ys), "logits": np.concatenate(logits),
            "branch_p": np.concatenate(branch), "weights": np.concatenate(weights)}


def safe_auc(y, p) -> float:
    return float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else 0.5


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    lg = torch.tensor(logits, dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.long)
    log_t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=100)

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(lg / log_t.exp(), yt)
        loss.backward()
        return loss

    opt.step(closure)
    return float(log_t.exp().item())


def calibrated_p(logits: np.ndarray, temperature: float) -> np.ndarray:
    return torch.softmax(torch.tensor(logits, dtype=torch.float32) / temperature, dim=-1)[:, 1].numpy()


def choose_threshold(y, p, fpr_target: float) -> float:
    fpr, tpr, thr = roc_curve(y, p)
    ok = np.where(fpr <= fpr_target)[0]
    t = thr[ok[-1]] if len(ok) else 1.0
    return float(t) if np.isfinite(t) else 1.0


def choose_threshold_clamped(y, p, fpr_target: float, min_floor: float = 0.50) -> float:
    """
    Like choose_threshold() but clamps result to [min_floor, 1.0].
    Prevents float-underflow thresholds (e.g. 6e-31) that cause mass false positives
    on real-world compressed video.
    """
    fpr, tpr, thr = roc_curve(y, p)
    ok = np.where(fpr <= fpr_target)[0]
    t = thr[ok[-1]] if len(ok) else min_floor
    return float(max(min_floor, t if np.isfinite(t) else min_floor))


def confusion_metrics(y, p, thr: float) -> dict:
    pred = np.asarray(p) >= thr
    y = np.asarray(y).astype(bool)
    tp, fn = int((pred & y).sum()), int((~pred & y).sum())
    fp, tn = int((pred & ~y).sum()), int((~pred & ~y).sum())
    tpr = tp / max(tp + fn, 1)
    tnr = tn / max(tn + fp, 1)
    return {"acc": (tp + tn) / max(len(y), 1), "bal_acc": (tpr + tnr) / 2, "tpr": tpr, "fpr": 1 - tnr,
            "tnr": tnr, "fnr": 1 - tpr}


def auc_with_ci(y, p, n_boot: int, seed: int = 42):
    y, p = np.asarray(y), np.asarray(p)
    auc = safe_auc(y, p)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) > 1:
            vals.append(roc_auc_score(y[idx], p[idx]))
    lo, hi = (np.percentile(vals, [2.5, 97.5]) if vals else (auc, auc))
    return auc, float(lo), float(hi)


def _variant_scores(branch_p: np.ndarray, hybrid_p: np.ndarray) -> dict:
    return {"semantic": branch_p[:, 0], "texture": branch_p[:, 1], "cooc": branch_p[:, 2],
            "avg3": branch_p.mean(axis=1), "hybrid": hybrid_p}


def image_scores(model, df: pd.DataFrame, cfg: dict, temperature: float) -> dict:
    loader = make_loader(df, cfg, train=False, batch_size=cfg["batch_size_eval"], shuffle=False)
    out = predict(model, loader, cfg, desc="images")
    if len(out["y"]) != len(df):
        raise RuntimeError(f"{len(df) - len(out['y'])} images dropped during loading; fix data before evaluating")
    return {"y": out["y"], "scores": _variant_scores(out["branch_p"], calibrated_p(out["logits"], temperature)),
            "meta": df.reset_index(drop=True)}


def video_cache_path(cfg: dict, path: str) -> Path:
    key = hashlib.sha1(f"{path}|{cfg['margin_frac']}|{cfg['video_frames']}|{cfg['image_size']}".encode()).hexdigest()[:16]
    return Path(cfg["cache_dir"]) / "video_crops" / f"{key}.npz"


def build_video_cache(df: pd.DataFrame, cfg: dict, device: str = "cpu") -> pd.DataFrame:
    cropper = FaceCropper(cfg["image_size"], cfg["margin_frac"], device=device)
    (Path(cfg["cache_dir"]) / "video_crops").mkdir(parents=True, exist_ok=True)
    stats = []
    for path in tqdm(df.path.tolist(), desc="video crops"):
        cp = video_cache_path(cfg, path)
        if cp.exists():
            continue
        faces, idxs, stamps, requested = [], [], [], 0
        try:
            frames = sample_frames(path, cfg["video_frames"])
            requested = cfg["video_frames"]
            for idx, ts, bgr in frames:
                out = cropper.process(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), "detect")
                if out is not None:
                    faces.append(out["face"])
                    idxs.append(idx)
                    stamps.append(ts)
        except Exception as exc:
            stats.append((path, f"error: {exc}"))
        np.savez_compressed(cp, faces=np.array(faces, dtype=np.uint8).reshape(-1, cfg["image_size"], cfg["image_size"], 3),
                            idx=np.array(idxs), ts=np.array(stamps), requested=requested)
    return pd.DataFrame(stats, columns=["path", "problem"])


@torch.no_grad()
def video_scores(model, df: pd.DataFrame, cfg: dict, temperature: float) -> dict:
    device = next(model.parameters()).device
    model.eval()
    rows, excluded = [], 0
    for path, label, subtype in zip(df.path, df.label, df.subtype):
        cp = video_cache_path(cfg, path)
        if not cp.exists():
            excluded += 1
            continue
        z = np.load(cp)
        faces = z["faces"]
        if len(faces) == 0:
            excluded += 1
            continue
        tens = [to_model_tensors(f) for f in faces]
        img = torch.stack([t[0] for t in tens]).to(device)
        cooc = torch.stack([t[1] for t in tens]).to(device)
        with autocast_ctx(cfg, device):
            lg, _, bl = model(img, cooc)
        hyb = calibrated_p(lg.float().cpu().numpy(), temperature)
        bp = torch.softmax(bl.float(), dim=-1)[..., 1].cpu().numpy()
        per_frame = _variant_scores(bp, hyb)
        row = {"path": path, "label": int(label), "subtype": subtype, "n_frames": len(faces),
               "std": float(hyb.std())}
        for name, arr in per_frame.items():
            row[name] = float(arr.mean())
        row["hybrid_top3"] = float(np.sort(hyb)[::-1][:3].mean())
        row["hybrid_max"] = float(hyb.max())
        row["hybrid_p75"] = float(np.percentile(hyb, 75))
        rows.append(row)
    res = pd.DataFrame(rows)
    return {"y": res.label.to_numpy(), "scores": {v: res[v].to_numpy() for v in VARIANTS},
            "sensitivity": {"hybrid_top3": res.hybrid_top3.to_numpy(), "hybrid_max": res.hybrid_max.to_numpy(),
                            "hybrid_p75": res.hybrid_p75.to_numpy()},
            "meta": res, "excluded": excluded}


def collect_scores(model, manifest: pd.DataFrame, cfg: dict, temperature: float, datasets=None) -> dict:
    datasets = datasets or ("140k_test", "rffd", "ffpp", "celebdf")
    out = {}
    for name in datasets:
        if name == "140k_test":
            out[name] = image_scores(model, manifest[(manifest.dataset == "140k") & (manifest.split == "test")], cfg, temperature)
        elif name == "rffd":
            out[name] = image_scores(model, manifest[(manifest.dataset == "rffd") & (manifest.split == "test")], cfg, temperature)
        else:
            out[name] = video_scores(model, manifest[(manifest.dataset == name) & (manifest.split == "test")], cfg, temperature)
    return out


def auc_table(results: dict, n_boot: int) -> pd.DataFrame:
    rows = []
    for ds, r in results.items():
        for variant in VARIANTS:
            auc, lo, hi = auc_with_ci(r["y"], r["scores"][variant], n_boot)
            rows.append({"dataset": ds, "variant": variant, "auc": auc, "ci_lo": lo, "ci_hi": hi, "n": len(r["y"])})
    return pd.DataFrame(rows)


def per_type_table(r: dict, n_boot: int, variant: str = "hybrid") -> pd.DataFrame:
    meta, y, p = r["meta"], r["y"], r["scores"][variant]
    real = np.where(y == 0)[0]
    rows = []
    for st in sorted(meta.subtype[y == 1].unique()):
        fake = np.where((y == 1) & (meta.subtype.to_numpy() == st))[0]
        idx = np.concatenate([real, fake])
        auc, lo, hi = auc_with_ci(y[idx], p[idx], n_boot)
        rows.append({"subtype": st, "n_fake": len(fake), "n_real": len(real), "auc": auc, "ci_lo": lo, "ci_hi": hi})
    return pd.DataFrame(rows)


def threshold_table(results: dict, thr: float) -> pd.DataFrame:
    rows = []
    for ds, r in results.items():
        m = confusion_metrics(r["y"], r["scores"]["hybrid"], thr)
        m.update({"dataset": ds, "n": len(r["y"]), "n_real": int((r["y"] == 0).sum()), "n_fake": int((r["y"] == 1).sum())})
        rows.append(m)
    cols = ["dataset", "n", "n_real", "n_fake", "acc", "bal_acc", "tpr", "fpr", "tnr", "fnr"]
    return pd.DataFrame(rows)[cols]

