import copy
import json
import time

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from tqdm.auto import tqdm

from .config import cfg_hash, run_suffix, tagged
from .evaluate import autocast_ctx, predict, safe_auc

BASE_KEYS = ["aug_profile", "seed", "image_size", "amp_dtype", "weight_decay", "grad_clip", "margin_frac", "early_stopping",
             "data_tag", "holdout_datasets", "video_train_frames", "video_train_frames_real",
             "rffd_oversample", "gate_balance", "gate_min_weight", "branch_drop_p", "branch_drop_p_stage3", "run_tag"]


def _ckpt_paths(cfg, name):
    d, prof, suf = cfg["checkpoints_dir"], cfg["aug_profile"], run_suffix(cfg)
    return d / f"{name}_{prof}{suf}_last.pt", d / f"{name}_{prof}{suf}.pt"


def gate_balance_loss(w: torch.Tensor, cfg: dict) -> torch.Tensor:
    lam = float(cfg.get("gate_balance", 0.0))
    min_w = float(cfg.get("gate_min_weight", 0.15))
    if lam <= 0.0:
        return w.new_zeros(())
    return lam * F.relu(min_w - w.float().mean(dim=0)).sum()


def _snapshot(model, prefixes):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            if any(k.startswith(p) for p in prefixes)}


def run_stage(name, cfg, model, train_loader, params, opt, sched, sched_kind, step_fn, eval_fn,
              monitors, epochs, patience, train_mode_fn, hash_keys, force=False):
    device = next(model.parameters()).device
    last_p, final_p = _ckpt_paths(cfg, name)
    h = cfg_hash(cfg, BASE_KEYS + hash_keys)
    if final_p.exists() and not force:
        ck = torch.load(final_p, map_location=device, weights_only=False)
        if ck["hash"] == h:
            model.load_state_dict(ck["model"])
            print(f"[{name}] loaded finished checkpoint {final_p.name}")
            return ck["history"]
    state = {"epoch": 0, "best": {k: -1.0 for k in monitors}, "bad": {k: 0 for k in monitors},
             "snap": {}, "history": []}
    if last_p.exists() and not force:
        ck = torch.load(last_p, map_location=device, weights_only=False)
        if ck["hash"] == h:
            model.load_state_dict(ck["model"])
            opt.load_state_dict(ck["opt"])
            sched.load_state_dict(ck["sched"])
            state = ck["state"]
            print(f"[{name}] resuming after epoch {state['epoch']}")
    for ep in range(state["epoch"] + 1, epochs + 1):
        train_mode_fn(model)
        losses = []
        pbar = tqdm(train_loader, desc=f"{name} epoch {ep}/{epochs}")
        for batch in pbar:
            if batch is None:
                continue
            opt.zero_grad(set_to_none=True)
            loss = step_fn(batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, cfg["grad_clip"])
            opt.step()
            losses.append(loss.item())
            pbar.set_postfix(loss=f"{np.mean(losses[-50:]):.4f}")
        model.eval()
        scores = eval_fn()
        if sched_kind == "plateau":
            sched.step(scores[next(iter(monitors))])
        else:
            sched.step()
        for k, prefixes in monitors.items():
            if scores[k] > state["best"][k]:
                state["best"][k], state["bad"][k] = scores[k], 0
                state["snap"][k] = _snapshot(model, prefixes)
            else:
                state["bad"][k] += 1
        state["epoch"] = ep
        state["history"].append({"epoch": ep, "train_loss": float(np.mean(losses)), **{k: float(v) for k, v in scores.items()}})
        print(f"[{name}] epoch {ep}: " + " | ".join(f"{k}={v:.4f}" for k, v in scores.items()))
        torch.save({"hash": h, "model": model.state_dict(), "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "state": state}, last_p)
        if cfg["early_stopping"] and all(state["bad"][k] >= patience for k in monitors):
            print(f"[{name}] early stop at epoch {ep}")
            break
    restored = {}
    for snap in state["snap"].values():
        restored.update(snap)
    if restored:
        model.load_state_dict(restored, strict=False)
    torch.save({"hash": h, "model": model.state_dict(), "history": state["history"]}, final_p)
    return state["history"]


def _to_device(batch, device):
    return [t.to(device, non_blocking=True) for t in batch]


def stage1(model, loaders, cfg, force=False):
    device = next(model.parameters()).device
    for p in model.parameters():
        p.requires_grad = False
    groups = [model.semantic, model.texture, model.cooc, model.aux]
    params = [p for g in groups for p in g.parameters()]
    for p in params:
        p.requires_grad = True
    cfg.setdefault("lr_stage1_scratch", 5e-4)
    scratch = [p for g in (model.texture, model.cooc, model.aux) for p in g.parameters()]
    opt = optim.AdamW([
        {"params": list(model.semantic.parameters()), "lr": cfg["lr_stage1"]},
        {"params": scratch, "lr": cfg["lr_stage1_scratch"]},
    ], weight_decay=cfg["weight_decay"])
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs_stage1"])

    def step(batch):
        img, y = _to_device(batch, device)
        with autocast_ctx(cfg, device):
            fs, ft, fc = model.extract(img)
            bl = model.aux_logits(fs, ft, fc)
        return sum(F.cross_entropy(bl[:, k].float(), y) for k in range(3))

    def evaluate():
        out = predict(model, loaders["val_es"], cfg, desc="val_es")
        return {f"auc_{n}": safe_auc(out["y"], out["branch_p"][:, k]) for k, n in enumerate(("sem", "tex", "cooc"))}

    monitors = {"auc_sem": ["semantic.", "aux.0."], "auc_tex": ["texture.", "aux.1."], "auc_cooc": ["cooc.", "aux.2."]}
    return run_stage("stage1", cfg, model, loaders["train"], params, opt, sched, "cosine", step, evaluate, monitors,
                     cfg["epochs_stage1"], cfg["patience_stage1"], lambda m: m.train(),
                     ["lr_stage1", "lr_stage1_scratch", "epochs_stage1", "batch_size_stage1"], force)


def stage2(model, loaders, cfg, use_gate: bool = True, force=False):
    device = next(model.parameters()).device
    name = "stage2_gate" if use_gate else "stage2_nogate"
    for p in model.parameters():
        p.requires_grad = False
    params = list(model.fusion.parameters())
    for p in params:
        p.requires_grad = True
    model.fusion.use_gate = use_gate
    model.fusion.reset()
    opt = optim.AdamW(params, lr=cfg["lr_stage2"], weight_decay=cfg["weight_decay"])
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs_stage2"])
    drop_p = float(cfg.get("branch_drop_p", 0.25))

    def train_mode(m):
        m.eval()
        m.fusion.train()

    def step(batch):
        img, y = _to_device(batch, device)
        with torch.no_grad(), autocast_ctx(cfg, device):
            fs, ft, fc = model.extract(img)
        with autocast_ctx(cfg, device):
            logits, w = model.fusion(fs.float(), ft.float(), fc.float(), branch_drop_p=drop_p)
        loss = F.cross_entropy(logits.float(), y)
        if use_gate:
            loss = loss + gate_balance_loss(w, cfg)
        return loss

    def evaluate():
        out = predict(model, loaders["val_es"], cfg, desc="val_es")
        mw = out["weights"].mean(axis=0)
        return {
            "auc_fused": safe_auc(out["y"], torch.softmax(torch.tensor(out["logits"]), -1)[:, 1].numpy()),
            "gate_sem": float(mw[0]),
            "gate_tex": float(mw[1]),
            "gate_cooc": float(mw[2]),
        }

    return run_stage(name, cfg, model, loaders["val_fusion"], params, opt, sched, "cosine", step, evaluate,
                     {"auc_fused": ["fusion."]}, cfg["epochs_stage2"], cfg["patience_stage2"], train_mode,
                     ["lr_stage2", "epochs_stage2", "batch_size_stage2", "use_gate"], force)


def stage3(model, loaders, cfg, force=False):
    device = next(model.parameters()).device
    model.fusion.use_gate = cfg["use_gate"]
    for p in model.parameters():
        p.requires_grad = True
    backbone = list(model.semantic.parameters())
    ids = {id(p) for p in backbone}
    others = [p for p in model.parameters() if id(p) not in ids]
    opt = optim.AdamW([{"params": backbone, "lr": cfg["lr_stage3_backbone"]},
                       {"params": others, "lr": cfg["lr_stage3_other"]}], weight_decay=cfg["weight_decay"])
    sched = optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=3)
    lam = cfg["aux_loss_weight"]
    drop_p = float(cfg.get("branch_drop_p_stage3", 0.10))

    def step(batch):
        img, y = _to_device(batch, device)
        with autocast_ctx(cfg, device):
            fs, ft, fc = model.extract(img)
            logits, w = model.fusion(fs, ft, fc, branch_drop_p=drop_p)
            bl = model.aux_logits(fs, ft, fc)
        aux = sum(F.cross_entropy(bl[:, k].float(), y) for k in range(3))
        return F.cross_entropy(logits.float(), y) + lam * aux + gate_balance_loss(w, cfg)

    def evaluate():
        out = predict(model, loaders["val_es"], cfg, desc="val_es")
        mw = out["weights"].mean(axis=0)
        return {
            "auc_fused": safe_auc(out["y"], torch.softmax(torch.tensor(out["logits"]), -1)[:, 1].numpy()),
            "gate_sem": float(mw[0]),
            "gate_tex": float(mw[1]),
            "gate_cooc": float(mw[2]),
        }

    return run_stage("stage3", cfg, model, loaders["train"], list(model.parameters()), opt, sched, "plateau", step,
                     evaluate, {"auc_fused": [""]}, cfg["epochs_stage3"], cfg["patience_stage3"],
                     lambda m: m.train(), ["lr_stage3_backbone", "lr_stage3_other", "epochs_stage3",
                                          "batch_size_stage3", "aux_loss_weight", "use_gate"], force)


def load_stage(model, cfg, name):
    _, final_p = _ckpt_paths(cfg, name)
    ck = torch.load(final_p, map_location=next(model.parameters()).device, weights_only=False)
    model.load_state_dict(ck["model"])
    model.fusion.use_gate = name != "stage2_nogate"
    return model


def throughput_probe(model, loader, cfg):
    device = next(model.parameters()).device
    probe = copy.deepcopy(model).train()
    opt = optim.AdamW(probe.parameters(), lr=1e-5)
    steps, warmup, seen, t0, done = cfg["probe_steps"], 10, 0, None, 0
    for batch in loader:
        if batch is None:
            continue
        img, y = _to_device(batch, device)
        opt.zero_grad(set_to_none=True)
        with autocast_ctx(cfg, device):
            logits, _, bl = probe(img)
        loss = F.cross_entropy(logits.float(), y) + sum(F.cross_entropy(bl[:, k].float(), y) for k in range(3))
        loss.backward()
        opt.step()
        done += 1
        if done == warmup:
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0, seen = time.time(), 0
        elif done > warmup:
            seen += len(y)
        if done >= steps:
            break
    if device.type == "cuda":
        torch.cuda.synchronize()
    ips = seen / max(time.time() - t0, 1e-6)
    n_train = len(loader.dataset)
    result = {"images_per_sec": round(ips, 1), "train_images": n_train,
              "est_minutes_per_epoch": round(n_train / ips / 60, 1)}
    (cfg["artifacts_dir"] / tagged(cfg, "throughput.json")).write_text(json.dumps(result, indent=2))
    del probe, opt
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result
