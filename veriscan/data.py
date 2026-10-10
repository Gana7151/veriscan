import hashlib
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from .preprocess import FaceCropper, augment, to_model_tensors

CROP_MODE = {"140k": "assume_cropped", "rffd": "detect_or_full"}


class DeepfakeDataset(Dataset):
    def __init__(self, df, cfg: dict, train: bool):
        df = df.reset_index(drop=True)
        self.paths = df.path.tolist()
        self.labels = df.label.astype(int).tolist()
        self.datasets = df.dataset.tolist()
        self.train = train
        self.profile = cfg["aug_profile"]
        self.size = cfg["image_size"]
        self.margin = cfg["margin_frac"] if cfg["margin_frac"] is not None else 0.3
        self._cropper = None
        self._rng = None

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        bgr = cv2.imread(self.paths[i], cv2.IMREAD_COLOR)
        if bgr is None:
            return None
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if self.train:
            if self._rng is None:
                self._rng = np.random.default_rng(torch.initial_seed() % (2**32))
            rgb = augment(rgb, self.profile, self._rng)
        if self._cropper is None:
            self._cropper = FaceCropper(self.size, self.margin, device="cpu")
        out = self._cropper.process(rgb, CROP_MODE.get(self.datasets[i], "detect"))
        if out is None:
            return None
        img, cooc = to_model_tensors(out["face"])
        return img, cooc, self.labels[i]


def collate_skip_none(batch):
    batch = [b for b in batch if b is not None]
    if not batch:
        return None
    imgs, coocs, labels = zip(*batch)
    return torch.stack(imgs), torch.stack(coocs), torch.tensor(labels, dtype=torch.long)


def make_loader(df, cfg: dict, train: bool, batch_size: int, shuffle: bool):
    ds = DeepfakeDataset(df, cfg, train=train)
    nw = cfg["num_workers"]
    kwargs = dict(persistent_workers=True, prefetch_factor=4) if nw > 0 else {}
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=nw,
                      pin_memory=torch.cuda.is_available(), drop_last=train,
                      collate_fn=collate_skip_none, **kwargs)


def build_loaders(manifest, cfg: dict) -> dict:
    src = manifest[manifest.dataset == "140k"]
    part = lambda s: src[src.split == s]
    return {
        "train": make_loader(part("train"), cfg, True, cfg["batch_size_stage1"], True),
        "val_fusion": make_loader(part("val_fusion"), cfg, True, cfg["batch_size_stage2"], True),
        "val_es": make_loader(part("val_es"), cfg, False, cfg["batch_size_eval"], False),
        "test": make_loader(part("test"), cfg, False, cfg["batch_size_eval"], False),
    }


def _video_cache_path(cfg: dict, path: str):
    """Inlined copy of evaluate.video_cache_path() to avoid circular import."""
    key = hashlib.sha1(
        f"{path}|{cfg['margin_frac']}|{cfg['video_frames']}|{cfg['image_size']}".encode()
    ).hexdigest()[:16]
    return Path(cfg["cache_dir"]) / "video_crops" / f"{key}.npz"


def build_video_frame_manifest(manifest: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """
    Reads pre-built .npz frame archives and returns a flat DataFrame of
    individual frame .jpg paths compatible with DeepfakeDataset (image-mode).

    NOTE: rows have dataset='140k' so DeepfakeDataset uses CROP_MODE
    'assume_cropped' (faces are already cropped 224x224 — no re-detection needed).
    """
    manifest_cache = Path(cfg["cache_dir"]) / "video_frames_manifest.csv"
    if manifest_cache.exists():
        df_cached = pd.read_csv(manifest_cache)
        if not df_cached.empty:
            return df_cached

    frames_dir = Path(cfg["cache_dir"]) / "video_frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    video_manifest = manifest[
        (manifest.media_type == "video") &
        (manifest.split.isin(["train", "val_es", "val_fusion"]))
    ]
    for _, row in video_manifest.iterrows():
        cp = _video_cache_path(cfg, row.path)
        if not cp.exists():
            continue
        z = np.load(cp)
        faces = z["faces"]          # (N, 224, 224, 3) uint8
        n_use = min(cfg.get("video_train_frames", 3), len(faces))
        # Pick evenly-spaced frames to avoid temporal clustering
        idxs = np.linspace(0, len(faces) - 1, n_use, dtype=int)
        for fi in idxs:
            frame_path = frames_dir / f"{cp.stem}_f{fi:02d}.jpg"
            if not frame_path.exists():
                cv2.imwrite(str(frame_path),
                            cv2.cvtColor(faces[fi], cv2.COLOR_RGB2BGR))
            rows.append({
                "path":       str(frame_path),
                "label":      int(row.label),
                # Use '140k' so DeepfakeDataset picks CROP_MODE='assume_cropped'.
                # Faces are already cropped — re-running MTCNN would silently drop items.
                "dataset":    "140k",
                "media_type": "image",
                "split":      row.split,
                "subtype":    row.subtype,
                "size_bytes": 0,
            })
    df_out = pd.DataFrame(rows)
    if not df_out.empty:
        df_out.to_csv(manifest_cache, index=False)
    return df_out


def build_loaders_multimodal(manifest: pd.DataFrame, cfg: dict) -> dict:
    """
    Extended version of build_loaders() that combines 140k + RFFD images
    with pre-extracted video frames from FF++ and Celeb-DF.
    """
    img_manifest = manifest[manifest.media_type == "image"]   # 140k + RFFD
    vid_frames   = build_video_frame_manifest(manifest, cfg)  # FF++ + Celeb-DF
    combined     = pd.concat([img_manifest, vid_frames], ignore_index=True)

    def part(s):
        return combined[combined.split == s]

    return {
        "train":      make_loader(part("train"),      cfg, True,  cfg["batch_size_stage1"], True),
        "val_fusion": make_loader(part("val_fusion"),  cfg, True,  cfg["batch_size_stage2"], True),
        "val_es":     make_loader(part("val_es"),      cfg, False, cfg["batch_size_eval"],   False),
        "test":       make_loader(part("test"),        cfg, False, cfg["batch_size_eval"],   False),
    }

