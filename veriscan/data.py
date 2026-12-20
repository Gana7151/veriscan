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
        img = to_model_tensors(out["face"])
        return img, self.labels[i]


def collate_skip_none(batch):
    batch = [b for b in batch if b is not None]
    if not batch:
        return None
    imgs, labels = zip(*batch)
    return torch.stack(imgs), torch.tensor(labels, dtype=torch.long)


def _worker_init(worker_id):
    import cv2
    cv2.setNumThreads(0)
    torch.set_num_threads(1)


def make_loader(df, cfg: dict, train: bool, batch_size: int, shuffle: bool):
    ds = DeepfakeDataset(df, cfg, train=train)
    nw = cfg["num_workers"]
    kwargs = dict(persistent_workers=train, prefetch_factor=2) if nw > 0 else {}
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=nw,
                      pin_memory=torch.cuda.is_available(), drop_last=train,
                      collate_fn=collate_skip_none, worker_init_fn=_worker_init, **kwargs)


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


def _frame_manifest_key(video_manifest: pd.DataFrame, cfg: dict) -> str:
    payload = "|".join(f"{p}:{s}:{l}" for p, s, l in zip(video_manifest.path, video_manifest.split, video_manifest.label))
    payload += f"|{cfg.get('video_train_frames', 3)}|{cfg.get('video_train_frames_real', 6)}|{cfg['margin_frac']}"
    return hashlib.sha1(payload.encode()).hexdigest()[:12]


def build_video_frame_manifest(manifest: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """
    Flatten cached video face crops (cache/video_crops/*.npz) into per-frame PNG files for training.

    - Frames are saved as PNG (lossless): JPEG would give video frames a compression signature that
      evaluation (which reads the raw crops) never sees.
    - Real videos contribute `video_train_frames_real` frames, fake videos `video_train_frames`,
      which offsets the heavy fake skew of FF++ / Celeb-DF.
    - The CSV cache is keyed by the split assignment, so a changed split can never reuse a stale file.
    - Rows use dataset='140k' so DeepfakeDataset treats them as already-cropped faces.
    """
    video_manifest = manifest[(manifest.media_type == "video") &
                              (manifest.split.isin(["train", "val_es", "val_fusion"]))]
    key = _frame_manifest_key(video_manifest, cfg)
    manifest_cache = Path(cfg["cache_dir"]) / f"video_frames_manifest_{key}.csv"
    if manifest_cache.exists():
        df_cached = pd.read_csv(manifest_cache)
        if not df_cached.empty:
            return df_cached

    frames_dir = Path(cfg["cache_dir"]) / "video_frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    n_fake, n_real = cfg.get("video_train_frames", 3), cfg.get("video_train_frames_real", 6)
    rows = []
    for _, row in video_manifest.iterrows():
        cp = _video_cache_path(cfg, row.path)
        if not cp.exists():
            continue
        faces = np.load(cp)["faces"]
        n_use = min(n_real if int(row.label) == 0 else n_fake, len(faces))
        if n_use == 0:
            continue
        for fi in np.linspace(0, len(faces) - 1, n_use, dtype=int):
            frame_path = frames_dir / f"{cp.stem}_f{int(fi):02d}.png"
            if not frame_path.exists():
                cv2.imwrite(str(frame_path), cv2.cvtColor(faces[fi], cv2.COLOR_RGB2BGR))
            rows.append({"path": str(frame_path), "label": int(row.label), "dataset": "140k",
                         "media_type": "image", "split": row.split, "subtype": row.subtype, "size_bytes": 0})
    df_out = pd.DataFrame(rows)
    if not df_out.empty:
        df_out.to_csv(manifest_cache, index=False)
    return df_out


def build_loaders_multimodal(manifest: pd.DataFrame, cfg: dict) -> dict:
    """140k + RFFD images plus pre-extracted FF++ / Celeb-DF frames, with a leakage check."""
    img_manifest = manifest[(manifest.media_type == "image") & (manifest.split != "unused")]
    vid_frames = build_video_frame_manifest(manifest, cfg)
    combined = pd.concat([img_manifest, vid_frames], ignore_index=True)
    train_paths = set(combined[combined.split == "train"].path)
    leaked = train_paths & set(combined[combined.split == "test"].path)
    if leaked:
        raise AssertionError(f"{len(leaked)} files appear in both train and test")
    oversample = int(cfg.get("rffd_oversample", 1))
    if oversample > 1:
        rffd_tr = combined[(combined.split == "train") & (combined.dataset == "rffd")]
        if not rffd_tr.empty:
            combined = pd.concat([combined] + [rffd_tr] * (oversample - 1), ignore_index=True)
    print(combined.groupby(["split", "label"]).size().unstack(fill_value=0).assign(
        fake_frac=lambda d: (d[1] / (d[0] + d[1])).round(3)))

    def part(s):
        return combined[combined.split == s]

    return {
        "train":      make_loader(part("train"),      cfg, True,  cfg["batch_size_stage1"], True),
        "val_fusion": make_loader(part("val_fusion"), cfg, True,  cfg["batch_size_stage2"], True),
        "val_es":     make_loader(part("val_es"),     cfg, False, cfg["batch_size_eval"],   False),
        "test":       make_loader(part("test"),       cfg, False, cfg["batch_size_eval"],   False),
    }


