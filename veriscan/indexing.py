import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

IMAGE_EXT = {".jpg", ".jpeg", ".png"}
VIDEO_EXT = {".mp4", ".avi", ".mov"}
SKIP_EXT = {".csv", ".json", ".txt", ".md", ".mat", ".db"}
SKIP_NAMES = {"Thumbs.db", ".DS_Store"}
MAX_BYTES = 500 * 1024**2
COLUMNS = ["path", "label", "dataset", "media_type", "split", "subtype", "size_bytes"]


def _scan(root: Path, exts, skipped: list):
    for p in Path(root).rglob("*"):
        if not p.is_file():
            continue
        ext = p.suffix.lower()
        if ext in SKIP_EXT or p.name in SKIP_NAMES:
            skipped.append((str(p), "metadata"))
            continue
        if ext not in exts:
            continue
        size = p.stat().st_size
        if size == 0 or size > MAX_BYTES:
            skipped.append((str(p), "size"))
            continue
        yield p, size


def index_140k(root: Path, skipped: list):
    base = Path(root) / "real_vs_fake" / "real-vs-fake"
    if not base.is_dir():
        raise FileNotFoundError(f"Expected folder not found: {base}")
    rows = []
    for p, size in _scan(base, IMAGE_EXT, skipped):
        parts = p.relative_to(base).parts
        if len(parts) < 3 or parts[0] not in {"train", "valid", "test"} or parts[1] not in {"real", "fake"}:
            continue
        rows.append(dict(path=str(p), label=int(parts[1] == "fake"), dataset="140k", media_type="image",
                         split=parts[0], subtype=parts[1], size_bytes=size))
    df = pd.DataFrame(rows, columns=COLUMNS)
    checks = {}
    for split in ("train", "valid", "test"):
        csv = Path(root) / f"{split}.csv"
        if not csv.exists():
            continue
        c = pd.read_csv(csv)
        in_split = df[df.split == split]
        entry = {"csv_rows": int(len(c)), "folder_rows": int(len(in_split))}
        if len(c) != len(in_split):
            raise AssertionError(f"140k {split}: csv has {len(c)} rows but folders have {len(in_split)} images")
        if "label_str" in c.columns:
            n_fake_csv = int(c["label_str"].astype(str).str.lower().eq("fake").sum())
            n_fake_dir = int(in_split.label.sum())
            if n_fake_csv != n_fake_dir:
                raise AssertionError(f"140k {split}: csv fake count {n_fake_csv} != folder fake count {n_fake_dir}")
            entry["fake_rows"] = n_fake_dir
        checks[split] = entry
    return df, checks


def index_rffd(root: Path, skipped: list):
    rows = []
    for p, size in _scan(root, IMAGE_EXT, skipped):
        parent = p.parent.name.lower()
        if "fake" in parent:
            label = 1
        elif "real" in parent:
            label = 0
        else:
            continue
        prefix = p.stem.split("_")[0].lower()
        subtype = prefix if (label == 1 and prefix in {"easy", "mid", "hard"}) else ("fake" if label else "real")
        rows.append(dict(path=str(p), label=label, dataset="rffd", media_type="image", split="test",
                         subtype=subtype, size_bytes=size, name=p.name))
    df = pd.DataFrame(rows)
    before = len(df)
    df = df.sort_values("path").drop_duplicates(subset=["label", "name", "size_bytes"]).drop(columns="name")
    return df[COLUMNS].reset_index(drop=True), before - len(df)


def index_ffpp(root: Path, cfg: dict, skipped: list):
    rows = []
    for p, size in _scan(root, VIDEO_EXT, skipped):
        subtype = p.relative_to(root).parts[0]
        if subtype.lower() == "csv":
            continue
        rows.append(dict(path=str(p), label=int(subtype.lower() != "original"), dataset="ffpp",
                         media_type="video", split="unused", subtype=subtype, size_bytes=size))
    df = pd.DataFrame(rows, columns=COLUMNS)
    if df.empty:
        return df
    rng = np.random.default_rng(cfg["seed"])
    cap = cfg["ffpp_max_per_type"]
    for subtype, grp in df.groupby("subtype"):
        if subtype == "DeepFakeDetection" and not cfg["include_dfd"]:
            continue
        idx = grp.index.to_numpy()
        if cap is not None and len(idx) > cap:
            idx = rng.choice(idx, size=cap, replace=False)
        df.loc[idx, "split"] = "test"
    return df


def index_celebdf(root: Path, skipped: list):
    listing = Path(root) / "List_of_testing_videos.txt"
    if not listing.exists():
        raise FileNotFoundError(f"Official test list not found: {listing}")
    listed = {}
    for line in listing.read_text().splitlines():
        parts = line.strip().split(maxsplit=1)
        if len(parts) == 2:
            listed[parts[1].replace("\\", "/").strip()] = int(parts[0])
    rows = []
    for p, size in _scan(root, VIDEO_EXT, skipped):
        folder = p.parent.name
        low = folder.lower()
        if "synthesis" in low:
            label = 1
        elif "real" in low:
            label = 0
        else:
            continue
        rel = f"{folder}/{p.name}"
        rows.append(dict(path=str(p), label=label, dataset="celebdf", media_type="video",
                         split="test" if rel in listed else "unused", subtype=folder, size_bytes=size))
    df = pd.DataFrame(rows, columns=COLUMNS)
    on_disk = {f"{Path(r).parent.name}/{Path(r).name}": l for r, l in zip(df.path, df.label)}
    matched = [(flag, on_disk[rel]) for rel, flag in listed.items() if rel in on_disk]
    if not matched:
        raise AssertionError("None of the entries in List_of_testing_videos.txt match files on disk")
    real_is_1 = np.mean([flag == 1 - lbl for flag, lbl in matched])
    real_is_0 = np.mean([flag == lbl for flag, lbl in matched])
    if max(real_is_1, real_is_0) < 0.995:
        raise AssertionError("Celeb-DF list flags do not agree with folder names under either polarity")
    info = {"listed": len(listed), "matched_on_disk": len(matched),
            "list_polarity": "1=real" if real_is_1 >= real_is_0 else "1=fake"}
    return df, info


def assign_splits(manifest: pd.DataFrame, seed: int) -> pd.DataFrame:
    m = manifest.copy()
    valid = m[(m.dataset == "140k") & (m.split == "valid")]
    idx_fusion, idx_es = train_test_split(valid.index.to_numpy(), test_size=0.5,
                                          stratify=valid.label.to_numpy(), random_state=seed)
    m.loc[idx_fusion, "split"] = "val_fusion"
    m.loc[idx_es, "split"] = "val_es"
    return m


def assign_splits_70_30(manifest: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """
    Re-partitions all four datasets to a 70% Train/Val, 30% Test split.

    Rules:
    - 140k: preserves folder-based splits (50/50 balance guaranteed by folder structure).
            Moves some 'train' rows to 'test' to reach ~70% total Train+Val.
            Subdivides 'valid' into val_fusion (50%) and val_es (50%, stratified).
    - ffpp:    video-level random 70/30 split across all videos.
    - celebdf: KEEPS officially listed test videos (split='test' from index_celebdf).
               Only redistributes the 'unused' pool into train (59.5%) / val (10.5%).
               This preserves the academic Celeb-DF v2 benchmark alignment.
    - rffd: image-level split across all rows (index_rffd sets all as split='test').
    """
    m = manifest.copy()
    rng = np.random.default_rng(seed)

    # ── 140k: preserve folder structure, reduce train from 100k → 70k ──────────
    idx_140k_train = m[(m.dataset == "140k") & (m.split == "train")].index.to_numpy()
    rng.shuffle(idx_140k_train)
    # Target: 70k train out of 140k total (50% train, 10% val, 40% test)
    target_train = 70_000
    n_move = max(0, len(idx_140k_train) - target_train)
    m.loc[idx_140k_train[:n_move], "split"] = "test"
    # Subdivide 'valid' (20k) → val_fusion (10k) + val_es (10k), stratified
    valid_idx = m[(m.dataset == "140k") & (m.split == "valid")].index.to_numpy()
    valid_labels = m.loc[valid_idx, "label"].to_numpy()
    idx_fusion, idx_es = train_test_split(
        valid_idx, test_size=0.5, stratify=valid_labels, random_state=seed
    )
    m.loc[idx_fusion, "split"] = "val_fusion"
    m.loc[idx_es, "split"] = "val_es"

    # ── FF++: video-level 70/30 split (all start as 'unused') ───────────────────
    ffpp_sub  = m[m.dataset == "ffpp"].copy()
    ffpp_vids = ffpp_sub["path"].unique()
    rng.shuffle(ffpp_vids)
    n_70 = int(0.70 * len(ffpp_vids))
    train_v = set(ffpp_vids[:int(0.85 * n_70)])
    val_v   = set(ffpp_vids[int(0.85 * n_70):n_70])
    test_v  = set(ffpp_vids[n_70:])
    m.loc[ffpp_sub[ffpp_sub.path.isin(train_v)].index, "split"] = "train"
    m.loc[ffpp_sub[ffpp_sub.path.isin(val_v)].index,   "split"] = "val_es"
    m.loc[ffpp_sub[ffpp_sub.path.isin(test_v)].index,  "split"] = "test"

    # ── Celeb-DF: PRESERVE official test list; only split the 'unused' pool ─────
    # index_celebdf() already set split='test' for List_of_testing_videos.txt entries.
    # We ONLY redistribute rows with split='unused' — never touch existing 'test' rows.
    celebdf_unused = m[(m.dataset == "celebdf") & (m.split == "unused")].copy()
    unused_vids = celebdf_unused["path"].unique()
    rng.shuffle(unused_vids)
    n_70u = int(0.70 * len(unused_vids))
    celebdf_train_v = set(unused_vids[:int(0.85 * n_70u)])
    celebdf_val_v   = set(unused_vids[int(0.85 * n_70u):n_70u])
    celebdf_test_v  = set(unused_vids[n_70u:])
    m.loc[celebdf_unused[celebdf_unused.path.isin(celebdf_train_v)].index, "split"] = "train"
    m.loc[celebdf_unused[celebdf_unused.path.isin(celebdf_val_v)].index,   "split"] = "val_es"
    m.loc[celebdf_unused[celebdf_unused.path.isin(celebdf_test_v)].index,  "split"] = "test"
    # Officially listed test videos (split='test') are left untouched above.

    # ── RFFD: image-level split (index_rffd sets all rows as split='test') ───────
    rffd_idx = m[m.dataset == "rffd"].index.to_numpy()
    rng.shuffle(rffd_idx)
    n_70 = int(0.70 * len(rffd_idx))
    m.loc[rffd_idx[:int(0.85 * n_70)], "split"] = "train"
    m.loc[rffd_idx[int(0.85 * n_70):n_70], "split"] = "val_es"
    m.loc[rffd_idx[n_70:], "split"] = "test"

    return m


def check_manifest(m: pd.DataFrame) -> pd.DataFrame:
    if m.path.duplicated().any():
        raise AssertionError("Duplicate paths in manifest")
    src = m[m.dataset == "140k"]
    for split in ("train", "val_fusion", "val_es", "test"):
        part = src[src.split == split]
        if part.empty:
            raise AssertionError(f"140k split '{split}' is empty")
        if abs(part.label.mean() - 0.5) > 0.02:
            raise AssertionError(
                f"140k split '{split}' is imbalanced: "
                f"fake fraction {part.label.mean():.3f}"
            )
    # CHANGED: OOD datasets are now allowed in training splits.
    # Was: raise AssertionError("OOD dataset leaked into a training split")
    ood = m[m.dataset != "140k"]
    ood_in_train = ood[ood.split.isin(["train", "val_fusion", "val_es"])]
    if not ood_in_train.empty:
        n_by_ds = ood_in_train.groupby("dataset").size().to_dict()
        print(f"[INFO] Multi-generator training enabled: {n_by_ds}")
    return m.groupby(["dataset", "split", "label"]).size().unstack(fill_value=0)


def decode_check(m: pd.DataFrame, n: int = 50, seed: int = 42):
    bad = []
    for ds, grp in m.groupby("dataset"):
        sample = grp.sample(min(n, len(grp)), random_state=seed)
        for path, media in zip(sample.path, sample.media_type):
            if media == "image":
                ok = cv2.imread(path) is not None
            else:
                cap = cv2.VideoCapture(path)
                ok = cap.isOpened() and cap.read()[0]
                cap.release()
            if not ok:
                bad.append(path)
    return m[~m.path.isin(bad)].reset_index(drop=True), bad


def build_manifest(cfg: dict):
    models = Path(cfg["models_dir"])
    skipped, report = [], {}
    df_140k, report["140k_csv_crosscheck"] = index_140k(models / "140k Real and Fake Faces", skipped)
    df_rffd, report["rffd_duplicates_dropped"] = index_rffd(models / "Real and Fake Face Detection", skipped)
    df_ffpp = index_ffpp(models / "FaceForensics++_C23", cfg, skipped)
    df_celeb, report["celebdf_list"] = index_celebdf(models / "Celeb DF (v2)", skipped)
    manifest = pd.concat([df_140k, df_rffd, df_ffpp, df_celeb], ignore_index=True)
    manifest = assign_splits_70_30(manifest, cfg["seed"])
    counts = check_manifest(manifest)
    cache = Path(cfg["cache_dir"])
    manifest.to_csv(cache / "manifest.csv", index=False)
    pd.DataFrame(skipped, columns=["path", "reason"]).to_csv(cache / "skipped_files.csv", index=False)
    (Path(cfg["artifacts_dir"]) / "manifest_report.json").write_text(json.dumps(report, indent=2, default=str))
    return manifest, counts, report

