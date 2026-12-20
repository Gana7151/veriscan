import json
import re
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


_FFPP_ID = re.compile(r"^(\d{3})(?:_(\d{3}))?$")
_CELEB_ID = re.compile(r"id(\d+)")


def _ffpp_group_keys(paths):
    """Group FF++ videos that share a person, so no identity spans train and test.
    000.mp4, 000_003.mp4 and 003_000.mp4 all land in one group (union-find over the numeric ids).
    DeepFakeDetection videos are grouped by scene name."""
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        parent[find(a)] = find(b)

    keys = {}
    for p in paths:
        stem = Path(p).stem
        m = _FFPP_ID.match(stem)
        if m:
            a, b = m.group(1), m.group(2)
            union("id" + a, "id" + (b or a))
            keys[p] = ("id", "id" + a)
        elif "__" in stem:
            keys[p] = ("scene", "dfd:" + stem.split("__")[1])
        else:
            keys[p] = ("stem", "stem:" + stem)
    return {p: (find(k) if kind == "id" else k) for p, (kind, k) in keys.items()}


def _group_split(index, groups, rng, fracs):
    """Assign whole groups to splits so row shares approximate `fracs` (dict split -> fraction)."""
    index = np.asarray(index)
    groups = np.asarray(groups, dtype=object)
    uniq = sorted(set(groups.tolist()))
    order = list(rng.permutation(len(uniq)))
    total = len(index)
    sizes = {g: int((groups == g).sum()) for g in uniq}
    names = list(fracs)
    bounds, acc = [], 0.0
    for n in names:
        acc += fracs[n]
        bounds.append(acc * total)
    out, seen, k = {}, 0, 0
    for oi in order:
        g = uniq[oi]
        while k < len(names) - 1 and seen >= bounds[k]:
            k += 1
        out[g] = names[k]
        seen += sizes[g]
    return pd.Series([out[g] for g in groups], index=index)


def assign_splits_70_30(manifest: pd.DataFrame, seed: int = 42, holdout=()) -> pd.DataFrame:
    """
    70% train/val, 30% test across the four datasets, with leakage guards.

    - 140k: keep the folder split, move surplus train rows to test (train 70k), split valid into
      val_fusion / val_es (stratified).
    - ffpp: split by PERSON group (never by file): an identity never spans train and test.
    - celebdf: the official test list is the test set, unchanged. The remaining ("unused") videos
      become train (85%) / val (15%); none of them go to test, so Celeb-DF test == official benchmark.
    - rffd: image-level 59.5 / 10.5 / 30 split.
    - OOD validation groups are shared between val_fusion (Stage 2) and val_es (calibration / early
      stopping), so the fusion gate sees video data and is not fit on 140k alone.
    - holdout: dataset names kept entirely out of train/val (all rows -> test, or 'unused' for
      Celeb-DF videos outside the official list). Use it for a true cross-dataset number.
    """
    m = manifest.copy()
    rng = np.random.default_rng(seed)
    holdout = set(holdout or ())

    # 140k
    idx_train = m[(m.dataset == "140k") & (m.split == "train")].index.to_numpy().copy()
    rng.shuffle(idx_train)
    n_move = max(0, len(idx_train) - 70_000)
    m.loc[idx_train[:n_move], "split"] = "test"
    valid_idx = m[(m.dataset == "140k") & (m.split == "valid")].index.to_numpy().copy()
    idx_fusion, idx_es = train_test_split(valid_idx, test_size=0.5, stratify=m.loc[valid_idx, "label"].to_numpy(),
                                          random_state=seed)
    m.loc[idx_fusion, "split"] = "val_fusion"
    m.loc[idx_es, "split"] = "val_es"

    def apply_three_way(idx, groups, name):
        parts = _group_split(idx, groups, rng, {"train": 0.595, "val": 0.105, "test": 0.30})
        val_idx = parts[parts == "val"].index.to_numpy()
        val_groups = pd.Series(np.asarray(groups, dtype=object), index=np.asarray(idx)).loc[val_idx]
        halves = _group_split(val_idx, val_groups.to_numpy(), rng, {"val_fusion": 0.5, "val_es": 0.5})
        m.loc[parts[parts == "train"].index, "split"] = "train"
        m.loc[parts[parts == "test"].index, "split"] = "test"
        m.loc[halves.index, "split"] = halves.to_numpy()

    # FF++
    ff = m[m.dataset == "ffpp"]
    if len(ff):
        if "ffpp" in holdout:
            m.loc[ff.index, "split"] = "test"
        else:
            gmap = _ffpp_group_keys(ff.path.tolist())
            apply_three_way(ff.index.to_numpy(), ff.path.map(gmap).to_numpy(), "ffpp")
            chk = m.loc[ff.index].assign(g=ff.path.map(gmap)).groupby("g").split.nunique()
            if (chk > 1).any():
                raise AssertionError("FF++ identity group spans several splits")

    # Celeb-DF
    cd = m[m.dataset == "celebdf"]
    if len(cd):
        pool = cd[cd.split == "unused"]
        if "celebdf" in holdout:
            pass  # pool stays 'unused'; official list stays 'test'
        elif len(pool):
            ident = pool.path.map(lambda p: "|".join(sorted(set(_CELEB_ID.findall(Path(p).stem)))))
            parts = _group_split(pool.index.to_numpy(), ident.to_numpy(), rng, {"train": 0.85, "val_es": 0.15})
            m.loc[parts.index, "split"] = parts.to_numpy()

    # RFFD
    rf = m[m.dataset == "rffd"]
    if len(rf):
        if "rffd" in holdout:
            m.loc[rf.index, "split"] = "test"
        else:
            apply_three_way(rf.index.to_numpy(), rf.path.to_numpy(), "rffd")

    return m


def celebdf_identity_overlap(m: pd.DataFrame) -> dict:
    cd = m[m.dataset == "celebdf"]
    ids = lambda s: {i for p in cd[cd.split.isin(s)].path for i in _CELEB_ID.findall(Path(p).stem)}
    train_ids, test_ids = ids(["train", "val_es", "val_fusion"]), ids(["test"])
    return {"identities_in_train_val": len(train_ids), "identities_in_test": len(test_ids),
            "shared": len(train_ids & test_ids)}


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
    manifest = assign_splits_70_30(manifest, cfg["seed"], tuple(cfg.get("holdout_datasets", ())))
    counts = check_manifest(manifest)
    report["celebdf_identity_overlap"] = celebdf_identity_overlap(manifest)
    cache = Path(cfg["cache_dir"])
    manifest.to_csv(cache / "manifest.csv", index=False)
    pd.DataFrame(skipped, columns=["path", "reason"]).to_csv(cache / "skipped_files.csv", index=False)
    (Path(cfg["artifacts_dir"]) / "manifest_report.json").write_text(json.dumps(report, indent=2, default=str))
    return manifest, counts, report


