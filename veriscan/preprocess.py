import cv2
import numpy as np

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
COOC_BINS = 32
RES_LO, RES_HI = -16, 15


class FaceCropper:
    def __init__(self, out_size: int = 224, margin_frac: float = 0.3, device: str = "cpu", min_prob: float = 0.9):
        self.out_size = out_size
        self.margin_frac = margin_frac
        self.device = device
        self.min_prob = min_prob
        self._mtcnn = None

    @property
    def mtcnn(self):
        if self._mtcnn is None:
            from facenet_pytorch import MTCNN

            self._mtcnn = MTCNN(keep_all=True, post_process=False, device=self.device, min_face_size=40)
        return self._mtcnn

    def detect(self, rgb: np.ndarray):
        boxes, probs, points = self.mtcnn.detect(rgb, landmarks=True)
        if boxes is None or len(boxes) == 0 or probs is None:
            return None
        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        i = int(np.argmax(areas))
        if probs[i] is None or probs[i] < self.min_prob:
            return None
        return boxes[i].astype(np.float32), points[i].astype(np.float32)

    def resize(self, rgb: np.ndarray) -> np.ndarray:
        h, w = rgb.shape[:2]
        interp = cv2.INTER_AREA if min(h, w) >= self.out_size else cv2.INTER_LINEAR
        return cv2.resize(rgb, (self.out_size, self.out_size), interpolation=interp)

    @staticmethod
    def _center_square(rgb: np.ndarray) -> np.ndarray:
        h, w = rgb.shape[:2]
        m = min(h, w)
        y, x = (h - m) // 2, (w - m) // 2
        return rgb[y:y + m, x:x + m]

    def _square_crop(self, rgb, cx, cy, side):
        h, w = rgb.shape[:2]
        s = max(int(round(side)), 8)
        x1, y1 = int(round(cx - s / 2)), int(round(cy - s / 2))
        x2, y2 = x1 + s, y1 + s
        pl, pt, pr, pb = max(0, -x1), max(0, -y1), max(0, x2 - w), max(0, y2 - h)
        if pl or pt or pr or pb:
            rgb = cv2.copyMakeBorder(rgb, pt, pb, pl, pr, cv2.BORDER_REPLICATE)
        crop = rgb[y1 + pt:y2 + pt, x1 + pl:x2 + pl]
        return crop, (x1, y1), s

    def process(self, rgb: np.ndarray, mode: str):
        if mode == "assume_cropped":
            return {"face": self.resize(rgb), "landmarks": None}
        det = self.detect(rgb)
        if det is None:
            if mode == "detect_or_full":
                return {"face": self.resize(self._center_square(rgb)), "landmarks": None}
            return None
        box, pts = det
        cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        side = max(box[2] - box[0], box[3] - box[1]) * (1 + 2 * self.margin_frac)
        crop, (ox, oy), s = self._square_crop(rgb, cx, cy, side)
        landmarks = (pts - np.array([ox, oy], dtype=np.float32)) * (self.out_size / s)
        return {"face": self.resize(crop), "landmarks": landmarks}


def calibrate_margin(paths, device="cpu", n=500, seed=42, min_detections=100, default=0.3):
    rng = np.random.default_rng(seed)
    paths = list(paths)
    picks = rng.choice(len(paths), size=min(n, len(paths)), replace=False)
    cropper = FaceCropper(margin_frac=0.0, device=device)
    fracs = []
    for i in picks:
        bgr = cv2.imread(paths[i])
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        det = cropper.detect(rgb)
        if det is not None:
            box = det[0]
            fracs.append(max(box[2] - box[0], box[3] - box[1]) / max(rgb.shape[:2]))
    if len(fracs) < min_detections:
        return default, {"detections": len(fracs), "used_default": True}
    side_frac = float(np.median(fracs))
    margin = float(np.clip((1.0 / side_frac - 1.0) / 2.0, 0.05, 0.5))
    return margin, {"detections": len(fracs), "median_box_fraction": side_frac, "used_default": False}


def _sequential_frames(path, idxs, fps):
    cap = cv2.VideoCapture(str(path))
    wanted, last, out, i = set(idxs), max(idxs), [], 0
    while i <= last and cap.grab():
        if i in wanted:
            ok, frame = cap.retrieve()
            if ok:
                out.append((i, i / fps, frame))
        i += 1
    cap.release()
    return out


def sample_frames(path, n: int = 8):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return []
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    if total <= 0:
        cap.release()
        return []
    idxs = sorted({min(total - 1, int((i + 0.5) * total / n)) for i in range(n)})
    out = []
    for idx in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if ok and frame is not None:
            out.append((idx, idx / fps, frame))
    cap.release()
    if len(out) < max(1, len(idxs) // 2):
        out = _sequential_frames(path, idxs, fps)
    return out


def cooc_tensor(rgb_u8: np.ndarray, bins: int = COOC_BINS) -> np.ndarray:
    assert bins == COOC_BINS
    x = rgb_u8.astype(np.int16)
    res = np.clip(x[:, 1:, :] - x[:, :-1, :], RES_LO, RES_HI) - RES_LO
    pix = (x[:, 1:, :] * bins) >> 8
    out = np.empty((3, bins, bins), np.float32)
    for c in range(3):
        idx = (pix[..., c] * bins + res[..., c]).ravel()
        h = np.log1p(np.bincount(idx, minlength=bins * bins).astype(np.float32))
        out[c] = (h / (h.max() + 1e-8)).reshape(bins, bins)
    return out


def cooc_reference(rgb_u8: np.ndarray, bins: int = COOC_BINS) -> np.ndarray:
    h, w, _ = rgb_u8.shape
    out = np.zeros((3, bins, bins), np.float64)
    for c in range(3):
        for y in range(h):
            for x in range(w - 1):
                a, b = int(rgb_u8[y, x, c]), int(rgb_u8[y, x + 1, c])
                r = min(max(b - a, RES_LO), RES_HI) - RES_LO
                out[c, (b * bins) // 256, r] += 1
        out[c] = np.log1p(out[c])
        out[c] /= out[c].max() + 1e-8
    return out.astype(np.float32)


def to_model_tensors(face_rgb: np.ndarray):
    import torch

    face = np.ascontiguousarray(face_rgb)
    x = torch.from_numpy(face).permute(2, 0, 1).float().div_(255.0)
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    return (x - mean) / std, torch.from_numpy(cooc_tensor(face))


def augment(rgb: np.ndarray, profile: str, rng: np.random.Generator) -> np.ndarray:
    if rng.random() < 0.5:
        rgb = rgb[:, ::-1]
    rgb = np.ascontiguousarray(rgb)
    gain, bias = rng.uniform(0.95, 1.05), rng.uniform(-6.0, 6.0)
    rgb = np.clip(rgb.astype(np.float32) * gain + bias, 0, 255).astype(np.uint8)
    if profile == "robust":
        if rng.random() < 0.3:
            h, w = rgb.shape[:2]
            s = max(32, int(round(h * rng.uniform(0.75, 1.0))))
            small = cv2.resize(rgb, (s, s), interpolation=cv2.INTER_AREA)
            rgb = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
        if rng.random() < 0.3:
            quality = int(rng.integers(60, 96))
            ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), quality])
            if ok:
                rgb = cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    return rgb
