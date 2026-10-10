import base64

import cv2
import numpy as np
import torch

from .preprocess import FaceCropper, sample_frames, to_model_tensors

BRANCHES = ("semantic", "texture", "cooccurrence")
LANDMARK_NAMES = ("left_eye", "right_eye", "nose", "mouth")
DISCLAIMER = "Automated statistical signal; requires human review."


def png_data_uri(rgb: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    return "data:image/png;base64," + base64.b64encode(buf).decode("ascii")


def data_uri_to_rgb(uri: str) -> np.ndarray:
    raw = base64.b64decode(uri.split(",", 1)[1])
    return cv2.cvtColor(cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


class GradCAM:
    def __init__(self, model):
        self.model = model
        self.activations = None
        self.gradients = None
        self.handle = model.semantic.layer4.register_forward_hook(self._on_forward)

    def _on_forward(self, module, inputs, output):
        self.activations = output
        if output.requires_grad:
            output.register_hook(lambda g: setattr(self, "gradients", g))

    def generate(self, image: torch.Tensor, cooc: torch.Tensor) -> np.ndarray:
        self.model.eval()
        self.activations = self.gradients = None
        with torch.enable_grad():
            x = image.detach().clone().float().requires_grad_(True)
            logits, _, _ = self.model(x, cooc.detach().float())
            self.model.zero_grad(set_to_none=True)
            logits[0, 1].backward()
        if self.gradients is None:
            return np.zeros((image.shape[-2], image.shape[-1]), np.float32)
        weights = self.gradients[0].mean(dim=(1, 2), keepdim=True)
        cam = torch.relu((weights * self.activations[0]).sum(0)).detach().cpu().numpy()
        cam = cam / cam.max() if cam.max() > 0 else np.zeros_like(cam)
        return cv2.resize(cam.astype(np.float32), (image.shape[-1], image.shape[-2]), interpolation=cv2.INTER_LINEAR)

    def close(self):
        self.handle.remove()


def overlay_heatmap(face_rgb: np.ndarray, heatmap: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    color = cv2.applyColorMap((heatmap * 255).astype(np.uint8), cv2.COLORMAP_JET)
    color = cv2.cvtColor(color, cv2.COLOR_BGR2RGB)
    return cv2.addWeighted(face_rgb, 1.0 - alpha, color, alpha, 0)


def focal_region(heatmap: np.ndarray, landmarks):
    if landmarks is None or heatmap.max() <= 0:
        return None
    y, x = np.unravel_index(int(np.argmax(heatmap)), heatmap.shape)
    pts = {"left_eye": landmarks[0], "right_eye": landmarks[1], "nose": landmarks[2],
           "mouth": (landmarks[3] + landmarks[4]) / 2}
    name, dist = min(((n, float(np.hypot(p[0] - x, p[1] - y))) for n, p in pts.items()), key=lambda t: t[1])
    return name if dist < 0.25 * heatmap.shape[0] else "outer_face"


def _tier(p: float, thr: float) -> str:
    if p < thr:
        return "no strong indication of manipulation"
    return "strong statistical indication of manipulation" if p > 0.8 else "possible manipulation"


def _summary(p: float, thr: float, branch_p: np.ndarray) -> str:
    top = int(np.argmax(branch_p))
    return (f"The model finds {_tier(p, thr)} (calibrated fake probability {p:.2f}, decision threshold {thr:.2f}). "
            f"The {BRANCHES[top]} branch gives the highest individual fake probability ({branch_p[top]:.2f}). "
            "The heatmap reflects the semantic branch only.")


class EvidenceEngine:
    def __init__(self, model, cfg: dict, meta: dict, device, ort_session=None):
        self.model = model.eval()
        self.cfg = cfg
        self.meta = meta
        self.device = device
        self.session = ort_session
        self.cropper = FaceCropper(cfg["image_size"], cfg["margin_frac"], device=str(device))
        self.gradcam = GradCAM(model)
        self.T = meta["temperature"]
        self.thr = meta["threshold"]

    def _infer(self, img: torch.Tensor, cooc: torch.Tensor):
        if self.session is not None:
            lg, w, bl = self.session.run(None, {"image": img.numpy(), "cooc_tensor": cooc.numpy()})
        else:
            with torch.no_grad():
                lg, w, bl = [t.float().cpu().numpy() for t in self.model(img.to(self.device), cooc.to(self.device))]
        p = torch.softmax(torch.tensor(lg) / self.T, dim=-1)[:, 1].numpy()
        bp = torch.softmax(torch.tensor(bl), dim=-1)[..., 1].numpy()
        return p, w, bp

    def _limitations(self):
        m = self.meta.get("headline_metrics", {})
        measured = ", ".join(f"{k} AUC {v:.2f}" for k, v in m.items()) if m else "not yet measured"
        return [f"Trained on StyleGAN faces; measured AUC on other datasets: {measured}.",
                "Only the largest face in the media is analysed.", "Not a legal or forensic determination."]

    def _bundle(self, media_type, p, thr, w, bp, spatial, temporal):
        pred = "fake" if p >= thr else "real"
        return {"schema_version": 2, "status": "ok", "media_type": media_type,
                "model_version": self.meta.get("model_version"), "prediction": pred,
                "p_fake_calibrated": round(float(p), 4), "threshold": round(float(thr), 4),
                "evidence": {"branch_signals": {n: {"fake_probability": round(float(bp[i]), 4),
                                                    "routing_weight": round(float(w[i]), 4)}
                                                for i, n in enumerate(BRANCHES)},
                             "spatial_evidence": spatial, "temporal_evidence": temporal,
                             "summary": _summary(p, thr, bp)},
                "limitations": self._limitations(), "disclaimer": DISCLAIMER}

    def _spatial(self, face, img, cooc, landmarks, want_cam):
        if not want_cam:
            return {"gradcam_available": False}
        heat = self.gradcam.generate(img, cooc)
        return {"gradcam_available": True, "source": "semantic_branch_layer4",
                "overlay_base64": png_data_uri(overlay_heatmap(face, heat)),
                "focal_regions": [r] if (r := focal_region(heat, landmarks)) else []}

    def analyze_image(self, source, assume_cropped: bool = False) -> dict:
        if isinstance(source, np.ndarray):
            rgb = source
        else:
            bgr = cv2.imread(str(source))
            if bgr is None:
                return {"schema_version": 2, "status": "unreadable", "media_type": "image"}
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        out = self.cropper.process(rgb, "assume_cropped" if assume_cropped else "detect")
        if out is None:
            return {"schema_version": 2, "status": "no_face", "media_type": "image", "disclaimer": DISCLAIMER}
        img, cooc = to_model_tensors(out["face"])
        img, cooc = img.unsqueeze(0), cooc.unsqueeze(0)
        p, w, bp = self._infer(img, cooc)
        spatial = self._spatial(out["face"], img.to(self.device), cooc.to(self.device), out["landmarks"], p[0] >= self.thr)
        return self._bundle("image", p[0], self.thr, w[0], bp[0], spatial, None)

    def analyze_video(self, path) -> dict:
        faces, meta_rows = [], []
        for idx, ts, bgr in sample_frames(path, self.cfg["video_frames"]):
            out = self.cropper.process(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), "detect")
            if out is not None:
                faces.append(out)
                meta_rows.append((idx, ts))
        if not faces:
            return {"schema_version": 2, "status": "inconclusive", "media_type": "video", "disclaimer": DISCLAIMER}
        tens = [to_model_tensors(f["face"]) for f in faces]
        img, cooc = torch.stack([t[0] for t in tens]), torch.stack([t[1] for t in tens])
        p, w, bp = self._infer(img, cooc)
        score = float(p.mean())
        order = np.argsort(p)[::-1]
        top = [{"frame_index": int(meta_rows[i][0]), "timestamp_sec": round(float(meta_rows[i][1]), 2),
                "fake_score": round(float(p[i]), 4)} for i in order[:3]]
        worst = int(order[0])
        spatial = self._spatial(faces[worst]["face"], img[worst:worst + 1].to(self.device),
                                cooc[worst:worst + 1].to(self.device), faces[worst]["landmarks"], score >= self.thr)
        temporal = {"frames_requested": self.cfg["video_frames"], "frames_used": len(faces),
                    "top_suspicious_frames": top, "score_std": round(float(p.std()), 4), "aggregation": "mean"}
        return self._bundle("video", score, self.thr, w.mean(axis=0), bp.mean(axis=0), spatial, temporal)
