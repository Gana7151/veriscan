# Veriscan-Hybrid: Multimodal Deepfake Detection System

Veriscan-Hybrid is an advanced, lightweight deepfake detection architecture (<30M parameters) combining semantic, textural, and pixel co-occurrence cues into a dynamically gated fusion network. It is designed to expose subtle digital manipulation traces across both single static images and video sequences.

---

## 🏛️ Architecture Overview

Veriscan combines three complementary feature extraction branches to avoid over-relying on any single forgery artifact:

1. **Semantic Branch (ResNet-50 Backbone)**
   - Extracts high-level facial representations and anatomical anomalies.
   - Outputs a 512-dimensional semantic embedding.
2. **Texture Branch (Gram Matrix Spatial Correlations)**
   - Computes multi-scale Gram matrices from intermediate convolutional activations to capture synthetic skin texture irregularities and boundary blending artifacts.
   - Outputs a 128-dimensional texture representation.
3. **Co-occurrence Branch (Pixel Residual Statistics)**
   - Extracts high-pass spatial co-occurrence matrices across RGB channels to identify high-frequency GAN checkerboard and resampling traces.
   - Outputs a 128-dimensional co-occurrence feature vector.
4. **Adaptive Gating Fusion Head**
   - Dynamically weights the importance of semantic, textural, and co-occurrence cues depending on the input quality and compression level.
   - Includes auxiliary heads on each branch for stable multi-task gradient propagation.

---

## 📁 Repository Structure

```text
├── veriscan/                   # Core Python package
│   ├── __init__.py
│   ├── config.py               # Experiment & hardware configuration
│   ├── data.py                 # PyTorch Dataset loaders & augmentations
│   ├── evaluate.py             # Evaluation, metrics, calibration & ROC/PR curves
│   ├── evidence.py             # Grad-CAM explanations & visual forensics
│   ├── export.py               # ONNX export & parity validation
│   ├── indexing.py             # Multimodal dataset manifest indexing
│   ├── model.py                # VeriscanHybrid neural network architecture
│   ├── preprocess.py           # MTCNN face cropping, alignment & co-occurrence logic
│   └── train.py                # 3-Stage curriculum training pipeline
├── notebooks/                  # Interactive experimentation
│   └── veriscan_model_training.ipynb
├── artifacts/                  # Evaluation reports, calibration & metadata
│   ├── calibration.json
│   ├── manifest_report.json
│   ├── onnx_parity.json
│   ├── throughput.json
│   ├── veriscan_meta.json
│   └── metrics/
├── requirements.txt            # Python dependencies
└── .gitignore
```

---

## 📊 Datasets Supported

The system is configured to ingest multimodal datasets:
- **140k Real and Fake Faces** (Kaggle) — StyleGAN-generated faces vs. Flickr real faces.
- **Celeb-DF (v2)** — High-quality deepfake video swaps with YouTube controls.
- **FaceForensics++ (C23)** — H.264 compressed video manipulation benchmark (Deepfakes, Face2Face, FaceSwap, NeuralTextures).
- **Real and Fake Face Detection (RFFD)** — Photoshop localized splicing and inpainting manipulations.

---

## 🚀 Getting Started

### 1. Environment Setup

Python 3.10 is recommended.

```bash
# Clone the repository
git clone https://github.com/Gana7151/veriscan.git
cd veriscan

# Create and activate a virtual environment
python -m venv .venv
# On Windows:
.venv\Scripts\activate
# On Linux / macOS:
source .venv/bin/activate
```

### 2. Install Dependencies

For standard NVIDIA GPUs (RTX 20/30/40 series):
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install facenet-pytorch --no-deps
pip install -r requirements.txt
```

*(Note for RTX 50-series Blackwell GPUs: install PyTorch with CUDA 12.8 wheels as specified in `requirements.txt`).*

---

## ⚡ Training & Evaluation

To run the complete 3-stage training pipeline or evaluate checkpoints:
- Launch Jupyter Notebook:
  ```bash
  jupyter notebook notebooks/veriscan_model_training.ipynb
  ```
- Or import and run via Python:
  ```python
  from veriscan.config import make_config
  from veriscan.train import train_all_stages

  cfg = make_config()
  train_all_stages(cfg)
  ```

---

## 💻 Hardware Requirements

- **Inference**: Any modern PC with standard CPU (or integrated graphics) and 4 GB RAM. Single-face inference runs in ~30–70 ms on CPU via ONNX Runtime.
- **Training**: Recommended NVIDIA GPU with ≥ 6–8 GB VRAM (RTX 3060/4060/5050 or equivalent) and 16 GB system RAM.
