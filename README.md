<div align="center">

<img src="./img/cover.png" alt="UNO Card Detection" width="180" />

# 🃏 UNO Card Detection & Game Assistant

**Real-time 54-class UNO card detection, official hand scoring, and legal-move assistant powered by YOLOv8, OpenCV, Streamlit, and FastAPI.**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-00BFFF?style=for-the-badge)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.110%2B-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.x-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![CI](https://github.com/anupam-hegde/UNO-Card-Detection/actions/workflows/ci.yml/badge.svg)
![License](https://img.shields.io/badge/License-MIT-F7DF1E?style=for-the-badge)

</div>

---

## ✨ Overview

An end-to-end computer vision project that detects and classifies **all 54 standard UNO card classes** (numbers `0–9`, `Skip`, `Reverse`, `Draw Two` across 4 colors, plus `Wild` and `Wild Draw 4`) from static images or live webcam streams.

Beyond bounding boxes, the system adds practical game intelligence:
- **Official Hand Scoring** — computes total point values (`0–9` = face value, action cards = `20`, wilds = `50`).
- **Legal Move Assistant** — highlights cards playable on a given top discard card.
- **Adaptive Preprocessing** — automatically evaluates contrast, brightness, sharpening, blur, and YUV histogram equalization under difficult lighting.
- **Production-Style Interfaces** — CLI tools, a Streamlit dashboard, and a FastAPI REST service with interactive Swagger docs (`/docs`).

---

## 📊 Benchmark Results

Trained for **100 epochs** on **`UNO-DATASET--3`** (**1,676 images**: 1,169 train / 422 val / 85 test across 54 classes, Roboflow CC BY 4.0).

| Metric | Peak | Final (Epoch 100) |
| :--- | :---: | :---: |
| **mAP@50** | **0.859** *(epoch 94)* | 0.851 |
| **mAP@50-95** | **0.552** *(epoch 96)* | 0.548 |
| **Precision** | 0.768 *(epoch 94)* | 0.750 |
| **Recall** | 0.859 *(epoch 59)* | 0.840 |

---

## 🖼️ Output & Evaluation Results

<table>
  <tr>
    <td align="center" width="50%">
      <b>Sample Predictions</b><br />
      <img src="./UNO-DATASET--3/img/preds.png" alt="Sample Predictions" width="100%" />
    </td>
    <td align="center" width="50%">
      <b>Training & Validation Curves (100 Epochs)</b><br />
      <img src="./UNO_Card_Detection_YOLOv8/train2/results.png" alt="Training Results" width="100%" />
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <b>Normalized Confusion Matrix</b><br />
      <img src="./UNO-DATASET--3/img/confusion_matrix_normalized.png" alt="Normalized Confusion Matrix" width="100%" />
    </td>
    <td align="center" width="50%">
      <b>Precision-Recall Curve</b><br />
      <img src="./UNO-DATASET--3/img/PR_curve.png" alt="Precision-Recall Curve" width="100%" />
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <b>F1-Confidence Curve</b><br />
      <img src="./UNO-DATASET--3/img/F1_curve.png" alt="F1 Curve" width="100%" />
    </td>
    <td align="center" width="50%">
      <b>Dataset Class Distribution</b><br />
      <img src="./img/hist_uno.png" alt="Class Distribution Histogram" width="100%" />
    </td>
  </tr>
</table>

---

## 🏗️ Project Architecture

```text
Uno_Card_detection/
├── uno_detector/
│   ├── __init__.py          # Package exports
│   ├── config.py            # Model path, 54-class label map, preprocessing config
│   ├── detector.py          # Reusable UnoCardDetector & Detection dataclass
│   └── game_logic.py        # Card parsing, official scoring & legal-move rules
├── tests/
│   └── test_game_logic.py   # Unit tests for config & UNO game logic
├── templates/               # HTML templates served by FastAPI
├── fastapi_app.py           # FastAPI web app & JSON REST API
├── Interface.py             # Streamlit UI (upload mode)
├── Interface_local.py       # Streamlit UI (upload + local webcam mode)
├── single_image_test.py     # CLI single-image inference
├── live_camera_test.py      # CLI live webcam inference with FPS & score HUD
├── data_analysis.py         # Dataset class histogram generator
├── new_model_training.py    # Training & evaluation script (env-based API key)
├── yolo_uno_cards.py        # YOLOv8s training script (env-based API key)
├── requirements.txt         # Project dependencies
└── .env.example             # Environment variable template
```

---

## 🚀 Quick Start

### 1. Setup Environment

```bash
git clone https://github.com/anupam-hegde/UNO-Card-Detection.git
cd UNO-Card-Detection

python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux / macOS:
source .venv/bin/activate

pip install -r requirements.txt
```

*(Optional, for dataset downloads during retraining)*
```bash
cp .env.example .env
# Set ROBOFLOW_API_KEY in .env
```

---

### 2. Run Inference

#### CLI — Single Image
```bash
python single_image_test.py \
  --image path/to/image.jpg \
  --conf 0.25 \
  --enhance \
  --top-card "red 5" \
  --no-display
```

#### CLI — Live Webcam
```bash
python live_camera_test.py --camera 0 --conf 0.25
```
Press `q` to exit.

#### Streamlit Dashboard
```bash
# Upload mode
streamlit run Interface.py

# Local mode (includes webcam)
streamlit run Interface_local.py
```

#### FastAPI Server & REST API
```bash
uvicorn fastapi_app:app --reload
```
Interactive OpenAPI/Swagger documentation: **`http://127.0.0.1:8000/docs`**

| Method | Endpoint | Description |
| :---: | :--- | :--- |
| `GET` | `/health` | Service status and active model path |
| `GET` | `/` | Web image-upload interface |
| `GET` | `/video` | Browser webcam detection interface |
| `GET` | `/video_feed` | MJPEG annotated live stream |
| `POST` | `/upload` | Returns annotated JPEG image |
| `POST` | `/detect` | Returns JSON (`count`, `hand_score`, `detections`, `playable_cards`) |

Example API call:
```bash
curl -X POST http://127.0.0.1:8000/detect \
  -F "image=@path/to/image.jpg" \
  -F "conf=0.25" \
  -F "top_card=red 5"
```

---

## 🧪 Testing

```bash
python -m unittest discover -s tests -v
```

---

## 📄 License

Distributed under the [MIT License](LICENSE).
