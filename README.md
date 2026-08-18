# Sentinel-AI 🛡️

**Sentinel-AI** is an intelligent real-time security and video surveillance system. It integrates computer vision models (YOLO) with Flask web streaming, event-based alerting, weapon detection, person tracking, and camera tamper detection.

---

## 🎯 Features

- **Weapon Detection & Classification**: Automated detection of weapons using custom YOLO model weights.
- **Live Stream & File Video Analysis**: Supports webcams, IP camera RTSP streams, and pre-recorded video file uploads.
- **Real-Time Event Alerts**: Event bus architecture pushing instant security alerts to the frontend via Server-Sent Events (SSE).
- **Temporal Tracking & Context**: Temporal tracking for person detection, eye contact monitoring, and camera obstruction/tamper detection.
- **Interactive Dashboard**: Modern Flask web UI for viewing live feeds, bounding box detections, and alert history.

---

## 📁 Repository Structure

```text
├── Detection/               # Computer vision event & object detection logic
├── TempFrontend/            # Frontend web UI static assets
├── alerts/                  # Alert bus & event broadcasting module
├── sources/                 # Camera input handlers (Live Camera & Video File)
├── templates/               # Flask HTML templates
├── analysis_jobs.py         # Async video processing service
├── app.py                   # Main Flask application entrypoint
├── camera.py                # Camera stream manager & frame drawer
├── live_stream_analysis.py  # Live stream AI analysis worker
├── temporal_tracking.py     # Object tracking across frames
├── requirements.txt         # Python dependencies
├── yolo8-weapon-detection.pt # Pre-trained YOLO weapon detection model
└── yolov8n.pt               # YOLO object detection base model
```

---

## 🚀 Quick Start

### 1. Prerequisites
Ensure you have Python 3.10+ installed.

### 2. Setup Virtual Environment & Install Dependencies

```bash
# Create virtual environment
python -m venv .venv

# Activate virtual environment
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# Mac/Linux:
source .venv/bin/activate

# Install required packages
pip install -r requirements.txt
```

### 3. Run the Application

```bash
python app.py
```

Open your browser and navigate to `http://localhost:5000` to view the Sentinel-AI dashboard.

---

## 📄 License
[MIT](LICENSE)
