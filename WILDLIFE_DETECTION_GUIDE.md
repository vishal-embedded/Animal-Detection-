# Wildlife Detection System - Setup & Usage Guide

This guide covers everything required to set up, run, and use the **Wildlife Detection System** (YOLOv8 + Django + OpenCV). It features **Live Webcam Detection**, **Video Upload & Live Playback Detection**, and a **Multi-Model AI Switcher** supporting over 25+ wildlife species.

- **Repository**: [https://github.com/vishalnagarajan-source/Animal-Detection](https://github.com/vishalnagarajan-source/Animal-Detection)
- **GitHub Pages**: [https://vishalnagarajan-source.github.io/Animal-Detection/](https://vishalnagarajan-source.github.io/Animal-Detection/)

---

## 1. Overview

The **Wildlife Detection System** supports real-time computer vision detection across both webcam feeds and recorded video files.

### Detectable Wildlife Species (25+ Species)

| Category | Species Detected |
|---|---|
| **Big Cats & Apex Predators** | **Lion**, **Tiger**, **Leopard**, **Cheetah**, **Jaguar**, **Eurasian Lynx**, **Gray Wolf**, **Red Fox**, **European Badger** |
| **Megaherbivores & Large Mammals** | **African Elephant**, **Rhinoceros**, **Plains Zebra**, **African Buffalo**, **Wild Boar**, **Giant Panda** |
| **Ungulates & Forest Wildlife** | **Moose**, **Red Deer**, **Reindeer**, **Roe Deer**, **Fallow Deer**, **Chamois**, **European Mouflon**, **Hare**, **Marten**, **Red Squirrel**, **Wild Birds** |

---

## 2. AI Model Options

1. **Safari & Predators (10 Species - Default)**:
   - Weights: `project/model/safari_animals.pt` (included in repository)
   - Species: *Lion, Tiger, Elephant, Cheetah, Jaguar, Rhino, Zebra, Buffalo, Fox, Panda*
2. **Forest & Woodland Wildlife (18 Species)**:
   - Weights: `project/model/forest_animals.pt` (automatically downloaded on first selection)
   - Species: *Gray Wolf, Eurasian Lynx, Wild Boar, Red Deer, Moose, Badger, Fox, Hare, Reindeer, etc.*
3. **Combined Wildlife (All 25+ Species)**:
   - Ensemble mode running both Safari and Forest models simultaneously.
4. **Original 4-Class Model**:
   - Weights: `project/model/best.pt` (included in repository)
   - Species: *Elephant, Leopard, Boar, Tiger*

---

## 3. Prerequisites & Installation

- **Python**: Python 3.9, 3.10, or 3.11 (Python 3.11 recommended).
- **Webcam**: Built-in or USB webcam (optional when using Video Upload mode).

```bash
# 1. Clone the repository
git clone https://github.com/vishalnagarajan-source/Animal-Detection.git
cd Animal-Detection

# 2. Create and activate a virtual environment
python3.11 -m venv venv
source venv/bin/activate   # Windows: .\venv\Scripts\activate

# 3. Upgrade pip and install dependencies
pip install --upgrade pip
pip install -r requirements.txt

# 4. Run database migrations
python manage.py migrate
```

---

## 4. Running the Application

```bash
python manage.py runserver
```

Open your browser at: **[http://127.0.0.1:8000/](http://127.0.0.1:8000/)**

> Optional Webhook Notifications: Set the `IOT_WEBHOOK_URL` environment variable before starting the server if you want detection events posted to an external endpoint.

---

## 5. How to Use the Application

### Option A: Video Upload & Live Playback Detection (`/video-upload`)
1. Click **"Video Upload Detection"** on the home page (or navigation bar).
2. **Select AI Model**: Choose from Safari, Forest, Combined (25+ Species), or Original.
3. **Upload a Video**:
   - Drag and drop or browse for any video file (`.mp4`, `.avi`, `.mov`, `.mkv`, `.webm`).
   - Or test immediately using the bundled `wildlife_safari_demo.mp4` sample clip.
4. **Live Playback**:
   - The video plays at its native frame rate while YOLOv8 draws green bounding boxes, labels, confidence scores, and an on-screen HUD.

### Option B: Live Webcam Detection (`/wild`)
1. Click **"Live Webcam Detection"** on the home page.
2. Select your desired AI model from the top toolbar buttons.
3. Click **"Stop Camera"** to end the stream and release camera hardware.
