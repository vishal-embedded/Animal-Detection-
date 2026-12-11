# Wild Animal Detection Using AI (YOLOv8 + Django)

Real-time AI-powered wildlife detection and monitoring system built with **YOLOv8**, **Django**, and **OpenCV**. Supports **Live Webcam Detection**, **Video Upload & Live Playback Detection**, and a **Multi-Model AI Switcher** capable of detecting **25+ wild animal species**.

- **Repository**: [https://github.com/vishalnagarajan-source/Animal-Detection](https://github.com/vishalnagarajan-source/Animal-Detection)
- **Live Project Page**: [https://vishalnagarajan-source.github.io/Animal-Detection/](https://vishalnagarajan-source.github.io/Animal-Detection/)

---

## Features

- **25+ Detectable Wild Animals**:
  - **Big Cats & Predators**: Lion, Tiger, Leopard, Cheetah, Jaguar, Eurasian Lynx, Gray Wolf, Red Fox, European Badger
  - **Large Mammals**: African Elephant, Rhinoceros, Plains Zebra, African Buffalo, Wild Boar, Giant Panda
  - **Forest & Woodland Wildlife**: Moose, Red Deer, Reindeer, Roe Deer, Fallow Deer, Chamois, European Mouflon, Hare, Marten, Red Squirrel, Wild Birds
- **Live Webcam Detection (`/wild`)**: Real-time MJPEG stream with bounding boxes, confidence scores, and HUD overlay.
- **Video Upload & Live Playback (`/video-upload`)**: Upload `.mp4`, `.avi`, `.mov`, `.mkv`, or `.webm` videos and watch frame-by-frame YOLOv8 detection at native FPS.
- **On-the-Fly Model Switching**: Switch seamlessly between **Safari & Predators (10 species)**, **Forest & Woodland (18 species)**, **Combined Ensemble (25+ species)**, and the **Original 4-Class Model**.
- **Optional Non-Blocking Webhook**: Configurable via `IOT_WEBHOOK_URL` environment variable with async threads and 3-second cooldown.

---

## Quick Installation

### 1. Clone the Repository
```bash
git clone https://github.com/vishalnagarajan-source/Animal-Detection.git
cd Animal-Detection
```

### 2. Create & Activate a Virtual Environment (Python 3.9–3.11)
```bash
python3.11 -m venv venv
source venv/bin/activate   # Windows: .\venv\Scripts\activate
```

### 3. Install Dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Apply Migrations & Run Server
```bash
python manage.py migrate
python manage.py runserver
```

Open **[http://127.0.0.1:8000/](http://127.0.0.1:8000/)** in your browser.

> **Note on Forest Wildlife Weights**: `safari_animals.pt` and `best.pt` are included directly in `project/model/`. The larger `forest_animals.pt` (~198 MB) is automatically downloaded from Hugging Face on first use when selecting the Forest or Combined model.

---

## Documentation

For detailed setup, troubleshooting, and architecture notes, see [WILDLIFE_DETECTION_GUIDE.md](WILDLIFE_DETECTION_GUIDE.md).

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.
