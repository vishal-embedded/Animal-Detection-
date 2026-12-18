# Wild Animal Detection Using AI (YOLOv8 + MegaDetector v1000 + Django)

Real-time AI-powered wildlife detection and monitoring system built with **YOLOv8**, **MegaDetector v1000 (`YOLOv11L`)**, **Django**, and **OpenCV**. Engineered for **maximum accuracy** across **Daylight (RGB)**, **Night Vision (IR / Low-Light)**, and **Thermal Camera (LWIR / FLIR)** feeds, supporting **Live Webcam**, **Video Upload & Live Playback**, and **Max-Accuracy Image Inspection** across **30+ wildlife species**.

- **Repository**: [https://github.com/vishalnagarajan-source/Animal-Detection](https://github.com/vishalnagarajan-source/Animal-Detection)
- **Live Project Page**: [https://vishalnagarajan-source.github.io/Animal-Detection/](https://vishalnagarajan-source.github.io/Animal-Detection/)

---

## Key Capabilities

### 1. Multi-Spectrum Vision Modes
- **☀️ Standard Daylight (`standard`)**: Full-color inference using the multi-model wildlife ensemble.
- **🌙 Night Vision / IR (`night_vision`)**:
  - Automatically detects and strips green-phosphor NVG tint or monochrome IR casts.
  - Applies **Adaptive Gamma Shadow Lifting**, **Bilateral Edge-Preserving Denoising**, and **CLAHE Local Contrast Normalization**.
  - Runs **MegaDetector v1000-larch (`YOLOv11L`)** (trained on millions of day/night camera-trap images) anchored with **TrapperAI Forest (`YOLOv8m`)**, **Safari (`YOLOv8n`)**, and **COCO Wildlife (`YOLOv8s`)** via two-stage ROI crop refinement.
- **🔥 Thermal Camera Vision (`thermal`)**:
  - Supports **Auto-Detect**, **White-Hot**, **Black-Hot (Inverted Polarity)**, and **Ironbow / False-Color** palettes.
  - Upscales low-resolution FLIR/LWIR frames (`<480px`) using bicubic interpolation and computes normalized heat-intensity maps + LAB-CLAHE contrast enhancement.
  - Anchors detection on **MegaDetector v1000-larch** across multi-representation thermal passes with Test-Time Augmentation (`augment=True`) to eliminate RGB texture hallucinations.

### 2. Three Detection Interfaces
- **Live Camera Stream (`/wild`)**: Real-time MJPEG feed with live switching between Vision Modes, Thermal Palettes, Model Packs, Accuracy Profiles (`Max Accuracy` vs `Balanced Real-Time`), and Enhanced/Raw display toggle.
- **Video Upload & Live Playback (`/video-upload`)**: Upload `.mp4`, `.avi`, `.mov`, `.mkv`, or `.webm` clips (or test bundled `thermal_wildlife_demo.mp4`, `night_vision_demo.mp4`, and `wildlife_safari_demo.mp4` demos) with frame-rate-synchronized live bounding boxes and HUD.
- **Max-Accuracy Image Inspector (`/image-detect`)**: Inspect individual thermal, IR night-vision, or daylight photos with full TTA + MegaDetector Cascade and a confidence breakdown table.

### 3. 30+ Detectable Wildlife Species
- **Big Cats & Apex Predators**: Lion, Tiger, Leopard, Cheetah, Jaguar, Eurasian Lynx, Gray Wolf, Red Fox, European Badger
- **Large Mammals & Megaherbivores**: Bear, Giraffe, African Elephant, Rhinoceros, Plains Zebra, African Buffalo, Wild Boar, Giant Panda
- **Forest & Woodland Wildlife**: Moose, Red Deer, Reindeer, Roe Deer, Fallow Deer, Chamois, European Mouflon, Hare, Marten, Red Squirrel, Wild Birds
- **Thermal / IR Specialist**: General `Thermal Wildlife`, `IR Wildlife`, and `Person` (anti-poaching alert) via MegaDetector v1000.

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

> **Note on Model Weights**: `megadetector_larch.pt`, `coco_animals.pt`, `safari_animals.pt`, and `best.pt` are included in `project/model/`. The larger `forest_animals.pt` (~198 MB) automatically downloads from Hugging Face on first use.

---

## Optional Webhook Alerts

To post detection alerts asynchronously to an external monitoring server (with a 3-second per-species cooldown), set `IOT_WEBHOOK_URL`:
```bash
export IOT_WEBHOOK_URL="https://your-endpoint.example.com/alert"
python manage.py runserver
```

---

## Documentation

For detailed architecture, accuracy tuning, and troubleshooting, see [WILDLIFE_DETECTION_GUIDE.md](WILDLIFE_DETECTION_GUIDE.md).

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.
