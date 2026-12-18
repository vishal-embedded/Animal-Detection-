# Wildlife Detection System - Setup & Usage Guide

This guide covers everything required to set up, run, and use the **Wildlife Detection System** (YOLOv8 + MegaDetector v1000 + Django + OpenCV). It supports **Daylight (RGB)**, **Night Vision (IR / Low-Light)**, and **Thermal Camera (LWIR / FLIR)** detection across **Live Webcam**, **Video Upload & Playback**, and **Static Image Inspection**.

- **Repository**: [https://github.com/vishalnagarajan-source/Animal-Detection](https://github.com/vishalnagarajan-source/Animal-Detection)
- **GitHub Pages**: [https://vishalnagarajan-source.github.io/Animal-Detection/](https://vishalnagarajan-source.github.io/Animal-Detection/)

---

## 1. Vision Modes & Maximum Accuracy Architecture

To maximize recall and precision across radically different camera sensors, `project/vision_engine.py` adapts both **image preprocessing** and **multi-model inference**:

### A. Standard Daylight (`standard`)
- Runs the **Max-Accuracy Ensemble** (`MegaDetector v1000-larch` + `TrapperAI Forest YOLOv8m` + `Safari YOLOv8n` + `YOLOv8s COCO`), fusing detections via class-priority IoU Non-Maximum Suppression.

### B. Night Vision / Infrared (`night_vision`)
1. **Sensor Cast Detection**: Automatically detects green-phosphor night-vision goggle (NVG) tint or monochrome near-IR camera-trap streams and removes unnatural color bias.
2. **Adaptive Gamma & Contrast**: Dynamically lifts dark shadow luminance (`gamma = 0.45–0.90`) while preserving IR hotspot highlights, followed by **Bilateral Denoising** and **CLAHE** (`clipLimit=2.6`).
3. **MegaDetector IR Cascade**: Uses **MegaDetector v1000-larch (`YOLOv11L`)** (trained on millions of day/night camera-trap images) to guarantee localization even in pitch-dark scenes, paired with `TrapperAI Forest`, `COCO Wildlife`, and `Safari` for species identification (including Bear, Wild Boar, Wolf, Lynx, Deer, etc.).
4. **Two-Stage ROI Crop Refinement**: For any animal detected by MegaDetector without a full-frame species match, crops the bounding box with 18% context padding and re-classifies at higher zoom.

### C. Thermal Camera Vision (`thermal`)
1. **Thermal Palette Support**:
   - **`auto`**: Automatically distinguishes false-color palettes (`Ironbow`, `Rainbow`, `Jet`) from grayscale thermal feeds.
   - **`white_hot`**: Percentile stretching (2nd–98th percentile) + bilateral edge-preserving filter + CLAHE.
   - **`black_hot`**: Inverts thermal polarity (`255 - gray`) so warm animals appear bright against cool backgrounds.
   - **`ironbow`**: Extracts a weighted thermal heat intensity channel (`0.55*R + 0.35*G - 0.15*B`) + LAB-CLAHE structure normalization.
2. **Low-Res Thermal Super-Scaling**: Upscales compact FLIR/LWIR frames (`< 480px`) 2x via bicubic interpolation (`INTER_CUBIC`).
3. **Anti-Hallucination Thermal Detection**: In `Max-Accuracy Ensemble` mode, anchors detection on **MegaDetector v1000-larch** across multi-representation thermal passes (with `augment=True` TTA in Max Accuracy), reliably detecting warm-blooded wildlife (`Thermal Wildlife`) and humans (`Person`) without RGB texture false positives.

---

## 2. AI Model Packs (30+ Species)

| Model Pack | Weights File | Species / Coverage | Notes |
|---|---|---|---|
| **Max-Accuracy Ensemble** (Default) | Ensemble Cascade | **30+ Species** + `Thermal/IR Wildlife` + `Person` | Recommended for highest accuracy across all sensors |
| **Safari & Predators** | `safari_animals.pt` | Lion, Tiger, Elephant, Cheetah, Jaguar, Rhino, Zebra, Buffalo, Fox, Panda | Fast `YOLOv8n` (~20ms/frame) |
| **Forest & Woodland** | `forest_animals.pt` | Gray Wolf, Eurasian Lynx, Wild Boar, Red/Roe/Fallow Deer, Moose, Badger, Hare, etc. | `TrapperAI YOLOv8m` (auto-downloads 198 MB on first use) |
| **MegaDetector v1000** | `megadetector_larch.pt` | Wildlife Animal, Person (Anti-Poaching), Vehicle | `YOLOv11L` specialist for Night IR & Thermal |
| **General Wildlife (COCO)** | `coco_animals.pt` | Bear, Giraffe, Zebra, Elephant, Horse, Cow, Sheep, Bird, Dog, Cat | `YOLOv8s` adding Bear & Giraffe |
| **Original 4-Class** | `best.pt` | Elephant, Leopard, Boar, Tiger | Legacy baseline weights |

---

## 3. Prerequisites & Installation

- **Python**: Python 3.9, 3.10, or 3.11 (Python 3.11 recommended).
- **Webcam**: Built-in or USB webcam (optional when using Video Upload or Image Inspector).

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

> Optional Webhook Notifications: Set `IOT_WEBHOOK_URL` before running the server if you want detection events posted asynchronously to an external webhook.

---

## 5. How to Use Each Mode

### Option A: Live Camera Stream (`/wild`)
- Choose **Live Webcam (RGB)**, **🌙 Night Vision (IR)**, or **🔥 Thermal Camera** from the home page or navbar.
- Use the top control bar to switch **Vision Mode**, **Thermal Palette** (`Auto`, `White-Hot`, `Black-Hot`, `Ironbow`), **AI Model Pack**, **Accuracy Profile** (`Max Accuracy` vs `Balanced Real-Time`), and **Display Feed** (`Enhanced View` vs `Raw Feed + Boxes`).

### Option B: Video Upload & Live Playback (`/video-upload`)
1. Select the desired **Camera Vision Mode**, **Thermal Palette** (for thermal videos), **Accuracy Profile**, and **AI Model Pack**.
2. Upload any `.mp4`, `.avi`, `.mov`, `.mkv`, or `.webm` file—or test immediately with the bundled demo clips:
   - `thermal_wildlife_demo.mp4` (Click **🔥 Thermal ▶**)
   - `night_vision_demo.mp4` (Click **🌙 Night IR ▶**)
   - `wildlife_safari_demo.mp4` (Click **☀️ Standard ▶**)
3. Switch Vision Modes, Palettes, or Models on-the-fly directly from the playback page.

### Option C: Max-Accuracy Image Inspector (`/image-detect`)
- Upload any thermal, night-vision IR, or daylight wildlife photo to inspect with full Test-Time Augmentation (`augment=True`) and view the bounding-box confidence breakdown and inference latency.

---

## 6. Project Structure

```
Animal-Detection/
├── manage.py
├── requirements.txt
├── WILDLIFE_DETECTION_GUIDE.md
├── docs/                           # GitHub Pages static showcase
├── media/videos/                   # Uploaded & bundled demo videos
├── wild_animal/
│   ├── settings.py
│   └── urls.py
└── project/
    ├── vision_engine.py            # Thermal, Night Vision & Ensemble inference engine
    ├── views.py                    # Streaming, video upload, image inspector views
    ├── urls.py
    ├── model/                      # Pretrained YOLO & MegaDetector weights
    └── templates/                  # Bootstrap 5 dark-theme UI templates
```
