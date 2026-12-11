import os
from pathlib import Path
import time
import math
import uuid
import threading
import cv2
import numpy as np
import requests
import dill  # Needed for PyTorch checkpoints with custom serialization

from django.conf import settings
from django.shortcuts import render, redirect
from django.http import StreamingHttpResponse, Http404
from ultralytics import YOLO

MODEL_DIR = Path(settings.BASE_DIR) / "project" / "model"

# Load models safely into a registry
_models_cache = {}

AVAILABLE_MODELS = {
    "safari": {
        "id": "safari",
        "name": "Safari & Predators",
        "species_count": 10,
        "animals": "Lion, Tiger, Elephant, Cheetah, Jaguar, Rhino, Zebra, Buffalo, Fox, Panda",
        "filename": "safari_animals.pt"
    },
    "forest": {
        "id": "forest",
        "name": "Forest & Woodland Wildlife",
        "species_count": 18,
        "animals": "Gray Wolf, Eurasian Lynx, Wild Boar, Red Deer, Moose, Badger, Fox, Hare, etc.",
        "filename": "forest_animals.pt"
    },
    "all": {
        "id": "all",
        "name": "Combined Wildlife (All 25+ Animals)",
        "species_count": 28,
        "animals": "Lion, Tiger, Leopard, Cheetah, Wolf, Lynx, Elephant, Rhino, Zebra, Boar, Deer, etc.",
        "filename": None
    },
    "original": {
        "id": "original",
        "name": "Original 4-Class Model",
        "species_count": 4,
        "animals": "Elephant, Leopard, Boar, Tiger",
        "filename": "best.pt"
    }
}

MODEL_URLS = {
    "forest": "https://huggingface.co/OSCF/TrapperAI-v02.2024/resolve/main/TrapperAI-v02.2024-YOLOv8-m.pt",
    "safari": "https://huggingface.co/spaces/ldebele/animal_detection_app/resolve/main/best.pt",
}

def get_yolo_model(model_key="safari"):
    """Fetch or lazy-load the YOLO model, downloading weights if missing."""
    if model_key in _models_cache:
        return _models_cache[model_key]

    meta = AVAILABLE_MODELS.get(model_key, AVAILABLE_MODELS["safari"])
    if meta["filename"]:
        path = MODEL_DIR / meta["filename"]
        if not path.exists() and model_key in MODEL_URLS:
            try:
                MODEL_DIR.mkdir(parents=True, exist_ok=True)
                print(f"Downloading {meta['name']} weights to {path}...")
                with requests.get(MODEL_URLS[model_key], stream=True, timeout=60) as r:
                    r.raise_for_status()
                    with open(path, "wb") as f:
                        for chunk in r.iter_content(chunk_size=8192):
                            f.write(chunk)
            except Exception as e:
                print(f"Failed to download {model_key} weights: {e}")

        if not path.exists():
            # Fallback to best.pt if specified file is missing
            path = MODEL_DIR / "best.pt"
        loaded = YOLO(str(path))
        _models_cache[model_key] = loaded
        return loaded
    return None

# Preload default models for instant response
try:
    get_yolo_model("safari")
    get_yolo_model("forest")
except Exception as e:
    print(f"Model preloading note: {e}")

# Media directory for uploaded videos
VIDEOS_DIR = Path(settings.MEDIA_ROOT) / "videos"
VIDEOS_DIR.mkdir(parents=True, exist_ok=True)

# Cooldown and async handling for IoT server alerts
_last_sent_time = 0
_last_sent_animal = ""
_iot_lock = threading.Lock()

def _async_post(url, data):
    try:
        response = requests.post(url, data=data, timeout=3)
        print(f"IoT Notification: {data.get('value1')} -> HTTP {response.status_code}")
    except Exception as e:
        print(f"IoT Notification Failed: {e}")

def send_db(prediction):
    webhook_url = os.environ.get("IOT_WEBHOOK_URL", "").strip()
    if not webhook_url:
        return

    global _last_sent_time, _last_sent_animal
    pred = str(prediction).strip()
    if not pred or pred == "-":
        return

    with _iot_lock:
        now = time.time()
        # Throttle: at most once every 3s for the same animal
        if pred == _last_sent_animal and (now - _last_sent_time) < 3.0:
            return
        _last_sent_time = now
        _last_sent_animal = pred

    data = {"value1": pred}
    threading.Thread(target=_async_post, args=(webhook_url, data), daemon=True).start()

# ----------------- Navigation Views -----------------

def home(request):
    return render(request, 'home.html', {
        'available_models': AVAILABLE_MODELS.values()
    })

def wild_page(request):
    selected_model = request.GET.get('model', 'safari')
    if selected_model not in AVAILABLE_MODELS:
        selected_model = 'safari'
    return render(request, 'detect.html', {
        'selected_model': selected_model,
        'model_info': AVAILABLE_MODELS[selected_model],
        'available_models': AVAILABLE_MODELS.values(),
    })

def detection(request):
    selected_model = request.GET.get('model', 'safari')
    return StreamingHttpResponse(
        start_live(request, selected_model),
        content_type="multipart/x-mixed-replace;boundary=frame"
    )

def make_status_frame(title="Wildlife Detection System", subtitle="Camera Unavailable", note="Check connection"):
    """Generate an informative JPEG frame for status / errors."""
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    cv2.putText(img, title, (110, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 200), 2)
    cv2.putText(img, subtitle, (90, 230), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 255), 2)
    cv2.putText(img, note, (60, 280), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 180), 1)
    _, buffer = cv2.imencode('.jpg', img)
    return buffer.tobytes()

def run_inference_on_frame(img, model_key="safari", min_confidence=0.55):
    """Run detection using the selected model or combined ensemble."""
    detected_animals = []

    models_to_run = []
    if model_key == "all":
        models_to_run = [get_yolo_model("safari"), get_yolo_model("forest")]
    else:
        m = get_yolo_model(model_key)
        if m:
            models_to_run = [m]

    for model in models_to_run:
        if not model:
            continue
        results = model(img, stream=True)
        for r in results:
            boxes = r.boxes
            for box in boxes:
                confidence = math.ceil((float(box.conf[0]) * 100)) / 100
                if confidence >= min_confidence:
                    cls = int(box.cls[0])
                    name = model.names.get(cls, f"Animal_{cls}")
                    if not name or name == "-":
                        continue

                    x1, y1, x2, y2 = [int(v) for v in box.xyxy[0]]
                    detected_animals.append(name)

                    # Draw stylish bounding box & label pill
                    color = (0, 255, 0)
                    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
                    label = f"{name} {confidence:.2f}"
                    label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
                    top_left = (x1, max(y1 - label_size[1] - 8, 0))
                    bottom_right = (x1 + label_size[0] + 6, max(y1, label_size[1] + 8))
                    cv2.rectangle(img, top_left, bottom_right, color, cv2.FILLED)
                    cv2.putText(img, label, (x1 + 3, max(y1 - 4, label_size[1])), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 2)

                    send_db(name)

    return detected_animals

# ----------------- Live Webcam Detection -----------------

def start_live(request, model_key="safari"):
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    try:
        while True:
            if not cap.isOpened():
                frame = make_status_frame(
                    title="Live Webcam Stream",
                    subtitle="Webcam Not Found or Access Denied",
                    note="Ensure camera permissions are enabled in OS settings."
                )
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n\r\n')
                time.sleep(1.0)
                continue

            success, img = cap.read()
            if not success or img is None:
                frame = make_status_frame(
                    title="Live Webcam Stream",
                    subtitle="Failed to Read Camera Feed",
                    note="Check camera connection and try again."
                )
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n\r\n')
                time.sleep(1.0)
                continue

            detected_animals = run_inference_on_frame(img, model_key=model_key, min_confidence=0.60)

            # Draw HUD overlay
            h, w = img.shape[:2]
            overlay = img.copy()
            cv2.rectangle(overlay, (0, 0), (w, 36), (15, 15, 15), cv2.FILLED)
            cv2.addWeighted(overlay, 0.70, img, 0.30, 0, img)

            hud_text = f"Model: {model_key.upper()} | "
            if detected_animals:
                hud_text += f"Detected: {', '.join(set(detected_animals))}"
            else:
                hud_text += "Scanning for wild animals..."
            cv2.putText(img, hud_text, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (0, 255, 255), 2)

            _, buffer = cv2.imencode('.jpg', img)
            frame = buffer.tobytes()

            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n\r\n')
    finally:
        cap.release()

# ----------------- Video File Upload & Live Detection -----------------

ALLOWED_VIDEO_EXTENSIONS = {'.mp4', '.avi', '.mov', '.mkv', '.webm'}

def get_available_videos():
    """List videos in media/videos directory."""
    if not VIDEOS_DIR.exists():
        return []
    videos = []
    for file in sorted(VIDEOS_DIR.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        if file.suffix.lower() in ALLOWED_VIDEO_EXTENSIONS:
            size_mb = file.stat().st_size / (1024 * 1024)
            videos.append({
                'name': file.name,
                'size': f"{size_mb:.1f} MB",
                'path': file
            })
    return videos

def video_upload(request):
    """View to upload a video or pick an existing sample video."""
    error_message = None
    selected_model = request.GET.get('model', 'safari')

    if request.method == 'POST' and 'video_file' in request.FILES:
        video_file = request.FILES['video_file']
        selected_model = request.POST.get('model', 'safari')
        ext = Path(video_file.name).suffix.lower()

        if ext not in ALLOWED_VIDEO_EXTENSIONS:
            error_message = f"Unsupported video format '{ext}'. Allowed: {', '.join(ALLOWED_VIDEO_EXTENSIONS)}"
        else:
            safe_name = f"{uuid.uuid4().hex[:8]}_{Path(video_file.name).stem}{ext}"
            target_path = VIDEOS_DIR / safe_name
            with open(target_path, 'wb+') as destination:
                for chunk in video_file.chunks():
                    destination.write(chunk)

            return redirect(f"/video-detect/{safe_name}?model={selected_model}")

    existing_videos = get_available_videos()
    return render(request, 'video_upload.html', {
        'existing_videos': existing_videos,
        'error_message': error_message,
        'selected_model': selected_model,
        'available_models': AVAILABLE_MODELS.values(),
    })

def video_detect(request, video_name):
    """View to display the video playback page with real-time detection."""
    target_path = VIDEOS_DIR / video_name
    if not target_path.exists():
        raise Http404(f"Video '{video_name}' not found.")

    selected_model = request.GET.get('model', 'safari')
    if selected_model not in AVAILABLE_MODELS:
        selected_model = 'safari'

    return render(request, 'video_detect.html', {
        'video_name': video_name,
        'selected_model': selected_model,
        'model_info': AVAILABLE_MODELS[selected_model],
        'available_models': AVAILABLE_MODELS.values(),
    })

def stream_video(video_path, model_key="safari"):
    """Generator that reads an uploaded video file frame-by-frame, performs YOLO detection, and yields MJPEG frames."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        err_frame = make_status_frame("Video Error", "Cannot open video file", str(video_path.name))
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + err_frame + b'\r\n\r\n')
        return

    src_fps = cap.get(cv2.CAP_PROP_FPS)
    if src_fps <= 0 or src_fps > 60 or np.isnan(src_fps):
        src_fps = 25.0
    frame_delay = 1.0 / src_fps

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    current_frame = 0

    try:
        while True:
            t_start = time.time()
            success, img = cap.read()
            if not success or img is None:
                end_frame = make_status_frame(
                    title="Wildlife Video Detection",
                    subtitle="Video Playback Finished",
                    note=f"Processed {current_frame} frames. Reload to replay."
                )
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + end_frame + b'\r\n\r\n')
                break

            current_frame += 1

            detected_animals = run_inference_on_frame(img, model_key=model_key, min_confidence=0.55)

            # Draw HUD overlay banner at top
            h, w = img.shape[:2]
            overlay = img.copy()
            cv2.rectangle(overlay, (0, 0), (w, 38), (20, 20, 20), cv2.FILLED)
            cv2.addWeighted(overlay, 0.65, img, 0.35, 0, img)

            hud_text = f"Frame: {current_frame}/{total_frames if total_frames > 0 else '?'}"
            if detected_animals:
                hud_text += f" | Detected: {', '.join(set(detected_animals))}"
            else:
                hud_text += " | Scanning for wild animals..."

            cv2.putText(img, hud_text, (12, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)

            _, buffer = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 85])
            frame = buffer.tobytes()

            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n\r\n')

            # Pace playback naturally
            elapsed = time.time() - t_start
            sleep_time = frame_delay - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)

    finally:
        cap.release()

def video_feed(request, video_name):
    """Streaming endpoint for video detection."""
    target_path = VIDEOS_DIR / video_name
    if not target_path.exists():
        raise Http404(f"Video '{video_name}' not found.")

    selected_model = request.GET.get('model', 'safari')
    return StreamingHttpResponse(
        stream_video(target_path, selected_model),
        content_type="multipart/x-mixed-replace;boundary=frame"
    )
