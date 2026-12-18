import base64
import os
import threading
import time
import uuid
from pathlib import Path

import cv2
import numpy as np
import requests
from django.conf import settings
from django.http import Http404, StreamingHttpResponse
from django.shortcuts import redirect, render

from .vision_engine import (
    ACCURACY_MODES,
    AVAILABLE_MODELS,
    THERMAL_PALETTES,
    VISION_MODES,
    detect_wildlife,
    preload_models,
)

# Preload locally available models on startup
preload_models()

# Media directory for uploaded videos and test images
VIDEOS_DIR = Path(settings.MEDIA_ROOT) / "videos"
VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
IMAGES_DIR = Path(settings.MEDIA_ROOT) / "images"
IMAGES_DIR.mkdir(parents=True, exist_ok=True)

# Cooldown and async handling for optional IoT webhook alerts
_last_sent_time = 0.0
_last_sent_animal = ""
_iot_lock = threading.Lock()


def _async_post(url, data):
    try:
        response = requests.post(url, data=data, timeout=3)
        print(f"IoT Notification: {data.get('value1')} -> HTTP {response.status_code}")
    except Exception as exc:
        print(f"IoT Notification Failed: {exc}")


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
        if pred == _last_sent_animal and (now - _last_sent_time) < 3.0:
            return
        _last_sent_time = now
        _last_sent_animal = pred

    data = {"value1": pred}
    threading.Thread(target=_async_post, args=(webhook_url, data), daemon=True).start()


def _parse_vision_params(params):
    """Extract and validate vision mode, model, thermal palette, and accuracy parameters."""
    model_key = params.get("model", "max_wildlife")
    if model_key not in AVAILABLE_MODELS:
        model_key = "max_wildlife"

    vision_mode = params.get("vision", "standard")
    if vision_mode not in VISION_MODES:
        vision_mode = "standard"

    thermal_palette = params.get("palette", "auto")
    if thermal_palette not in THERMAL_PALETTES:
        thermal_palette = "auto"

    accuracy_mode = params.get("accuracy", "max")
    if accuracy_mode not in ACCURACY_MODES:
        accuracy_mode = "max"

    show_enhanced = params.get("enhanced", "1") != "0"
    return {
        "model_key": model_key,
        "vision_mode": vision_mode,
        "thermal_palette": thermal_palette,
        "accuracy_mode": accuracy_mode,
        "show_enhanced": show_enhanced,
    }


def _common_context(cfg):
    return {
        "selected_model": cfg["model_key"],
        "model_info": AVAILABLE_MODELS[cfg["model_key"]],
        "available_models": AVAILABLE_MODELS.values(),
        "selected_vision": cfg["vision_mode"],
        "vision_info": VISION_MODES[cfg["vision_mode"]],
        "vision_modes": VISION_MODES.values(),
        "selected_palette": cfg["thermal_palette"],
        "thermal_palettes": THERMAL_PALETTES.values(),
        "selected_accuracy": cfg["accuracy_mode"],
        "accuracy_modes": ACCURACY_MODES.values(),
        "show_enhanced": cfg["show_enhanced"],
    }


def make_status_frame(title="Wildlife Detection System", subtitle="Camera Unavailable", note="Check connection"):
    """Generate an informative JPEG frame for status / errors."""
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    cv2.putText(img, title, (80, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 200), 2)
    cv2.putText(img, subtitle, (80, 230), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 0, 255), 2)
    cv2.putText(img, note, (55, 280), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (180, 180, 180), 1)
    _, buffer = cv2.imencode(".jpg", img)
    return buffer.tobytes()


def _draw_hud(img, cfg, detections, prefix_text=""):
    """Draw a clean semi-transparent HUD banner with active vision mode and detections."""
    h, w = img.shape[:2]
    overlay = img.copy()
    cv2.rectangle(overlay, (0, 0), (w, 40), (15, 18, 24), cv2.FILLED)
    cv2.addWeighted(overlay, 0.72, img, 0.28, 0, img)

    vision_badge = VISION_MODES[cfg["vision_mode"]]["badge"]
    if cfg["vision_mode"] == "thermal":
        vision_badge += f":{cfg['thermal_palette'].upper()}"
    acc_badge = cfg["accuracy_mode"].upper()

    names = sorted(set(d["name"] for d in detections))
    det_text = f"Detected: {', '.join(names)}" if names else "Scanning..."

    parts = [f"[{vision_badge} | {acc_badge}]"]
    if prefix_text:
        parts.append(prefix_text)
    parts.append(det_text)
    hud_text = " | ".join(parts)

    cv2.putText(img, hud_text[:95], (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (0, 255, 220), 2)


# ----------------- Navigation Views -----------------

def home(request):
    return render(request, "home.html", {
        "available_models": AVAILABLE_MODELS.values(),
        "vision_modes": VISION_MODES.values(),
    })


def wild_page(request):
    cfg = _parse_vision_params(request.GET)
    return render(request, "detect.html", _common_context(cfg))


def detection(request):
    cfg = _parse_vision_params(request.GET)
    return StreamingHttpResponse(
        start_live(cfg),
        content_type="multipart/x-mixed-replace;boundary=frame",
    )


# ----------------- Live Webcam Detection -----------------

def start_live(cfg):
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    try:
        while True:
            if not cap.isOpened():
                frame = make_status_frame(
                    title="Live Camera Stream",
                    subtitle="Webcam Not Found or Access Denied",
                    note="Ensure camera permissions are enabled or use Video/Image Upload.",
                )
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + frame + b"\r\n\r\n"
                )
                time.sleep(1.0)
                continue

            success, img = cap.read()
            if not success or img is None:
                frame = make_status_frame(
                    title="Live Camera Stream",
                    subtitle="Failed to Read Camera Feed",
                    note="Check camera connection and try again.",
                )
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + frame + b"\r\n\r\n"
                )
                time.sleep(1.0)
                continue

            annotated, detections = detect_wildlife(
                img,
                model_key=cfg["model_key"],
                vision_mode=cfg["vision_mode"],
                thermal_palette=cfg["thermal_palette"],
                accuracy_mode=cfg["accuracy_mode"],
                show_enhanced=cfg["show_enhanced"],
                is_static_image=False,
            )

            for d in detections:
                send_db(d["name"])

            _draw_hud(annotated, cfg, detections)

            _, buffer = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 85])
            frame = buffer.tobytes()

            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + frame + b"\r\n\r\n"
            )
    finally:
        cap.release()


# ----------------- Video File Upload & Live Detection -----------------

ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


def get_available_videos():
    if not VIDEOS_DIR.exists():
        return []
    videos = []
    for file in sorted(VIDEOS_DIR.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        if file.suffix.lower() in ALLOWED_VIDEO_EXTENSIONS:
            size_mb = file.stat().st_size / (1024 * 1024)
            videos.append({
                "name": file.name,
                "size": f"{size_mb:.1f} MB",
            })
    return videos


def video_upload(request):
    error_message = None
    cfg = _parse_vision_params(request.GET)

    if request.method == "POST" and "video_file" in request.FILES:
        cfg = _parse_vision_params(request.POST)
        video_file = request.FILES["video_file"]
        ext = Path(video_file.name).suffix.lower()

        if ext not in ALLOWED_VIDEO_EXTENSIONS:
            error_message = f"Unsupported video format '{ext}'. Allowed: {', '.join(sorted(ALLOWED_VIDEO_EXTENSIONS))}"
        else:
            safe_name = f"{uuid.uuid4().hex[:8]}_{Path(video_file.name).stem}{ext}"
            target_path = VIDEOS_DIR / safe_name
            with open(target_path, "wb+") as destination:
                for chunk in video_file.chunks():
                    destination.write(chunk)

            return redirect(
                f"/video-detect/{safe_name}?model={cfg['model_key']}"
                f"&vision={cfg['vision_mode']}&palette={cfg['thermal_palette']}"
                f"&accuracy={cfg['accuracy_mode']}&enhanced={'1' if cfg['show_enhanced'] else '0'}"
            )

    ctx = _common_context(cfg)
    ctx["existing_videos"] = get_available_videos()
    ctx["error_message"] = error_message
    return render(request, "video_upload.html", ctx)


def video_detect(request, video_name):
    safe_name = Path(video_name).name
    target_path = VIDEOS_DIR / safe_name
    if not target_path.exists():
        raise Http404(f"Video '{safe_name}' not found.")

    cfg = _parse_vision_params(request.GET)
    ctx = _common_context(cfg)
    ctx["video_name"] = safe_name
    return render(request, "video_detect.html", ctx)


def stream_video(video_path, cfg):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        err_frame = make_status_frame("Video Error", "Cannot open video file", str(video_path.name))
        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n" + err_frame + b"\r\n\r\n"
        )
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
                    note=f"Processed {current_frame} frames. Click Replay to run again.",
                )
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + end_frame + b"\r\n\r\n"
                )
                break

            current_frame += 1

            annotated, detections = detect_wildlife(
                img,
                model_key=cfg["model_key"],
                vision_mode=cfg["vision_mode"],
                thermal_palette=cfg["thermal_palette"],
                accuracy_mode=cfg["accuracy_mode"],
                show_enhanced=cfg["show_enhanced"],
                is_static_image=False,
            )

            for d in detections:
                send_db(d["name"])

            frame_info = f"F:{current_frame}/{total_frames if total_frames > 0 else '?'}"
            _draw_hud(annotated, cfg, detections, prefix_text=frame_info)

            _, buffer = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 85])
            frame = buffer.tobytes()

            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + frame + b"\r\n\r\n"
            )

            elapsed = time.time() - t_start
            sleep_time = frame_delay - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)
    finally:
        cap.release()


def video_feed(request, video_name):
    safe_name = Path(video_name).name
    target_path = VIDEOS_DIR / safe_name
    if not target_path.exists():
        raise Http404(f"Video '{safe_name}' not found.")

    cfg = _parse_vision_params(request.GET)
    return StreamingHttpResponse(
        stream_video(target_path, cfg),
        content_type="multipart/x-mixed-replace;boundary=frame",
    )


# ----------------- Static Image Max-Accuracy Analysis -----------------

ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}


def _encode_b64_jpeg(img):
    _, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def image_detect(request):
    """Upload or test a thermal / night-vision / daylight image with full TTA & Cascade max accuracy."""
    cfg = _parse_vision_params(request.POST if request.method == "POST" else request.GET)
    error_message = None
    result_b64 = None
    raw_b64 = None
    detections = []
    inference_ms = None
    uploaded_name = None

    sample_dir = Path(settings.BASE_DIR) / "project" / "static"
    samples = []
    for p in sorted(sample_dir.iterdir()):
        if p.suffix.lower() in ALLOWED_IMAGE_EXTENSIONS:
            samples.append(p.name)

    target_img = None

    if request.method == "POST" and "image_file" in request.FILES:
        img_file = request.FILES["image_file"]
        ext = Path(img_file.name).suffix.lower()
        if ext not in ALLOWED_IMAGE_EXTENSIONS:
            error_message = f"Unsupported image format '{ext}'. Allowed: {', '.join(sorted(ALLOWED_IMAGE_EXTENSIONS))}"
        else:
            file_bytes = np.frombuffer(img_file.read(), dtype=np.uint8)
            target_img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
            uploaded_name = img_file.name
            if target_img is None:
                error_message = "Could not decode uploaded image."
    elif request.GET.get("sample"):
        sample_name = Path(request.GET["sample"]).name
        sample_path = sample_dir / sample_name
        if sample_path.exists():
            target_img = cv2.imread(str(sample_path))
            uploaded_name = sample_name

    if target_img is not None:
        t0 = time.time()
        annotated, detections = detect_wildlife(
            target_img,
            model_key=cfg["model_key"],
            vision_mode=cfg["vision_mode"],
            thermal_palette=cfg["thermal_palette"],
            accuracy_mode=cfg["accuracy_mode"],
            show_enhanced=cfg["show_enhanced"],
            is_static_image=True,
        )
        inference_ms = round((time.time() - t0) * 1000.0, 1)
        _draw_hud(annotated, cfg, detections)
        raw_b64 = _encode_b64_jpeg(target_img)
        result_b64 = _encode_b64_jpeg(annotated)

        for d in detections:
            send_db(d["name"])

    ctx = _common_context(cfg)
    ctx.update({
        "error_message": error_message,
        "result_b64": result_b64,
        "raw_b64": raw_b64,
        "detections": detections,
        "inference_ms": inference_ms,
        "uploaded_name": uploaded_name,
        "samples": samples,
    })
    return render(request, "image_detect.html", ctx)
