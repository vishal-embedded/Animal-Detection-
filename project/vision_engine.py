import math
import threading
from pathlib import Path

import cv2
import dill  # noqa: F401 - required for loading pickled YOLOv8 checkpoints
import numpy as np
import requests
from django.conf import settings
from ultralytics import YOLO

MODEL_DIR = Path(settings.BASE_DIR) / "project" / "model"

MODEL_URLS = {
    "forest": "https://huggingface.co/OSCF/TrapperAI-v02.2024/resolve/main/TrapperAI-v02.2024-YOLOv8-m.pt",
    "safari": "https://huggingface.co/spaces/ldebele/animal_detection_app/resolve/main/best.pt",
    "megadetector": "https://github.com/agentmorris/MegaDetector/releases/download/v1000.0/md_v1000.0.0-larch.pt",
    "coco": "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8s.pt",
}

# COCO animal class IDs: bird(14), cat(15), dog(16), horse(17), sheep(18), cow(19), elephant(20), bear(21), zebra(22), giraffe(23)
COCO_ANIMAL_CLASSES = [14, 15, 16, 17, 18, 19, 20, 21, 22, 23]

AVAILABLE_MODELS = {
    "max_wildlife": {
        "id": "max_wildlife",
        "name": "Max-Accuracy Ensemble (30+ Species)",
        "species_count": 30,
        "animals": "MegaDetector v1000 + Safari + Forest + COCO (Lion, Tiger, Bear, Wolf, Lynx, Deer, Elephant, Rhino, Zebra, Giraffe, etc.)",
        "filename": None,
    },
    "safari": {
        "id": "safari",
        "name": "Safari & Predators",
        "species_count": 10,
        "animals": "Lion, Tiger, Elephant, Cheetah, Jaguar, Rhino, Zebra, Buffalo, Fox, Panda",
        "filename": "safari_animals.pt",
    },
    "forest": {
        "id": "forest",
        "name": "Forest & Woodland Wildlife",
        "species_count": 18,
        "animals": "Gray Wolf, Eurasian Lynx, Wild Boar, Red Deer, Moose, Badger, Fox, Hare, Reindeer, etc.",
        "filename": "forest_animals.pt",
    },
    "megadetector": {
        "id": "megadetector",
        "name": "MegaDetector v1000 (IR / Thermal)",
        "species_count": 3,
        "animals": "High-recall Wildlife Animal & Anti-Poaching Person detector (Night IR & Thermal specialist)",
        "filename": "megadetector_larch.pt",
    },
    "coco": {
        "id": "coco",
        "name": "General Wildlife (Bear, Giraffe, Zebra)",
        "species_count": 10,
        "animals": "Bear, Giraffe, Zebra, Elephant, Horse, Cow, Sheep, Bird, Dog, Cat",
        "filename": "coco_animals.pt",
    },
    "original": {
        "id": "original",
        "name": "Original 4-Class Model",
        "species_count": 4,
        "animals": "Elephant, Leopard, Boar, Tiger",
        "filename": "best.pt",
    },
}

VISION_MODES = {
    "standard": {
        "id": "standard",
        "name": "Standard Daylight (RGB)",
        "badge": "RGB",
        "description": "Natural color processing for daytime cameras and standard videos.",
    },
    "night_vision": {
        "id": "night_vision",
        "name": "Night Vision (IR / Low-Light)",
        "badge": "NIGHT IR",
        "description": "Adaptive gamma + CLAHE + NVG tint removal + MegaDetector IR cascade.",
    },
    "thermal": {
        "id": "thermal",
        "name": "Thermal Camera (LWIR / FLIR)",
        "badge": "THERMAL",
        "description": "Thermal palette normalization + dual-representation fusion + super-res scaling.",
    },
}

THERMAL_PALETTES = {
    "auto": {"id": "auto", "name": "Auto Detect"},
    "white_hot": {"id": "white_hot", "name": "White-Hot"},
    "black_hot": {"id": "black_hot", "name": "Black-Hot (Inverted)"},
    "ironbow": {"id": "ironbow", "name": "Ironbow / False Color"},
}

ACCURACY_MODES = {
    "max": {
        "id": "max",
        "name": "Max Accuracy (Cascade + TTA)",
        "description": "MegaDetector v1000 anchor + multi-model ROI species cascade + multi-pass fusion.",
    },
    "balanced": {
        "id": "balanced",
        "name": "Balanced Real-Time",
        "description": "Single-pass enhanced inference tuned for smooth live webcam/video FPS.",
    },
}

_models_cache = {}
_models_lock = threading.Lock()


def get_yolo_model(model_key="safari"):
    """Fetch or lazy-load a YOLO model, downloading weights if missing."""
    with _models_lock:
        if model_key in _models_cache:
            return _models_cache[model_key]

        meta = AVAILABLE_MODELS.get(model_key)
        if not meta or not meta["filename"]:
            return None

        path = MODEL_DIR / meta["filename"]
        if not path.exists() and model_key in MODEL_URLS:
            try:
                MODEL_DIR.mkdir(parents=True, exist_ok=True)
                print(f"Downloading {meta['name']} weights to {path}...")
                with requests.get(MODEL_URLS[model_key], stream=True, timeout=120) as r:
                    r.raise_for_status()
                    with open(path, "wb") as f:
                        for chunk in r.iter_content(chunk_size=65536):
                            if chunk:
                                f.write(chunk)
            except Exception as exc:
                print(f"Failed to download {model_key} weights: {exc}")

        if not path.exists():
            fallback = MODEL_DIR / "best.pt"
            if not fallback.exists():
                return None
            path = fallback

        loaded = YOLO(str(path))
        _models_cache[model_key] = loaded
        return loaded


def preload_models():
    """Preload locally available core models at startup."""
    for key in ("safari", "megadetector", "forest", "coco"):
        meta = AVAILABLE_MODELS[key]
        if meta["filename"] and (MODEL_DIR / meta["filename"]).exists():
            try:
                get_yolo_model(key)
            except Exception as exc:
                print(f"Model preload warning ({key}): {exc}")


# ---------------- Image Preprocessing Pipelines ----------------

def _apply_gamma(gray_or_channel, gamma):
    """Apply gamma lookup table (<1 lifts dark shadows for night vision)."""
    table = np.array(
        [((i / 255.0) ** gamma) * 255.0 for i in range(256)],
        dtype=np.uint8,
    )
    return cv2.LUT(gray_or_channel, table)


def preprocess_night_vision(img):
    """
    Enhance Night Vision / Near-IR / Low-Light frames for maximum detector recall.
    - Strips green-phosphor NVG tint when present.
    - Applies adaptive gamma lifting for dark frames without blowing out IR hotspots.
    - Applies mild edge-preserving denoising + CLAHE local contrast normalization.
    """
    b, g, r = cv2.split(img)
    mean_b, mean_g, mean_r = float(np.mean(b)), float(np.mean(g)), float(np.mean(r))
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mean_sat = float(np.mean(hsv[:, :, 1]))

    is_green_nvg = (mean_g > mean_r * 1.22) and (mean_g > mean_b * 1.22)
    is_ir_mono = mean_sat < 26.0

    clahe = cv2.createCLAHE(clipLimit=2.6, tileGridSize=(8, 8))

    if is_green_nvg or is_ir_mono:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        mean_l = float(np.mean(gray))
        if mean_l < 105.0:
            gamma = max(0.45, min(0.88, mean_l / 115.0))
            gray = _apply_gamma(gray, gamma)
        denoised = cv2.bilateralFilter(gray, 5, 25, 25)
        enh = clahe.apply(denoised)
        return cv2.cvtColor(enh, cv2.COLOR_GRAY2BGR)

    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    mean_l = float(np.mean(l_ch))
    if mean_l < 105.0:
        gamma = max(0.48, min(0.90, mean_l / 118.0))
        l_ch = _apply_gamma(l_ch, gamma)
    l_ch = clahe.apply(l_ch)
    merged = cv2.cvtColor(cv2.merge((l_ch, a_ch, b_ch)), cv2.COLOR_LAB2BGR)
    return cv2.bilateralFilter(merged, 3, 20, 20)


def preprocess_thermal(img, palette="auto"):
    """
    Build normalized thermal representations for maximum detection accuracy.
    Returns (display_img, inference_variants_list).
    - Upscales low-resolution FLIR/LWIR frames (<480px) using bicubic interpolation.
    - Generates LAB-CLAHE (preserving thermal edge structure) and normalized thermal intensity.
    """
    h, w = img.shape[:2]
    work = cv2.resize(img, (w * 2, h * 2), interpolation=cv2.INTER_CUBIC) if max(h, w) < 480 else img.copy()

    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    hsv = cv2.cvtColor(work, cv2.COLOR_BGR2HSV)
    mean_sat = float(np.mean(hsv[:, :, 1]))

    # Variant 1: Luminance-enhanced LAB (preserves palette boundaries cleanly)
    lab = cv2.cvtColor(work, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    l_enh = clahe.apply(cv2.bilateralFilter(l_ch, 5, 30, 30))
    lab_enh = cv2.cvtColor(cv2.merge((l_enh, a_ch, b_ch)), cv2.COLOR_LAB2BGR)

    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
    if palette == "black_hot":
        inv = 255 - gray
        heat_bgr = cv2.cvtColor(clahe.apply(cv2.bilateralFilter(inv, 5, 30, 30)), cv2.COLOR_GRAY2BGR)
        return heat_bgr, [heat_bgr, lab_enh]

    if palette == "ironbow" or (palette == "auto" and mean_sat > 38.0):
        # Extract thermal heat intensity emphasizing hot signatures (red/yellow/white vs cool blue)
        b_f, g_f, r_f = [c.astype(np.float32) for c in cv2.split(work)]
        heat = np.clip(0.55 * r_f + 0.35 * g_f - 0.15 * b_f, 0.0, None)
        p2, p98 = np.percentile(heat, (2, 98))
        if p98 > p2:
            heat_u8 = np.clip((heat - p2) / (p98 - p2) * 255.0, 0, 255).astype(np.uint8)
        else:
            heat_u8 = gray
        heat_u8 = clahe.apply(cv2.bilateralFilter(heat_u8, 5, 30, 30))
        heat_bgr = cv2.cvtColor(heat_u8, cv2.COLOR_GRAY2BGR)
        gray_norm = cv2.cvtColor(clahe.apply(cv2.bilateralFilter(gray, 5, 30, 30)), cv2.COLOR_GRAY2BGR)
        return lab_enh, [lab_enh, heat_bgr, gray_norm]

    # White-Hot or grayscale thermal
    p2, p98 = np.percentile(gray, (2, 98))
    if p98 > p2:
        stretched = np.clip((gray.astype(np.float32) - p2) / (p98 - p2) * 255.0, 0, 255).astype(np.uint8)
    else:
        stretched = gray
    wh_bgr = cv2.cvtColor(clahe.apply(cv2.bilateralFilter(stretched, 5, 30, 30)), cv2.COLOR_GRAY2BGR)
    inv_bgr = cv2.cvtColor(255 - clahe.apply(stretched), cv2.COLOR_GRAY2BGR)
    if palette == "white_hot":
        return wh_bgr, [wh_bgr, lab_enh]
    return wh_bgr, [wh_bgr, lab_enh, inv_bgr]


# ---------------- Detection & Fusion Engine ----------------

def _compute_iou(box_a, box_b):
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(1, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1, (bx2 - bx1) * (by2 - by1))
    return inter / float(area_a + area_b - inter)


def _fuse_detections(detections, iou_thresh=0.48):
    """
    Merge overlapping detections across models/passes:
    - Priority order: Specific species > Generic Wildlife > Person.
    - Never lets a lower-confidence 'Person' override a higher-confidence 'Wildlife'.
    """
    if not detections:
        return []

    def _priority(d):
        if d["name"] == "Person":
            return (0, d["conf"])
        if d["is_generic"]:
            return (1, d["conf"])
        return (2, d["conf"])

    ordered = sorted(detections, key=_priority, reverse=True)
    kept = []
    for det in ordered:
        duplicate = False
        for existing in kept:
            iou = _compute_iou(det["box"], existing["box"])
            if iou >= iou_thresh:
                # If an animal box overlaps a generic box, boost confidence slightly
                if not existing["is_generic"] and det["is_generic"] and det["name"] != "Person":
                    existing["conf"] = max(existing["conf"], round(det["conf"] * 0.96, 2))
                duplicate = True
                break
        if not duplicate:
            kept.append(det)
    return kept


def _predict_single(
    model,
    img,
    min_conf,
    scale_x=1.0,
    scale_y=1.0,
    use_tta=False,
    source_tag="species",
    classes_filter=None,
    label_prefix="",
):
    if model is None:
        return []
    preds = []
    kwargs = {"conf": min_conf, "augment": use_tta, "verbose": False}
    if classes_filter is not None:
        kwargs["classes"] = classes_filter

    results = model(img, **kwargs)
    for r in results:
        for box in r.boxes:
            conf = math.ceil(float(box.conf[0]) * 100) / 100.0
            if conf < min_conf:
                continue
            cls = int(box.cls[0])
            raw_name = str(model.names.get(cls, f"Animal_{cls}")).strip()
            if not raw_name or raw_name == "-":
                continue

            if source_tag == "megadetector":
                low = raw_name.lower()
                if low == "vehicle":
                    continue
                if low == "person":
                    display_name = "Person"
                    is_generic = True
                else:
                    display_name = f"{label_prefix}Wildlife" if label_prefix else "Wildlife (Animal)"
                    is_generic = True
            else:
                # Capitalize COCO lowercase labels cleanly (e.g., 'bear' -> 'Bear')
                display_name = raw_name[:1].upper() + raw_name[1:]
                is_generic = False

            x1, y1, x2, y2 = [float(v) for v in box.xyxy[0]]
            preds.append({
                "box": [int(x1 * scale_x), int(y1 * scale_y), int(x2 * scale_x), int(y2 * scale_y)],
                "name": display_name,
                "conf": conf,
                "is_generic": is_generic,
                "source": source_tag,
            })
    return preds


def _refine_animal_crops(img, md_dets, species_specs, min_conf=0.50):
    """
    Two-stage ROI refinement: crop each MegaDetector animal box with 18% context padding
    and run species classifiers on the zoomed crop to identify exact species.
    species_specs: list of (model, threshold, classes_filter)
    """
    h, w = img.shape[:2]
    refined = []
    for det in md_dets:
        if not det["is_generic"] or det["name"] == "Person":
            continue
        x1, y1, x2, y2 = det["box"]
        bw, bh = max(1, x2 - x1), max(1, y2 - y1)
        pad_x, pad_y = int(bw * 0.18), int(bh * 0.18)
        cx1, cy1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
        cx2, cy2 = min(w, x2 + pad_x), min(h, y2 + pad_y)
        crop = img[cy1:cy2, cx1:cx2]
        if crop.size == 0 or crop.shape[0] < 16 or crop.shape[1] < 16:
            continue

        best_label = None
        best_conf = 0.0
        for sm, thresh, cls_filter in species_specs:
            if sm is None:
                continue
            kwargs = {"conf": max(min_conf, thresh), "verbose": False}
            if cls_filter is not None:
                kwargs["classes"] = cls_filter
            res = sm(crop, **kwargs)
            for r in res:
                for b in r.boxes:
                    c = float(b.conf[0])
                    name = str(sm.names.get(int(b.cls[0]), "")).strip()
                    if not name or name == "-":
                        continue
                    name = name[:1].upper() + name[1:]
                    if c > best_conf:
                        best_conf = c
                        best_label = name

        if best_label:
            refined.append({
                "box": det["box"],
                "name": best_label,
                "conf": round(max(best_conf, det["conf"] * 0.92), 2),
                "is_generic": False,
                "source": "roi_cascade",
            })
    return refined


def detect_wildlife(
    orig_img,
    model_key="max_wildlife",
    vision_mode="standard",
    thermal_palette="auto",
    accuracy_mode="max",
    min_confidence=0.50,
    show_enhanced=True,
    is_static_image=False,
):
    """
    Unified high-accuracy wildlife detection across Standard, Night Vision, and Thermal modes.
    Returns (annotated_img, detections_list).
    """
    oh, ow = orig_img.shape[:2]

    # 1. Preprocess according to vision mode
    if vision_mode == "night_vision":
        enh_img = preprocess_night_vision(orig_img)
        variants = [enh_img] if accuracy_mode == "balanced" else [enh_img, orig_img]
        display_img = enh_img.copy() if show_enhanced else orig_img.copy()
    elif vision_mode == "thermal":
        enh_img, all_variants = preprocess_thermal(orig_img, palette=thermal_palette)
        variants = [all_variants[0]] if accuracy_mode == "balanced" else all_variants
        display_img = enh_img.copy() if show_enhanced else orig_img.copy()
        if display_img.shape[:2] != (oh, ow):
            display_img = cv2.resize(display_img, (ow, oh), interpolation=cv2.INTER_LINEAR)
    else:
        variants = [orig_img]
        display_img = orig_img.copy()

    use_tta = (accuracy_mode == "max") and (is_static_image or vision_mode == "thermal")

    safari_m = get_yolo_model("safari")
    forest_m = get_yolo_model("forest")
    coco_m = get_yolo_model("coco")
    md_m = get_yolo_model("megadetector")

    # Configure calibrated per-model thresholds so low-precision RGB models don't hallucinate in IR/Thermal
    if model_key == "original":
        species_specs = [(get_yolo_model("original"), min_confidence, None)]
        run_md = (accuracy_mode == "max" and vision_mode in ("night_vision", "thermal"))
    elif model_key == "safari":
        species_specs = [(safari_m, max(min_confidence, 0.58), None)]
        run_md = (accuracy_mode == "max" and vision_mode in ("night_vision", "thermal"))
    elif model_key == "forest":
        species_specs = [(forest_m, max(min_confidence, 0.52), None)]
        run_md = (accuracy_mode == "max" and vision_mode in ("night_vision", "thermal"))
    elif model_key == "coco":
        species_specs = [(coco_m, max(min_confidence, 0.45), COCO_ANIMAL_CLASSES)]
        run_md = (accuracy_mode == "max" and vision_mode in ("night_vision", "thermal"))
    elif model_key == "megadetector":
        species_specs = []
        run_md = True
    else:
        # max_wildlife ensemble: calibrated thresholds per architecture
        if vision_mode == "thermal":
            # In Thermal LWIR mode, MegaDetector v1000-larch on normalized heat/LAB maps
            # delivers highest accuracy without RGB fur/texture species hallucinations.
            species_specs = []
            run_md = True
        else:
            safari_th = 0.74 if vision_mode == "night_vision" else 0.65
            forest_th = 0.65 if vision_mode == "night_vision" else 0.58
            coco_th = 0.60 if vision_mode == "night_vision" else 0.50
            species_specs = [
                (coco_m, coco_th, COCO_ANIMAL_CLASSES),
                (forest_m, forest_th, None),
                (safari_m, safari_th, None),
            ]
            run_md = True

    md_dets_all = []
    species_dets_all = []
    label_prefix = "Thermal " if vision_mode == "thermal" else ("IR " if vision_mode == "night_vision" else "")

    for idx, var_img in enumerate(variants):
        vh, vw = var_img.shape[:2]
        sx, sy = ow / float(vw), oh / float(vh)
        tta_here = use_tta and (idx == 0 or is_static_image)

        md_dets_here = []
        if run_md and md_m is not None:
            md_conf = 0.25 if vision_mode == "thermal" else (0.35 if vision_mode == "night_vision" else 0.45)
            md_dets_here = _predict_single(
                md_m,
                var_img,
                md_conf,
                scale_x=sx,
                scale_y=sy,
                use_tta=tta_here,
                source_tag="megadetector",
                label_prefix=label_prefix,
            )
            md_dets_all.extend(md_dets_here)

        # Run full-frame species detectors on primary variant (or all variants for static/max)
        if species_specs and (idx == 0 or is_static_image):
            for sm, thresh, cls_filter in species_specs:
                sp_dets = _predict_single(
                    sm,
                    var_img,
                    thresh,
                    scale_x=sx,
                    scale_y=sy,
                    use_tta=tta_here,
                    source_tag="species",
                    classes_filter=cls_filter,
                )
                species_dets_all.extend(sp_dets)

        # Two-stage ROI crop refinement only for MegaDetector boxes without an existing full-frame species match
        if md_dets_here and species_specs and accuracy_mode == "max" and idx == 0 and vision_mode != "thermal":
            unmatched_md = [
                md_d for md_d in md_dets_here
                if not any(_compute_iou(md_d["box"], sp["box"]) >= 0.35 for sp in species_dets_all)
            ]
            if unmatched_md:
                crop_src = var_img if (vh == oh and vw == ow) else cv2.resize(var_img, (ow, oh))
                roi_dets = _refine_animal_crops(crop_src, unmatched_md, species_specs, min_conf=0.58)
                species_dets_all.extend(roi_dets)

    # In Thermal/Night Vision ensemble mode, anchor species detections against MegaDetector boxes
    # when MegaDetector ran, suppressing unconfirmed RGB species hallucinations.
    if run_md and md_m is not None and model_key == "max_wildlife" and vision_mode in ("thermal", "night_vision"):
        verified_species = []
        animal_anchors = [d for d in md_dets_all if d["name"] != "Person"]
        for sp in species_dets_all:
            # Confirm if overlapping a MegaDetector animal detection OR super high confidence
            overlaps_anchor = any(_compute_iou(sp["box"], a["box"]) >= 0.35 for a in animal_anchors)
            if overlaps_anchor or (vision_mode == "night_vision" and sp["conf"] >= 0.85):
                verified_species.append(sp)
        combined = verified_species + md_dets_all
    else:
        combined = species_dets_all + md_dets_all

    # Drop low-confidence 'Person' alerts if an animal overlaps strongly, or require >= 0.65 for Person
    filtered = [
        d for d in combined
        if not (d["name"] == "Person" and d["conf"] < 0.65)
    ]

    fused = _fuse_detections(filtered, iou_thresh=0.45)

    # Annotate display image
    for det in fused:
        x1, y1, x2, y2 = det["box"]
        name = det["name"]
        conf = det["conf"]

        if name == "Person":
            box_color = (0, 165, 255)  # Orange alert for human/anti-poaching
        elif det["is_generic"]:
            box_color = (0, 230, 255)  # Cyan-yellow for Thermal/IR Wildlife
        elif vision_mode == "thermal":
            box_color = (0, 255, 180)
        elif vision_mode == "night_vision":
            box_color = (50, 255, 100)
        else:
            box_color = (0, 255, 0)

        cv2.rectangle(display_img, (x1, y1), (x2, y2), box_color, 2)
        label = f"{name} {conf:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.62, 2)
        top_y = max(y1 - th - 10, 0)
        cv2.rectangle(display_img, (x1, top_y), (x1 + tw + 8, max(y1, th + 10)), box_color, cv2.FILLED)
        cv2.putText(display_img, label, (x1 + 4, max(y1 - 4, th + 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 0, 0), 2)

    return display_img, fused
