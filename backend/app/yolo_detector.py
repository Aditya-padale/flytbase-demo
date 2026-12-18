"""Local YOLOv8n ONNX detector via OpenCV DNN for zero-API-key video frame analysis."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from .config import BASE_DIR, PROPERTY_ZONES, normalize_zone
from .models import DetectedObject, DetectedPerson, PerceptionResult

logger = logging.getLogger(__name__)

DEFAULT_YOLO_MODEL_PATH = BASE_DIR / "data" / "models" / "yolov8n.onnx"

# Standard COCO 80 class names (subset relevant to property/drone security mapped cleanly)
COCO_CLASSES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
    "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush",
]

SECURITY_VEHICLE_CLASSES = {"bicycle", "car", "motorcycle", "bus", "truck"}
SECURITY_OBJECT_CLASSES = SECURITY_VEHICLE_CLASSES | {"backpack", "suitcase", "handbag", "knife", "dog"}


def _estimate_crop_color(bgr_crop: np.ndarray) -> Optional[str]:
    """Estimate dominant coarse color name from the center of a bounding box."""
    if bgr_crop.size == 0 or bgr_crop.shape[0] < 4 or bgr_crop.shape[1] < 4:
        return None
    h, w = bgr_crop.shape[:2]
    center = bgr_crop[h // 4 : max(h // 4 + 1, 3 * h // 4), w // 4 : max(w // 4 + 1, 3 * w // 4)]
    hsv = cv2.cvtColor(center, cv2.COLOR_BGR2HSV)
    mean_h, mean_s, mean_v = hsv.reshape(-1, 3).mean(axis=0)

    if mean_v < 55:
        return "black"
    if mean_s < 42:
        if mean_v > 185:
            return "white"
        if mean_v > 125:
            return "silver"
        return "gray"
    if mean_h < 10 or mean_h >= 165:
        return "red"
    if 10 <= mean_h < 35:
        return "yellow"
    if 35 <= mean_h < 85:
        return "green"
    if 85 <= mean_h < 135:
        return "blue"
    return None


def _letterbox(img: np.ndarray, new_shape: int = 640) -> tuple[np.ndarray, float, tuple[int, int]]:
    """Resize and pad image to square while preserving aspect ratio."""
    h, w = img.shape[:2]
    scale = min(new_shape / h, new_shape / w)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    pad_w = (new_shape - nw) // 2
    pad_h = (new_shape - nh) // 2
    canvas = np.full((new_shape, new_shape, 3), 114, dtype=np.uint8)
    canvas[pad_h : pad_h + nh, pad_w : pad_w + nw] = resized
    return canvas, scale, (pad_w, pad_h)


class YoloDetector:
    """Runs local YOLOv8n ONNX object detection via OpenCV DNN."""

    def __init__(self, model_path: Optional[Path] = None, conf_threshold: float = 0.35):
        self.model_path = Path(model_path or DEFAULT_YOLO_MODEL_PATH)
        self.conf_threshold = conf_threshold
        self.net = None
        if self.model_path.exists():
            try:
                self.net = cv2.dnn.readNetFromONNX(str(self.model_path))
            except Exception as exc:  # pragma: no cover
                logger.warning("Could not load YOLO ONNX model at %s: %s", self.model_path, exc)
                self.net = None

    @property
    def is_available(self) -> bool:
        return self.net is not None

    def detect_frame(
        self,
        img_bgr: np.ndarray,
        zone: str,
        annotate: bool = True,
    ) -> tuple[PerceptionResult, str, np.ndarray]:
        """Detect objects & people in a BGR image, returning (PerceptionResult, description, annotated_img)."""
        canon_zone = normalize_zone(zone)
        zone_label = PROPERTY_ZONES.get(canon_zone, {}).get("label", canon_zone.replace("_", " "))
        annotated = img_bgr.copy()

        if not self.is_available:
            desc = f"Aerial camera feed over {zone_label} (local YOLO weights not found)."
            return PerceptionResult(zone=canon_zone, events=["routine_scan"], reasoning=desc), desc, annotated

        h, w = img_bgr.shape[:2]
        padded, scale, (pad_x, pad_y) = _letterbox(img_bgr, 640)
        blob = cv2.dnn.blobFromImage(padded, scalefactor=1.0 / 255.0, size=(640, 640), swapRB=True, crop=False)
        self.net.setInput(blob)
        outputs = self.net.forward()  # shape: (1, 84, 8400)

        preds = np.squeeze(outputs).T  # shape: (8400, 84)
        scores_matrix = preds[:, 4:]
        class_ids = np.argmax(scores_matrix, axis=1)
        confidences = scores_matrix[np.arange(preds.shape[0]), class_ids]

        mask = confidences >= self.conf_threshold
        preds = preds[mask]
        class_ids = class_ids[mask]
        confidences = confidences[mask]

        boxes_xywh: list[list[int]] = []
        valid_classes: list[int] = []
        valid_confs: list[float] = []

        for row, cid, conf in zip(preds, class_ids, confidences):
            cx, cy, bw, bh = row[:4]
            x1 = int(max(0, (cx - bw / 2 - pad_x) / scale))
            y1 = int(max(0, (cy - bh / 2 - pad_y) / scale))
            x2 = int(min(w, (cx + bw / 2 - pad_x) / scale))
            y2 = int(min(h, (cy + bh / 2 - pad_y) / scale))
            if x2 > x1 and y2 > y1:
                boxes_xywh.append([x1, y1, x2 - x1, y2 - y1])
                valid_classes.append(int(cid))
                valid_confs.append(float(conf))

        indices = cv2.dnn.NMSBoxes(boxes_xywh, valid_confs, self.conf_threshold, 0.45)
        kept = indices.flatten().tolist() if len(indices) > 0 else []

        person_count = 0
        vehicle_counts: dict[tuple[str, Optional[str]], int] = {}
        other_counts: dict[str, int] = {}
        kept_confs: list[float] = []
        events: list[str] = []

        for idx in kept:
            x, y, bw, bh = boxes_xywh[idx]
            cid = valid_classes[idx]
            conf = valid_confs[idx]
            cls_name = COCO_CLASSES[cid] if cid < len(COCO_CLASSES) else f"class_{cid}"
            if cls_name not in SECURITY_OBJECT_CLASSES and cls_name != "person":
                continue

            kept_confs.append(conf)
            if cls_name == "person":
                person_count += 1
                box_color = (248, 189, 56)  # BGR cyan-ish
                label_txt = f"person {conf:.2f}"
            elif cls_name in SECURITY_VEHICLE_CLASSES:
                crop = img_bgr[y : y + bh, x : x + bw]
                color_name = _estimate_crop_color(crop)
                key = (cls_name, color_name)
                vehicle_counts[key] = vehicle_counts.get(key, 0) + 1
                box_color = (11, 158, 245)  # BGR signal amber
                label_txt = f"{color_name + ' ' if color_name else ''}{cls_name} {conf:.2f}"
            else:
                other_counts[cls_name] = other_counts.get(cls_name, 0) + 1
                box_color = (200, 200, 200)
                label_txt = f"{cls_name} {conf:.2f}"
                if cls_name == "knife":
                    events.append("weapon_like_object")

            if annotate:
                cv2.rectangle(annotated, (x, y), (x + bw, y + bh), box_color, 2)
                cv2.putText(
                    annotated,
                    label_txt,
                    (x, max(16, y - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    box_color,
                    2,
                    cv2.LINE_AA,
                )

        objects: list[DetectedObject] = []
        people: list[DetectedPerson] = []

        if person_count > 0:
            people.append(DetectedPerson(count=person_count, activity="walking"))
            events.append("person_detected")

        for (vtype, color_name), cnt in vehicle_counts.items():
            objects.append(
                DetectedObject(
                    type=vtype,
                    color=color_name,
                    make_model=None,
                    count=cnt,
                    recognized=True,
                )
            )
            events.append("vehicle_detected")

        for otype, cnt in other_counts.items():
            objects.append(DetectedObject(type=otype, count=cnt))

        if not events:
            events.append("routine_scan")

        avg_conf = round(sum(kept_confs) / len(kept_confs), 2) if kept_confs else 0.80

        summary_parts: list[str] = []
        if person_count > 0:
            summary_parts.append(f"{person_count} person(s) walking")
        for (vtype, color_name), cnt in vehicle_counts.items():
            prefix = f"{color_name} " if color_name else ""
            summary_parts.append(f"{cnt} {prefix}{vtype}")
        for otype, cnt in other_counts.items():
            summary_parts.append(f"{cnt} {otype}")

        if summary_parts:
            desc = f"YOLOv8n detected {', '.join(summary_parts)} over {zone_label} (avg conf {avg_conf:.2f})."
        else:
            desc = f"YOLOv8n scan over {zone_label}: no vehicles or people detected."

        perception = PerceptionResult(
            objects=objects,
            people=people,
            events=list(dict.fromkeys(events)),
            zone=canon_zone,
            confidence=avg_conf,
            reasoning=f"Local YOLOv8n ONNX vision inference on {zone_label}: {desc}",
            mode="fallback",
        )
        return perception, desc, annotated
