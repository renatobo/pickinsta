"""Limit repeated appearances of visually similar foreground riders."""

from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from pickinsta.clip_scorer import load_clip_model
from pickinsta.detection.yolo import _load_yolo_model, yolo_detect_subject
from pickinsta.models import ImageScore


def rider_encoder() -> Callable[[Image.Image], np.ndarray]:
    import torch

    model, processor = load_clip_model()

    def encode(subject: Image.Image) -> np.ndarray:
        # Keep the helmet and both wheels through CLIP's square center crop.
        square = ImageOps.pad(subject.convert("RGB"), (224, 224), method=Image.Resampling.LANCZOS)
        inputs = processor(images=square, return_tensors="pt").to(model.device)
        with torch.inference_mode():
            features = model.get_image_features(**inputs).pooler_output
            embedding = torch.nn.functional.normalize(features, dim=-1)[0].cpu().numpy()
        hsv = cv2.cvtColor(np.asarray(subject.convert("RGB")), cv2.COLOR_RGB2HSV)
        histogram = cv2.calcHist([hsv], [0, 1, 2], None, [12, 4, 4], [0, 180, 0, 256, 0, 256])
        colors = np.sqrt(histogram.ravel() / histogram.sum())
        return np.concatenate((embedding * np.sqrt(0.8), colors * np.sqrt(0.2)))

    return encode


def foreground_rider_encoder() -> Callable[[Path], np.ndarray | None]:
    detector = _load_yolo_model()
    encode = rider_encoder()

    def features(path: Path) -> np.ndarray | None:
        image = cv2.imread(str(path))
        if image is None:
            return None
        box = yolo_detect_subject(image, model_loader=lambda **kwargs: detector)
        if box is None or box[4] not in {"person", "motorcycle", "rider_motorcycle"}:
            return None
        x, y, w, h = box[:4]
        subject = image[max(0, y) : y + h, max(0, x) : x + w]
        if not subject.size:
            return None
        return encode(Image.fromarray(cv2.cvtColor(subject, cv2.COLOR_BGR2RGB)))

    return features


def select_with_rider_limit(
    ranked: list[ImageScore], top_n: int, limit: int, features: Callable[[Path], np.ndarray | None]
) -> tuple[list[ImageScore], dict[Path, int | None]]:
    """Walk candidates in selection order and compare against retained rider views."""
    if limit < 1:
        raise ValueError("max_per_rider must be positive")
    selected = []
    labels = {}
    examples = []
    example_groups = []
    counts: dict[int, int] = {}
    for item in ranked:
        group = None
        vector = features(item.path)
        if vector is not None:
            if examples:
                similarities = np.asarray(examples) @ vector
                best = int(np.argmax(similarities))
                if similarities[best] >= 0.915:
                    group = example_groups[best]
            if group is None:
                group = len(counts) + 1
            if counts.get(group, 0) >= limit:
                continue
            counts[group] = counts.get(group, 0) + 1
            examples.append(vector)
            example_groups.append(group)
        labels[item.path] = group
        selected.append(item)
        if len(selected) >= top_n:
            break
    return selected, labels
