"""Compare burst focus at a common rider-and-bike scale."""

from collections.abc import Callable, Sequence
from pathlib import Path

import cv2
import numpy as np

from pickinsta.detection.yolo import yolo_detect_subject


def _same_subject(reference, candidate) -> bool:
    """Require distinctive, geometrically consistent features across the subject."""
    ref_points, ref_desc = reference
    points, desc = candidate
    if ref_desc is None or desc is None or len(desc) < 2:
        return False
    pairs = cv2.BFMatcher().knnMatch(ref_desc, desc, k=2)
    good = [a for a, b in pairs if a.distance < 0.72 * b.distance]
    if len(good) < 8:
        return False
    src = np.float32([ref_points[m.queryIdx].pt for m in good])
    dst = np.float32([points[m.trainIdx].pt for m in good])
    _, inliers = cv2.estimateAffinePartial2D(src, dst, ransacReprojThreshold=4)
    if inliers is None:
        return False
    mask = inliers.ravel().astype(bool)
    return mask.sum() >= max(8, 0.5 * len(good)) and np.ptp(src[mask], axis=0).max() >= 64


def burst_subject_scores(
    paths: Sequence[Path], detect: Callable = yolo_detect_subject
) -> list[float] | None:
    """Return comparable focus scores, or request whole-frame scoring for the entire group."""
    sift = cv2.SIFT_create(nfeatures=300)
    reference = None
    reference_aspect = None
    scores = []
    for path in paths:
        image = cv2.imread(str(path))
        detection = detect(image) if image is not None else None
        if detection is None:
            return None
        x, y, w, h, label, confidence = detection
        if label not in {"motorcycle", "rider_motorcycle"} or confidence < 0.5:
            return None
        roi = image[max(0, y) : y + h, max(0, x) : x + w]
        if min(roi.shape[:2]) < 48:
            return None
        aspect = roi.shape[1] / roi.shape[0]
        if reference_aspect is None:
            reference_aspect = aspect
        elif not 0.80 <= aspect / reference_aspect <= 1.25:
            # A box that picks up a neighboring bike is no longer comparable.
            return None
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        scale = 512 / max(gray.shape)
        gray = cv2.resize(
            gray,
            None,
            fx=scale,
            fy=scale,
            interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR,
        )
        # Ignore the ROI boundary and reduce background in the corners for identity matching.
        mask = np.zeros_like(gray)
        height, width = gray.shape
        cv2.ellipse(
            mask, (width // 2, height // 2), (width * 2 // 5, height * 2 // 5), 0, 0, 360, 255, -1
        )
        features = sift.detectAndCompute(gray, mask)
        if reference is None:
            reference = features
        elif not _same_subject(reference, features):
            return None
        detail = cv2.Laplacian(gray, cv2.CV_64F)
        scores.append(float(detail[mask != 0].var()))
    return scores
