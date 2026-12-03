import cv2
import numpy as np
import pytest

from pickinsta.pipeline.burst_focus import burst_subject_scores
from pickinsta.pipeline.deduplication import quick_sharpness


@pytest.fixture
def frames(tmp_path):
    rng = np.random.default_rng(42)
    subject = rng.integers(0, 256, (180, 240), dtype=np.uint8)
    # Stable livery-scale features survive modest defocus.
    for _ in range(90):
        x, y = rng.integers([5, 5], [235, 175])
        cv2.circle(subject, (int(x), int(y)), int(rng.integers(3, 10)), int(rng.integers(256)), -1)
    background = rng.integers(0, 256, (400, 600), dtype=np.uint8)
    paths = []
    for i in range(2):
        frame = background.copy() if i else np.full_like(background, 128)
        frame[80:260, 160:400] = cv2.GaussianBlur(subject, (5, 5), 0.9) if i else subject
        path = tmp_path / f"{i}.png"
        cv2.imwrite(str(path), frame)
        paths.append(path)
    return paths


def test_focus_ignores_sharp_background(frames):
    box = (160, 80, 240, 180, "rider_motorcycle", 0.95)
    scores = burst_subject_scores(frames, lambda image: box)
    assert quick_sharpness(frames[1]) > quick_sharpness(frames[0])
    assert scores is not None and scores[0] > scores[1]


@pytest.mark.parametrize(
    "second", [None, (0, 0, 240, 180, "motorcycle", 0.2), (350, 200, 240, 180, "motorcycle", 0.95)]
)
def test_entire_burst_falls_back_on_missing_weak_or_different_subject(frames, second):
    detections = iter([(160, 80, 240, 180, "rider_motorcycle", 0.95), second])
    assert burst_subject_scores(frames, lambda image: next(detections)) is None
