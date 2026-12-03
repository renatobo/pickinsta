"""CLIP-based vision scoring helpers."""

from pathlib import Path

from PIL import Image

CLIP_MODEL = "openai/clip-vit-large-patch14"
# Increment when changing how prompt probabilities map to scores.
CLIP_SCORE_VERSION = 1
# Positive prompts (what we want)
GOOD_PROMPTS = [
    "a dramatic cinematic motorcycle photo with beautiful moody lighting",
    "a stunning Ducati motorcycle rider in action on a scenic canyon road at sunset",
    "a visually striking red motorcycle in low light with strong color contrast",
    "an exciting motorcycle racing or cornering action shot",
]
# Negative prompts (what we don't want)
BAD_PROMPTS = [
    "a blurry poorly lit casual snapshot of people standing around motorcycles",
    "a cluttered unfocused group photo with no clear subject in flat lighting",
]


def load_clip_model():
    """Load CLIP model (cached by transformers/hub after first call)."""
    import torch
    from transformers import CLIPModel, CLIPProcessor

    model = CLIPModel.from_pretrained(CLIP_MODEL)
    if torch.backends.mps.is_available():
        model.to("mps")
    processor = CLIPProcessor.from_pretrained(CLIP_MODEL)
    return model, processor


def _clip_setup_hint(error: Exception) -> str:
    """Return a practical setup hint for common CLIP initialization failures."""
    text = str(error).lower()
    if "no module named" in text or "import" in text:
        return (
            "Install CLIP dependencies in your active environment:\n"
            "  python -m pip install -e '.[clip]'"
        )
    if "certificate" in text or "https" in text or "connection" in text or "offline" in text:
        return (
            "CLIP model download failed (network/TLS). Ensure internet access for the first run,\n"
            "or use --scorer claude."
        )
    return (
        "CLIP initialization failed. Ensure compatible versions of torch/transformers are installed.\n"
        'Run: python -c "import transformers, torch; print(transformers.__version__, torch.__version__)".\n'
        "Only if that fails, use Python 3.10-3.12."
    )


def score_with_clip(image_path: Path, model=None, processor=None) -> dict:
    """Score a single image using CLIP zero-shot classification."""
    import torch

    if model is None or processor is None:
        model, processor = load_clip_model()

    # Close both the source image and the converted copy promptly. Large batches can
    # otherwise retain file descriptors until garbage collection runs.
    with Image.open(image_path) as source_image, source_image.convert("RGB") as image:
        inputs = processor(
            text=GOOD_PROMPTS + BAD_PROMPTS, images=image, return_tensors="pt", padding=True
        )
    with torch.no_grad():
        outputs = model(**{name: tensor.to(model.device) for name, tensor in inputs.items()})
    logits = outputs.logits_per_image.softmax(dim=1).cpu().numpy()[0]

    good_score = logits[: len(GOOD_PROMPTS)].mean()
    bad_score = logits[len(GOOD_PROMPTS) :].mean()
    combined = float(good_score - bad_score)

    # Map to 0-60 scale to match Claude's total range
    total = max(0, min(60, int(combined * 120 + 30)))

    return {
        "subject_clarity": int(logits[0] * 30 + 3),
        "lighting": int(logits[0] * 20 + 3),
        "color_pop": int(logits[2] * 20 + 3),
        "emotion": int(logits[3] * 20 + 3),
        "scroll_stop": int(combined * 20 + 5),
        "crop_4x5": 5,  # CLIP can't evaluate crop potential
        "total": total,
        "one_line": (
            f"CLIP score: {combined:.3f} "
            f"(cinematic={logits[0]:.2f}, action={logits[1]:.2f}, striking={logits[2]:.2f})"
        ),
    }
