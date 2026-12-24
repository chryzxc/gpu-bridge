"""Exact comparisons of tightly packed, straight-alpha RGBA8 images."""

MAX_PIXELS = 4096 * 4096
MAX_BATCH = 32


def _validate(image):
    if type(image) is not tuple or len(image) != 3:
        raise ValueError("expected (width, height, bytes)")
    w, h, data = image
    if (type(w) is not int or type(h) is not int or h <= 0
            or not 0 < w <= MAX_PIXELS // h):
        raise ValueError("invalid dimensions")
    if type(data) is not bytes or len(data) != w * h * 4:
        raise ValueError("invalid RGBA8 buffer")


def compare_batch(reference, candidates):
    """Validate the entire batch before counting. Never copy image buffers."""
    _validate(reference)
    if type(candidates) not in (tuple, list) or not 1 <= len(candidates) <= MAX_BATCH:
        raise ValueError("expected 1 to 32 images")
    batch = tuple(candidates)
    for image in batch:
        _validate(image)
        if image[:2] != reference[:2]:
            raise ValueError("dimensions differ")
    pixels = reference[2]
    return [sum(pixels[i:i+4] != data[i:i+4] for i in range(0, len(pixels), 4))
            for _, _, data in batch]
