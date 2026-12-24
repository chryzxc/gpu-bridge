"""Exact comparisons of tightly packed, straight-alpha RGBA8 images."""

from operator import ne
from struct import calcsize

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
    """Count an iterable incrementally; return results only after full validation."""
    _validate(reference)
    try:
        images = iter(candidates)
    except TypeError:
        raise ValueError("expected 1 to 32 images") from None
    results = []
    for image in images:
        if len(results) == MAX_BATCH:
            raise ValueError("expected 1 to 32 images")
        _validate(image)
        if image[:2] != reference[:2]:
            raise ValueError("dimensions differ")
        results.append(_count(reference[2], image[2]))
        del image
    if not results:
        raise ValueError("expected 1 to 32 images")
    return results


def _count(left, right):
    if left == right:
        return 0
    if calcsize('I') != 4:
        return sum(left[i:i+4] != right[i:i+4] for i in range(0, len(left), 4))
    # Equality of four bytes is independent of native byte order.
    a, b = memoryview(left).cast('I'), memoryview(right).cast('I')
    total = 0
    for i in range(0, len(left), 4096):
        if left[i:i+4096] != right[i:i+4096]:
            j = i // 4
            total += sum(map(ne, a[j:j+1024], b[j:j+1024]))
    return total
