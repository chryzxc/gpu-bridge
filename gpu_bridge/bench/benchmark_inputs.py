"""Deterministic synthetic inputs for CPU benchmark experiments."""

import random

from gpu_bridge.compute.rgba import MAX_BATCH, _validate


def frames(reference, width, height, count, *, seed):
    """Yield varied frames and their exact changed-pixel counts one at a time.

    Each frame changes the first channel of a contiguous, wrapping run of
    pixels. The run length increases across the batch; the seed controls its
    starting location. Neither source screenshots nor GPU resources are used.
    """
    _validate((width, height, reference))
    if type(count) is not int or not 1 <= count <= MAX_BATCH:
        raise ValueError("expected 1 to 32 images")
    rng = random.Random(seed)
    pixels = width * height
    for index in range(count):
        changed_pixels = max(1, (index + 1) * pixels // (count + 1))
        start = rng.randrange(pixels)
        data = bytearray(reference)
        for offset in range(changed_pixels):
            data[((start + offset) % pixels) * 4] ^= 1
        image = bytes(data)
        del data
        yield (width, height, image), changed_pixels
        del image
