"""Exact comparisons of tightly packed, straight-alpha RGBA8 images."""


def compare_batch(reference, candidates):
    pixels = reference[2]
    return [sum(pixels[i:i+4] != data[i:i+4] for i in range(0, len(pixels), 4))
            for _, _, data in candidates]
