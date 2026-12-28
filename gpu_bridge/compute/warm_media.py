"""Small trusted lossless video fixtures; no paths or network inputs."""

import subprocess

from gpu_bridge.routing.warm import MAX
from gpu_bridge.routing.warm_io import frames


def transcode(args, data):
    return subprocess.check_output(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-threads",
            "1",
            "-filter_threads",
            "1",
            "-protocol_whitelist",
            "pipe",
            *args,
            "pipe:1",
        ],
        input=data,
        timeout=5,
    )


def video(router, clip, dims, count, fps):
    w, h, x, y = dims
    if (
        any(type(n) is not int or not 1 <= n <= 4096 for n in dims)
        or type(count) is not int
        or not 1 <= count <= 32
        or type(fps) is not int
        or not 1 <= fps <= 120
        or type(clip) is not bytes
        or not 0 < len(clip) <= 4 * MAX
        or max(w * h, x * y) * 4 > MAX
        or max(w * h, x * y) * count > MAX
    ):
        raise ValueError("clip limit")
    raw = transcode(
        [
            "-f",
            "matroska",
            "-i",
            "pipe:0",
            "-map",
            "0:v:0",
            "-vf",
            f"scale={w}:{h}:flags=neighbor",
            "-frames:v",
            str(count + 1),
            "-pix_fmt",
            "rgba",
            "-f",
            "rawvideo",
        ],
        clip,
    )
    stride = w * h * 4
    if len(raw) != count * stride:
        raise ValueError("frame count")
    scaled = b"".join(
        frames(router, (raw[i : i + stride] for i in range(0, len(raw), stride)), dims)
    )
    return transcode(
        [
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgba",
            "-s",
            f"{x}x{y}",
            "-r",
            str(fps),
            "-i",
            "pipe:0",
            "-c:v",
            "ffv1",
            "-threads",
            "1",
            "-f",
            "matroska",
        ],
        scaled,
    )
