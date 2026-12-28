"""Bounded application interfaces. No listeners, file paths or commands from clients."""

import io
import json
import math
import sys
from itertools import islice

from gpu_bridge.routing.warm import MAX, Router, discover


def png(w, h, rgba):
    from PIL import Image

    if not (0 < w <= 65535 and 0 < h <= 65535 and w * h * 4 == len(rgba) <= MAX):
        raise ValueError("size")
    out = io.BytesIO()
    Image.frombytes("RGBA", (w, h), rgba).save(out, format="PNG")
    return out.getvalue()


def decode(blob):
    from PIL import Image

    if not 0 < len(blob) <= 2 * MAX:
        raise ValueError("compressed size")
    with Image.open(io.BytesIO(blob), formats=["PNG"]) as im:
        if im.width * im.height * 4 > MAX or im.n_frames != 1:
            raise ValueError("image limit")
        return im.size, im.convert("RGBA").tobytes()


def screenshot(left, right):
    size, a = decode(left)
    other, b = decode(right)
    if size != other:
        raise ValueError("dimensions")
    return discover("screenshot", a, b)


def frames(router, stream, dims):
    source = iter(stream)
    while batch := list(islice(source, 4)):
        futures = [
            router.submit(discover("frame", frame, dims=dims), source="video")
            for frame in batch
        ]
        for f in futures:
            yield f.result()


def _unique_fields(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate field")
    return obj


def _reject_constant(_value):
    # The default decoder accepts NaN and signed infinities outside strings.
    raise ValueError("invalid JSON number")


def _finite_float(token):
    # A syntactically valid exponent can still decode to infinity.
    value = float(token)
    if not math.isfinite(value):
        raise ValueError("JSON number out of range")
    return value


def decode_request(line):
    # The wire format is UTF-8. Passing bytes straight to json.loads also
    # accepts UTF-16/32, whose framing does not match byte-delimited pipes.
    if isinstance(line, (bytes, bytearray)):
        line = line.decode("utf-8")
    obj = json.loads(
        line, object_pairs_hook=_unique_fields, parse_constant=_reject_constant,
        parse_float=_finite_float,
    )
    if type(obj) is not dict:
        raise ValueError("expected object")
    return obj


def parse_job(line):
    return parse_object(decode_request(line))


def parse_object(obj):
    if type(obj) is not dict or set(obj) - {
        "op",
        "data",
        "other",
        "keys",
        "dims",
        "source",
    }:
        raise ValueError()
    keys = obj.get("keys", [])
    dims = obj.get("dims", [])
    if type(keys) != list or len(keys) > 16 or type(dims) != list or len(dims) > 4:
        raise ValueError()
    job = discover(
        obj["op"],
        bytes.fromhex(obj["data"]),
        bytes.fromhex(obj.get("other", "")),
        tuple(bytes.fromhex(k) for k in keys),
        tuple(dims),
    )
    source = obj.get("source", "stdio")
    if type(source) is not str or not 1 <= len(source) <= 64:
        raise ValueError("source")
    return job, source


def request(router, line):
    job, source = parse_job(line)
    result = router.submit(job, source=source).result()
    return {"hex": result.hex()} if type(result) is bytes else {"result": result}


def serve(router, stream, out):
    for _ in range(256):
        line = stream.readline(4 * MAX + 4097)
        if not line:
            return
        if len(line) > 4 * MAX + 4096:
            print('{"error":"too large"}', file=out, flush=True)
            return
        try:
            reply = request(router, line)
        except Exception:  # noqa: BLE001 - isolate individual request errors
            reply = {"error": "invalid request"}
        print(json.dumps(reply), file=out, flush=True)


if __name__ == "__main__":
    with Router() as router:
        serve(router, sys.stdin.buffer, sys.stdout)
