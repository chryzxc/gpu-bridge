import io
import json
import unittest

from gpu_bridge.routing.warm import Router, native
from gpu_bridge.routing.warm_io import frames, png, screenshot, serve


class Adapters(unittest.TestCase):
    def test_clients(self):
        stream = io.BytesIO(
            b'{"source":"cli","op":"bytes","data":"0102"}\n{"source":"node","op":"text","data":"616161","keys":["6161"]}\n{}\n'
        )
        out = io.StringIO()
        with Router() as r:
            serve(r, stream, out)
        self.assertEqual(
            [json.loads(x) for x in out.getvalue().splitlines()],
            [{"result": 3}, {"result": [2]}, {"error": "invalid request"}],
        )

    def test_byte_frames_require_utf8_without_encoding_autodetection(self):
        from gpu_bridge.routing.warm_io import decode_request

        text = '{"source":"π"}'
        for container in (bytes, bytearray):
            self.assertEqual(decode_request(container(text.encode())), {"source": "π"})
            for encoding in ("utf-16", "utf-16-le", "utf-32", "utf-8-sig"):
                with self.subTest(encoding=encoding), self.assertRaises(ValueError):
                    decode_request(container(text.encode(encoding)))

    def test_media(self):
        a = png(2, 2, bytes(range(16)))
        b = png(2, 2, bytes(16))
        self.assertEqual(native(screenshot(a, b)), 4)
        with self.assertRaises(ValueError):
            screenshot(a, png(1, 4, bytes(16)))
        with Router() as r:
            self.assertEqual(
                list(frames(r, [bytes(range(16)), bytes(16)], (2, 2, 1, 1))),
                [bytes(range(4)), bytes(4)],
            )
