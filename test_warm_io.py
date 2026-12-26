import io
import json
import unittest

from warm import Router, native
from warm_io import frames, png, screenshot, serve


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
