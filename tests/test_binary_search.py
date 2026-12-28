import unittest
from unittest.mock import Mock

from gpu_bridge.sessions.shared import MAX, receive
from gpu_bridge.routing.warm import Job


def frame(data, keys):
    header = b"\0GB1" + len(data).to_bytes(4, "big") + bytes([len(keys)])
    return header + b"".join(bytes([len(k)]) + k for k in keys) + data


def stream(raw, width=65536):
    sock = Mock()
    sock.gettimeout.return_value = 5
    pos = 0

    def read(size):
        nonlocal pos
        chunk = raw[pos:pos + min(size, width)]
        pos += len(chunk)
        return chunk

    sock.recv.side_effect = read
    return sock


class BinarySearch(unittest.TestCase):
    def test_fragmented_and_full(self):
        for data, keys, width in ((b'\xff\n\0{"stop":true}', (b"\0", b"\n", b"\0"), 1),
                                  (b"x" * MAX, (b"x" * 32,) * 16, 65536)):
            raw = frame(data, keys)
            self.assertEqual(receive(stream(raw, width), binary=True),
                             Job("search", data, keys=keys))
            with self.assertRaises(ValueError):
                receive(stream(raw + b"\n"), binary=True)

    def test_reject_bad_frames(self):
        good = frame(b"abc", (b"a",))
        for raw in (b"\0", good.replace(b"GB1", b"GB2"), good[:9], good[:-1],
                    good + b'{"stop":true}\n', frame(b"", (b"x",)),
                    frame(b"x" * (MAX + 1), (b"x",)), frame(b"x", ()),
                    frame(b"x", (b"",)), frame(b"x", (b"x" * 33,)),
                    frame(b"x", (b"x",) * 17)):
            with self.assertRaises(ValueError):
                receive(stream(raw), binary=True)

    def test_requires_eof_and_preserves_json(self):
        sock = stream(b"")
        sock.recv.side_effect = [frame(b"abc", (b"a",)), TimeoutError()]
        with self.assertRaises(TimeoutError):
            receive(sock, binary=True)
        line = b'{"status":true}\n'
        self.assertEqual(receive(stream(line, 1), binary=True), line)
