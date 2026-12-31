"""Bounded read-only window over an immutable regular file and a borrowed pool."""
import os
import stat
from collections import OrderedDict


class Pages:
    def __init__(self, pool, file, page_size=65536):
        if type(page_size) is not int or not 4096 <= page_size <= 1 << 20:
            raise ValueError('page size')
        self.pool, self.size = pool, page_size
        self.tickets = OrderedDict()
        self.fd = os.dup(file.fileno())
        try:
            self.version = self._version()
        except BaseException:
            self.close()
            raise

    def _version(self):
        if self.fd is None:
            raise ValueError('closed')
        s = os.fstat(self.fd)
        if not stat.S_ISREG(s.st_mode):
            raise ValueError('regular file required')
        return s.st_size, s.st_mtime_ns, s.st_ctime_ns

    def _check(self):
        if self._version() != self.version:
            raise ValueError('source changed')

    def _page(self, start):
        length = min(self.size, self.version[0] - start)

        def load():
            data = os.pread(self.fd, length, start)
            if len(data) != length:
                raise ValueError('short read')
            return data

        ticket = self.tickets.get(start)
        if ticket is not None:
            self.tickets.move_to_end(start)
            return self.pool.read(ticket, load)
        data = load()
        ticket = self.pool.store(data)
        if ticket is not None:
            self.tickets[start] = ticket
            if len(self.tickets) > 256:
                self.tickets.popitem(last=False)
        return data

    def read(self, offset, length):
        self._check()
        if (type(offset) is not int or type(length) is not int or offset < 0
                or not 0 <= length <= 1 << 20 or offset + length > self.version[0]):
            raise ValueError('range')
        result = bytearray()
        while len(result) < length:
            pos = offset + len(result)
            index = pos % self.size
            result.extend(self._page(pos - index)[index:index + length - len(result)])
        self._check()
        return bytes(result)

    def close(self):
        self.tickets.clear()
        if self.fd is not None:
            fd, self.fd = self.fd, None
            os.close(fd)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
