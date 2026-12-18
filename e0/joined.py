"""Read a verified byte stream without copying or modifying the retained prefix."""

import os


class Joined:
    """Seekable read-only input for tarfile. The split need not be block-aligned."""

    def __init__(self, prefix, suffix):
        self.pos = 0
        self.left = prefix.open("rb")
        try:
            self.right = suffix.open("rb")
        except BaseException:
            self.left.close()
            raise
        self.cut = os.fstat(self.left.fileno()).st_size
        self.size = self.cut + os.fstat(self.right.fileno()).st_size

    def close(self):
        self.left.close()
        self.right.close()

    def tell(self):
        return self.pos

    def seek(self, offset, whence=os.SEEK_SET):
        pos = {os.SEEK_SET: 0, os.SEEK_CUR: self.pos, os.SEEK_END: self.size}[whence] + offset
        if pos < 0:
            raise ValueError("Negative offset")
        self.pos = pos
        return pos

    def read_at(self, offset, n):
        if offset >= self.cut:
            return os.pread(self.right.fileno(), n, offset - self.cut)
        a = min(n, self.cut - offset)
        first = os.pread(self.left.fileno(), a, offset)
        if a == n or len(first) != a:
            return first
        return first + os.pread(self.right.fileno(), n - a, 0)

    def read(self, n=-1):
        data = self.read_at(self.pos, max(0, self.size - self.pos) if n < 0 else n)
        self.pos += len(data)
        return data
