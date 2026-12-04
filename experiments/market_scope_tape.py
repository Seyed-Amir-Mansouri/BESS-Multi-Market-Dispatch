"""Reduce archive parsing to the mainland rows used by the existing tape reader."""

from collections import OrderedDict
from io import BytesIO

from bess_optimizer.continuous import SPAIN


class MainlandArchive:
    def __init__(self, book):
        self.book = book
        self.recent = OrderedDict()

    def open(self, name):
        if name not in self.recent:
            self.recent[name] = self.read_session(name)
            if len(self.recent) > 2:
                self.recent.popitem(last=False)
        else:
            self.recent.move_to_end(name)
        return BytesIO(self.recent[name])

    def read_session(self, name):
        zone = SPAIN.encode("ascii")
        with self.book.open(name) as source:
            header = [source.readline() for _ in range(3)]
            if not header[2].startswith(b"Fecha;Contrato;"):
                return b"".join(header) + source.read()
            retained = bytearray(b"".join(header))
            previous = source.readline()
            for row in source:
                if b'"' in previous:
                    # Preserve unusual quoted records for the original CSV parser.
                    retained.extend(previous)
                elif zone in previous:
                    fields = previous.split(b";", 8)
                    if len(fields) < 9 or fields[4] == fields[7] == zone:
                        retained.extend(previous)
                previous = row
            retained.extend(previous)
        return bytes(retained)
