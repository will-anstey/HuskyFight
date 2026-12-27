"""HFA1 container reader and writer. Works in system Python and in Blender's Python (needs numpy).

write("a.hfa", "mesh", {"name": "a"}, {"position": np.float32 array of shape (N, 3)})
"""
import json
import os
import struct

import numpy as np

_TYPES = {"f32": "<f4", "f16": "<f2", "u8": "u1", "i8": "i1", "u16": "<u2", "i16": "<i2", "u32": "<u4", "i32": "<i4"}
_NAMES = {np.dtype(v): k for k, v in _TYPES.items()}


def _pad(n, a=256):
    return (n + a - 1) & ~(a - 1)


def write(path, kind, meta, arrays):
    items = []
    for name, a in arrays.items():
        a = np.ascontiguousarray(a)
        if a.dtype not in _NAMES:
            raise TypeError(f"{name}: unsupported dtype {a.dtype}; convert it explicitly")
        if a.dtype.kind == "f" and not np.isfinite(a).all():
            raise ValueError(f"{name}: contains NaN or infinity")
        items.append((name, a))

    def header(base):
        off, table = base, {}
        for name, a in items:
            table[name] = {"type": _NAMES[a.dtype], "shape": list(a.shape), "offset": off, "length": a.nbytes}
            off += _pad(a.nbytes)
        return json.dumps({"kind": kind, "meta": meta, "arrays": table}, separators=(",", ":"), allow_nan=False).encode()

    base = 256
    js = header(base)
    while 16 + len(js) > base:
        base = _pad(16 + len(js) + 64)
        js = header(base)
    js += b" " * (base - 16 - len(js))
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(b"HFA1" + struct.pack("<III", len(js), 1, 0) + js)
        for _, a in items:
            f.write(a.tobytes())
            f.write(b"\0" * (_pad(a.nbytes) - a.nbytes))
    os.replace(tmp, path)


def read(path):
    """Returns (kind, meta, {name: array})."""
    with open(path, "rb") as f:
        blob = f.read()
    if blob[:4] != b"HFA1":
        raise ValueError(f"{path}: not an HFA1 file")
    n = struct.unpack_from("<I", blob, 4)[0]
    h = json.loads(blob[16:16 + n])
    out = {}
    for name, a in h["arrays"].items():
        count = int(np.prod(a["shape"])) if a["shape"] else 1
        out[name] = np.frombuffer(blob, _TYPES[a["type"]], count, a["offset"]).reshape(a["shape"])
    return h["kind"], h["meta"], out
