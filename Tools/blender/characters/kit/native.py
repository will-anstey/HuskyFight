"""numpy interface to native.c, which is compiled on first use."""
import ctypes as C
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import paths

_lib = None


def lib():
    global _lib
    if _lib is None:
        src, out = os.path.join(HERE, "native.c"), os.path.join(paths.CACHE, "libhfchar.dylib")
        if not os.path.exists(out) or os.path.getmtime(out) < os.path.getmtime(src):
            subprocess.run(["clang", "-O3", "-ffast-math", "-fno-finite-math-only", "-shared", "-o", out, src], check=True)
        _lib = C.CDLL(out)
        _lib.bvh_build.restype = C.c_void_p
    return _lib


def f32(a):
    return np.ascontiguousarray(a, np.float32)


def p(a, t=C.c_float):
    return a.ctypes.data_as(C.POINTER(t))


class BVH:
    def __init__(self, v, t):
        self.v, self.t = f32(v), np.ascontiguousarray(t, np.int32)
        self.h = C.c_void_p(lib().bvh_build(p(self.v), p(self.t, C.c_int), len(self.t)))

    def __del__(self):
        if getattr(self, "h", None):
            lib().bvh_free(self.h)

    def cast(self, o, d, tmax, facing=False):
        """Nearest hit of every ray: (distance, triangle or -1, barycentric weights [N,3])."""
        o, d = f32(o), f32(d)
        n = len(o)
        tm = f32(np.broadcast_to(np.asarray(tmax, np.float32), (n,)))
        t, uv, tri = np.zeros(n, np.float32), np.zeros((n, 2), np.float32), np.zeros(n, np.int32)
        lib().bvh_cast(self.h, C.c_long(n), p(o), p(d), p(tm), int(facing), p(t), p(uv), p(tri, C.c_int))
        return t, tri, np.stack([1 - uv[:, 0] - uv[:, 1], uv[:, 0], uv[:, 1]], 1)

    def nearest(self, x, limit=1.0):
        x = f32(x)
        n = len(x)
        d, uv, tri = np.zeros(n, np.float32), np.zeros((n, 2), np.float32), np.zeros(n, np.int32)
        lib().bvh_nearest(self.h, C.c_long(n), p(x), C.c_float(limit), p(d), p(uv), p(tri, C.c_int))
        return d, tri, np.stack([1 - uv[:, 0] - uv[:, 1], uv[:, 0], uv[:, 1]], 1)

    def ao(self, x, n, rays=48, radius=0.15, bias=0.0012):
        x, n = f32(x), f32(n)
        out = np.zeros(len(x), np.float32)
        lib().bvh_ao(self.h, C.c_long(len(x)), p(x), p(n), rays, C.c_float(radius), C.c_float(bias), p(out))
        return out


def raster(size, uv):
    """uv [T,3,2] in pixels with y down. Returns triangle index (-1 empty) and barycentric weights as images."""
    uv = f32(uv)
    tri, b = np.zeros((size, size), np.int32), np.zeros((size, size, 2), np.float32)
    lib().raster(size, size, len(uv), p(uv), p(tri, C.c_int), p(b))
    return tri, np.concatenate([1 - b.sum(2, keepdims=True), b], 2)


def spread(mask, margin):
    """For every pixel the flat index of the nearest covered pixel within a margin, else -1."""
    m = np.ascontiguousarray(mask, np.uint8)
    out = np.zeros(m.shape, np.int32)
    lib().spread(m.shape[1], m.shape[0], p(m, C.c_uint8), margin, p(out, C.c_int))
    return out


def noise(x, freq, octaves=4, gain=0.5, seed=0):
    x = f32(x if np.shape(x)[1] == 3 else np.concatenate([x, np.zeros((len(x), 1), np.float32)], 1))
    out = np.zeros(len(x), np.float32)
    lib().noise3(C.c_long(len(x)), p(x), C.c_float(freq), octaves, C.c_float(gain), C.c_uint32(seed), 0, p(out))
    return out


def cells(x, freq, seed=0):
    """Distance to the nearest random point, gap to the second nearest, random value of the cell. In units of 1/freq."""
    x = f32(x if np.shape(x)[1] == 3 else np.concatenate([x, np.zeros((len(x), 1), np.float32)], 1))
    out = np.zeros((len(x), 3), np.float32)
    lib().noise3(C.c_long(len(x)), p(x), C.c_float(freq), 1, C.c_float(0.5), C.c_uint32(seed), 1, p(out))
    return out[:, 0], out[:, 1], out[:, 2]


def segments(x, seg, reach):
    """Distance from 2D points to line segments [M,6]: x0 y0 x1 y1, length before the segment, half width.
    Returns distance (1e9 beyond reach), position along the line, segment index."""
    x, seg = f32(x), f32(seg)
    d, a, i = np.full(len(x), 1e9, np.float32), np.zeros(len(x), np.float32), np.full(len(x), -1, np.int32)
    if len(seg):
        lib().segments(C.c_long(len(x)), p(x), C.c_long(len(seg)), p(seg), C.c_float(reach), p(d), p(a), p(i, C.c_int))
    return d, a, i


def polyline(points, closed=False, width=0.0, start=0.0):
    """Segments of one line for segments()."""
    q = np.asarray(points, float)
    if closed:
        q = np.concatenate([q, q[:1]])
    d = np.linalg.norm(np.diff(q, axis=0), axis=1)
    s = start + np.concatenate([[0], np.cumsum(d)[:-1]])
    w = np.broadcast_to(np.asarray(width, float), (len(d),))
    return np.concatenate([q[:-1], q[1:], s[:, None], w[:, None]], 1)
