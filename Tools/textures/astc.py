"""Loads astc.c (compiled on first use into the work folder) and wraps it for numpy images."""
import ctypes
import os
import subprocess

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.environ.get("HF_TEXTURE_WORK") or os.path.join(os.environ.get("CLAUDE_JOB_DIR") or os.environ.get("TMPDIR", "/tmp"), "tmp", "textures")
THREADS = 6
_lib = None


def lib():
    global _lib
    if _lib is None:
        src, out = os.path.join(HERE, "astc.c"), os.path.join(WORK, "bin", "libhfastc.dylib")
        if not os.path.exists(out) or os.path.getmtime(out) < os.path.getmtime(src):
            os.makedirs(os.path.dirname(out), exist_ok=True)
            subprocess.run(["clang", "-O3", "-ffast-math", "-Wall", "-shared", "-o", out, src, "-late"], check=True)
        _lib = ctypes.CDLL(out)
    return _lib


def _ptr(a, t=ctypes.c_uint8):
    return a.ctypes.data_as(ctypes.POINTER(t))


def blocks(w, h, b):
    return ((w + b - 1) // b) * ((h + b - 1) // b) * 16


def encode(img, block, weights=(1, 1, 1, 1), alpha=False, quality=1):
    """img: u8 [H,W,4]. Returns the raw blocks as a u8 vector."""
    img = np.ascontiguousarray(img, np.uint8)
    h, w = img.shape[:2]
    out = np.zeros(blocks(w, h, block), np.uint8)
    r = lib().hf_astc_encode(_ptr(img), w, h, block, int(alpha), (ctypes.c_float * 4)(*weights), quality, THREADS, _ptr(out))
    if r:
        raise RuntimeError(f"astc encode failed: {r}")
    return out


def decode(data, w, h, block):
    """Decodes with Apple's library, not with our own code. Returns u8 [H,W,4]."""
    data = np.ascontiguousarray(data, np.uint8)
    out = np.zeros((h, w, 4), np.uint8)
    r = lib().hf_astc_decode(_ptr(data), w, h, block, _ptr(out))
    if r:
        raise RuntimeError(f"astc decode failed: {r}")
    return out


def apple_encode(img, block, alpha=False):
    img = np.ascontiguousarray(img, np.uint8)
    h, w = img.shape[:2]
    out = np.zeros(blocks(w, h, block), np.uint8)
    r = lib().hf_apple_encode(_ptr(img), w, h, block, int(alpha), _ptr(out))
    if r:
        raise RuntimeError(f"apple encode failed: {r}")
    return out


def psnr(a, b, chans=(0, 1, 2)):
    d = a[..., list(chans)].astype(np.float64) - b[..., list(chans)]
    m = (d * d).mean()
    return 99.0 if m == 0 else 10 * np.log10(255 * 255 / m)
