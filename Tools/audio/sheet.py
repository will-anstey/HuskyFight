#!/usr/bin/env python3
"""Draws waveforms and spectrograms of sounds on one contact sheet, with their measurements.

usage: sheet.py out.png [--cols N] [--seconds S] [--big] file.wav|caf|m4a ...
Each panel: waveform on top, spectrogram below (40 Hz to 20 kHz on a log axis, 90 dB range).
"""
import os
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dsp

STOPS = np.array([(0, 0, 4), (28, 16, 68), (79, 18, 123), (129, 37, 129), (181, 54, 122), (229, 80, 100), (251, 135, 97),
                  (254, 194, 135), (252, 253, 191)], float)
LUT = np.stack([np.interp(np.linspace(0, 8, 256), range(9), STOPS[:, c]) for c in range(3)], 1).astype(np.uint8)


def read_wav(path):
    d = open(path, "rb").read()
    i, fmt = 12, None
    while i + 8 <= len(d):
        k, n = d[i:i + 4], int.from_bytes(d[i + 4:i + 8], "little")
        if k == b"fmt ":
            fmt = np.frombuffer(d[i + 8:i + 24], "<u2")
            sr = int.from_bytes(d[i + 12:i + 16], "little")
        elif k == b"data":
            raw = d[i + 8:i + 8 + n]
            tag, ch, bits = int(fmt[0]), int(fmt[1]), int(fmt[7])
            if tag == 0xFFFE:
                tag = 3 if bits == 32 else 1
            if tag == 3:
                x = np.frombuffer(raw, "<f4").astype(float)
            elif bits == 16:
                x = np.frombuffer(raw, "<i2") / 32768.0
            elif bits == 24:
                b = np.frombuffer(raw[:len(raw) // 3 * 3], np.uint8).reshape(-1, 3).astype(np.int32)
                x = ((b[:, 0] | b[:, 1] << 8 | b[:, 2] << 16) ^ 0x800000) / 8388608.0 - 1.0
            else:
                raise ValueError(f"{path}: {bits} bit")
            x = x[:len(x) // ch * ch].reshape(-1, ch).T
            return (x[0] if ch == 1 else x), sr
        i += 8 + n + (n & 1)
    raise ValueError(f"{path}: no data")


def load(path):
    """Any format that Core Audio can read, as float64 at 48 kHz."""
    if path.endswith(".wav"):
        x, sr = read_wav(path)
    else:
        with tempfile.TemporaryDirectory() as d:
            w = os.path.join(d, "x.wav")
            subprocess.run(["afconvert", "-f", "WAVE", "-d", "LEF32", path, w], check=True)
            x, sr = read_wav(w)
    return dsp.resample(x, sr) if sr != dsp.SR else x


def spectrogram(x, width, height, lo=40, hi=20000, rng=90):
    m = x if x.ndim == 1 else x.mean(0)
    win = 2048 if len(m) > dsp.SR // 2 else 1024
    pad = np.concatenate([np.zeros(win // 2), m, np.zeros(win)])
    w = np.hanning(win)
    f = np.geomspace(lo, hi, height)
    b = f * win / dsp.SR
    out = np.zeros((height, width))
    step = len(m) / width
    sub = max(1, min(6, int(np.ceil(step / (win / 4)))))
    for s in range(sub):
        at = ((np.arange(width) + s / sub) * step).astype(int)
        S = np.abs(np.fft.rfft(pad[at[:, None] + np.arange(win)] * w, axis=1)) / (w.sum() / 2)
        i = np.minimum(b.astype(int), win // 2 - 1)
        fr = b - i
        P = S[:, i] * (1 - fr) + S[:, i + 1] * fr
        hi_b = np.minimum((b * (hi / lo) ** (1 / height)).astype(int) + 1, win // 2)   # strongest bin in each row
        for j in np.nonzero(hi_b - i > 1)[0]:
            P[:, j] = S[:, i[j]:hi_b[j] + 1].max(1)
        out = np.maximum(out, P.T)
    return np.clip((dsp.todb(out[::-1]) + rng) / rng, 0, 1)


def describe(x):
    """Numbers that say whether a sound is what it should be."""
    m = x if x.ndim == 1 else x.mean(0)
    s = np.abs(np.fft.rfft(m, dsp.fast_len(len(m)))) ** 2
    f = np.fft.rfftfreq(dsp.fast_len(len(m)), 1 / dsp.SR)
    tot = s.sum() + 1e-20
    e = np.cumsum(m * m)
    bands = [10 * np.log10(s[(f >= a) & (f < b)].sum() / tot + 1e-9) for a, b in
             ((20, 120), (120, 500), (500, 2000), (2000, 6000), (6000, 20000))]
    return dict(seconds=x.shape[-1] / dsp.SR, peak=float(dsp.todb(np.abs(x).max())), lufs=float(dsp.loudness(x)),
                dc=float(abs(m.mean())), centroid=float((s * f).sum() / tot), bands=[round(float(b), 1) for b in bands],
                ends=(float(np.abs(x[..., 0]).max()), float(np.abs(x[..., -1]).max())),
                half=float(np.searchsorted(e, e[-1] * 0.9) / dsp.SR))


def sheet(items, out, cols=5, big=False, seconds=None):
    """items is a list of (label, samples)."""
    pw, wh, sh = (700, 90, 300) if big else (300, 46, 130)
    ph = wh + sh + 30
    rows = (len(items) + cols - 1) // cols
    im = Image.new("RGB", (cols * (pw + 6) + 6, rows * (ph + 6) + 6), (24, 26, 30))
    dr = ImageDraw.Draw(im)
    font = ImageFont.load_default(11)
    for k, (label, x) in enumerate(items):
        ox, oy = 6 + (k % cols) * (pw + 6), 6 + (k // cols) * (ph + 6)
        d = describe(x)
        if seconds:
            x = dsp.pad(x, dsp.N(seconds))
        dr.text((ox, oy), label, fill=(255, 255, 255), font=font)
        dr.text((ox, oy + 13), f"{d['seconds']:.2f}s pk{d['peak']:.1f} L{d['lufs']:.1f} c{d['centroid']:.0f} "
                + "/".join(f"{b:.0f}" for b in d["bands"]), fill=(150, 200, 255), font=font)
        m = x if x.ndim == 1 else x[0]
        e = np.linspace(0, len(m), pw + 1).astype(int)
        mid = oy + 28 + wh // 2
        for c in range(pw):
            s = m[e[c]:max(e[c] + 1, e[c + 1])]
            dr.line([(ox + c, mid - s.max() * wh / 2), (ox + c, mid - s.min() * wh / 2)], fill=(120, 220, 160))
        sp = LUT[(spectrogram(x, pw, sh) * 255).astype(np.uint8)]
        im.paste(Image.fromarray(sp), (ox, oy + 28 + wh))
        for hz in (100, 1000, 10000):
            y = oy + 28 + wh + sh * (1 - np.log(hz / 40) / np.log(500))
            dr.line([(ox, y), (ox + 5, y)], fill=(255, 255, 255))
        L = x.shape[-1] / dsp.SR
        st = next(s for s in (0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 20) if L / s <= 12)
        for j in range(1, int(L / st) + 1):
            dr.line([(ox + j * st / L * pw, oy + 28 + wh - 3), (ox + j * st / L * pw, oy + 28 + wh + 3)], fill=(255, 255, 255))
    im.save(out)


if __name__ == "__main__":
    a = sys.argv[1:]
    opt = lambda k, d: type(d)(a.pop(a.index(k) + 1)) if k in a else d
    cols, sec = opt("--cols", 5), opt("--seconds", 0.0)
    big = "--big" in a
    a = [x for x in a if not x.startswith("--")]
    sheet([(os.path.splitext(os.path.basename(p))[0], load(p)) for p in a[1:]], a[0], cols, big, sec or None)
    print("wrote", a[0], len(a) - 1, "sounds")
