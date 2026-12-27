#!/usr/bin/env python3
"""Renders selected sounds to WAV and draws them, for working on a generator.

usage: preview.py <module> <name prefix or *> <out folder> [--one] [--cols N] [--listen <path to listen binary>]
--listen names what the classifier of macOS takes each sound for; the tool is built from listen.swift.
"""
import importlib
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dsp
import sheet
from registry import SOUNDS


def render(name, v):
    s = SOUNDS[name]
    x = s["fn"](v, dsp.rng(f"{name}.{v}"))
    return dsp.master(x, s["lufs"], s["peak"], s["squeeze"], s["fin"], s["fout"], trimmed=s["trimmed"])


def wav(path, x):
    """16-bit WAV."""
    y = dsp.np.atleast_2d(x)
    d = (dsp.np.clip(y.T, -1, 32767 / 32768) * 32768).round().astype("<i2").tobytes()
    ch = len(y)
    h = b"RIFF" + (36 + len(d)).to_bytes(4, "little") + b"WAVEfmt " + (16).to_bytes(4, "little") + (1).to_bytes(2, "little") + ch.to_bytes(2, "little") \
        + dsp.SR.to_bytes(4, "little") + (dsp.SR * ch * 2).to_bytes(4, "little") + (ch * 2).to_bytes(2, "little") + (16).to_bytes(2, "little") + b"data" + len(d).to_bytes(4, "little")
    open(path, "wb").write(h + d)


if __name__ == "__main__":
    a = sys.argv[1:]
    listen = a.pop(a.index("--listen") + 1) if "--listen" in a else None
    cols = int(a.pop(a.index("--cols") + 1)) if "--cols" in a else 5
    one = "--one" in a
    a = [x for x in a if not x.startswith("--")]
    importlib.import_module(a[0])
    os.makedirs(a[2], exist_ok=True)
    items, paths = [], []
    for name, s in SOUNDS.items():
        if s["module"] == a[0] and (a[1] == "*" or any(name.startswith(p) or name.endswith("." + p) for p in a[1].split(","))):
            for v in range(1 if one else s["count"]):
                x = render(name, v)
                p = os.path.join(a[2], f"{name}_{v + 1}.wav")
                wav(p, x)
                items.append((f"{name} {v + 1}", x))
                paths.append(p)
    sheet.sheet(items, os.path.join(a[2], "sheet.png"), cols)
    print(len(items), "sounds")
    if listen:
        subprocess.run([listen, "--top", "4"] + paths)
