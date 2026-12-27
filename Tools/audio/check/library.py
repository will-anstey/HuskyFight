#!/usr/bin/env python3
"""Measures the finished files in Assets/audio, as the engine reads them, and names what is out of line.

usage: library.py [--all]        --all prints the numbers of every sound instead of the summary

For each take: peak, DC, how it starts and ends, and how loud it is. For each sound: how far its variations are apart. For each loop:
whether end and start fit together in the encoded file. Names in bank.json without a file, and files without a name, are reported too.
"""
import collections
import json
import pathlib
import subprocess
import sys
import tempfile

import numpy as np

HERE = pathlib.Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent.parent))
import dsp

OUT = HERE.parents[3] / "Assets" / "audio"
bank = json.loads((OUT / "bank.json").read_text())
found, faults = {}, collections.defaultdict(list)


def decode(name):
    """Samples as (channels, frames)."""
    if name not in found:
        with tempfile.TemporaryDirectory() as t:
            subprocess.run(["afconvert", "-f", "WAVE", "-d", "LEF32", str(OUT / name), f"{t}/x.wav"], check=True)
            d = pathlib.Path(f"{t}/x.wav").read_bytes()
        i, ch = 12, 1
        while i + 8 <= len(d):
            k, n = d[i:i + 4], int.from_bytes(d[i + 4:i + 8], "little")
            if k == b"fmt ":
                ch = int.from_bytes(d[i + 10:i + 12], "little")
                assert int.from_bytes(d[i + 12:i + 16], "little") == 48000, name
            elif k == b"data":
                found[name] = np.frombuffer(d[i + 8:i + 8 + n], "<f4").reshape(-1, ch).T.astype(float)
                break
            i += 8 + n + (n & 1)
    return found[name]


def seam(x):
    """The jump in slope where the end meets the start, against the usual and the largest one inside."""
    y = np.concatenate([x[:, -2000:], x[:, :2000]], 1)
    b = np.abs(np.diff(y, 2, axis=1)).max(0)
    at = b[1990:2010].max()
    return at / (np.sqrt(np.mean(b ** 2)) + 1e-9), at / (b.max() + 1e-12)


rows = []
for name, s in sorted(bank["sounds"].items()):
    levels, loop = [], s.get("loop", False)
    for i, t in enumerate(s["takes"]):
        full = decode(t["file"])
        x = full[:, t["start"]:t["start"] + t["frames"]]
        who = f"{name}.{i}"
        if x.shape[1] != t["frames"]:
            faults["shorter than bank.json says"].append(who)
            continue
        peak, dc = 20 * np.log10(np.abs(x).max() + 1e-9), np.abs(x.mean(1)).max()
        raw = s["class"] == "space"
        if peak > -0.05 and not raw:
            faults["peak above -0.05 dBFS"].append(f"{who} {peak:.2f}")
        if dc > 0.002 and x.shape[1] > 4800:
            faults["DC"].append(f"{who} {dc:.4f}")
        if raw:
            continue
        # As the engine plays it: with the gain of the take, at the reference distance.
        played = peak + t["gain"]
        if loop:
            level = -0.691 + 10 * np.log10((np.atleast_2d(dsp.kweight(x, circ=True)) ** 2).mean(1).sum())
            if s.get("stream"):                          # the engine blends the start in, see Stream.fill
                after = full[:, t["start"] + t["frames"]:][:, :1024]
                off = 10 * np.log10(((after - x[:, :1024]) ** 2).mean() / ((x[:, :1024] ** 2).mean() + 1e-12) + 1e-12)
                if after.shape[1] < 1024 or off > -12:
                    faults["the file does not go on like its start"].append(f"{who} {off:.0f} dB")
                u = (np.arange(1024) + 0.5) / 1024
                x = np.concatenate([after * (1 - u) + x[:, :1024] * u, x[:, 1024:]], 1)
            a, b = seam(x)
            if a > 6 and b > 0.9:
                faults["the loop does not close"].append(f"{who} {a:.1f} times the usual bend")
        else:
            level = dsp.loudness(x)
            first, last = np.abs(x[:, :3]).max(), np.abs(x[:, -3:]).max()
            top = np.abs(x).max()
            if max(first, last) > 0.02 * top and s["class"] != "stinger":
                faults["does not start or end at zero"].append(f"{who} {first / top:.3f} {last / top:.3f}")
            on = np.nonzero(np.abs(x).max(0) > top * 0.1)[0]
            if on[0] > 0.12 * 48000 and "charge" not in name and s["class"] != "music" and not (name.startswith("door.") and name.endswith(".close")):
                faults["comes late (over 120 ms to a tenth of its peak)"].append(f"{who} {on[0] / 48:.0f} ms")
            tail = np.sqrt((x[:, -480:] ** 2).mean()) / top
            if tail > 0.03:
                faults["cut off at the end"].append(f"{who} {20 * np.log10(tail):.0f} dB")
        levels.append(level + t["gain"])
        rows.append((who, x.shape[1] / 48000, played, level + t["gain"], s["level"]))
    if len(levels) > 1 and max(levels) - min(levels) > 0.6:
        faults["variations differ in loudness"].append(f"{name} {max(levels) - min(levels):.1f} dB")
    if levels and s["class"] not in ("music", "stinger") and abs(np.mean(levels) - s["level"]) > 0.7:
        faults["not as loud as bank.json says"].append(f"{name} {np.mean(levels):.1f} instead of {s['level']}")

used = {t["file"] for s in bank["sounds"].values() for t in s["takes"]} | {"bank.json"}
faults["files that nothing uses"] += sorted(p.name for p in OUT.iterdir() if p.name not in used)
if "--all" in sys.argv:
    for r in rows:
        print(f"{r[0]:30s} {r[1]:6.2f} s  peak {r[2]:6.1f}  loudness {r[3]:6.1f} (wanted {r[4]:6.1f})")
size = sum(p.stat().st_size for p in OUT.iterdir())
print(f"{len(bank['sounds'])} sounds, {len(rows)} takes, {sum(r[1] for r in rows) / 60:.1f} minutes, {size / 1e6:.1f} MB")
bad = 0
for k, v in faults.items():
    if v:
        bad += 1
        print(f"  {k}: {len(v)}: " + ", ".join(v[:14]) + (" ..." if len(v) > 14 else ""))
print("nothing is out of line" if not bad else f"{bad} kinds of faults")
sys.exit(bad != 0)
