#!/usr/bin/env python3
"""Makes everything in Assets/audio: renders each sound, masters it, encodes it and writes bank.json for the engine.

usage: build.py [group ...] [--cache folder] [--samples folder] [--jobs N]
groups: weapons foley rink world glass transit feedback ambience spaces music (default: all)

Short sounds of one group share a pack (16-bit, lossless ALAC in a CAF) that the engine loads into memory. Ambience and
music are AAC files played from disk. Loops are lossless where they are short; the streamed ones carry a little of
their own end before the start and of their start after the end, so the engine can jump at a point where the codec has
settled. Groups that are not named keep their entries in bank.json. The music needs the CC0 recordings of
samples.json: without --samples they are downloaded for the build and deleted again.
"""
import argparse
import functools
import hashlib
import importlib
import json
import multiprocessing
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import time

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE.parent.parent / "Assets" / "audio"
sys.path.insert(0, str(HERE))
GROUPS = ("weapons", "foley", "rink", "world", "glass", "transit", "feedback", "ambience", "spaces", "music")
LEAD = 8192          # frames of context around a streamed loop
GAP = 256            # silence between the sounds of a pack
RATE = {"music": 160000, "ambience": 112000}


@functools.lru_cache(None)
def sources(module):
    """The text of a module and of every module of ours that it imports."""
    s = (HERE / f"{module}.py").read_text()
    for m in sorted(set(re.findall(r"^(?:from|import) (\w+)", s, re.M))):
        if (HERE / f"{m}.py").exists() and m != "registry":
            s += sources(m)
    return s


def master_loop(x, lufs, peak, squeeze):
    """Like dsp.master for something endless: filters and limiter wrap around, and the level is the average."""
    import numpy as np
    import dsp
    x = dsp.hp(x, 22, 2, circ=True)
    now = -0.691 + 10 * np.log10((np.atleast_2d(dsp.kweight(x, circ=True)) ** 2).mean(1).sum())
    x = x * dsp.db(lufs - now)
    over = dsp.todb(np.abs(x).max()) - peak
    if over > squeeze:
        x = x * dsp.db(squeeze - over)
    return dsp.limit(x, dsp.db(peak - 0.2), circ=True)


def take(job):
    """Renders one variation to 16 bits, or finds it in the cache. Returns (name, v, path, channels, frames, measured loudness)."""
    name, v, cache = job
    import numpy as np
    import dsp
    from registry import SOUNDS
    s = SOUNDS[name]
    settings = json.dumps([s[k] for k in ("lufs", "peak", "squeeze", "fin", "fout", "trimmed")] + [s["meta"]], sort_keys=True, default=str)
    key = hashlib.sha1((sources(s["module"]) + settings).encode()).hexdigest()[:12]
    path = pathlib.Path(cache) / f"{name}.{v}.{key}.npy"
    if not path.exists():
        x = np.asarray(s["fn"](v, dsp.rng(f"{name}.{v}")), float)
        if s["meta"].get("raw"):                    # keeps its own level: the gain in the bank undoes the scaling
            scale = 0.98 / np.abs(x).max()
            x = x * scale
            np.save(path.with_suffix(".scale.npy"), scale)
        elif s["cls"] in ("music", "stinger"):
            pass                                    # mastered by music.py
        elif s["meta"].get("loop"):
            x = master_loop(x, s["lufs"], s["peak"], s["squeeze"])
        else:
            x = dsp.master(x, s["lufs"], s["peak"], s["squeeze"], s["fin"], s["fout"], trimmed=s["trimmed"])
        assert np.isfinite(x).all(), name
        y = np.clip(np.round(np.atleast_2d(x) * 32768), -32768, 32767).astype(np.int16)
        tmp = path.with_suffix(".tmp.npy")
        np.save(tmp, y)
        tmp.rename(path)
        for old in path.parent.glob(f"{name}.{v}.*.npy"):
            if key not in old.name:
                old.unlink()
    y = np.load(path)
    x = y / 32768
    if s["meta"].get("raw"):
        level = float(20 * np.log10(np.load(path.with_suffix(".scale.npy"))))
    elif s["meta"].get("loop"):
        level = -0.691 + 10 * np.log10((np.atleast_2d(dsp.kweight(x, circ=True)) ** 2).mean(1).sum())
    else:
        level = dsp.loudness(x)
    return name, v, str(path), y.shape[0], y.shape[1], float(level)


def wav(path, y):
    """16-bit WAV from an int16 array (channels, frames)."""
    d = y.T.astype("<i2").tobytes()
    ch = len(y)
    u = lambda n, k: int(n).to_bytes(k, "little")
    open(path, "wb").write(b"RIFF" + u(36 + len(d), 4) + b"WAVEfmt " + u(16, 4) + u(1, 2) + u(ch, 2) + u(48000, 4)
                           + u(96000 * ch, 4) + u(ch * 2, 2) + u(16, 2) + b"data" + u(len(d), 4) + d)


def encode(y, out, kind, scratch):
    w = pathlib.Path(scratch) / (out.name + ".wav")
    wav(w, y)
    new = out.with_name(out.name + ".new")
    fmt = ["-f", "caff", "-d", "alac"] if kind == "lossless" else ["-f", "m4af", "-d", "aac", "-b", str(kind), "-q", "127", "-s", "2"]
    subprocess.run(["afconvert", *fmt, str(w), str(new)], check=True)
    new.rename(out)
    w.unlink()


def build(groups, cache, samples, jobs):
    import numpy as np
    from registry import CLASSES, SOUNDS
    cache.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    if "music" in groups:
        os.environ["HF_SAMPLES"] = str(samples)
    for g in groups:
        importlib.import_module(g)
    names = [n for n, s in SOUNDS.items() if s["module"] in groups]
    work = [(n, v, str(cache)) for n in names for v in range(SOUNDS[n]["count"])]
    work.sort(key=lambda j: -(SOUNDS[j[0]]["module"] in ("music", "ambience")))     # the long ones first
    t0 = time.time()
    done = {}
    with multiprocessing.get_context("fork").Pool(jobs) as pool:
        for r in pool.imap_unordered(take, work):
            done[r[0], r[1]] = r
    print(f"{len(work)} takes of {len(names)} sounds in {time.time() - t0:.0f} s")

    path = OUT / "bank.json"
    bank = json.loads(path.read_text()) if path.exists() else {"format": 1, "rate": 48000, "sounds": {}}
    bank["classes"] = {k: {"group": c["group"], **{a: b for a, b in c.items() if a != "group"}} for k, c in CLASSES.items()}
    stale = {n for n, s in bank["sounds"].items() if s["module"] in groups}
    old = {p for n in stale for p in {t["file"] for t in bank["sounds"][n]["takes"]}}
    for n in stale:
        del bank["sounds"][n]
    written = set()
    with tempfile.TemporaryDirectory() as scratch:
        for g in groups:
            packs = {}
            for n in names:
                s = SOUNDS[n]
                if s["module"] != g:
                    continue
                m = s["meta"]
                e = {"module": g, "class": s["cls"], "level": s["gain"], "priority": m.get("priority", 50), "jitter": s["jitter"], "takes": []}
                e |= {k: True for k in ("loop", "stream", "duck") if m.get(k)}
                for v in range(s["count"]):
                    _, _, p, ch, frames, level = done[n, v]
                    y = np.load(p)
                    gain = -level if m.get("raw") else 0.0 if s["cls"] in ("music", "stinger") else s["gain"] - level
                    if m.get("stream"):
                        f = OUT / f"{n}.m4a"
                        if m.get("loop"):
                            y = np.concatenate([y[:, -LEAD:], y, y[:, :LEAD]], 1)
                        encode(y, f, RATE["music" if g == "music" else "ambience"], scratch)
                        t = {"file": f.name, "start": LEAD if m.get("loop") else 0}
                        written.add(f)
                    else:
                        f = OUT / (g + ("" if ch == 1 else "-wide") + ".caf")
                        at = sum(a.shape[1] for a in packs.get(f, []))
                        packs.setdefault(f, []).append(np.pad(y, ((0, 0), (0, GAP))))
                        t = {"file": f.name, "start": at}
                    e["takes"].append(t | {"frames": frames, "channels": ch, "gain": round(gain, 2)})
                bank["sounds"][n] = e
            for f, parts in packs.items():
                encode(np.concatenate(parts, 1), f, "lossless", scratch)
                written.add(f)
    for f in old - {w.name for w in written}:
        (OUT / f).unlink(missing_ok=True)
    text = "{\n" + ",\n".join(f"{json.dumps(k)}: " + ("{\n" + ",\n".join(f"  {json.dumps(a)}: {json.dumps(b)}" for a, b in v.items()) + "\n}"
                              if isinstance(v, dict) else json.dumps(v)) for k, v in bank.items()) + "\n}\n"
    (OUT / "bank.new").write_text(text)
    (OUT / "bank.new").rename(path)
    size = {p.name: p.stat().st_size for p in OUT.iterdir() if p.is_file()}
    for f in sorted(size):
        print(f"  {f:28s} {size[f] / 1e6:6.2f} MB")
    print(f"  {len(bank['sounds'])} sounds, {sum(len(s['takes']) for s in bank['sounds'].values())} takes, {sum(size.values()) / 1e6:.1f} MB in {OUT}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("groups", nargs="*", default=list(GROUPS), help="any of " + " ".join(GROUPS))
    p.add_argument("--cache", type=pathlib.Path, default=pathlib.Path(tempfile.gettempdir()) / "huskyfight-audio")
    p.add_argument("--samples", type=pathlib.Path)
    p.add_argument("--jobs", type=int, default=6)
    a = p.parse_args()
    bad = set(a.groups) - set(GROUPS)
    if bad:
        p.error(f"unknown group {', '.join(sorted(bad))}")
    fetched = None
    if "music" in a.groups and not a.samples:
        a.samples = fetched = pathlib.Path(tempfile.mkdtemp(prefix="huskyfight-samples-"))
    try:
        if "music" in a.groups:
            subprocess.run([sys.executable, "-I", str(HERE / "fetch_samples.py"), str(a.samples)], check=True)
        build(a.groups, a.cache, a.samples, a.jobs)
    finally:
        if fetched:
            shutil.rmtree(fetched, ignore_errors=True)
