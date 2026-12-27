#!/usr/bin/env python3
"""Checks generated assets against docs/ARCHITECTURE.md.

usage: validate.py [--strict] [file.hfa | folder ...]     (default: everything in Assets/)
Errors break the game or another module. Warnings are likely mistakes.
"""
import functools
import glob
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "campus"))
import hfa
import prop_panes

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOC = open(os.path.join(ROOT, "docs/ARCHITECTURE.md")).read()
SHARED = set()
for line in DOC.split("## 7. Materials")[1].split("### Light and emission units")[0].splitlines():
    m = re.match(r"- \w+: (.+)", line)
    if m:
        SHARED |= set(m.group(1).split())
JOINTS = next(l for l in DOC.splitlines() if l.startswith("root hips spine1")).split()
LOCAL, GLASS = set(), set()                      # names, and those that carry pane numbers in chunks
for p in glob.glob(os.path.join(ROOT, "Assets/**/materials*.json"), recursive=True):
    d = json.load(open(p))
    LOCAL |= set(d)
    GLASS |= {k for k, v in d.items() if isinstance(v, dict) and v.get("surface") == 4}

errors, warnings, totals = [], [], {"files": 0, "tris": 0, "bytes": 0}


def check_geometry(name, meta, a, lods_of, err, warn):
    for k in ("position", "normal", "uv", "index"):
        if k not in a:
            err(f"missing array {k}")
            return
    n = len(a["position"])
    for k, cols in (("position", 3), ("normal", 3), ("uv", 2), ("tangent", 4), ("color", 4), ("joints", 4), ("weights", 4)):
        if k in a and a[k].shape != (n, cols):
            err(f"{k} has shape {a[k].shape}, expected {(n, cols)}")
            return
    idx = a["index"].reshape(-1)
    if a["index"].dtype != np.uint32:
        err("index must be u32")
    if len(idx) % 3:
        err("index count is not a multiple of 3")
        return
    if len(idx) and idx.max() >= n:
        err(f"index {idx.max()} out of range for {n} vertices")
        return
    for k in ("position", "normal", "uv"):
        if not np.isfinite(a[k]).all():
            err(f"{k} contains NaN or infinity")
            return
    ln = np.linalg.norm(a["normal"], axis=1)
    if n and (abs(ln - 1) > 0.02).mean() > 0.001:
        err(f"{(abs(ln - 1) > 0.02).mean():.1%} of normals are not unit length")
    tri = idx.reshape(-1, 3)
    if len(tri):
        p = a["position"].astype(np.float64)
        g = np.cross(p[tri[:, 1]] - p[tri[:, 0]], p[tri[:, 2]] - p[tri[:, 0]])
        area = np.linalg.norm(g, axis=1)
        ok = area > 1e-10
        agree = np.einsum("ij,ij->i", g, a["normal"][tri].sum(1))
        flipped = (agree[ok] < 0).mean() if ok.any() else 0
        if flipped > 0.02:
            err(f"{flipped:.1%} of triangles are wound against their normals")
        if (~ok).mean() > 0.02:
            warn(f"{(~ok).mean():.1%} degenerate triangles")
        lo, hi = p.min(0), p.max(0)
        b = meta["bounds"]
        if (lo < np.array(b["min"]) - 0.02).any() or (hi > np.array(b["max"]) + 0.02).any():
            err(f"geometry {np.round(lo, 2)}..{np.round(hi, 2)} is outside bounds {b}")
    for where, lods in lods_of:
        last = 0
        for l in lods:
            if l["maxDistance"] <= last:
                err(f"{where}: LOD distances must increase")
            last = l["maxDistance"]
            for s in l["submeshes"]:
                if s["indexOffset"] + s["indexCount"] > len(idx) or s["indexCount"] % 3 or s["indexOffset"] % 3:
                    err(f"{where}: bad index range for {s['material']}")
                if s["material"] not in SHARED and s["material"] not in LOCAL:
                    err(f"{where}: unknown material {s['material']}")
    if "weights" in a and n and (abs(a["weights"].sum(1).astype(int) - 255) > 2).any():
        err("weights do not sum to 255")
    if "joints" in a and n and a["joints"].max() >= len(JOINTS):
        err("joint index out of range")
    totals["tris"] += len(tri)


@functools.lru_cache(1)
def placed_props():
    return set(prop_panes.standing()) | set(prop_panes.MOVING)


def check_prop_panes(name, meta, a, err, warn):
    """Breakable glass of a prop, written by Tools/campus/prop_panes.py: the lowest byte of the colour of glass is the number of its pane + 1."""
    glass = [(li, q) for li, l in enumerate(meta["lods"]) for q in l["submeshes"] if q["material"] in GLASS and q["indexCount"]]
    if "panes" not in a:
        if glass and name in placed_props() and not name.startswith(prop_panes.SKIP):
            warn("glass has no panes: run Tools/campus/prop_panes.py on it")
        return
    p = a["panes"]
    if p.ndim != 2 or p.shape[1] != 12 or not len(p):
        err(f"panes {p.shape} should be [N,12]")
        return
    u, v = p[:, 4:7], p[:, 8:11]
    # Doors that stand open show no glass. From further away they are drawn closed.
    there = p[:, 3] > 0 if name in prop_panes.OPEN else np.ones(len(p), bool)
    if max(abs(np.linalg.norm(u, axis=1) - 1).max(), abs(np.linalg.norm(v, axis=1) - 1).max(), abs((u * v).sum(1)).max()) > 0.01 or p[there][:, (3, 7)].min() <= 0:
        err("panes need unit axes at right angles and sizes above 0")
    if any(b.get("surface") == 4 for b in meta.get("collision") or []):
        err("a collision box of glass cannot break: it has to be a pane")
    ids, drawn = a["color"].copy().view("<u4").reshape(-1) & 255, np.zeros(len(p) + 1, bool)
    for li, q in glass:
        t = a["index"].reshape(-1)[q["indexOffset"]:q["indexOffset"] + q["indexCount"]].reshape(-1, 3)
        k = ids[t]
        if (k != k[:, :1]).any() or k.max() > len(p):
            err(f"LOD {li}, {q['material']}: the colour of glass is no pane number")
            return
        k = k[:, 0]
        if li == 0 or name not in prop_panes.OPEN:
            drawn[k] = True
        known = np.concatenate([[False], there])[k]
        r, d = p[k[known] - 1], a["position"][t[known]].mean(1)
        if len(r):
            d = d - r[:, :3]
            off = np.maximum(abs((d * r[:, 4:7]).sum(1)) - r[:, 3], abs((d * r[:, 8:11]).sum(1)) - r[:, 7])
            if off.max() > (0.02 if li == 0 else 0.3):
                err(f"LOD {li}, {q['material']}: glass lies {off.max():.2f} m outside its pane")
    if (drawn[1:] != there).any():
        err(f"{int((~drawn[1:]).sum())} panes are not drawn")


def check_panes(meta, a, err, warn):
    """Breakable glass, see docs/FEEDBACK.md: the colour of glass is the number of its pane + 1."""
    glass = [(li, q) for s in meta["sections"] for li, l in enumerate(s["lods"]) for q in l["submeshes"] if q["material"] in GLASS and q["indexCount"]]
    if "panes" not in a or "col_pane" not in a:
        if glass:
            warn("glass has no panes: run Tools/campus/panes.py on it")
        return
    p, c = a["panes"], a["col_pane"].reshape(-1)
    if p.ndim != 2 or p.shape[1] != 12 or len(c) != len(a["col_tri"]):
        err(f"panes {p.shape} should be [N,12], and col_pane {c.shape} as long as col_tri {len(a['col_tri'])}")
        return
    u, v = p[:, 4:7], p[:, 8:11]
    if len(p) and (max(abs(np.linalg.norm(u, axis=1) - 1).max(), abs(np.linalg.norm(v, axis=1) - 1).max(), abs((u * v).sum(1)).max()) > 0.01 or p[:, (3, 7)].min() <= 0):
        err("panes need unit axes at right angles and sizes above 0")
    if len(c) and c.max() > len(p):
        err(f"col_pane names pane {c.max()} of {len(p)}")
        return
    if (a["col_tri_tag"].reshape(-1)[c > 0] != 4).any():
        err("collision triangles of panes must have the surface glass")
    loose = len(p) - len(np.unique(c[c > 0]))
    if loose:
        err(f"{loose} panes have no collision, so nothing can break them")
    if not glass:
        return
    ids, drawn = a["color"].copy().view("<u4").reshape(-1), np.zeros(len(p) + 1, bool)
    for li, q in glass:
        t = a["index"].reshape(-1)[q["indexOffset"]:q["indexOffset"] + q["indexCount"]].reshape(-1, 3)
        k = ids[t]
        if (k != k[:, :1]).any() or k.max() > len(p):
            err(f"LOD {li}, {q['material']}: the colour of glass is no pane number")
            return
        k = k[:, 0]
        drawn[k] = True
        if li == 0 and (k > 0).any():
            r, d = p[k[k > 0] - 1], a["position"][t[k > 0]].mean(1)
            d = d - r[:, :3]
            n = np.cross(r[:, 4:7], r[:, 8:11])
            off = np.maximum(np.maximum(abs((d * r[:, 4:7]).sum(1)) - r[:, 3], abs((d * r[:, 8:11]).sum(1)) - r[:, 7]), abs((d * n).sum(1)) - 0.12)
            if off.max() > 0.05:
                err(f"LOD 0, {q['material']}: glass lies {off.max():.2f} m outside its pane")
    if not drawn[1:].all():
        err(f"{int((~drawn[1:]).sum())} panes are not drawn")


CHUNK_FIELDS = dict(doors=("id", "kind", "position", "yaw", "width", "height", "prefab", "exterior"), rooms=("name", "type", "floor", "bounds"),
                    floors=("level", "y", "ceiling"))


def check(path):
    rel = os.path.relpath(path, ROOT)
    err, warn = (lambda m: errors.append(f"{rel}: {m}")), (lambda m: warnings.append(f"{rel}: {m}"))
    totals["files"] += 1
    totals["bytes"] += os.path.getsize(path)
    try:
        kind, meta, a = hfa.read(path)
    except Exception as e:
        err(f"cannot read: {e}")
        return
    if kind == "mesh":
        check_geometry(rel, meta, a, [("mesh", meta["lods"])], err, warn)
        if os.path.basename(os.path.dirname(path)) == "props":
            check_prop_panes(os.path.basename(path)[:-4], meta, a, err, warn)
        if "joints" in a and ("inverse_bind" not in a or len(meta.get("bindTranslations", [])) != len(JOINTS)):
            err("skinned mesh needs inverse_bind and bindTranslations for every joint")
    elif kind == "chunk":
        check_geometry(rel, meta, a, [(s["name"], s["lods"]) for s in meta["sections"]], err, warn)
        n = len(a.get("inst_transform", []))
        if n:
            if a["inst_transform"].shape[1:] != (12,):
                err("inst_transform must be [N,12]")
            if a["inst_prefab"].max() >= len(meta["prefabs"]) or a["inst_section"].max() >= len(meta["sections"]):
                err("instance index out of range")
            else:                             # a section is drawn, or not, by the distance to its bounds
                at, k = a["inst_transform"].reshape(-1, 12)[:, (3, 7, 11)], a["inst_section"].astype(int)
                lo, hi = (np.array([s["bounds"][e] for s in meta["sections"]], float).reshape(-1, 3) for e in ("min", "max"))
                far = np.maximum(lo[k] - at, at - hi[k]).max(1)
                for i in np.unique(k[far > 5.0]):
                    err(f"section {meta['sections'][i]['name']}: props stand {far[k == i].max():.0f} m outside its bounds")
        for p in meta["prefabs"]:
            if not os.path.exists(os.path.join(ROOT, "Assets/props", p + ".hfa")):
                warn(f"prefab {p} does not exist yet")
        for k, cols in (("col_box", 10), ("col_tri", 9), ("flight", 9), ("light", 16), ("loot", 4)):
            if k in a and a[k].shape[1:] != (cols,):
                err(f"{k} must be [N,{cols}]")
        # The game decodes these strictly: one missing field and it drops the whole chunk.
        for k in ("id", "name", "bounds", "sections", "prefabs"):
            if k not in meta:
                err(f"meta lacks {k}")
        for part, need in CHUNK_FIELDS.items():
            for d in meta.get(part) or []:
                lack = [k for k in need if k not in d]
                if lack:
                    err(f"{part}: an entry lacks {', '.join(lack)}")
                    break
        check_panes(meta, a, err, warn)
        ids = [d["id"] for d in meta.get("doors") or [] if "id" in d]
        if len(ids) != len(set(ids)):
            err("duplicate door ids")
    elif kind == "texture":
        for i in range(meta["mips"]):
            if f"mip{i}" not in a:
                err(f"missing mip{i}")
    elif kind == "skeleton":
        if [j["name"] for j in meta["joints"]] != JOINTS:
            err("joint list differs from the contract")
    elif kind == "animset":
        cols = len(JOINTS) * 4 + 3
        for c in meta["clips"]:
            if c["name"] not in a or a[c["name"]].shape != (c["frames"], cols):
                err(f"clip {c['name']} should be {(c['frames'], cols)}")
            elif abs(np.linalg.norm(a[c["name"]][:, :-3].reshape(-1, 4), axis=1) - 1).max() > 0.01:
                err(f"clip {c['name']} has quaternions that are not unit length")
    elif kind == "nav":                       # written and checked by hf-tool bake-nav
        if not a or any(not len(v) for v in a.values()):
            err("part of the navigation is empty")
    else:
        warn(f"unknown kind {kind}")


args = [x for x in sys.argv[1:] if not x.startswith("--")] or [os.path.join(ROOT, "Assets")]
for t in args:
    for p in sorted(glob.glob(os.path.join(t, "**/*.hfa"), recursive=True)) if os.path.isdir(t) else [t]:
        check(p)
if args == [os.path.join(ROOT, "Assets")]:
    missing = sorted(SHARED - LOCAL)
    if missing:
        warnings.append(f"{len(missing)} shared materials are not defined yet: {' '.join(missing[:12])}...")
for m in warnings:
    print("warning:", m)
for m in errors:
    print("ERROR:", m)
print(f"{totals['files']} files, {totals['tris']:,} triangles, {totals['bytes'] / 1e6:.1f} MB, {len(errors)} errors, {len(warnings)} warnings")
sys.exit(1 if errors or ("--strict" in sys.argv and warnings) else 0)
