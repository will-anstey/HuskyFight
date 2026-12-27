"""Breakable glass: the last step for every chunk file (docs/FEEDBACK.md, section 1).

    Tools/.venv/bin/python Tools/campus/panes.py [file.hfa | folder ...]      (default: Assets/world/chunks)

Glass is every submesh whose material has the surface "glass" (4). The step cuts it into panes, gives each pane a number
within the chunk and writes

* the vertex colour of all glass, read as a little-endian uint32: number + 1, or 0 for glass that cannot break,
* `panes`     float32 (n, 12): centre, half width, unit axis u, half height, unit axis v, 0. The normal u x v points outwards,
* `col_pane`  uint32 per collision triangle: number + 1 or 0.

Every pane has collision triangles of its own. Where the storey behind the glass is closed they lie just in front of the
solid wall, so that a broken pane leaves a wall behind. It belongs on a fresh file, as build.py runs it: on its own output it finds other panes.
"""
import functools
import glob
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import hfa  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(HERE))
GLASS = 4                                           # surface tag
WIDE, HIGH = 2.75, 3.3                              # larger faces are cut
FIXED = {"world_far_glass", "world_glass_block"}    # skyline and solid glass blocks
MARGIN = 60.0                                       # glass farther than this outside the playable area stays whole


@functools.lru_cache(1)
def glass_materials():
    """Names of all materials with a glass surface, from the same files that the renderer reads."""
    out = {}
    for p in glob.glob(os.path.join(ROOT, "Assets", "**", "materials*.json"), recursive=True):
        for k, v in json.load(open(p)).items():
            out[k] = v.get("surface") == GLASS
    return {k for k, v in out.items() if v}


@functools.lru_cache(1)
def play_area():
    p = os.path.join(ROOT, "Assets/world/campus.json")
    b = json.load(open(p)).get("playBounds") if os.path.exists(p) else None
    b = b or dict(min=[-536, 0, -444], max=[536, 0, 500])
    return b["min"][0] - MARGIN, b["min"][2] - MARGIN, b["max"][0] + MARGIN, b["max"][2] + MARGIN


# ---------------------------------------------------------------- faces

class Facet:
    """Flat piece of glass in a frame of its own: a to the right as seen from the front, b up."""

    __slots__ = ("o", "n", "u", "v", "rect", "tris", "attr", "source", "whole")

    def __init__(self, P, N, UV, tris, n, source):
        ids = np.unique(tris)
        p = P[ids]
        self.o, self.n, self.source = p[0], n, source
        if abs(n[1]) < 0.9:
            v = np.array([0.0, 1.0, 0.0]) - n * n[1]
        else:                                                       # lies flat: along its longest side
            e = np.concatenate([P[tris[:, (1, 2, 0)]] - P[tris]])
            e = e.reshape(-1, 3)
            v = e[np.argmax((e ** 2).sum(1))]
            v = v - n * (v @ n)
        self.v = v / np.linalg.norm(v)
        self.u = np.cross(self.v, n)
        q = p - self.o
        a, b = q @ self.u, q @ self.v
        self.rect = (a.min(), a.max(), b.min(), b.max())
        t = P[tris] - self.o
        self.tris = np.stack([t @ self.u, t @ self.v], -1)
        d1, d2 = self.tris[:, 1] - self.tris[:, 0], self.tris[:, 2] - self.tris[:, 0]
        area = np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]).sum() / 2
        w, h = self.rect[1] - self.rect[0], self.rect[3] - self.rect[2]
        self.whole = area > 0.995 * w * h
        # normal, texture coordinates and height above the plane as linear functions of the position
        A = np.column_stack([np.ones(len(a)), a, b])
        self.attr = np.linalg.lstsq(A, np.column_stack([N[ids], UV[ids], q @ n]), rcond=None)[0]

    def area(self, r):
        """How much glass lies in a rectangle."""
        return sum(abs(sum(p[0] * q[1] - q[0] * p[1] for p, q in zip(c, c[1:] + c[:1]))) / 2 for c in (clip(list(t), r) for t in self.tris) if len(c) > 2)

    def points(self, ab):
        ab = np.asarray(ab, float)
        k = np.column_stack([np.ones(len(ab)), ab]) @ self.attr
        nr = k[:, :3] / np.maximum(np.linalg.norm(k[:, :3], axis=1, keepdims=True), 1e-9)
        return self.o + ab[:, :1] * self.u + ab[:, 1:] * self.v + k[:, 5:6] * self.n, nr, k[:, 3:5]


def facets(P, N, UV, tri, source):
    """Flat faces of one submesh. Triangles belong together when they share vertices and lie in one plane."""
    e1, e2 = P[tri[:, 1]] - P[tri[:, 0]], P[tri[:, 2]] - P[tri[:, 0]]
    n = np.cross(e1, e2)
    ln = np.linalg.norm(n, axis=1)
    ok = ln > 1e-7
    tri, n = tri[ok], n[ok] / ln[ok, None]
    if not len(tri):
        return []
    ids, inv = np.unique(tri, return_inverse=True)
    inv, lab = inv.reshape(-1, 3), np.arange(len(ids))
    while True:
        m = lab[inv].min(1)
        new = lab.copy()
        np.minimum.at(new, inv.reshape(-1), np.repeat(m, 3))
        if (new == lab).all():
            break
        lab = new
    lab = lab[inv[:, 0]]
    order = np.argsort(lab, kind="stable")
    out = []
    for part in np.split(order, np.flatnonzero(np.diff(lab[order])) + 1):
        while len(part):
            k = part[0]
            d = (P[tri[part]] - P[tri[k, 0]]) @ n[k]
            same = (n[part] @ n[k] > 0.9995) & (np.abs(d).max(1) < 0.004)
            out.append(Facet(P, N, UV, tri[part[same]], n[k], source))
            part = part[~same]
    return out


def grid(r):
    """Cuts a rectangle into cells of pane size."""
    a0, a1, b0, b1 = r
    m, k = max(1, math.ceil((a1 - a0) / WIDE)), max(1, math.ceil((b1 - b0) / HIGH))
    A, B = np.linspace(a0, a1, m + 1), np.linspace(b0, b1, k + 1)
    return [(A[i], A[i + 1], B[j], B[j + 1]) for j in range(k) for i in range(m)]


def share(r, items):
    """Divides a rectangle among the rectangles (a0, a1, b0, b1, value) that lie in it, along the gaps between them."""
    if len(items) == 1:
        return [(r, items[0][4])]
    for k in (0, 2):
        q = sorted(items, key=lambda t: t[k])
        groups, end, cuts = [[q[0]]], q[0][k + 1], []
        for t in q[1:]:
            if t[k] >= end - 0.03:
                cuts.append((end + t[k]) / 2)
                groups.append([t])
            else:
                groups[-1].append(t)
            end = max(end, t[k + 1])
        if cuts:
            c, out = [r[k], *cuts, r[k + 1]], []
            for i, g in enumerate(groups):
                s = list(r)
                s[k], s[k + 1] = c[i], c[i + 1]
                out += share(tuple(s), g)
            return out
    return [(r, max(items, key=lambda t: (t[1] - t[0]) * (t[3] - t[2]))[4])]


def clip(poly, r):
    """Convex polygon cut to a rectangle."""
    for k, lim, s in ((0, r[0], 1), (0, r[1], -1), (1, r[2], 1), (1, r[3], -1)):
        out = []
        for i in range(len(poly)):
            p, q = poly[i - 1], poly[i]
            a, b = (p[k] - lim) * s, (q[k] - lim) * s
            if (a < 0) != (b < 0):
                t = a / (a - b)
                out.append(p + (q - p) * t)
            if b >= 0:
                out.append(q)
        poly = out
        if len(poly) < 3:
            return []
    return poly


# ---------------------------------------------------------------- the panes of a chunk

class Panes:
    """Finds the pane that a piece of glass belongs to."""

    def __init__(self):
        self.rows, self.cells = [], {}

    def key(self, c):
        return tuple(int(v) for v in np.floor(c / 0.4))

    def find(self, c, n, w, h):
        k = self.key(c)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    for i in self.cells.get((k[0] + dx, k[1] + dy, k[2] + dz), ()):
                        q = self.rows[i]
                        d = c - q[0]
                        if abs(n @ q[1]) < 0.98 or abs(d @ q[1]) > 0.13 or abs(d @ q[2]) > 0.06 or abs(d @ q[3]) > 0.06:
                            continue
                        if abs(w - q[4]) < 0.06 and abs(h - q[5]) < 0.06:
                            return i
        return None

    def add(self, c, n, u, v, w, h):
        self.rows.append((c, n, u, v, w, h))
        self.cells.setdefault(self.key(c), []).append(len(self.rows) - 1)
        return len(self.rows) - 1

    def arrays(self):
        self.C = np.array([r[0] for r in self.rows]).reshape(-1, 3)
        self.N, self.U, self.V = (np.array([r[k] for r in self.rows]).reshape(-1, 3) for k in (1, 2, 3))
        self.W, self.H = (np.array([r[k] for r in self.rows]) for k in (4, 5))


def rotation(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def process(path):
    """Rewrites one chunk. Returns the number of panes, or None when the chunk has no glass."""
    stamp = os.stat(path).st_mtime_ns
    kind, meta, a = hfa.read(path)
    if kind != "chunk":
        return None
    names = glass_materials()
    I = a["index"].reshape(-1)
    P, N, UV = a["position"].astype(float), a["normal"].astype(float), a["uv"].astype(float)
    ranges = {}                                                     # (offset, count): [is glass, distance where it starts, role, material]
    for s in meta["sections"]:
        start = 0.0
        for l in s["lods"]:
            for q in l["submeshes"]:
                k = (q["indexOffset"], q["indexCount"])
                g = q["material"] in names
                r = ranges.setdefault(k, [g, start, s["role"], q["material"]])
                if r[0] != g:
                    raise ValueError(f"{path}: {q['material']} and {r[3]} share triangles, but only one of them is glass")
                r[1] = min(r[1], start)
            start = l["maxDistance"]
    if not any(r[0] for r in ranges.values()):
        return None
    area = play_area()

    # Faces, and the panes that they are made of: outside first, because its side gives the normal.
    faces = {k: facets(P, N, UV, I[k[0]:k[0] + k[1]].reshape(-1, 3), k) for k, r in ranges.items() if r[0]}
    panes = Panes()
    pieces = {k: [] for k in faces}                                 # range: [(facet, rectangle, pane or -1)]
    rims = []
    near = [k for k in faces if ranges[k][1] == 0]
    for k in sorted(near, key=lambda k: (ranges[k][2] == "interior", k)):
        fixed = ranges[k][3] in FIXED or ranges[k][2] == "backdrop"
        for f in faces[k]:
            w, h = f.rect[1] - f.rect[0], f.rect[3] - f.rect[2]
            if fixed or not (area[0] < f.o[0] < area[2] and area[1] < f.o[2] < area[3]):
                pieces[k].append((f, f.rect, -1))
            elif min(w, h) < 0.09 or w * h < 0.03 or not f.whole and f.area(f.rect) < min(0.25, 0.6 * w * h):     # edges of thick glass, small parts of lamps, scraps beside a frame
                rims.append((k, f))
            else:
                for r in grid(f.rect):
                    if not f.whole and f.area(r) < 0.02:            # beside the glass: nobody would see what stops them there
                        pieces[k].append((f, r, -1))
                        continue
                    c = f.points([((r[0] + r[1]) / 2, (r[2] + r[3]) / 2)])[0][0]
                    w, h = r[1] - r[0], r[3] - r[2]
                    i = panes.find(c, f.n, w, h)
                    pieces[k].append((f, r, panes.add(c, f.n, f.u, f.v, w, h) if i is None else i))
    panes.arrays()
    C, NN, U, V, W, H = panes.C, panes.N, panes.U, panes.V, panes.W, panes.H

    def inside(c, n, u, v, r, depth, slack, facing):
        """Panes whose middle lies in a rectangle, as rectangles in its frame."""
        if not len(C):
            return []
        d = C - c
        x, y = d @ u, d @ v
        dot = NN @ n
        hit = np.flatnonzero((x > r[0] - slack) & (x < r[1] + slack) & (y > r[2] - slack) & (y < r[3] + slack) & (np.abs(d @ n) < depth) & ((dot if facing else np.abs(dot)) > 0.93))
        out = []
        for i in hit:
            hw = abs(U[i] @ u) * W[i] / 2 + abs(V[i] @ u) * H[i] / 2
            hh = abs(U[i] @ v) * W[i] / 2 + abs(V[i] @ v) * H[i] / 2
            out.append((x[i] - hw, x[i] + hw, y[i] - hh, y[i] + hh, int(i)))
        return out

    def beside(f):
        """The panes that a rim runs along, as parts of its rectangle: a long shelf or mirror is cut into several."""
        c = f.points([((f.rect[0] + f.rect[1]) / 2, (f.rect[2] + f.rect[3]) / 2)])[0][0]
        if not len(C):
            return [(f.rect, -1)]
        d = C - c
        k = 0 if f.rect[1] - f.rect[0] >= f.rect[3] - f.rect[2] else 2
        t, half, mid = (f.v if k else f.u), (f.rect[k + 1] - f.rect[k]) / 2, (f.rect[k + 1] + f.rect[k]) / 2
        e = np.cross(NN, t)
        x, hx = d @ t, np.abs(U @ t) * W / 2 + np.abs(V @ t) * H / 2
        y, hy = (d * e).sum(1), np.abs((U * e).sum(1)) * W / 2 + np.abs((V * e).sum(1)) * H / 2
        across = (f.rect[3 - k] - f.rect[2 - k]) / 2 * (np.abs(NN @ f.n) > 0.7)       # how far it reaches to the side, when it lies in the plane of the pane
        flat = (np.abs((d * NN).sum(1)) < 0.13) & (np.abs(y) + across < hy + 0.1)
        q = np.flatnonzero(flat & (np.abs(NN @ t) < 0.05) & (np.abs(y) < hy + 0.05) & (np.minimum(x + hx, half) - np.maximum(x - hx, -half) > min(0.05, half)))
        if len(q) > 1:
            cuts, parts = np.unique(np.clip(np.concatenate([[-half, half], x[q] - hx[q], x[q] + hx[q]]), -half, half)), []
            for lo, hi in zip(cuts[:-1], cuts[1:]):
                i = next((int(i) for i in q if abs((lo + hi) / 2 - x[i]) < hx[i]), -1)
                if parts and (hi - lo < 0.05 or i in (-1, parts[-1][2]) and (i >= 0 or hi - lo < 0.12)):
                    parts[-1][1] = hi                               # a small gap goes with the pane before it
                elif parts and parts[-1][2] < 0 and parts[-1][1] - parts[-1][0] < 0.12:
                    parts[-1][1:] = hi, i
                else:
                    parts.append([lo, hi, i])
            return [((*f.rect[:k], mid + lo, mid + hi, *f.rect[k + 2:]), i) for lo, hi, i in parts]
        q = np.flatnonzero(flat & (np.abs((d * U).sum(1)) < W / 2 + 0.05) & (np.abs((d * V).sum(1)) < H / 2 + 0.05) & (np.abs(x) + half < hx + 0.11))
        return [(f.rect, int(q[0]) if len(q) else -1)]

    for k, f in rims:
        pieces[k] += [(f, r, i) for r, i in beside(f)]
    for k in faces:                                                 # versions for the distance
        if ranges[k][1] == 0:
            continue
        for f in faces[k]:
            q = inside(f.o, f.n, f.u, f.v, f.rect, 0.7, 0.05, True) if ranges[k][1] < 390 else []
            pieces[k] += [(f, r, i) for r, i in share(f.rect, q)] if q and f.whole else [(f, f.rect, q[0][4] if len(q) == 1 else -1)]

    # New vertices for all glass, everything else as it was.
    pos, nrm, uv, col, idx, at, nv, ni = [], [], [], [], [], {}, len(P), 0
    old = {n: a[n] for n in ("position", "normal", "uv")}
    color = a["color"] if "color" in a else np.tile(np.array([255, 0, 0, 128], np.uint8), (len(P), 1))
    for k in sorted(ranges):
        if not ranges[k][0]:
            idx.append(I[k[0]:k[0] + k[1]])
        else:
            t = []
            for f, r, i in pieces[k]:
                polys = [[(r[0], r[2]), (r[1], r[2]), (r[1], r[3]), (r[0], r[3])]] if f.whole else [q for q in (clip(list(t3), r) for t3 in f.tris) if len(q) > 2]
                for ab in polys:
                    p, n, w = f.points(ab)
                    pos.append(p); nrm.append(n); uv.append(w)
                    col.append(np.full(len(p), i + 1, "<u4"))
                    m = len(p)
                    fan = np.column_stack([np.zeros(m - 2, int), np.arange(1, m - 1), np.arange(2, m)])
                    if not f.whole and np.cross(p[fan[0, 1]] - p[0], p[fan[0, 2]] - p[0]) @ f.n < 0:
                        fan = fan[:, ::-1]
                    t.append(fan + nv)
                    nv += m
            idx.append(np.concatenate(t).reshape(-1).astype(np.uint32) if t else np.zeros(0, np.uint32))
        at[k] = (ni, len(idx[-1]))
        ni += len(idx[-1])
    index = np.concatenate(idx).astype(np.uint32)
    cat = {"position": np.concatenate([old["position"], np.concatenate(pos).astype(np.float32)]), "normal": np.concatenate([old["normal"], np.concatenate(nrm).astype(np.float32)]),
           "uv": np.concatenate([old["uv"], np.concatenate(uv).astype(np.float32)]), "color": np.concatenate([color, np.concatenate(col).view(np.uint8).reshape(-1, 4)])}
    used = np.zeros(nv, bool)
    used[index] = True
    new = np.cumsum(used) - 1
    out = {n: v[used] for n, v in cat.items()}
    out["index"] = new[index].astype(np.uint32)
    for s in meta["sections"]:
        for l in s["lods"]:
            for q in l["submeshes"]:
                q["indexOffset"], q["indexCount"] = at[(q["indexOffset"], q["indexCount"])]
            l["submeshes"] = [q for q in l["submeshes"] if q["indexCount"]]

    # Collision: every pane gets triangles of its own instead of the boxes that held the glass so far.
    boxes, btag = a["col_box"].reshape(-1, 10).astype(float), a["col_box_tag"].reshape(-1)
    tri, ttag = a["col_tri"].reshape(-1, 9), a["col_tri_tag"].reshape(-1)
    ctri, cpane, have = [], [], np.zeros(len(C), bool)
    if "col_pane" in a:                                             # a second run: the boxes are gone, their triangles stay
        was = a["col_pane"].reshape(-1)
        o = a["panes"].reshape(-1, 12)[:, :3]
        if len(o) == len(C) and np.abs(o - C).max(initial=0) < 0.03:
            ctri, cpane = list(tri[was > 0]), list(was[was > 0])
            have[was[was > 0] - 1] = True
        tri, ttag = tri[was == 0], ttag[was == 0]

    def emit(c, u, v, r, i):
        q = [c + u * x + v * y for x, y in ((r[0], r[2]), (r[1], r[2]), (r[1], r[3]), (r[0], r[3]))]
        ctri.extend(([*q[0], *q[1], *q[2]], [*q[0], *q[2], *q[3]]))
        cpane.extend((i + 1, i + 1))
        have[i] = True
    keep = np.ones(len(boxes), bool)
    R = {}
    for j in np.flatnonzero(btag == GLASS):
        m = rotation(boxes[j, 6:10])
        c, h = boxes[j, :3], boxes[j, 3:6]
        t = int(np.argmin(h))
        o = sorted((k for k in range(3) if k != t), key=lambda k: abs(m[1, k]))
        u, v, n = m[:, o[0]], m[:, o[1]], m[:, t]
        r = (-h[o[0]], h[o[0]], -h[o[1]], h[o[1]])
        q = inside(c, n, u, v, r, h[t] + 0.12, 0.02, False)
        if not q or h[t] > 0.2:
            continue
        keep[j] = False
        for s, i in share(r, q):
            emit(c + n * ((C[i] - c) @ n), u, v, s, i)
    rest = np.flatnonzero(~have)
    if len(rest):
        out_by = np.zeros(len(rest))
        solid = np.flatnonzero(keep & (btag != GLASS))
        M = np.array([rotation(q) for q in boxes[solid, 6:10]]).reshape(-1, 3, 3)
        for b in range(0, len(rest), 256):
            i = rest[b:b + 256]
            d = np.einsum("ijk,bij->bik", M, C[i][:, None] - boxes[None, solid, :3])        # middle of the pane in the frame of each box
            g = np.einsum("ijk,bj->bik", M, NN[i])
            h = boxes[None, solid, 3:6]
            deep = (np.abs(d) < h + 1e-4).all(2)
            with np.errstate(divide="ignore", invalid="ignore"):
                far = np.where(np.abs(g) > 1e-6, (np.sign(g) * h - d) / g, np.inf).min(2)
            far = np.where(deep & (far < 0.8), far, 0)
            out_by[b:b + 256] = far.max(1) if len(solid) else 0
        if not meta.get("enterable") and len(tri):
            A = tri.reshape(-1, 3, 3).astype(float)
            e1, e2 = A[:, 1] - A[:, 0], A[:, 2] - A[:, 0]
            n = np.cross(e1, e2)
            n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
            for b, i in enumerate(rest):
                q = np.flatnonzero(np.abs(n @ NN[i]) > 0.97)
                p = np.cross(NN[i], e2[q])
                det = (e1[q] * p).sum(1)
                with np.errstate(divide="ignore", invalid="ignore"):
                    s = C[i] - A[q, 0]
                    x = (s * p).sum(1) / det
                    w = np.cross(s, e1[q])
                    y = (w @ NN[i]) / det
                    t = (e2[q] * w).sum(1) / det
                hit = (x > -1e-4) & (y > -1e-4) & (x + y < 1.0001) & (t > 0) & (t < 0.6)
                if hit.any():
                    out_by[b] = max(out_by[b], t[hit].max())
        for i, d in zip(rest, out_by):
            w, h = W[i] / 2 + 0.02, H[i] / 2 + 0.02
            emit(C[i] + NN[i] * (d + 0.012 if d > 0 else 0.0), U[i], V[i], (-w, w, -h, h), int(i))
    n = len(ctri)
    out["col_box"], out["col_box_tag"] = boxes[keep].astype(np.float32), btag[keep]
    out["col_tri"] = np.concatenate([tri, np.array(ctri, np.float32).reshape(-1, 9)])
    out["col_tri_tag"] = np.concatenate([ttag, np.full(n, GLASS, np.uint8)])
    out["col_pane"] = np.concatenate([np.zeros(len(tri), np.uint32), np.array(cpane, np.uint32)])
    C, W, H = grow(meta, {**a, **out}, C, U, V, W, H)
    out["panes"] = np.column_stack([C, W / 2, U, H / 2, V, np.zeros(len(C))]).astype(np.float32).reshape(-1, 12)
    for k, v in a.items():
        out.setdefault(k, v)
    tmp = path + ".panes"
    hfa.write(tmp, kind, meta, {k: out[k] for k in dict.fromkeys([*a, "col_pane", "panes"]) if k in out})
    if os.stat(path).st_mtime_ns != stamp:                          # somebody has built it anew in the meantime
        os.remove(tmp)
        return process(path)
    os.replace(tmp, path)
    return len(C)


def grow(meta, a, C, U, V, W, H):
    """Narrow strips of glass are counted to the pane beside them; the pane then reaches over them."""
    if not len(C):
        return C, W, H
    glass = glass_materials()
    use = [np.asarray(a["index"]).reshape(-1)[q["indexOffset"]:q["indexOffset"] + q["indexCount"]] for s in meta["sections"] for l in s["lods"][:1] for q in l["submeshes"] if q["material"] in glass]
    if not use:
        return C, W, H
    v = np.unique(np.concatenate(use))
    k = np.ascontiguousarray(np.asarray(a["color"], np.uint8).reshape(-1, 4)[v]).view("<u4").reshape(-1).astype(np.int64) - 1
    v, k = v[(k >= 0) & (k < len(C))], k[(k >= 0) & (k < len(C))]
    d = np.asarray(a["position"], float).reshape(-1, 3)[v] - C[k]
    C, W, H = C.astype(float).copy(), np.array(W, float), np.array(H, float)
    for A, size in ((U.astype(float), W), (V.astype(float), H)):
        x = (d * A[k]).sum(1)
        lo, hi = -size / 2, size / 2
        near = np.abs(x) < size[k] / 2 + 0.2
        np.minimum.at(lo, k[near], x[near])
        np.maximum.at(hi, k[near], x[near])
        C += A * ((lo + hi) / 2)[:, None]
        size[:] = hi - lo
    return C, W, H


def safe(path):
    try:
        return path, process(path), None
    except Exception as e:                                          # the file stays as it was
        return path, None, f"{type(e).__name__}: {e}"


def main():
    from concurrent.futures import ProcessPoolExecutor
    args = sys.argv[1:] or [os.path.join(ROOT, "Assets/world/chunks")]
    files = sorted(q for p in args for q in (glob.glob(os.path.join(p, "*.hfa")) if os.path.isdir(p) else [p]))
    total = bad = 0
    with ProcessPoolExecutor(min(6, max(1, len(files)))) as ex:
        for p, n, e in ex.map(safe, files, chunksize=2):
            total += n or 0
            if e:
                bad += 1
                print(os.path.basename(p), "FAILED", e)
    print(f"{len(files)} chunks, {total} panes, {bad} failed")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
