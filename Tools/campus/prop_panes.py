"""Breakable glass on props: car windows, bus shelters, mirrors, screens, bottles. The counterpart of panes.py for chunks.

    Tools/.venv/bin/python Tools/campus/prop_panes.py [prop ...]      (default: every prop that stands on the campus, trains and lifts)

Run it after props were built. It works on finished files and may run again on its output. For every prop it writes

* the vertex colour of all glass, read as a little-endian uint32: in the lowest byte the number of its pane + 1, or 0 for glass that
  cannot break. The top bit is set where the glass is gone when it breaks. Other opaque glass turns into a dark hole with jagged
  edges: where bit 30 is set, the second and third byte say where on the pane the vertex lies, 0 to 255 from edge to edge,
* `panes`  float32 (n, 12): centre, half width, unit axis u, half height, unit axis v, cover. u x v is the front.

cover tells how the pane takes part in collision (GlassPane.cover in Sources/HFWorld/Glass.swift):

* 0         it stands by itself and is in people's way until it breaks,
* above 0   it sits on something solid and breaks from the front only. The boxes that collision knows for a prop are plain and may
            stick out in front of the glass that is drawn: by this many metres at most,
* below 0   the same from every side.
"""
import glob
import json
import os
import sys

import numpy as np
import shapely
from shapely.geometry import LineString, Polygon

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import hfa  # noqa: E402
import panes as chunk_panes  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(HERE))
PROPS = os.path.join(ROOT, "Assets", "props")
GLASS = 4
GONE, OUTLINE = 1 << 31, 1 << 30
REACH = 0.6                                         # as far as CollisionWorld.fitting looks
# Doors have rules of their own, and nobody gets near the airship. A projector's screen is cloth.
SKIP = ("door_", "airship", "screen_projector")
# Every train and every lift has its own numbers for these, see Movers.swift.
MOVING = ("train_green_car", "train_orange_car", "train_orange_car_open", "train_commuter_car", "elevator_cab")
OPEN = {"train_orange_car_open": "train_orange_car"}     # with the numbers of the other car. Panes that it does not show have no size
# These keep people out until they break. Their boxes with the surface glass give way to panes.
ALONE = {"bus_shelter", "hoop_basketball", "hoop_wall", "counter_food", "counter_serving", "bar_salad"}
SOLID = {"trophy_case": 3}                          # a glass box that becomes solid (surface), with its glass on it
VANISH = ("mirror", "prop_liquid", "prop_line_glass", "glass_train")
RENAME = {"hoop_basketball": {"paper_white": "prop_line_glass"}, "hoop_wall": {"paper_white": "prop_line_glass"}}   # lines painted on glass go with it


def tris_of(a, sub):
    return a["index"].reshape(-1)[sub["indexOffset"]:sub["indexOffset"] + sub["indexCount"]].reshape(-1, 3).astype(np.int64)


def pieces(P, t):
    """Triangles that hang together, as lists of rows of t."""
    _, w = np.unique(np.round(P * 2000).astype(np.int64), axis=0, return_inverse=True)
    w = w.reshape(-1)[t]
    up = np.arange(w.max() + 1)

    def find(i):
        while up[i] != i:
            up[i] = up[up[i]]
            i = up[i]
        return i
    for i, j, k in w:
        up[find(i)] = find(j)
        up[find(j)] = find(k)
    roots = np.array([find(i) for i in w[:, 0]])
    return [np.nonzero(roots == r)[0] for r in np.unique(roots)]


class Piece:
    """Some triangles of glass and the way they face."""

    def __init__(self, P, t, rows):
        self.rows = rows
        q = P[t[rows]]
        n = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]) / 2
        self.areas = np.linalg.norm(n, axis=1)
        self.area = float(self.areas.sum())
        self.points = q.reshape(-1, 3)
        self.lo, self.hi = self.points.min(0), self.points.max(0)
        unit = n / np.maximum(self.areas, 1e-12)[:, None]
        w, e = np.linalg.eigh((unit * self.areas[:, None]).T @ unit)
        self.flat = w[2] > 0.72 * max(w.sum(), 1e-12)
        net = n.sum(0)
        self.open = np.linalg.norm(net) > 0.3 * self.area
        self.normal = e[:, 2] * (1 if e[:, 2] @ net >= 0 else -1)
        if self.open and self.flat:
            self.normal = net / np.linalg.norm(net)
        self.size = float((self.hi - self.lo).max())
        self.offset = float(np.average(q.mean(1) @ self.normal, weights=np.maximum(self.areas, 1e-12)))

    def near(self, o, gap):
        return bool((self.lo - gap <= o.hi).all() and (o.lo - gap <= self.hi).all())


def frame(n):
    """Axes u and v of an upright rectangle that faces n."""
    v = np.array([0.0, 1, 0]) - n * n[1] if abs(n[1]) < 0.92 else np.array([0.0, 0, 1]) - n * n[2]
    v /= np.linalg.norm(v)
    return np.cross(v, n), v


def gather(ps):
    """Pieces that belong to one pane: both faces of a sheet, bulbs behind their cover, a bottle and what is in it."""
    group = list(range(len(ps)))

    def find(i):
        while group[i] != i:
            i = group[i]
        return i
    for i, a in enumerate(ps):
        for j in range(i):
            b = ps[j]
            if find(i) == find(j):
                continue
            join = False
            if a.flat and b.flat and abs(a.normal @ b.normal) > 0.98:
                n = a.normal
                if abs((a.points.mean(0) - b.points.mean(0)) @ n) < 0.035:
                    u, v = frame(n)
                    over = [min((a.points @ x).max(), (b.points @ x).max()) - max((a.points @ x).min(), (b.points @ x).min()) for x in (u, v)]
                    join = min(over) > 0.01
            small, large = (a, b) if a.area < b.area else (b, a)
            if a.size < 0.5 and b.size < 0.5:
                join |= a.near(b, 0.012)
            elif large.flat and small.area < 0.15 * large.area:
                # Strips of light around a window, bulbs behind it.
                u, v = frame(large.normal)
                d = [(small.points @ x).mean() - ((large.points @ x).min() + (large.points @ x).max()) / 2 for x in (u, v)]
                join |= all(abs(e) < np.ptp(large.points @ x) / 2 + 0.03 for e, x in zip(d, (u, v))) and abs((small.points.mean(0) @ large.normal) - large.offset) < 0.045
            if join:
                group[find(i)] = find(j)
    out = {}
    for i in range(len(ps)):
        out.setdefault(find(i), []).append(ps[i])
    return list(out.values())


def depth(p, n, boxes):
    """How far solid boxes reach in front of points p, in the direction n."""
    far = 0.0
    for b in boxes:
        c, s = np.cos(b.get("yaw", 0.0)), np.sin(b.get("yaw", 0.0))
        t = np.arange(0.0, REACH, 0.01)
        q = p[:, None] + n * t[None, :, None] - np.array(b["center"])
        x, z = q[..., 0] * c + q[..., 2] * s, q[..., 2] * c - q[..., 0] * s
        inside = (abs(x) <= b["half"][0]) & (abs(q[..., 1]) <= b["half"][1]) & (abs(z) <= b["half"][2])
        if inside.any():
            far = max(far, float(t[inside.any(0)].max()))
    return far


def fit(group, boxes, alone, thin=0.02):
    """The rectangle of one pane, as a row of `panes`. Glass that lies less than thin below the surface of a box is on its outside."""
    main = max(group, key=lambda p: p.area)
    pts = np.concatenate([p.points for p in group])
    twin = any(p is not main and p.flat and p.normal @ main.normal < -0.9 and p.area > 0.5 * main.area for p in group)
    both = twin or not main.open or not main.flat
    n = main.normal if main.flat else np.array([0.0, 0, -1])
    if not main.flat:
        # Round things show their front, or their wider side.
        e = main.hi - main.lo
        n = np.array([0.0, 0, -1]) if e[0] > 0.6 * e[2] else np.array([1.0, 0, 0])
    n = n / np.linalg.norm(n)
    u, v = frame(n)
    a, b = pts @ u, pts @ v
    half = np.maximum([np.ptp(a) / 2, np.ptp(b) / 2], 0.012)
    at = main.offset if main.flat else float((pts @ n).min() + np.ptp(pts @ n) / 2)
    c = u * (a.min() + a.max()) / 2 + v * (b.min() + b.max()) / 2 + n * at
    if alone:
        return [*c, half[0], *u, half[1], *v, 0.0]
    g = np.linspace(-0.92, 0.92, 7)
    grid = np.array([c + u * half[0] * i + v * half[1] * j for i in g for j in g])
    front, back = depth(grid, n, boxes), depth(grid, -n, boxes)
    if both and main.flat and back < thin < front:
        n, u, front, back = -n, -u, back, front                  # it lies on the back of something
    if both and main.flat and front < thin <= back and back > 0.05:
        both = False
    cover = min(max(front, back if both else 0) + 0.02, REACH)
    return [*c, half[0], *u, half[1], *v, -cover if both else cover]


class Outline:
    """Tells where a point lies on a pane whose shape need not be a rectangle: -1 to 1 from its left to its right edge, and from its lower to its upper one."""

    def __init__(self, P, t, row):
        self.u, self.v, self.c = row[4:7].astype(float), row[8:11].astype(float), row[:3].astype(float)
        q = np.stack([(P[t] - self.c) @ self.u, (P[t] - self.c) @ self.v], -1)
        self.shape = shapely.union_all([p for p in (Polygon(x).buffer(1e-5, join_style=2) for x in q) if p.area > 1e-10])
        self.box = self.shape.bounds

    def span(self, x, axis):
        lo, hi = self.box[axis] - 1, self.box[axis + 2] + 1
        cut = self.shape.intersection(LineString([(lo, x), (hi, x)] if axis == 0 else [(x, lo), (x, hi)]))
        return (cut.bounds[axis], cut.bounds[axis + 2]) if not cut.is_empty else (self.box[axis], self.box[axis + 2])

    def __call__(self, p):
        d = p - self.c
        x = (d @ self.u, d @ self.v)
        mid = ((self.box[0] + self.box[2]) / 2, (self.box[1] + self.box[3]) / 2)
        out = []
        for axis in (0, 1):
            lo, hi = self.span(x[1 - axis] + (mid[1 - axis] - x[1 - axis]) * 0.01, axis)
            out.append(np.clip((x[axis] - lo) / max(hi - lo, 1e-6) * 2 - 1, -1, 1))
        return out


def split(a, lods, numbers, outlines):
    """Gives every vertex of glass the number of its pane. Vertices shared by two panes, or with something else, are doubled."""
    index = a["index"].reshape(-1).copy()
    n = len(a["position"])
    glass = np.zeros(len(index), bool)
    label = np.zeros(len(index), np.uint32)
    for l, s, k in numbers:
        glass[s["indexOffset"]:s["indexOffset"] + s["indexCount"]] = True
        label[s["indexOffset"]:s["indexOffset"] + s["indexCount"]] = np.repeat(k, 3)
    other = np.zeros(n, bool)
    used = np.concatenate([np.arange(s["indexOffset"], s["indexOffset"] + s["indexCount"]) for l in lods for s in l["submeshes"]] or [np.zeros(0, int)])
    other[index[used[~glass[used]]]] = True
    keys = index[glass].astype(np.int64) << 32 | label[glass]
    unique, inverse = np.unique(keys, return_inverse=True)
    vertex, value = unique >> 32, (unique & 0xFFFFFFFF).astype(np.uint32)
    first = np.ones(len(unique), bool)
    first[1:] = vertex[1:] != vertex[:-1]
    stay = first & ~other[vertex]
    place = np.where(stay, vertex, 0)
    place[~stay] = n + np.arange((~stay).sum())
    out = dict(a)
    for k, x in a.items():
        if len(x) == n and k not in ("index", "panes") and x.ndim >= 1:
            out[k] = np.concatenate([x, x[vertex[~stay]]])
    color = out["color"].copy() if "color" in out else np.tile(np.array([255, 0, 0, 128], np.uint8), (n + int((~stay).sum()), 1))
    for i in np.nonzero(value & OUTLINE)[0]:
        s, t = outlines[int(value[i] & 255) - 1](a["position"][vertex[i]].astype(float))
        value[i] |= int(round((s + 1) * 127.5)) << 8 | int(round((t + 1) * 127.5)) << 16
    color[place] = value.astype("<u4").view(np.uint8).reshape(-1, 4)
    index[glass] = place[inverse.reshape(-1)]
    out["color"], out["index"] = color, index.astype(a["index"].dtype).reshape(a["index"].shape)
    return out


def body(name, boxes):
    """The box that collision has for a car of a train: as wide and high as the largest one of its mesh, as long as the timetable says."""
    with open(os.path.join(ROOT, "Assets", "world", "campus.json")) as f:
        length = {t["mesh"]: t["carLength"] for t in json.load(f)["trains"]}[OPEN.get(name, name)]
    b = max(boxes, key=lambda b: b["half"][2])
    return [dict(b, half=[b["half"][0], b["half"][1], length / 2])]


def process(name, glass):
    path = os.path.join(PROPS, name + ".hfa")
    kind, meta, a = hfa.read(path)
    for l in meta["lods"]:
        for s in l["submeshes"]:
            s["material"] = RENAME.get(name, {}).get(s["material"], s["material"])
    P = a["position"].astype(np.float64)
    subs = [[s for s in l["submeshes"] if s["material"] in glass and s["indexCount"]] for l in meta["lods"]]
    if not any(subs):
        return None
    boxes = [dict(b) for b in meta.get("collision") or []]
    if name in ALONE:
        boxes = [b for b in boxes if b.get("surface") != GLASS]
    if name in SOLID:
        boxes = [dict(b, surface=SOLID[name]) if b.get("surface") == GLASS else b for b in boxes]

    walls = body(name, boxes) if name.startswith("train_") and name not in OPEN else boxes

    near = next(s for s in subs if s)
    t = np.concatenate([tris_of(a, s) for s in near])
    area = np.linalg.norm(np.cross(P[t[:, 1]] - P[t[:, 0]], P[t[:, 2]] - P[t[:, 0]]), axis=1)
    ps = [Piece(P, t, r) for r in pieces(P, t) if area[r].sum() > 1e-6]
    groups = gather(ps)
    if name in OPEN:
        rows = hfa.read(os.path.join(PROPS, OPEN[name] + ".hfa"))[2]["panes"].reshape(-1, 12).copy()
        near = None
    else:
        rows = np.array([fit(g, walls, name in ALONE, 0.045 if name.startswith("train_") else 0.02) for g in groups], np.float32).reshape(-1, 12)
        known = np.zeros(len(t), np.uint32)
        for k, g in enumerate(groups):
            for p in g:
                known[p.rows] = k + 1
    assert len(rows) < 256, f"{name}: {len(rows)} panes do not fit into a byte"

    numbers, lost = [], 0
    U, V, C = rows[:, 4:7], rows[:, 8:11], rows[:, :3]
    N = np.cross(U, V)
    for li, ss in enumerate(subs):
        start = 0
        for s in ss:
            f = tris_of(a, s)
            if ss is near:
                k = known[start:start + len(f)]
                start += len(f)
            else:
                q = P[f]
                m = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])
                m /= np.maximum(np.linalg.norm(m, axis=1), 1e-12)[:, None]
                d = q.mean(1)[:, None] - C
                x = np.maximum(abs((d * U).sum(2)) - rows[:, 3], 0)
                y = np.maximum(abs((d * V).sum(2)) - rows[:, 7], 0)
                far = np.sqrt(x * x + y * y + (d * N).sum(2) ** 2) + 0.15 * (1 - abs(m @ N.T))
                k = (far.argmin(1) + 1).astype(np.uint32)
                k[far.min(1) > 0.4] = 0
                lost += int((k == 0).sum())
            if s["material"].startswith(VANISH):
                k = np.where(k > 0, k | GONE, 0).astype(np.uint32)
            elif li == 0 and not s["material"].startswith("glass_"):
                k = np.where(k > 0, k | OUTLINE, 0).astype(np.uint32)
            numbers.append((li, s, k))
    if name in OPEN:
        first = np.concatenate([(k & 255).astype(int) for li, _, k in numbers if li == 0])
        outlines = [Outline(P, t[first == i + 1], r) if (first == i + 1).any() else None for i, r in enumerate(rows)]
        rows[[o is None for o in outlines], 3:8:4] = 0
    else:
        outlines = [Outline(P, t[np.concatenate([p.rows for p in g])], r) for g, r in zip(groups, rows)]
    out = split(a, meta["lods"], numbers, outlines)
    out["panes"] = rows
    meta["collision"] = boxes
    hfa.write(path, kind, meta, out)
    return rows, lost, len(out["position"]) - len(P)


def standing():
    """Props that the chunks place."""
    out = set()
    for f in glob.glob(os.path.join(ROOT, "Assets", "world", "chunks", "*.hfa")):
        with open(f, "rb") as h:
            n = int.from_bytes(h.read(8)[4:], "little")
            h.seek(16)
            out |= set(json.loads(h.read(n))["meta"]["prefabs"])
    return sorted(out)


def main(names):
    glass = set(chunk_panes.glass_materials())
    total = 0
    for n in names or standing() + list(MOVING):
        if n.startswith(SKIP) or not os.path.exists(os.path.join(PROPS, n + ".hfa")):
            continue
        r = process(n, glass)
        if r is None:
            continue
        rows, lost, more = r
        total += len(rows)
        cover = rows[:, 11]
        print(f"{n:24s} {len(rows):3d} panes, {int((cover == 0).sum())} alone, {int((cover > 0).sum())} from the front, {int((cover < 0).sum())} from all sides, "
              f"cover up to {abs(cover).max():.2f} m, sizes {min(2 * np.sqrt(rows[:, 3] * rows[:, 7])):.2f} to {max(2 * np.sqrt(rows[:, 3] * rows[:, 7])):.2f} m"
              + (f", {lost} far triangles without a pane" if lost else "") + (f", {more} more vertices" if more else ""))
    print(f"{total} panes")


if __name__ == "__main__":
    main(sys.argv[1:])
