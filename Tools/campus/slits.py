"""Finds slits in the outer skin of the campus buildings by calculation: places where somebody outside can look into a storey
past the edge of a wall, a roof or an underside. Also lists lamps of the shell that stand in a column.

    Tools/.venv/bin/python Tools/campus/slits.py [building ...] [--baked] [--full] [--jobs 4] [--each]

Every wall is cut by upright planes. In each cut, lines of sight run from eyes at several distances (also from below an
overhanging storey) towards the joints: the foot of a storey, its top, the ground. A line that reaches the inside of the building
before it meets the drawn skin is a slit. --baked looks at the chunks on disk instead of building the shells anew; --full looks at
the whole height of every wall, windows included (some minutes).
"""
import argparse
import math
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import shapely
from shapely.geometry import LineString, Point

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
warnings.filterwarnings("ignore", category=RuntimeWarning)
import plan as P  # noqa: E402

CHUNKS = os.path.join(os.path.dirname(os.path.dirname(HERE)), "Assets/world/chunks")
STEP, EYES = 0.01, (-14.0, -6.0, -3.0, -1.4)


def skin_new(p):
    import shell
    part = shell.build(p)
    T, lamps = [], []
    for s in part.sections:
        for g in ("full", "glass"):
            if g in s.groups:
                for m, a in s.groups[g].arrays().items():
                    t = a["position"][a["index"].reshape(-1, 3)].astype(float)
                    T.append(t)
                    if m.startswith("light_") and s.role == "exterior":
                        lamps.append(t)
    return np.concatenate(T), lamps, part.col.arrays()["col_box"]


def skin_baked(p):
    import hfa
    meta, a = hfa.read(os.path.join(CHUNKS, p.id + ".hfa"))[-2:]
    T, lamps, X, I = [], [], a["position"].reshape(-1, 3).astype(float), a["index"].reshape(-1)
    for s in meta["sections"]:
        if s["role"] == "exterior" and s["lods"]:
            for q in s["lods"][0]["submeshes"]:
                t = X[I[q["indexOffset"]:q["indexOffset"] + q["indexCount"]].reshape(-1, 3)]
                T.append(t)
                if q["material"].startswith("light_"):
                    lamps.append(t)
    return np.concatenate(T), lamps, a["col_box"].reshape(-1, 10)


def shut_doors(p):
    """The leaves of the doors, which are not part of the shell."""
    out, level = [], {f.level: f.y for f in p.floors}
    for o in p.openings:
        if o.kind != "window":
            a, e, n, _ = p.edge_frame(o.edge)
            d = p.wall / 2 + 0.02
            q = [(a[0] + e[0] * x - n[0] * d, level[o.floor] + y, a[1] + e[1] * x - n[1] * d) for x, y in ((o.x0, o.sill), (o.x1, o.sill), (o.x1, o.head), (o.x0, o.head))]
            out += [[q[0], q[1], q[2]], [q[0], q[2], q[3]]]
    return np.array(out, float).reshape(-1, 3, 3)


def cut(T, o, e, inward):
    """Segments (d, y) in which the triangles meet the upright plane through o across the wall direction e."""
    s = (T[:, :, 0] - o[0]) * e[0] + (T[:, :, 2] - o[1]) * e[1]
    k = (s.min(1) < 0) & (s.max(1) > 0)
    T, s = T[k], s[k]
    d = (T[:, :, 0] - o[0]) * inward[0] + (T[:, :, 2] - o[1]) * inward[1]
    q = np.stack([d, T[:, :, 1]], 2)
    pts, ok = [], []
    for a, b in ((0, 1), (1, 2), (2, 0)):
        den = s[:, a] - s[:, b]
        u = np.where(np.abs(den) > 1e-12, s[:, a] / np.where(np.abs(den) > 1e-12, den, 1), -1)
        pts.append(q[:, a] + (q[:, b] - q[:, a]) * u[:, None])
        ok.append((s[:, a] > 0) != (s[:, b] > 0))
    pts, ok = np.stack(pts, 1), np.stack(ok, 1)
    i = np.argsort(~ok, axis=1, kind="stable")[:, :2]
    r = np.arange(len(pts))
    return np.stack([pts[r, i[:, 0]], pts[r, i[:, 1]]], 1)


def first_hit(E, V, S):
    """Smallest u with E + u V on a segment, for every direction V."""
    a, w = S[:, 0], S[:, 1] - S[:, 0]
    den = V[:, None, 0] * w[None, :, 1] - V[:, None, 1] * w[None, :, 0]
    r = a - E
    u = (r[None, :, 0] * w[None, :, 1] - r[None, :, 1] * w[None, :, 0]) / np.where(np.abs(den) > 1e-12, den, np.nan)
    v = (r[None, :, 0] * V[:, None, 1] - r[None, :, 1] * V[:, None, 0]) / np.where(np.abs(den) > 1e-12, den, np.nan)
    u = np.where((v >= -1e-3) & (v <= 1 + 1e-3) & (u > 1e-3), u, np.inf)
    return np.nanmin(u, axis=1, initial=np.inf)


def entry(E, V, R):
    """Smallest u at which the line comes into one of the boxes (d0, d1, y0, y1)."""
    best = np.full(len(V), np.inf)
    for d0, d1, y0, y1 in R:
        with np.errstate(divide="ignore", invalid="ignore"):
            a, b = (d0 - E[0]) / V[:, 0], (d1 - E[0]) / V[:, 0]
            c, d = (y0 - E[1]) / V[:, 1], (y1 - E[1]) / V[:, 1]
        lo, hi = np.maximum(np.fmin(a, b), np.fmin(c, d)), np.minimum(np.fmax(a, b), np.fmax(c, d))
        ok = (lo < hi) & (hi > 0)
        best = np.where(ok, np.minimum(best, np.maximum(lo, 0)), best)
    return best


def check(job):
    id, baked, full = job
    p = P.plan_all()[id]
    T, lamps, boxes = skin_baked(p) if baked else skin_new(p)
    T = np.concatenate([T, shut_doors(p)])
    inner = [(b.polygon.buffer(-(p.wall + 0.10), join_style="mitre"), b.y0 + 0.04, b.y1 - 0.08) for b in p.bands]
    solid = [b.polygon.buffer(0.5) for b in p.bands]                    # no eyes within 50 cm of the building itself
    out = []
    around = [(q.footprint, q.height) for q in P.plan_all().values() if q.id != id and q.footprint.distance(p.footprint) < 15]
    for i, info in enumerate(p.edge_info):
        b, ln = p.bands[info.band], info.length
        if ln < 0.8:
            continue
        a, e, nn, _ = p.edge_frame(i)
        a, e, inward = np.array(a, float), np.array(e, float), -np.array(nn, float)
        d, u = [(T[:, :, 0] - a[0]) * w[0] + (T[:, :, 2] - a[1]) * w[1] for w in (inward, e)]
        near = (d.max(1) > -15) & (d.min(1) < 30) & (u.max(1) > 0) & (u.min(1) < ln)
        N = T[near]
        xs = np.linspace(0.27, ln - 0.27, int(min(14, max(2, ln / 2.2))) + 1)
        if full:                                                        # the middle of windows, their frames, what is between them
            ws = [o for o in p.openings if o.edge == i]
            xs = sorted({round(v, 3) for o in ws[:: max(1, len(ws) // 5)] for v in (o.x0 + 0.02, o.x0 + 0.31 * (o.x1 - o.x0), o.x1 + 0.03) if 0.05 < v < ln - 0.05} | set(xs[:: max(1, len(xs) // 4)]))
        joints = [y for y in ([b.y0] if info.band else [p.ground]) + [b.y1] if y > info.party + 0.4]              # below that a neighbour hides the wall
        for x in xs:
            o = a + e * x
            S = cut(N, o, e, inward)
            if not len(S):
                continue
            line = LineString([tuple(o - inward * 16), tuple(o + inward * 30)])
            R = []
            for g, y0, y1 in inner:
                q = line.intersection(g)
                for s in getattr(q, "geoms", [q]):
                    if not s.is_empty and s.geom_type == "LineString":
                        d = sorted((c[0] - o[0]) * inward[0] + (c[1] - o[1]) * inward[1] for c in s.coords)
                        R.append((d[0], d[-1], y0, y1))
            for yj in (joints if not full else [None] if b.y1 > info.party + 1 else []):
                ys = np.arange(yj - 0.45, yj + 0.35, STEP) if yj is not None else np.arange(max(b.y0, p.ground, info.party) + 0.03, b.y1 - 0.03, 2 * STEP)
                yj = ys[len(ys) // 2] if yj is None else yj
                eyes = [(d, p.ground + 1.7) for d in EYES] + [(-8.0, yj + 1.7)]
                if info.band:
                    low = p.bands[info.band - 1].polygon
                    eyes += [(d, p.ground + 1.7) for d in (0.5, 1.2) if not low.buffer(0.2).contains(Point(o + inward * d)) and b.y0 > p.ground + 2.2]
                for E in eyes:
                    q = Point(o + inward * E[0])
                    if any(g.contains(q) for g, k in zip(solid, p.bands) if k.y0 - 0.3 < E[1] < k.y1 + 0.3) or any(g.contains(q) for g, y in around if E[1] < y):
                        continue
                    if E[0] < 0 and any(g.intersects(LineString([q, Point(o - inward * 0.3)])) for g, y in around if y > E[1]):
                        continue
                    E = np.array(E)
                    V = np.column_stack([np.full(len(ys), 0.0 - E[0]), ys - E[1]]) if E[0] < 0 else np.column_stack([np.linspace(-1, 1, len(ys)), np.full(len(ys), yj - E[1])])
                    bad = entry(E, V, R) < first_hit(E, V, S) - 2e-3
                    if bad.any():
                        k = int(np.flatnonzero(bad)[0])
                        out.append((id, i, info.band, round(float(o[0]), 1), round(float(ys[k] if E[0] < 0 else yj), 2), round(float(o[1]), 1), int(bad.sum()), "below" if E[0] > 0 else f"{-E[0]:.0f} m", (round(float(E[0]), 2), round(float(E[1]), 2))))
                        break
    return out, lamps_in_columns(id, lamps, boxes)


def lamps_in_columns(id, lamps, boxes):
    """Small light surfaces whose outline overlaps a slender upright box of the collision."""
    out = []
    B = boxes[(boxes[:, 4] > 0.9) & (np.maximum(boxes[:, 3], boxes[:, 5]) < 0.9)] if len(boxes) else boxes
    if not lamps or not len(B):
        return out
    T = np.concatenate(lamps)
    c = T.mean(1)
    key = np.round(c / 0.6).astype(int)
    for k in np.unique(key, axis=0):
        t = T[(key == k).all(1)]
        lo, hi = t.reshape(-1, 3).min(0), t.reshape(-1, 3).max(0)
        if (hi - lo)[[0, 2]].max() > 2.5:
            continue
        g = shapely.box(lo[0], lo[2], hi[0], hi[2])
        for b in B:
            if b[1] - b[4] < hi[1] and b[1] + b[4] > lo[1] - 0.05:
                a = -2 * math.atan2(b[7], b[9])
                u, v = np.array([math.cos(a), math.sin(a)]) * b[3], np.array([-math.sin(a), math.cos(a)]) * b[5]
                q = shapely.Polygon([b[[0, 2]] + u + v, b[[0, 2]] - u + v, b[[0, 2]] - u - v, b[[0, 2]] + u - v])
                if g.intersection(q).area > 0.002:
                    out.append((id, *[round(float(w), 1) for w in (lo + hi) / 2]))
                    break
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("ids", nargs="*")
    ap.add_argument("--baked", action="store_true")
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--each", action="store_true")
    o = ap.parse_args()
    from build import ELSEWHERE
    ids = o.ids or [i for i, p in P.plan_all().items() if i not in ELSEWHERE and not p.spec.get("builder") and not (o.full and p.style.get("kind") == "garage")]
    slits, lamps = {}, []
    with ProcessPoolExecutor(min(o.jobs, len(ids))) as ex:
        for id, (r, l) in zip(ids, ex.map(check, [(i, o.baked, o.full) for i in ids])):
            lamps += l
            if r:
                slits[id] = r
    print(f"{len(ids)} buildings, {len(slits)} with slits, {sum(map(len, slits.values()))} places; {len(lamps)} lamps in columns")
    for id, r in sorted(slits.items(), key=lambda t: -len(t[1])):
        r.sort(key=lambda t: (t[6] > 78, -t[6]))                       # openings over the whole height that was looked at come last
        print(f"  {id:34s} {sum(t[6] <= 78 for t in r):4d} slits {sum(t[6] > 78 for t in r):4d} open  " + "  ".join(f"band {b} wall {i} ({x}, {y}, {z}) {w} cm from {d}" for _, i, b, x, y, z, w, d, _ in (r if o.each else r[:3])))
    for l in lamps:
        print("  lamp in a column:", *l)


if __name__ == "__main__":
    main()
