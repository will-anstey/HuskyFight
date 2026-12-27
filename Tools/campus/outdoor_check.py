"""Looks for mistakes in finished chunks: things in the way of the trains, faces that lie in the same plane (they flicker),
props in walls, in each other or in the air.

    Tools/.venv/bin/python Tools/campus/outdoor_check.py [trains] [faces] [props] [--dir Assets/world] [--extra DIR] [--only ground_,ruggles]

--extra: folder with newer chunk files that replace those of the same name. Without a list all three checks run.
"""
import argparse
import glob
import json
import math
import os
import sys
from collections import defaultdict

import numpy as np
import shapely
from shapely import STRtree

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "Tools"))
import hfa  # noqa: E402

CELL = 0.2                       # grid of the face test in metres
NEAR = 0.005                     # faces closer than this flicker
SLICES = ((0.05, 0.6), (0.6, 1.2), (1.2, 2.0), (2.0, 3.0), (3.0, 4.2), (4.2, 5.5), (5.5, 7.0), (7.0, 9.0), (9.0, 40.0))
TREES = ("tree_",)
SOFT = ("shrub", "hedge")        # plants may touch each other
RACK = ("bike",)                 # bicycles stand in their racks
JOIN = ("fence_", "hedge", "shrub", "bench_", "bike_rack", "chair_", "table_", "barrier")     # rows of the same thing may touch


class Prop:
    cache = {}

    def __init__(self, name):
        _, m, a = hfa.read(os.path.join(ROOT, "Assets/props", name + ".hfa"))
        i = np.concatenate([a["index"].reshape(-1)[s["indexOffset"]:s["indexOffset"] + s["indexCount"]] for s in m["lods"][0]["submeshes"]])
        self.P = a["position"][np.unique(i)].astype(float)
        self.tree = name.startswith(TREES)
        self.by_scale = {}
        self.hull = self.hulls(1.0)

    def hulls(self, scale):
        """Outline (x, z) of the scaled model in every height band, None where it has nothing. Outer leaves of trees do not count."""
        k = round(float(scale), 1)
        if k not in self.by_scale:
            out = []
            for lo, hi in SLICES:
                q = self.P[(self.P[:, 1] * k >= lo) & (self.P[:, 1] * k < hi)][:, [0, 2]] * k
                if len(q) < 3 or np.ptp(q[:, 0]) < .02 or np.ptp(q[:, 1]) < .02:
                    out.append(None)
                    continue
                r = np.hypot(q[:, 0], q[:, 1])
                if self.tree:
                    q = q[r <= np.percentile(r, 92)]
                h = shapely.convex_hull(shapely.multipoints(q))
                out.append(np.array(h.exterior.coords) if h.geom_type == "Polygon" else None)
            self.by_scale[k] = out
        return self.by_scale[k]

    @classmethod
    def get(cls, name):
        if name not in cls.cache:
            cls.cache[name] = cls(name)
        return cls.cache[name]


class World:
    def __init__(self, folder, extra=None, only=None):
        files = {os.path.basename(p)[:-4]: p for p in glob.glob(os.path.join(folder, "chunks", "*.hfa"))}
        if extra:
            files.update({os.path.basename(p)[:-4]: p for p in glob.glob(os.path.join(extra, "*.hfa"))})
        self.tri, self.inst = [], []                # (chunk, material, role, (n,3,3)), (chunk, prefab, (3,4))
        for n, p in sorted(files.items()):
            if only and not n.startswith(only):
                continue
            _, m, a = hfa.read(p)
            for s in m["sections"]:
                for q in (s["lods"][0]["submeshes"] if s["lods"] else []):
                    t = a["index"].reshape(-1)[q["indexOffset"]:q["indexOffset"] + q["indexCount"]].reshape(-1, 3)
                    self.tri.append((n, q["material"], s["role"], a["position"][t].astype(float)))
            if "inst_prefab" in a:
                for k, x in zip(a["inst_prefab"].reshape(-1), a["inst_transform"].reshape(-1, 3, 4)):
                    self.inst.append((n, m["prefabs"][int(k)], x.astype(float)))


# ---------------------------------------------------------------- trains
def trains(w, manifest):
    """Every triangle and prop vertex inside the space that a train sweeps."""
    size = {"train_green_car": (1.50, 3.95), "train_orange_car": (1.45, 3.70), "train_commuter_car": (1.57, 4.74)}
    bad = defaultdict(list)
    for line in manifest.get("trains", []):
        p = np.array(line["path"])
        hw, h = size[line["mesh"]]
        l = shapely.linestrings(p[:, [0, 2]])
        zone = l.buffer(hw + 0.10, cap_style="flat")
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p[:, [0, 2]], axis=0), axis=1))]
        shapely.prepare(zone)
        x0, z0, x1, z1 = zone.bounds
        deep = -4.985 if line["line"] == "green" else -3.1005          # behind the black walls in the tunnels

        def test(P, name):
            k = shapely.contains_xy(zone, P[:, 0], P[:, 2])
            if not k.any():
                return
            q = P[k]
            y = np.interp(shapely.line_locate_point(l, shapely.points(q[:, [0, 2]])), s, p[:, 1])
            k = (q[:, 1] > y + 0.30) & (q[:, 1] < y + h) & (y > deep)
            if k.any():
                bad[(line["name"], name)].append(q[k][0].round(1).tolist())
        for n, mat, role, t in w.tri:
            lo, hi = t.min(1), t.max(1)
            k = (hi[:, 0] > x0) & (lo[:, 0] < x1) & (hi[:, 2] > z0) & (lo[:, 2] < z1) & (hi[:, 1] > p[:, 1].min() + 0.3) & (lo[:, 1] < p[:, 1].max() + h)
            t = t[k]
            if not len(t):
                continue
            hull = shapely.convex_hull(shapely.multipoints(t[:, :, [0, 2]]))
            t = t[shapely.intersects(zone, hull)]
            for v in t:
                m = int(min(120, max(2, math.ceil(np.linalg.norm(v - np.roll(v, 1, 0), axis=1).max() / 0.25))))
                a, b = np.meshgrid(np.arange(m + 1), np.arange(m + 1))
                g = a + b <= m
                a, b = a[g] / m, b[g] / m
                test(v[0] * (1 - a - b)[:, None] + v[1] * a[:, None] + v[2] * b[:, None], f"{n}: {mat}")
        for n, prefab, x in w.inst:
            c = x[:, 3]
            if x0 - 15 < c[0] < x1 + 15 and z0 - 15 < c[2] < z1 + 15 and shapely.dwithin(zone, shapely.points(c[0], c[2]), 14):
                test(Prop.get(prefab).P @ x[:, :3].T + c, f"{n}: prop {prefab}")
    for (line, what), at in sorted(bad.items()):
        print(f"  in the way of {line}: {what}  {len(at)} places, for example {at[:2]}")
    print(f"trains: {len(bad)} obstacles on {len(manifest.get('trains', []))} tracks")
    return len(bad)


# ---------------------------------------------------------------- faces in one plane
def raster(t, U, V, N, cell):
    """Grid samples inside triangles: (cell u, cell v, height along N, triangle)."""
    u, v, h = t @ U, t @ V, t @ N
    a = (np.stack([u, v], -1) / cell - (0.137, 0.293))
    lo, hi = np.ceil(a.min(1)).astype(int), np.floor(a.max(1)).astype(int)
    n = np.maximum(hi - lo + 1, 0)
    cnt = n[:, 0] * n[:, 1]
    k = np.flatnonzero(cnt)
    idx = np.repeat(k, cnt[k])
    first = np.repeat(np.cumsum(cnt[k]) - cnt[k], cnt[k])
    j = np.arange(len(idx)) - first
    gx, gy = lo[idx, 0] + j % n[idx, 0], lo[idx, 1] + j // n[idx, 0]
    p, q, r = a[idx, 0], a[idx, 1], a[idx, 2]
    d = (q[:, 0] - p[:, 0]) * (r[:, 1] - p[:, 1]) - (q[:, 1] - p[:, 1]) * (r[:, 0] - p[:, 0])
    d = np.where(np.abs(d) < 1e-9, np.inf, d)
    b = ((gx - p[:, 0]) * (r[:, 1] - p[:, 1]) - (gy - p[:, 1]) * (r[:, 0] - p[:, 0])) / d
    c = ((q[:, 0] - p[:, 0]) * (gy - p[:, 1]) - (q[:, 1] - p[:, 1]) * (gx - p[:, 0])) / d
    e = 1e-3
    ok = (b > e) & (c > e) & (b + c < 1 - e) & np.isfinite(d)
    return gx[ok], gy[ok], (h[idx, 0] * (1 - b - c) + h[idx, 1] * b + h[idx, 2] * c)[ok], idx[ok]


def faces(w, mine):
    """Pairs of faces that look the same way and lie closer than NEAR, at least one of them from the chunks in mine."""
    tiles = defaultdict(list)
    names, mats = [], []
    for n, mat, role, t in w.tri:
        if role == "interior":
            continue
        code = len(names)
        names.append(n)
        mats.append(mat)
        c = np.floor(t.mean(1)[:, [0, 2]] / 64).astype(int)
        for key in np.unique(c, axis=0):
            k = (c == key).all(1)
            tiles[tuple(key)].append((code, t[k]))
    own = np.array([n.startswith(mine) for n in names])
    found = defaultdict(lambda: [0, None, defaultdict(int)])
    for key, items in tiles.items():
        if not own[[c for c, _ in items]].any():
            continue
        T = np.concatenate([t for _, t in items])
        src = np.concatenate([np.full(len(t), c) for c, t in items])
        nn = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
        l = np.linalg.norm(nn, axis=1)
        k = l > 1e-4
        T, src, nn = T[k], src[k], nn[k] / l[k][:, None]
        seen = set()
        for shift in (0.0, 0.5):
            q = np.floor(nn * 40 + 0.25 + shift).astype(int)
            code = (q[:, 0] + 100) * 40000 + (q[:, 1] + 100) * 200 + q[:, 2] + 100
            order = np.argsort(code, kind="stable")
            for g in np.split(order, np.flatnonzero(np.diff(code[order])) + 1):
                if len(g) < 2:
                    continue
                N = nn[g].sum(0)
                N /= np.linalg.norm(N)
                U = np.cross(N, (0, 0, 1.0) if abs(N[2]) < 0.8 else (1.0, 0, 0))
                U /= np.linalg.norm(U)
                a, b, h, i = raster(T[g], U, np.cross(N, U), N, CELL)
                if len(a) < 2:
                    continue
                o = np.lexsort((h, b, a))
                a, b, h, i = a[o], b[o], h[o], g[i[o]]
                same = (a[1:] == a[:-1]) & (b[1:] == b[:-1]) & (h[1:] - h[:-1] < NEAR) & (own[src[i[1:]]] | own[src[i[:-1]]])
                for j in np.flatnonzero(same):
                    x, y = i[j], i[j + 1]
                    if (x, y, a[j], b[j]) in seen:
                        continue
                    seen.add((x, y, a[j], b[j]))
                    f = found[tuple(sorted((f"{names[src[x]]}: {mats[src[x]]}", f"{names[src[y]]}: {mats[src[y]]}")))]
                    f[0] += 1
                    f[2][tuple(T[x].mean(0).round(1).tolist())] += 1
                    if f[1] is None:
                        f[1] = T[x].mean(0).round(1).tolist()
    total = sum(f[0] for f in found.values()) * CELL ** 2
    sums = defaultdict(lambda: [0.0, None, 0, []])
    for (a, b), (n, at, spots) in found.items():
        k = tuple(sorted((a.split(": ")[1] + ("" if a.startswith(mine) else " (building)"), b.split(": ")[1] + ("" if b.startswith(mine) else " (building)"))))
        s = sums[k]
        s[0] += n * CELL ** 2
        s[2] += 1
        s[1] = s[1] or (a.split(":")[0], b.split(":")[0], at)
        s[3] += [(round(m * CELL ** 2, 2), q) for q, m in spots.items()]
    for k, (m2, at, n, spots) in sorted(sums.items(), key=lambda v: -v[1][0])[:40]:
        print(f"  {m2:8.2f} m2  {k[0]} / {k[1]}   {n} places, {at}" + (f"  {sorted(spots, reverse=True)[:6]}" if len(mine) == 1 else ""))
    print(f"faces: {total:.1f} m2 of faces closer than {NEAR * 1000:.0f} mm in {len(sums)} pairs of materials")
    return total


# ---------------------------------------------------------------- props
def props(w, mine, limit=6):
    import plan
    from outdoor_osm import Osm
    from outdoor_layout import NOT_BUILT
    P = plan.plan_all()
    solids = [(p.footprint, p.height, p.id) for p in P.values() if p.id != "ruggles_station"]
    known = STRtree([s[0] for s in solids])
    for f, g in Osm().buildings():
        hit = known.query(g, predicate="intersects")
        if f["building"] in NOT_BUILT or f["demolished"] or f.id == 29803203 or sum(solids[i][0].intersection(g).area for i in hit) > 0.35 * g.area:
            continue
        solids.append((g, 10.0, "other"))
    stree = STRtree([s[0].buffer(-0.02) for s in solids])
    # ground: highest walkable surface at points, from horizontal faces of all chunks
    inst = [(n, p, x) for n, p, x in w.inst if n.startswith(mine)]
    report = defaultdict(list)
    shapes = []                               # (slice, polygon, instance)
    for i, (n, p, x) in enumerate(inst):
        f = float(np.linalg.norm(x[:, 0]))
        for k, h in enumerate(Prop.get(p).hulls(f if p.startswith(TREES) else 1.0)):
            if h is not None:
                q = h @ (x[[0, 2]][:, [0, 2]].T / (f if p.startswith(TREES) else 1.0)) + x[[0, 2], 3]
                shapes.append((k, shapely.polygons(q), i))
    for k in range(len(SLICES)):
        s = [(g, i) for kk, g, i in shapes if kk == k]
        if not s:
            continue
        polys = np.array([g for g, _ in s], object)
        a, b = stree.query(polys, predicate="intersects")
        for u, v in zip(a, b):
            n, p, x = inst[s[u][1]]
            g, h, name = solids[v]
            if SLICES[k][0] + x[1, 3] > h:
                continue
            area = polys[u].intersection(g).area
            deep = area / max(polys[u].area, 1e-6)
            if area > 0.01 and (deep > 0.02 or not p.startswith(TREES)):
                report[("in a building", p)].append((round(deep, 2), name, x[[0, 1, 2], 3].round(1).tolist()))
        t = STRtree(polys)
        a, b = t.query(polys, predicate="intersects")
        for u, v in zip(a, b):
            if u >= v:
                continue
            i, j = s[u][1], s[v][1]
            p, q = inst[i][1], inst[j][1]
            tree = p.startswith(TREES) or q.startswith(TREES)
            if tree and (k >= 1 and p.startswith(TREES) and q.startswith(TREES) or any(z.startswith(SOFT) for z in (p, q)) and k == 0):
                continue
            if p.startswith(RACK) and q.startswith(RACK):
                continue
            if any(p.startswith(z) and q.startswith(z) for z in JOIN) or all(z.startswith(SOFT) for z in (p, q)) or i == j:
                continue
            area = polys[u].intersection(polys[v]).area
            if area > 0.02 * min(polys[u].area, polys[v].area) and area > 0.004:
                report[("in each other", " + ".join(sorted((p, q))))].append((round(area, 3), SLICES[k][0], inst[i][2][[0, 1, 2], 3].round(1).tolist()))
    # height above the ground
    feet = np.array([x[:, 3] for _, _, x in inst])
    best = np.full(len(inst), np.inf)
    signed = np.zeros(len(inst))
    pts = shapely.points(feet[:, [0, 2]])
    ptree = STRtree(pts)
    for n, mat, role, t in w.tri:
        nn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        l = np.linalg.norm(nn, axis=1)
        k = (nn[:, 1] > 0.5 * l) & (l > 1e-6)
        if not k.any():
            continue
        t, nn = t[k], nn[k]
        c, v = ptree.query(shapely.polygons(t[:, :, [0, 2]]), predicate="intersects")
        y = t[c, 0, 1] - ((feet[v, 0] - t[c, 0, 0]) * nn[c, 0] + (feet[v, 2] - t[c, 0, 2]) * nn[c, 2]) / nn[c, 1]
        dist = np.abs(feet[v, 1] - y)
        for i, dd, yy in zip(v, dist, y):
            if dd < best[i]:
                best[i], signed[i] = dd, feet[i, 1] - yy
    for i, (n, p, x) in enumerate(inst):
        if best[i] > 0.05 and not p.startswith(("light_", "sign_exit", "banner", "poster")):
            report[("not on the ground", p)].append((round(float(signed[i]), 2) if np.isfinite(best[i]) else None, x[[0, 1, 2], 3].round(1).tolist()))
    total = 0
    for (kind, what), v in sorted(report.items(), key=lambda r: (r[0][0], -len(r[1]))):
        total += len(v)
        print(f"  {kind}: {what}  {len(v)}x  {sorted(v, key=str, reverse=True)[:limit // 2]}")
    print(f"props: {total} findings among {len(inst)} props")
    return total


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("what", nargs="*")
    ap.add_argument("--dir", default=os.path.join(ROOT, "Assets/world"))
    ap.add_argument("--extra")
    ap.add_argument("--trains", help="json file with a list of TrainLine entries")
    ap.add_argument("--only", default="ground_,ruggles_station,backdrop,columbus_840")
    a = ap.parse_args()
    what = a.what or ["trains", "faces", "props"]
    w = World(a.dir, a.extra)
    mine = tuple(a.only.split(","))
    m = json.load(open(os.path.join(a.dir, "campus.json")))
    if a.trains:
        m["trains"] = json.load(open(a.trains))
    bad = 0
    if "trains" in what:
        bad += trains(w, m)
    if "faces" in what:
        bad += faces(w, mine) > 0.5
    if "props" in what:
        bad += props(w, mine)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
