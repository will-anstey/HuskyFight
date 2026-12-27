"""Finds faces that flicker: two surfaces that look the same way, overlap and lie less than 5 mm apart.

    Tools/.venv/bin/python Tools/campus/clash.py [chunk ...] [--outside] [--together] [--jobs 4] [--list 12]

Without names it goes through all chunks, one at a time. --outside looks only at what is drawn from outside (sections with the
role exterior); --together puts all named chunks into one test, so that walls of neighbours are compared too. The result is a
table by pairs of materials with the area and one place for each.
"""
import argparse
import glob
import os
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import shapely

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import hfa  # noqa: E402

CHUNKS = os.path.join(os.path.dirname(os.path.dirname(HERE)), "Assets/world/chunks")
GAP, AREA = 0.005, 6e-4


def load(names, outside):
    """Triangles of the nearest level: corners, material number, section number, and the two name lists."""
    T, M, S, mats, secs = [], [], [], {}, []
    for name in names:
        meta, a = hfa.read(os.path.join(CHUNKS, name + ".hfa"))[-2:]
        if "position" not in a:
            continue
        P, I = a["position"].reshape(-1, 3), a["index"].reshape(-1)
        for s in meta["sections"]:
            if outside and s["role"] != "exterior":
                continue
            secs.append((name, s["name"]))
            for l in s["lods"][:1]:
                for q in l["submeshes"]:
                    t = P[I[q["indexOffset"]:q["indexOffset"] + q["indexCount"]].reshape(-1, 3)]
                    T.append(t)
                    M.append(np.full(len(t), mats.setdefault(q["material"], len(mats))))
                    S.append(np.full(len(t), len(secs) - 1))
    if not T:
        return np.zeros((0, 3, 3)), np.zeros(0, int), np.zeros(0, int), [], []
    return np.concatenate(T).astype(float), np.concatenate(M), np.concatenate(S), list(mats), secs


def pairs(T):
    """Index pairs with the overlapping area and its middle."""
    o = (T.min((0, 1)) + T.max((0, 1))) / 2
    A = T - o
    n = np.cross(A[:, 1] - A[:, 0], A[:, 2] - A[:, 0])
    k = np.linalg.norm(n, axis=1)
    good = np.flatnonzero(k > 2 * AREA)
    A, n = A[good], n[good] / k[good, None]
    d = (A.mean(1) * n).sum(1)
    r = np.round(n, 3) + 0.0
    found = {}
    for shift in (0.0, 0.5):
        key = np.column_stack([r, np.floor(d / (2 * GAP) + shift)])
        _, g, c = np.unique(key, axis=0, return_inverse=True, return_counts=True)
        g = g.reshape(-1)
        use = np.flatnonzero(c[g] > 1)
        if not len(use):
            continue
        N = n[use]
        e = np.where(np.abs(N[:, 1:2]) > 0.9, (1.0, 0, 0), (0, 1.0, 0))
        u = np.cross(e, r[use])
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        v = np.cross(r[use], u)
        q = np.stack([np.einsum("ijk,ik->ij", A[use], u), np.einsum("ijk,ik->ij", A[use], v)], -1)
        q[..., 0] += g[use][:, None] * 4000.0                      # every plane at a place of its own
        poly = shapely.polygons(np.concatenate([q, q[:, :1]], 1))
        i, j = shapely.STRtree(poly).query(poly)
        w = i < j
        i, j = i[w], j[w]
        # far enough inside each other, and close in depth
        gap = np.abs(((A[use[j]].mean(1) - A[use[i]].mean(1)) * N[i]).sum(1))
        w = gap < GAP
        i, j = i[w], j[w]
        x = shapely.intersection(poly[i], poly[j])
        s = shapely.area(x)
        w = (s > AREA) & (s > 0.0015 * shapely.length(x))
        c = shapely.get_coordinates(shapely.centroid(x[w]))
        for a, b, f, (cx, cy), h in zip(use[i[w]], use[j[w]], s[w], c, use[i[w]]):
            p = u_at(A[h], n[h], r[h], cx - g[h] * 4000.0, cy) + o
            found[(int(good[a]), int(good[b]))] = (float(f), p)
    return found


def u_at(t, n, r, x, y):
    e = np.array((1.0, 0, 0) if abs(n[1]) > 0.9 else (0, 1.0, 0))
    u = np.cross(e, r)
    u /= np.linalg.norm(u)
    return u * x + np.cross(r, u) * y + r * (t.mean(0) @ r)


def check(names, outside, show):
    T, M, S, mats, secs = load(names, outside)
    if not len(T):
        return names, 0.0, []
    table = defaultdict(lambda: [0, 0.0, None, 0.0, None])
    for (i, j), (area, p) in pairs(T).items():
        k = tuple(sorted((mats[M[i]], mats[M[j]])))
        t = table[k]
        t[0] += 1
        t[1] += area
        if area > t[3]:
            t[2:] = [p, area, (secs[S[i]], secs[S[j]])]
    rows = sorted(((v[1], v[0], k, v[2], v[4]) for k, v in table.items()), key=lambda r: -r[0])
    return names, sum(r[0] for r in rows), rows[:show]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("chunks", nargs="*")
    ap.add_argument("--outside", action="store_true")
    ap.add_argument("--together", action="store_true")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--list", type=int, default=12)
    ap.add_argument("--sum", action="store_true", help="one table for all chunks")
    a = ap.parse_args()
    names = a.chunks or sorted(os.path.basename(p)[:-4] for p in glob.glob(os.path.join(CHUNKS, "*.hfa")))
    jobs = [names] if a.together else [[n] for n in names]
    total, every = 0.0, defaultdict(lambda: [0.0, 0, 0, None, 0.0])
    with ProcessPoolExecutor(min(6, a.jobs)) as ex:
        for ns, area, rows in ex.map(check, jobs, [a.outside] * len(jobs), [9999 if a.sum else a.list] * len(jobs)):
            total += area
            if a.sum:
                for s, n, k, at, ((c0, s0), (c1, s1)) in rows:
                    kind = "+".join(sorted({"shell" if q.startswith("shell") or q.endswith("outside") else "ground" if c.startswith("ground") else "tile" if c.startswith("town") else "inside" for c, q in ((c0, s0), (c1, s1))}))
                    t = every[(kind, *k)]
                    t[0], t[1], t[2] = t[0] + s, t[1] + n, t[2] + 1
                    if s > t[4]:
                        t[3], t[4] = (c0, s0 if s0 == s1 else s0 + " / " + s1, at), s
                continue
            if rows:
                print(f"{ns[0] if len(ns) == 1 else str(len(ns)) + ' chunks'}: {area:.2f} m2")
            for s, n, (p, q), at, ((c0, s0), (c1, s1)) in rows:
                where = s0 if s0 == s1 else f"{s0} / {s1}"
                print(f"   {s:8.3f} m2 {n:5d}x  {p} / {q}  at ({at[0]:.2f}, {at[1]:.2f}, {at[2]:.2f})  {where}{'' if c0 == c1 else '  ' + c0 + ' / ' + c1}")
    for (kind, p, q), (s, n, c, (c0, where, at), _) in sorted(every.items(), key=lambda t: -t[1][0])[:a.list]:
        print(f"{s:9.2f} m2 {n:6d}x {c:4d} chunks  {kind:12s} {p} / {q}  {c0} ({at[0]:.2f}, {at[1]:.2f}, {at[2]:.2f}) {where}")
    print(f"together {total:.2f} m2")


if __name__ == "__main__":
    main()
