"""Backs: closes surfaces that players see from behind. A late step for the chunk files and for the props that stand in them.

    Tools/.venv/bin/python Tools/campus/backs.py [chunk ...] [--check] [--no-props] [--places 5000] [--seen file.npz] [--report file.json]

The renderer draws every surface from one side only. Builders leave out what they think nobody sees: the inside of a bar, the lower side of
a floor, the far side of a panel. Where somebody does see it, there is a hole: one looks through a door frame into the wall, through a
parapet onto the street. This step looks around from everywhere a player can be (the places of the navigation mesh, and points in the air,
because everybody arrives with a glider), finds the triangles that show their back, and gives those a second face that looks the other way.

* A back has the material of its front. Large floors, decks and roofs get plain concrete out of doors and white plaster indoors, lamps and
  screens a dark housing, outer walls plaster where one sees them from a room. An inner wall that stands across a window shows closed blinds
  to the street.
* The black curtains in the tunnels (CURTAIN) stay open from behind: trains and people go through them.
* Triangles in the same plane right beside a visible one are closed too, since a player can stand between two of the places.
* No back is laid over a face that already looks the same way there, otherwise the two would flicker (clash.py looks for that).
* Only what is drawn changes, neither collision nor glass. The step may run again on its output: what is closed shows no back any more.

--check only looks and tells how much is left. With names, only these chunks are written, and only places near them are used. The places come from Assets/world/nav.hfa, so
after a change of the map: build.py, hf-tool bake-nav, then this, and nothing else has to be baked again. The looking is done by backs.c and
takes about 13 minutes and 7 GB for the 100,000 places of the whole campus. --seen keeps its result, for another go at the rest of the work
with the same map.
"""
import argparse
import ctypes
import glob
import itertools
import json
import os
import subprocess
import sys
import tempfile
import time
from collections import defaultdict

import numpy as np
import shapely

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import hfa  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(HERE))
CHUNKS, PROPS = os.path.join(ROOT, "Assets/world/chunks"), os.path.join(ROOT, "Assets/props")
RES = 384                                           # pixels along the edge of a picture of 90 degrees
EPS = 0.012                                         # so much nearer than what is drawn, in metres
EYE = 1.62
INDOOR = 4                                          # flag of a polygon of the navigation mesh
LEAST = 9 * 4 / RES ** 2                            # solid angle of nine pixels: what has to show from one place
OFTEN = 40 * 4 / RES ** 2                           # or from all places together
BESIDE = 1.5                                        # triangles of the same plane so near to a visible one are closed as well
FLAT = 0.0055                                       # faces of one plane
SPECK = 0.01                                        # square metres of overlap that do not matter
WIDE = 5.0                                          # square metres from which a level face counts as a floor
GLASS = 4                                           # surface tag; the colours of such faces are pane numbers
PLAIN = (200, 50, 0, 128)                           # vertex colour of a back that is not made of what its front is made of
AROUND = 45.0                                       # with names, one looks around from places so near to these chunks
CURTAIN = (0, 0, 0, 100)                            # vertex colour of faces that are open from behind on purpose, see tubes() in outdoor_rail.py
BEHIND = 1.2                                        # so close behind a window a wall counts as standing across it
THIN = ("frame", "metal", "rubber", "plastic", "fabric", "glass", "louver", "curb", "roof", "light", "glow")   # not the material of a wall
ONE_SIDED_PROPS = {"sink_counter"}                  # its top has no holes: a lower side would show inside the basins


# ---------------------------------------------------------------- materials

def materials():
    """Name -> (mode for backs.c, does it glow, is it glass that breaks) for every material of the game."""
    out = {}
    for p in glob.glob(os.path.join(ROOT, "Assets", "**", "materials*.json"), recursive=True):
        for k, v in json.load(open(p)).items():
            f = set(v.get("flags") or [])
            mode = 2 if f & {"glass", "water", "alphaTest", "foliage"} else 1 if "twoSided" in f else 0      # one looks between leaves, too
            out[k] = (mode, bool(v.get("emissive") or v.get("emissiveMap")), v.get("surface") == GLASS)
    return out


def back_material(name, up, area, indoors, glows, glass):
    """What the other side of a face is made of. up: height of its normal; area: square metres of its plane nearby."""
    if "screen" in name:
        return "plastic_black"
    if (glows or glass) and not (name == "light_warm" and up > -0.5):
        return "metal_grey"                         # lamps, mirrors, dark windows, but not the inside of a globe of milky glass
    if up > 0.7 and area > WIDE:
        return "drywall_white" if indoors else "concrete_smooth"
    return name


# ---------------------------------------------------------------- the world as backs.c wants it

class Soup:
    """Triangles of many meshes in groups (levels of detail), and where each of them comes from."""

    def __init__(self):
        self.tri, self.mode, self.group, self.sub, self.off = [], [], [], [], []
        self.box, self.range, self.source = [], [], []          # per group; source: (file number, section number or None, level)
        self.n = 0

    def add(self, P, I, level, box, near, far, source, mats):
        g = len(self.range)
        self.range.append((near, far))
        self.box.append(box)
        self.source.append(source)
        for k, s in enumerate(level["submeshes"]):
            a, c = s["indexOffset"], s["indexCount"] // 3 * 3
            if c:
                self.tri.append(P[I[a:a + c]].reshape(-1, 9))
                self.mode.append(np.full(c // 3, mats.get(s["material"], (0,))[0], np.uint8))
                self.group.append(np.full(c // 3, g, np.int32))
                self.sub.append(np.full(c // 3, k, np.int32))
                self.off.append(np.arange(a, a + c, 3, dtype=np.int64))

    def finish(self, cell):
        """Sorts by group and place, and draws boxes around the triangles of each cell. No cell: one per group."""
        self.tri = np.ascontiguousarray(np.concatenate(self.tri), np.float32)
        self.mode, self.group, self.sub, self.off = (np.concatenate(x) for x in (self.mode, self.group, self.sub, self.off))
        key = self.group.astype(np.int64) << 40
        if cell:
            q = np.floor(self.tri.reshape(-1, 3, 3).mean(1) / np.array(cell)).astype(np.int64) + 4096
            key = key | q[:, 0] << 26 | q[:, 2] << 13 | q[:, 1]
        o = np.argsort(key, kind="stable")
        self.tri, self.mode, self.group, self.sub, self.off, key = self.tri[o], self.mode[o], self.group[o], self.sub[o], self.off[o], key[o]
        cut = np.r_[0, np.flatnonzero(np.diff(key)) + 1, len(key)].astype(np.int64)
        X = self.tri.reshape(-1, 3, 3)
        self.cluster = cut
        self.cluster_box = np.ascontiguousarray(np.concatenate([np.minimum.reduceat(X.min(1), cut[:-1]), np.maximum.reduceat(X.max(1), cut[:-1])], 1), np.float32)
        self.first = np.searchsorted(self.group[cut[:-1]], np.arange(len(self.range) + 1)).astype(np.int32)
        self.range, self.box = np.array(self.range, np.float32), np.array(self.box, np.float32)
        return self


def levels(lods, draw=None):
    """(near, far) of every level that the renderer uses: no more than four."""
    lods = lods if len(lods) <= 4 else lods[:3] + lods[-1:]
    near = 0.0
    for l in lods:
        far = min(l["maxDistance"], draw or 1e9)
        yield l, near, far
        near = far


def shut(meta):
    """Leaves of closed doors and closed lifts as triangles that are seen from both sides (material "door")."""
    out = []

    def quad(c, u, v):
        c, u, v = (np.asarray(q, np.float64) for q in (c, u, v))
        out.extend(((c - u - v, c + u - v, c + u + v), (c - u - v, c + u + v, c - u + v)))
    for d in meta.get("doors", ()):
        w, h, (x, y, z) = d["width"] / 2 + 0.06, d["height"] / 2, d["position"]
        quad((x, y + h, z), (np.cos(d["yaw"]) * w, 0, np.sin(d["yaw"]) * w), (0, h + 0.06, 0))
    for e in meta.get("elevators", ()):
        side, front = np.array([np.cos(e["yaw"]), 0, np.sin(e["yaw"])]) * e["width"] / 2, np.array([np.sin(e["yaw"]), 0, -np.cos(e["yaw"])]) * (e["depth"] / 2 + 0.05)
        for stop in e["stops"]:
            up = np.array([0, e["height"] / 2 + 0.1, 0])
            c = np.array([e["position"][0], stop["y"], e["position"][2]]) + up
            for s in (-1, 1):
                quad(c + s * side, front, up), quad(c + s * front, side, up), quad(c + s * up, side, front)
    return np.array(out, np.float32).reshape(-1, 3)


def load(mats, doors=False):
    """Everything that is drawn. doors: with all doors and lifts shut, which the game draws by itself."""
    files = sorted(glob.glob(os.path.join(CHUNKS, "*.hfa")))
    W, P, names, first, inst, group, boxes = Soup(), Soup(), [], {}, [], [], []
    for f, path in enumerate(files):
        _, meta, a = hfa.read(path)
        if "position" in a and len(a["position"]):
            pos, idx = a["position"].reshape(-1, 3), a["index"].reshape(-1)
            for k, s in enumerate(meta["sections"]):
                for l, near, far in levels(s["lods"], s.get("drawDistance")):
                    W.add(pos, idx, l, s["bounds"]["min"] + s["bounds"]["max"], near, far, (f, k, s["lods"].index(l)), mats)
        q = shut(meta) if doors else ()
        if len(q):
            W.add(q, np.arange(len(q)), dict(submeshes=[dict(material="door", indexOffset=0, indexCount=len(q))]), np.concatenate([q.min(0), q.max(0)]).tolist(), 0.0, 1e9, (f, None, 0), {"door": (1,)})
        if len(a.get("inst_prefab", ())):
            here = []
            for n in meta["prefabs"]:
                if n not in first:
                    _, m, b = hfa.read(os.path.join(PROPS, n + ".hfa"))
                    g = len(P.range)
                    for l, near, far in levels(m["lods"]):
                        P.add(b["position"].reshape(-1, 3), b["index"].reshape(-1), l, m["bounds"]["min"] + m["bounds"]["max"], near, far, (len(names), None, m["lods"].index(l)), mats)
                    first[n] = (g, len(P.range) - g, np.array(m["bounds"]["min"]), np.array(m["bounds"]["max"]))
                    names.append(n)
                here.append(first[n])
            p, M = a["inst_prefab"].reshape(-1), a["inst_transform"].reshape(-1, 3, 4).astype(np.float64)
            lo, hi = np.array([h[2] for h in here])[p], np.array([h[3] for h in here])[p]
            c = np.einsum("nij,nj->ni", M[:, :, :3], (lo + hi) / 2) + M[:, :, 3]
            e = np.einsum("nij,nj->ni", np.abs(M[:, :, :3]), (hi - lo) / 2)
            inst.append(M.reshape(-1, 12))
            group.append(np.array([h[:2] for h in here])[p])
            boxes.append(np.concatenate([c - e, c + e], 1))
    W.finish((8.0, 5.0, 8.0)), P.finish(None)
    P.first = P.first.astype(np.int32)
    return files, names, W, P, np.ascontiguousarray(np.concatenate(inst), np.float32), np.ascontiguousarray(np.concatenate(group), np.int32), np.ascontiguousarray(np.concatenate(boxes), np.float32)


# ---------------------------------------------------------------- places

def places(cell, seed=1, most=0, rooms=False):
    """Eyes, how far each looks, and the share of the view above which a place counts as inside something. rooms: only places indoors."""
    rng = np.random.default_rng(seed)
    _, meta, a = hfa.read(os.path.join(ROOT, "Assets/world/nav.hfa"))
    p = a["polygon"]
    c = np.ascontiguousarray(p[:, :3]).view(np.float32).reshape(-1, 3)
    main = p[:, 10] == meta["main"]
    _, part = np.unique(p[:, 10], return_inverse=True)              # of the rest only large pieces: roofs, not the tops of cupboards
    part = part.reshape(-1)
    lo, hi = np.full((part.max() + 1, 3), 1e9), np.full((part.max() + 1, 3), -1e9)
    np.minimum.at(lo, part, c), np.maximum.at(hi, part, c)
    large = ((hi - lo)[:, 0] > 2.5) & ((hi - lo)[:, 2] > 2.5)
    use = (main | large[part]) & (((p[:, 7] >> 8 & INDOOR) != 0) | (not rooms))
    c, main = c[use], main[use]
    o = np.lexsort((rng.random(len(c)), ~main))                     # of each cell, take a place that can be reached on foot
    c, main = c[o], main[o]
    _, i = np.unique(np.floor(c / np.array([cell, 2.2, cell])).astype(np.int64), axis=0, return_index=True)
    c, main = c[i], main[i]
    eye = np.where(rng.random(len(c)) < 0.85, EYE, 1.05)            # some crouch
    E = c + np.stack([0 * eye, eye, 0 * eye], 1)
    reach = np.where(rng.random(len(c)) < 0.12, 700.0, 120.0)
    limit = np.where(main, 3.0, 0.8)
    if most and most < len(E):
        k = rng.permutation(len(E))[:most]
        E, reach, limit = E[k], reach[k], limit[k]
    if rooms:
        return tuple(np.ascontiguousarray(q, np.float32) for q in (E, reach, limit))
    # In the air: a grid over the campus, denser near the ground
    b = json.load(open(os.path.join(ROOT, "Assets/world/campus.json"))).get("playBounds") or dict(min=[-536, 0, -444], max=[536, 0, 500])
    air = []
    for height, step in ((9, 36), (22, 36), (45, 48), (80, 72), (160, 120)):
        x, z = np.meshgrid(np.arange(b["min"][0], b["max"][0], step), np.arange(b["min"][2], b["max"][2], step))
        q = np.stack([x.ravel(), np.full(x.size, float(height)), z.ravel()], 1)
        air.append(q + (rng.random(q.shape) - 0.5) * (step, 0.3 * height, step))
    air = np.concatenate(air)
    if most:
        air = air[rng.permutation(len(air))[:most // 10]]
    return (np.ascontiguousarray(np.concatenate([E, air]), np.float32), np.concatenate([reach, np.full(len(air), 1500.0)]).astype(np.float32),
            np.concatenate([limit, np.full(len(air), 0.8)]).astype(np.float32))


# ---------------------------------------------------------------- looking

def library():
    src = os.path.join(HERE, "backs.c")
    work = os.path.join(os.environ.get("CLAUDE_JOB_DIR") or tempfile.gettempdir(), "tmp" if os.environ.get("CLAUDE_JOB_DIR") else "", "hf_backs")
    out = os.path.join(work, "backs.dylib")
    if not os.path.exists(out) or os.path.getmtime(out) < os.path.getmtime(src):
        os.makedirs(work, exist_ok=True)
        subprocess.run(["clang", "-O3", "-ffast-math", "-Wall", "-shared", "-o", out, src], check=True)
    return ctypes.CDLL(out)


def look(W, P, inst, group, boxes, at, res=RES, threads=0, down=None, most=4_000_000):
    """What shows its back, per triangle. down: per place the sine below which a ray has to meet something; then also `holes`, see voids.py."""
    E, reach, limit = at
    n = len(W.tri) + len(P.tri)
    out = dict(view=np.zeros(len(E), np.float32), sum=np.zeros(n, np.float32), best=np.zeros(n, np.float32), place=np.full(n, -1, np.int32), count=np.zeros(n, np.int32))
    if down is not None:
        holes, found = np.zeros(most, np.dtype([("place", np.int32), ("way", np.float32, 3), ("view", np.float32)])), ctypes.c_int32(0)
        down = np.ascontiguousarray(np.broadcast_to(down, len(E)), np.float32)
    v = lambda a: a.ctypes.data_as(ctypes.c_void_p)  # noqa: E731
    i64, f32 = ctypes.c_int64, ctypes.c_float
    library().hf_backs(v(W.box), v(W.range), v(W.first), len(W.range), v(W.cluster_box), v(W.cluster), v(W.tri), v(W.mode), i64(len(W.tri)),
                       v(P.range), v(P.first), len(P.range), v(P.cluster), v(P.tri), v(P.mode), i64(len(P.tri)),
                       v(inst), v(group), v(boxes), len(inst), v(E), v(reach), v(limit), len(E), res, f32(EPS), threads or max(2, (os.cpu_count() or 8) - 2),
                       v(out["view"]), v(out["sum"]), v(out["best"]), v(out["place"]), v(out["count"]),
                       *((v(down), v(holes), most, ctypes.byref(found)) if down is not None else (None, None, 0, None)))
    if down is not None:
        if found.value > most:
            print(f"more than {most} views into nothing: only the first ones are kept", flush=True)
        out["holes"] = holes[:min(found.value, most)]
    return out


# ---------------------------------------------------------------- choosing

WIDTH = 0.6
SHIFTS = tuple(itertools.product((0.0, 0.5), repeat=4))
TWO = ((0.5, 0.5, 0.5, 0.0), (0.2, 0.2, 0.2, 0.5))


class Planes:
    """The triangles of a soup by the plane in which they lie."""

    def __init__(self, tri):
        self.T = tri.reshape(-1, 3, 3).astype(np.float64)
        n = np.cross(self.T[:, 1] - self.T[:, 0], self.T[:, 2] - self.T[:, 0])
        l = np.linalg.norm(n, axis=1)
        self.area = l / 2
        self.n = n / np.maximum(l, 1e-12)[:, None]
        self.d = (self.T.mean(1) * self.n).sum(1)

    def key(self, i, turned=False, shift=TWO[0], extra=None):
        """Numbers that agree for triangles of one plane that look the same way. turned: as if they looked the other way.

        The bins are wide, since this is only the first sieve: 500 m from the origin, a lean of 0.02 degrees moves a plane by 20 cm. Two
        planes that belong together may still fall into neighbouring bins, but not with every one of SHIFTS."""
        s = -1.0 if turned else 1.0
        k = np.floor(np.column_stack([self.n[i] * s * 50, self.d[i] * s / WIDTH]) + shift).astype(np.int64)
        h = (k[:, 0] + 100) * 203 + k[:, 1] + 100
        h = (h * 203 + k[:, 2] + 100) * 200003 + k[:, 3]
        return h if extra is None else h * 1000003 + extra


def frame(n):
    e = np.array((1.0, 0, 0) if abs(n[1]) > 0.9 else (0, 1.0, 0))
    u = np.cross(e, n)
    u /= np.linalg.norm(u)
    return u, np.cross(n, u)


def beside(Q, marked, pool, owner, shifts=TWO):
    """Unmarked triangles of `pool` in the plane and mesh of a marked one, not farther than BESIDE from it. Returns them and the nearest marked ones."""
    if len(shifts) > 1:
        p, m = np.concatenate([beside(Q, marked, pool, owner, (q,)) for q in shifts], 1)
        p, i = np.unique(p, return_index=True)
        return p, m[i]
    out = [np.zeros((2, 0), np.int64)]
    a, b = Q.key(marked, False, shifts[0], owner[marked]), Q.key(pool, False, shifts[0], owner[pool])
    keep = np.isin(b, a)
    pool, b = pool[keep], b[keep]
    oa, ob = np.argsort(a, kind="stable"), np.argsort(b, kind="stable")
    marked, a, pool, b = marked[oa], a[oa], pool[ob], b[ob]
    lo, hi = Q.T.min(1), Q.T.max(1)
    keys, sa = np.unique(a, return_index=True)
    ea = np.r_[sa[1:], len(a)]
    sb, eb = np.searchsorted(b, keys), np.searchsorted(b, keys, side="right")
    for i in np.flatnonzero(eb > sb):
        m, p = marked[sa[i]:ea[i]], pool[sb[i]:eb[i]]
        for part in np.array_split(p, max(1, len(p) * len(m) // 4_000_000)):
            g = np.maximum(0, np.maximum(lo[part][:, None] - hi[m][None], lo[m][None] - hi[part][:, None]))
            n = Q.n[m[0]]
            d = (g ** 2).sum(2)
            d[np.abs((Q.T[part].mean(1) @ n)[:, None] - (Q.T[m].mean(1) @ n)[None]) >= FLAT] = np.inf          # another level
            j = d.argmin(1)
            k = (d[np.arange(len(part)), j] < BESIDE ** 2) & (Q.n[part] @ n > 0.9998)
            out.append(np.stack([part[k], m[j[k]]]))
    return np.concatenate(out, 1)


def meeting(Q, S, backs, solid, alone):
    """Pairs (position in `backs`, triangle) that lie in one plane, touch, and look the same way once the back is turned.

    The triangle is a front, or another back that is larger. Only what is drawn together counts: triangles of one level of detail, and of
    different sections whose levels are drawn at the same distance. alone: every mesh stands for itself (props)."""
    lo, hi, mid = Q.T.min(1) - FLAT, Q.T.max(1) + FLAT, Q.T.mean(1)
    flat = lambda i: shapely.box(lo[i, 0], lo[i, 2], hi[i, 0], hi[i, 2])  # noqa: E731
    _, part = np.unique([f"{q[0]} {q[1]}" for q in S.source], return_inverse=True)
    group, near, far = S.group, S.range[:, 0], S.range[:, 1]
    rank = np.zeros(len(Q.T), np.int64)
    rank[backs[np.argsort(-Q.area[backs], kind="stable")]] = np.arange(len(backs))

    def apart(q, o, way):
        "The distance of two nearly parallel planes where the triangles meet. Between their centres it says nothing: walls of neighbours lean."
        c = (np.maximum(lo[q], lo[o]) + np.minimum(hi[q], hi[o])) / 2
        return np.abs(((c - mid[q]) * Q.n[q]).sum(1) - way * ((c - mid[o]) * Q.n[o]).sum(1))
    out = []
    for others, back in ((solid, False), (backs, True)):
        use = np.zeros(len(others), bool)
        for shift in SHIFTS:
            use |= np.isin(Q.key(others, back, shift), Q.key(backs, True, shift))
        others = others[use]
        tree = shapely.STRtree(flat(others))
        for rows in np.array_split(np.arange(len(backs)), len(backs) // 4000 + 1):
            i, j = tree.query(flat(backs[rows]))
            i, j = rows[i], others[j]
            for test in (lambda q, o: (lo[o, 1] < hi[q, 1]) & (hi[o, 1] > lo[q, 1]),
                         lambda q, o: (Q.n[q] * Q.n[o]).sum(1) * (1 if back else -1) > 0.999,  # noqa: B023
                         lambda q, o: apart(q, o, 1 if back else -1) < FLAT,  # noqa: B023
                         lambda q, o: (group[q] == group[o]) | (not alone) & (part[group[q]] != part[group[o]]) & (near[group[q]] < far[group[o]]) & (near[group[o]] < far[group[q]]),
                         lambda q, o: (rank[o] < rank[q]) | (not back)):  # noqa: B023
                k = np.flatnonzero(test(backs[i], j))
                i, j = i[k], j[k]
            out.append(np.stack([i, j], 1))
    return np.concatenate(out)


def covered(Q, backs, pairs):
    """For every back that others lie upon: the part of it that they leave free.

    Returns {position in `backs`: None when nothing is left, or triangles as barycentric weights (n, 3, 3)}."""
    over, out = defaultdict(list), {}
    for i, j in pairs.tolist():
        over[i].append(j)
    for i, c in over.items():
        t, n = Q.T[backs[i]], -Q.n[backs[i]]
        u, v = frame(n)
        flat = lambda q: np.stack([(q - t[0]) @ u, (q - t[0]) @ v], -1)  # noqa: E731, B023
        own, area = shapely.polygons(flat(t)), Q.area[backs[i]]
        rest = shapely.difference(own, shapely.union_all(shapely.polygons(flat(Q.T[c])), grid_size=1e-4), grid_size=1e-4)
        left = shapely.area(rest)
        if area - left < min(0.02 * area, SPECK):
            continue
        rest = shapely.buffer(shapely.buffer(rest, -0.002, join_style="mitre"), 0.002, join_style="mitre")      # no slivers
        if left < 0.03 * area and left < 0.1 or shapely.is_empty(rest):
            out[i] = None
            continue
        q = [g for g in shapely.get_parts(shapely.constrained_delaunay_triangles(rest)) if shapely.area(g) > 1e-6]
        q = np.array([shapely.get_coordinates(g)[:3] for g in q])
        if not len(q):
            out[i] = None
            continue
        A = np.vstack([flat(t).T, np.ones(3)])
        out[i] = np.linalg.solve(A, np.concatenate([q, np.ones((*q.shape[:2], 1))], 2).reshape(-1, 3).T).T.reshape(-1, 3, 3)
    return out


def indoors(S, Q, eyes, inner):
    """For every eye: is the first thing above it the ceiling of a room? inner: per group, whether it belongs to an interior."""
    level = np.flatnonzero((np.abs(Q.n[:, 1]) > 0.3) & (Q.area > 0.02) & (S.range[S.group, 0] < 1))
    lo, hi = Q.T[level].min(1), Q.T[level].max(1)
    i, j = shapely.STRtree(shapely.box(lo[:, 0], lo[:, 2], hi[:, 0], hi[:, 2])).query(shapely.points(eyes[:, [0, 2]]))
    j = level[j]
    p, t, n = eyes[i], Q.T[j], Q.n[j]
    side = np.stack([(t[:, (k + 1) % 3, 0] - t[:, k, 0]) * (p[:, 2] - t[:, k, 2]) - (t[:, (k + 1) % 3, 2] - t[:, k, 2]) * (p[:, 0] - t[:, k, 0]) for k in range(3)], 1)
    y = t[:, 0, 1] - ((p[:, 0] - t[:, 0, 0]) * n[:, 0] + (p[:, 2] - t[:, 0, 2]) * n[:, 2]) / n[:, 1]
    ok = np.flatnonzero(((side >= 0).all(1) | (side <= 0).all(1)) & (y > p[:, 1] + 0.05))
    ok = ok[np.lexsort((y[ok], i[ok]))]
    u, first = np.unique(i[ok], return_index=True)
    out = np.zeros(len(eyes), bool)
    out[u] = inner[S.group[j[ok[first]]]]
    return out


def across(T, n, meta, a, mats):
    """Which of these inner walls stand close behind a window of the outer wall. T, n: triangles and the normals of their fronts."""
    out, idx, col = np.zeros(len(T), bool), a["index"].reshape(-1), a["color"].reshape(-1, 4)
    glass = [idx[q["indexOffset"]:q["indexOffset"] + q["indexCount"]] for s in meta["sections"] if s["role"] == "exterior" and s["lods"] for q in s["lods"][0]["submeshes"] if mats.get(q["material"], (0, 0, 0))[2]]
    if not glass or not len(T) or not len(a.get("panes", ())):
        return out
    k = np.unique(np.ascontiguousarray(col[np.concatenate(glass)]).view(np.uint32)).astype(np.int64)
    w = a["panes"].reshape(-1, 12)[k[(k > 0) & (k <= len(a["panes"]))] - 1].astype(np.float64)
    front = np.cross(w[:, 4:7], w[:, 8:11])
    c, half = w[:, :3], np.abs(w[:, 4:7]) * w[:, 3:4] + np.abs(w[:, 8:11]) * w[:, 7:8]
    lo, hi = T.min(1), T.max(1)
    i, j = shapely.STRtree(shapely.box(*(c - half - BEHIND)[:, [0, 2]].T, *(c + half + BEHIND)[:, [0, 2]].T)).query(shapely.box(lo[:, 0], lo[:, 2], hi[:, 0], hi[:, 2]))
    u = np.stack([n[:, 2], 0 * n[:, 0], -n[:, 0]], 1)               # along the wall
    u /= np.maximum(np.linalg.norm(u, axis=1), 1e-9)[:, None]
    s = (T * u[:, None]).sum(2)                                     # where its corners lie along it
    gap = -((c[j] - T[i, 0]) * n[i]).sum(1)                         # the window is on the side of the back
    at, wide = (c[j] * u[i]).sum(1), (half[j] * np.abs(u[i])).sum(1)
    ok = (gap > 0) & (gap < BEHIND) & (np.abs((front[j] * n[i]).sum(1)) > 0.9)
    ok &= (np.minimum(s[i].max(1), at + wide) - np.maximum(s[i].min(1), at - wide) > 0.05)
    ok &= (np.minimum(hi[i, 1], c[j, 1] + half[j, 1]) - np.maximum(lo[i, 1], c[j, 1] - half[j, 1]) > 0.05)
    out[i[ok]] = True
    return out


# ---------------------------------------------------------------- writing

def turned(a, n):
    """Normals the other way, whatever they are stored as."""
    return -n if a.dtype.kind == "f" else np.clip(-n.astype(np.int32), np.iinfo(a.dtype).min, np.iinfo(a.dtype).max).astype(a.dtype)


def write(path, todo):
    """todo: (section or None, level, submesh, first index, barycentric weights or None, material) per back. Returns the number of triangles added."""
    kind, meta, a = hfa.read(path)
    idx, V = a["index"].reshape(-1), len(a["position"])
    lods = lambda s, l: (meta["lods"] if s is None else meta["sections"][s]["lods"])[l]  # noqa: E731
    other = lambda s, l, m, k: lods(s, l)["submeshes"][k]["material"] != m  # noqa: E731
    more = {k: [] for k in ("position", "normal", "uv", "color")}
    extra, count, made = defaultdict(list), 0, V
    groups = defaultdict(list)
    for s, l, k, o, w, m in todo:
        groups[(s, l, m, other(s, l, m, k))].append((o, w))
    for (*key, plain), rows in groups.items():
        key, start = tuple(key), len(more["color"])
        whole = np.array([idx[o:o + 3] for o, w in rows if w is None], np.int64).reshape(-1, 3)
        if len(whole):
            ids, inv = np.unique(whole, return_inverse=True)
            for q in more:
                more[q].append(turned(a[q], a[q][ids]) if q == "normal" else a[q][ids])
            extra[key].append(inv.reshape(-1, 3)[:, ::-1] + made)
            made += len(ids)
            count += len(whole)
        for o, w in rows:
            if w is None:
                continue
            t = idx[o:o + 3]
            for q in more:
                x = w.reshape(-1, 3) @ a[q][t].astype(np.float64)
                if q == "normal" and a[q].dtype.kind == "f":
                    x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)
                x = (x if a[q].dtype.kind == "f" else np.round(x)).astype(a[q].dtype)
                more[q].append(turned(a[q], x) if q == "normal" else x)
            f = np.arange(made, made + 3 * len(w)).reshape(-1, 3)
            p = more["position"][-1].astype(np.float64)[f - made]
            n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
            wrong = (n * more["normal"][-1].astype(np.float64)[f[:, 0] - made]).sum(1) < 0
            f[wrong] = f[wrong][:, ::-1]
            extra[key].append(f)
            made += 3 * len(w)
            count += len(w)
        if plain:
            more["color"][start:] = [np.tile(np.array(PLAIN, a["color"].dtype), (len(c), 1)) for c in more["color"][start:]]
    out, size, moved = [], 0, {}
    places_ = [(s, l) for s in ([None] if "sections" not in meta else range(len(meta["sections"]))) for l in range(len(meta["lods"] if s is None else meta["sections"][s]["lods"]))]
    for s, l in places_:
        subs = lods(s, l)["submeshes"]
        for q in subs:
            add = extra.pop((s, l, q["material"]), None)
            was = (q["indexOffset"], q["indexCount"])
            if add is None and was in moved:                       # two levels that share their triangles
                q["indexOffset"] = moved[was]
                continue
            part = [idx[was[0]:was[0] + was[1]].astype(np.uint32)] + [f.astype(np.uint32).reshape(-1) for f in add or ()]
            q["indexOffset"], q["indexCount"] = size, int(sum(len(x) for x in part))
            moved.setdefault(was, size)                             # the old range comes first, so it can be shared even with backs behind it
            out += part
            size += q["indexCount"]
        for key in [k for k in extra if k[:2] == (s, l)]:
            part = np.concatenate(extra.pop(key)).astype(np.uint32).reshape(-1)
            subs.append(dict(material=key[2], indexOffset=size, indexCount=len(part)))
            out.append(part)
            size += len(part)
    assert not extra
    b = dict(a)
    b["index"] = np.concatenate(out).reshape((-1,) + a["index"].shape[1:])
    for q in more:
        b[q] = np.concatenate([a[q], *more[q]]).astype(a[q].dtype)
    hfa.write(path, kind, meta, b)
    return count


# ---------------------------------------------------------------- all together

def tell(text, t0):
    print(f"{time.time() - t0:5.0f} s  {text}", flush=True)


def table(names, weights, n=14):
    c = defaultdict(float)
    for k, w in zip(names, weights):
        c[k] += w
    return ", ".join(f"{k} {v:.1f}" for k, v in sorted(c.items(), key=lambda q: -q[1])[:n])


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("chunks", nargs="*", help="write only these")
    ap.add_argument("--check", action="store_true", help="look, but write nothing")
    ap.add_argument("--no-props", action="store_true", help="leave the props as they are")
    ap.add_argument("--cell", type=float, default=2.8, help="metres between two places")
    ap.add_argument("--places", type=int, default=0, help="no more places than this (for a quick look)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--report", help="JSON file with the worst places")
    ap.add_argument("--seen", help="keep what was seen in this .npz file, or take it from there when it exists")
    a = ap.parse_args()
    t0, mats = time.time(), materials()
    files, names, W, P, inst, group, boxes = load(mats)
    at = places(a.cell, a.seed, a.places)
    if a.chunks:                                                    # from further away nothing new shows that the last full run has not seen
        box = [hfa.read(f)[1]["bounds"] for f in files if os.path.basename(f)[:-4] in a.chunks]
        near = np.any([((at[0] > np.array(b["min"]) - AROUND) & (at[0] < np.array(b["max"]) + AROUND)).all(1) for b in box], 0)
        at = tuple(q[near] for q in at)
    tell(f"{len(W.tri)} triangles of the campus, {len(P.tri)} of {len(names)} props that stand in {len(inst)} places; looking around from {len(at[0])}", t0)
    if a.seen and os.path.exists(a.seen):
        R = dict(np.load(a.seen))
    else:
        R = look(W, P, inst, group, boxes, at)
        if a.seen:
            np.savez_compressed(a.seen, **R)
    good = R["view"] < at[2]
    tell(f"{(~good).sum()} places lie inside something; from the others {100 * R['view'][good].mean() / (4 * np.pi):.3f} % of the view is a back", t0)

    metas = {}

    def meta(f, prop):
        if (f, prop) not in metas:
            metas[(f, prop)] = hfa.read(os.path.join(PROPS, names[f] + ".hfa") if prop else files[f])[1]
        return metas[(f, prop)]

    report, total = [], 0
    for prop, S, o in ((False, W, 0), (True, P, len(W.tri))):
        if prop and a.no_props:
            continue
        part = slice(o, o + len(S.tri))
        best, much, place = R["best"][part], R["sum"][part], R["place"][part]
        mark = np.flatnonzero((best >= LEAST) | (much >= OFTEN))
        src = S.source

        def material(i):
            f, s, l = src[S.group[i]]
            m = meta(f, prop)
            return (m["lods"] if s is None else m["sections"][s]["lods"])[l]["submeshes"][S.sub[i]]["material"]
        name = {int(i): material(i) for i in mark}
        key = [names[src[S.group[i]][0]] if prop else ("inside " if meta(src[S.group[i]][0], False)["sections"][src[S.group[i]][1]]["role"] == "interior" else "outside ") + name[int(i)] for i in mark]
        tell(f"{'props' if prop else 'campus'}: {len(mark)} triangles show their back: {table(key, much[mark])}", t0)
        order = mark[np.argsort(-best[mark])]
        for i in order[:4000]:
            f, s, l = src[S.group[i]]
            report.append(dict(what=names[f] if prop else os.path.basename(files[f])[:-4], section=None if prop else meta(f, False)["sections"][s]["name"], level=l, material=name[int(i)],
                               share=round(float(best[i]) / (4 * np.pi) * 100, 4), eye=[round(float(v), 2) for v in at[0][place[i]]], at=[round(float(v), 2) for v in S.tri[i].reshape(3, 3).mean(0)]))
        if a.check:
            continue
        Q = Planes(S.tri)
        solid = np.flatnonzero((S.mode == 0) & (Q.area > 1e-7))
        mark = mark[Q.area[mark] > 1e-7]
        owner = S.group.astype(np.int64) * 256 + S.sub
        free = np.setdiff1d(solid, mark)
        grown, by = beside(Q, mark, free, owner)
        backs, eye = np.concatenate([mark, grown]), place[np.concatenate([mark, by])]
        rest = covered(Q, backs, meeting(Q, S, backs, solid, prop))
        room, blind, stay = (np.zeros(len(backs), bool) for _ in range(3))
        if not prop:
            inner = np.array([meta(f, False)["sections"][s]["role"] == "interior" for f, s, l in src])
            seen, k = np.unique(eye, return_inverse=True)
            room = indoors(S, Q, at[0][seen].astype(np.float64), inner)[k.reshape(-1)]
            file = np.array([q[0] for q in src])[S.group[backs]]
            for f in np.unique(file):
                _, m, arrays = hfa.read(files[f])
                k = np.flatnonzero(file == f)
                corners = arrays["index"].reshape(-1)[S.off[backs[k]][:, None] + np.arange(3)]
                stay[k] = (arrays["color"].reshape(-1, 4)[corners] == CURTAIN).all((1, 2))
                k = k[inner[S.group[backs[k]]] & (np.abs(Q.n[backs[k], 1]) < 0.3)]
                blind[k] = across(Q.T[backs[k]], Q.n[backs[k]], m, arrays, mats)
        plane = Q.key(backs, extra=owner[backs])
        _, inv = np.unique(plane, return_inverse=True)
        area = np.bincount(inv.reshape(-1), Q.area[backs])[inv.reshape(-1)]
        todo, gone, kinds = defaultdict(list), 0, defaultdict(int)
        for i, t in enumerate(backs):
            w = rest.get(i, 0)
            if w is None:
                gone += 1
                continue
            f, s, l = src[S.group[t]]
            if prop and names[f] in ONE_SIDED_PROPS or not prop and a.chunks and os.path.basename(files[f])[:-4] not in a.chunks:
                continue
            if stay[i]:
                continue
            m = name.get(int(t)) or material(t)
            if (blind[i] or room[i] and not inner[S.group[t]]) and abs(Q.n[t, 1]) < 0.3 and area[i] > 0.5 and ("panel" in m or not any(w in m for w in THIN)):
                m = "int_blind" if blind[i] else "drywall_white"
            else:
                m = back_material(m, Q.n[t, 1], 0 if prop else area[i], not prop and inner[S.group[t]], *mats.get(m, (0, False, False))[1:])
            kinds[m] += 1
            todo[f].append((s, l, int(S.sub[t]), int(S.off[t]), None if isinstance(w, int) else w, m))
        added = 0
        for f, rows in sorted(todo.items()):
            added += write(os.path.join(PROPS, names[f] + ".hfa") if prop else files[f], rows)
        total += added
        tell(f"{'props' if prop else 'campus'}: {added} backs in {len(todo)} files ({len(mark)} seen, {len(grown)} beside them, {gone} are there already, {len(rest) - gone} cut to fit)", t0)
        if not prop:
            tell(f"        {kinds['int_blind']} blinds behind windows, {(room & ~inner[S.group[backs]]).sum()} of outer walls seen from a room, {stay.sum()} stay open", t0)
    if a.report:
        json.dump(report, open(a.report, "w"))
    tell("nothing written" if a.check else f"{total} triangles added", t0)


if __name__ == "__main__":
    main()
