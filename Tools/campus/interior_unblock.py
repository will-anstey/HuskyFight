"""Takes away furniture that closes a room or cuts a corner of it off.

Works on the floor plane of each storey with the same collision boxes as the walk check. Areas that only furniture separates from the
rest are joined by the shortest way through that furniture; the pieces on it are removed together with whatever stands on them.
Walls, stairs and everything that a hero room builds by itself stay as they are.

Afterwards `tidy` looks at the small pockets between furniture and wall into which one can climb, over a seat for example, but not out
again: a light piece moves a few centimetres, or a planter, a bin or a pile of cartons fills the gap, or a piece goes. Loot that nobody
can see from where people can stand moves to the nearest open floor, and loot under a raised floor comes up to it.
"""
import math

import numpy as np
import shapely

import interior_check as C
import interior_props as props
from interior_geom import fwd, right
from interior_room import hit, obb

RAD, CELL, FAR = 0.335, C.CELL, 60                 # capsule, cell, longest way through furniture in cells
WIDE, ROOMY = 0.42, 8.0                            # half the width that ways between furniture should have, in rooms from this area on
SMALL = 100                                        # cells; anything smaller than 1 m2 is no place of its own
LATE = ("toilet", "urinal", "sink", "shower", "bath", "kitchen", "fridge", "stove", "oven", "bed_", "piano", "machine", "fume", "treadmill", "rack", "turnstile", "desk_front")


def label(m):
    """Connected areas of a mask: (image of labels from 1, sizes)."""
    nz, nx = m.shape
    p = np.zeros((nz, nx + 2), np.int8)
    p[:, 1:-1] = m
    d = np.diff(p, axis=1)
    r, a = np.nonzero(d == 1)
    b = np.nonzero(d == -1)[1]
    n = len(r)
    up = list(range(n))

    def root(i):
        while up[i] != i:
            up[i] = up[up[i]]
            i = up[i]
        return i
    first = np.searchsorted(r, np.arange(nz + 1))
    A, E = a.tolist(), b.tolist()
    for j in range(nz - 1):
        i, k, i1, k1 = first[j], first[j + 1], first[j + 1], first[j + 2]
        while i < i1 and k < k1:
            if A[i] < E[k] and A[k] < E[i]:
                x, y = root(i), root(k)
                if x != y:
                    up[max(x, y)] = min(x, y)
            if E[i] < E[k]:
                i += 1
            else:
                k += 1
    roots = np.array([root(i) for i in range(n)], int)
    u, lab = np.unique(roots, return_inverse=True) if n else (np.zeros(0, int), np.zeros(0, int))
    img = np.zeros(nz * nx + 1, np.int32)
    np.add.at(img, r * nx + a, lab + 1)
    np.add.at(img, r * nx + b, -(lab + 1))                       # a run may end at the edge, where the next row begins: the sum still fits
    return np.cumsum(img)[:-1].reshape(nz, nx), np.bincount(lab + 1, weights=b - a, minlength=len(u) + 1).astype(int)


def grow(m):
    o = m.copy()
    o[1:] |= m[:-1]
    o[:-1] |= m[1:]
    o[:, 1:] |= m[:, :-1]
    o[:, :-1] |= m[:, 1:]
    return o


class Storey:
    def __init__(self, B, fl, boxes, tris, ty0, ty1, things, rad=RAD, least=0.0):
        self.fl, self.rad, g = fl, rad, C.Grid(fl.outline.bounds, fl.y - 0.55)
        self.g = g
        top = fl.y + 2.6
        for b in boxes[(boxes[:, 1] + boxes[:, 4] > g.y0) & (boxes[:, 1] - boxes[:, 4] < top)]:
            g.box(*b)
        for t in tris[(ty1 > g.y0) & (ty0 < top)]:
            g.tri(t)
        k = g.k(fl.y)
        o = g.occ
        low = (o & ~(o >> C.U(1))) & C._bits(k - 1, k + 1)
        hard = (o & C._bits(k + int(round(C.STEP / C.DY)) + 1, k + int(round(C.HEIGHT / C.DY)))) != 0
        self.X, self.Z = g.x0 + (np.arange(g.nx) + 0.5) * CELL, g.z0 + (np.arange(g.nz) + 0.5) * CELL
        xx, zz = np.meshgrid(self.X, self.Z)
        self.floor, self.hard = (low != 0) & shapely.contains_xy(shapely.buffer(fl.outline, -0.3), xx, zz), hard
        self.open = self.floor & ~self.widened(rad)
        self.n = np.zeros((g.nz, g.nx), np.int16)
        self.late = np.zeros((g.nz, g.nx), np.int16)
        self.box = {}
        for t in things:
            if t[1] + t[4] > fl.y + C.STEP + 0.05 and t[1] - t[4] < fl.y + C.HEIGHT and fl.y - 0.3 < t[1] + t[4] and t[1] - t[4] > fl.y - 0.6:
                self.box.setdefault(t[7], []).append(t)
                self.mark(t, 1)
        self.room = np.zeros((g.nz, g.nx), np.int32)
        self.spaces = [s for s in fl.spaces if not (s.solid or s.niche or s.void or s.shaft) and s.type not in ("stair", "elevator")]
        for i, s in enumerate(self.spaces):
            x0, z0, x1, z1 = s.poly.bounds
            w = g.window(x0, z0, x1, z1)
            if w is None:
                continue
            a = s.poly.buffer(-0.45)
            if a.is_empty:
                continue
            x, z = np.meshgrid(w[1][0], w[2][:, 0])
            if s.poly.area < least:                              # too small for wide ways: left alone
                self.open[w[0]] &= ~shapely.contains_xy(s.poly, x, z)
                continue
            self.room[w[0]][shapely.contains_xy(a, x, z)] = i + 1

    def widened(self, rad):
        """Cells whose distance to a wall is smaller than rad."""
        g, hard, wide, n = self.g, self.hard, self.hard.copy(), int(math.ceil(rad / CELL))
        for dj in range(-n, n + 1):
            for di in range(-n, n + 1):
                if (di or dj) and math.hypot(di, dj) * CELL <= rad:
                    wide[max(-dj, 0):g.nz + min(-dj, 0), max(-di, 0):g.nx + min(-di, 0)] |= hard[max(dj, 0):g.nz + min(dj, 0), max(di, 0):g.nx + min(di, 0)]
        return wide

    def near(self, t, X, Z, pad=0.0):
        r, f = right(t[6]), fwd(t[6])
        a = np.abs((X - t[0]) * r[0] + (Z - t[2]) * r[1]) - t[3]
        b = np.abs((X - t[0]) * f[0] + (Z - t[2]) * f[1]) - t[5]
        return np.hypot(np.maximum(a, 0), np.maximum(b, 0)) <= self.rad + pad

    def mark(self, t, v):
        e = math.hypot(t[3], t[5]) + self.rad
        w = self.g.window(t[0] - e, t[2] - e, t[0] + e, t[2] + e)
        if w is not None:
            m = self.near(t, w[1], w[2])
            self.n[w[0]][m] += v
            if t[8]:
                self.late[w[0]][m] += v

    def ways(self, walls):
        """One round: the ways that join what is still apart. walls: cells that this round leaves alone."""
        free = self.open & (self.n == 0)
        lab, size = label(free)
        if len(size) < 2:
            return []
        may = self.open & ~walls
        big = [i for i in np.argsort(-size[1:]) + 1 if size[i] >= SMALL]
        if not big:
            return []
        joined = np.zeros(len(size), bool)
        out, seen, when = [], np.zeros_like(free), np.full(free.shape, -1, np.int32)
        rooms = np.unique(self.room[self.open])
        has = np.zeros(len(self.spaces) + 1, bool)               # rooms with a joined place in them
        has[0] = True
        ids = np.unique(np.stack([lab[free], self.room[free]]), axis=1)
        inside = {}
        for i, r in ids.T:
            inside.setdefault(int(i), []).append(int(r))
        t = 0

        def join(i):
            joined[i] = True
            for r in inside.get(int(i), ()):
                has[r] = True
        for start in big:
            if joined[start]:
                continue
            join(start)
            front = lab == start
            seen |= front
            when[front] = t
            for _ in range(FAR):
                t += 1
                new = grow(front) & may & ~seen
                if not new.any():
                    break
                when[new] = t
                seen |= new
                front = new
                hit = np.unique(lab[new])
                for i in hit[hit > 0]:
                    if joined[i]:
                        continue
                    c = np.argwhere(new & (lab == i))[0]
                    if size[i] >= SMALL or not all(has[r] for r in inside.get(int(i), ())):
                        out.append(self.back(c, when, lab, joined))
                    join(i)
                    a = (lab == i) & ~seen
                    when[a] = t
                    seen |= a
                    front = front | a
                rr = np.unique(self.room[new])
                for r in rr[~has[rr]]:                           # a room so full that nobody can stand in it
                    c = np.argwhere(new & (self.room == r))[0]
                    out.append(self.back(c, when, lab, joined))
                    has[r] = True
        self.shut = [self.spaces[r - 1] for r in rooms if r and not has[r]]
        return [w for w in out if w]

    def back(self, c, when, lab, joined):
        """Cells from c back to a place that is joined already."""
        j, i = int(c[0]), int(c[1])
        path = [(j, i)]
        for _ in range(FAR * 3):
            best = None
            for dj, di in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                a, b = j + dj, i + di
                if 0 <= a < when.shape[0] and 0 <= b < when.shape[1] and 0 <= when[a, b] < when[j, i] and (best is None or when[a, b] < best[0]):
                    best = (when[a, b], a, b)
            if best is None:
                break
            _, j, i = best
            path.append((j, i))
            if lab[j, i] and joined[lab[j, i]]:
                break
        return path

    def blockers(self, path):
        p = np.array(path)
        x, z = self.X[p[:, 1]], self.Z[p[:, 0]]
        return [k for k, bs in self.box.items() if any(self.near(t, x, z, 0.02).any() for t in bs)]


# ---------------------------------------------------------------- pockets and loot

THIN = 0.31                                        # the slimmest capsule that the walk check lets stand
EYE, LOW, REACH = 1.62, 1.05, 1.5                  # eyes standing and crouching, how far away on the floor plane loot may lie (the hand reaches 1.8)
LIGHT = ("chair", "stool", "armchair", "lamp_floor", "plant", "trash_bin", "recycling_bin", "carton", "stability", "ottoman", "bench")
CARTONS = ("storage", "mech", "server", "copy", "lab", "makerspace", "stacks", "garage", "gym")
BINS = ("restroom", "bath", "locker", "pool", "kitchen", "corridor", "stair", "dining", "cafe", "servery")


class Places:
    """Where people can stand on a storey with all its furniture: `ok` hangs together, `pockets` are cut off."""

    def __init__(self, S):
        self.S = S
        cover = S.widened(THIN)
        for bs in S.box.values():
            for t in bs:
                e = math.hypot(t[3], t[5]) + THIN
                w = S.g.window(t[0] - e, t[2] - e, t[0] + e, t[2] + e)
                if w is not None:
                    cover[w[0]] |= S.near(t, w[1], w[2], THIN - RAD)
        self.free = S.floor & ~cover
        self.lab, self.size = label(self.free)
        wide = label(S.open & (S.n == 0))                         # a place of its own for the normal capsule
        big = np.zeros(len(self.size), bool)
        big[np.unique(self.lab[(wide[1] >= SMALL)[wide[0]] & (wide[0] > 0)])] = True
        big[0] = False
        self.ok = big[self.lab]
        xx, zz = np.meshgrid(S.X, S.Z)
        for s in S.fl.spaces:                                     # nobody gets into a closed duct
            if s.solid or s.niche:
                self.ok &= ~shapely.contains_xy(s.poly, xx, zz)
        self.pockets = [i for i in range(1, len(self.size)) if self.size[i] and not big[i]]


def clear_views(eyes, goals, boxes):
    """For every pair eye - goal: does no box stand between them?"""
    if not len(boxes):
        return np.ones(len(eyes), bool)
    c, h, a = boxes[:, :3], boxes[:, 3:6], boxes[:, 6]
    ca, sa = np.cos(a), np.sin(a)

    def turn(v):                                                  # into the frame of every box: (right, up, forward)
        return np.stack([v[..., 0] * ca + v[..., 2] * sa, v[..., 1], v[..., 0] * sa - v[..., 2] * ca], -1)
    o, d = turn(eyes[:, None] - c[None]), turn(np.repeat((goals - eyes)[:, None], len(c), 1))
    with np.errstate(divide="ignore", invalid="ignore"):
        t0, t1 = (-h[None] - o) / d, (h[None] - o) / d
    lo, hi = np.fmin(t0, t1), np.fmax(t0, t1)
    side = (np.abs(d) < 1e-9) & (np.abs(o) > h[None])
    a0, a1 = np.where(np.isnan(lo), -np.inf, lo).max(-1), np.where(np.isnan(hi), np.inf, hi).min(-1)
    return ~((a0 < a1) & (a1 > 0) & (a0 < 0.995) & ~side.any(-1)).any(1)


def seen(P, boxes, p, kind, yaw):
    """How many places (of 0.2 m) there are from which somebody can pick up what lies or stands at p."""
    S = P.S
    w = S.g.window(p[0] - REACH, p[2] - REACH, p[0] + REACH, p[2] + REACH)
    if w is None:
        return 0
    X, Z = np.meshgrid(w[1][0], w[2][:, 0])
    m = P.ok[w[0]] & (np.hypot(X - p[0], Z - p[2]) < REACH)
    m[1::2], m[:, 1::2] = False, False
    if not m.any():
        return 0
    x, z = X[m], Z[m]
    b = boxes[(np.abs(boxes[:, 0] - p[0]) < 3 + boxes[:, 3] + boxes[:, 5]) & (np.abs(boxes[:, 2] - p[2]) < 3 + boxes[:, 3] + boxes[:, 5])
              & (boxes[:, 1] + boxes[:, 4] > p[1] + 0.1) & (boxes[:, 1] - boxes[:, 4] < p[1] + 1.7)]
    f = fwd(yaw) * 0.6
    y = S.fl.y
    goals = ((EYE, (0, 0.15, 0)), (LOW, (0, 0.15, 0))) if kind == 0 else ((EYE, (f[0], 0.8, f[1])), (EYE, (0, 1.4, 0)))
    ok = np.zeros(len(x), bool)
    for h, g in goals:
        ok |= clear_views(np.stack([x, np.full(len(x), y + h), z], 1), np.repeat((np.asarray(p, float) + g)[None], len(x), 0), b)
    return int(ok.sum())


def disc_hits(P, y0, y1, rad, boxes):
    """For every plan point: does an upright cylinder of this radius between y0 and y1 meet a box? y0, y1: numbers or one per point."""
    if not len(boxes):
        return np.zeros(len(P), bool)
    dx, dz = P[:, None, 0] - boxes[None, :, 0], P[:, None, 1] - boxes[None, :, 2]
    ca, sa = np.cos(boxes[:, 6]), np.sin(boxes[:, 6])
    u, v = np.abs(dx * ca + dz * sa) - boxes[:, 3], np.abs(dx * sa - dz * ca) - boxes[:, 5]
    y0, y1 = np.broadcast_to(np.asarray(y0, float), (len(P),))[:, None], np.broadcast_to(np.asarray(y1, float), (len(P),))[:, None]
    return ((np.hypot(np.maximum(u, 0), np.maximum(v, 0)) < rad) & (boxes[:, 1] - boxes[:, 4] < y1) & (boxes[:, 1] + boxes[:, 4] > y0)).any(1)


DIRS = np.array([(math.sin(k * math.pi / 4), -math.cos(k * math.pi / 4)) for k in range(8)])


def climbs_out(C_, y, boxes):
    """Can somebody who stands at one of the plan points C_ (floor at y, or on a seat) climb onto something? The same rule as the
    game's `ledge`: a top up to 1.32 m above the feet with room to crouch on it."""
    if not len(boxes):
        return False
    ca, sa = np.cos(boxes[:, 6]), np.sin(boxes[:, 6])

    def tops(Q, most):
        dx, dz = Q[:, None, 0] - boxes[None, :, 0], Q[:, None, 1] - boxes[None, :, 2]
        inside = (np.abs(dx * ca + dz * sa) < boxes[:, 3]) & (np.abs(dx * sa - dz * ca) < boxes[:, 5])
        return np.where(inside & (boxes[:, 1] + boxes[:, 4] < most), boxes[:, 1] + boxes[:, 4], y).max(1)
    feet = tops(C_, y + C.STEP + 0.03)
    k = len(C_)
    P, feet = np.repeat(C_, 16, 0), np.repeat(feet, 16)
    D = np.tile(np.repeat(DIRS, 2, 0), (k, 1))
    A = P + D * np.tile((0.42, 0.60), 8 * k)[:, None]
    top = tops(A, y + 1.42)
    ok = (top - y >= 0.46) & (top - feet <= 1.32) & ~disc_hits(A, y + 1.34, y + 1.5, 0.08, boxes)
    if not ok.any():
        return False
    P, A, D, top, feet = P[ok], A[ok], D[ok], top[ok], feet[ok]
    S = A + D * 0.14
    g = tops(S, y + 1.42)
    g = np.where(np.abs(g - top) < 0.12, g, top)
    ok = ~disc_hits(S, g + 0.15, g + 1.25, 0.30, boxes) & ~disc_hits(P, feet + 0.1, g + 1.25, 0.27, boxes)
    for f in (0.35, 0.7):
        ok &= ~disc_hits(P + (S - P) * f, g + 0.1, g + 1.25, 0.27, boxes)
    return bool(ok.any())


def things_of(B):
    """All boxes of furniture. The last value: goes only when nothing else helps, like everything that stands on a real floor plan (B.fixed)."""
    out, fixed = [], getattr(B, "stay", ())
    for b in C.prop_boxes(B):
        name = B.inst[b[7]][0] if b[7] >= 0 else "bin"
        out.append((*b, b[7] in fixed or any(name.startswith(w) or w in name for w in LATE)))
    return out


def carried(B, i, tops):
    """Everything that stands on instance i."""
    name, x, y, z, yaw, sx, sy, sz, key = B.inst[i]
    m = props.meta(name)
    if not m:
        return []
    lo, hi = m["bounds"]["min"], m["bounds"]["max"]
    r, f = right(yaw), fwd(yaw)
    cx = x + r[0] * (lo[0] + hi[0]) / 2 * sx - f[0] * (lo[2] + hi[2]) / 2 * sz
    cz = z + r[1] * (lo[0] + hi[0]) / 2 * sx - f[1] * (lo[2] + hi[2]) / 2 * sz
    d = tops[:, [0, 2]] - (cx, cz)
    a, b = np.abs(d @ r), np.abs(d @ f)
    ok = (a < (hi[0] - lo[0]) / 2 * sx + 0.02) & (b < (hi[2] - lo[2]) / 2 * sz + 0.02) & (tops[:, 1] > y + 0.25) & (tops[:, 1] < y + hi[1] * sy + 0.06)
    return [int(j) for j in np.nonzero(ok)[0] if j != i]


class Tidy:
    """Pockets and loot of one storey. Moves, adds and removes instances of B.inst; what goes ends up in `gone`."""

    def __init__(self, B, lv, fl, S, static, tris, gone):
        self.B, self.lv, self.fl, self.S, self.gone = B, lv, fl, S, gone
        y = fl.y
        self.static = static[(static[:, 1] + static[:, 4] > y + 0.05) & (static[:, 1] - static[:, 4] < y + 2.8)]
        a, b = tris[:, 1::3].min(1), tris[:, 1::3].max(1)
        self.flat = tris[(b - a < 0.02) & (a > y - 1.7) & (a < y + 0.8)]
        self.steps = static[(static[:, 1] + static[:, 4] > y - 1.7) & (static[:, 1] + static[:, 4] < y + 0.8)]
        self.own = {}                                             # all boxes of an instance or a loot container, low ones too
        for t in C.prop_boxes(B):
            if t[7] not in gone and y - 0.6 < t[1] + t[4] and t[1] - t[4] < y + 2.8:
                self.own.setdefault(t[7], []).append(t)
        self.note = dict(moved=0, filled=0, taken=0, left=0, loot=0, raised=0)
        self.lost = set()

    def table(self):
        """Every box as an array, and whose it is (-1e6 for the building)."""
        k = [i for i, bs in self.own.items() for _ in bs]
        A = np.array([t[:7] for bs in self.own.values() for t in bs], float).reshape(-1, 7)
        return np.concatenate([self.static, A]), np.concatenate([np.full(len(self.static), -10**6), np.array(k, int)])

    @staticmethod
    def boxes_of(inst, i):
        name, x, y, z, yaw, sx, sy, sz, _ = inst
        r, f = right(yaw), fwd(yaw)
        return [(x + r[0] * bx * sx - f[0] * bz * sz, y + by * sy, z + r[1] * bx * sx - f[1] * bz * sz, hx * sx, hy * sy, hz * sz, yaw + a, i)
                for bx, by, bz, hx, hy, hz, a in props.boxes(name)]

    def tall(self, bs):
        y = self.fl.y
        return [(*t[:8], False) for t in bs if t[1] + t[4] > y + C.STEP + 0.05 and t[1] - t[4] < y + C.HEIGHT]

    def swap(self, i, bs):
        """The boxes of instance i are now bs."""
        for t in self.S.box.pop(i, ()):
            self.S.mark(t, -1)
        self.own.pop(i, None)
        if bs:
            self.own[i] = bs
            up = self.tall(bs)
            if up:
                self.S.box[i] = up
                for t in up:
                    self.S.mark(t, 1)

    def ways_near(self, m, x, z):
        """How many separate walkable areas there are within two metres, without the pocket x, z (none counts that is smaller than a step)."""
        S = self.S
        w = S.g.window(m[0] - 2.0, m[1] - 2.0, m[0] + 2.0, m[1] + 2.0)[0]
        free, X, Z = S.open[w] & (S.n[w] == 0), S.X[w[1]], S.Z[w[0]]
        k = (x > X[0] - 1e-6) & (x < X[-1] + 1e-6) & (z > Z[0] - 1e-6) & (z < Z[-1] + 1e-6)
        free[np.searchsorted(Z, z[k] - 1e-6), np.searchsorted(X, x[k] - 1e-6)] = False
        return int((label(free)[1][1:] >= 12).sum())

    def fits(self, bs, group, A, K, before=()):
        """No box of bs meets anything that it did not meet before."""
        o = lambda t, e=0.012: obb(t[0], t[2], max(t[3] - e, 0.005), max(t[5] - e, 0.005), t[6], t[1] - t[4] + e, t[1] + t[4] - e)
        for q, t in enumerate(bs):
            m = (np.abs(A[:, 0] - t[0]) < 0.8 + A[:, 3] + A[:, 5]) & (np.abs(A[:, 2] - t[2]) < 0.8 + A[:, 3] + A[:, 5]) & ~np.isin(K, group)
            for b in A[m]:
                k = o(b, 0.0)
                if hit(o(t), k) and not (before and hit(o(before[q]), k)):
                    return False
        return True

    def closed(self, bs, x, z):
        m = np.zeros(len(x), bool)
        for t in self.tall(bs):
            m |= self.S.near(t, x, z, THIN - RAD - 0.004)
        return m

    def move(self, x, z, m, A, K):
        """Shifts one piece towards the middle of the pocket until nobody fits in any more."""
        B, near = self.B, []
        for i, bs in self.own.items():
            if i < 0:
                continue
            n = B.inst[i][0]
            light = n.startswith(LIGHT)
            if not light and (any(w in n for w in LATE) or n.startswith(("shelf_lab", "lab_", "locker", "stall", "rug", "curtain", "poster", "screen", "white"))):
                continue
            d = min(self.gap(t, m) for t in bs)
            if d < 0.5 and self.tall(bs):
                near.append((0 if light else 1, d, i))
        tops = np.array([[t[1], t[2], t[3]] for t in B.inst], float).reshape(-1, 3)
        for heavy, d, i in sorted(near):
            grp = [i] + [j for j in carried(B, i, tops) if j not in self.gone]
            old = [self.boxes_of(B.inst[j], j) for j in grp]
            t = min(self.tall(old[0]), key=lambda t: self.gap(t, m))
            u = m - self.point(t, m)
            L = np.hypot(*u)
            u = u / L if L > 0.02 else np.array([0.0, 0.0])
            for e in np.arange(0.02, (0.07 if heavy else 0.17), 0.02):
                new = [(q[0] + u[0] * e, q[1], q[2] + u[1] * e, *q[3:]) for q in old[0]]
                if self.closed(new, x, z).all():
                    rest = [(q[0] + u[0] * e, q[1], q[2] + u[1] * e, *q[3:]) for b in old[1:] for q in b]
                    if self.fits(new + rest, grp, A, K, old[0] + [q for b in old[1:] for q in b]):
                        ways, was = self.ways_near(m, x, z), [B.inst[j] for j in grp]
                        for j in grp:
                            n, a, b, c, *more = B.inst[j]
                            B.inst[j] = (n, a + u[0] * e, b, c + u[1] * e, *more)
                            self.swap(j, self.boxes_of(B.inst[j], j))
                        if self.ways_near(m, x, z) <= ways:
                            return True
                        for j, t in zip(grp, was):                       # it would close a way
                            B.inst[j] = t
                            self.swap(j, self.boxes_of(t, j))
                    break
        return False

    @staticmethod
    def point(t, m):
        """The place of a box that is nearest to m."""
        r, f = right(t[6]), fwd(t[6])
        d = m - np.array([t[0], t[2]])
        return np.array([t[0], t[2]]) + r * np.clip(d @ r, -t[3], t[3]) + f * np.clip(d @ f, -t[5], t[5])

    def gap(self, t, m):
        return float(np.hypot(*(m - self.point(t, m))))

    def fill(self, x, z, m, A, K, s):
        kind = s.type if s is not None else "corridor"
        w = "ab"[int(abs(m[0] * 7 + m[1] * 13)) % 2]
        name = "carton_stack_" + w if kind in CARTONS else "trash_bin" if kind in BINS else "planter_tall_" + w
        k = np.argmin(np.hypot(A[:, 0] - m[0], A[:, 2] - m[1]) - np.minimum(A[:, 3], A[:, 5]))      # parallel to what stands beside it
        yaw = float(A[k, 6])
        far = [np.hypot(x - a, z - b).max() for a, b in zip(x, z)]
        y = self.fl.y - (s.opts.get("drop", 0.0) if s is not None else 0.0)
        for j in np.argsort(far)[:6]:
            for turn in (0.0, math.pi / 4):
                i = len(self.B.inst)
                inst = (name, float(x[j]), y, float(z[j]), yaw + turn, 1.0, 1.0, 1.0, (s.section if s is not None and s.section else self.lv))
                bs = self.boxes_of(inst, i)
                if self.fits(bs, [], A, K) and self.closed(bs, x, z).sum() >= max(1, 0.6 * len(x)):
                    ways = self.ways_near(m, x, z)
                    self.swap(i, bs)
                    if self.ways_near(m, x, z) > ways:
                        self.swap(i, [])
                        continue
                    up = max(self.ground(np.array([x[j] + a, y, z[j] + b])) for a in (-0.15, 0.0, 0.15) for b in (-0.15, 0.0, 0.15))
                    if up > y:                                        # on a stage
                        inst = (*inst[:2], up, *inst[3:])
                        self.swap(i, self.boxes_of(inst, i))
                    self.B.inst.append(inst)
                    return True
        return False

    def take(self, x, z, m, ok):
        """Removes the piece that parts the pocket from the rest, or else the lightest one beside it."""
        near, S = [], self.S
        P = np.stack([x, z], 1)[np.linspace(0, len(x) - 1, min(len(x), 12)).astype(int)]
        for i, bs in self.own.items():
            if i >= 0 and self.tall(bs) and i not in self.B.stay and not any(w in self.B.inst[i][0] for w in LATE):
                d = min(self.gap(t, p) for t in bs for p in P)
                if d < 0.6:
                    near.append((0 if self.B.inst[i][0].startswith(LIGHT) else 1, d, i))
        if not near:
            return False
        near.sort()
        i = near[0][2]
        w = S.g.window(x.min() - 1.8, z.min() - 1.8, x.max() + 1.8, z.max() + 1.8)[0]
        X, Z = np.meshgrid(S.X[w[1]], S.Z[w[0]])
        mine = np.zeros(X.shape, bool)
        mine[np.searchsorted(S.Z[w[0]], z - 1e-6), np.searchsorted(S.X[w[1]], x - 1e-6)] = True
        for _, _, k in near:
            free = S.n[w].copy()
            for t in S.box.get(k, ()):
                free -= S.near(t, X, Z).astype(free.dtype)
            lab = label(S.open[w] & (free == 0))[0]
            a, b = np.unique(lab[mine]), np.unique(lab[ok[w]])
            if np.intersect1d(a[a > 0], b[b > 0]).size:
                i = k
                break
        tops = np.array([[t[1], t[2], t[3]] for t in self.B.inst], float).reshape(-1, 3)
        for j in [i] + carried(self.B, i, tops):
            if j not in self.gone:
                self.gone.add(j)
                self.swap(j, [])
        return True

    def pockets(self):
        y, S = self.fl.y, self.S
        for turn in range(4):
            Q, busy = Places(S), False
            A, K = self.table()
            for i in Q.pockets:
                c = np.argwhere(Q.lab == i)
                x, z = S.X[c[:, 1]], S.Z[c[:, 0]]
                m = np.array([x.mean(), z.mean()])
                b = A[np.hypot(A[:, 0] - m[0], A[:, 2] - m[1]) - np.hypot(A[:, 3], A[:, 5]) < 2.2]
                p = np.linspace(0, len(x) - 1, min(len(x), 10)).astype(int)
                P = np.stack([x[p], z[p]], 1)
                if not disc_hits(P, y + 0.05, y + 1.35, 0.5, b[b[:, 1] + b[:, 4] < y + 1.35]).any() or len(x) < 60 and climbs_out(P, y, b):
                    continue
                s = next((s for s in self.fl.spaces if not s.solid and not s.niche and s.poly.covers(shapely.Point(m))), None)
                if s is None or s.type in ("stair", "elevator"):
                    continue
                if turn == 3:
                    self.note["left"] += 1
                    continue
                if turn < 2 and len(x) <= 24 and self.move(x, z, m, A, K):
                    self.note["moved"] += 1
                elif turn < 2 and self.fill(x, z, m, A, K, s):
                    self.note["filled"] += 1
                elif turn == 2 and self.take(x, z, m, Q.ok):
                    self.note["taken"] += 1
                else:
                    continue
                busy = True
                A, K = self.table()
            if not busy:
                break
        return Places(S)

    def loot(self, Q):
        B, y, S = self.B, self.fl.y, self.S
        A, K = self.table()
        jj = ii = None
        for i, l in enumerate(B.loot):
            if abs(l[1] - y) > 0.9:
                continue
            p = np.array(l[:3], float)
            if l[4] == 0:
                up = self.ground(p)
                if abs(up - p[1]) > 0.05:
                    p[1] = up
                    self.note["raised"] += 1
                off = self.edges(p)
                if off:                                           # on the edge of a step: a bit away from it
                    p[[0, 2]] -= np.sum(off, 0) * 1.6
                    p[1] = l[1]
                    p[1] = self.ground(p)
                if p[1] < y - 0.25:                               # down in a pit, which `Places` does not know
                    B.loot[i] = (*[float(v) for v in p], *l[3:])
                    continue
            real = ("loot", *l[:3]) in getattr(B, "fixed", ())     # in the recess where the floor plan has it: a few places in front are enough
            if seen(Q, A[K != -1 - i], p, l[4], l[3]) >= (6 if real else 14):
                B.loot[i] = (*p, *l[3:])
                continue
            if jj is None:
                jj, ii = np.nonzero(Q.ok)
            if not len(jj):
                continue
            d = np.hypot(S.X[ii] - p[0], S.Z[jj] - p[2])
            home = S.room[S.g.window(p[0], p[2], p[0], p[2])[0]].max() if S.g.window(p[0], p[2], p[0], p[2]) else 0
            d = d + np.where(S.room[jj, ii] == home, 0.0, 1.5)
            for k in np.argsort(d)[[*range(0, min(200, len(d)), 8), *range(200, min(4000, len(d)), 40)]]:
                q = np.array([S.X[ii[k]], p[1] if l[4] == 0 else l[1], S.Z[jj[k]]])
                q[1] = max(self.ground(np.array([q[0], y, q[2]])), y)
                if seen(Q, A[K != -1 - i], q, 0, l[3]) >= 18 and not self.edges(q):
                    B.loot[i] = (*[float(v) for v in q], l[3], 0)
                    if l[4]:                                      # the bin or locker behind the furniture goes
                        self.swap(-1 - i, [])
                    self.note["loot"] += 1
                    break
            else:
                self.lost.add(i)                                  # in a closed duct, far from everything

    def edges(self, p):
        """Directions in which the floor is higher or lower 15 cm away from p."""
        return [np.array(d) for d in ((0.15, 0.0), (-0.15, 0.0), (0.0, 0.15), (0.0, -0.15)) if abs(self.ground(p + (d[0], 0.0, d[1])) - p[1]) > 0.05]

    def ground(self, p):
        """Height of what one walks on at p: a raised floor (stage, step, platform), the bottom of a pit, or that of p."""
        x, y, z = p
        b = self.steps
        ca, sa = np.cos(b[:, 6]), np.sin(b[:, 6])
        u, v = np.abs((x - b[:, 0]) * ca + (z - b[:, 2]) * sa) < b[:, 3], np.abs((x - b[:, 0]) * sa - (z - b[:, 2]) * ca) < b[:, 5]
        tops = [float(h) for h in (b[:, 1] + b[:, 4])[u & v & (b[:, 1] - b[:, 4] < y + 0.1)]]
        q = self.flat
        q = q[(q[:, 0::3].min(1) <= x) & (q[:, 0::3].max(1) >= x) & (q[:, 2::3].min(1) <= z) & (q[:, 2::3].max(1) >= z)]
        for t in q:
            w = [(e[0] - d[0]) * (z - d[1]) - (e[1] - d[1]) * (x - d[0]) for d, e in ((t[[0, 2]], t[[3, 5]]), (t[[3, 5]], t[[6, 8]]), (t[[6, 8]], t[[0, 2]]))]
            if min(w) >= -1e-6 or max(w) <= 1e-6:
                tops.append(float(t[1]))
        best = max((h for h in tops if h < y + 0.75), default=y)
        return best if best > y + 0.05 or abs(y - self.fl.y) < 0.03 else y          # below y only if the loot was meant to lie on this storey's floor


def orphans(B, S, gone, things, boxes, fl):
    """Chairs that face a table which was taken away and nothing else."""
    tables = [t for t in things if t[7] in gone and t[7] >= 0 and any(k in B.inst[t[7]][0] for k in ("table", "desk")) and abs(B.inst[t[7]][2] - fl.y) < 0.6]
    if not tables:
        return
    low, high = fl.y + 0.55, fl.y + 1.3
    rest = [t for t in things if t[7] not in gone and low < t[1] + t[4] < high] + [t for t in boxes if low < t[1] + t[4] < high]
    inside = lambda t, x, z, pad: abs((x - t[0]) * math.cos(t[6]) + (z - t[2]) * math.sin(t[6])) < t[3] + pad and abs(-(x - t[0]) * math.sin(t[6]) + (z - t[2]) * math.cos(t[6])) < t[5] + pad
    for i, q in enumerate(B.inst):
        if i in gone or not q[0].startswith(("chair", "stool")) or abs(q[2] - fl.y) > 0.6:
            continue
        f = fwd(q[4])
        x, z = q[1] + f[0] * 0.6, q[3] + f[1] * 0.6
        if not any(inside(t, x, z, 0.2) for t in tables) or any(t[7:8] != (i,) and inside(t, x, z, 0.2) for t in map(tuple, rest)):
            continue
        gone.add(i)
        for t in S.box.pop(i, ()):
            S.mark(t, -1)
        B.orphans = getattr(B, "orphans", 0) + 1


def repair(B):
    """Removes instances from B.inst. Leaves B.removed (names) and B.shut (storey, space) behind."""
    B.removed, B.shut = [], []
    B.stay = {i for i, t in enumerate(B.inst) if t[:4] in getattr(B, "fixed", ())}
    boxes = np.array([b[:7] for b in B.col.boxes], float).reshape(-1, 7)
    tris = np.array(B.col.tris, float).reshape(-1, 9)
    ty0, ty1 = tris[:, 1::3].min(1), tris[:, 1::3].max(1)
    things = things_of(B)
    tops = np.array([[i[1], i[2], i[3]] for i in B.inst], float).reshape(-1, 3)
    gone, spots, lost, B.tidied = set(), set(), set(), {}

    def clear(S, rounds):
        """Takes away what stands in the ways; in the first two rounds light furniture only."""
        for k in range(rounds):
            soft = k < 2
            ways = S.ways((S.late > 0) if soft else np.zeros_like(S.open))
            did = False
            for w in ways:
                for i in S.blockers(w):
                    if soft and i in B.stay:                      # the way only brushes past it
                        continue
                    did = True
                    if i < 0:                                     # a container with loot
                        spots.add(-1 - i)
                        for t in S.box.pop(i, ()):
                            S.mark(t, -1)
                        continue
                    st = [i]
                    while st:
                        j = st.pop()
                        if j in gone:
                            continue
                        gone.add(j)
                        for t in S.box.pop(j, ()):
                            S.mark(t, -1)
                        st += carried(B, j, tops)
            if not did and not soft:
                break

    for lv, fl in sorted(B.floors.items()):
        rest = lambda: [t for t in things if t[7] not in gone and -1 - t[7] not in spots]
        clear(Storey(B, fl, boxes, tris, ty0, ty1, rest(), WIDE, ROOMY), 2)        # comfortable ways, as far as light furniture is in them
        S = Storey(B, fl, boxes, tris, ty0, ty1, rest())
        clear(S, 6)
        B.shut += [(lv, s) for s in getattr(S, "shut", [])]
        orphans(B, S, gone, things, boxes, fl)
        for i in spots:                                           # the loot itself stays, on the floor
            B.loot[i] = (*B.loot[i][:4], 0)
        T = Tidy(B, lv, fl, S, boxes, tris, gone)
        T.loot(T.pockets())
        lost |= T.lost
        for k, v in T.note.items():
            B.tidied[k] = B.tidied.get(k, 0) + v
        if T.note["taken"] or T.note["left"]:                      # what went may have joined pockets to a place that is worth a way of its own
            things, tops = things_of(B), np.array([[i[1], i[2], i[3]] for i in B.inst], float).reshape(-1, 3)
            S = Storey(B, fl, boxes, tris, ty0, ty1, rest())
            clear(S, 6)
            orphans(B, S, gone, things, boxes, fl)
            for i in spots:
                B.loot[i] = (*B.loot[i][:4], 0)
    B.loot = [l for i, l in enumerate(B.loot) if i not in lost]
    if gone:
        B.removed = [B.inst[i][0] for i in sorted(gone)]
        B.inst = [t for i, t in enumerate(B.inst) if i not in gone]
    return B
