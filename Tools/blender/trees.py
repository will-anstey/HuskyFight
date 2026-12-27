"""Campus trees, hedge and shrub.

Every tree is a skeleton of branches grown inside a crown envelope, meshed four times. Leaves are cards on the outer twigs.
The first two LODs share their cards (folded along the twig close up, flat farther away), so the fade between them is calm.
Vertex colours: R occlusion, G dirt, B wind weight (equal where a leaf meets its twig), A one value per card, spread evenly
through the crown, so that the renderer can thin the leaves from full crown to bare branches.

Against flicker: wind weights stay below 0.45, because rays see the leaves without wind; branches never get thinner than
about 0.7 pixel at the start of their LOD; distant cards repeat the leaf image, which keeps the size of the leaves.
"""
import math
import random

import numpy as np

import props_lib as L
from props_lib import SURFACE, raw_prop, simplify, unit, vec

UP = vec(0, 1, 0)
GOLDEN = math.radians(137.508)


class Mesh:
    """Growing vertex arrays with one index list per material."""

    def __init__(self):
        self.a = dict(position=[], normal=[], uv=[], color=[])
        self.subs, self.n = {}, 0

    def add(self, mat, pos, nrm, uv, col, tri):
        k = len(pos)
        for key, v in (("position", pos), ("normal", nrm), ("uv", uv), ("color", col)):
            self.a[key].append(np.asarray(v, float))
        self.subs.setdefault(mat, []).append(np.asarray(tri, int).reshape(-1, 3) + self.n)
        self.n += k

    def result(self):
        a = {k: np.concatenate(v) for k, v in self.a.items()}
        a["normal"] /= np.maximum(np.linalg.norm(a["normal"], axis=1), 1e-9)[:, None]
        a["color"] = np.round(np.clip(a["color"], 0, 1) * 255).astype(np.uint8)
        subs = {}
        for m, t in self.subs.items():
            t = np.concatenate(t)
            q = a["position"][t]
            subs[m] = t[np.linalg.norm(np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]), axis=1) > 1e-9]
        return dict(**a, subs=subs)

    def tube(self, mat, P, R, W, sides, var=0.5, ao=1.0, flare=0.0, tip=True, lobes=0.0, phase=0.0):
        """Tapering branch. tip closes it to a point, which costs half the triangles of the last ring."""
        P, R = np.asarray(P, float), np.asarray(R, float)
        n = len(P)
        T = np.gradient(P, axis=0) if n > 2 else np.repeat((P[1:] - P[:1]), 2, 0)
        T /= np.maximum(np.linalg.norm(T, axis=1), 1e-9)[:, None]
        side = np.cross(T[0], vec(0.23, 0.05, 0.97) if abs(T[0][2]) < 0.8 else vec(0.97, 0.05, 0.2))
        side = unit(side)
        length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
        around = max(0.25, round(2 * math.pi * float(R[0]) / 0.5) * 0.5) if R[0] > 0.05 else 0.25
        ang = np.arange(sides + 1) / sides * 2 * math.pi + phase
        pos, nrm, uv, col, rad = [], [], [], [], []
        for i in range(n):
            side = unit(side - T[i] * float(side @ T[i]))
            up = np.cross(side, T[i])
            d = np.cos(ang)[:, None] * side + np.sin(ang)[:, None] * up
            y = max(P[i][1], 0)
            r = R[i] * (1 + flare * (0.62 * math.exp(-(y / 0.16)) + 0.38 * math.exp(-(y / 0.52))) * (1 + lobes * math.exp(-(y / 0.30) ** 2) * np.cos(ang * 5 + 1.3)) if flare else np.ones(sides + 1))
            if tip and i == n - 1:
                r = np.zeros(sides + 1)
            pos.append(P[i] + d * np.asarray(r)[:, None])
            nrm.append(d)
            rad.append(np.broadcast_to(np.asarray(r, float), (sides + 1,)))
            uv.append(np.c_[np.arange(sides + 1) / sides * around, np.full(sides + 1, -length[i])])
            a = ao[i] if hasattr(ao, "__len__") else ao
            dirt = 0.5 * math.exp(-max(P[i][1], 0) / 0.35) if flare else 0.05
            col.append(np.tile([a, dirt, W[i], var], (sides + 1, 1)))
        # Where the branch widens, its surface looks up or down as well.
        for i in range(n):
            a, b = max(i - 1, 0), min(i + 1, n - 1)
            if tip and i >= n - 2:
                a, b = max(n - 3, 0), max(n - 2, 1)
            nrm[i] = nrm[i] - np.clip((rad[b] - rad[a]) / max(length[b] - length[a], 1e-6), -1.2, 1.2)[:, None] * T[i]
        m = sides + 1
        tri = []
        for i in range(n - 1):
            for k in range(sides):
                a, b, c, d = i * m + k, i * m + k + 1, (i + 1) * m + k + 1, (i + 1) * m + k
                tri.append((a, c, b) if not (tip and i == n - 2) else (a, d, b))
                if not (tip and i == n - 2):
                    tri.append((a, d, c))
        self.add(mat, np.concatenate(pos), np.concatenate(nrm), np.concatenate(uv), np.concatenate(col), tri)

    def cards(self, mat, C, fold=0.0):
        """C: list of dicts base, d, side, length, width, normal, w0, w1, ao, a, flip. fold: height of the ridge along the
        middle twig relative to half the width; folded cards take four triangles."""
        if not C:
            return
        if fold:
            return self.folded(mat, C, fold)
        pos, nrm, uv, col, tri = [], [], [], [], []
        for i, c in enumerate(C):
            b, d, s, h, w = c["base"], c["d"], c["side"], c["length"], c["width"] / 2
            q = [b - s * w, b + s * w, b + d * h + s * w, b + d * h - s * w]
            pos += q
            # Corner normals fan out a little, which makes a flat card look like a tuft.
            nrm += [c["normal"] - s * 0.25, c["normal"] + s * 0.25, c["normal"] + s * 0.25 + d * 0.2, c["normal"] - s * 0.25 + d * 0.2]
            k, (ou, ov) = c.get("tile", 1), c.get("at", (0, 0))
            u0, u1 = (k, 0) if c["flip"] else (0, k)
            uv += [(ou + u, ov + v) for u, v in ((u0, k), (u1, k), (u1, 0), (u0, 0))]
            lo, hi = [c["ao"], 0.0, c["w0"], c["a"]], [min(1, c.get("tip", c["ao"] * 1.08)), 0.0, c["w1"], c["a"]]
            col += [lo, lo, hi, hi]
            k = 4 * i
            g = np.cross(q[1] - q[0], q[3] - q[0])
            f = [(k, k + 1, k + 2), (k, k + 2, k + 3)]
            tri += f if g @ c["normal"] >= 0 else [t[::-1] for t in f]
        self.add(mat, pos, nrm, uv, col, tri)

    def folded(self, mat, C, fold):
        pos, nrm, uv, col, tri = [], [], [], [], []
        for i, c in enumerate(C):
            b, d, s, h, w = c["base"], c["d"], c["side"], c["length"], c["width"] / 2
            g = unit(np.cross(s, d))
            g = g if g @ c["normal"] >= 0 else -g
            up, sag = g * fold * w * 0.5, g * h * 0.10
            for t in (0, 1):
                m = b + d * h * t - (sag if t else 0)
                pos += [m - s * w - up, m + up, m + s * w - up]
                nrm += [c["normal"] - s * 0.45 + d * 0.2 * t, c["normal"] + d * 0.2 * t, c["normal"] + s * 0.45 + d * 0.2 * t]
                uv += [((1 - x) if c["flip"] else x, 1 - t) for x in (0, 0.5, 1)]
                col += [[min(1, c["ao"] * (1.08 if t else 1)), 0.0, c["w1"] if t else c["w0"], c["a"]]] * 3
            k = 6 * i
            f = [(k, k + 1, k + 4), (k, k + 4, k + 3), (k + 1, k + 2, k + 5), (k + 1, k + 5, k + 4)]
            tri += f if np.cross(s, d) @ c["normal"] >= 0 else [t[::-1] for t in f]
        self.add(mat, pos, nrm, uv, col, tri)


class Branch:
    __slots__ = ("P", "R", "W", "level", "s", "kids", "id", "t0")


class Skeleton:
    def __init__(self, seed, sp):
        self.rng, self.sp = random.Random(seed), sp
        self.all = []
        self.env_y = [e[0] for e in sp["env"]]
        self.env_r = [e[1] for e in sp["env"]]
        self.lean = [self.rng.uniform(0, 6.28), self.rng.uniform(0.06, 0.14)]
        self.build()

    # -- crown envelope, slightly lopsided so that no tree looks turned on a lathe

    def radius(self, y, a):
        r = float(np.interp(y, self.env_y, self.env_r, left=0, right=0))
        return r * (1 + self.lean[1] * math.cos(a - self.lean[0]) + 0.05 * math.sin(3 * a + self.lean[0]))

    def depth(self, p):
        """0 at the axis, 1 at the crown surface."""
        r = self.radius(p[1], math.atan2(p[2], p[0]))
        return math.hypot(p[0], p[2]) / r if r > 0.05 else 9.0

    def reach(self, p, d, most):
        s = 0.0
        while s < most:
            s += 0.12
            if self.depth(p + d * s) > 1:
                break
        return s

    def grow(self, p, d, length, r0, r1, n, level, wander, pull, w0, collar=1.0, inside=0.0):
        """Walks n steps from p. pull bends the path: (up, outward)."""
        rng = self.rng
        P, W, step = [np.array(p, float)], [w0], length / n
        d = unit(d)
        for i in range(n):
            q = P[-1]
            out = unit(vec(q[0], 0, q[2])) if abs(q[0]) + abs(q[2]) > 0.05 else vec(0, 0, 0)
            d = unit(d + vec(rng.gauss(0, 1), rng.gauss(0, 0.8), rng.gauss(0, 1)) * wander + (UP * pull[0] + out * pull[1]) * step)
            if level == 1:
                # Near the edge of the crown a limb turns up instead of growing out of it.
                d = unit(d + (UP * 0.9 - out) * step * 1.1 * min(1, max(0, (self.depth(q + d * step) - 0.72) / 0.35)))
            P.append(q + d * step)
            W.append(min(0.26, W[-1] + (0.030 if level else 0.0) * step))
        b = Branch()
        t = np.linspace(0, 1, n + 1)
        b.P = np.array(P)
        b.R = r0 + (r1 - r0) * t ** 0.85
        if collar > 1 and n > 1:
            # A limb begins inside its parent, never as a sleeve around it.
            b.R[0] = min(b.R[0] * collar, max(b.R[0], inside * 0.90))
        b.W, b.level, b.s, b.kids, b.id, b.t0 = np.array(W), level, length, [], len(self.all), 0.0
        self.all.append(b)
        return b

    @staticmethod
    def on(b, t):
        """Point, tangent, radius and wind weight at fraction t of a branch."""
        x = t * (len(b.P) - 1)
        i = min(int(x), len(b.P) - 2)
        f = x - i
        return b.P[i] * (1 - f) + b.P[i + 1] * f, unit(b.P[i + 1] - b.P[i]), b.R[i] * (1 - f) + b.R[i + 1] * f, b.W[i] * (1 - f) + b.W[i + 1] * f

    def build(self):
        sp, rng = self.sp, self.rng
        H = sp["height"]
        top = sp["trunk"] * H
        n = sp.get("trunk_steps", 9)
        self.trunk = self.grow((0, -0.12, 0), vec(rng.gauss(0, 0.02), 1, rng.gauss(0, 0.02)), top, sp["r"], sp.get("r_top", 0.02), n, 0, sp.get("trunk_wander", 0.03), (0.25, 0), 0.0)
        self.trunk.W = 0.06 * (np.maximum(self.trunk.P[:, 1], 0) / H) ** 1.5
        a0 = rng.uniform(0, 6.28)
        m = sp["limbs"]
        for i in range(m):
            f = i / max(1, m - 1)
            t = sp["first"] + (sp["last"] - sp["first"]) * f ** sp.get("limb_spread", 1.0)
            t = min(0.99, t + rng.uniform(-0.5, 0.5) * (sp["last"] - sp["first"]) / m * 0.7)
            p, T, r, w = self.on(self.trunk, t)
            a = a0 + i * (GOLDEN if not sp.get("whorl") else 2 * math.pi / sp["whorl"] + (i // sp["whorl"]) * 0.55) + rng.uniform(-0.25, 0.25)
            ang = math.radians(sp["angle"][0] + (sp["angle"][1] - sp["angle"][0]) * f + rng.uniform(-6, 6))
            d = vec(math.cos(a) * math.sin(ang), math.cos(ang), math.sin(a) * math.sin(ang))
            most = self.reach(p, d, 14) * rng.uniform(0.80, 1.0) * sp.get("limb_len", 1.0)
            if most < 0.4:
                continue
            r0 = min(r * 0.80, sp["thick"] * (0.004 + 0.0125 * most + 0.0011 * most * most))
            b = self.grow(p, d, most, r0, max(0.006, r0 * 0.16), max(3, int(most / 0.75)), 1, sp["wander"], sp["pull"], w, 1.25, r)
            self.trunk.kids.append(b)
            self.sprout(b, 2)

    def sprout(self, parent, level):
        sp, rng = self.sp, self.rng
        k = level - 2
        if k >= len(sp["gap"]):
            return
        gap, ang, frac = sp["gap"][k], sp["fork"][k], sp["frac"][k]
        s0 = parent.s * sp["bare"][k]
        m = max(1, int(round((parent.s - s0) / gap)))
        roll = rng.uniform(0, 6.28)
        for i in range(m):
            t = (s0 + (parent.s - s0) * (i + rng.uniform(0.25, 0.75)) / m) / parent.s
            p, T, r, w = self.on(parent, min(0.985, t))
            n1 = np.cross(T, UP)
            n1 = unit(n1) if np.linalg.norm(n1) > 0.05 else unit(np.cross(T, vec(1, 0, 0)))
            n2 = np.cross(n1, T)
            if sp.get("planar"):
                roll = (math.pi if i % 2 else 0) + rng.gauss(0, 0.45)
            else:
                roll += GOLDEN
            perp = n1 * math.cos(roll) + n2 * math.sin(roll) * sp.get("flat", 0.7)
            a = math.radians(ang + rng.uniform(-9, 9))
            d = unit(T * math.cos(a) + unit(perp) * math.sin(a))
            want = parent.s * frac * (1.12 - 0.75 * t) * rng.uniform(0.75, 1.15)
            want = min(max(want, sp["least"][k]), self.reach(p, d, 6) * rng.uniform(0.86, 1.06))
            if want < sp["least"][k] * 0.45:
                continue
            r0 = min(r * 0.85, sp["thick"] * (0.0035 + 0.0125 * want + 0.0011 * want * want))
            steps = max(1, int(round(want / (0.55, 0.45, 0.40)[min(k, 2)])))
            b = self.grow(p, d, want, r0, max(0.0030, r0 * 0.25), steps, level, sp["wander"] * 1.25, sp.get("pull2", (0.05, 0.05)), w)
            b.t0 = t
            parent.kids.append(b)
            self.sprout(b, level + 1)


def leaf_cards(sk, sp):
    """Cards on the outer twigs, in branch order, so that neighbours get very different thinning values."""
    rng = random.Random(sp["seed"] * 7 + 1)
    out, i = [], 0
    H0, H1 = sk.env_y[0], sk.env_y[-1]
    mid = vec(0, H0 + (H1 - H0) * 0.42, 0)
    size, count = sp["leaf"], sp["per_metre"]
    deepest = len(sp["gap"]) + 1
    for b in sk.all:
        if b.level == 0:
            continue
        # Twigs carry most leaves, their parents some, and every limb a few at its tip.
        limb = b.level < deepest - 1
        n = b.s * count * (1.0 if b.level == deepest else sp.get("inner", 0.5))
        n = 4 if limb else int(n) + (rng.random() < n - int(n))
        for k in range(max(n, 1 if b.level == deepest else 0)):
            t = (0.86, 0.14) if limb else (0.25, 0.75)
            t = t[0] + t[1] * (k + rng.uniform(0.3, 1.0)) / max(1, n)
            p, T, r, w = sk.on(b, min(1.0, t))
            out_d = unit(p - mid)
            face = unit(out_d * 0.55 + UP * sp.get("sky", 0.55) + vec(rng.gauss(0, 1), rng.gauss(0, 1), rng.gauss(0, 1)) * sp.get("scatter", 0.55))
            d = unit(T * 0.75 + vec(rng.gauss(0, 1), rng.gauss(0, 1), rng.gauss(0, 1)) * 0.42 + out_d * 0.25 - UP * sp.get("droop", 0.15))
            s = np.cross(d, face)
            if np.linalg.norm(s) < 0.1:
                s = np.cross(d, vec(0.3, 0.1, 0.9))
            s = unit(s)
            z = size * rng.uniform(0.75, 1.2)
            dep = min(1.15, sk.depth(p + d * z * 0.5))
            hgt = (p[1] - H0) / (H1 - H0)
            ao = (0.40 + 0.60 * min(1, dep) ** 1.4) * (0.78 + 0.22 * min(1, max(0, hgt * 1.6)))
            i += 1
            out.append(dict(base=p - d * z * 0.06, d=d, side=s, length=z, width=z * sp.get("aspect", 1.0), normal=unit(out_d * 0.75 + face * 0.40 + UP * 0.15), w0=w, w1=min(0.45, w + 0.20),
                            ao=ao, a=(i * 0.6180339887) % 1.0 * 0.996, flip=rng.random() < 0.5, dep=dep))
    return out


def thin_cards(cards, step, scale, seed):
    """Fewer, larger cards for the middle LOD, centred where the small ones were."""
    rng = random.Random(seed)
    out = []
    for i in range(0, len(cards), step):
        c = dict(cards[min(len(cards) - 1, i + rng.randrange(step))])
        m = c["base"] + c["d"] * c["length"] * 0.5
        c["length"] *= scale
        c["width"] *= scale
        c["tile"] = 2
        c["base"] = m * vec(0.96, 1, 0.96) - c["d"] * c["length"] * 0.5
        c["a"] = (len(out) * 0.6180339887) % 1.0 * 0.996
        out.append(c)
    return out


def far_cards(cards, sk, n, size, seed, sp_roll=True):
    """A handful of big cards spread through the crown by farthest-point picking."""
    C = np.array([c["base"] + c["d"] * c["length"] * 0.5 for c in cards])
    H0, H1 = sk.env_y[0], sk.env_y[-1]
    mid = vec(0, H0 + (H1 - H0) * 0.5, 0)
    pick = [int(np.argmax(C[:, 1]))]
    d2 = ((C - C[pick[0]]) ** 2).sum(1)
    while len(pick) < min(n, len(C)):
        k = int(np.argmax(d2))
        pick.append(k)
        d2 = np.minimum(d2, ((C - C[k]) ** 2).sum(1))
    rng, out = random.Random(seed), []
    for j, k in enumerate(pick):
        p = mid + (C[k] - mid) * 0.80
        out_d = unit(C[k] - mid)
        a = rng.uniform(0, math.pi)
        # Mostly upright cards, so that they hold up against the horizon, plus a few lying ones for views from the air.
        if j % 4 == 3:
            s, d = vec(math.cos(a), 0, math.sin(a)), unit(vec(-math.sin(a), 0.25, math.cos(a)))
        else:
            s, d = vec(math.cos(a), 0, math.sin(a)), unit(vec(rng.gauss(0, 0.2), 1, rng.gauss(0, 0.2)))
            s = unit(s - d * float(s @ d))
        roll = rng.uniform(-math.pi, math.pi) if sp_roll else rng.uniform(-0.5, 0.5)
        s, d = s * math.cos(roll) + d * math.sin(roll), d * math.cos(roll) - s * math.sin(roll)
        z = size * rng.uniform(0.85, 1.15)
        out.append(dict(base=p - d * z * 0.5, d=d, side=s, length=z, width=z, tile=2, normal=unit(out_d + UP * 0.3), w0=0.2, w1=0.35, ao=0.66 + 0.34 * min(1, max(0, (p[1] - H0) / (H1 - H0) * 1.3)),
                        a=(j * 0.6180339887) % 1.0 * 0.996, flip=rng.random() < 0.5))
    return out


def with_rings(P, R, W, ao, heights):
    """Adds trunk rings near the ground, where the root flare needs them."""
    y = P[:, 1]
    at = sorted(set([float(v) for v in y if v > heights[-1] + 0.15 or v < 0]) | set(heights))
    col = lambda v: np.interp(at, y, v)
    return np.stack([col(P[:, i]) for i in range(3)], 1), col(R), col(W), col(np.asarray(ao))


def tree(name, sp, lods, note):
    cache = {}

    def make(lod):
        if "sk" not in cache:
            cache["sk"] = Skeleton(sp["seed"], sp)
            cache["cards"] = leaf_cards(cache["sk"], sp)
        sk, cards, bark = cache["sk"], cache["cards"], sp["bark"]
        m, rng = Mesh(), random.Random(5)
        for b in sk.all:
            var = 0.35 + 0.3 * rng.random()
            P, R, W = b.P, b.R, b.W
            if b.level == 0:
                # The trunk keeps its width up to the fork and closes just above it, inside the limbs.
                P = np.concatenate([P, P[-1:] + unit(P[-1] - P[-2]) * float(R[-1])])
                R, W = np.r_[R, R[-1] * 0.5], np.r_[W, W[-1]]
            dep = [min(1, sk.depth(q)) if q[1] > sk.env_y[0] else 1 for q in P]
            ao = [0.72 + 0.28 * e for e in dep]
            near = lod < 2
            if near:
                sides = ((12, 7, 4, 3, 3) if lod == 0 else (9, 5, 3, 3, 3))[b.level]
                if b.level == 1 and b.R[0] < 0.035:
                    sides = min(sides, 5)
                if b.level == 2 and b.R[0] < 0.016:
                    sides = 3
            else:
                if b.level > (2 if lod == 2 else 1) and not (lod == 2 and b.level == 3 and b.id % sp.get("lod2_twigs", 3) == 0) and not (lod == 3 and b.level == 2 and b.id % sp.get("lod3_twigs", 5) == 0):
                    continue
                sides = ((8, 4, 3, 3) if lod == 2 else (5, 3, 3, 3))[b.level]
            if lod:
                tol = (0.05, 0.09, 0.16)[min(b.level, 2)] * (0, 0.4, 1, 2.6)[lod]
                keep = np.array(simplify([np.r_[q, r, w, a] for q, r, w, a in zip(P, R, W, ao)], tol))
                P, R, W, ao = keep[:, :3], keep[:, 3], keep[:, 4], keep[:, 5]
            R = np.maximum(R * (1.15 if lod == 3 else 1), (0.0035, 0.008, 0.018, 0.045)[lod])
            if b.level == 0 and lod < 3:
                P, R, W, ao = with_rings(P, R, W, ao, (0.0, 0.06, 0.14, 0.26, 0.42, 0.65, 0.95, 1.35) if near else (0.0, 0.2, 0.6))
            m.tube(bark, P, R, W, sides, var, ao, flare=(sp.get("flare", 0.6), sp.get("flare", 0.6), sp.get("flare", 0.6), 0)[lod] if b.level == 0 else 0.0, tip=True, lobes=0.28 if near else 0, phase=b.id * 0.7)
        if lod == 2:
            cards = thin_cards(cards, sp.get("thin", 3), sp.get("thin_scale", 1.70), sp["seed"])
        elif lod == 3:
            cards = far_cards(cards, sk, sp["far"], sp["far_size"], sp["seed"], not sp.get("planar"))
        m.cards(sp["leaves"], cards, 0.24 if lod == 0 else 0.0)
        d = m.result()
        if lod == 0:
            r = sp["r"]
            h = sp.get("box", 3.0)
            d["boxes"] = [dict(center=[0, round(h / 2, 3), 0], half=[round(r * 0.85, 3), round(h / 2, 3), round(r * 0.85, 3)], yaw=0.0, surface=SURFACE["wood"])]
        return d
    raw_prop(name, lods, make, note)


# The numbers that make a species. env: crown radius over height. gap, fork, frac, least and bare describe the second,
# third and fourth order of branches: spacing, angle, length relative to the parent, shortest length, bare part at the base.
SPECIES = dict(
    tree_locust=dict(
        seed=104, height=11.0, trunk=0.80, r=0.165, r_top=0.03, first=0.27, last=0.96, limbs=15, angle=(64, 24), thick=1.0, wander=0.13, pull=(0.05, 0.02), pull2=(0.08, 0.10), trunk_wander=0.05,
        env=[(2.4, 1.6), (3.4, 3.4), (5.5, 4.3), (8.0, 4.4), (9.8, 3.4), (10.8, 1.6), (11.2, 0.2)],
        gap=(0.62, 0.46), fork=(54, 50), frac=(0.50, 0.44), least=(0.8, 0.42), bare=(0.20, 0.12), flat=0.65,
        leaves="leaves_locust", bark="bark_grey", leaf=0.88, per_metre=10.5, inner=0.45, droop=0.25, scatter=0.6, far=148, far_size=2.7, thin=3, lod3_twigs=4),
    tree_oak=dict(
        seed=101, height=12.0, trunk=0.76, r=0.24, r_top=0.05, first=0.23, last=0.985, limbs=17, angle=(82, 16), thick=1.15, wander=0.12, pull=(0.05, 0.0), pull2=(0.06, 0.08),
        env=[(1.9, 2.6), (3.2, 4.3), (5.4, 4.9), (8.0, 4.7), (10.2, 3.7), (11.6, 2.1), (12.3, 0.3)],
        gap=(0.72, 0.55), fork=(58, 52), frac=(0.48, 0.44), least=(0.85, 0.45), bare=(0.16, 0.10), flat=0.6,
        leaves="leaves_oak", bark="bark_brown", leaf=0.92, per_metre=8.4, inner=0.50, droop=0.10, scatter=0.55, far=151, far_size=2.9, thin=3, lod3_twigs=4),
    tree_maple=dict(
        seed=104, height=11.0, trunk=0.84, r=0.20, r_top=0.03, first=0.21, last=0.96, limbs=18, angle=(60, 18), thick=1.05, wander=0.10, pull=(0.08, 0.0), pull2=(0.10, 0.08),
        env=[(2.0, 1.7), (3.2, 3.3), (5.2, 4.0), (7.4, 3.8), (9.4, 2.7), (10.7, 1.3), (11.3, 0.2)],
        gap=(0.58, 0.46), fork=(50, 48), frac=(0.46, 0.44), least=(0.75, 0.42), bare=(0.18, 0.10), flat=0.8,
        leaves="leaves_maple", bark="bark_grey", leaf=0.88, per_metre=9.5, inner=0.55, droop=0.12, scatter=0.55, far=135, far_size=2.6, thin=3, lod3_twigs=4),
    tree_elm=dict(
        seed=105, height=13.5, trunk=0.36, r=0.27, r_top=0.13, first=0.56, last=0.99, limbs=8, angle=(46, 10), thick=1.40, wander=0.07, pull=(0.02, 0.09), pull2=(-0.05, 0.10), trunk_steps=6,
        env=[(2.4, 0.9), (4.0, 1.6), (5.5, 2.8), (8.0, 4.4), (10.6, 5.0), (12.3, 4.3), (13.3, 2.6), (13.9, 0.4)], limb_len=1.0,
        gap=(0.62, 0.54), fork=(48, 50), frac=(0.38, 0.44), least=(1.2, 0.50), bare=(0.24, 0.10), flat=0.75,
        leaves="leaves_elm", bark="bark_grey", leaf=0.92, per_metre=7.2, inner=0.50, droop=0.40, scatter=0.55, far=151, far_size=3.0, thin=3),
    tree_small=dict(
        seed=53, height=5.2, trunk=0.32, r=0.085, r_top=0.055, first=0.62, last=0.99, limbs=7, angle=(56, 12), thick=1.10, wander=0.11, pull=(0.03, 0.10), pull2=(0.05, 0.12), trunk_steps=5,
        env=[(0.7, 0.8), (1.8, 1.9), (2.9, 2.35), (4.0, 2.0), (4.8, 1.2), (5.3, 0.2)],
        gap=(0.38, 0.32), fork=(50, 48), frac=(0.46, 0.46), least=(0.50, 0.28), bare=(0.16, 0.10), flat=0.8, flare=0.35,
        leaves="leaves_elm", bark="bark_brown", leaf=0.56, per_metre=10.0, inner=0.45, droop=0.12, scatter=0.6, far=86, far_size=1.45, box=1.5, lod2_twigs=4),
    tree_pine=dict(
        seed=67, height=12.5, trunk=0.97, r=0.20, r_top=0.02, first=0.14, last=0.965, limbs=48, whorl=5, angle=(94, 48), thick=0.62, wander=0.06, pull=(0.03, 0.0), pull2=(0.10, 0.10), trunk_wander=0.015,
        env=[(1.5, 2.1), (2.6, 2.7), (4.8, 2.6), (7.5, 2.0), (10.0, 1.3), (11.8, 0.6), (12.6, 0.15)], planar=True, trunk_steps=10,
        gap=(0.36,), fork=(52,), frac=(0.44,), least=(0.45,), bare=(0.20,), flat=0.35,
        leaves="needles_pine", bark="bark_brown", leaf=0.72, per_metre=8.0, inner=1.0, droop=-0.05, sky=1.1, scatter=0.38, far=135, far_size=2.2, lod3_twigs=99, thin=3),
)
NOTE = dict(tree_locust="honey locust, light and open", tree_oak="oak, broad with level lower limbs", tree_maple="maple, dense oval", tree_elm="elm, vase of arching limbs",
            tree_small="ornamental, branching low", tree_pine="pine, whorled, evergreen")
# Second and third shapes of the common species, so that rows of trees do not repeat.
for _n, _v in dict(tree_locust_b=105, tree_locust_c=101, tree_oak_b=105, tree_maple_b=101, tree_elm_b=106).items():
    SPECIES[_n] = dict(SPECIES[_n[:-2]], seed=_v)
    NOTE[_n] = NOTE[_n[:-2]] + ", another shape"
for _n, _s in SPECIES.items():
    tree(_n, _s, (10, 42, 130, 1200) if _n != "tree_small" else (8, 32, 95, 700), NOTE[_n])


# -- clipped hedge and shrub: a dark core that hides the inside, a shell of leaves and loose cards on the outside

def _patch(m, mat, f, nu, nv, uvs, ao, wind, vs=None, us=None):
    """Grid over f(u, v) -> point, normal. us, vs: where the rows lie, when they are not evenly spaced."""
    vs, us = vs or [j / nv for j in range(nv + 1)], us or [i / nu for i in range(nu + 1)]
    nu, nv = len(us) - 1, len(vs) - 1
    pos, nrm, uv, col = [], [], [], []
    for i in range(nu + 1):
        for j in range(nv + 1):
            p, n = f(us[i], vs[j])
            pos.append(p)
            nrm.append(n)
            uv.append((us[i] * uvs[0], vs[j] * uvs[1]))
            col.append((ao(p), 0, wind(p), 0.5))
    tri = []
    for i in range(nu):
        for j in range(nv):
            a, b, c, d = i * (nv + 1) + j, (i + 1) * (nv + 1) + j, (i + 1) * (nv + 1) + j + 1, i * (nv + 1) + j + 1
            g = np.cross(pos[b] - pos[a], pos[d] - pos[a])
            g = g if np.linalg.norm(g) > 1e-9 else np.cross(pos[c] - pos[b], pos[d] - pos[b])
            t = [(a, b, c), (a, c, d)]
            tri += t if g @ (nrm[a] + nrm[c]) > 0 else [k[::-1] for k in t]
    m.add(mat, pos, nrm, uv, col, tri)


def _sprays(m, spots, size, rng, lift=0.75, half=9.0):
    """Needle sprays growing out of the surface. spots: (point, normal, ao). Nothing passes x = +-half.

    Each card shows one whole twig with cut-out needles. Pieces of the closed hedge tile would show their straight edges.
    """
    C = []
    for p, n, ao in spots:
        s = unit(np.cross(n, vec(rng.gauss(0, 1), rng.gauss(0, 1), rng.gauss(0, 1))))
        d = unit(np.cross(s, n) + n * rng.uniform(lift * 0.6, lift * 1.5))
        z = size * rng.uniform(0.8, 1.2)
        b = p - d * z * 0.30
        x = [b[0] + s[0] * k * z / 2 + d[0] * j * z for k in (-1, 1) for j in (0, 1)]
        b = b + vec(max(0, -half - min(x)) - max(0, max(x) - half), 0, 0)
        C.append(dict(base=b, d=d, side=s, length=z, width=z, normal=unit(n + d * 0.15), w0=0.05 + 0.10 * max(0, p[1]), w1=0.12 + 0.14 * max(0, p[1]), ao=ao * 0.62, tip=ao, a=rng.random(), flip=rng.random() < 0.5))
    m.cards("needles_pine", C)


def hedge(lod):
    """Two metres of clipped yew hedge. The ends are rounded and reach 7 cm into the next piece, so that curved rows stay closed.

    Near: a dark closed surface a little inside, covered with needle sprays up to the clipped outline. Far: the surface alone.
    """
    m, rng = Mesh(), random.Random(9)
    L_, H, D, R, IN = 2.14, 1.0, 0.8, 0.12, 0.05
    us = [0.0, 0.065] + [0.065 + 0.87 * i / 7 for i in range(1, 7)] + [0.935, 1.0] if lod == 0 else [0.0, 0.065, 0.935, 1.0]
    inside = (0.045, 0.040, -0.015)[lod]
    a, b = D / 2, H
    # Round the clipped top: up the front, over, and down the back. Rows lie at the corners, by true length.
    S = [(-a, 0.0), (-a * 1.02, b * 0.45), (-a, b - R), (-a + R * 0.3, b - R * 0.3), (-a + R, b), (a - R, b), (a - R * 0.3, b - R * 0.3), (a, b - R), (a * 1.02, b * 0.45), (a, 0.0)]
    run = np.r_[0, np.cumsum([math.dist(p, q) for p, q in zip(S, S[1:])])]
    rows, turn = [float(v) for v in run / run[-1]], float(run[-1])

    def section(v, sink):
        """Side view (z, y) and normal (z, y) at the share v of the way round, moved inwards by sink."""
        i = min(int(np.searchsorted(rows, v, side="right")) - 1, len(S) - 2)
        f = (v - rows[i]) / (rows[i + 1] - rows[i])
        N = []
        for k in (i - 1, i, i + 1):
            k = min(max(k, 0), len(S) - 2)
            e = (S[k + 1][0] - S[k][0], S[k + 1][1] - S[k][1])
            q = math.hypot(*e)
            N.append((-e[1] / q, e[0] / q))
        n = unit(vec(*[N[1][c] + 0.5 * ((N[0][c] if f < 0.5 else N[2][c]) - N[1][c]) * abs(1 - 2 * f) for c in (0, 1)], 0))
        return S[i][0] * (1 - f) + S[i + 1][0] * f - n[0] * sink, max(0.0, S[i][1] * (1 - f) + S[i + 1][1] * f - n[1] * sink), n

    ao = lambda p: 0.45 + 0.55 * min(1, max(0, p[1]) / 0.7)
    dim = lambda p: (0.58, 0.62, 0.82)[lod] * ao(p)
    wind = lambda p: 0.05 + 0.10 * max(0, p[1])
    bump = lambda x, y, z: 0.018 * (math.sin(5 * x * math.pi) * math.cos(4.1 * y + 2.0 * z) + 0.6 * math.sin(3 * x * math.pi + 7 * z + 3 * y))

    def side(sink, amp):
        def f(u, v):
            z, y, n = section(v, sink + (IN if u in (0.0, 1.0) else 0))
            x = (u - 0.5) * L_
            k = amp * bump(x, y, z)
            return vec(x, y + n[1] * k, z + n[0] * k), vec(0, n[1], n[0])
        return f

    def end(s, inset):
        def f(u, v):
            i = round(v * 3)
            y, w = (0, H - R, H - R * 0.3, H)[i], (D / 2, D / 2, D / 2 - R * 0.3, D / 2 - R)[i]
            return vec(s * (L_ / 2 - max(0.002, inset - inside - IN)), max(0, y - inset * 0.8), (u - 0.5) * 2 * (w - inset * 0.8)), vec(s, 0, 0)
        return f

    core, T = lambda p: 0.42 if lod == 0 else 0.25, 0.55
    _patch(m, "leaves_hedge", side(inside, 1 if lod == 0 else 0), 1, 9, (L_ / T, turn / T), dim, wind, rows, us)
    _patch(m, "bark_brown", side(inside + 0.05, 0), 1, 9, (2, 3), core, wind, rows)
    for e in (-1, 1):
        _patch(m, "leaves_hedge", end(e, inside + IN), 1, 3, (D / T, H / T), dim, wind, [0, (H - R) / H, 1 - R * 0.3 / H, 1])
        _patch(m, "bark_brown", end(e, inside + IN + 0.05), 1, 3, (1, 1), core, wind, [0, (H - R) / H, 1 - R * 0.3 / H, 1])
    if lod < 2:
        spots = []
        n = (430, 170)[lod]
        for i in range(n):
            u, v = (i + rng.random()) / n, ((i * 0.6180339887) % 1.0)
            z, y, q = section(v, inside * 0.8)
            if y > 0.10:
                spots.append((vec((u - 0.5) * L_, y, z), unit(vec(rng.gauss(0, 0.2), q[1] + rng.gauss(0, 0.2), q[0])), ao(vec(0, y, 0))))
        for i in range((56, 18)[lod]):       # the two ends
            y, z = 0.12 + 0.84 * rng.random(), rng.uniform(-0.36, 0.36)
            spots.append((vec((-1, 1)[i % 2] * (L_ / 2 - 0.04), y, z), unit(vec((-1, 1)[i % 2], rng.gauss(0.1, 0.2), rng.gauss(0, 0.2))), ao(vec(0, y, 0))))
        _sprays(m, spots, (0.17, 0.27)[lod], rng, (0.75, 0.42)[lod], L_ / 2)
    d = m.result()
    d["boxes"] = [dict(center=[0, 0.48, 0], half=[1.0, 0.48, 0.36], yaw=0.0, surface=SURFACE["foliage"])]
    return d


def shrub(lod):
    """Loose rounded evergreen, about knee to waist height."""
    m, rng = Mesh(), random.Random(14)
    lobes = [(vec(0.02, 0.50, 0.0), 0.36), (vec(0.26, 0.38, 0.10), 0.27), (vec(-0.25, 0.40, 0.16), 0.27), (vec(-0.12, 0.38, -0.27), 0.26), (vec(0.18, 0.36, -0.24), 0.25), (vec(0.0, 0.34, 0.32), 0.24)]
    ao = lambda p: 0.35 + 0.65 * min(1, max(0, p[1]) / 0.62)
    wind = lambda p: 0.04 + 0.22 * max(0, p[1])

    def ball(c, r, grow, squash=0.9):
        def f(u, v):
            a, b = u * 2 * math.pi, (v - 0.5) * math.pi
            n = vec(math.cos(a) * math.cos(b), math.sin(b), math.sin(a) * math.cos(b))
            q = c + n * (r + grow) * vec(1, squash, 1)
            q[1] = max(q[1], 0.03)
            return q, n
        return f

    nu, nv = ((7, 4), (6, 3), (6, 3))[lod]
    for c, r in lobes[:4 if lod == 2 else 6]:
        _patch(m, "leaves_hedge", ball(c, r, (-0.02, -0.01, 0.03)[lod]), nu, nv, (2 * math.pi * r / 0.55, math.pi * r / 0.55), (lambda p: 0.55 * ao(p)) if lod == 0 else (lambda p: 0.75 * ao(p)) if lod == 1 else ao, wind)
    _patch(m, "bark_brown", ball(vec(0, 0.34, 0), 0.32, 0), 6, 3, (2, 1), lambda p: 0.4, wind)
    if lod == 0:
        for i in range(4):
            a = i * 1.7 + 0.4
            m.tube("bark_brown", [vec(0.10 * math.cos(a), -0.05, 0.10 * math.sin(a)), vec(0.24 * math.cos(a), 0.30, 0.24 * math.sin(a))], [0.012, 0.007], [0, 0.03], 3, tip=False)
    if lod < 2:
        spots, n = [], (50, 28)[lod]
        for i in range(6 * n):
            c, r = lobes[i % 6]
            y = 1 - 1.45 * ((i // 6) + rng.random()) / n
            a = i * 2.39996
            q = math.sqrt(max(0, 1 - y * y))
            k = vec(math.cos(a) * q, y, math.sin(a) * q)
            p = c + k * r * vec(1, 0.9, 1)
            if any(np.linalg.norm(p - o) < q2 * 0.85 for o, q2 in lobes if o is not c) or p[1] < 0.08:
                continue
            spots.append((p, unit(k + UP * 0.2), ao(p)))
        _sprays(m, spots, (0.20, 0.27)[lod], rng, 0.7)
    else:
        spots = []
        for i in range(18):
            c, r = lobes[i % 6]
            a = i * 2.39996
            n = unit(vec(math.cos(a), rng.uniform(0.1, 1.2), math.sin(a)))
            spots.append((c + n * r, n, ao(c + n * r)))
        _sprays(m, spots, 0.36, rng, 0.7)
    d = m.result()
    d["boxes"] = []
    return d


raw_prop("hedge", (10, 34, 220), hedge, "2 m clipped hedge, repeats along X")
raw_prop("shrub", (9, 28, 120), shrub, "loose evergreen shrub")
