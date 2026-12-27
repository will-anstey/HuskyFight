"""Head, eyes, teeth and hands of a human skin."""
import numpy as np

import body as B
import face as F
from rig import J, NJ

from . import ops
from .geo import Geo, grid, join, smoothstep
from .native import BVH
from .part import Part
from .places import Places
from .sdf import tidy


def one(joint, n):
    w = np.zeros((n, NJ))
    w[:, J[joint]] = 1
    return w


class Human(Places):
    """A body with its detailed version and helpers to find places on it."""

    def __init__(self, **shape):
        self.body = B.Body(**shape)
        b = self.body
        self.cage = Geo(b.verts, b.quads)
        self.cage.at["W"] = b.joint_weights()
        self.high, self.high_cage = ops.scan_detail(b.verts, b.gender)
        self.limit = self.high.v[:len(b.verts)].copy()          # cage vertices on the detailed surface
        d = np.linalg.norm(self.limit - b.verts, axis=1)
        if np.median(d) > 0.004:
            raise RuntimeError("subdivided vertices are in another order")
        self.j = b.joints
        self.marks = b.landmarks()
        self.p = b.point
        self.scale = b.stature / 1.70
        self._soft = {}
        self._attributes()

    def _attributes(self):
        """Masks for the painter, defined on the cage and carried to the detailed mesh."""
        d, v = B.data(), self.body.verts
        n = len(v)
        m = d["mirror"]
        lips = np.zeros(n)
        for rows in (F.LIP_UP, F.LIP_LOW):
            for k, row in enumerate(rows):
                last = k == len(rows) - 1
                lips[row] = lips[m[row]] = 0.5 if last else 1.0
        fs = d["face_set"]
        for s in (7, 8):
            i = np.unique(d["quads"][fs == s])
            lips[i[i >= 0]] = 1
        nail = np.zeros(n)
        for side in "lr":
            for f in B.NAILS[side].values():
                q = d["quads"][fs == f]
                nail[np.unique(q[q >= 0])] = 1
        self.cage.at.update(lips=lips, nail=nail)
        c = self.cage.subdivided(1)
        t, _ = c.triangles()
        self._t = c.f.reshape(-1)[t]
        self._c = c
        self._bvh = BVH(c.v, self._t)

    def attributes(self, g, names=("W",)):
        """Copies cage attributes to any mesh near the skin."""
        _, tri, b = self._bvh.nearest(g.v)
        for k in names:
            a = self._c.at[k][self._t[tri]]
            g.at[k] = (a * b.reshape(b.shape + (1,) * (a.ndim - 2))).sum(1)
        return g

    # ---- the body as a solid ----
    def soft(self, rounds):
        """The body with its relief smoothed away, as fabric sees it: ray tree, corners, normals and weights."""
        if rounds not in self._soft:
            g = Geo(self.limit, self.body.quads).smooth(rounds, 0.5)
            t = g.f.reshape(-1)[g.triangles()[0]]
            self._soft[rounds] = (BVH(g.v, t), g.v[t], g.normals()[t], self.cage.at["W"][t])
        return self._soft[rounds]

    def dist(self, p, rounds=0):
        """Signed distance to the skin."""
        tree, v, n, _ = self.soft(rounds)
        d, tri, b = tree.nearest(p)
        q = np.einsum("ijk,ij->ik", v[tri], b)
        return d * np.where(np.einsum("ijk,ij->ik", n[tri], b).__mul__(p - q).sum(1) < 0, -1, 1)

    def weigh(self, g, rounds=12, blur=2):
        """Joint weights from the nearest point of the body."""
        tree, _, _, w = self.soft(rounds)
        _, tri, b = tree.nearest(g.v)
        g.at["W"] = np.einsum("ijk,ij->ik", w[tri], b)
        if blur:
            g.at["W"] = g.smooth(blur, 0.5, values=g.at["W"])
        return g

    # ---- parts ----
    def head(self, tris=2300, chest=0.0, ears=True, scalp=0.25, neck_z=None, density=1.0, **paint):
        """Face, ears and neck. chest: how far the skin continues below the neck, for open collars."""
        q, v = self.body.quads, self.limit
        d = B.data()
        mask = B.part_faces("head", *(("ear_l", "ear_r") if ears else ()))
        c = self.cage.centers()
        base = self.j["neck"]
        if chest:
            near = np.linalg.norm((c - (base + [0, 0.03, -0.01])) * [0.8, 1, 1], axis=1) < 0.09 + chest
            mask |= near & B.part_faces("torso")
        if neck_z is not None:
            mask &= c[:, 2] > neck_z
        low = Geo(v, q).take(mask)
        ids = low.source
        scan = d["male_scan"][ids]
        fs = d["face_set"][mask]
        low.fa["panel"] = self._face_panels(low, scan, fs)
        ops.unwrap(low, up=(0, 0, 1))
        # What matters most: eyes, mouth, nose, silhouette of the ears. The scalp is under hair or a hat.
        s = self.scale
        w = np.full(len(low.v), 0.30)
        eye = np.minimum(*(np.linalg.norm((low.v - self.marks["eye_" + k]) / [1.25, 1, 1], axis=1) for k in "lr"))
        mouth = np.linalg.norm((low.v - (self.p("lip_up") + self.p("lip_low")) / 2) / [1.5, 1.4, 1], axis=1)
        nose = np.linalg.norm(low.v - self.p("nose_tip"), axis=1)
        for dist, r, k in ((eye, 0.021, 0.95), (mouth, 0.020, 0.85), (nose, 0.022, 0.7)):
            w = np.maximum(w, k * (1 - smoothstep(r * s, 1.7 * r * s, dist)))
        front = low.v[:, 1] - self.j["head"][1]
        up = low.v[:, 2] - self.p("glabella")[2]
        w = np.where((front < 0.03) | (up > 0.03 * s), np.minimum(w, scalp), w)
        faces_out = np.isin(low.fa["panel"], (2, 3))
        ear = np.zeros(len(low.v), bool)
        ear[np.unique(low.f[faces_out][low.f[faces_out] >= 0])] = True
        w[ear] = 0.45
        g = ops.close_small(ops.decimate(low, tris, w, attributes=False))
        self.attributes(g)
        more = mask | (np.linalg.norm((c - (base + [0, 0.03, -0.01])) * [0.8, 1, 1], axis=1) < 0.13 + chest) & B.part_faces("torso", "head")      # reaches past the border, so that every ray finds something
        high = self.high.take(more[self.high_cage] | (B.part_faces("mouth_in", "eye_l", "eye_r")[self.high_cage]))
        self.attributes(high, ("lips",))
        return Part("head", g, high, group="skin", paint="skin", density=density, front=0.006, back=0.012, keep=1.6, **paint)

    def _face_panels(self, low, scan, fs):
        """1 the face, 2 and 3 the ears, 0 and 4 the scalp left and right, 5 and 6 the neck behind and in front. As one chart, scalp, neck and chest would lie over each other."""
        g = np.where(low.f < 0, low.f[:, [2]], low.f)
        c = scan[g].mean(1)
        d = c - np.array([0, 0.030, 1.560])
        cos = d[:, 1] / np.linalg.norm(d, axis=1)
        men = B.data()["male_scan"][F.MID["menton"]]
        under = (c[:, 2] - men[2] - 0.004) - (c[:, 1] - men[1]) * -0.36
        out = ((cos > 0.30) & (under > -0.002)).astype(int)
        out[fs == 4], out[fs == 5] = 2, 3
        rest = np.flatnonzero(out == 0)
        g = low.take(rest)
        p, (a, b) = g.centers(), (self.j["neck"], self.j["head"])
        tidy(g, np.where(p[:, 2] > self.marks["ear_r"][2] - 0.005, p[:, 0] > 0, 2 + (p[:, 1] > np.interp(p[:, 2], [a[2], b[2]], [a[1], b[1]]))), 0.05)
        k = g.fa["panel"]
        out[rest] = np.where(k > 0, k + 3, 0)
        return out

    def eyes(self, iris=(0.10, 0.045, 0.02), size=1.0, **paint):
        """The right eye, mirrored for the left. The iris looks straight ahead."""
        r = self.marks["eye_radius"] * 0.988
        c = (self.marks["eye_r"] + self.marks["eye_l"] * [-1, 1, 1]) / 2
        ang = np.radians([0, 9, 17, 25, 32, 45, 62, 84])
        seg = 14
        a = np.linspace(0, 2 * np.pi, seg, endpoint=False)
        bulge = np.interp(np.degrees(ang), [0, 12, 24, 31], [0.055, 0.048, 0.016, 0]) * r
        rings = np.array([[c + (r + b) * np.array([np.sin(t) * np.cos(x), np.cos(t), np.sin(t) * np.sin(x)]) for x in a] for t, b in zip(ang, bulge)])
        v = np.concatenate([rings[0][:1], rings[1:].reshape(-1, 3)])
        fan = np.stack([np.zeros(seg, int), 1 + np.arange(seg), 1 + (np.arange(seg) + 1) % seg, np.full(seg, -1)], 1)
        f = np.concatenate([fan, grid(len(ang) - 1, seg, True) + 1])
        flat = np.concatenate([[[0, 0]], np.concatenate([np.stack([np.cos(a), np.sin(a)], 1) * t * r for t in ang[1:]])])
        g = Geo(v, f, flat[np.where(f < 0, 0, f)])
        n, _ = g.face_normals()
        if ((g.centers() - c) * n).sum() < 0:
            g = g.flipped()
        g.fa["panel"] = np.zeros(len(g.f), int)
        g.at["W"] = one("head", len(g.v))
        return Part("eyes", g, None, group="hard", paint="eye", density=2.0, mirror=True, keep=0.8, center=c.tolist(), radius=r, iris=list(iris), size=size, drop=2, **paint)

    def lashes(self, length=0.0045, color=(0.012, 0.009, 0.007), lower=False):
        """A thin curved fringe along the upper lid."""
        loop = self.limit[F.LASH_UP][1:]
        from .geo import catmull
        p = catmull(loop, 10)
        c = self.marks["eye_r"]
        t = np.linspace(0, 1, 10)
        out = p - c
        out /= np.linalg.norm(out, axis=1)[:, None]
        l = length * self.scale * (0.45 + 0.75 * np.sin(np.pi * np.clip(t * 0.75 + 0.22, 0, 1)))
        dirs = out * [0.55, 1.0, 0.25] + np.stack([0.25 * (t - 0.35), np.full(10, 0.1), np.full(10, 0.45)], 1)
        dirs /= np.linalg.norm(dirs, axis=1)[:, None]
        a = p + out * 0.0002
        b = a + dirs * l[:, None] * 0.6 + np.array([0, 0, -0.0002])
        e = a + dirs * l[:, None] + np.outer(l, [0, 0, 0.35])
        v = np.concatenate([a, b, e])
        f = grid(3, 10)
        uv = np.stack([np.tile(t * 0.03, 3), np.repeat([0, 0.6, 1.0], 10) * length], 1)
        g = Geo(v, f, uv[f])
        g.fa["panel"] = np.zeros(len(f), int)
        g = join([g, g.flipped()])                 # both sides
        g.at["W"] = one("head", len(g.v))
        return Part("lashes", g, None, group="hard", paint="plain", density=0.8, mirror=True, keep=0.2, color=list(color), rough=0.8, drop=1, solid=False)

    def teeth(self):
        """Two rows of teeth and a dark mouth behind them, seen when the jaw opens."""
        up, corner, s = (self.p("lip_up") + self.p("lip_low")) / 2, self.p("mouth_corner_r"), self.scale
        a = np.linspace(-1.15, 1.15, 13)
        out = []
        for z0, z1, joint, inset in ((0.0015, 0.0105, "head", 0.0085), (-0.0085, -0.0002, "jaw", 0.0105)):
            arc = lambda r, z: np.stack([np.sin(a) * (abs(corner[0]) * 0.92 - r), up[1] - inset * s - r - (1 - np.cos(a)) * 0.034 * s, np.full(13, up[2] + z * s)], 1)
            rows = [arc(0.0012 * s, z1), arc(0.0, (z0 + z1) / 2), arc(0.0010 * s, z0), arc(0.006 * s, z0 + (0.0005 if joint == "head" else 0.001))]
            if joint == "jaw":
                rows = [arc(0.006 * s, z1), arc(0.0010 * s, z1), arc(0.0, (z0 + z1) / 2), arc(0.0012 * s, z0)]
            v = np.concatenate(rows)
            f = grid(4, 13)
            uv = np.stack([np.tile(a * 0.026 * s, 4), np.repeat(np.linspace(0, 0.016, 4), 13) + (0.03 if joint == "jaw" else 0)], 1)
            g = Geo(v, f, uv[f])
            n, _ = g.face_normals()
            if n[:, 1].sum() < 0:
                g = g.flipped()
            g.fa["panel"] = np.full(len(f), 0 if joint == "head" else 1)
            g.fa["mat"] = np.zeros(len(f), int)
            g.at["W"] = one(joint, len(v))
            out.append(g)
        # Tongue and throat: a bowl behind the teeth.
        d, q = B.data(), None
        cavity = Geo(self.limit, self.body.quads).take(B.part_faces("mouth_in"))
        cavity.v = cavity.v
        self.attributes(cavity)
        cavity.at = {"W": cavity.at["W"]}
        cavity.fa["panel"] = np.full(len(cavity.f), 5)
        ops.unwrap(cavity)
        cavity = ops.decimate(cavity, 90, attributes=False)
        self.attributes(cavity)
        cavity.fa["mat"] = np.ones(len(cavity.f), int)
        g = join(out + [cavity])
        return Part("teeth", g, None, group="hard", paint="mouth", density=0.7, keep=0.25, drop=1)

    def hand(self, tris=520, wrist=None, **paint):
        """The right hand, mirrored. wrist: position on the arm scale where the skin ends (2 is the wrist, less shows the forearm)."""
        faces = B.part_faces("hands_r") | B.part_faces("forearm_r") | B.part_faces("upperarm_r")
        t = self.arm(self.cage.centers(), "r")
        faces &= t > (1.93 if wrist is None else wrist)
        low = Geo(self.limit, self.body.quads).take(faces)
        v = low.v
        _, tri, b = self._bvh.nearest(v)
        # Back of the hand and palm are two islands.
        h = self.body.bind()
        x = h.rot[J["hand_r"]][:, 0]
        x = np.array([x[0], -x[2], x[1]])
        n = low.normals()
        for _ in range(4):
            n = low.smooth(1, 0.6, values=n)
        fn = n[np.where(low.f < 0, low.f[:, [2]], low.f)].mean(1)
        low.fa["panel"] = (fn @ x > 0.0).astype(int)
        arm = self.arm(low.centers(), "r") < 1.9
        if arm.any():
            low.fa["panel"][arm] += 2
        ops.unwrap(low, up=tuple(self.j["hand_r"] - self.j["middle1_r"]))
        w = np.full(len(v), 0.35)
        f = self.arm(v, "r")
        w[f > 2.75] = 0.55
        g = ops.decimate(low, tris, w, attributes=False)
        self.attributes(g)
        high = self.high.take(faces[self.high_cage])
        self.attributes(high, ("nail",))
        return Part("hands", g, high, group="skin", paint="skin", density=1.15, front=0.004, back=0.008, mirror=True, keep=0.9, **paint)

    def skin(self, name, faces, tris, density=0.7, **paint):
        """Any other bare part of the body."""
        low = Geo(self.limit, self.body.quads).take(faces)
        c = low.centers()
        low.fa["panel"] = (low.face_normals()[0][:, 1] > 0).astype(int) + 2 * (c[:, 0] > 0)
        ops.unwrap(low)
        g = ops.decimate(low, tris, attributes=False)
        self.attributes(g)
        high = self.high.take(faces[self.high_cage])
        self.attributes(high, ("nail",))
        return Part(name, g, high, group="skin", paint="skin", density=density, front=0.005, back=0.01, **paint)
