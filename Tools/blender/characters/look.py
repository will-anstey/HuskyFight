"""Pictures of exported skins, traced on the CPU in plain Python. Reads what lies in Assets/characters and shades it with the
renderer's own tangent-space maths, so that a wrong weight, tangent or texture shows here first.

python3 Tools/blender/characters/look.py [options] skin ...
  --views q,front,side,back,face,faceq,bust,feet ...   (default q)
  --clip run_f:0.2,aim_rifle:0      poses, one column per entry (default: bind pose)
  --lod 0  --size 420x760  --out name.png  --columns n  --flat 1 (no textures)  --crop x0,y0,x1,y1 (shares of the picture, for close-ups of a large --size)
"""
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from PIL import Image

import paths
import hfa
import rig
from kit import native

VIEWS = {   # angle (0 looks at the front, 90 at the character's right side), target height, camera height above it, picture height in metres
    "front": (0, 0.93, 0.10, 2.02), "q": (32, 0.93, 0.30, 2.02), "ql": (-32, 0.93, 0.30, 2.02), "side": (90, 0.93, 0.10, 2.02), "back": (180, 0.93, 0.25, 2.02), "qb": (212, 0.93, 0.35, 2.02),
    "face": (0, "head", 0.01, 0.36), "faceq": (35, "head", 0.02, 0.36), "faceql": (-35, "head", 0.02, 0.36), "faces": (90, "head", 0.01, 0.36), "faceb": (180, "head", 0.03, 0.40), "facet": (20, "head", 0.6, 0.40),
    "bust": (25, "bust", 0.03, 0.85), "bustf": (0, "bust", 0.03, 0.85), "bustb": (205, "bust", 0.06, 0.85), "feet": (40, 0.14, 0.30, 0.55), "feets": (90, 0.10, 0.10, 0.45), "waist": (20, 0.98, 0.05, 0.75), "waistb": (200, 0.98, 0.05, 0.75),
    "legs": (25, 0.5, 0.15, 1.1), "handr": (60, "hand", 0.05, 0.34), "handrb": (120, "hand", 0.05, 0.34), "top": (0, 1.2, 3.0, 1.6), "game": None,
}


def unit(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-12)


def to_linear(c):
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def to_srgb(c):
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.maximum(c, 1e-9) ** (1 / 2.4) - 0.055)


class Texture:
    """A picture with its smaller levels."""
    cache = {}

    def __init__(self, path, color):
        a = np.asarray(Image.open(path)).astype(np.float32) / 255
        a = a[..., None] if a.ndim == 2 else a
        if color:
            a[..., :3] = to_linear(a[..., :3])
        self.levels = [a]
        while min(self.levels[-1].shape[:2]) > 4:
            b = self.levels[-1]
            self.levels.append((b[::2, ::2] + b[1::2, ::2] + b[::2, 1::2] + b[1::2, 1::2]) / 4)

    @classmethod
    def get(cls, name, color):
        p = os.path.join(paths.CACHE, "tex", name + ".png")
        k = (p, color, os.path.getmtime(p) if os.path.exists(p) else 0)
        if k not in cls.cache:
            cls.cache[k] = cls(p, color) if os.path.exists(p) else None
        return cls.cache[k]

    def sample(self, uv, level):
        a = self.levels[int(np.clip(round(level), 0, len(self.levels) - 1))]
        h, w = a.shape[:2]
        x, y = uv[:, 0] * w - 0.5, uv[:, 1] * h - 0.5
        i, j = np.floor(x).astype(int), np.floor(y).astype(int)
        fx, fy = (x - i)[:, None], (y - j)[:, None]
        i0, i1, j0, j1 = i % w, (i + 1) % w, j % h, (j + 1) % h
        return (a[j0, i0] * (1 - fx) + a[j0, i1] * fx) * (1 - fy) + (a[j1, i0] * (1 - fx) + a[j1, i1] * fx) * fy


class Material:
    def __init__(self, d, flat=False):
        self.base = np.array(d.get("baseColor", [1, 1, 1, 1])[:3], float)
        self.rough, self.metal = d.get("roughness", 1.0 if d.get("orm") else 0.6), d.get("metallic", 1.0 if d.get("orm") else 0.0)
        self.flags = d.get("flags", []) or []
        get = lambda k, c: Texture.get(d[k], c) if d.get(k) and not flat else None
        self.albedo, self.normal, self.orm = get("albedo", True), get("normal", False), get("orm", False)
        if flat and d.get("averageAlbedo"):
            self.base = np.array(d["averageAlbedo"], float)


def plain(color, rough=0.6, metal=0.0):
    return Material({"baseColor": [*color, 1], "roughness": rough, "metallic": metal})


class Figure:
    """One exported mesh: a skin or a prop."""
    ref = None

    def __init__(self, name, lod=0, folder=None, materials=None, flat=False):
        folder = folder or paths.ASSETS
        _, self.meta, a = hfa.read(os.path.join(folder, name + ".hfa"))
        subs = self.meta["lods"][lod]["submeshes"]
        idx = np.concatenate([a["index"][s["indexOffset"]:s["indexOffset"] + s["indexCount"]] for s in subs]).reshape(-1, 3).astype(int)
        self.slot = np.concatenate([np.full(s["indexCount"] // 3, k) for k, s in enumerate(subs)])
        used, inv = np.unique(idx, return_inverse=True)
        self.tri = inv.reshape(-1, 3)
        self.p, self.n = a["position"][used].astype(float), a["normal"][used].astype(float)
        self.uv = a["uv"][used].astype(float) if "uv" in a else np.zeros((len(used), 2))
        self.t = a["tangent"][used].astype(float) if "tangent" in a else np.tile([1, 0, 0, 1.0], (len(used), 1))
        self.ao = a["color"][used][:, 0] / 255.0 if "color" in a else np.ones(len(used))
        if materials is None:
            materials = json.load(open(os.path.join(folder, "materials.json")))
        self.mats = [Material(materials.get(s["material"], {"baseColor": [0.4, 0.4, 0.42, 1]}), flat) for s in subs]
        if "joints" in a:
            self.joints, self.weights = a["joints"][used].astype(int), a["weights"][used] / 255.0
            self.ib = np.swapaxes(a["inverse_bind"].reshape(-1, 4, 4), 1, 2).astype(float)
            self.offsets = np.array(self.meta["bindTranslations"])
            # Like SkinRig in HFAnim: the way of the hips goes with the length of the legs, thick soles and blades only lift the body.
            shin, foot = rig.J["shin_l"], rig.J["foot_l"]
            legs = lambda t: np.linalg.norm(t[shin]) + np.linalg.norm(t[foot]) - t[shin - 1][1]
            if Figure.ref is None:
                ref = np.array([j["translation"] for j in hfa.read(os.path.join(paths.ASSETS, "skeleton.hfa"))[1]["joints"]])
                row = hfa.read(os.path.join(paths.ASSETS, "anims.hfa"))[2]["idle"][0].astype(float)
                Figure.ref = ref[1][1], legs(ref), rig.fk(row[:-3].reshape(44, 4), ref, row[-3:] * ref[1][1])[1][foot][1]
            hips, length, ankle = Figure.ref
            k = legs(self.offsets) / length
            self.reach, self.rise = hips * k, np.array([0, np.linalg.inv(self.ib[foot])[1, 3] - ankle * k, 0])

    def palette(self, row):
        wr, wp = rig.fk(row[:-3].reshape(44, 4), self.offsets, row[-3:] * self.reach + self.rise)
        return rig.matrices(wr, wp) @ self.ib

    def posed(self, palette):
        m = np.einsum("vk,vkij->vij", self.weights, palette[self.joints])
        r = m[:, :3, :3]
        return np.einsum("vij,vj->vi", r, self.p) + m[:, :3, 3], unit(np.einsum("vij,vj->vi", r, self.n)), np.concatenate([unit(np.einsum("vij,vj->vi", r, self.t[:, :3])), self.t[:, 3:]], 1)

    def spot(self, name, palette=None):
        """Head, bust or hand of the posed figure."""
        bind = np.linalg.inv(self.ib) if palette is None else palette @ np.linalg.inv(self.ib)
        j, o = {"head": ("head", [0, 0.065, -0.03]), "bust": ("head", [0, -0.17, 0]), "hand": ("hand_r", [0, -0.07, 0])}[name]
        m = bind[rig.J[j]]
        return m[:3, 3] + (m[:3, :3] @ np.array(o) if name != "bust" else np.array(o))


class Stage:
    SUN = unit(np.array([-0.55, 0.85, -0.75]))
    RIM = unit(np.array([0.7, 0.55, 0.9]))

    def __init__(self, floor=True):
        self.parts, self.mats, self.count, self.tris = [], [], 0, 0
        self.P, self.N, self.T, self.UV, self.AO, self.I, self.M = [], [], [], [], [], [], []
        if floor:
            v = np.array([[-40, 0, -40], [-40, 0, 40], [40, 0, 40], [40, 0, -40.0]])
            self.add(v, np.tile([0, 1.0, 0], (4, 1)), np.array([[0, 1, 2], [0, 2, 3]]), [plain((0.30, 0.31, 0.33), 0.9)])

    def add(self, p, n, tri, mats, slot=None, uv=None, t=None, ao=None):
        k = len(p)
        self.P.append(p); self.N.append(n); self.I.append(np.asarray(tri) + self.count)
        self.UV.append(np.zeros((k, 2)) if uv is None else uv)
        self.T.append(np.tile([1, 0, 0, 1.0], (k, 1)) if t is None else t)
        self.AO.append(np.ones(k) if ao is None else ao)
        self.M.append((np.zeros(len(tri), int) if slot is None else slot) + len(self.mats))
        self.mats += mats
        self.count += k

    def figure(self, f, palette=None, offset=(0, 0, 0)):
        p, n, t = (f.p, f.n, f.t) if palette is None else f.posed(palette)
        self.add(p + np.asarray(offset), n, f.tri, f.mats, f.slot, f.uv, t, f.ao)

    def prop(self, f, m, offset=(0, 0, 0)):
        r = m[:3, :3]
        self.add(f.p @ r.T + m[:3, 3] + np.asarray(offset), unit(f.n @ r.T), f.tri, f.mats, f.slot, f.uv, np.concatenate([f.t[:, :3] @ r.T, f.t[:, 3:]], 1), f.ao)

    def build(self):
        c = lambda a: np.concatenate(a)
        self.p, self.n, self.t, self.uv, self.ao, self.i, self.m = c(self.P), c(self.N), c(self.T), c(self.UV), c(self.AO), c(self.I), c(self.M)
        self.bvh = native.BVH(self.p, self.i)
        return self

    def shot(self, eye, target, size, fov=None, ortho=None, spp=4, exposure=1.0, sky=(0.50, 0.56, 0.66), rays=8, crop=None):
        """fov: vertical degrees; ortho: height of the picture in metres. crop: x0, y0, x1, y1 as shares of the picture; only that part is drawn."""
        if not hasattr(self, "bvh"):
            self.build()
        w, h = size
        eye, target = np.asarray(eye, float), np.asarray(target, float)
        f = unit(target - eye)
        r = unit(np.cross(f, [0, 1, 0]))
        u = np.cross(r, f)
        x0, y0, x1, y1 = (0, 0, w, h) if crop is None else (int(crop[0] * w), int(crop[1] * h), int(crop[2] * w), int(crop[3] * h))
        acc = np.zeros(((y1 - y0) * (x1 - x0), 3))
        rng = np.random.default_rng(1)
        jit = [(0.5, 0.5)] if spp == 1 else [((k + 0.5) / spp, (k * 0.618034 + 0.31) % 1) for k in range(spp)]
        yy, xx = np.mgrid[y0:y1, x0:x1]
        for jx, jy in jit:
            x, y = ((xx.ravel() + jx) / w * 2 - 1) * w / h, 1 - (yy.ravel() + jy) / h * 2
            if ortho:
                o = eye + (r * x[:, None] + u * y[:, None]) * ortho / 2
                d = np.broadcast_to(f, o.shape)
            else:
                k = math.tan(math.radians(fov) / 2)
                d = unit(f + (r * x[:, None] + u * y[:, None]) * k)
                o = np.broadcast_to(eye, d.shape)
            acc += self.trace(o, d, h, fov, ortho, sky, rays, rng)
        c = acc / len(jit) * exposure
        c = c / (1 + np.maximum(c - 0.6, 0) * 0.55)     # soft shoulder
        return (np.clip(to_srgb(c), 0, 1) * 255 + 0.5).astype(np.uint8).reshape(y1 - y0, x1 - x0, 3)

    def see(self, o, d, far=100.0):
        """Nearest surface, looking through the holes of alpha-tested ones."""
        dist, tri, b = (np.array(a) for a in self.bvh.cast(o, d, far))
        cut = np.array([m.albedo is not None and "alphaTest" in m.flags for m in self.mats])
        if not cut.any():
            return dist, tri, b
        todo = np.nonzero(tri >= 0)[0]
        for _ in range(10):
            todo = todo[cut[self.m[tri[todo]]]]
            if not len(todo):
                break
            clear = np.zeros(len(todo), bool)
            for k in np.unique(self.m[tri[todo]]):
                q = self.m[tri[todo]] == k
                t = todo[q]
                uv = np.einsum("nk,nkj->nj", b[t].astype(float), self.uv[self.i[tri[t]]])
                clear[q] = self.mats[k].albedo.sample(uv, 0)[:, 3] < 0.5
            todo = todo[clear]
            if not len(todo):
                break
            start = dist[todo] + 0.0004
            t2, tri[todo], b[todo] = self.bvh.cast(o[todo] + d[todo] * start[:, None], d[todo], far)
            dist[todo] = start + t2
            todo = todo[tri[todo] >= 0]
        return dist, tri, b

    def trace(self, o, d, h, fov, ortho, sky, rays, rng):
        sky = np.array(sky)
        dist, tri, b = self.see(o, d)
        out = np.tile(sky * 0.85, (len(o), 1)) * (0.75 + 0.25 * np.clip(d[:, 1:2] * 2 + 0.5, 0, 1))
        hit = np.nonzero(tri >= 0)[0]
        if not len(hit):
            return out
        ti, b, dist, d = tri[hit], b[hit].astype(float), dist[hit].astype(float), d[hit]
        i = self.i[ti]
        mix = lambda a: np.einsum("nk,nk...->n...", b, a[i])
        P, N, T, uv, ao = o[hit] + d * dist[:, None], unit(mix(self.n)), mix(self.t), mix(self.uv), mix(self.ao)
        g = unit(np.cross(self.p[i[:, 1]] - self.p[i[:, 0]], self.p[i[:, 2]] - self.p[i[:, 0]]))
        back = (g * d).sum(1) > 0
        N[back] *= -1
        g[back] *= -1
        base, rough, metal, sn = np.ones((len(hit), 3)), np.zeros(len(hit)), np.zeros(len(hit)), np.tile([0, 0, 1.0], (len(hit), 1))
        skin, cloth = np.zeros(len(hit), bool), np.zeros(len(hit), bool)
        pixel = (dist.mean() * 2 * math.tan(math.radians(fov) / 2) if not ortho else ortho) / h
        for k in np.unique(self.m[ti]):
            s, m = self.m[ti] == k, self.mats[k]
            base[s], rough[s], metal[s] = m.base, m.rough, m.metal
            skin[s], cloth[s] = "skin" in m.flags, "cloth" in m.flags
            if m.albedo or m.normal or m.orm:
                tex = m.albedo or m.normal or m.orm
                if not hasattr(m, "density"):
                    q = self.i[self.m == k]
                    e = np.linalg.norm(np.cross(self.p[q[:, 1]] - self.p[q[:, 0]], self.p[q[:, 2]] - self.p[q[:, 0]]), axis=1).sum()
                    a = self.uv[q]
                    f2 = np.abs((a[:, 1, 0] - a[:, 0, 0]) * (a[:, 2, 1] - a[:, 0, 1]) - (a[:, 1, 1] - a[:, 0, 1]) * (a[:, 2, 0] - a[:, 0, 0])).sum()
                    m.density = math.sqrt(max(f2, 1e-12) / max(e, 1e-12))      # uv units per metre
                level = max(math.log2(max(pixel * m.density * tex.levels[0].shape[0], 1e-3)) - 0.3, 0)
                if m.albedo:
                    base[s] *= m.albedo.sample(uv[s], level)[:, :3]
                if m.orm:
                    q = m.orm.sample(uv[s], level)
                    ao[s] *= q[:, 0]
                    rough[s] *= q[:, 1]
                    metal[s] *= q[:, 2]
                if m.normal:
                    q = m.normal.sample(uv[s], level)[:, :2] * 2 - 1
                    sn[s] = np.concatenate([q, np.sqrt(np.clip(1 - (q ** 2).sum(1, keepdims=True), 0, 1))], 1)
        # As in gbufferFragment.
        t = T[:, :3] - N * (T[:, :3] * N).sum(1, keepdims=True)
        t = unit(t + 1e-9)
        bt = np.cross(N, t) * np.sign(T[:, 3:] + 1e-9)
        n = unit(t * sn[:, :1] + bt * sn[:, 1:2] + N * sn[:, 2:])
        V = -d
        at = P + g * 0.0015
        def free(L, far=50):
            dist, tri, _ = self.see(at, np.broadcast_to(L, at.shape), far)
            return ((tri < 0) | (dist > far)).astype(float)
        c = np.zeros((len(hit), 3))
        rough = np.clip(rough, 0.05, 1)
        f0 = 0.04 * (1 - metal[:, None]) + base * metal[:, None]
        diff = base * (1 - metal[:, None])
        for L, color, shadow in ((self.SUN, np.array([2.5, 2.35, 2.1]), True), (self.RIM, np.array([0.75, 0.85, 1.0]), True), (unit(V.mean(0) + [0, 0.2, 0]), np.array([0.35, 0.36, 0.38]), False)):
            nl = n @ L
            lit = free(L) if shadow else 1.0
            wrap = np.where(skin[:, None], np.clip((nl[:, None] + np.array([0.28, 0.10, 0.06])) / np.array([1.28, 1.10, 1.06]), 0, 1), np.clip(nl, 0, 1)[:, None])
            H = unit(V + L)
            nh, nv, vh = np.clip((n * H).sum(1), 0, 1), np.clip((n * V).sum(1), 1e-3, 1), np.clip((V * H).sum(1), 0, 1)
            a2 = rough ** 4
            D = a2 / (np.pi * (nh ** 2 * (a2 - 1) + 1) ** 2)
            k = (rough + 1) ** 2 / 8
            nlc = np.clip(nl, 0, 1)
            G = 1 / ((nv * (1 - k) + k) * (nlc * (1 - k) + k) * 4)
            F = f0 + (1 - f0) * (1 - vh[:, None]) ** 5
            c += color * np.asarray(lit)[..., None] * (diff * wrap / np.pi * 1.0 + (D * G * nlc)[:, None] * F)
        # Sky light with short occlusion rays.
        q = rng.random((len(hit), 2)) if rays else None
        open_ = np.zeros(len(hit))
        for k in range(rays):
            a, z = 2 * np.pi * (q[:, 0] + k * 0.618034), np.sqrt((k + q[:, 1]) / rays)
            v = np.stack([np.cos(a) * z, np.sin(a) * z, np.sqrt(1 - z * z)], 1)
            tt = unit(np.cross(n, np.where(np.abs(n[:, 1:2]) < 0.9, [0, 1.0, 0], [1.0, 0, 0])))
            v = tt * v[:, :1] + np.cross(n, tt) * v[:, 1:2] + n * v[:, 2:]
            open_ += free(v, 0.6)
        open_ = (open_ / rays if rays else 1) * ao
        up = 0.5 + 0.5 * n[:, 1:2]
        c += diff * (sky * up + np.array([0.20, 0.19, 0.18]) * (1 - up)) * open_[:, None] * 0.95
        R = d - 2 * n * (d * n).sum(1, keepdims=True)
        nv = np.clip((n * V).sum(1), 0, 1)[:, None]
        F = f0 + (np.maximum(1 - rough[:, None], f0) - f0) * (1 - nv) ** 5
        env = sky * (0.55 + 0.75 * np.clip(R[:, 1:2] * 1.4 + 0.1, 0, 1)) * (1 - 0.55 * rough[:, None])
        c += env * F * open_[:, None]
        if cloth.any():
            c[cloth] += diff[cloth] * ((1 - nv[cloth]) ** 3) * 0.25 * open_[cloth, None]
        out[hit] = c
        return out


def camera(view, figure, palette=None, turn=0):
    if view == "game":                                       # what the player sees: 3.2 m behind, 1.9 m up, a little to the right
        return np.array([0.45, 1.9, 3.17]), np.array([0, 0.93, 0]), 36.0
    ang, h, up, tall = VIEWS[view]
    t = figure.spot(h, palette) if isinstance(h, str) else np.array([0, h, 0.0])
    a = math.radians(ang + turn)
    dist = tall * 4.2
    return t + np.array([math.sin(a) * dist, up * (dist / 3 if tall < 1 else 1), -math.cos(a) * dist]), t, 2 * math.degrees(math.atan(tall / 2 / dist))


def grid(images, columns, gap=4):
    rows = [images[k:k + columns] for k in range(0, len(images), columns)]
    wide = [max(r[c].shape[1] for r in rows if c < len(r)) for c in range(columns) if c < len(images)]
    high = [max(i.shape[0] for i in r) for r in rows]
    out = np.full((sum(high) + gap * (len(rows) - 1), sum(wide) + gap * (len(wide) - 1), 3), 255, np.uint8)
    y = 0
    for r, h in zip(rows, high):
        x = 0
        for c, i in enumerate(r):
            out[y:y + i.shape[0], x:x + i.shape[1]] = i
            x += wide[c] + gap
        y += h + gap
    return out


def options():
    o, names, a, i = {}, [], sys.argv[1:], 0
    while i < len(a):
        if a[i].startswith("--"):
            o[a[i][2:]] = a[i + 1]
            i += 1
        else:
            names.append(a[i])
        i += 1
    return o, names


def main():
    o, names = options()
    if not names:
        import roster
        names = [k for k in roster.ORDER if os.path.exists(os.path.join(paths.ASSETS, k + ".hfa"))]
    views = o.get("views", "q").split(",")
    size = tuple(int(x) for x in o.get("size", "420x760").split("x"))
    poses = [None]
    if "clip" in o:
        _, m, clips = hfa.read(os.path.join(paths.ASSETS, "anims.hfa"))
        fps = {c["name"]: c["fps"] for c in m["clips"]}
        poses = []
        for c in o["clip"].split(","):
            n, _, t = c.partition(":")
            poses.append(clips[n][int(round(float(t or 0) * fps[n])) % len(clips[n])].astype(float))
    pics = []
    for n in names:
        f = Figure(n, int(o.get("lod", 0)), flat=bool(o.get("flat")))
        for row in poses:
            pal = None if row is None else f.palette(row)
            s = Stage()
            s.figure(f, pal)
            for v in views:
                e, t, fov = camera(v, f, pal, float(o.get("turn", 0)))
                pics.append(s.shot(e, t, size, fov=fov, spp=int(o.get("spp", 4)), crop=[float(x) for x in o["crop"].split(",")] if "crop" in o else None))
    k = len(poses) * len(views)
    out = os.path.join(paths.PREVIEW, o.get("out", "look.png"))
    Image.fromarray(grid(pics, int(o.get("columns", k if k > 1 else min(7, len(pics)))))).save(out)
    print(out)


if __name__ == "__main__":
    main()
