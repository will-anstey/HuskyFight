"""What a skin holds in its menu pose. Every prop hangs on the joint weapon_r, which the game shows only in the menu, so make.py adds it to each skin without further work.
Frame of a held item: origin in the middle of the right fist, +Y towards the thumb, -Z towards the finger tips, the palm looks to -X. A handle runs along Y;
something that lies on the open hand has its underside at x = 0.021."""
import numpy as np

from . import paint as P
from .geo import join, smoothstep, tube
from .paint import lin, noise, strokes, text
from .sdf import box, charts, ell, path, smin, solid


def frame(H, joint="weapon_r"):
    """Rotation (columns are the item's axes) and origin in blender space."""
    from rig import J
    b = H.body.bind()
    r, o = b.rot[J[joint]], b.pos[J[joint]]
    return np.stack([r[0], -r[2], r[1]]), np.array([o[0], -o[2], o[1]])


def local(px, at):
    r, o = np.asarray(at[0]), np.asarray(at[1])
    return (px.p - o) @ r, px.n @ r


class Bench:
    """Builds parts in the frame of the item."""

    def __init__(self, H, joint="weapon_r"):
        self.H, self.joint, (self.r, self.o) = H, joint, frame(H, joint)

    def part(self, name, low, high, paint, density=1.0, **opts):
        from .part import Part
        from .wear import rigid
        return Part("prop_" + name, rigid(low, self.joint), high, group="hard", paint=paint, density=density, drop=1, front=0.005, back=0.005, at=[self.r.tolist(), self.o.tolist()], **opts)

    def turned(self, name, y, r, paint, sides=12, density=1.0, axis=(0, 1, 0), **opts):
        """Something from the lathe: radii r at the places y along the axis."""
        a = np.asarray(axis, float)
        g = tube(self.o + (np.asarray(y, float)[:, None] * a) @ self.r.T, r, sides, up=self.r[:, 0] if abs(a[0]) < 0.5 else self.r[:, 1])
        g.fa["panel"] = np.zeros(len(g.f), int)
        return self.part(name, g, None, paint, density, **opts)

    def solid(self, name, f, lo, hi, step, tris, paint, density=1.0, **opts):
        from . import ops
        r, o = self.r.astype(np.float32), self.o.astype(np.float32)
        lo, hi = np.asarray(lo, float), np.asarray(hi, float)
        c = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]) @ self.r.T + self.o
        g = solid(lambda p: f((p - o) @ r), c.min(0) - 0.006, c.max(0) + 0.006, step, 1)
        low = ops.decimate(g, tris)
        charts(low, 6, self.r.T)
        return self.part(name, low, g, paint, density, **opts)


# ---------------------------------------------------------------- shapes

def stick(b):
    h = 1.075
    shaft = tube(b.o + (np.array([[0, y, 0] for y in (0.10, 0.098, -0.4, -h + 0.02)])) @ b.r.T, [0.012, 0.0155, 0.0155, 0.0150], 8, up=b.r[:, 0], flat=0.75)
    d = np.array([0, -0.30, -0.954])
    way = np.array([[0, -h + 0.04, 0.004], [0, -h, -0.010], *[np.array([0, -h - 0.004, -0.02]) + d * s + np.array([-0.030 * (s / 0.27) ** 2, 0, 0]) for s in (0.05, 0.13, 0.21, 0.27)]])
    blade = tube(b.o + way @ b.r.T, [0.0165, 0.024, 0.034, 0.037, 0.035, 0.022], 8, up=b.r[:, 0], flat=[0.7, 0.45, 0.24, 0.17, 0.13, 0.12])
    g = join([shaft, blade])
    g.uv = None
    g.fa["panel"] = np.concatenate([np.zeros(len(shaft.f), int), np.ones(len(blade.f), int)])
    return [b.part("stick", g, None, "prop_stick", 0.8, long=h)]


def snowball(b):
    f = lambda q: np.linalg.norm(q - [0.0, 0.006, -0.004], axis=1) - 0.047 - 0.0045 * (noise(q, 26, 3, 0.5, 3) - 0.5) * 2
    return [b.solid("snowball", f, [-0.06] * 3, [0.06] * 3, 0.0030, 160, "prop_snow")]


FOLDER = np.array([0.0095, 0.0, 0.055])         # lies flat under the open palm, so the forearm stays outside


def folder(b):
    c = FOLDER

    def f(q):
        q = q - c
        d = np.minimum(box(q, (-0.0095, 0, 0), (0.0018, 0.118, 0.160), 0.0012), box(q, (0.0095, 0, 0), (0.0018, 0.118, 0.160), 0.0012))
        return np.minimum(np.minimum(d, box(q, (0, 0, 0.158), (0.0110, 0.118, 0.0024), 0.002)), box(q, (0, 0, 0.002), (0.0080, 0.112, 0.154), 0.001))
    return [b.solid("folder", f, c - [0.02, 0.13, 0.175], c + [0.02, 0.13, 0.175], 0.0026, 170, "prop_folder")]


def flask(b):
    y = [-0.140, -0.137, -0.128, -0.050, -0.034, 0.046, 0.050, 0.055, 0.0555, 0.080, 0.0805]
    return [b.turned("flask", y, [0.050, 0.0595, 0.0610, 0.0220, 0.0170, 0.0165, 0.0205, 0.0205, 0.0150, 0.0170, 0.012], "prop_flask", 14, 1.2)]


def blueprint(b):
    return [b.turned("blueprint", [-0.26, -0.258, -0.05, 0.16, 0.388, 0.39], [0.022, 0.0275, 0.0262, 0.0265, 0.0280, 0.022], "prop_blueprint", 12)]


def laptop(b):
    a = np.radians(24)
    up, n = np.array([-np.cos(a), 0, -np.sin(a)]), np.array([np.sin(a), 0, -np.cos(a)])
    hinge = np.array([0.0075, 0, -0.106])
    s = hinge + up * 0.110

    def f(q):
        return np.minimum(box(q, (0.0140, 0, 0.004), (0.0065, 0.158, 0.110), 0.004), box(q, s, (0.108, 0.158, 0.0034), 0.003, axes=np.stack([up, [0, 1.0, 0], n])))
    return [b.solid("laptop", f, (-0.22, -0.17, -0.17), (0.03, 0.17, 0.125), 0.0032, 240, "prop_laptop", 1.0, screen=[s.tolist(), up.tolist(), n.tolist()])]


def clipboard(b):
    def f(q):
        d = np.minimum(box(q, (0.0185, 0, 0.010), (0.0024, 0.112, 0.160), 0.002), box(q, (0.0145, 0, 0.020), (0.0022, 0.102, 0.142), 0.001))
        return np.minimum(d, np.minimum(box(q, (0.011, 0, -0.132), (0.0060, 0.052, 0.013), 0.004), box(q, (0.008, 0, -0.150), (0.0050, 0.020, 0.012), 0.004)))
    return [b.solid("clipboard", f, (-0.01, -0.12, -0.18), (0.03, 0.12, 0.18), 0.0026, 200, "prop_clipboard")]


def case_shape(q):
    """Hard-shell briefcase: q[:, 0] along it, q[:, 1] through it, q[:, 2] up."""
    d = box(q, (0, 0, 0), (0.212, 0.040, 0.150), 0.020)
    d = np.maximum(d, -np.maximum(np.abs(q[:, 1]) - 0.0012, -d - 0.003))                                          # the joint between the halves
    rib = np.maximum(np.abs(((q[:, 0] + 0.021) % 0.042) - 0.021) - 0.0075, np.abs(q[:, 2]) - 0.128)
    d = d - 0.0024 * smoothstep(0.002, -0.002, rib) * (np.abs(q[:, 1]) > 0.030)
    grip = path(q, [(-0.052, 0, 0.146), (-0.046, 0, 0.176), (0.046, 0, 0.176), (0.052, 0, 0.146)], [0.0075, 0.0085, 0.0085, 0.0075], 0.004)
    return np.minimum(np.minimum(d, grip), np.minimum(box(q, (-0.125, 0, 0.151), (0.019, 0.022, 0.0055), 0.002), box(q, (0.125, 0, 0.151), (0.019, 0.022, 0.0055), 0.002)))


def case(b):
    turn = lambda q: np.stack([q[:, 1], q[:, 0], q[:, 2] + 0.176], 1)
    return [b.solid("case", lambda q: case_shape(turn(q)), (-0.05, -0.22, -0.34), (0.05, 0.22, 0.02), 0.0036, 420, "prop_case", 0.8)]


def brush(b):
    return [b.turned("brush", [-0.150, -0.148, -0.08, 0.02, 0.10, 0.128, 0.130, 0.170, 0.172, 0.196, 0.222, 0.246], [0.002, 0.0045, 0.0062, 0.0100, 0.0072, 0.0068, 0.0092, 0.0108, 0.0112, 0.0165, 0.0135, 0.0015], "prop_brush", 10, 1.3)]


def book(b):
    a = np.radians(13)

    def f(q):
        q = np.array(q)
        q[:, 1] = np.abs(q[:, 1])
        ax = np.array([[np.cos(a), np.sin(a), 0], [-np.sin(a), np.cos(a), 0], [0, 0, 1.0]])
        d = box(q, (0.0175 - 0.080 * np.sin(a), 0.080, 0.0), (0.0018, 0.082, 0.118), 0.0012, axes=ax)
        return np.minimum(d, box(q, (0.0075 - 0.077 * np.sin(a), 0.079, 0.0), (0.0085, 0.076, 0.112), 0.003, axes=ax) + 0.0)
    return [b.solid("book", f, (-0.04, -0.17, -0.125), (0.03, 0.17, 0.125), 0.0030, 260, "prop_book")]


def mug(b):
    return [b.turned("mug", [-0.105, -0.103, -0.06, 0.075, 0.078, 0.082, 0.100, 0.104, 0.116, 0.118], [0.027, 0.0310, 0.0330, 0.0375, 0.0395, 0.0395, 0.0385, 0.032, 0.030, 0.024], "prop_mug", 14)]


def gavel(b):
    s = np.array([-0.112, -0.110, -0.104, -0.076, -0.071, -0.066, 0.066, 0.071, 0.076, 0.104, 0.110, 0.112]) * 1.28
    r = np.array([0.030, 0.052, 0.058, 0.058, 0.0515, 0.050, 0.050, 0.0515, 0.058, 0.058, 0.052, 0.030]) * 1.28
    top = 0.40
    head = tube(b.o + np.stack([s * 0, s * 0 + top, s], 1) @ b.r.T, r, 14, up=b.r[:, 0])
    head.fa["panel"] = np.zeros(len(head.f), int)
    k = dict(density=0.8)
    return [b.part("gavel", head, None, "wood", grain=b.r[:, 2].tolist(), middle=(b.o + b.r[:, 1] * top).tolist(), bands=[-0.091, 0.091], **k),
            b.turned("handle", [-0.200, -0.195, -0.165, -0.14, 0.0, 0.18, 0.32, 0.345], [0.012, 0.0195, 0.022, 0.0165, 0.0180, 0.0155, 0.0155, 0.022], "wood", 8, 0.8, grain=b.r[:, 1].tolist(), middle=b.o.tolist(), bands=[0.325])]


def cup(b, color="#C8102E"):
    return [b.turned("cup", [-0.062, -0.060, -0.030, 0.022, 0.050, 0.052, 0.058, 0.066, 0.068], [0.026, 0.0300, 0.0330, 0.0375, 0.0400, 0.0425, 0.0425, 0.0400, 0.034], "prop_cup", 14, 1.1, color=color)]


SKINS = {"hockey": stick, "husky": snowball, "aoun": folder, "cos": flask, "coe": blueprint, "khoury": laptop, "bouve": clipboard, "dmsb": case, "camd": brush, "cssh": book, "cps": mug, "law": gavel, "mills": cup}


FROM_BACK = ("hockey", "law", "dmsb")                # the same thing hangs on the back during the match and has to go there in the menu


def parts(H, skin):
    return SKINS[skin](Bench(H)) if skin in SKINS else []


# ---------------------------------------------------------------- painting

def paint_prop_stick(px, c, at, long=1.07, **_):
    q, n = local(px, at)
    y = q[:, 1]
    px.base("#1A1B20", 0.30)
    px.lay(px.on(np.abs(y + 0.62) - 0.17), "#C8102E", 0.28).lay(px.on(np.minimum(np.abs(y + 0.435), np.abs(y + 0.805)) - 0.008), "#F2F2EE", 0.3)
    px.lay(px.on(text(-(y + 0.62), q[:, 2], "NORTHEASTERN", 0.0150, 0.0120, 0.45, 0.22)) * (n[:, 0] > 0.3), "#F2F2EE", 0.3)
    grip = px.on(-0.075 - y) * (y < 0.2)
    px.lay(grip * (y > -0.075), "#ECECE6", 0.85, lift=0.0010)
    blade = y < -long + 0.03
    px.lay(blade * 1.0, "#26272C", 0.35).lay((blade & (q[:, 2] < -0.05) & (q[:, 2] > -0.24)) * 1.0, "#101013", 0.92, lift=0.0008)


def paint_prop_snow(px, c, at, **_):
    px.base("#F1F6FA", 0.72)
    k = noise(px.p, 90, 3, 0.6, 5)
    px.col *= (0.90 + 0.20 * (k - k.mean() + 0.5))[:, None]
    px.h += 0.0006 * (k - k.mean())


def paint_prop_folder(px, c, at, **_):
    q, n = local(px, at)
    y, z = q[:, 1], q[:, 2] - FOLDER[2]
    P.leather(px, c, "#8E1722", 0.42)
    out = np.abs(n[:, 0]) > 0.7
    r = np.maximum(np.abs(y) - 0.106, np.abs(z) - 0.147)
    px.lay(px.on(np.abs(r + 0.003) - 0.0010) * out, "#D9B45A", 0.3, 0.9)
    px.lay(px.on(np.maximum(np.abs(y) - 0.050, np.abs(z - 0.055) - 0.020)) * out, "#F3EDDC", 0.6, 0, 0.0006)
    px.lay(px.on(text(-y * np.sign(n[:, 0]), z - 0.055, "NOTES", 0.017, 0.0125, 0.4, 0.2)) * out, "#2A2A30", 0.6)
    pages = (~out) & (np.abs(q[:, 0] - FOLDER[0]) < 0.0078) & (z < 0.15)
    px.lay(pages * 1.0, "#F4F1E6", 0.8)
    px.col[pages] *= (0.90 + 0.12 * np.sin(q[pages, 0] * 2 * np.pi / 0.0022))[:, None]


def paint_prop_flask(px, c, at, **_):
    q, n = local(px, at)
    y, a = q[:, 1], np.arctan2(q[:, 2], -q[:, 0])
    px.base("#CFE6EA", 0.08)
    level = y + 0.074 + 0.002 * np.sin(a * 2)
    px.lay(px.on(level), "#12C7A6", 0.10)
    px.col *= (1 + 0.35 * smoothstep(-0.09, -0.135, y) * (y < -0.07))[:, None]
    px.lay(px.on(np.abs(level) - 0.0022), "#7FF3DC", 0.10)
    k = noise(q, 160, 2, 0.5, 4)
    px.lay(((k > 0.66) & (level < -0.004)) * 0.8, "#A9FBEA", 0.10)
    for i in range(4):
        px.lay(px.on(np.maximum(np.abs(y + 0.118 - 0.014 * i) - 0.0010, np.abs(a) - (0.34 if i % 2 else 0.22))), "#FFFFFF", 0.4)
    px.lay(px.on(np.maximum(np.abs(np.abs(a) - 2.0) - 0.06, np.abs(y + 0.09) - 0.030)) * 0.8, "#F5FFFE", 0.06)
    px.lay((y > 0.0552) * 1.0, "#B98A5A", 0.85)


def paint_prop_blueprint(px, c, at, **_):
    q, n = local(px, at)
    y, a = q[:, 1], np.arctan2(q[:, 2], q[:, 0])
    px.base("#1E5AA8", 0.75).vary(0.05, 12, 3)
    u = a * 0.027
    px.lay(px.on(np.minimum(np.abs(((y / 0.020) % 1) - 0.5) * 0.020, np.abs(((u / 0.0212 + 0.5) % 1) - 0.5) * 0.0212) - 0.0005) * 0.55, "#9CC4F0", 0.75)
    plan = [[(-0.05, -0.02), (0.05, -0.02), (0.05, 0.02), (-0.05, 0.02), (-0.05, -0.02)], [(-0.01, -0.02), (-0.01, 0.006)], [(0.02, 0.02), (0.02, -0.004), (0.05, -0.004)]]
    for s in (-0.14, 0.10, 0.27):
        px.lay(px.on(strokes(y - s, ((u + 0.0425) % 0.085) - 0.0425, plan, 0.0011)), "#EAF3FF", 0.75)
    edge = np.abs(((a + 1.1 + np.pi) % (2 * np.pi)) - np.pi) * 0.027
    px.lay(px.on(edge - 0.0045), "#F1F4F6", 0.8).groove(edge - 0.0045, 0.0018, 0.0010, 0.5)
    px.lay(px.on(np.minimum(np.abs(y + 0.19), np.abs(y - 0.33)) - 0.0040), "#FF8A1F", 0.55, 0, 0.0014)
    end = np.abs(n[:, 1]) > 0.8
    r = np.hypot(q[:, 0], q[:, 2])
    px.lay(end * 1.0, "#F1F4F6", 0.8)
    px.lay(end * (np.abs(((r / 0.0040 + a / (2 * np.pi)) % 1) - 0.5) < 0.22), "#2E5E94", 0.8).lay(end * px.on(r - 0.0075), "#0E1420", 0.9)


def paint_prop_laptop(px, c, at, screen=None, **_):
    q, n = local(px, at)
    s, up, nn = (np.asarray(v) for v in screen)
    px.base("#8F98A3", 0.32, 0.75).grit(0.02)
    t = q - s
    lid = (np.abs(t @ nn) < 0.006) & (t @ up > -0.112)
    u, v = q[:, 1], t @ up
    inner = lid & (n @ nn < -0.6)
    px.lay(inner * 1.0, "#0A0D12", 0.25, 0.0)
    r = np.maximum(np.abs(u) - 0.147, np.abs(v - 0.002) - 0.093)
    px.lay(px.on(r) * inner, "#0D2236", 0.18, 0.0)
    rng = np.random.default_rng(5)
    for i in range(15):
        x, z = -0.132 + 0.012 * rng.integers(0, 4), 0.078 - 0.0112 * i
        for k in range(rng.integers(2, 5)):
            w = rng.uniform(0.012, 0.045)
            px.lay(px.on(np.maximum(np.abs(-u - x - w / 2) - w / 2, np.abs(v - z) - 0.0022)) * inner, ("#46F0B4", "#FFD166", "#8AB6FF", "#F2F6FA")[rng.integers(0, 4)], 0.2)
            x += w + 0.007
    back = lid & (n @ nn > 0.6)
    face = np.minimum(np.minimum(np.maximum(np.abs(np.abs(u) - 0.014) - 0.005, np.abs(v - 0.012) - 0.007), np.maximum(np.abs(u) - 0.016, np.abs(v + 0.014) - 0.0030)), np.maximum(np.abs(np.abs(u) - 0.019) - 0.0030, np.abs(v + 0.009) - 0.0030))
    px.lay(px.on(np.abs(np.maximum(np.abs(u), np.abs(v)) - 0.034) - 0.0022) * back, "#46F0B4", 0.25, 0.0).lay(px.on(face) * back, "#46F0B4", 0.25, 0.0)
    px.lay(px.on(np.hypot(u - 0.095, v + 0.060) - 0.020) * back, "#FF8A1F", 0.4, 0.0).lay(px.on(np.maximum(np.abs(u + 0.100) - 0.026, np.abs(v - 0.060) - 0.012)) * back, "#F2F6FA", 0.5, 0.0)
    px.lay(px.on(text(-(u + 0.100), v - 0.060, "GIT", 0.013, 0.011, 0.4, 0.22)) * back, "#C8102E", 0.5, 0.0)
    top = (~lid) & (n[:, 0] < -0.7)
    kx, kz = ((u / 0.0195) % 1) - 0.5, ((q[:, 2] / 0.0185) % 1) - 0.5
    keys = np.maximum(np.maximum(np.abs(kx) * 0.0195 - 0.0078, np.abs(kz) * 0.0185 - 0.0074), np.maximum(np.abs(u) - 0.136, np.abs(q[:, 2] + 0.034) - 0.0555))
    px.lay(px.on(keys) * top, "#16191E", 0.55, 0.0, 0.0008)
    px.groove(np.where(top, np.maximum(np.abs(u) - 0.045, np.abs(q[:, 2] - 0.066) - 0.030), 1), 0.0016, 0.0004, 0.3)


def paint_prop_clipboard(px, c, at, **_):
    q, n = local(px, at)
    y, z = q[:, 1], q[:, 2]
    g = noise(px.p, 260, 3, 0.6, 3)
    px.base("#9A6A3C", 0.6)
    px.col *= (0.85 + 0.30 * g)[:, None]
    page = (q[:, 0] < 0.0170) & (z > -0.121)
    px.lay(page * 1.0, "#F6F7F4", 0.8)
    up = page & (n[:, 0] < -0.6)
    x, t = -y, z - 0.020
    px.lay(px.on(np.maximum(np.abs(x) - 0.088, np.abs(t + 0.112) - 0.008)) * up, "#F0716A", 0.7)
    for i in range(9):
        s = -0.088 + 0.024 * i
        px.lay(px.on(np.abs(np.maximum(np.abs(x + 0.078), np.abs(t - s)) - 0.0055) - 0.0009) * up, "#22303C", 0.7)
        px.lay(px.on(np.maximum(np.abs(x - 0.012) - 0.062 + 0.012 * (i % 3), np.abs(t - s) - 0.0014)) * up, "#7C8894", 0.7)
        if i < 5:
            px.lay(px.on(strokes(x + 0.078, t - s, [[(-0.004, 0.0), (-0.001, 0.004), (0.006, -0.006)]], 0.0012)) * up, "#0C8F7F", 0.7)
    metal = q[:, 0] < 0.0122
    px.lay((metal & (z < -0.116)) * 1.0, "#C6CBD0", 0.22, 1.0)


def paint_prop_case(px, c, at, **_):
    q, _n = local(px, at)
    paint_case(px, np.stack([q[:, 1], q[:, 0], q[:, 2] + 0.176], 1))


def paint_case(px, q):
    gold = "#D9AE48"
    px.base("#33201A", 0.36).vary(0.08, 20, 3)
    px.edges(lin("#8A5F48"), 0.5)
    x, z = 0.212 - np.abs(q[:, 0]), 0.150 - np.abs(q[:, 2])
    px.lay(px.on(np.minimum(x, z) + np.maximum(x, z) - 0.040) * (np.abs(q[:, 2]) < 0.152), gold, 0.28, 1.0, 0.0008)
    px.lay(px.on(np.abs(q[:, 1]) - 0.0038) * (np.maximum(np.abs(q[:, 0]) - 0.205, np.abs(q[:, 2]) - 0.143) > 0) * (np.abs(q[:, 2]) < 0.152), gold, 0.28, 1.0)
    px.lay((np.abs(np.abs(q[:, 0]) - 0.125) < 0.020) & (q[:, 2] > 0.1505), gold, 0.25, 1.0)
    px.lay((np.abs(q[:, 0]) < 0.060) & (q[:, 2] > 0.1535), "#1A100C", 0.5)
    out = np.abs(q[:, 1]) > 0.030
    px.lay(px.on(np.maximum(np.abs(q[:, 0]) - 0.030, np.abs(q[:, 2]) - 0.017)) * out, gold, 0.28, 1.0, 0.0010)
    px.lay(px.on(strokes(q[:, 0], q[:, 2], [[(-0.018, -0.008), (-0.006, 0.002), (0.004, -0.004), (0.018, 0.010)], [(0.010, 0.010), (0.018, 0.010), (0.018, 0.002)]], 0.0014)) * out, "#33201A", 0.4, 0.0, -0.0006)


def paint_prop_brush(px, c, at, **_):
    q, _n = local(px, at)
    y, a = q[:, 1], np.arctan2(q[:, 2], q[:, 0])
    px.base("#E8B23A", 0.25)
    px.lay((y < -0.115) * 1.0, "#21B8D6", 0.25).lay((y > 0.1285) * 1.0, "#D2D6DA", 0.22, 1.0)
    px.groove(np.where(y > 0.129, np.minimum(np.abs(y - 0.142), np.abs(y - 0.158)), 1), 0.0016, 0.0006, 0.5)
    hairs = y > 0.1712
    px.lay(hairs * 1.0, "#D6337C", 0.35)
    px.col[hairs] *= (0.72 + 0.5 * noise(np.stack([a * 6, y * 30, a * 0], 1), 1.0, 3, 0.6, 4))[hairs][:, None]
    drip = 0.186 + 0.006 * np.sin(a * 3 + 1)
    px.lay(px.on(np.where(hairs, y - drip, 1)), "#3A2A20", 0.8)


def paint_prop_book(px, c, at, **_):
    q, n = local(px, at)
    y, z = q[:, 1], q[:, 2]
    a = np.radians(13)
    h = (q[:, 0] - 0.0175) * np.cos(a) + np.abs(y) * np.sin(a)                     # depth below the cover
    cover = h > -0.0030
    px.base("#F0E8D2", 0.85)
    px.col *= (0.94 + 0.10 * np.sin(h * 2 * np.pi / 0.0021) * (n[:, 0] > -0.6))[:, None]
    up = (n[:, 0] < -0.6) & ~cover
    x = np.abs(y) - 0.078
    for i in range(16):
        s = -0.088 + 0.0115 * i
        px.lay(px.on(np.maximum(np.abs(x + 0.004 * (i % 4 == 3)) - 0.056 + 0.012 * (i % 5 == 4), np.abs(z - s) - 0.0013)) * up * 0.8, "#4A4338", 0.85)
    px.lay(px.on(np.maximum(np.abs(y - 0.078) - 0.040, np.abs(z + 0.045) - 0.030)) * up, "#B9A97F", 0.85).lay(px.on(np.maximum(np.abs(y - 0.078) - 0.036, np.abs(z + 0.045) - 0.026)) * up, "#7F9C86", 0.85)
    px.groove(np.where(up, y, 1), 0.0045, 0.0015, 0.6)
    px.lay(cover * 1.0, "#2F6B45", 0.5)
    px.lay(px.on(np.abs(np.maximum(np.abs(np.abs(y) - 0.080) - 0.066, np.abs(z) - 0.104)) - 0.0012) * cover, "#D9B45A", 0.3, 0.9)
    px.lay(px.on(np.maximum(np.abs(np.abs(y) - 0.080) - 0.034, np.abs(z + 0.035) - 0.012)) * cover, "#D9B45A", 0.3, 0.9)


def paint_prop_mug(px, c, at, **_):
    q, _n = local(px, at)
    a = np.arctan2(q[:, 2], q[:, 0])
    y = q[:, 1]
    px.base("#C2C7CC", 0.26, 1.0)
    px.col *= (1 + 0.05 * np.sin(y * 5200))[:, None]
    px.lay(y > 0.0765, "#FF7A14", 0.45, 0.0)
    px.lay(px.on(np.abs(y) - 0.030), "#2B2F36", 0.7, 0.0, 0.0010)
    px.lay(px.on(np.abs(y) - 0.0025) * (np.sin(a * 9) > -0.4), "#F6F3EA", 0.7, 0.0)


def paint_prop_cup(px, c, at, color="#C8102E", **_):
    q, _n = local(px, at)
    a, y = np.arctan2(q[:, 2], q[:, 0]), q[:, 1]
    px.base("#F5F3EC", 0.55)
    px.lay(px.on(np.abs(y + 0.004) - 0.024), "#B78A5B", 0.85, 0, 0.0012)
    px.h += 0.0004 * np.cos(a * 60) * (np.abs(y + 0.004) < 0.024)
    s = ((a / (2 * np.pi) * 3) % 1 - 0.5) * 0.078
    flake = strokes(s, y + 0.004, [[(-0.013 * np.cos(k), -0.013 * np.sin(k)), (0.013 * np.cos(k), 0.013 * np.sin(k))] for k in (0.0, np.pi / 3, 2 * np.pi / 3)], 0.0014)
    px.lay(px.on(flake), color, 0.7)
    px.lay(y > 0.0505, color, 0.4)
