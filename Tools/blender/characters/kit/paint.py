"""Painters. They see every texel of a part with its place on the body and fill in colour, roughness, metal and fine relief."""
import numpy as np

from .geo import smoothstep
from .native import cells, noise


def lin(h):
    """"#RRGGBB" or linear numbers to linear light."""
    if not isinstance(h, str):
        return np.asarray(h, np.float32)
    s = np.array([int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)], np.float32)
    return np.where(s <= 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4)


class Px:
    """Texels of one part. p, n: place and direction on the sculpted surface (blender axes). uv: metres on the flat pattern.
    at: attributes of the sculpted mesh. tex: size of a texel in metres. ao, curv: occlusion and bulge (metres, ridges positive)."""

    def __init__(self, p, n, uv, at, tex, ao, curv):
        self.p, self.n, self.uv, self.at, self.tex, self.ao, self.curv = p, n, uv, at, tex, ao, curv
        k = len(p)
        self.col, self.rough, self.metal, self.h, self.alpha = np.zeros((k, 3), np.float32), np.full(k, 0.6, np.float32), np.zeros(k, np.float32), np.zeros(k, np.float32), np.ones(k, np.float32)
        self.q = p * [1, 0, 0]
        self.q = np.abs(self.q) + p * [0, 1, 1]          # both sides folded onto the right one
        self.cavity = 1.0

    def base(self, color, rough=0.6, metal=0.0):
        self.col[:] = lin(color)
        self.rough[:], self.metal[:] = rough, metal
        return self

    def on(self, d):
        """Smooth-edged mask of the inside of a distance."""
        return np.clip(0.5 - np.asarray(d, np.float32) / (1.15 * self.tex), 0, 1)

    def lay(self, m, color=None, rough=None, metal=None, lift=0.0):
        """Covers the masked texels with another colour or finish. lift: thickness of the layer in metres."""
        m = np.asarray(m, np.float32)
        if color is not None:
            c = lin(color) if np.ndim(color) < 2 else color
            self.col += (c - self.col) * m[:, None]
        if rough is not None:
            self.rough += (rough - self.rough) * m
        if metal is not None:
            self.metal += (metal - self.metal) * m
        if lift:
            self.h += lift * m
        return self

    def tint(self, m, factor):
        self.col *= 1 + (np.asarray(factor, np.float32) - 1) * np.asarray(m, np.float32)[:, None]
        return self

    def groove(self, d, width=0.0025, depth=0.0008, dark=0.45, where=1.0):
        """Seam or panel gap at distance 0. d may be signed."""
        w = max(width, 1.6 * self.tex)
        m = np.exp(-(np.abs(d) / (w * 0.6)) ** 2) * where
        self.h -= depth * m
        self.col *= (1 - dark * m)[:, None]
        return self

    def stitches(self, d, along, pitch=0.0055, width=0.0011, color=None, lift=0.0004, where=1.0):
        """Dashed thread at distance 0, along gives the position on the line."""
        w = max(width, 0.9 * self.tex)
        x = np.abs((np.asarray(along) / pitch) % 1 - 0.5)
        m = np.clip(1.4 - np.abs(d) / w, 0, 1) * smoothstep(0.42, 0.30, x) * where
        if color is not None:
            self.lay(m, color)
        self.h += lift * m
        self.h -= lift * 0.7 * np.exp(-(np.abs(d) / (2.2 * w)) ** 2) * where
        return self

    def vary(self, amount=0.05, freq=9.0, seed=0, octaves=4):
        n = noise(self.p, freq, octaves, 0.5, seed)
        self.col *= (1 + amount * 2 * (n - n.mean()))[:, None]
        return self

    def weave(self, kind="twill", scale=0.0022, depth=0.00025, shade=0.10):
        """Fabric structure on the pattern coordinates."""
        s = max(scale, 2.6 * self.tex)
        u, v = self.uv.T * (2 * np.pi / s)
        k = {"plain": lambda: np.sin(u) * np.sin(v), "twill": lambda: np.sin(u + v), "rib": lambda: np.cos(u), "knit": lambda: np.cos(u) * 0.7 + 0.5 * np.sin(2 * v + 2.4 * np.abs(((u / np.pi) % 2) - 1)),
             "mesh": lambda: -np.clip(np.cos(u) * np.cos(v * 0.866) + np.cos(u / 2 + np.pi / 2) * 0, 0.45, 1) * 2 + 1.4, "waffle": lambda: np.maximum(np.cos(u), np.cos(v))}[kind]()
        self.h += depth * k
        self.col *= (1 + shade * k)[:, None]
        return self

    def grit(self, amount=0.03, seed=5):
        """Noise at the size of a texel, against the look of plastic."""
        n = noise(self.p, 0.45 / self.tex, 1, 0.5, seed)
        self.col *= (1 + amount * 2 * (n - n.mean()))[:, None]
        self.rough += amount * (n - n.mean())
        return self

    def edges(self, color=None, amount=0.5, size=0.0006, rough=None):
        """Worn ridges."""
        m = np.clip(self.curv / size - 0.25, 0, 1) * amount
        return self.lay(m, self.col * 1.6 + 0.02 if color is None else color, rough)

    def finish(self):
        c = np.clip(self.curv / 0.0012, -1, 1)
        self.col *= (1 + self.cavity * np.where(c > 0, 0.10 * c, 0.22 * c))[:, None]
        self.col *= (1 - 0.30 * self.cavity * (1 - self.ao))[:, None]
        self.col = np.clip(self.col, 0.0, 0.92).astype(np.float32)
        self.rough = np.clip(self.rough, 0.04, 1)


# ---------------------------------------------------------------- block letters and marks, all drawn by ourselves

_c = 0.24
GLYPH = {
    "N": [[(0, 0), (0, 2)], [(0, 2), (1, 0)], [(1, 0), (1, 2)]], "O": [[(_c, 0), (1 - _c, 0), (1, _c), (1, 2 - _c), (1 - _c, 2), (_c, 2), (0, 2 - _c), (0, _c), (_c, 0)]],
    "R": [[(0, 0), (0, 2)], [(0, 2), (1 - _c, 2), (1, 2 - _c), (1, 1 + _c), (1 - _c, 1), (0, 1)], [(0.5, 1), (1, 0)]], "T": [[(0, 2), (1, 2)], [(0.5, 2), (0.5, 0)]],
    "H": [[(0, 0), (0, 2)], [(1, 0), (1, 2)], [(0, 1), (1, 1)]], "E": [[(1, 0), (0, 0), (0, 2), (1, 2)], [(0, 1), (0.8, 1)]],
    "A": [[(0, 0), (0, 2 - _c), (_c, 2), (1 - _c, 2), (1, 2 - _c), (1, 0)], [(0, 0.85), (1, 0.85)]],
    "S": [[(1, 2 - _c), (1 - _c, 2), (_c, 2), (0, 2 - _c), (0, 1 + _c), (_c, 1), (1 - _c, 1), (1, 1 - _c), (1, _c), (1 - _c, 0), (_c, 0), (0, _c)]],
    "B": [[(0, 0), (0, 2), (1 - _c, 2), (1, 2 - _c), (1, 1 + _c), (1 - _c, 1), (1, 1 - _c), (1, _c), (1 - _c, 0), (0, 0)], [(0, 1), (1 - _c, 1)]],
    "L": [[(0, 2), (0, 0), (1, 0)]], "P": [[(0, 0), (0, 2), (1 - _c, 2), (1, 2 - _c), (1, 1.05 + _c), (1 - _c, 1.05), (0, 1.05)]], "C": [[(1, 2 - _c), (1 - _c, 2), (_c, 2), (0, 2 - _c), (0, _c), (_c, 0), (1 - _c, 0), (1, _c)]],
    "D": [[(0, 0), (0, 2), (1 - _c, 2), (1, 2 - _c), (1, _c), (1 - _c, 0), (0, 0)]], "I": [[(0.5, 0), (0.5, 2)]], "K": [[(0, 0), (0, 2)], [(0, 0.9), (1, 2)], [(0.35, 1.25), (1, 0)]], "Y": [[(0, 2), (0.5, 1), (1, 2)], [(0.5, 1), (0.5, 0)]],
    "U": [[(0, 2), (0, _c), (_c, 0), (1 - _c, 0), (1, _c), (1, 2)]], "G": [[(1, 2 - _c), (1 - _c, 2), (_c, 2), (0, 2 - _c), (0, _c), (_c, 0), (1 - _c, 0), (1, _c), (1, 0.95), (0.6, 0.95)]], "M": [[(0, 0), (0, 2), (0.5, 1), (1, 2), (1, 0)]],
    "W": [[(0, 2), (0.22, 0), (0.5, 1.2), (0.78, 0), (1, 2)]], "F": [[(0, 0), (0, 2), (1, 2)], [(0, 1), (0.8, 1)]], "V": [[(0, 2), (0.5, 0), (1, 2)]], "X": [[(0, 0), (1, 2)], [(0, 2), (1, 0)]],
    "0": [[(_c, 0), (1 - _c, 0), (1, _c), (1, 2 - _c), (1 - _c, 2), (_c, 2), (0, 2 - _c), (0, _c), (_c, 0)]], "1": [[(0.2, 1.7), (0.55, 2), (0.55, 0)], [(0.15, 0), (0.95, 0)]],
    "2": [[(0, 2 - _c), (_c, 2), (1 - _c, 2), (1, 2 - _c), (1, 1 + _c), (0, _c), (0, 0), (1, 0)]], "6": [[(1, 2 - _c), (1 - _c, 2), (_c, 2), (0, 2 - _c), (0, _c), (_c, 0), (1 - _c, 0), (1, _c), (1, 1 - _c), (1 - _c, 1), (0, 1)]],
    "7": [[(0, 2), (1, 2), (0.4, 0)]], "3": [[(0, 2 - _c), (_c, 2), (1 - _c, 2), (1, 2 - _c), (1, 1 + _c), (1 - _c, 1), (0.35, 1)], [(1 - _c, 1), (1, 1 - _c), (1, _c), (1 - _c, 0), (_c, 0), (0, _c)]],
    "5": [[(1, 2), (0, 2), (0, 1.05), (1 - _c, 1.05), (1, 1.05 - _c), (1, _c), (1 - _c, 0), (_c, 0), (0, _c)]], "4": [[(0.75, 0), (0.75, 2), (0, 0.65), (1, 0.65)]], "8": [[(_c, 0), (1 - _c, 0), (1, _c), (1, 1 - _c), (1 - _c, 1), (1, 1 + _c), (1, 2 - _c), (1 - _c, 2), (_c, 2), (0, 2 - _c), (0, 1 + _c), (_c, 1), (0, 1 - _c), (0, _c), (_c, 0)], [(_c, 1), (1 - _c, 1)]],
    "9": [[(0, _c), (_c, 0), (1 - _c, 0), (1, _c), (1, 2 - _c), (1 - _c, 2), (_c, 2), (0, 2 - _c), (0, 1 + _c), (_c, 1), (1, 1)]],
}


def strokes(x, y, lines, half, square=True):
    """Distance to lines of constant width with square, slightly bevelled ends."""
    out = np.full(len(x), 1e3, np.float32)
    for l in lines:
        for (ax, ay), (bx, by) in zip(l[:-1], l[1:]):
            dx, dy = bx - ax, by - ay
            t = np.clip(((x - ax) * dx + (y - ay) * dy) / (dx * dx + dy * dy), 0, 1)
            ex, ey = np.abs(x - ax - t * dx), np.abs(y - ay - t * dy)
            d = np.maximum(np.maximum(ex, ey), (ex + ey) * 0.76) if square and (abs(dx) < 1e-6 or abs(dy) < 1e-6) else np.hypot(ex, ey)
            out = np.minimum(out, d)
    return out - half


def text(u, v, s, height, width=None, gap=0.34, weight=0.20):
    """Signed distance in metres to a line of block letters centred at 0. height of the letters, width of one, both between the outer edges."""
    k = (height * (1 - weight * 0.5)) / 2
    half = height * weight / 2 if width is None else min(height * 0.5, width) * weight * 0.75
    k = (height - 2 * half) / 2
    w = (width if width is not None else height * 0.58) - 2 * half
    pitch = w + 2 * half + gap * (w + 2 * half) * 0.6
    out = np.full(len(u), 1e3, np.float32)
    x0 = -pitch * (len(s) - 1) / 2 - w / 2
    for i, ch in enumerate(s):
        if ch == " ":
            continue
        a = x0 + i * pitch
        m = np.nonzero((np.abs(u - a - w / 2) < pitch) & (np.abs(v) < height))[0]
        if len(m):
            lines = [[(px * w, py * k) for px, py in l] for l in GLYPH[ch]]
            out[m] = np.minimum(out[m], strokes(u[m] - a, v[m] + k, lines, half))
    return out


def snowflake(u, v, r, thick=0.10):
    """Six-armed snow crystal of radius r."""
    a, l = np.arctan2(v, u) + np.pi / 6, np.hypot(u, v)
    a = np.abs((a + np.pi / 6) % (np.pi / 3) - np.pi / 6)
    x, y = l * np.cos(a) / r, l * np.sin(a) / r
    return strokes(x, y, [[(0, 0), (0.92, 0)], [(0.50, 0), (0.70, 0.22)], [(0.74, 0), (0.87, 0.15)], [(0.24, 0), (0.30, 0.10)]], thick * 0.55, False) * r


def shield(u, v, w, h):
    """Badge with a flat top and a pointed foot."""
    x, y = np.abs(u) / w * 2, v / h * 2
    return np.maximum(np.maximum(y - 1 + 0.10 * (1 - np.cos(x * np.pi)) * 0.5, x - 1), np.hypot(x + 0.62, y - 0.42) * 0.735 - 1.19) * min(w, h) / 2


# ---------------------------------------------------------------- people

def plain(px, c, color="#808080", rough=0.6, metal=0.0, grit=0.0):
    px.base(color, rough, metal)
    if grit:
        px.grit(grit)


def skin(px, c, tone="#E8B998", brows="#5A3D26", brow=1.0, stubble=0.0, stubble_tone=None, lips=None, freckles=0.0, age=0.0, hair=None, hairline=None, blush=1.0, brow_lift=0.0, shaved=0.0, shaved_tone="#5E5A58"):
    """Face, neck and hands. hair: colour of the scalp above the hairline (height at the forehead, metres above the brow point). shaved: shadow of closely cut hair at the sides and the back
    of a bald head."""
    q, s, f = px.q, c.scale, c.face
    base = lin(tone)
    dark = float(np.clip((0.30 - base.mean()) / 0.25, 0, 1))
    px.base(base, 0.50)
    n1, n2 = noise(px.p, 14, 4, 0.5, 3), noise(px.p, 60, 3, 0.5, 4)
    px.col *= (1 + 0.10 * (n1 - n1.mean()) + 0.08 * (n2 - n2.mean()))[:, None]
    eye = c.marks["eye_r"]
    spot = lambda p, r: np.exp(-((((q - p) / (np.asarray(r) * s)) ** 2).sum(1)))
    red = np.array([1.06, 0.80, 0.76]) if dark < 0.5 else np.array([1.08, 0.86, 0.80])
    cheek = spot(eye + np.array([0.012, 0.004, -0.036]) * s, (0.022, 0.040, 0.016))
    nose = spot(f["nose_tip"], (0.016, 0.018, 0.012))
    ear = smoothstep(0.045, 0.028, np.linalg.norm(q - c.marks["ear_r"], axis=1)) * smoothstep(0.066, 0.078, q[:, 0])
    px.tint(np.clip(blush * (0.75 * cheek + 0.8 * nose + 0.8 * ear), 0, 1.2), red)
    px.tint(spot(f["chin"], (0.02, 0.03, 0.012)) * 0.5 * blush, red)
    px.tint(spot(eye + np.array([-0.002, 0.012, -0.013]) * s, (0.016, 0.02, 0.0055)) * (0.55 + 0.4 * age), np.array([0.86, 0.76, 0.80]))
    px.tint(spot(eye + np.array([0.0, 0.010, 0.0095]) * s, (0.017, 0.02, 0.0045)) * 0.7, np.array([0.84, 0.70, 0.68]))
    px.tint(smoothstep(0.012, 0.004, np.abs(np.linalg.norm(q - eye, axis=1) - c.marks["eye_radius"] * 1.04)) * spot(eye, (0.022, 0.03, 0.010)) * 0.45, np.array([0.62, 0.45, 0.42]))
    px.rough -= 0.07 * spot(f["nose_tip"], (0.012, 0.02, 0.03)) + 0.05 * spot(f["glabella"], (0.03, 0.02, 0.02))
    # Hands: knuckles, palms and nails.
    if "nail" in px.at:
        kn = np.zeros(len(q))
        for a in ("index", "middle", "ring", "pinky", "thumb"):
            for k in "12":
                kn = np.maximum(kn, np.exp(-(np.linalg.norm(q - c.j[f"{a}{k}_r"], axis=1) / 0.013) ** 2))
        px.tint(kn * 0.55 * blush, red)
        nl = smoothstep(0.55, 0.9, px.at["nail"])
        px.lay(nl * 0.8, base * [1.02, 0.88, 0.84] + 0.03, 0.30)
        px.h += 0.0002 * nl
    if "lips" in px.at:
        l = smoothstep(0.30, 0.75, px.at["lips"]) * (q[:, 1] > f["lip_up"][1] - 0.035)
        px.lay(l * 0.75, base * ([0.86, 0.50, 0.50] if dark < 0.5 else [1.0, 0.66, 0.64]) if lips is None else lips, 0.36)
    # Beard shadow.
    if stubble:
        jaw = smoothstep(0.012, -0.012, q[:, 2] - np.interp(q[:, 0], np.array([0, 0.02, 0.045, 0.075]) * s, [f["nose_base"][2] + 0.002, f["nose_base"][2] - 0.004, f["lip_top"][2] - 0.012, eye[2] - 0.045 * s]))
        jaw *= smoothstep(f["throat"][2] - 0.045, f["throat"][2] - 0.01, q[:, 2]) * smoothstep(c.marks["ear_r"][1] - 0.01, c.marks["ear_r"][1] + 0.012, q[:, 1])
        if "lips" in px.at:
            jaw *= 1 - smoothstep(0.2, 0.6, px.at["lips"])
        n3 = noise(px.p, 0.35 / max(px.tex, 0.0004), 2, 0.6, 9)
        px.lay(np.clip(jaw * stubble * (0.55 + 1.2 * (n3 - n3.mean())), 0, 0.9), lin(stubble_tone or brows) * 0.8 + base * 0.12, 0.62)
    if freckles:
        d, _, r = cells(px.p, 210, 2)
        m = smoothstep(0.34, 0.16, d) * (r > 0.45) * np.clip(1.6 * cheek + nose + 0.25 * spot(f["forehead"], (0.05, 0.04, 0.03)) + 0.12, 0, 1)
        px.lay(m * freckles, base * [0.72, 0.52, 0.42])
    # Brows: short hairs that fan from upright at the nose to flat at the temple.
    g = f["glabella"][2]
    e = (eye[2] - f["crease"][2]) * 0
    top = eye[2] + (0.0165 + brow_lift) * s
    pts = np.array([[0.0125 * s, top - 0.003 * s], [eye[0] - 0.006 * s, top + 0.0022 * s], [eye[0] + 0.009 * s, top + 0.0052 * s], [eye[0] + 0.0255 * s, top - 0.0008 * s]])
    x, z = q[:, 0], q[:, 2]
    u = np.clip((x - pts[0, 0]) / (pts[-1, 0] - pts[0, 0]), 0, 1)
    line = np.interp(x, pts[:, 0], pts[:, 1])
    half = brow * s * np.interp(u, [0, 0.25, 0.65, 1], [0.0034, 0.0040, 0.0032, 0.0010])
    lean = np.interp(u, [0, 0.3, 1], [0.35, 1.0, 3.2])
    hairs = noise(np.stack([(x - (z - line) * lean) * 900, (z - line) * 90, x * 0], 1), 1.0, 2, 0.5, 6)
    d = np.abs(z - line) / half + np.maximum(np.maximum(pts[0, 0] - x, x - pts[-1, 0]), 0) / (0.003 * s)
    m = smoothstep(1.35, 0.55, d + 1.1 * (0.5 - hairs)) * (q[:, 1] > eye[1] - 0.02)
    px.lay(m * 0.92, brows, 0.6)
    px.h += 0.00025 * m
    if hair is not None:
        if hairline is not None:
            y0, y1 = f["forehead"][1], c.marks["ear_r"][1]
            hl = np.interp(q[:, 1], [y1 - 0.09, y1 - 0.012, y1 + 0.012, y1 + 0.022, y1 + 0.05, y0], [c.marks["ear_r"][2] - 0.045, c.marks["ear_r"][2] - 0.03, c.marks["ear_r"][2] - 0.01, eye[2] + 0.025, g + hairline * 0.8, g + hairline])
            n4 = noise(px.p, 130, 2, 0.6, 8)
            m = smoothstep(-0.006, 0.006, q[:, 2] - hl + 0.012 * (n4 - n4.mean())) * (1 - ear)
            px.lay(m, lin(hair) * (0.8 + 0.8 * noise(px.p * [1, 1, 0.3], 320, 2, 0.5, 2))[:, None], 0.55)
    if age:
        w = noise(px.p * [0.5, 0.5, 2.6], 60, 3, 0.55, 12)
        px.h += -0.0005 * age * np.clip(np.abs(w - w.mean()) * -6 + 0.5, 0, 1) * (spot(f["forehead"], (0.05, 0.05, 0.02)) + spot(eye + np.array([0.03, 0, 0]), (0.012, 0.03, 0.02)))
        n5 = noise(px.p, 45, 3, 0.5, 15)
        px.tint(np.clip((n5 - n5.mean()) * 3 - 0.35, 0, 1) * age * 0.5, np.array([0.86, 0.74, 0.66]))
    if shaved:
        e = c.marks["ear_r"]
        back = smoothstep(e[1] + 0.012, e[1] - 0.010, q[:, 1])
        n6, n7 = noise(px.p, 0.35 / max(px.tex, 0.0004), 2, 0.6, 9), noise(px.p, 30, 3, 0.5, 31)
        z = q[:, 2] - e[2] + 0.012 * (n7 - n7.mean())
        m = back * smoothstep(-0.052, -0.030, z) * smoothstep(0.052, 0.012, z) * (1 - ear)
        px.lay(np.clip(m * shaved * (0.75 + 1.3 * (n6 - n6.mean())), 0, 0.8), lin(shaved_tone) * 0.7 + base * 0.25, 0.60)
        px.tint(back * np.clip((n7 - n7.mean()) * 2.2 + 0.45, 0, 1) * smoothstep(-0.10, 0.02, z), np.array([0.90, 0.84, 0.82]))
        px.rough -= 0.10 * smoothstep(0.045, 0.085, q[:, 2] - e[2])
        for k, (up, d) in enumerate(((-0.060, 0.0007), (-0.083, 0.0006))):      # folds of the nape
            l = q[:, 2] - e[2] - up - 0.16 * q[:, 0] + 0.0015 * np.sin(px.p[:, 0] * 70 + 2 * k)
            px.groove(np.where(q[:, 1] < e[1] - 0.012, l, 1), 0.0075, d, 0.07, smoothstep(0.062, 0.030, q[:, 0]))
    pores = noise(px.p, 0.3 / max(px.tex, 0.0004), 2, 0.6, 21)
    px.h += 0.00009 * (pores - pores.mean())
    px.cavity = 0.8


def eye(px, c, iris=(0.10, 0.045, 0.02), center=(0, 0, 0), radius=0.012, size=1.0, white=(0.62, 0.58, 0.55), pupil=0.20):
    d = (px.p - np.asarray(center)) / radius
    d /= np.linalg.norm(d, axis=1)[:, None]
    ang, phi = np.arccos(np.clip(d[:, 1], -1, 1)), np.arctan2(d[:, 2], d[:, 0])
    R, P = 0.50 * size, pupil * size
    px.base(white, 0.16)
    v = noise(np.stack([np.cos(phi) * 3, np.sin(phi) * 3, ang * 2.5], 1), 2.0, 4, 0.6, 4)
    px.tint(smoothstep(0.5, 1.2, ang), np.array([0.92, 0.74, 0.70]))
    px.tint(smoothstep(0.06, 0.015, np.abs(v - v.mean())) * smoothstep(0.7, 1.2, ang) * 0.5, np.array([1.0, 0.45, 0.42]))
    f = noise(np.stack([np.cos(phi) * 9, np.sin(phi) * 9, ang * 3], 1), 1.6, 3, 0.6, 7)
    k = np.clip((ang - P) / (R - P), 0, 1)
    col = lin(iris)[None] * (0.55 + 1.5 * f[:, None]) * (1.35 - 0.55 * k[:, None]) * (1.0 + 0.5 * np.clip(-d[:, 2:3] * 3, 0, 1))
    px.lay(smoothstep(R + 0.035, R - 0.02, ang), col, 0.06)
    px.tint(np.exp(-((ang - R) / 0.055) ** 2) * 0.85, np.array([0.22, 0.20, 0.20]))
    px.lay(smoothstep(P + 0.03, P - 0.02, ang), (0.004, 0.004, 0.004), 0.05)
    px.ao *= 1 - 0.7 * smoothstep(P + 0.10, P - 0.02, ang)          # the pupil mirrors little of the sky
    spot = np.hypot(d[:, 0] + 0.17, d[:, 2] - 0.21)
    px.lay(smoothstep(0.085, 0.045, spot) * 0.9, (0.9, 0.92, 0.95), 0.05)
    px.lay(smoothstep(0.05, 0.02, np.hypot(d[:, 0] - 0.17, d[:, 2] + 0.20)) * 0.25, (0.8, 0.85, 0.9))
    px.cavity = 0.6


def mouth(px, c, teeth="#E9E2D2", gum="#7A3A38"):
    front = px.p[:, 1] > c.face["lip_up"][1] - 0.030
    px.base(gum, 0.35)
    px.lay(front * 1.0, teeth, 0.25)
    x = np.abs((px.p[:, 0] / 0.0078 + 0.5) % 1 - 0.5)
    px.groove((0.5 - x) * 0.0078 * front + (~front) * 1, 0.0008, 0.0004, 0.6)
    px.tint(1 - smoothstep(0.0, 0.5, px.ao), np.array([0.25, 0.18, 0.18]))


def hair(px, c, color="#2A2A2E", light=None, streak=None, freq=700, rough=0.42):
    """Locks: strands run along v of the pattern."""
    px.base(color, rough)
    u, v = px.uv.T
    a = noise(np.stack([u * freq, v * 9, u * 0], 1), 1.0, 3, 0.6, 3)
    b = noise(np.stack([u * freq * 0.28, v * 5, u * 0], 1), 1.0, 2, 0.5, 5)
    k = (a - a.mean()) * 1.1 + (b - b.mean()) * 1.3
    base = lin(color)
    top = lin(light) if light is not None else base * 1.9 + 0.012
    px.col = (base * (1 + 0.9 * np.clip(k, -0.9, 0))[:, None] + (top - base) * np.clip(k * 1.6, 0, 1)[:, None]).astype(np.float32)
    px.h += 0.0006 * k
    if streak is not None:
        m, tone = streak(px)
        px.col += ((lin(tone) * (0.75 + 1.1 * (0.5 + k))[:, None]) - px.col) * np.clip(m, 0, 1)[:, None]


def lic(p, t, freq, length, seed=0, n=7, octaves=1):
    """Noise drawn out along a direction field, about -1 to 1: strands and clumps of fur or hair."""
    out, t = np.zeros(len(p), np.float32), t * (length[:, None] if np.ndim(length) else length)
    for s in np.linspace(-0.5, 0.5, n):
        out += (1.15 - abs(s)) * noise(p + t * s, freq, octaves, 0.5, seed)
    out -= out.mean()
    return np.clip(out / max(2.0 * out.std(), 1e-9), -1.2, 1.2)


def fur(px, c, tone, tips=1.55, clump=70.0, size=1.0, rough=0.78):
    """tone: function of the texels that gives the colour of the coat. at["flow"]: direction in which the hair lies."""
    t = px.at["flow"] - px.n * (px.at["flow"] * px.n).sum(1, keepdims=True)
    t /= np.maximum(np.linalg.norm(t, axis=1), 1e-6)[:, None]
    big = lic(px.p, t, clump, 0.050 * size, 3, 9)
    mid = lic(px.p, t, clump * 3.4, 0.028 * size, 5, 9)
    fine = lic(px.p, t, 0.42 / px.tex, 9 * px.tex, 7, 7)
    k = 0.42 * big + 0.36 * mid + 0.34 * fine
    base = tone(px, t, k)
    px.col = (base * (1 + np.where(k > 0, (tips - 1) * k, 0.62 * k))[:, None]).astype(np.float32)
    px.rough[:] = rough - 0.08 * k
    px.h += (0.00085 * big + 0.00026 * mid + 0.00007 * fine) * size
    px.cavity = 1.2


def tufts(px, c, tones=("#3A4048", "#98A1A9", "#F3EFE6", "#6B727A")):
    """Sheet of fur tufts with alpha: four columns, one colour each. x across all columns 0..1, y from root 0 to tip 1.
    A tuft is made of pointed locks in two layers; the hairs of a lock run together at its tip."""
    x, y = px.uv.T
    k = np.clip((x * len(tones)).astype(int), 0, len(tones) - 1)
    u = x * len(tones) - k
    rng = np.random.default_rng(5)
    px.alpha[:] = 0
    px.rough[:] = 0.80
    shade, top = np.full(len(x), 0.8, np.float32), np.full(len(x), -1e9, np.float32)
    for col in range(len(tones)):
        m = np.nonzero(k == col)[0]
        for layer, (count, long, wide, light) in enumerate(((6, 1.00, 0.150, 0.80), (5, 0.84, 0.165, 1.0), (4, 0.62, 0.17, 1.12))):
            for i in range(count):
                x0 = 0.5 + ((i + 0.5) / count - 0.5) * 0.72 + rng.normal() * 0.02
                x1 = np.clip(x0 + (x0 - 0.5) * 0.30 + rng.normal() * 0.05, 0.08, 0.92)
                l = long * (1 - 0.75 * abs(x0 - 0.5) ** 1.5) * (0.88 + 0.12 * rng.random())
                w, bend = wide * (0.85 + 0.3 * rng.random()), rng.normal() * 0.09
                t = y[m] / l
                e = (u[m] - (x0 - (x0 - 0.5) * 0.62 * (1 - smoothstep(0, 0.42, t)) + (x1 - x0) * t + bend * t * (1 - t))) / (w * np.clip(1 - np.clip(t, 0, 1) ** 1.9, 0, 1) * (0.35 + 0.65 * np.sqrt(np.clip(t / 0.16, 0, 1))) + 1e-4)
                hairs = noise(np.stack([e * 4.6 + 9 * i + 31 * col, t * 1.1, np.full(len(m), layer * 7.0)], 1), 1.0, 3, 0.7, 21 + layer)
                q = (np.abs(e) < 1 - 0.45 * np.clip(t - 0.3, 0, 1) * (hairs < np.median(hairs))) & (t < 1) & (layer + 0.3 * (1 - np.abs(e)) > top[m])
                j = m[q]
                top[j] = layer + 0.3 * (1 - np.abs(e[q]))
                px.alpha[j] = 1
                shade[j] = light * (0.92 + 0.16 * t[q]) * (0.70 + 0.32 * np.sqrt(np.clip(1 - e[q] ** 2, 0, 1))) * (1 + 1.5 * (hairs[q] - hairs.mean()))
                px.h[j] = 0.0010 * layer + 0.0016 * np.sqrt(np.clip(1 - e[q] ** 2, 0, 1)) + 0.0010 * hairs[q]
    base = np.stack([lin(t) for t in tones])[k]
    px.col = (base * np.clip(shade, 0.30, 1.35)[:, None]).astype(np.float32)
    px.cavity = 0


# ---------------------------------------------------------------- hair and clothes (for kit/hair.py and kit/wear.py)

def locks(px, c, color="#2A2A2E", light=None, streak=None, streak_at=None, rough=0.46, curl=None, twist=False, contrast=1.0, freq=48.0, grey=0.0):
    """Combed hair: strands follow at["flow"], or the pattern of tubes. light: colour of the tips, streak: a second colour where streak_at = (x0, x1[, y0]) (right is +x),
    curl: tight curls per metre, twist: rope pattern of dreadlocks, grey: share of silver strands."""
    if "flow" in px.at:
        t = px.at["flow"] - px.n * (px.at["flow"] * px.n).sum(1, keepdims=True)
        t /= np.maximum(np.linalg.norm(t, axis=1), 1e-6)[:, None]
        big, mid, fine = lic(px.p, t, freq, 0.05, 3, 9), lic(px.p, t, freq * 3.4, 0.035, 5, 9), lic(px.p, t, 0.42 / px.tex, 14 * px.tex, 7, 7)
        silver = lic(px.p, t, 0.24 / px.tex, 44 * px.tex, 17, 21) if grey else 0
    else:
        u, v = px.uv.T
        q = lambda f, l, s: (lambda a: np.clip((a - a.mean()) / max(2 * a.std(), 1e-6), -1.2, 1.2))(noise(np.stack([u * f, v * l, u * 0], 1), 1.0, 2, 0.6, s))
        big, mid, fine, silver = q(freq * 2, 6, 3), q(freq * 6, 9, 5), q(0.4 / px.tex, 16, 7), q(0.3 / px.tex, 8, 17)
    k = (0.36 * big + 0.42 * mid + 0.40 * fine) * contrast
    a = lin(color)
    b = lin(light) if light is not None else a * 1.9 + 0.012
    if streak is not None:
        m = np.ones(len(k)) if streak_at is None else smoothstep(streak_at[0] - 0.004, streak_at[0] + 0.004, px.p[:, 0] + 0.002 * k) * smoothstep(streak_at[1] + 0.004, streak_at[1] - 0.004, px.p[:, 0] + 0.002 * k)
        if streak_at is not None and len(streak_at) > 2:                     # only in front of a place
            m = m * smoothstep(streak_at[2] - 0.03, streak_at[2] + 0.01, px.p[:, 1] + 0.010 * k)
        a, b = a + (lin(streak) * 0.7 - a) * m[:, None], b + (lin(streak) * 1.2 - b) * m[:, None]
    px.base("#000000", rough)
    px.col = (a * (1 + 0.85 * np.clip(k, -0.95, 0))[:, None] + (b - a) * np.clip(k * 1.25, 0, 1.1)[:, None]).astype(np.float32)
    px.h += 0.00065 * big + 0.00034 * mid + 0.00009 * fine
    if grey:
        px.lay(smoothstep(0.80 - 1.2 * grey, 1.30 - 1.2 * grey, silver) * min(1.0, 0.45 + grey), "#A9ACB2", rough)
    if curl:
        d, g, r = cells(px.p, curl, 3)
        px.h += 0.0016 * (0.5 - np.clip(d, 0, 1))
        s = np.sin(d * 16 + r * 6)
        px.h += 0.0003 * s
        px.col = (a * (0.45 + 0.35 * r)[:, None] + (b - a) * (np.clip(0.75 - d, 0, 1) * (0.7 + 0.3 * s))[:, None]).astype(np.float32)
    if twist:
        u, v = px.uv.T
        s = np.cos(v * 2 * np.pi / 0.0115 + u * 2 * np.pi / 0.038)
        px.h += 0.0008 * s
        px.col *= (1 + 0.28 * s)[:, None]
    px.rough = np.clip(rough - 0.10 * k, 0.2, 0.9).astype(np.float32)
    px.cavity = 1.4


def cloth(px, c, color="#808080", rough=0.80, weave="plain", scale=0.0024, depth=0.0002, shade=0.08, vary=0.05, grit=0.03, edge=None, seed=8, **_):
    """Any fabric. weave: plain, twill, rib, knit, mesh, waffle or None."""
    px.base(color, rough)
    if weave:
        px.weave(weave, scale, depth, shade)
    px.vary(vary, 8, seed)
    if edge:
        px.edges(None, edge)
    px.grit(grit)


def wood(px, c, color="#6E3B1C", grain=(0, 0, 1), middle=(0, 0, 0), bands=(), metal="#C9A24B", rough=0.34, **_):
    """Polished wood. grain: direction of the fibres, middle: a point on the axis, bands: places along it with rings of metal."""
    q = px.p - np.asarray(middle)
    a = np.asarray(grain)
    s = q @ a
    r = q - np.outer(s, a)
    g = noise(np.concatenate([r * 90, (s * 7)[:, None]], 1)[:, [0, 2, 3]], 1.0, 4, 0.55, 3)
    f = noise(np.concatenate([r * 420, (s * 16)[:, None]], 1)[:, [0, 2, 3]], 1.0, 2, 0.5, 5)
    px.base(color, rough)
    px.col *= (0.72 + 1.0 * (g - g.mean() + 0.5) * 0.7 + 0.35 * (f - f.mean()))[:, None]
    px.h -= 0.0002 * (f - f.mean())
    for b in bands:
        px.lay(px.on(np.abs(s - b) - 0.0055), metal, 0.25, 1.0, 0.0008)
    px.edges(lin("#B4713C"), 0.5)


def leather(px, c, color="#3A2A20", rough=0.45, grain=0.00016, edge=0.5, vary=0.10, **_):
    px.base(color, rough).vary(vary, 14, 3).vary(vary * 0.6, 60, 4)
    d, g, _r = cells(px.p, 420, 6)
    px.h -= grain * smoothstep(0.18, 0.0, g)
    px.edges(None, edge)
    px.grit(0.03)


def pinstripe(px, u, color, pitch=0.014, width=0.0011, amount=0.4, where=1.0):
    """Fine lines across u (metres)."""
    d = np.abs((np.asarray(u) / pitch + 0.5) % 1 - 0.5) * pitch
    m = np.exp(-(d / max(width, 0.9 * px.tex)) ** 2) * amount * where
    return px.lay(m, color)


def suit(px, c, color="#1C2541", stripe=None, vents=(0.112, 0.20), rough=0.78, weave="twill", scale=0.0018, shade=0.06, amount=0.4, **o):
    """A jacket made by wear.suit: armholes, the seams of the back that run into the vents, and a faint stripe."""
    o["cut"] = {**(o.get("cut") or {}), "neck": None}                       # its edge lies under the collar
    top(px, c, color, rough, weave, scale, 0.00012, shade, 0.07, 0.02, seams=False, **o)
    x, y, z = px.p.T
    q, sh = px.q, c.j["upperarm_r"]
    u, hem = q[:, 0], (o.get("cut") or {}).get("hem") or 0.8
    hole = sh[0] + 0.006 + 0.026 * smoothstep(sh[2] - 0.03, sh[2] + 0.05, z)
    body = u < hole
    if stripe is not None:
        a = np.arctan2(x, y - 0.015)
        px_u = np.where(body, a * 76 * 0.014 / (2 * np.pi), 0)
        e, w = (c.j["forearm_r"], c.j["hand_r"])
        ax = np.where((c.arm(q) < 1)[:, None], (e - sh) / np.linalg.norm(e - sh), (w - e) / np.linalg.norm(w - e))
        d = q - e
        r = d - (d * ax).sum(1)[:, None] * ax
        s1 = np.cross(ax, [0, 1.0, 0])
        s1 /= np.linalg.norm(s1, axis=1)[:, None]
        b = np.arctan2((r * s1).sum(1), (r * np.cross(s1, ax)).sum(1))
        pinstripe(px, np.where(body, px_u, b * 25 * 0.014 / (2 * np.pi)), stripe, amount=amount)
    front, behind = px.n[:, 1] > 0.1, px.n[:, 1] < -0.1
    px.groove(np.where(z > sh[2] - 0.135, u - hole, 1), 0.0030, 0.0011, 0.5)
    px.groove(np.where((px.n[:, 2] > 0.4) & body & (u > 0.085), q[:, 1] - sh[1] + 0.012, 1), 0.0026, 0.0007, 0.35)
    if vents:
        up = hem + vents[1]
        side = vents[0] + (hole - 0.012 - vents[0]) * smoothstep(up - 0.01, sh[2] - 0.06, z) ** 1.5
        px.groove(np.where(behind & body & (z < sh[2] - 0.045), u - side, 1), 0.0030, 0.0010, 0.55)
        px.stitches(np.where(behind & (z < up), np.abs(u - vents[0]) - 0.0125, 1), z, 0.004)
        px.groove(np.where(behind & (np.abs(u - vents[0]) < 0.012), z - up, 1), 0.0024, 0.0008, 0.4)
    px.groove(np.where(behind & body, x, 1), 0.0032, 0.0011, 0.55)
    px.edges(None, 0.45)
    return px


def seams_top(px, c, stitch=None, dark=0.35, arms=True):
    """Seams of a top: armholes, shoulders and sides."""
    q, n, sh = px.q, px.n, c.j["upperarm_r"]
    d = (c.j["forearm_r"] - sh) / np.linalg.norm(c.j["forearm_r"] - sh)
    arm = q[:, 0] > sh[0] + 0.05
    lines = [((q[:, 1] - sh[1] + 0.004), (np.abs(n[:, 0]) > 0.6) & (q[:, 2] < sh[2] - 0.13) & ~arm)]
    if arms:
        lines += [((q - sh) @ d - 0.004, (q[:, 2] > sh[2] - 0.14) & (q[:, 0] > sh[0] - 0.07)), (q[:, 1] - sh[1] - 0.004, (n[:, 2] > 0.5) & (q[:, 0] < sh[0]) & (q[:, 0] > 0.07))]
    for s, w in lines:
        px.groove(np.where(w, s, 1), 0.0022, 0.0007, dark)
        if stitch is not None:
            px.stitches(np.where(w, np.abs(s) - 0.0045, 1), q[:, 2] + q[:, 1], color=stitch)
    return px


def ribs(px, m, u, pitch=0.0055, depth=0.0006, shade=0.22):
    """Knitted ribs across u within a mask: cuffs, waistbands, collars."""
    k = np.cos(np.asarray(u) * 2 * np.pi / max(pitch, 3.2 * px.tex))
    m = np.asarray(m, np.float32)
    px.h += depth * k * m
    px.col *= (1 + shade * k * m)[:, None]
    return px


def top(px, c, color="#808080", rough=0.80, weave="plain", scale=0.0024, depth=0.0002, shade=0.08, vary=0.05, grit=0.03, seams=True, stitch=None, band=0.0, cuff=0.0, band_color=None, collar=0.0, zip=None, inner=None, cut=None, **_):
    """A garment made by wear.top. band, cuff, collar: width of knitted edges at hem, sleeves and neck, otherwise the edges get a stitched seam. zip: colour of a zip in front.
    inner: colour of the lining. cut: places of hem, sleeve end and neck, comes with the part."""
    cloth(px, c, color, rough, weave, scale, depth, shade, vary, 0)
    q, k = px.q, cut or {}
    if inner is not None and "in" in px.at:
        px.lay(px.at["in"] > 0.5, inner)
    if seams:
        seams_top(px, c, stitch, arms=k.get("arm") is not None)
    a = np.arctan2(px.p[:, 1], px.p[:, 0])
    if k.get("hem") is not None:
        h = q[:, 2] - k["hem"]
        w = q[:, 0] < c.j["upperarm_r"][0] + 0.06
        if band:
            m = px.on(h - band) * w
            px.lay(m, band_color) if band_color is not None else None
            ribs(px, m, a * 0.17)
            px.groove(np.where(w, h - band, 1), 0.003, 0.0010, 0.4)
        else:
            px.groove(np.where(w, h - 0.020, 1), 0.0018, 0.0004, 0.22)
            px.stitches(np.where(w, h - 0.0175, 1), a * 0.17, color=stitch)
    if k.get("arm") is not None:
        t = c.arm(q)
        l = np.linalg.norm(c.j["hand_r"] - c.j["forearm_r"]) if k["arm"] > 1 else np.linalg.norm(c.j["forearm_r"] - c.j["upperarm_r"])
        s = np.where(q[:, 0] > c.j["upperarm_r"][0] + 0.05, (k["arm"] - t) * l, 1)
        e, f = (c.j["forearm_r"], c.j["hand_r"]) if k["arm"] > 1 else (c.j["upperarm_r"], c.j["forearm_r"])
        ax = (f - e) / np.linalg.norm(f - e)
        u = np.cross(ax, [0, 1.0, 0])
        b = np.arctan2((q - e) @ u / np.linalg.norm(u), q[:, 1] - e[1] - ((q - e) @ ax) * ax[1])
        if cuff:
            m = px.on(s - cuff)
            px.lay(m, band_color) if band_color is not None else None
            ribs(px, m, b * 0.045)
            px.groove(s - cuff, 0.003, 0.0010, 0.4)
        else:
            px.groove(s - 0.020, 0.0018, 0.0004, 0.22)
            px.stitches(s - 0.0175, b * 0.045, color=stitch)
    if k.get("neck"):
        nk = {"rx": 0.074, "ry": 0.070, "y0": 0.004, "base": 1.44, "slope": 0.35, "flare": 0.9, **k["neck"]}
        nk["y0"] = nk["y0"] + nk.get("lean", 0.0) * (q[:, 2] - nk["base"])
        r = (np.hypot(q[:, 0] / nk["rx"], (q[:, 1] - nk["y0"]) / nk["ry"]) - 1) * min(nk["rx"], nk["ry"]) - np.maximum(q[:, 2] + nk["slope"] * (q[:, 1] - nk["y0"]) - nk["base"], 0) * nk["flare"]
        w = max(collar, 0.012)
        if collar:
            m = px.on(r - collar)
            px.lay(m, band_color) if band_color is not None else None
            ribs(px, m, a * 0.085)
        px.groove(r - w, 0.0022, 0.0007, 0.35)
    if zip is not None:
        f = px.n[:, 1] > 0
        px.groove(np.where(f, np.abs(px.p[:, 0]) - 0.012, 1), 0.0018, 0.0005, 0.25)
        m = px.on(np.abs(px.p[:, 0]) - 0.0035) * f
        px.lay(m, zip, 0.35, 0.8, 0.0006)
        px.h += 0.0004 * m * np.sign(np.sin(px.p[:, 2] * 2 * np.pi / 0.0045))
    px.grit(grit)
    return px


def trousers(px, c, color="#2B2D31", rough=0.82, weave="twill", scale=0.0022, depth=0.0002, shade=0.08, vary=0.05, grit=0.03, jeans=False, stitch=None, pockets=True, back_pockets=True, belt=None, stripe=None, pin=None, crease=0.0, floor=0.03, brk=0.0, hem=0.07, top=1.0, line=None, **_):
    """Trousers made by wear.trousers. jeans: worn denim with orange thread. belt: colour, only when the waist can be seen. stripe: colour of a band down the outside. pin: colour of a fine stripe all over."""
    q, n = px.q, px.n
    if jeans:
        stitch = stitch or "#B8742E"
        shade, scale = 0.16, 0.0020
    cloth(px, c, color, rough, weave, scale, depth, shade, vary, 0)
    L = np.asarray(line)[::-1]
    m = q[:, :2] - np.stack([np.interp(q[:, 2], L[:, 2], L[:, k]) for k in (0, 1)], 1)
    th, r = np.arctan2(m[:, 0], m[:, 1]), np.hypot(m[:, 0], m[:, 1])
    z, hip, kn = q[:, 2], c.j["thigh_r"][2], c.j["shin_r"][2]
    if jeans:
        w = noise(px.p, 16, 4, 0.6, 5)
        fade = smoothstep(0.9, 0.2, np.abs(th)) * (0.55 * np.exp(-((z - hip + 0.17) / 0.11) ** 2) + 0.45 * np.exp(-((z - kn) / 0.06) ** 2)) + 0.35 * smoothstep(2.3, 3.0, np.abs(th)) * np.exp(-((z - hip + 0.02) / 0.09) ** 2)
        px.lay(np.clip(fade * (0.8 + 1.4 * (w - w.mean())), 0, 0.75), lin(color) * 2.6 + 0.05)
        px.edges(lin(color) * 2.2 + 0.03, 0.35)
    if stripe is not None:
        px.lay(px.on(np.abs(th - np.pi / 2) * r - 0.011), stripe, lift=0.0003)
    if pin is not None:
        pinstripe(px, th * 36 * 0.014 / (2 * np.pi), pin, amount=0.20)
    if crease:                                               # the pressed edge catches light, in front and behind
        px.tint(np.exp(-(np.minimum(np.abs(th), np.pi - np.abs(th)) * r / 0.0024) ** 2) * smoothstep(hip - 0.08, hip - 0.18, z), np.array([1.22, 1.22, 1.20]))
    for a in (np.pi / 2, -np.pi / 2):
        s = np.where(z < hip - 0.02 if a < 0 else z < top, (th - a) * r, 1)
        px.groove(s, 0.0022, 0.0008, 0.35)
        if stitch:
            px.stitches(np.abs(s) - 0.004, z, color=stitch)
    seam = lambda s, where: (px.groove(np.where(where, s, 1), 0.0020, 0.0006, 0.35), px.stitches(np.where(where, s - 0.0045, 1), z + q[:, 0], color=stitch))
    front, behind = n[:, 1] > 0.1, n[:, 1] < -0.1
    seam(px.p[:, 0], np.abs(px.p[:, 0]) < 0.02)
    if pockets:
        a, b = np.array([0.095, hip + 0.085]), np.array([0.158, hip - 0.045])
        d = (b - a) / np.linalg.norm(b - a)
        w = np.stack([q[:, 0] - a[0], z - a[1]], 1)
        s = w @ d
        seam(w @ np.array([-d[1], d[0]]), front & (s > 0) & (s < np.linalg.norm(b - a)))
        seam(np.hypot(np.maximum(z - hip + 0.045, 0) * 0, px.p[:, 0] - 0.030 - 0.0 * z) * np.sign(px.p[:, 0] - 0.030), front & (z > hip - 0.03) & (px.p[:, 0] > 0))
    if back_pockets:
        u, v = q[:, 0] - 0.082, z - hip - 0.012
        s = np.maximum(np.maximum(np.abs(u) - 0.060, v - 0.062), -v - 0.066 + 0.25 * np.abs(u))
        if jeans:
            px.h += 0.0010 * px.on(s) * behind
            px.stitches(np.where(behind, s + 0.004, 1), u + v, color=stitch)
            px.groove(np.where(behind, s, 1), 0.002, 0.0006, 0.35)
        else:
            px.groove(np.where(behind & (np.abs(u) < 0.058), v - 0.040, 1), 0.0035, 0.0010, 0.5)
    if belt is not None:
        b = top - 0.036
        m = px.on(np.abs(z - b) - 0.016)
        px.lay(m, belt, 0.4, lift=0.0018)
        k = px.on(np.maximum(np.abs(px.p[:, 0]) - 0.022, np.abs(z - b) - 0.020)) * front
        px.lay(k, "#B9BCC2", 0.3, 0.9, 0.0012).lay(px.on(np.maximum(np.abs(px.p[:, 0]) - 0.015, np.abs(z - b) - 0.013)) * front, belt, 0.4, 0.0, -0.0012)
    s = z - floor - brk * np.clip(q[:, 1] - c.j["foot_r"][1] + hem * 0.55, 0, 0.13) - 0.020
    px.groove(s, 0.0018, 0.0005, 0.25)
    px.stitches(s - 0.002, th * r, color=stitch)
    px.grit(grit)
    return px


def shoe(px, c, kind="sneaker", upper="#F1F1EE", sole="#F4F4F2", lace="#F4F4F2", accent=None, toe=None, heel_tab=None, material=None, rough=None, stripe=None, eyelets="#B9BCC2", form=None, tread="#8A8478", laces=None, **_):
    """Shoes made by wear.shoes. material: canvas, leather, suede. toe: colour of a rubber cap, accent: line around the sole, stripe: slanted band on the side."""
    k = form
    o, A = c.foot_frame()
    a, f, u = ((px.p - o) @ A.T).T
    fine = kind in ("dress", "loafer", "boot", "tall", "clog")
    material = material or ("leather" if fine else "canvas")
    if material == "canvas":
        cloth(px, c, upper, 0.85 if rough is None else rough, "plain", 0.0016, 0.00016, 0.10, 0.05, 0.02)
    elif material == "suede":
        cloth(px, c, upper, 0.92 if rough is None else rough, None, vary=0.10, grit=0.06)
    else:
        leather(px, c, upper, 0.30 if rough is None else rough, 0.00010 if fine else 0.00014, 0.35, 0.05)
    up = u > k["ledge"] + 0.0005 + k["heel"] * smoothstep(0.05, 0.0, f)
    seam = lambda s, where: px.groove(np.where(where & up, s, 1), 0.0018, 0.0006, 0.4).stitches(np.where(where & up, s + 0.0035, 1), a + f + u, 0.0045, 0.0009, color=None)
    b, x0, x1 = k["bend"], k["x0"], k["x1"]
    if toe is not None:
        px.lay(px.on(b + 0.032 - f - 6 * a ** 2) * up, toe, 0.45, lift=0.0008)
    if kind == "dress":
        seam(f - b - 0.020 + 5 * a ** 2, np.ones(len(a), bool))
    if kind != "clog":
        seam(f - x0 - 0.052 - 0.35 * np.maximum(u - 0.05, 0), np.abs(a) > 0.008)
        if heel_tab is not None:
            px.lay(px.on(np.maximum(f - x0 - 0.030, np.abs(a) - 0.014)) * up, heel_tab, 0.6, lift=0.0008)
    if stripe is not None:
        s = np.abs(f - 0.030 - 0.75 * (u - k["ledge"])) - 0.0055
        px.lay(np.maximum(px.on(s), px.on(np.abs(f - 0.052 - 0.75 * (u - k["ledge"])) - 0.0055)) * up * (np.abs(px.n @ A[0]) > 0.45), stripe, 0.5, lift=0.0005)
    if (kind not in ("loafer", "clog")) if laces is None else laces:
        top_ = (px.n @ A[2] > 0.15) | (px.n @ A[1] > 0.45)
        zone = px.on(np.maximum(np.abs(a) - 0.0165, b + 0.012 - 0.030 - 0 * f - f + 0.0)) * 0
        l0, l1 = b - 0.012, (0.010 if k["rim"] < 0.17 else -0.02)
        inside = (f < l0) & (f > l1) & (np.abs(a) < 0.021) & top_ & up
        way = -f + 0.8 * np.maximum(u - 0.07, 0)
        px.groove(np.where((f < l0 + 0.004) & (f > l1) & top_ & up, np.abs(a) - 0.0125, 1), 0.0022, 0.0009, 0.5)
        row = np.abs(((way + 0.35 * np.abs(a)) / 0.0115) % 1 - 0.5) * 0.0115 - 0.0030
        px.lay(px.on(row) * inside * (np.abs(a) < 0.0185), lace, 0.85, lift=0.0016)
        e = np.hypot(np.abs(a) - 0.0180, (((way + 0.0063) / 0.0115) % 1 - 0.5) * 0.0115) - 0.0021
        px.lay(px.on(e) * inside, eyelets, 0.35, 0.8, 0.0005)
    if kind == "loafer":
        s = np.maximum(np.abs(f - b + 0.030) - 0.012, 0.050 - u + 0.0)
        px.lay(px.on(s) * up, np.asarray(lin(upper)) * 0.7, 0.3, lift=0.0018)
    m = 1.0 - up
    px.lay(m, sole, 0.55 if not fine else 0.5)
    if not fine:
        px.groove(np.where(up, 1, u - k["ledge"] + 0.004), 0.0016, 0.0005, 0.25)
        if accent is not None:
            px.lay(px.on(np.abs(u - k["ledge"] + 0.0085) - 0.0016) * m, accent, 0.5)
    under = smoothstep(0.004, 0.0025, u - 5 * np.maximum(f - x1 + 0.045, 0) ** 2) * (px.n[:, 2] < -0.3)
    px.lay(under, tread if not fine else "#1A1816", 0.8)
    px.h -= 0.0008 * under * (np.sin(f * 2 * np.pi / 0.010) > 0.2)
    px.lay(smoothstep(k["ledge"] + 0.012, k["ledge"], u) * 0.12 * up, "#2A2622")
    px.grit(0.02)
    return px


def tie(px, c, color="#3C62C0", mark="#F5F6FA", pitch=0.0105, size=0.0016, stripes=False, rough=0.42, **_):
    """Silk tie with small diamonds, or stripes."""
    px.base(color, rough)
    x, z = px.p[:, 0], px.p[:, 2]
    if stripes:
        px.lay(px.on(np.abs((((x + z) / 0.022) % 1) - 0.5) * 0.022 * 0.7 - 0.0026), mark)
    else:
        i = np.floor(z / pitch * 2)
        u, v = ((x / pitch + 0.5 * (i % 2)) % 1 - 0.5) * pitch, ((z / pitch * 2) % 1 - 0.5) * pitch / 2
        px.lay(px.on((np.abs(u) + np.abs(v) - size * 1.2) * 0.8), mark, 0.45)
    s = np.sin((x * 0.8 + z) * 2 * np.pi / max(0.0016, 2.6 * px.tex))
    px.h += 0.00008 * s
    px.vary(0.05, 12).grit(0.02)
