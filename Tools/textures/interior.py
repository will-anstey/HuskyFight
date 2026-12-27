"""Floors, inner walls and ceilings."""
import numpy as np

import brickwork as B
import texlib as T
from facade import grooves
from registry import maps, mat

rgb = T.rgb
FT = 0.3048


# ---------------------------------------------------------------- walls

@maps("drywall", 1024)
def drywall(n):
    """Rolled paint on plasterboard. Colour comes from the material."""
    tile = 1.0
    nap, wide = T.noise(n, "nap", 70, 330, 0.5), T.noise(n, "wall", 2, 14, 1.4)
    return dict(tilt=T.tilt(np.maximum(nap, -0.7) * 0.000055 + wide * 0.00012, tile / n), rough=np.clip(0.90 + nap * 0.012 + wide * 0.012, 0.5, 1), ao=1.0, metal=0.0)


@maps("plaster_cream", 1024)
def plaster_cream(n):
    """Old troweled plaster with many coats of paint."""
    tile = 2.0
    w, s, g = T.noise(n, "ptrowel", 3, 60, 1.2), T.noise(n, "pstroke", 12, 240, 0.7, (4, 1)), T.grain(n, "psand", 0.8)
    a = np.array([0.700, 0.632, 0.482], np.float32) * np.exp(w * 0.016 + s * 0.008)[..., None]
    return dict(albedo=a, tilt=T.tilt(w * 0.0007 + s * 0.00009 + g * 0.00002, tile / n), rough=np.clip(0.78 + s * 0.02 + w * 0.02, 0.4, 1), ao=1.0)


@maps("cmu_painted", 2048)
def cmu_painted(n):
    """Painted concrete block, 406 x 203 mm. Many coats of paint have closed all but the largest pores, a few millimetres wide and
    of the same colour as the rest, and run over the tooled joints."""
    tile, c = 16 * 0.1016, np.array((0.690, 0.678, 0.632), np.float32)
    s = T.scan("acg:Concrete025", 0.13, n, tile, blend=0.2, even_blend=False, flatten=0.3, want=("color", "tilt", "height"))
    z = s["height"] - T.blur(s["height"], 0.006 * n / tile)
    z = T.blur(z / z.std(), 0.6)
    g = (np.arange(n) + 0.5) / n * tile
    row = (g // 0.2032).astype(int)
    y = np.abs((g / 0.2032 + 0.5) % 1 - 0.5)[:, None] * 0.2032
    x = np.abs(((g[None, :] + (row[:, None] % 2) * 0.2032) / 0.4064 + 0.5) % 1 - 0.5) * 0.4064
    k = np.maximum(1 - T.smooth(x, 0.0028, 0.0085), 1 - T.smooth(y, 0.0028, 0.0085)).astype(np.float32)          # 1 = middle of a joint
    r = T.rng("cmu")
    col = ((g[None, :] + (row[:, None] % 2) * 0.2032) // 0.4064).astype(int) % 4
    lift, tone = r.normal(0, 0.0005, (8, 4))[row[:, None], col], r.normal(0, 0.012, (8, 4))[row[:, None], col]
    pit = T.smooth(-z, 1.6, 3.6) * (1 - k)
    roll = T.noise(n, "roller", 70, 500, 0.4)
    h = (lift * (1 - k) - 0.0030 * k - 0.0005 * T.blur(pit.astype(np.float32), 0.7) + (z * 0.00010 + roll * 0.00003) * (1 - 0.6 * k)).astype(np.float32)
    grime = T.noise(n, "cmugrime", 2, 30, 1.1)
    return dict(albedo=c * (np.exp(tone + grime * 0.012) * (1 - 0.05 * pit) * (1 - 0.10 * k))[..., None], tilt=T.tilt(h, tile / n), height=h, rough=np.clip(0.56 + 0.06 * pit + 0.05 * k + roll * 0.012, 0.3, 1),
                ao=1 - 0.14 * pit - 0.18 * k)


@maps("wood_panel_oak", 1024)
def wood_panel_oak(n):
    s = T.scan("ph:oak_veneer_01", 1.8, n, 1.8, flatten=0.5)
    return dict(albedo=T.retone(s["color"], (0.372, 0.236, 0.124), 0.75, 0.9), tilt=s["tilt"], rough=T.around(s["rough"], 0.42, 0.35), ao=1.0)


@maps("wood_panel_walnut", 1024)
def wood_panel_walnut(n):
    s = T.scan("ph:walnut_veneer", 1.8, n, 1.8, flatten=0.5)
    return dict(albedo=T.retone(s["color"], (0.128, 0.068, 0.039), 1.3, 0.9), tilt=s["tilt"], rough=T.around(s["rough"], 0.38, 0.6), ao=1.0)


def glazed(name, n, bond, course, joint, tone):
    """White glazed wall tile with cement grout. The glaze is flat; whole tiles sit a hair out of plane."""
    tile = 4 * FT
    a, t, r, ao, m = B.lay(name, n, tile, bond, course, joint, [(0.7, tone, 0.012), (0.3, np.array(tone) * 0.965, 0.012)], None, spread=0.006, rough=0.11, rough_var=0.012, recess=0.0016,
                           lean=0.0035, wobble=0.0004, mortar="#B4B0A7", mortar_rough=0.85, mortar_grain=0.05, edge=0.0018, off=0.0001)
    w = T.noise(n, name + "w", 6, 40, 1.2)
    grime = T.smooth(T.noise(n, name + "gr", 2, 40, 0.9), 0.2, 2) * 0.25 * (1 - m)
    return dict(albedo=a * (1 - grime)[..., None], tilt=t + T.tilt(w * 0.00004, tile / n) * m[..., None], rough=np.clip(r + np.abs(w) * 0.012 * m, 0.05, 1), ao=ao)


@maps("tile_white", 1024)
def tile_white(n):
    return glazed("tilewhite", n, B.stack(4 * FT, 8, 8), FT / 2, 0.0032, (0.775, 0.772, 0.750))


@maps("tile_subway", 1024)
def tile_subway(n):
    return glazed("subway", n, B.running(4 * FT, 16, 8), FT / 4, 0.0028, (0.785, 0.780, 0.755))


# ---------------------------------------------------------------- ceilings

def worms(n, tile, seed, fissures, pins):
    """Short crooked fissures and round pin holes of a mineral ceiling tile, per square metre. 1 = hole."""
    from PIL import Image, ImageDraw
    r, k = T.rng(seed), 2
    N, mm = n * k, n * k / tile / 1000
    im = Image.new("L", (N, N), 0)
    d = ImageDraw.Draw(im)

    def dot(x, y, q, v):
        for i in (-N, 0, N):
            for j in (-N, 0, N):
                if -q < x + i < N + q and -q < y + j < N + q:
                    d.ellipse((x + i - q, y + j - q, x + i + q, y + j + q), fill=v)
    for _ in range(int(fissures * tile ** 2)):
        x, y, a, w, v = *r.uniform(0, N, 2), r.uniform(0, 6.283), r.uniform(0.5, 1.35), int(r.uniform(140, 255))
        steps = int(r.lognormal(2.3, 0.45))
        for i in range(steps):
            q = w * mm * np.sin(np.pi * (i + 0.7) / (steps + 0.4)) ** 0.6 * r.uniform(0.75, 1.1)
            dot(x, y, max(q, 0.6), v)
            a += r.normal(0, 0.42)
            x, y = x + np.cos(a) * w * mm * 0.9, y + np.sin(a) * w * mm * 0.9
    for _ in range(int(pins * tile ** 2)):
        dot(*r.uniform(0, N, 2), r.uniform(0.28, 0.62) * mm, int(r.uniform(120, 230)))
    return np.asarray(im, np.float32).reshape(n, k, n, k).mean((1, 3)) / 255


@maps("acoustic_tile", 2048)
def acoustic_tile(n):
    """Lay-in ceiling: 610 mm mineral tiles with short fissures and pin holes in a white 24 mm grid that hangs a little lower."""
    tile = 4 * FT
    bar, _ = grooves(n, tile, (0, 2 * FT), (0, 2 * FT), 0.024, 0.0, 0.001)
    lip, _ = grooves(n, tile, (0, 2 * FT), (0, 2 * FT), 0.032, 0.0, 0.001)
    hole = worms(n, tile, "fissures", 1300, 15000) * (1 - lip)
    g, w = T.grain(n, "mineral", 0.8), T.noise(n, "minwide", 3, 40, 1.0)
    a = np.array([0.735, 0.730, 0.700], np.float32) * (np.exp((g * 0.018 + w * 0.008) * (1 - bar)) * (1 - 0.50 * hole))[..., None]
    a = T.mix(a, np.array([0.770, 0.770, 0.758], np.float32), bar)
    h = (0.006 * T.blur(bar, 0.8) - 0.0014 * T.blur(hole, 0.7) + g * 0.00005 * (1 - bar)).astype(np.float32)
    shade = np.clip(lip - bar, 0, 1)
    return dict(albedo=a * (1 - 0.35 * shade)[..., None], tilt=T.tilt(h, tile / n), rough=np.clip(0.95 - 0.55 * bar, 0.2, 1), ao=1 - 0.45 * shade - 0.35 * hole)


@maps("ceiling_exposed", 1024)
def ceiling_exposed(n):
    """Painted steel deck seen from below, ribs along v every 150 mm, dusty."""
    tile = 1.2
    p = ((np.arange(n) + 0.5) * 8 / n) % 1.0
    d = np.abs(p - 0.5) * 0.15
    prof = (0.038 * (1 - T.smooth(d, 0.024, 0.038)) + 0.003 * np.exp(-((d - 0.058) / 0.004) ** 2)).astype(np.float32)
    h = np.broadcast_to(prof[None, :], (n, n)).copy()
    w, g = T.noise(n, "deckdust", 2, 60, 1.0), T.grain(n, "deckg", 0.8)
    a = np.array([0.315, 0.315, 0.308], np.float32) * np.exp(w * 0.05 + g * 0.012)[..., None]
    y = ((np.arange(n) + 0.5) * 4 / n) % 1.0
    s = np.exp(-(((p[None, :] % 1.0 - 0.5) * 0.15) ** 2 + ((y[:, None] - 0.5) * 0.3) ** 2) / 0.005 ** 2).astype(np.float32)
    ao = T.occlusion(h, tile / n, 0.09, 1.1)
    return dict(albedo=a * (1 - 0.5 * s)[..., None], tilt=T.tilt(T.blur(h, 1.0) - s * 0.002 + g * 0.00004, tile / n), rough=np.clip(0.70 + w * 0.03, 0.3, 1), ao=ao, metal=0.0)


# ---------------------------------------------------------------- floors

def terrazzo(n, tile, key, size, target, contrast, chroma, strips, strip_color, rough):
    s = T.scan(key, size, n, tile, blend=0.05, even_blend=False, flatten=0.12, want=("color",))
    a = T.retone(s["color"], target, contrast, chroma)
    w, g = T.noise(n, key + "wax", 2, 60, 1.0), T.grain(n, key + "g", 0.8)
    m, h = grooves(n, tile, strips, strips, 0.0035, 0.0, 0.001)
    a = T.mix(a * np.exp(w * 0.02)[..., None], np.asarray(strip_color, np.float32), m)
    return dict(albedo=a, tilt=T.tilt(w * 0.00008 + g * 0.000006 - m * 0.00015, tile / n), rough=np.clip(rough + w * 0.028 + g * 0.012 + m * 0.10, 0.06, 1), ao=1.0, metal=m * 0.85)


@maps("terrazzo_light", 2048)
def terrazzo_light(n):
    """Corridor terrazzo in cream cement with grey, brown and white chips, zinc strips every 1.2 m."""
    return terrazzo(n, 2.4, "acg:Terrazzo012", 0.48, (0.500, 0.470, 0.415), 0.85, 0.45, (0, 1.2), (0.44, 0.42, 0.38), 0.20)


@maps("terrazzo_dark", 1024)
def terrazzo_dark(n):
    return terrazzo(n, 1.2, "acg:Terrazzo003", 0.45, (0.090, 0.087, 0.088), 0.7, 0.4, (0,), (0.52, 0.40, 0.20), 0.18)


def vct(n, name, base, light, dark):
    """Vinyl composition tile, 305 mm, laid quarter-turned: streaky flecks in two tones, hairline seams, worn wax."""
    tile, k = 8 * FT, 8
    r = T.rng(name)
    p = n // k
    st = [T.noise(n, name + a, 14, 420, 0.55, s) for a, s in (("u", (7, 1)), ("v", (1, 7)))]
    fl = [T.noise(n, name + a + "f", 60, 700, 0.35, s) for a, s in (("u", (4, 1)), ("v", (1, 4)))]
    streak, fleck, tone = np.zeros((n, n), np.float32), np.zeros((n, n), np.float32), np.zeros((n, n), np.float32)
    for j in range(k):
        for i in range(k):
            o, y, x = (i + j) % 2, r.integers(n), r.integers(n)
            q = np.s_[j * p:(j + 1) * p, i * p:(i + 1) * p]
            streak[q], fleck[q], tone[q] = T.window(st[o], y, x, p, p), T.window(fl[o], y, x, p, p), r.normal(0, 0.012)
    a = np.asarray(base, np.float32) * np.exp(tone + streak * 0.030)[..., None]
    a = T.mix(a, np.asarray(light, np.float32), T.smooth(fleck + streak * 0.4, 1.0, 1.9) * 0.75)
    a = T.mix(a, np.asarray(dark, np.float32), T.smooth(-fleck - streak * 0.4, 1.2, 2.1) * 0.65)
    seam, _ = grooves(n, tile, np.arange(k) * FT, np.arange(k) * FT, 0.0006, 0.0, 0.001)
    from common import scratches
    scuff, w, g = scratches(n, name + "sc", 260, 0.01, 0.12, 0.3), T.noise(n, name + "wax", 2, 50, 1.0), T.grain(n, name + "g", 0.7)
    lean = r.normal(0, 0.0014, (k, k, 2)).repeat(p, 0).repeat(p, 1).astype(np.float32)
    return dict(albedo=a * (1 - 0.6 * seam)[..., None] * (1 - 0.03 * scuff)[..., None], tilt=lean + T.tilt(w * 0.00010 + g * 0.000010, tile / n), rough=np.clip(0.27 + w * 0.030 + scuff * 0.16 + g * 0.012 + seam * 0.2, 0.08, 1), ao=1 - 0.25 * seam)


@maps("vct_beige", 2048)
def vct_beige(n):
    return vct(n, "vctbeige", (0.560, 0.490, 0.375), (0.690, 0.640, 0.530), (0.330, 0.260, 0.180))


@maps("vct_grey", 1024)
def vct_grey(n):
    return vct(n, "vctgrey", (0.370, 0.382, 0.388), (0.560, 0.565, 0.560), (0.175, 0.185, 0.195))


@maps("carpet", 2048)
def carpet(n):
    """Loop-pile carpet tiles of 610 mm, quarter-turned, light grey: the materials tint it. The loops stand in rows; yarns differ
    a little in tone, which gives the heathered look of office carpet."""
    tile, half = 4 * FT, n // 2
    s = T.scan("acg:Carpet012", 0.55, n, tile, blend=0.3, turn=False, flatten=0.05, want=("color", "tilt", "ao", "height"))
    l = T.luma(s["color"])
    l = np.clip(l / T.blur(l, 40), 0.1, 3) ** 0.34
    yarn = T.noise(n, "yarn", 60, 420, 0.3, (5, 1)) * 0.060 + T.noise(n, "tuftline", 30, 200, 0.2, (40, 1)) * 0.035 + T.noise(n, "tuftwide", 3, 30, 0.8, (12, 1)) * 0.018
    l, t, h = l * np.exp(yarn), s["tilt"].copy(), s["height"] / s["height"].std() * 0.0004
    for j, i in ((0, 1), (1, 0)):          # every other tile is turned by 90 degrees
        q = np.s_[j * half:(j + 1) * half, i * half:(i + 1) * half]
        l[q], h[q] = np.rot90(l[q]), np.rot90(h[q])
        a = np.rot90(t[q])
        t[q] = np.stack([-a[..., 1], a[..., 0]], -1)
    seam, e = grooves(n, tile, (0, 2 * FT), (0, 2 * FT), 0.0012, 0.0012, 0.003)
    l = l / l.mean() * 0.45
    return dict(albedo=np.repeat((l * (1 - 0.30 * seam))[..., None], 3, -1), tilt=t * 0.27 + T.tilt(e, tile / n), height=(h + e).astype(np.float32), rough=0.97, ao=T.around(s["ao"], 0.90, 0.7) * (1 - 0.2 * seam))


def planks(n, name, tile, strips, key, target, contrast, chroma, lo, hi, tones, rough):
    """Strip floor. The strips run along v; every board is cut from its own place in a veneer scan."""
    size = 1.0
    s = T.scan(key, size, int(round(n * size / tile)), size, side=True, flatten=0.25)
    col = T.retone(s["color"], target, contrast, chroma)
    r, px = T.rng(name), tile / n
    a, t = np.zeros((n, n, 3), np.float32), np.zeros((n, n, 2), np.float32)
    ro, gap = np.zeros((n, n), np.float32), np.zeros((n, n), np.float32)
    S = col.shape[0]
    ends = []
    for i in range(strips):
        x0, x1 = i * n / strips, (i + 1) * n / strips
        xs = np.arange(int(np.floor(x0)), int(np.ceil(x1)))
        cover = np.clip(np.minimum(xs + 1, x1) - np.maximum(xs, x0), 0, 1).astype(np.float32)
        while True:
            L = []
            while sum(L) < tile - lo:
                L.append(r.uniform(lo, hi))
            L = np.array(L) * tile / sum(L)
            start = r.uniform(0, tile)
            e = (start + np.cumsum(L)) % tile
            if not ends or min(abs((p - q + tile / 2) % tile - tile / 2) for p in e for q in ends[-1]) > 0.08:
                break
        ends.append(list(e))
        y = start
        for b in L:
            ys = np.arange(int(round(y / px)), int(round((y + b) / px)))
            fy, fx = r.integers(2), r.integers(2)
            v = (ys if fy == 0 else -ys) + r.integers(S)
            u = (xs if fx == 0 else -xs) + r.integers(S)
            q, ix = np.ix_(v % S, u % S), np.ix_(ys % n, xs % n)
            tone = np.exp(r.normal(0, tones) + r.normal(0, tones * 0.6) * np.array((0.28, -0.06, -0.55))).astype(np.float32)     # warmer or paler, never greener
            a[ix] += col[q] * tone * cover[None, :, None]
            sx, sy = (1 if fx == 0 else -1), (1 if fy == 0 else -1)
            t[ix] += (s["tilt"][q] * np.array([sx, sy], np.float32) + r.normal(0, 0.003, 2).astype(np.float32)) * cover[None, :, None]
            ro[ix] += (s["rough"][q] - s["rough"].mean() + r.normal(0, 0.012)) * cover[None]
            gap[ys[0] % n, xs % n] = np.maximum(gap[ys[0] % n, xs % n], 0.45 * cover)
            y += b
    pos = (np.arange(n) + 0.5) * strips / n
    d = np.abs(pos - np.round(pos)) * tile / strips
    side = np.clip(0.5 - (d - 0.0004) / px, 0, 1)[None, :].astype(np.float32)
    gap = np.maximum(gap, side)
    t[..., 0] += (np.exp(-(d / 0.0016) ** 2) * np.sign(np.round(pos) - pos) * 0.05)[None, :]
    w = T.noise(n, name + "wax", 2, 40, 1.0)
    return dict(albedo=a * (1 - 0.55 * gap)[..., None], tilt=t + T.tilt(w * 0.00005, px), rough=np.clip(rough + ro * 0.6 + w * 0.02 + gap * 0.2, 0.08, 1), ao=1 - 0.3 * gap)


@maps("wood_floor_maple", 2048)
def wood_floor_maple(n):
    """Lacquered maple strips of 57 mm, as in the gyms."""
    return planks(n, "maple", 1.824, 32, "ph:white_maple_veneer", (0.570, 0.385, 0.205), 1.7, 0.45, 0.30, 0.95, 0.060, 0.20)


@maps("wood_floor_oak", 2048)
def wood_floor_oak(n):
    """Oak boards of 83 mm."""
    return planks(n, "oak", 1.824, 22, "ph:red_oak_veneer", (0.365, 0.218, 0.108), 1.35, 0.6, 0.45, 1.2, 0.11, 0.32)


@maps("rubber_floor", 1024)
def rubber_floor(n):
    """Black gym rubber with grey flecks."""
    s = T.scan("acg:Rubber001", 0.75, n, 1.5, blend=0.25, even_blend=False, flatten=0.15)
    return dict(albedo=T.retone(s["color"], (0.026, 0.027, 0.029), 0.8, 0.5), tilt=s["tilt"] * 0.9, rough=T.around(s["rough"], 0.86, 0.6), ao=1.0)


@maps("concrete_polished", 1024)
def concrete_polished(n):
    """Ground and sealed slab: cloudy, with fine aggregate and a soft shine."""
    tile = 3.0
    s = T.scan("acg:Concrete020", 3.0, n, tile, flatten=0.9)
    g, w = T.grain(n, "slab", 0.7), T.noise(n, "seal2", 2, 40, 1.0)
    fine = T.smooth(T.grain(n, "slabagg", 0.9), 1.3, 2.4)
    a = T.retone(s["color"], (0.298, 0.290, 0.272), 1.15, 0.3) * np.exp(g * 0.035 - fine * 0.16)[..., None]
    return dict(albedo=a, tilt=s["tilt"] * 0.05 + T.tilt(w * 0.00012, tile / n), rough=np.clip(0.24 + w * 0.035 + g * 0.015, 0.08, 1), ao=1.0)


@maps("resin_floor", 1024)
def resin_floor(n):
    """Painted or poured floor of courts and labs: even colour, the slight orange peel of a roller, scuffs that dull the gloss.
    Light grey, to be tinted."""
    from common import scratches
    tile = 3.0
    peel, w, g = T.noise(n, "resinpeel", 60, 260, 0.6), T.noise(n, "resinwide", 2, 20, 1.2), T.grain(n, "resing", 0.7)
    scuff = scratches(n, "resinscuff", 240, 0.01, 0.16, 0.35)
    a = np.repeat((0.80 * np.exp(w * 0.012 + g * 0.008) * (1 - 0.05 * scuff))[..., None], 3, -1)
    return dict(albedo=a, tilt=T.tilt(peel * 0.00002 + w * 0.00008, tile / n), rough=np.clip(0.24 + w * 0.02 + peel * 0.008 + scuff * 0.2, 0.08, 1), ao=1.0)


@maps("marble_light", 1024)
def marble_light(n):
    """Polished white marble: soft grey clouds and thin veins that branch, fade and run mostly one way."""
    tile = 1.5
    cloud, veil = T.noise(n, "marblecloud", 2, 30, 1.5, (1, 1.6)), T.noise(n, "marbleveil", 5, 120, 1.0)
    vein = np.zeros((n, n), np.float32)
    for name, lo, hi, width, weight in (("mv1", 1, 24, 0.030, 0.75), ("mv2", 3, 60, 0.035, 0.45), ("mv3", 6, 140, 0.050, 0.25)):
        f, fade = T.noise(n, name, lo, hi, 1.7, (1, 1.8)), T.smooth(T.noise(n, name + "fade", 2, 12, 1.0), -0.2, 1.1)
        near = np.abs(f) / width
        vein = np.maximum(vein, weight * fade * (0.55 * np.exp(-near) + 0.45 * np.exp(-near / 6)))
    a = np.array([0.700, 0.695, 0.680], np.float32) * np.exp(cloud * 0.030 + veil * 0.012)[..., None]
    a = T.mix(a, np.array([0.335, 0.345, 0.365], np.float32), np.clip(vein, 0, 0.8))
    return dict(albedo=a, tilt=T.tilt(T.noise(n, "hone", 4, 60, 1.0) * 0.00003, tile / n), rough=np.clip(0.13 + vein * 0.05 + 0.02 * T.noise(n, "honer", 4, 200, 0.7), 0.05, 1), ao=1.0)



for name, color in (("drywall_white", "#E3E1DB"), ("drywall_grey", "#A5A8AA"), ("drywall_red", "#A3242B"), ("drywall_blue", "#3A5C88"), ("drywall_yellow", "#D8AC4A")):
    mat(name, "concrete", "drywall", 1.0, color, guess=color)
mat("cmu_painted", "concrete", "cmu_painted", 16 * 0.1016, guess="#D9D7CF")
mat("plaster_cream", "concrete", "plaster_cream", 2.0, guess="#DDD2B8")
mat("wood_panel_oak", "wood", "wood_panel_oak", 1.8, guess="#A98863")
mat("wood_panel_walnut", "wood", "wood_panel_walnut", 1.8, guess="#64493A")
mat("acoustic_tile", "plastic", "acoustic_tile", 4 * FT, guess="#DEDDD8")
mat("ceiling_exposed", "metal", "ceiling_exposed", 1.2, guess="#94948F")
mat("terrazzo_light", "tile", "terrazzo_light", 2.4, guess="#C0B9AC")
mat("terrazzo_dark", "tile", "terrazzo_dark", 1.2, guess="#57565A")
mat("vct_beige", "tile", "vct_beige", 8 * FT, guess="#C9BDA4")
mat("vct_grey", "tile", "vct_grey", 8 * FT, guess="#A6A8A8")
for name, color in (("carpet_grey", "#595C61"), ("carpet_red", "#7E2A2F"), ("carpet_blue", "#2F4460")):
    mat(name, "carpet", "carpet", 4 * FT, target=color, flags=["cloth"], guess=color)
mat("wood_floor_maple", "wood", "wood_floor_maple", 1.824, guess="#C9A877")
mat("wood_floor_oak", "wood", "wood_floor_oak", 1.824, guess="#A98558")
mat("tile_white", "tile", "tile_white", 4 * FT, guess="#E0DFDB")
mat("tile_subway", "tile", "tile_subway", 4 * FT, guess="#E2E1DD")
mat("rubber_floor", "plastic", "rubber_floor", 1.5, guess="#2B2C2E")
mat("concrete_polished", "concrete", "concrete_polished", 3.0, guess="#95938E")
mat("resin_floor", "concrete", "resin_floor", 3.0, guess="#E7E7E7")
mat("marble_light", "tile", "marble_light", 1.5, guess="#D3D2CE")
