"""Walls, roofs and glass."""
import numpy as np

import brickwork as B
import sources as S
import texlib as T
from registry import maps, mat

rgb = T.rgb


# ---------------------------------------------------------------- brick
# Every facade brick shares one grid: 67 mm courses (57 mm brick, 10 mm joint) and a tile of 64 courses = 4.288 m.

@maps("brick_grey_glazed", 2048)
def brick_grey_glazed(n):
    """The pale glazed brick of the Krentzman Quad buildings. Bond, joint tone and spread were measured on photographs of
    Richards Hall and of the building behind the quad clock: monk bond, near neutral grey, joints of a darker grey. They are
    thinner and lighter here than on the photographs, because dark ones close up to black lines from ten metres."""
    palette = [(0.52, (0.560, 0.568, 0.550), 0.045), (0.18, (0.490, 0.508, 0.500), 0.045), (0.17, (0.585, 0.575, 0.525), 0.045),
               (0.05, (0.420, 0.428, 0.412), 0.05), (0.08, (0.675, 0.680, 0.660), 0.03)]
    a, t, r, ao, m = B.lay("grey_glazed", n, B.TILE, B.monk(), B.COURSE, 0.008, palette, B.cut_faces("acg:Bricks092", 0.56), spread=0.018,
                           detail=0.55, relief=0.55, rough=0.34, rough_var=0.045, rough_detail=0.35, recess=0.0014, lean=0.009,
                           mortar="#918E86", mortar_rough=0.93, chroma=0.12)
    # The clay was wire-cut before glazing: fine upright scoring, with small dark specks that show through the glaze.
    score = T.noise(n, "score", 90, 700, 0.1, (1, 7))
    speck = T.smooth(T.noise(n, "speck", 200, None, 0.0), 2.5, 3.4)
    pool, mottle = T.noise(n, "pool", 25, 200, 0.6), T.noise(n, "mottle", 120, 500, 0.3)
    a = a * (1 + (score * 0.020 + pool * 0.018 + mottle * 0.022) * m)[..., None] * (1 - 0.45 * speck * m)[..., None]
    t[..., 0] += score * 0.020 * m
    t += T.tilt(pool * 0.00006, B.TILE / n) * m[..., None]
    r = r + (np.abs(score) * 0.02 + speck * 0.2) * m
    return dict(albedo=a, tilt=t, height=((m - 1) * 0.0014).astype(np.float32), rough=np.clip(r, 0.2, 1), ao=1 - (1 - ao) * 0.5)


# Units cut from photographed walls, each with half of the mortar around it.
ROUGH = (("ph:red_brick_03", 1.0, (0.206, 0.0714), dict(window=0.15, level=-0.3, erode=0.002, keep=0.62)), ("ph:red_brick", 1.4, (0.234, 0.070), dict(window=0.3, level=-0.6, erode=0.002, keep=0.62)))
SMOOTH = (("ph:brick_wall_10", 1.9, (0.236, 0.0864), dict(window=0.3, level=0.0, erode=0.002, keep=0.8)),)
_cut = {}


def wall(n, name, kinds, bond, palette, joint, tile=B.TILE, weather=0.045, soften=0.6, **k):
    """A wall of photographed bricks. joint: linear colour of the mortar, which is lighter than the brick and struck almost
    flush, so that a wall keeps the colour of its bricks from across the street. soften: how much of the occlusion in the
    joints is taken away (the renderer adds its own)."""
    for q in kinds:
        if q[0] not in _cut:
            _cut[q[0]] = B.cut_units(q[0], q[1], q[2], **q[3])
    S.USED.update(q[0] for q in kinds)
    units = [u for q in kinds for u in _cut[q[0]]]
    q = B.pave(name, n, tile, B.coursed(bond, B.COURSE), (0.2144, B.COURSE), units, palette, joint, **{**dict(uneven=0.0006, tip=0.007, relief=0.8), **k})
    w = T.noise(n, name + "weather", 1, 40, 1.1)
    return dict(albedo=q["albedo"] * np.exp(w * weather)[..., None], tilt=q["tilt"], height=q["height"], rough=np.clip(q["rough"] + w * 0.01, 0.2, 1), ao=1 - (1 - q["ao"]) * (1 - soften))


REDS = [(0.44, (0.262, 0.080, 0.050), 0.09), (0.22, (0.176, 0.056, 0.041), 0.08), (0.11, (0.172, 0.082, 0.056), 0.08), (0.17, (0.340, 0.122, 0.070), 0.07), (0.06, (0.090, 0.052, 0.045), 0.08)]


@maps("brick_red", 2048)
def brick_red(n):
    """Water-struck red brick from orange-red to burgundy with some brown and a few flashed ones, light mortar, and a Flemish
    header course every eighth, as on Kariotis and its neighbours."""
    return wall(n, "red", ROUGH, B.running(header_every=8), REDS, (0.400, 0.362, 0.305))


@maps("brick_tan", 2048)
def brick_tan(n):
    """The light orange-tan of the West Village bands."""
    palette = [(0.50, (0.440, 0.262, 0.150), 0.07), (0.20, (0.350, 0.196, 0.110), 0.06), (0.18, (0.535, 0.352, 0.216), 0.05), (0.12, (0.290, 0.150, 0.086), 0.06)]
    return wall(n, "tan", SMOOTH, B.running(), palette, (0.470, 0.420, 0.345), contrast=0.5, chroma=0.12)


@maps("brick_buff", 2048)
def brick_buff(n):
    """Pale sand brick with a few pinker and darker ones."""
    palette = [(0.52, (0.520, 0.408, 0.250), 0.06), (0.20, (0.430, 0.318, 0.186), 0.05), (0.18, (0.610, 0.505, 0.340), 0.04), (0.10, (0.420, 0.270, 0.165), 0.05)]
    return wall(n, "buff", SMOOTH, B.running(), palette, (0.500, 0.460, 0.385), contrast=0.45, chroma=0.08)


@maps("brick_dark", 1024)
def brick_dark(n):
    """Brown ironspot with a slight metallic bloom. Half the tile of the others, on the same courses."""
    palette = [(0.50, (0.098, 0.058, 0.043), 0.09), (0.28, (0.066, 0.043, 0.035), 0.08), (0.22, (0.150, 0.080, 0.054), 0.08)]
    return wall(n, "dark", SMOOTH, B.running(B.TILE / 2, 32, 10), palette, (0.235, 0.208, 0.172), B.TILE / 2, rough=0.62)


STRIPES = 48 * B.COURSE      # 3.216 m: 8 repeats of three buff and three red-brown courses, 15 stretchers of 214.4 mm


@maps("brick_striped", 2048)
def brick_striped(n):
    """West Village A, B, C and G: three red-brown courses alternate with three buff ones. The first three above y = 0 are
    red-brown, which are the last rows of the image."""
    buff = [(0.62, rgb("#D9B273"), 0.05), (0.21, rgb("#CCA465"), 0.05), (0.17, rgb("#E2BE84"), 0.04)]
    red = [(0.62, rgb("#A3573F"), 0.07), (0.22, rgb("#924A35"), 0.06), (0.16, rgb("#B1644A"), 0.05)]
    bond = list(B.running(STRIPES, 48, 15))
    x, y = (wall(n, "striped", SMOOTH, bond, p, (0.450, 0.390, 0.300), STRIPES, contrast=0.55, chroma=0.12) for p in (buff, red))
    k = (((np.arange(n) + 0.5) * 48 / n).astype(int) % 6 >= 3)[:, None]
    return {m: np.where(k if x[m].ndim == 2 else k[..., None], y[m], x[m]).astype(np.float32) for m in x}


for name in ("brick_red", "brick_tan", "brick_grey_glazed", "brick_buff"):
    mat(name, "brick", name, B.TILE)
mat("brick_striped", "brick", "brick_striped", STRIPES)
mat("brick_dark", "brick", "brick_dark", B.TILE / 2)


# ---------------------------------------------------------------- concrete and stone

def grooves(n, tile, xs=(), ys=(), width=0.012, depth=0.010, edge=0.004):
    """Straight joints of a panel grid: returns the joint mask and the height in metres."""
    p = (np.arange(n) + 0.5) * tile / n
    d = np.full((n, n), 9.0, np.float32)
    for lines, ax in ((xs, 0), (ys, 1)):
        for l in lines:
            q = np.abs((p - l + tile / 2) % tile - tile / 2).astype(np.float32)
            d = np.minimum(d, q[None, :] if ax == 0 else q[:, None])
    m = np.clip(0.5 - (d - width / 2) / (tile / n), 0, 1)
    return m, -depth * (1 - T.smooth(d, width / 2, width / 2 + edge))


def aggregate(n, tile):
    """Exposed aggregate of the pale precast on Snell Library, Snell Engineering, Cabot and Egan."""
    s = T.scan("acg:Concrete025", 0.62, n, tile, blend=0.12, even_blend=False, flatten=0.2, count=9)
    a = T.retone(s["color"], (0.43, 0.415, 0.392), 0.85, 0.8)
    return a, s["tilt"] * 0.55, T.around(s["rough"], 0.86, 0.8), T.around(s["ao"], 0.93, 0.7)


@maps("concrete_aggregate", 2048)
def concrete_aggregate(n):
    a, t, r, ao = aggregate(n, 3.0)
    return dict(albedo=a, tilt=t, rough=r, ao=ao)


@maps("concrete_panel", 2048)
def concrete_panel(n):
    """The same aggregate in 1.5 m square panels with a smooth rim and sealed joints."""
    tile = 3.0
    a, t, r, ao = aggregate(n, tile)
    m, h = grooves(n, tile, (0, 1.5), (0, 1.5), 0.016, 0.010, 0.006)
    k = np.kron(np.array([[1.0, 0.955], [0.97, 1.02]]), np.ones((n // 2, n // 2)))
    a = a * k[..., None].astype(np.float32)
    a = T.mix(a, rgb("#7B7770") * (1 + 0.05 * T.noise(n, "seal", 4, 200))[..., None], m)
    streak = np.maximum(T.noise(n, "panelstreak", 6, 200, 0.6, (1, 14)), 0)
    a = a * (1 - 0.035 * streak)[..., None]
    return dict(albedo=a, tilt=t * (1 - m)[..., None] + T.tilt(h, tile / n), rough=T.mix(r, 0.7, m), ao=ao * (1 - 0.45 * m))


@maps("concrete_smooth", 2048)
def concrete_smooth(n):
    """Cast concrete: soft vertical streaks, pin holes, no joints, so that it also works on bands, sills and slabs."""
    tile = 3.0
    s = T.scan("acg:Concrete034", 1.1, n, tile, res="2K", blend=0.6, turn=False, side=True, flatten=0.5, count=6)
    a = T.retone(s["color"], (0.462, 0.447, 0.418), 1.15, 1.0)
    cloud, streak = T.noise(n, "cloud", 2, 30, 1.2), T.noise(n, "cstreak", 5, 160, 0.8, (1, 9))
    f1, _, cid = T.cells(n, 110, "holes", 1.0)
    size = np.random.default_rng(5).random(110 * 110)[cid]
    pit = np.clip((0.05 + 0.12 * (size - 0.93) / 0.07 - f1) * 14, 0, 1) * (size > 0.93)
    a = a * np.exp(cloud * 0.030 + streak * 0.022)[..., None] * (1 - 0.55 * pit)[..., None] * (1 + (cloud * 0.003)[..., None] * np.array([1, 0, -1.4], np.float32))
    h = T.grain(n, "sand") * 0.00005 - T.blur(pit, 0.7) * 0.0016
    return dict(albedo=a, tilt=s["tilt"] * 1.1 + T.tilt(h.astype(np.float32), tile / n), rough=np.clip(0.78 + cloud * 0.02 + (s["rough"] - s["rough"].mean()) * 0.6, 0.5, 1), ao=1 - 0.5 * pit)


@maps("concrete_board", 1024)
def concrete_board(n):
    """Board-formed concrete: 150 mm boards that left their grain, small steps and fins."""
    tile, rows = 2.4, 16
    r = T.rng("boards")
    g = T.scan("ph:oak_veneer_01", 1.8, n, 1.8, side=True, want=("color",))["color"]
    grain = T.luma(g)
    grain = (grain - T.blur(grain, 30)) / grain.std()
    s = T.scan("acg:Concrete034", 1.1, n, tile, blend=0.6, turn=False, flatten=0.5)
    y = (np.arange(n) + 0.5) * rows / n
    row = y.astype(int)
    h, tone = np.zeros((n, n), np.float32), np.ones((n, n), np.float32)
    steps, tones = r.normal(0, 0.0011, rows), np.exp(r.normal(0, 0.045, (rows, 2)))
    x = (np.arange(n) + 0.5) / n
    for i in range(rows):
        rr = np.flatnonzero(row == i)
        off = r.integers(n)
        h[rr] = steps[i] + 0.00034 * np.roll(grain, (r.integers(n), off), (0, 1))[rr]
        e = r.random()
        side = ((x - e) % 1.0) < 0.5
        tone[rr] = np.where(side, tones[i, 0], tones[i, 1])
        h[rr] += np.where(side, 0.0004, -0.0004)
    d = np.abs(y - np.round(y))[:, None] * tile / rows
    fin = np.exp(-(d / 0.004) ** 2) * T.smooth(T.noise(n, "fins", 3, 60, 0.7, (6, 1)), -0.6, 0.8)
    h = h + fin * 0.0022
    cloud = T.noise(n, "bcloud", 2, 30, 1.2)
    a = T.retone(s["color"], (0.42, 0.392, 0.340), 1.2, 1.0) * (tone * np.exp(cloud * 0.03) * (1 + fin * 0.05))[..., None]
    a = a * (1 + 0.035 * np.clip(h - h.mean(), -0.001, 0.001) / 0.001)[..., None]
    return dict(albedo=a, tilt=s["tilt"] * 0.8 + T.tilt(h.astype(np.float32), tile / n), rough=np.clip(0.84 + cloud * 0.02, 0.5, 1), ao=T.occlusion(h.astype(np.float32), tile / n, 0.03, 3))


def stone_grain(n, tile, name):
    """Fine grain of a sawn freestone with small pores, and wide soft clouds."""
    g = T.grain(n, name + "g", 0.5) * 0.8 - T.smooth(T.grain(n, name + "p", 0.9), 1.9, 3.0) * 4
    return g, T.noise(n, name + "b", 3, 70, 1.0, (3, 1))


@maps("limestone", 1024)
def limestone(n):
    """Dressed limestone of sills, plinths and portals: plain, without joints."""
    tile = 2.0
    g, b = stone_grain(n, tile, "lime")
    fleck = T.smooth(T.noise(n, "fossil", 60, 300, 0.4, (2, 1)), 1.7, 2.8)
    a = np.array([0.470, 0.436, 0.374], np.float32) * np.exp(g * 0.040 + b * 0.020 + fleck * 0.07)[..., None]
    a = a * (1 + b[..., None] * 0.003 * np.array([1, 0, -1.5], np.float32))
    return dict(albedo=a, tilt=T.tilt(g * 0.00010 + b * 0.0002, tile / n), rough=np.clip(0.80 + g * 0.02 + b * 0.015, 0.5, 1), ao=1.0)


def ashlar(tile, rows, r, lo, hi):
    """Courses of blocks with random lengths that close up at the end of the tile, no joint above another."""
    last = []
    for c in range(rows):
        for _ in range(60):
            w = []
            while sum(w) < tile - lo:
                w.append(r.uniform(lo, hi))
            w = np.array(w) * tile / sum(w)
            x = r.uniform(0, tile) + np.cumsum(np.concatenate(([0], w[:-1])))
            if all(min(abs((a - b + tile / 2) % tile - tile / 2) for b in last) > 0.07 for a in x) if last else True:
                break
        last = list(x)
        for a, b in zip(x, w):
            yield c, a % tile, b


@maps("sandstone_buff", 1024)
def sandstone_buff(n):
    """West Village F: honey-coloured ashlar in 300 mm courses, blocks of 0.4 to 0.95 m."""
    tile, rows = 2.4, 8
    palette = [(0.50, rgb("#DFC292"), 0.045), (0.26, rgb("#D6B27B"), 0.05), (0.12, rgb("#D2AF7C"), 0.04), (0.12, rgb("#E6D0A9"), 0.03)]
    bond = list(ashlar(tile, rows, T.rng("ashlar"), 0.42, 0.95))
    a, t, r, ao, m = B.lay("ashlar", n, tile, bond, tile / rows, 0.008, palette, None, spread=0.05, rough=0.82, rough_var=0.02, recess=0.003, lean=0.004,
                           mortar="#C2B08C", mortar_rough=0.92, edge=0.004)
    g, b = stone_grain(n, tile, "ashlar")
    bed = T.noise(n, "bedding", 8, 120, 0.8, (7, 1))
    a = a * np.exp((g * 0.045 + b * 0.030 + bed * 0.022) * m)[..., None] * (1 + (bed * m)[..., None] * 0.012 * np.array([0.6, 0, -1.6], np.float32))
    return dict(albedo=a, tilt=t + T.tilt(g * 0.00013 + b * 0.0004 + bed * 0.00006, tile / n), rough=np.clip(r + g * 0.02, 0.3, 1), ao=ao)


def granite(n, tile, target, contrast, chroma):
    s = T.scan("acg:Granite002A", 0.5, n, tile, blend=0.12, even_blend=False, flatten=0.1, want=("color",))
    c = T.retone(s["color"], target, contrast, chroma)
    return c, T.luma(c) / T.luma(c).mean() - 1


@maps("granite_grey", 1024)
def granite_grey(n):
    """Flamed grey granite of steps and plinths, with the faint pink of the Snell steps."""
    a, l = granite(n, 1.2, (0.345, 0.335, 0.325), 0.8, 1.6)
    return dict(albedo=a, tilt=T.tilt(T.noise(n, "flame", 40, 400, 0.6) * 0.00022, 1.2 / n), rough=np.clip(0.66 + l * 0.05, 0.3, 1), ao=1.0)


@maps("granite_dark", 1024)
def granite_dark(n):
    """Polished charcoal granite."""
    a, l = granite(n, 1.2, (0.066, 0.066, 0.070), 1.1, 0.8)
    return dict(albedo=a, tilt=T.tilt(T.noise(n, "polish", 6, 60, 1.0) * 0.00003, 1.2 / n), rough=np.clip(0.24 + l * 0.03, 0.12, 1), ao=1.0)


# ---------------------------------------------------------------- cladding

@maps("terracotta_panel", 1024)
def terracotta_panel(n):
    """Terracotta rain screen: 300 x 1200 mm panels with open joints and fine horizontal ribs."""
    tile = 2.4
    palette = [(0.6, rgb("#A3654A"), 0.045), (0.25, rgb("#955A42"), 0.04), (0.15, rgb("#AF7256"), 0.03)]
    a, t, r, ao, m = B.lay("terracotta", n, tile, B.stack(tile, 8, 2), 0.3, 0.009, palette, None, spread=0.03, rough=0.72, rough_var=0.02, recess=0.012, lean=0.003,
                           mortar="#2B211C", mortar_rough=0.9, edge=0.002)
    y = (np.arange(n) + 0.5) * tile / n
    rib = np.sin(2 * np.pi * y / 0.0375)[:, None].astype(np.float32)
    g = T.grain(n, "tcgrain", 0.6)
    a = a * np.exp(g * 0.035 * m)[..., None]
    t[..., 1] += np.cos(2 * np.pi * y / 0.0375)[:, None] * 0.07 * m
    return dict(albedo=a * (1 + rib * 0.012)[..., None], tilt=t + T.tilt(g * 0.00008, tile / n), rough=np.clip(r + g * 0.02, 0.3, 1), ao=ao)


@maps("metal_panel", 1024)
def metal_panel(n):
    """Metal cassettes 1.2 m wide and 3.6 m high. The colour comes from the material; joints are dark and not metallic."""
    tile = 3.6
    m, h = grooves(n, tile, (0, 1.2, 2.4), (0,), 0.012, 0.010, 0.010)
    dent, scuff = T.noise(n, "oilcan", 2, 12, 1.6), T.noise(n, "scuff", 10, 300, 0.7, (1, 5))
    tone = np.repeat(np.array([1.0, 0.965, 0.985], np.float32), [n // 3, n // 3 + 1, n - 2 * (n // 3) - 1])[None, :]
    a = np.repeat((0.97 * tone * np.exp(scuff * 0.004) * (1 - 0.93 * m))[..., None], 3, -1)
    return dict(albedo=a, tilt=T.tilt(h + dent * 0.0006 * (1 - m), tile / n), rough=np.clip(0.93 + scuff * 0.018 + m * 0.3, 0.3, 1), ao=1 - 0.6 * m, metal=1 - m)


@maps("metal_ribbed", 1024)
def metal_ribbed(n):
    """Overcoat of rounded metal ribs 114 mm apart, with a flat bright rail between the panels of 1.6 m. The colour of the material is that of the rail."""
    tile, ribs = 1.6, 14
    y, x = (np.arange(n) + 0.5) * tile / n, np.abs(((np.arange(n) + 0.5) * tile / n + tile / 2) % tile - tile / 2)
    k = np.abs((y * ribs / tile) % 1 - 0.5) / 0.40                                              # 0 on top of a rib, 1 at the edge of the groove
    round_, groove = np.sqrt(np.clip(1 - k * k, 0, 1)), T.smooth(k, 0.86, 1.02)
    rail = np.repeat(np.clip(0.5 - (x - 0.017) / (tile / n), 0, 1)[None, :], n, 0).astype(np.float32)
    slot = np.repeat((T.smooth(x, 0.017, 0.019) * (1 - T.smooth(x, 0.021, 0.026)))[None, :], n, 0).astype(np.float32)      # shadow beside the rail
    rows = lambda v: np.repeat(np.asarray(v, np.float32)[:, None], n, 1)
    h = rows(round_ * 0.020) * (1 - rail) + 0.022 * rail
    scuff, tone = T.noise(n, "ribscuff", 8, 300, 0.7, (6, 1)), T.noise(n, "ribtone", 1, 6, 1.4)
    dark = 1 - (1 - (1 - 0.62 * rows(groove)) * (1 - 0.5 * slot)) * (1 - rail)
    a = np.repeat(((0.63 + 0.33 * rail) * dark * np.exp(scuff * 0.010 + tone * 0.012))[..., None], 3, -1)
    return dict(albedo=a, tilt=T.tilt(h, tile / n) * 0.8, rough=np.clip(0.90 + scuff * 0.02 + rows(groove) * 0.1, 0.3, 1), ao=1 - (1 - rail) * np.maximum(0.62 * rows(groove), 0.5 * slot),
                metal=1 - 0.6 * (1 - rail) * rows(groove))


@maps("stucco_cream", 1024)
def stucco_cream(n):
    """Sand-finished render."""
    tile = 2.0
    s, w = T.grain(n, "sandfloat", 0.75), T.noise(n, "trowel", 3, 50, 1.1)
    a = np.array([0.665, 0.590, 0.455], np.float32) * np.exp(np.minimum(s, 1.5) * 0.045 + w * 0.018)[..., None]
    return dict(albedo=a, tilt=T.tilt(np.maximum(s, -0.8) * 0.00030 + w * 0.0005, tile / n), rough=np.clip(0.91 + s * 0.015, 0.5, 1), ao=np.clip(0.97 + s * 0.02, 0, 1))


# ---------------------------------------------------------------- roofs

@maps("roof_membrane", 1024)
def roof_membrane(n):
    """Pale welded roofing sheet, 3 m wide, with dried puddles."""
    tile = 3.0
    p = (np.arange(n) + 0.5) * tile / n
    seam = np.exp(-((p - 0.10) / 0.004) ** 2)[None, :].astype(np.float32)
    lap = ((p > 0.02) & (p < 0.10))[None, :]
    w, g = T.noise(n, "ponds", 1, 14, 1.4), T.grain(n, "grit", 0.6)
    ring = np.exp(-((w - 0.5) / 0.10) ** 2)
    a = np.array([0.455, 0.455, 0.445], np.float32) * (np.exp(-0.07 * T.smooth(w, 0.2, 1.4) + g * 0.03 - ring * 0.05) * (1 - 0.35 * seam))[..., None]
    a = a * (1 + 0.03 * lap)[..., None]
    h = T.blur(np.broadcast_to(np.where(lap, 0.0015, 0.0), (n, n)).astype(np.float32), 0.8) + g * 0.00006 + T.noise(n, "wrinkle", 2, 25, 1.3) * 0.0012
    return dict(albedo=a, tilt=T.tilt(h, tile / n), rough=np.clip(0.70 + g * 0.02 + T.smooth(w, 0, 1) * 0.06, 0.3, 1), ao=1 - 0.2 * seam * np.ones((n, n), np.float32))


@maps("roof_gravel", 1024, albedo="astc8x8", orm="astc8x8")
def roof_gravel(n):
    s = T.scan("acg:Gravel035", 0.95, n, 2.0, blend=0.12, even_blend=False, flatten=0.3)
    return dict(albedo=T.retone(s["color"], (0.255, 0.248, 0.232), 0.85, 0.6), tilt=s["tilt"] * 0.8, rough=T.around(s["rough"], 0.88, 0.6), ao=T.around(s["ao"], 0.88))


def lapped(n, tile, rows, bond, name, palette, spread, step, gap, granules):
    """Overlapping roof units: every course is thicker at its lower edge and throws a line of shade on the next one."""
    a, t, r, ao, m = B.lay(name, n, tile, bond, tile / rows, gap, palette, None, spread=spread, rough=0.9, rough_var=0.03, recess=0.0015, lean=0.010,
                           mortar="#1B1A19", mortar_rough=0.95, edge=0.001)
    y = (np.arange(n) + 0.5) * rows / n % 1.0
    t[..., 1] += step / (tile / rows) * m                    # the face leans out towards its lower edge
    shade = T.smooth(1 - y, 0.90, 1.0)[:, None]              # shade at the top of a course, under the one above
    g = T.grain(n, name + "grit", 0.5)
    tint = np.dstack([T.grain(n, name + "grit" + c, 0.5) for c in "rgb"]) * granules * 0.25
    a = a * np.exp((g * granules)[..., None] + tint * m[..., None]) * (1 - 0.35 * shade)[..., None]
    return a, t + T.tilt(g * 0.0006 * granules, tile / n), np.clip(r + g * 0.02, 0.3, 1), ao * (1 - 0.45 * shade), m


@maps("roof_shingle", 1024)
def roof_shingle(n):
    """Charcoal asphalt shingles with a 143 mm exposure and random tab widths."""
    rows, tile = 14, 2.0
    palette = [(0.45, rgb("#45433F"), 0.09), (0.30, rgb("#383634"), 0.08), (0.25, rgb("#55514B"), 0.08)]
    a, t, r, ao, _ = lapped(n, tile, rows, list(ashlar(tile, rows, T.rng("tabs"), 0.13, 0.32)), "shingle", palette, 0.05, 0.004, 0.004, 0.20)
    return dict(albedo=a, tilt=t, rough=r, ao=ao)


@maps("roof_slate", 1024)
def roof_slate(n):
    """Mixed grey and purple slate with a 200 mm exposure."""
    rows, tile = 12, 2.4
    palette = [(0.42, rgb("#5B5F63"), 0.09), (0.26, rgb("#4B4E53"), 0.08), (0.18, rgb("#625E65"), 0.07), (0.14, rgb("#5D6560"), 0.07)]
    a, t, r, ao, m = lapped(n, tile, rows, list(ashlar(tile, rows, T.rng("slates"), 0.19, 0.31)), "slate", palette, 0.06, 0.006, 0.003, 0.05)
    cleft = T.noise(n, "cleft", 12, 200, 0.9, (3, 1))
    return dict(albedo=a * np.exp(cleft * 0.035 * m)[..., None], tilt=t + T.tilt(cleft * 0.00028, tile / n) * m[..., None], rough=np.clip(r - 0.22 + cleft * 0.03, 0.3, 1), ao=ao)


@maps("roof_copper", 1024)
def roof_copper(n):
    """Weathered copper with standing seams every 500 mm."""
    tile = 2.0
    s = T.scan("acg:Metal058C", 2.0, n, tile, flatten=0.5)
    a = T.retone(s["color"], (0.225, 0.375, 0.310), 0.85, 0.35)
    p = (np.arange(n) + 0.5) * tile / n
    d = np.abs((p + 0.25) % 0.5 - 0.25)
    rib = np.broadcast_to((0.022 * T.smooth(-d, -0.014, -0.005))[None, :], (n, n)).astype(np.float32)
    streak = np.maximum(T.noise(n, "custreak", 5, 200, 0.6, (1, 12)), 0)
    a = T.mix(a, rgb("#5B4632"), np.clip(streak * 0.12 + T.smooth(T.noise(n, "bare", 4, 80, 1.0, (1, 3)), 1.5, 2.6) * 0.5, 0, 0.7))
    return dict(albedo=a, tilt=T.tilt(rib + T.noise(n, "cudent", 2, 20, 1.4) * 0.0008, tile / n), rough=np.clip(0.66 + (s["rough"] - s["rough"].mean()), 0.3, 1),
                ao=T.occlusion(rib, tile / n, 0.05, 0.8), metal=0.0)


# ---------------------------------------------------------------- what hangs behind closed windows
# Used by materials of the buildings (Tools/campus/styles.py). Both are nearly white and get their colour there. No normal maps: the glass in
# front of them is what shines, and it is flat.

@maps("blind_slats", 1024)
def blind_slats(n):
    """A drawn blind of 25 mm slats: each one shades the next, two cords in every tile of 1.28 m, and some slats hang a little askew."""
    r, y, x = T.rng("slats"), (np.arange(n) + 0.5) / n, (np.arange(n) + 0.5) / n
    hang = T.noise(n, "slathang", 1, 5, 1.2, (1, 3)) * 0.10
    p = y[:, None] * 50 + hang
    i, f = np.floor(p).astype(int) % 50, p % 1.0
    each = r.normal(0, 1, 50)
    a = (1.05 - 0.17 * f - 0.46 * np.exp(-((f - 0.96) / 0.075) ** 2)) * (1 + 0.035 * each[i])
    # Where a slat has turned a little, the dark of the room shows as a line below it.
    a *= 1 - 0.30 * (each[i] > 1.3) * T.smooth(f, 0.80, 0.90)
    d = np.abs((x * 2 + 0.75) % 1.0 - 0.5) * 0.64
    a *= (1 - 0.22 * np.exp(-(d / 0.0022) ** 2) - 0.05 * np.exp(-(d / 0.009) ** 2))[None, :]
    a *= np.exp(T.noise(n, "slatdust", 1, 12, 1.0) * 0.02 + T.grain(n, "slatgrain", 0.8) * 0.006)
    return dict(albedo=(np.clip(a * 0.80, 0, 1)[..., None] * np.array([1.0, 0.995, 0.98])).astype(np.float32))


@maps("curtain_folds", 1024)
def curtain_folds(n):
    """A curtain with the light on behind it, for the glow of a window: folds of 8 to 16 cm. Cloth that is seen edge on lets less through, and
    what comes through is warmer."""
    r, x, y = T.rng("folds"), (np.arange(n) + 0.5) / n, (np.arange(n) + 0.5) / n
    # The folds lean a little from the rail to the hem.
    u = x[None, :] + 0.006 * np.sin(2 * np.pi * (y[:, None] + 0.2)) + 0.004 * np.sin(2 * np.pi * (2 * y[:, None] + x[None, :]))
    slope = np.zeros((n, n))
    for k, w in ((9, 0.5), (11, 0.8), (13, 1.0), (16, 0.8), (21, 0.45), (29, 0.25)):
        slope += w * np.cos(2 * np.pi * (k * u + r.random()))
    thick = np.sqrt(1 + (slope * 1.15) ** 2)
    weave = T.noise(n, "weave", 120, None, 0.0, (1, 2)) * 0.012 + T.noise(n, "clothlight", 1, 4, 1.4) * 0.06
    t = np.exp(-0.42 * (thick - 1) + weave)
    a = np.stack([t ** 0.9, t, t ** 1.18], -1)
    return dict(albedo=np.clip(a * 0.93, 0, 1).astype(np.float32))


for name, tag, tile in (("concrete_smooth", "concrete", 3.0), ("concrete_board", "concrete", 2.4), ("concrete_panel", "concrete", 3.0), ("concrete_aggregate", "concrete", 3.0),
                        ("limestone", "concrete", 2.0), ("sandstone_buff", "concrete", 2.4), ("granite_grey", "concrete", 1.2), ("granite_dark", "concrete", 1.2),
                        ("terracotta_panel", "tile", 2.4), ("stucco_cream", "concrete", 2.0), ("roof_membrane", "plastic", 3.0), ("roof_gravel", "dirt", 2.0),
                        ("roof_shingle", "asphalt", 2.0), ("roof_slate", "concrete", 2.4), ("roof_copper", "metal", 2.0)):
    mat(name, tag, name, tile)
mat("metal_panel_silver", "metal", "metal_panel", 3.6, (0.620, 0.630, 0.640), rough=0.42, metal=0.85)
mat("metal_panel_bronze", "metal", "metal_panel", 3.6, (0.240, 0.168, 0.108), rough=0.46, metal=0.80)
mat("metal_panel_dark", "metal", "metal_panel", 3.6, (0.046, 0.048, 0.052), rough=0.50, metal=0.35)
mat("metal_ribbed", "metal", "metal_ribbed", 1.6, (0.560, 0.590, 0.618), rough=0.46, metal=0.40)       # lab wing of ISEC, measured on photographs
mat("metal_ribbed_dark", "metal", "metal_ribbed", 1.6, (0.300, 0.322, 0.345), rough=0.46, metal=0.40)  # the same in front of windows, where the ribs stand apart
mat("metal_fin_bronze", "metal", "paint", 0.5, (0.360, 0.250, 0.155), rough=0.46, metal=0.85)       # ISEC, measured on photographs
mat("window_frame_dark", "metal", None, None, "#2B2D30", rough=0.42, metal=0.30)
mat("window_frame_white", "metal", None, None, "#D9D9D4", rough=0.45, metal=0.0)
mat("window_frame_bronze", "metal", None, None, "#54402F", rough=0.42, metal=0.60)

# Glass is parameters only. baseColor is the tint of what lies behind, its alpha the share that the pane itself hides.
mat("glass_clear", "glass", None, None, (0.92, 0.97, 0.95), 0.04, rough=0.03, flags=["glass"], average=(0.06, 0.065, 0.065))
mat("glass_tinted", "glass", None, None, (0.35, 0.46, 0.45), 0.10, rough=0.03, flags=["glass"], average=(0.05, 0.065, 0.065))
mat("glass_frosted", "glass", None, None, (0.85, 0.90, 0.90), 0.55, rough=0.50, flags=["glass"], average=(0.45, 0.48, 0.48))
mat("glass_opaque", "glass", None, None, (0.030, 0.040, 0.046), rough=0.06, flags=["noSnow"])
