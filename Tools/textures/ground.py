"""Roads, paving, lawns, courts, ice and track.

Everything underfoot is 2048 pixels wide, comes from photographed surfaces and carries its height in metres. Paving is laid
unit by unit from whole photographed units, half of each joint included (brickwork.cut_units and pave).
"""
import numpy as np

import brickwork as B
import plants as P
import texlib as T
from facade import granite, grooves
from registry import maps, mat

rgb = T.rgb
ALL = ("color", "tilt", "rough", "ao", "height")


def under(h, tile, radius, strength):
    return T.occlusion(h.astype(np.float32), tile / h.shape[0], radius, strength)


# ---------------------------------------------------------------- asphalt

def asphalt_base(n, tile, target, contrast=0.75, seed="asphalt"):
    s = T.scan("ph:asphalt_pit_lane", 2.0, n, tile, seed=seed, blend=0.3, flatten=0.25)
    return T.retone(s["color"], target, contrast, 0.35), s["tilt"] * 1.2


def fresh(n, tile, target, seed):
    """Dense dark asphalt: stones of 5 to 10 mm in their binder."""
    s = T.scan("ph:asphalt_track", 2.0, n, tile, "2K", seed=seed, blend=0.25, flatten=0.3, want=ALL)
    l = T.luma(s["color"])
    l = np.clip(l / l.mean(), 0.2, 4) ** 0.62
    return np.asarray(target, np.float32) * (l / l.mean())[..., None], s


def calm(a, n, tile, keep, metres=0.09):
    """Takes soft blotches wider than a hand out of a colour. Seen flat along the ground they stretch into waves, and a street looks like water."""
    b = T.blur(T.luma(a), metres / tile * n)
    return a * ((b / b.mean()) ** (keep - 1))[..., None]


@maps("asphalt", 2048)
def asphalt(n):
    """Streets in good order: black binder, stones worn free, faint wheel tracks and drips."""
    tile = 3.0
    a, s = fresh(n, tile, (0.0560, 0.0550, 0.0535), "fresh")
    big = T.luma(T.scan("ph:asphalt_04", 4.0, n, 4.0, "2K", want=("color",))["color"])
    big = T.blur(big, 5) / big.mean()
    w = T.noise(n, "roadwide", 1, 10, 1.2)
    drip = T.smooth(T.noise(n, "drips", 7, 60, 1.0), 2.3, 3.2)
    a = calm(a * (big ** 0.9)[..., None], n, tile, 0.35) * (np.exp(w * 0.03) * (1 - 0.35 * drip))[..., None]
    return dict(albedo=a, tilt=s["tilt"] * 1.1, height=s["height"] * 1.1 + w * 0.0008, rough=np.clip(T.around(s["rough"], 0.86, 0.6) - 0.18 * drip, 0.4, 1), ao=T.around(s["ao"], 0.94, 0.9))


def meander(n, seed, along, at, wander, width):
    """A line across the whole tile that wanders and closes up at the seam. Returns 1 on the line."""
    t = np.arange(n) / n
    r = T.rng(seed)
    f = at + sum(wander / k ** 1.1 * np.sin(2 * np.pi * (k * t + r.random())) for k in range(1, 14))
    f = f + 0.0016 * T.noise(n, seed, 20, 200, 0.6)[0]
    slope = np.gradient(f) * n
    p = np.arange(n)[:, None] / n
    d = np.abs((p - f[None, :] + 0.5) % 1.0 - 0.5) / np.sqrt(1 + slope ** 2)[None, :]
    w = width * (1 + 0.35 * T.noise(n, seed + "w", 6, 60, 0.6)[0])
    m = T.smooth(w[None, :] - d, -0.4 / n, 1.2 / n).astype(np.float32)
    return m if along == "u" else m.T


@maps("asphalt_worn", 2048)
def asphalt_worn(n):
    """Old street surface: bleached stones in a grey binder, hairline cracks, repairs that differ by a shade. Nothing stands out,
    because a street shows this tile many times over; fresh repairs are laid on it as pieces of asphalt edged with asphalt_tar."""
    tile = 4.0
    s = T.scan("ph:asphalt_04", 4.0, n, tile, "2K", flatten=0.5, want=ALL)
    a = calm(T.retone(s["color"], (0.122, 0.119, 0.111), 1.3, 0.5), n, tile, 0.3)
    crack = np.zeros((n, n), np.float32)
    for name, axis, at, sway, width in (("hair1", "u", 0.31, 0.050, 0.0016), ("hair2", "v", 0.66, 0.060, 0.0014), ("hair3", "v", 0.12, 0.045, 0.0011)):
        c = meander(n, name, axis, at, sway, width)
        crack = np.maximum(crack, c * T.smooth(T.noise(n, name + "gap", 1, 9, 0.8), -0.3, 0.5))
    w = T.noise(n, "wornwide", 2, 16, 1.2)
    h = s["height"] * (1 - 0.7 * crack) - 0.004 * T.blur(crack, 0.8)
    return dict(albedo=a * (np.exp(w * 0.03) * (1 - 0.5 * crack))[..., None], tilt=s["tilt"] + T.tilt((-0.004 * T.blur(crack, 0.8)).astype(np.float32), tile / n), height=h,
                rough=np.clip(T.around(s["rough"], 0.90, 0.5), 0.3, 1), ao=T.around(s["ao"], 0.92, 1.0) * (1 - 0.35 * crack))


def coated(n, color, seed):
    """Coloured lane surfacing on asphalt: dull with road dust, worn through on the tips of the stones, more so where tyres turn."""
    tile = 3.0
    s = T.scan("ph:asphalt_02", 3.0, n, tile, "2K", seed=seed, count=4, blend=0.3, flatten=0.5, want=ALL)
    road = T.retone(s["color"], (0.085, 0.083, 0.078), 0.9, 0.5)
    h = s["height"] - T.blur(s["height"], 0.02 / tile * n)                     # tips of single stones, not the dips of the road
    h /= h.std()
    w = T.noise(n, seed + "w", 1, 14, 1.1)
    bare = T.smooth(h * 0.75 + w * 0.22 + 0.55 * T.noise(n, seed + "f", 60, 400, 0.3), 0.75, 2.0) * 0.8
    l = T.luma(s["color"])
    a = np.asarray(color, np.float32) * (np.clip(l / l.mean(), 0.6, 2.5) ** 0.75 * np.exp(w * 0.03 - 0.10 * np.maximum(T.noise(n, seed + "d", 3, 60, 1.0), 0)))[..., None]
    return dict(albedo=calm(T.mix(a, road, bare), n, tile, 0.5), tilt=s["tilt"] * (0.75 + 0.25 * bare)[..., None], height=s["height"], rough=np.clip(0.80 + 0.10 * bare, 0, 1), ao=T.around(s["ao"], 0.93, 0.8))


@maps("world_bus_lane_red", 1024)
def world_bus_lane_red(n):
    return coated(n, (0.215, 0.066, 0.049), "busred")


@maps("world_bike_green", 1024)
def world_bike_green(n):
    return coated(n, (0.068, 0.205, 0.100), "bikegreen")


def marking(n, target, seed):
    """Thermoplastic paint, chipped and cracked down to the road. The road shows in the texture itself, so it needs no alpha."""
    tile = 2.0
    road, t = asphalt_base(n, tile, (0.058, 0.057, 0.055), 0.8, "marking")
    f1, f2, _ = T.cells(n, 9, seed, 1.0, 0.03)
    patch = T.noise(n, seed + "m", 2, 16, 1.0)
    craze = np.exp(-((f2 - f1) / 0.016) ** 2) * T.smooth(patch, -0.3, 0.8)
    chip = T.smooth(T.noise(n, seed + "c", 50, 400, 0.35) + 0.75 * patch, 2.1, 2.7)
    bare = np.clip(craze * 0.8 + chip, 0, 1)
    dirt, g = T.noise(n, seed + "d", 2, 120, 1.0), T.grain(n, seed + "g", 0.5)
    paint = np.asarray(target, np.float32) * np.exp(-0.10 * np.maximum(dirt, 0) - 0.03 + g * 0.03)[..., None]
    h = T.blur(1 - bare, 0.8) * 0.0018
    return dict(albedo=T.mix(paint, road, bare), tilt=t * (0.45 + 0.55 * bare)[..., None] + T.tilt(h, tile / n), rough=np.clip(0.62 + 0.26 * bare + g * 0.02, 0.3, 1), ao=1 - 0.2 * bare)


@maps("road_marking_white", 1024)
def road_marking_white(n):
    return marking(n, (0.66, 0.655, 0.62), "mw")


@maps("road_marking_yellow", 1024)
def road_marking_yellow(n):
    return marking(n, (0.62, 0.345, 0.035), "my")


# ---------------------------------------------------------------- paving

CLAY = dict(size=2.16, pitch=(0.216, 0.108), window=0.15, level=-0.6, erode=0.006)     # double_brick_floor: old clay pavers
CEMENT = dict(size=2.0, pitch=(0.2, 0.1), keep=0.7)                                              # brick_pavement_04: concrete pavers
RED = [(0.45, (0.245, 0.107, 0.076), 0.09), (0.30, (0.180, 0.086, 0.066), 0.08), (0.20, (0.098, 0.060, 0.051), 0.09), (0.05, (0.320, 0.165, 0.118), 0.05)]


def walk(n, name, places, units, palette, joint, cell=(0.2032, 0.1016), dirt=0.05, **k):
    """Paving with a little grime that gathers in the joints and low spots."""
    tile = 12 * 0.2032
    q = B.pave(name, n, tile, places, cell, units, palette, joint, **k)
    w = T.noise(n, name + "dirt", 2, 60, 1.0)
    a = q["albedo"] * (np.exp(w * dirt) * (1 - 0.22 * T.blur(1 - q["mask"], 5)))[..., None]
    return dict(albedo=a, tilt=q["tilt"], height=q["height"], rough=np.clip(q["rough"], 0.3, 1), ao=np.clip(q["ao"] * under(q["height"], tile, 0.010, 0.5), 0.25, 1))


@maps("brick_paver_red", 2048)
def brick_paver_red(n):
    """Campus walks: 102 x 203 mm clay pavers in running bond, sanded joints, worn edges, a fifth of them nearly black."""
    return walk(n, "paver", B.rows(12 * 0.2032, 0.2032, 0.1016), B.cut_units("ph:double_brick_floor", **CLAY), RED, (0.098, 0.083, 0.064))


@maps("brick_paver_herringbone", 2048)
def brick_paver_herringbone(n):
    """The same pavers in 90 degree herringbone."""
    return walk(n, "herring", B.herringbone(12 * 0.2032, 0.1016), B.cut_units("ph:double_brick_floor", **CLAY), RED, (0.098, 0.083, 0.064))


@maps("world_brick_tile_dark", 2048)
def world_brick_tile_dark(n):
    """Dark brown pavers in running bond."""
    palette = [(0.5, (0.112, 0.056, 0.040), 0.08), (0.3, (0.078, 0.044, 0.034), 0.08), (0.2, (0.058, 0.040, 0.034), 0.07)]
    return walk(n, "darkpaver", B.rows(12 * 0.2032, 0.2032, 0.1016), B.cut_units("ph:double_brick_floor", **CLAY), palette, (0.075, 0.066, 0.053))


@maps("world_paver_dark", 2048)
def world_paver_dark(n):
    """Charcoal concrete pavers of 100 x 200 mm with visible grit, some faded to grey."""
    palette = [(0.5, (0.092, 0.092, 0.095), 0.07), (0.3, (0.070, 0.070, 0.073), 0.07), (0.2, (0.135, 0.133, 0.131), 0.06)]
    return walk(n, "charcoal", B.rows(12 * 0.2032, 0.2032, 0.1016), B.cut_units("ph:brick_pavement_04", **CEMENT), palette, (0.060, 0.056, 0.050), chroma=0.2, uneven=0.0008, tip=0.006)


@maps("world_paver_light", 2048)
def world_paver_light(n):
    """Warm light grey concrete pavers in herringbone."""
    palette = [(0.5, (0.385, 0.365, 0.325), 0.05), (0.3, (0.335, 0.318, 0.285), 0.05), (0.2, (0.435, 0.405, 0.350), 0.04)]
    return walk(n, "lightpaver", B.herringbone(12 * 0.2032, 0.1016), B.cut_units("ph:brick_pavement_04", **CEMENT), palette, (0.200, 0.184, 0.155), chroma=0.3, uneven=0.0008, tip=0.006)


@maps("paver_grey", 2048)
def paver_grey(n):
    """Concrete slabs of 610 x 305 mm in running bond with a fine exposed grit."""
    tile = 4 * 0.6096
    palette = [(0.5, (0.300, 0.295, 0.282), 0.05), (0.25, (0.255, 0.252, 0.243), 0.05), (0.25, (0.345, 0.338, 0.320), 0.05)]
    a, t, r, ao, m = B.lay("pavergrey", n, tile, B.running(tile, 8, 4), 0.3048, 0.005, palette, None, spread=0.03, rough=0.84, rough_var=0.02, recess=0.003, lean=0.004,
                           mortar="#57534C", mortar_rough=0.96, edge=0.003)
    s = T.scan("acg:Concrete025", 0.55, n, tile, seed="pg", blend=0.12, even_blend=False, flatten=0.1, count=9, want=ALL)
    l = T.luma(s["color"])
    l = (l / l.mean()) ** 0.7
    w = T.noise(n, "slabdirt", 2, 40, 1.1)
    h = s["height"] * 0.3 * m - 0.004 * T.blur(1 - m, 1.0)
    return dict(albedo=a * (T.mix(1.0, l, m) * np.exp(w * 0.05))[..., None], tilt=t + s["tilt"] * (0.32 * m)[..., None], height=h, rough=r, ao=ao)


@maps("concrete_sidewalk", 2048)
def concrete_sidewalk(n):
    """Broom-finished slabs of 1.5 m with tooled joints and a smooth frame. Each slab has its own tone; gum, rust, water marks,
    a hairline crack across one slab and grime along the joints."""
    tile = 3.0
    s = T.scan("ph:brushed_concrete_03", 0.8, n, tile, "2K", blend=0.6, turn=False, flatten=0.1, count=6, want=ALL)
    m, h = grooves(n, tile, (0, 1.5), (0, 1.5), 0.008, 0.008, 0.006)
    frame, _ = grooves(n, tile, (0, 1.5), (0, 1.5), 0.11, 0.0, 0.004)
    near, _ = grooves(n, tile, (0, 1.5), (0, 1.5), 0.05, 0.0, 0.004)
    k = np.kron(np.array([[1.03, 0.90], [0.95, 1.06]]), np.ones((n // 2, n // 2))).astype(np.float32)
    w, g = T.noise(n, "walk", 2, 40, 1.1), T.grain(n, "walkg", 0.6)
    broom = T.luma(s["color"])
    broom = (broom / T.blur(broom, 12)).astype(np.float32)
    stain = T.luma(T.scan("ph:concrete_floor_02", 2.0, n, tile, "2K", blend=0.5, count=4, want=("color",))["color"])
    stain = T.blur(stain, 1.5) / stain.mean()
    a = np.array([0.318, 0.306, 0.280], np.float32) * (np.clip(broom, 0.5, 1.6) ** (0.45 * (1 - 0.6 * frame)) * np.clip(stain, 0.3, 2) ** 0.22 * k * np.exp(w * 0.045 + g * 0.03))[..., None]
    f1, _, cid = T.cells(n, 9, "gum", 1.0)
    r = np.random.default_rng(3).random(81)[cid]
    gum = np.clip((0.038 * (0.6 + r) - f1 * (1 + 0.12 * T.noise(n, "gumedge", 20, 200))) * 60, 0, 1) * (r > 0.55)
    rust = T.smooth(T.noise(n, "walkrust", 3, 60, 1.0), 2.1, 3.2) * 0.5
    crack = meander(n, "walkcrack", "v", 0.22, 0.020, 0.0008)
    crack[n // 2:] = 0
    a = T.mix(a, a * np.array([0.95, 0.72, 0.48], np.float32), rust)
    a = a * ((1 - 0.50 * gum) * (1 - 0.55 * m) * (1 - 0.12 * T.blur(near, 14)) * (1 - 0.55 * crack))[..., None]
    h = h + g * 0.00004 - 0.0015 * T.blur(crack, 0.7) + s["height"] * 0.6 * (1 - 0.75 * frame) + 0.0008 * gum
    return dict(albedo=a, tilt=s["tilt"] * (0.70 * (1 - 0.75 * frame) * (1 - m) * (1 - gum))[..., None] + T.tilt((h - s["height"] * 0.6 * (1 - 0.75 * frame)).astype(np.float32), tile / n), height=h,
                rough=np.clip(0.88 - 0.05 * frame - 0.14 * gum + g * 0.015, 0.4, 1), ao=1 - 0.45 * np.maximum(m, 0.6 * crack))


@maps("cobblestone", 2048)
def cobblestone(n):
    """Old granite setts, rounded by wheels, with gritty joints. Two metres of a photographed street."""
    s = T.scan("ph:cobblestone_floor_08", 2.0, n, 2.0, "2K", flatten=1.2, want=ALL)
    return dict(albedo=T.retone(s["color"], (0.225, 0.208, 0.182), 1.0, 0.85), tilt=s["tilt"], height=s["height"], rough=T.around(s["rough"], 0.76, 1.0), ao=T.around(s["ao"], 0.80, 1.0))


@maps("granite_setts", 2048)
def granite_setts(n):
    """Close-set sawn granite setts, 2.5 m of a photographed square."""
    s = T.scan("ph:cobblestone_pavement", 2.5, n, 2.5, "2K", flatten=1.5, want=ALL)
    return dict(albedo=T.retone(s["color"], (0.175, 0.162, 0.145), 1.0, 0.7), tilt=s["tilt"], height=s["height"], rough=T.around(s["rough"], 0.80, 1.0), ao=T.around(s["ao"], 0.88, 1.0))


def kerb(n, target, seed):
    """Split grey granite as Boston sets it: crystals of 3 to 8 mm, a rough face, tyre rub and rain streaks."""
    tile = 2.0
    s = T.scan("acg:Granite002A", 0.5, n, tile, "2K", seed=seed, blend=0.12, even_blend=False, flatten=0.1, want=("color",))
    a = T.retone(s["color"], target, 1.15, 0.8)
    l = T.luma(a) / T.luma(a).mean() - 1
    split, chip = T.noise(n, seed + "split", 5, 90, 1.25), T.noise(n, seed + "chip", 40, 400, 0.6)
    rub, dirt = T.smooth(T.noise(n, seed + "rub", 3, 200, 0.7, (9, 1)), 1.4, 2.6), T.noise(n, seed + "dirt", 2, 40, 1.1)
    h = (split * 0.0016 + chip * 0.00022).astype(np.float32)
    a = a * (np.exp(split * 0.035 - 0.10 * np.maximum(dirt, 0)) * (1 - 0.45 * rub))[..., None]
    return dict(albedo=a, tilt=T.tilt(h, tile / n), height=h, rough=np.clip(0.80 + l * 0.05 - 0.1 * rub, 0.3, 1), ao=under(h, tile, 0.05, 3))


@maps("granite_curb", 2048)
def granite_curb(n):
    return kerb(n, (0.232, 0.227, 0.219), "split")


@maps("tactile_yellow", 1024)
def tactile_yellow(n):
    """Truncated domes: 610 mm plate, 61 mm pitch, 23 mm at the base, 5 mm high."""
    tile = 0.6096
    p = ((np.arange(n) + 0.5) * 10 / n) % 1.0 - 0.5
    d = np.hypot(p[None, :], p[:, None]).astype(np.float32) * tile / 10
    dome = 0.005 * (1 - T.smooth(d, 0.0062, 0.0118))
    m, h = grooves(n, tile, (0,), (0,), 0.003, 0.004, 0.002)
    w, g = T.noise(n, "tact", 4, 200, 0.5), T.grain(n, "tactg", 0.7)
    grime = np.clip(0.16 + 0.07 * w + 0.22 * np.exp(-((d - 0.0125) / 0.0035) ** 2), 0, 0.6) * T.smooth(d, 0.006, 0.0125)
    a = np.array([0.640, 0.375, 0.030], np.float32) * np.exp(g * 0.025)[..., None]
    a = T.mix(a, rgb("#5E5646"), np.clip(grime + m * 0.8, 0, 0.9))
    return dict(albedo=a, tilt=T.tilt(dome + h + g * 0.00003, tile / n), rough=np.clip(0.62 + grime * 0.4 + g * 0.02, 0.3, 1), ao=T.occlusion(dome, tile / n, 0.02, 1.5) * (1 - 0.4 * m))


# ---------------------------------------------------------------- soft ground

# kind, share, size in metres, [(weight, face, ends, veins, back)]
FALLEN = [("maple", 0.26, (0.070, 0.105), [(0.16, (0.330, 0.095, 0.026), (0.440, 0.210, 0.036), (0.250, 0.048, 0.022), (0.420, 0.205, 0.060)), (0.10, (0.225, 0.042, 0.024), (0.320, 0.100, 0.030), (0.150, 0.026, 0.020), (0.310, 0.115, 0.052)),
                                           (0.18, (0.420, 0.245, 0.045), (0.450, 0.310, 0.060), (0.330, 0.130, 0.028), (0.450, 0.330, 0.100)), (0.56, (0.180, 0.098, 0.050), (0.235, 0.140, 0.066), (0.118, 0.062, 0.034), (0.280, 0.180, 0.095))]),
          ("oak", 0.44, (0.080, 0.130), [(0.35, (0.205, 0.098, 0.045), (0.265, 0.142, 0.062), (0.135, 0.060, 0.030), (0.340, 0.210, 0.112)), (0.40, (0.150, 0.080, 0.043), (0.200, 0.115, 0.058), (0.098, 0.050, 0.029), (0.275, 0.178, 0.102)),
                                         (0.25, (0.260, 0.158, 0.077), (0.310, 0.200, 0.096), (0.185, 0.102, 0.050), (0.375, 0.262, 0.142))]),
          ("elm", 0.30, (0.042, 0.080), [(0.25, (0.390, 0.280, 0.052), (0.350, 0.285, 0.060), (0.330, 0.185, 0.038), (0.440, 0.340, 0.115)), (0.40, (0.275, 0.180, 0.060), (0.300, 0.212, 0.070), (0.195, 0.108, 0.040), (0.355, 0.265, 0.115)),
                                         (0.35, (0.205, 0.128, 0.060), (0.245, 0.165, 0.078), (0.138, 0.080, 0.042), (0.300, 0.212, 0.110))])]


def litter(n, tile, count, seed, clover=()):
    """Clover patches [(x, y, radius, leaves)] in metres and fallen leaves over them, as seen from above."""
    r, s = T.rng(seed), P.Sheet(n, wrap=True, ss=1)
    for x, y, rad, k in clover:
        for _ in range(k):
            q, a = rad * r.random() ** 0.62, r.random() * 2 * np.pi
            z, green = r.uniform(0.015, 0.027) / tile, np.array((0.082, 0.124, 0.036)) * np.exp(r.normal(0, 0.16))
            cx, cy, d = (x + np.cos(a) * q) / tile, (y + np.sin(a) * q * 0.8) / tile, r.random() * 2 * np.pi
            s.leaf(P.template("clover", int(r.integers(3))), cx - np.sin(d) * z / 2, cy - np.cos(d) * z / 2, d, z, P.look(r, green, green * 0.8, None, green * 1.7 + 0.02, vein_k=0.55, rough=0.7, spread=0.05),
                   r.normal(0, 0.35), r.normal(0, 0.35), 0, 0.15, 0, 0.35, r.uniform(0.7, 1.0))
    names, share = [f[0] for f in FALLEN], np.array([f[1] for f in FALLEN])
    for _ in range(count):
        kind, _, (lo, hi), palette = FALLEN[r.choice(len(names), p=share / share.sum())]
        k = np.array([q[0] for q in palette])
        c = palette[r.choice(len(palette), p=k / k.sum())][1:]
        s.leaf(P.template(kind, int(r.integers(8))), r.random(), r.random(), r.random() * 2 * np.pi, r.uniform(lo, hi) / tile, P.look(r, *c, spots=0.6, rough=0.72, under=r.random() < 0.35, spread=0.14),
               float(np.clip(r.normal(0, 0.35), -0.9, 0.9)), float(np.clip(r.normal(0, 0.35), -0.9, 0.9)), r.normal(0, 0.15), r.uniform(-0.3, 0.6), r.uniform(-0.6, 0.9), 0.45)
    return s.result(bake=0.4)


@maps("grass_lawn", 2048)
def grass_lawn(n):
    """A mown lawn late in the year: short thick olive blades, straw in the thin parts, clover, a few bare spots and fallen
    leaves. The mean colour is what real blades near the camera are tinted with."""
    tile = 3.0
    s = T.scan("acg:Grass004", 1.35, n, tile, "2K", blend=0.22, flatten=0.12, want=ALL)
    d = T.scan("acg:Ground103", 2.4, n, tile, "2K", blend=0.3, flatten=0.4, want=ALL)
    green, straw = T.retone(s["color"], (0.100, 0.122, 0.038), 1.0, 1.0), T.retone(s["color"], (0.225, 0.188, 0.086), 0.9, 0.5)
    wide, tuft = T.noise(n, "dormant", 3, 24, 1.0), T.noise(n, "tuft", 40, 300, 0.4)
    k = np.clip(0.27 + 0.10 * wide + 0.17 * tuft, 0, 0.85)
    a = T.mix(green, straw, k) * np.exp(0.035 * T.noise(n, "lush", 3, 24, 1.2))[..., None]
    grass = s["height"] / s["height"].std()
    bare = T.smooth(T.noise(n, "bare", 2, 30, 1.0) + 0.22 * T.noise(n, "bareedge", 30, 200, 0.5) - 0.18 * grass, 2.0, 2.6)
    soil = T.retone(d["color"], (0.118, 0.082, 0.052), 0.9, 0.6)
    a, t = T.mix(a, soil, bare), T.mix(s["tilt"], d["tilt"] * 1.2, bare[..., None])
    h = T.mix(np.clip(s["height"], -0.02, 0.03), d["height"] - 0.012, bare)
    o = litter(n, tile, 78, "lawnleaves", ((0.62, 0.70, 0.34, 620), (2.15, 1.72, 0.42, 900), (1.10, 2.55, 0.24, 330)))
    m = T.smooth(o["alpha"], 0.42, 0.62)
    dark = 1 - 0.40 * T.blur(np.roll(m, (2, 1), (0, 1)), 4) * (1 - m)
    return dict(albedo=T.mix(a * dark[..., None], o["albedo"], m), tilt=T.mix(t, o["tilt"] * 0.8, m[..., None]), height=(h + 0.012 * T.blur(m, 1.5)).astype(np.float32), rough=T.mix(T.mix(T.around(s["rough"], 0.86, 0.5), 0.95, bare), o["rough"], m),
                ao=T.mix(T.around(s["ao"], 0.80, 1.1), o["ao"], m) * dark)


@maps("turf_field", 2048)
def turf_field(n):
    """Synthetic turf: straight fibres that lean one way, in two greens, with black rubber crumb between them. Each fibre is glossy,
    but they stand upright, so a field as a whole is dull (with the gloss of a fibre it shone like ice against the sun)."""
    tile, part, q = 2.0, 0.5, n // 4
    r, s = T.rng("turf"), P.Sheet(q, wrap=True, ss=2)
    for depth in range(3):
        for _ in range(3600):
            x, y, l = r.random(), r.random(), r.uniform(0.022, 0.044) / part
            c = np.array((0.030, 0.092, 0.024) if r.random() < 0.6 else (0.052, 0.118, 0.030) if r.random() < 0.75 else (0.135, 0.130, 0.050)) * (0.45, 0.75, 1.05)[depth] * np.exp(r.normal(0, 0.12))
            s.stroke(P.curve(x, y, r.normal(0.25, 0.55), l, r.normal(0, 0.5), 4), 0.0021 / part, 0.0013 / part, c, 0.42, 0.18, c * 1.7)
        for _ in range((1500, 900, 250)[depth]):
            x, y, w = r.random(), r.random(), r.uniform(0.0008, 0.0019) / part
            s.stroke([(x, y), (x + w * 0.6, y + w * 0.4)], w, w, np.array((0.020, 0.020, 0.021)) * np.exp(r.normal(0, 0.3)), 0.8, 0.12)
    o = s.result(bake=0.6, floor=0.2)
    m = o["alpha"][..., None] > 0.5
    L = dict(color=np.where(m, o["albedo"], 0.016).astype(np.float32), tilt=o["tilt"], rough=o["rough"], ao=o["ao"], height=(T.blur(o["ao"], 1.0) * 0.012).astype(np.float32))
    L = T.scatter(L, n, "turfmix", 7, 0.25, turn=False)
    w = T.noise(n, "turfpile", 2, 16, 1.2)
    return dict(albedo=np.maximum(L["color"], 0.004) * np.exp(w * 0.07)[..., None], tilt=np.clip(L["tilt"], -2, 2) * 0.8, height=L["height"] + w * 0.0008, rough=np.clip(0.55 + 0.5 * L["rough"], 0.6, 1), ao=np.clip(L["ao"], 0.2, 1))


@maps("mulch", 2048)
def mulch(n):
    s = T.scan("acg:Ground048", 1.4, n, 2.0, "2K", blend=0.2, flatten=0.2, want=ALL)
    return dict(albedo=T.retone(s["color"], (0.092, 0.051, 0.034), 0.85, 0.8), tilt=s["tilt"] * 1.1, height=s["height"], rough=T.around(s["rough"], 0.93, 0.5), ao=T.around(s["ao"], 0.80))


@maps("dirt", 2048)
def dirt(n):
    s = T.scan("acg:Ground103", 2.4, n, 3.0, "2K", blend=0.3, flatten=0.4, want=ALL)
    return dict(albedo=T.retone(s["color"], (0.150, 0.110, 0.072), 0.95, 0.6), tilt=s["tilt"] * 1.2, height=s["height"], rough=T.around(s["rough"], 0.93, 0.5), ao=T.around(s["ao"], 0.92))


@maps("world_turf_clay", 1024)
def world_turf_clay(n):
    """Raked infield clay."""
    s = T.scan("acg:Ground103", 3.4, n, 3.0, "2K", seed="clay", count=4, blend=0.35, flatten=0.3, want=ALL)
    rake = T.noise(n, "rake", 20, 160, 0.4, (14, 1))
    h = s["height"] * 0.5 + rake * 0.0007
    return dict(albedo=T.retone(s["color"], (0.262, 0.112, 0.056), 0.7, 0.4) * np.exp(rake * 0.03)[..., None], tilt=s["tilt"] * 0.5 + T.tilt((rake * 0.0007).astype(np.float32), 3.0 / n), height=h, rough=0.94, ao=T.around(s["ao"], 0.95))


@maps("world_sand", 1024)
def world_sand(n):
    """Pale washed sand, walked over."""
    s = T.scan("ph:playground_sand", 2.0, n, 2.0, "2K", flatten=0.6, want=ALL)
    return dict(albedo=T.retone(s["color"], (0.430, 0.345, 0.235), 0.9, 0.6), tilt=s["tilt"], height=s["height"], rough=0.95, ao=T.around(s["ao"], 0.93))


@maps("world_gravel_path", 2048)
def world_gravel_path(n):
    """Buff pea gravel, rolled in."""
    s = T.scan("ph:gravel_floor_02", 2.0, n, 2.0, "2K", flatten=0.5, want=ALL)
    return dict(albedo=T.retone(s["color"], (0.300, 0.262, 0.200), 0.95, 0.9), tilt=s["tilt"], height=s["height"], rough=T.around(s["rough"], 0.92, 0.6), ao=T.around(s["ao"], 0.82, 1.0))


@maps("gravel_ballast", 2048)
def gravel_ballast(n):
    """Crushed grey rock of 30 to 60 mm between the rails, browned by brake dust."""
    tile = 3.2
    s = T.scan("ph:gravel_stones", tile, n, tile, "2K", flatten=0.8, want=ALL)
    rust = T.smooth(T.noise(n, "rustdust", 2, 40, 0.9), -0.4, 1.8) * 0.5
    a = T.mix(T.retone(s["color"], (0.165, 0.160, 0.150), 1.0, 0.6), T.retone(s["color"], (0.135, 0.100, 0.070), 0.9, 0.4), rust)
    return dict(albedo=a, tilt=s["tilt"] * 1.15, height=s["height"] * 1.15, rough=T.around(s["rough"], 0.90, 0.6), ao=T.around(s["ao"], 0.70, 1.2))


# ---------------------------------------------------------------- courts and ice

@maps("world_court", 1024)
def world_court(n):
    """Acrylic court coating: fine sand in it, a little dust and ball scuffs. Colour comes from the material."""
    tile = 3.0
    g, w = T.grain(n, "acryl", 0.6), T.noise(n, "courtw", 2, 40, 1.1)
    scuff = T.smooth(T.noise(n, "ballscuff", 12, 160, 0.8, (2, 1)), 2.2, 3.2) * 0.4
    a = np.repeat((0.92 * np.exp(g * 0.03 + w * 0.03) * (1 - 0.35 * scuff))[..., None], 3, -1)
    return dict(albedo=a, tilt=T.tilt(g * 0.00012, tile / n), rough=np.clip(0.78 + g * 0.02 + w * 0.02, 0.4, 1), ao=1.0)


def skates(n, tile, seed):
    """Skate marks on a tile of rink ice: long arcs, short pushes and bundles of parallel scrapes from hard stops."""
    from PIL import Image, ImageDraw
    r, k = T.rng(seed), 2
    im = Image.new("L", (n * k, n * k), 0)
    d = ImageDraw.Draw(im)

    def arc(x, y, a, l, c, v, w):
        t = np.linspace(0, 1, max(6, int(l * 14)))
        p = np.stack([x + np.cumsum(np.cos(a + c * t)) * l / len(t), y + np.cumsum(np.sin(a + c * t)) * l / len(t)], 1) / tile * n * k
        lo, hi = np.floor(p.min(0) / (n * k)).astype(int), np.floor(p.max(0) / (n * k)).astype(int)
        for i in range(lo[0], hi[0] + 1):
            for j in range(lo[1], hi[1] + 1):
                q = p - np.array((i, j)) * n * k
                d.line([tuple(z) for z in q], fill=int(v), width=w)
    for _ in range(int(62 * tile ** 2)):
        arc(*r.uniform(0, tile, 2), r.uniform(0, 6.283), r.lognormal(-0.3, 0.7), r.normal(0, 0.8), r.uniform(28, 170), int(r.integers(1, 4)))
    for _ in range(int(2.2 * tile ** 2)):
        x, y, a, c = *r.uniform(0, tile, 2), r.uniform(0, 6.283), r.normal(0, 0.5)
        for i in range(int(r.integers(8, 26))):
            o = (i + r.uniform(-0.4, 0.4)) * 0.0045
            arc(x - np.sin(a) * o + r.normal(0, 0.03), y + np.cos(a) * o, a, r.uniform(0.15, 0.5), c, r.uniform(60, 200), int(r.integers(1, 4)))
    return np.asarray(im, np.float32).reshape(n, k, n, k).mean((1, 3)) / 255


@maps("ice_rink", 2048)
def ice_rink(n):
    """Rink ice in play: white paint under clear ice, cloudy where it froze fast, cut by skates, snow in the marks, wet gloss between."""
    tile = 4.0
    m = skates(n, tile, "rink")
    cloud, vein, g = T.noise(n, "rinkcloud", 1, 14, 1.2), T.noise(n, "rinkvein", 4, 60, 1.1), T.grain(n, "rinkgrain", 0.7)
    shave = np.clip(T.blur(m, 5) * 2.2 * T.smooth(vein, -0.5, 1.8), 0, 1)
    a = np.array([0.640, 0.725, 0.775], np.float32) * np.exp(cloud * 0.045 + vein * 0.025)[..., None]
    white = np.clip(m * 0.75 + shave * 0.45 + 0.10 * T.smooth(cloud, 0.6, 2.0), 0, 1)
    a = T.mix(a, np.array([0.830, 0.860, 0.880], np.float32), white)
    h = -m * 0.0007 + shave * 0.0003 + vein * 0.0003
    return dict(albedo=a, tilt=T.tilt((h + g * shave * 0.00008).astype(np.float32), tile / n), height=h, rough=np.clip(0.07 + 0.42 * m + 0.40 * shave + 0.05 * T.smooth(cloud, 0, 2), 0.05, 0.9), ao=1.0)


@maps("track_rubber", 1024)
def track_rubber(n):
    s = T.scan("ph:rubberized_track", 2.0, n, 2.0, flatten=0.3)
    return dict(albedo=T.retone(s["color"], (0.215, 0.054, 0.039), 1.3, 1.0), tilt=s["tilt"] * 1.3, rough=0.91, ao=T.around(s["ao"], 0.96))


# ---------------------------------------------------------------- railway

@maps("rail_steel", 512)
def rail_steel(n):
    """Rail flanks and other bare steel by the track: brown, rubbed bright along u."""
    tile = 0.5
    st, w = T.noise(n, "railstreak", 4, 200, 0.5, (14, 1)), T.noise(n, "railrust", 4, 120, 0.8)
    k = T.smooth(st + w * 0.5, 0.4, 1.8)
    a = T.mix(np.array([0.135, 0.078, 0.048], np.float32) * np.exp(w * 0.16)[..., None], np.array([0.42, 0.39, 0.36], np.float32), k * 0.8)
    return dict(albedo=a, tilt=T.tilt(w * 0.00012 + st * 0.00003, tile / n), rough=np.clip(0.72 - 0.34 * k + w * 0.03, 0.2, 1), ao=1.0, metal=np.clip(0.25 + 0.65 * k, 0, 1))


@maps("tie_wood", 1024)
def tie_wood(n):
    """Creosoted sleepers, grain along v, checked and dusty."""
    tile = 1.0
    s = T.scan("acg:Wood006", 1.0, n, tile, flatten=0.15)
    check = T.smooth(T.noise(n, "checks", 6, 200, 0.55, (1, 22)), 1.5, 2.3)
    dust = T.smooth(T.noise(n, "tiedust", 2, 40, 1.0), 0, 1.8) * 0.3
    a = T.mix(T.retone(s["color"], (0.070, 0.054, 0.043), 1.3, 0.8), np.array([0.170, 0.145, 0.115], np.float32), dust) * (1 - 0.7 * check)[..., None]
    return dict(albedo=a, tilt=s["tilt"] * 3 + T.tilt(-T.blur(check, 0.7) * 0.004, tile / n), rough=np.clip(0.86 + dust * 0.2, 0.3, 1), ao=1 - 0.5 * check)


for name, tag, tile in (("asphalt", "asphalt", 3.0), ("asphalt_worn", "asphalt", 4.0), ("road_marking_white", "asphalt", 2.0), ("road_marking_yellow", "asphalt", 2.0), ("world_bus_lane_red", "asphalt", 3.0), ("world_bike_green", "asphalt", 3.0),
                        ("concrete_sidewalk", "concrete", 3.0), ("brick_paver_red", "brick", 12 * 0.2032), ("brick_paver_herringbone", "brick", 12 * 0.2032), ("world_brick_tile_dark", "brick", 12 * 0.2032),
                        ("world_paver_dark", "concrete", 12 * 0.2032), ("world_paver_light", "concrete", 12 * 0.2032), ("paver_grey", "concrete", 4 * 0.6096), ("cobblestone", "concrete", 2.0), ("granite_setts", "concrete", 2.5),
                        ("granite_curb", "concrete", 2.0), ("grass_lawn", "grass", 3.0), ("turf_field", "grass", 2.0), ("mulch", "dirt", 2.0), ("dirt", "dirt", 3.0), ("world_turf_clay", "dirt", 3.0), ("world_sand", "dirt", 2.0),
                        ("world_gravel_path", "dirt", 2.0), ("gravel_ballast", "dirt", 3.2), ("ice_rink", "ice", 4.0), ("track_rubber", "plastic", 2.0), ("rail_steel", "metal", 0.5), ("tie_wood", "wood", 1.0), ("tactile_yellow", "plastic", 0.6096)):
    mat(name, tag, name, tile)
mat("asphalt_tar", "asphalt", "plastic", 0.25, (0.020, 0.020, 0.021), rough=0.45, metal=0.0, guess="#262626")
for name, color in (("red", "#B5202B"), ("blue", "#1E4FA3"), ("light", "#86BEE0"), ("black", "#1C1E22")):       # lines and circles under the ice
    mat("ice_rink_" + name, "ice", "ice_rink", 4.0, target=color, guess=color)
mat("world_kerb_light", "concrete", "granite_curb", 2.0, (1.18, 1.17, 1.15))
mat("world_court_blue", "concrete", "world_court", 3.0, (0.052, 0.112, 0.250))
mat("world_court_green", "concrete", "world_court", 3.0, (0.082, 0.190, 0.105))
