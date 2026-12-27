"""Furniture and fittings: wood, metal, plastic, cloth, paper, ice and snow, lamps, vehicles."""
import numpy as np

import texlib as T
from registry import maps, mat

rgb = T.rgb


# ---------------------------------------------------------------- shared detail sets: no colour of their own

@maps("paint", 512)
def paint(n):
    """Fine orange peel and faint handling marks of painted or anodised metal. Colour comes from the material."""
    tile = 0.5
    peel, scuff = T.noise(n, "peel", 50, 180, 0.4), T.noise(n, "pscuff", 6, 250, 0.6, (3, 1))
    return dict(tilt=T.tilt(peel * 0.000013, tile / n), rough=np.clip(0.93 + scuff * 0.04, 0.5, 1), ao=1.0, metal=1.0)


@maps("plastic", 512)
def plastic(n):
    """Fine moulded texture."""
    tile = 0.25
    g, scuff = T.grain(n, "vdi", 1.1), T.noise(n, "plscuff", 5, 200, 0.7)
    return dict(tilt=T.tilt(g * 0.0000085, tile / n), rough=np.clip(0.94 + scuff * 0.035, 0.5, 1), ao=1.0, metal=1.0)


@maps("metal_brushed", 1024)
def metal_brushed(n):
    """Brushed stainless steel, the brush runs along u. Fine lines only: bands wider than a few millimetres look like stains when
    a lamp is reflected in a lift door."""
    fine, hair = T.noise(n, "brush", 70, None, 0.05, (60, 1)), T.smooth(T.noise(n, "brushhair", 60, None, 0.1, (90, 1)), 2.4, 3.6)
    t = np.zeros((n, n, 2), np.float32)
    t[..., 1] = fine * 0.016
    return dict(albedo=np.array([0.600, 0.594, 0.580], np.float32) * np.exp(fine * 0.022 - hair * 0.06)[..., None], tilt=t, rough=np.clip(0.30 + fine * 0.016 + hair * 0.05, 0.1, 1), ao=1.0, metal=1.0)


@maps("metal_galvanized", 512)
def metal_galvanized(n):
    """Hot-dip zinc with its crystals."""
    tile = 0.6
    _, _, c = T.cells(n, 34, "zinc", 1.0, 0.10)
    r = T.rng("zinctone")
    tone, dx, dy = r.normal(0, 0.075, 34 * 34)[c], r.normal(0, 0.022, 34 * 34)[c], r.normal(0, 0.022, 34 * 34)[c]
    w, g = T.noise(n, "zincw", 2, 60, 1.0), T.grain(n, "zincg", 0.6)
    a = np.array([0.505, 0.515, 0.525], np.float32) * np.exp(tone + w * 0.05 + g * 0.012)[..., None]
    t = np.dstack([T.blur(dx.astype(np.float32), 0.8), T.blur(dy.astype(np.float32), 0.8)])
    return dict(albedo=a, tilt=t + T.tilt(g * 0.000012, tile / n), rough=np.clip(0.50 + tone * 0.5 + w * 0.04, 0.2, 1), ao=1.0, metal=0.92)


@maps("fabric", 1024)
def fabric(n):
    """Woven upholstery. The texture is a light grey; the materials tint it."""
    s = T.scan("acg:Fabric066", 0.4, n, 0.4, flatten=0.05)
    return dict(albedo=T.retone(s["color"], (0.5, 0.5, 0.5), 0.8, 0.25), tilt=s["tilt"] * 1.0, rough=T.around(s["rough"], 0.93, 0.7), ao=T.around(s["ao"], 0.93))


@maps("leather", 1024)
def leather(n):
    """Grained leather, tinted by the materials."""
    s = T.scan("ph:brown_leather", 0.4, n, 0.4, flatten=0.08)
    return dict(albedo=T.retone(s["color"], (0.5, 0.5, 0.5), 0.75, 0.15), tilt=s["tilt"] * 1.0, rough=T.around(s["rough"], 0.88, 0.8), ao=T.around(s["ao"], 0.95))


for name, color, rough in (("metal_black", "#1D1E20", 0.50), ("metal_white", "#DADBD8", 0.42), ("metal_red", "#A81F27", 0.42), ("metal_grey", "#8B8F93", 0.46)):
    mat(name, "metal", "paint", 0.5, color, rough=rough, metal=0.0, guess=color)
mat("metal_brushed", "metal", "metal_brushed", 0.5, guess="#C9C8C5", )
mat("metal_galvanized", "metal", "metal_galvanized", 0.6, guess="#BCBEC0")
mat("chrome", "metal", None, None, (0.77, 0.78, 0.785), rough=0.07, metal=1.0)
mat("brass", "metal", None, None, (0.800, 0.560, 0.235), rough=0.24, metal=1.0)
mat("mirror", "glass", None, None, (0.93, 0.94, 0.94), rough=0.015, metal=1.0)
for name, color, rough in (("plastic_black", "#1C1D1F", 0.46), ("plastic_white", "#E2E3E0", 0.42), ("plastic_red", "#B01E29", 0.42), ("plastic_blue", "#1F5099", 0.42), ("plastic_grey", "#868A8D", 0.46)):
    mat(name, "plastic", "plastic", 0.25, color, rough=rough, metal=0.0, guess=color)
mat("rubber_black", "plastic", "plastic", 0.25, "#1A1A1B", rough=0.90, metal=0.0, guess="#1A1A1B")
for name, color in (("fabric_grey", "#6C7075"), ("fabric_red", "#9A2A2F"), ("fabric_navy", "#26344F"), ("fabric_tan", "#B0987A")):
    mat(name, "fabric", "fabric", 0.4, target=color, flags=["cloth"], guess=color)
mat("leather_black", "fabric", "leather", 0.4, target="#232222", rough=0.62, guess="#232222")
mat("leather_brown", "fabric", "leather", 0.4, target="#5B3A28", rough=0.62, guess="#5B3A28")


# ---------------------------------------------------------------- wood. The grain runs along v, down the image.

@maps("wood_oak", 1024)
def wood_oak(n):
    s = T.scan("ph:red_oak_veneer", 1.0, n, 1.0, side=True, flatten=0.35)
    return dict(albedo=T.retone(s["color"], (0.420, 0.268, 0.142), 1.25, 1.0), tilt=s["tilt"] * 1.6, rough=T.around(s["rough"], 0.46, 0.5), ao=1.0)


@maps("wood_dark", 1024)
def wood_dark(n):
    s = T.scan("ph:american_walnut_veneer", 1.0, n, 1.0, side=True, flatten=0.35)
    return dict(albedo=T.retone(s["color"], (0.098, 0.052, 0.030), 1.35, 1.0), tilt=s["tilt"] * 1.6, rough=T.around(s["rough"], 0.42, 0.5), ao=1.0)


@maps("wood_ply", 1024)
def wood_ply(n):
    """Birch plywood face."""
    s = T.scan("ph:white_maple_veneer", 1.0, n, 1.0, side=True, flatten=0.35)
    return dict(albedo=T.retone(s["color"], (0.560, 0.415, 0.255), 1.9, 1.1), tilt=s["tilt"] * 1.8, rough=T.around(s["rough"], 0.52, 0.5), ao=1.0)


mat("wood_oak", "wood", "wood_oak", 1.0, guess="#AE8E6A")
mat("wood_dark", "wood", "wood_dark", 1.0, guess="#593F31")
mat("wood_ply", "wood", "wood_ply", 1.0, guess="#C6AC89")


# ---------------------------------------------------------------- paper and board

@maps("cardboard", 512)
def cardboard(n):
    """Corrugated board, the flutes run along v."""
    s = T.scan("acg:Cardboard002", 0.6, n, 0.6, flatten=0.2)
    g = T.noise(n, "pulp", 30, None, 0.4, (3, 1))
    return dict(albedo=T.retone(s["color"], (0.390, 0.262, 0.150), 1.0, 0.7) * np.exp(g * 0.03)[..., None], tilt=s["tilt"] * 0.8, rough=0.90, ao=1.0)


mat("cardboard", "fabric", "cardboard", 0.6, guess="#A88D6D")
mat("paper_white", "fabric", None, None, (0.770, 0.762, 0.730), rough=0.90, metal=0.0)
mat("whiteboard", "plastic", None, None, (0.790, 0.800, 0.800), rough=0.17, metal=0.0)


# ---------------------------------------------------------------- snow, ice and water

@maps("snow", 2048)
def snow(n):
    """Settled dry snow: soft wind drifts, crumbs from a photographed snow field, fine crystals. The deep cracks of the scan are
    taken out, because they would show the repeat."""
    tile = 3.0
    s = T.scan("ph:snow_02", 2.0, n, tile, seed="snowfield", blend=0.35, flatten=0.1, want=("color", "tilt", "height"))
    t = s["tilt"] - T.blur(s["tilt"], 0.05 * n / tile)
    t = t / (1 + ((t ** 2).sum(-1, keepdims=True) / 0.16 ** 2))
    drift, soft = T.noise(n, "drift", 2, 14, 1.4), T.noise(n, "driftsoft", 8, 60, 1.1, (2, 1))
    g, crumb = T.grain(n, "flakes", 0.6), np.maximum(T.noise(n, "snowcrumb", 60, 500, 0.3) - 1.3, 0)
    h = (drift * 0.0060 + soft * 0.0016 + crumb * 0.0011 + g * 0.00011).astype(np.float32)
    a = np.array([0.845, 0.865, 0.890], np.float32) * np.exp(drift * 0.006 + g * 0.010)[..., None]
    return dict(albedo=np.clip(a, 0, 0.93), tilt=t * 0.8 + T.tilt(h, tile / n), height=h, rough=np.clip(0.86 + g * 0.035, 0.4, 1), ao=T.occlusion(h, tile / n, 0.03, 1.2))


def scratches(n, seed, count, lo, hi, bend=0.15):
    """Curved skate marks: distance-based lines that wrap around the tile."""
    from PIL import Image, ImageDraw
    k, r = 2, T.rng(seed)
    im = Image.new("L", (n * k, n * k), 0)
    d = ImageDraw.Draw(im)
    for _ in range(count):
        x, y, a, l = r.random() * n * k, r.random() * n * k, r.random() * 6.283, r.uniform(lo, hi) * n * k
        c, pts = r.normal(0, bend), []
        for t in np.linspace(0, 1, 24):
            pts.append((x + np.cos(a + c * t) * l * t, y + np.sin(a + c * t) * l * t))
        v = int(r.integers(70, 255))
        for ox in (-n * k, 0, n * k):
            for oy in (-n * k, 0, n * k):
                d.line([(p + ox, q + oy) for p, q in pts], fill=v, width=int(r.integers(1, 4)))
    a = np.asarray(im, np.float32).reshape(n, k, n, k).mean((1, 3)) / 255
    return a


@maps("ice_blue", 1024)
def ice_blue(n):
    """Rink ice: clear blue with skate marks and trapped bubbles."""
    tile = 2.0
    m, w = scratches(n, "skate", 170, 0.05, 0.45, 0.5), T.noise(n, "icew", 2, 30, 1.2)
    f1, _, c = T.cells(n, 70, "bubbles")
    big = T.rng("bub").random(4900)[c]
    b = np.clip((0.10 + 0.25 * big - f1) * 8, 0, 1) * (big > 0.86)
    a = np.array([0.470, 0.660, 0.760], np.float32) * np.exp(w * 0.06)[..., None]
    a = T.mix(a, np.array([0.80, 0.87, 0.91], np.float32), np.clip(m * 0.55 + b * 0.35 + 0.06 * T.smooth(w, 0.5, 2), 0, 1))
    return dict(albedo=a, tilt=T.tilt(-m * 0.0004 + T.noise(n, "icebump", 3, 40, 1.2) * 0.0006, tile / n), rough=np.clip(0.10 + m * 0.40 + 0.04 * T.smooth(w, 0, 2), 0.05, 1), ao=1.0)


@maps("ice_frost", 1024)
def ice_frost(n):
    """Hoar frost on ice: patches of small crystals, each facing its own way, with bare blue ice between them."""
    tile = 0.6
    k = T.smooth(T.noise(n, "frostpatch", 3, 160, 0.9), -0.9, 0.7)
    _, _, big = T.cells(n, 120, "frostbig", 1.0)
    _, _, small = T.cells(n, 260, "frostsmall", 1.0)
    r = T.rng("frostface")
    face = r.normal(0, 0.16, (120 * 120, 2)).astype(np.float32)[big] * 0.6 + r.normal(0, 0.20, (260 * 260, 2)).astype(np.float32)[small]
    tone = r.normal(0, 0.035, 260 * 260).astype(np.float32)[small]
    a = T.mix(np.array([0.500, 0.675, 0.760], np.float32), np.array([0.835, 0.875, 0.900], np.float32), k) * np.exp(tone * k)[..., None]
    return dict(albedo=np.clip(a, 0, 0.93), tilt=face * k[..., None] + T.tilt(T.blur(k, 1.5) * 0.0012, tile / n), rough=np.clip(0.16 + 0.60 * k + tone, 0.05, 1), ao=1 - 0.10 * k)


@maps("water", 512)
def water(n):
    """Small wind ripples, for the normal map only."""
    tile = 2.0
    return dict(tilt=T.tilt(T.noise(n, "ripple", 6, 60, 1.3, (1, 1.8)) * 0.0022, tile / n))


mat("snow", "snow", "snow", 3.0, guess="#EBEDF0")
mat("ice_blue", "ice", "ice_blue", 2.0, guess="#B8D6E2")
mat("ice_frost", "snow", "ice_frost", 0.6, guess="#E2ECF1")
mat("water", "water", "water", 2.0, (0.028, 0.055, 0.062), rough=0.05, metal=0.0, flags=["water"], guess="#2F4348")


# ---------------------------------------------------------------- light. Units: docs/ARCHITECTURE.md section 7, 1.0 is white paper in a lit room.

def lamp(name, level, color, base=(0.8, 0.8, 0.8), **k):
    c = np.asarray(color, float)
    mat(name, k.pop("surface", "plastic"), None, None, base, rough=k.pop("rough", 0.5), metal=0.0, emissive=level * c, **k)


lamp("light_panel", 12, (1.0, 0.97, 0.90))
lamp("light_warm", 8, (1.0, 0.76, 0.47))
lamp("sign_exit", 3, (1.0, 0.045, 0.030), (0.40, 0.02, 0.02))
lamp("led_blue", 4, (0.10, 0.40, 1.00), (0.05, 0.10, 0.30))
lamp("led_red", 4, (1.0, 0.045, 0.030), (0.30, 0.02, 0.02))


# ---------------------------------------------------------------- vehicles: parameters only, smooth lacquer over a flat colour

for name, color, rough, metal in (("car_red", "#9C1119", 0.17, 0.0), ("car_black", "#141416", 0.12, 0.0), ("car_white", "#E0E0DD", 0.17, 0.0), ("car_silver", "#A9ACAF", 0.26, 0.55), ("car_blue", "#1B3E78", 0.16, 0.15),
                                  ("train_orange", "#DE7A16", 0.30, 0.0), ("train_green", "#1E6B45", 0.30, 0.0), ("train_purple", "#6A2C78", 0.30, 0.0)):
    mat(name, "metal", None, None, color, rough=rough, metal=metal)
mat("car_glass", "glass", None, None, (0.020, 0.025, 0.028), rough=0.05, metal=0.0, flags=["noSnow"])
