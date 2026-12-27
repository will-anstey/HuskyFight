"""Shared by the texture painter (system Python) and the model builders (Blender): the lettering and the atlas layout.

The alphabet is our own: octagonal strokes on a unit box, used as stencil paint, as marker writing and as solid letters.
"""

# Glyphs are lists of polylines in a unit box (x right, y up). WIDTHS holds the box width relative to the height.
_c, _d = 0.32, 0.20
_O = [(_c, 0), (1 - _c, 0), (1, _d), (1, 1 - _d), (1 - _c, 1), (_c, 1), (0, 1 - _d), (0, _d), (_c, 0)]
_P = [(0, 0), (0, 1), (1 - _c, 1), (1, 1 - _d), (1, 0.46 + _d * 0.9), (1 - _c, 0.46), (0, 0.46)]
_S = [(1, 1 - _d), (1 - _c, 1), (_c, 1), (0, 1 - _d), (0, 0.51 + _d * 0.7), (_c, 0.51), (1 - _c, 0.51), (1, 0.51 - _d * 0.7), (1, _d), (1 - _c, 0), (_c, 0), (0, _d)]
FONT = {
    "A": [[(0, 0), (0, 1 - _d), (_c, 1), (1 - _c, 1), (1, 1 - _d), (1, 0)], [(0, 0.40), (1, 0.40)]],
    "B": [[(0, 0), (0, 1), (1 - _c, 1), (1, 1 - _d), (1, 0.52 + _d * 0.7), (1 - _c, 0.52), (0, 0.52)], [(1 - _c, 0.52), (1, 0.52 - _d * 0.7), (1, _d), (1 - _c, 0), (0, 0)]],
    "C": [[(1, 1 - _d), (1 - _c, 1), (_c, 1), (0, 1 - _d), (0, _d), (_c, 0), (1 - _c, 0), (1, _d)]],
    "D": [[(0, 0), (0, 1), (1 - _c, 1), (1, 1 - _d), (1, _d), (1 - _c, 0), (0, 0)]],
    "E": [[(1, 1), (0, 1), (0, 0), (1, 0)], [(0, 0.51), (0.82, 0.51)]],
    "F": [[(1, 1), (0, 1), (0, 0)], [(0, 0.49), (0.82, 0.49)]],
    "G": [[(1, 1 - _d), (1 - _c, 1), (_c, 1), (0, 1 - _d), (0, _d), (_c, 0), (1 - _c, 0), (1, _d), (1, 0.47), (0.52, 0.47)]],
    "H": [[(0, 0), (0, 1)], [(1, 0), (1, 1)], [(0, 0.5), (1, 0.5)]],
    "I": [[(0.5, 0), (0.5, 1)]],
    "J": [[(1, 1), (1, _d), (1 - _c, 0), (_c, 0), (0, _d), (0, 0.32)]],
    "K": [[(0, 0), (0, 1)], [(1, 1), (0.10, 0.50), (1, 0)]],
    "L": [[(0, 1), (0, 0), (1, 0)]],
    "M": [[(0, 0), (0, 1), (0.5, 0.42), (1, 1), (1, 0)]],
    "N": [[(0, 0), (0, 1), (1, 0), (1, 1)]],
    "O": [_O],
    "P": [_P],
    "Q": [_O, [(0.62, 0.30), (1.04, -0.04)]],
    "R": [_P, [(0.42, 0.46), (1, 0)]],
    "S": [_S],
    "T": [[(0, 1), (1, 1)], [(0.5, 1), (0.5, 0)]],
    "U": [[(0, 1), (0, _d), (_c, 0), (1 - _c, 0), (1, _d), (1, 1)]],
    "V": [[(0, 1), (0.5, 0), (1, 1)]],
    "W": [[(0, 1), (0.20, 0), (0.5, 0.62), (0.80, 0), (1, 1)]],
    "X": [[(0, 0), (1, 1)], [(0, 1), (1, 0)]],
    "Y": [[(0, 1), (0.5, 0.47), (1, 1)], [(0.5, 0.47), (0.5, 0)]],
    "Z": [[(0, 1), (1, 1), (0, 0), (1, 0)]],
    "0": [_O, [(0.30, 0.30), (0.70, 0.70)]],
    "1": [[(0.10, 0.76), (0.55, 1), (0.55, 0)], [(0.10, 0), (1, 0)]],
    "2": [[(0, 1 - _d), (_c, 1), (1 - _c, 1), (1, 1 - _d), (1, 0.58), (0, 0), (1, 0)]],
    "3": [[(0, 1), (1, 1), (0.45, 0.56), (0.72, 0.56), (1, 0.40), (1, _d), (1 - _c, 0), (_c, 0), (0, _d)]],
    "4": [[(0.72, 0), (0.72, 1), (0, 0.30), (1, 0.30)]],
    "5": [[(1, 1), (0.06, 1), (0, 0.56), (1 - _c, 0.60), (1, 0.42), (1, _d), (1 - _c, 0), (_c, 0), (0, _d)]],
    "6": [[(0.92, 1), (0.42, 1), (0, 0.56), (0, _d), (_c, 0), (1 - _c, 0), (1, _d), (1, 0.40), (1 - _c, 0.58), (0, 0.50)]],
    "7": [[(0, 1), (1, 1), (0.36, 0)]],
    "8": [[(_c, 0.53), (0, 0.67), (0, 1 - _d * 0.8), (_c, 1), (1 - _c, 1), (1, 1 - _d * 0.8), (1, 0.67), (1 - _c, 0.53), (_c, 0.53), (0, 0.38), (0, _d), (_c, 0), (1 - _c, 0), (1, _d), (1, 0.38), (1 - _c, 0.53)]],
    "9": [[(0.08, 0), (0.58, 0), (1, 0.44), (1, 1 - _d), (1 - _c, 1), (_c, 1), (0, 1 - _d), (0, 0.60), (_c, 0.42), (1, 0.50)]],
    "-": [[(0.05, 0.48), (0.95, 0.48)]],
    ".": [[(0.5, 0), (0.5, 0.02)]],
    ",": [[(0.6, 0.03), (0.35, -0.16)]],
    ":": [[(0.5, 0.18), (0.5, 0.20)], [(0.5, 0.68), (0.5, 0.70)]],
    "!": [[(0.5, 1), (0.5, 0.34)], [(0.5, 0), (0.5, 0.02)]],
    "'": [[(0.5, 1), (0.5, 0.78)]],
    "/": [[(0, -0.05), (1, 1.05)]],
    "+": [[(0.05, 0.48), (0.95, 0.48)], [(0.5, 0.16), (0.5, 0.80)]],
    "&": [[(1, 0), (0.18, 0.72), (0.18, 0.88), (0.40, 1), (0.66, 0.88), (0.66, 0.74), (0, 0.32), (0, 0.14), (0.26, 0), (0.62, 0), (1, 0.42)]],
    "?": [[(0, 1 - _d), (_c, 1), (1 - _c, 1), (1, 1 - _d), (1, 0.64), (0.5, 0.44), (0.5, 0.30)], [(0.5, 0), (0.5, 0.02)]],
    "%": [[(0.05, 0), (0.95, 1)], [(0.14, 0.84), (0.20, 0.84)], [(0.80, 0.16), (0.86, 0.16)]],
    "*": [[(0.3, 0.64), (0.7, 0.64), (1, 0.74), (1, 0.92), (0.7, 1), (0.3, 1), (0, 0.92), (0, 0.74), (0.3, 0.64)]],  # stands in for a degree sign
    " ": [],
}
WIDTHS = {"I": 0.0, "M": 0.62, "W": 0.74, "1": 0.30, ".": 0.0, ",": 0.06, ":": 0.0, "!": 0.0, "'": 0.0, " ": 0.12, "-": 0.26, "*": 0.28, "/": 0.32, "L": 0.40, "J": 0.40, "E": 0.40, "F": 0.40, "%": 0.52}
WIDTH = 0.44  # centreline box width of an ordinary glyph
BRIDGES = {"A": 0.5, "B": 0.42, "D": 0.42, "O": 0.5, "P": 0.42, "Q": 0.5, "R": 0.42, "0": 0.5, "4": 0.42, "6": 0.5, "8": 0.5, "9": 0.5}


def layout(text, stroke=0.17, gap=0.13):
    """Places each glyph on a line of height 1. Returns [(char, x of its box, box width)] and the total width."""
    out, x = [], 0.0
    for ch in text.upper():
        w = WIDTHS.get(ch, WIDTH)
        out.append((ch, x + stroke / 2, w))
        x += w + stroke + gap
    return out, max(x - gap, 0.01)


def strokes(text, stroke=0.17, gap=0.13):
    """Centrelines of a line of text of height 1: a list of (polyline, bridge x or None)."""
    out = []
    glyphs, total = layout(text, stroke, gap)
    h = 1 - stroke
    for ch, x, w in glyphs:
        for line in FONT[ch]:
            out.append([(x + px * w, stroke / 2 + py * h) for px, py in line])
    cuts = [x + BRIDGES[ch] * w for ch, x, w in glyphs if ch in BRIDGES]
    return out, cuts, total


# ---------------------------------------------------------------- atlas

ATLAS_SIZE = 2048
PAD = 6
WHITE, RED, BLACK, ICE = (240, 241, 238), (200, 16, 46), (22, 24, 28), (150, 215, 255)

# Stencilled lettering: name -> (text, height in pixels, colour)
STENCILS = {
    "s_frostbite": ("FROSTBITE", 72, WHITE), "s_flurry": ("FLURRY", 72, WHITE), "s_blizzard": ("BLIZZARD", 80, WHITE),
    "s_twostage": ("TWO-STAGE", 72, WHITE), "s_slapshot": ("SLAPSHOT", 72, WHITE), "s_icicle": ("ICICLE", 72, WHITE),
    "s_teecannon": ("TEE CANNON", 88, WHITE), "s_freeshirts": ("FREE SHIRTS", 56, WHITE), "s_minus40": ("-40*", 88, BLACK),
    "s_frozen": ("KEEP FROZEN", 44, WHITE), "s_lick": ("DO NOT LICK", 44, WHITE), "s_reversed": ("REVERSED", 56, WHITE),
    "s_psi": ("120 PSI", 44, WHITE), "s_lab": ("LAB 26", 44, WHITE), "s_mittens": ("MIND YOUR MITTENS", 40, WHITE),
    "s_freeze": ("FREEZE PUCKS FIRST", 40, WHITE), "s_topdog": ("TOP DOG", 64, WHITE), "s_noreaster": ("NOR'EASTER", 56, RED),
    "s_movein": ("MOVE-IN CREW", 96, WHITE), "s_lobby": ("RETURN TO LOBBY", 48, WHITE), "s_supply": ("SUPPLY DROP", 88, WHITE),
    "s_rations": ("WARM SOCKS INSIDE", 44, WHITE), "s_push": ("PUSH", 40, WHITE), "s_pull": ("PULL", 40, WHITE),
    "s_26": ("26", 128, WHITE), "s_26r": ("26", 128, RED), "s_northeastern": ("NORTHEASTERN", 88, WHITE), "s_no4": ("NO. 4", 44, WHITE),
    "s_slush_k": ("SLUSH", 64, BLACK), "s_pucks": ("PUCKS", 56, WHITE), "s_204": ("204", 56, WHITE), "s_steam": ("STEAM", 64, WHITE),
}

# Other pictures: name -> (width, height). Drawn by functions of the same name in items_textures.py.
PICTURES = {
    # transparent
    "i_arrow": (96, 64), "i_chevrons": (256, 48), "i_snowflake": (96, 96), "i_ticks": (64, 256), "i_stripes": (256, 32),
    # opaque
    "gauge": (160, 160), "gauge_white": (160, 160), "led_bar": (128, 32), "screen_cold": (128, 72), "plate_warning": (128, 128),
    "tape_note": (256, 56), "tape_note2": (256, 56), "sticker_flake": (96, 96), "sticker_man": (96, 96), "sticker_26": (96, 96),
    "label_coolant": (256, 128), "label_pellets": (384, 112), "label_steam": (448, 176), "label_ship": (208, 144), "label_love": (128, 80),
    "label_sleeve": (384, 104), "label_warmer": (128, 176), "carton_front": (128, 176), "carton_side": (128, 176), "carton_roof": (128, 72),
    "pizza_top": (256, 288), "pizza_side": (256, 32), "pepperoni": (64, 64), "crust": (128, 48), "roll_red": (96, 96), "roll_white": (96, 96), "roll_grey": (96, 96), "paper_check": (128, 128), "coffee": (128, 128), "coffee_top": (128, 128),
    "vend_header": (512, 128), "vend_side": (128, 384), "vend_keypad": (96, 128), "vend_pay": (96, 96), "vend_glow": (32, 64),
    "locker_plate": (128, 56), "poster": (160, 224), "photo": (96, 72), "rug": (128, 128), "blanket": (128, 128), "knit_band": (256, 48),
    "gores": (256, 64), "swatch_red": (24, 24), "swatch_white": (24, 24), "swatch_black": (24, 24), "swatch_orange": (24, 24),
    "swatch_yellow": (24, 24), "swatch_green": (24, 24), "swatch_blue": (24, 24), "swatch_cream": (24, 24), "swatch_brown": (24, 24), "swatch_pink": (24, 24),
}
SNACKS = [
    ("SNOW PUFFS", (222, 240, 252), (26, 86, 160)), ("MAPLE CRISPS", (196, 84, 24), (255, 236, 200)), ("SLAP CHIPS", (200, 16, 46), (255, 255, 255)),
    ("FINALS FUEL", (34, 36, 44), (255, 196, 40)), ("SLEET SEEDS", (78, 128, 92), (240, 248, 226)), ("CO-OP CRUNCH", (244, 188, 48), (60, 34, 20)),
    ("MITTEN MINTS", (120, 206, 190), (16, 60, 66)), ("LOBSTER PUFFS", (232, 84, 60), (255, 244, 220)), ("8 AM BEANS", (92, 58, 40), (250, 226, 180)),
    ("WICKED GUMMIES", (140, 66, 160), (252, 232, 90)), ("T DELAY MIX", (24, 112, 72), (250, 250, 240)), ("GRADE CURVES", (242, 242, 236), (200, 16, 46)),
]
DRINKS = [("FROST FIZZ", (70, 160, 230), (255, 255, 255)), ("CRAN SLAM", (176, 18, 52), (255, 222, 226)), ("LEMON SLEET", (250, 226, 90), (60, 70, 30)), ("NIGHT OWL", (30, 28, 52), (170, 190, 255))]
for _i in range(len(SNACKS)):
    PICTURES[f"snack_{_i}"] = (112, 152)
for _i in range(len(DRINKS)):
    PICTURES[f"drink_{_i}"] = (128, 128)


def _pack():
    """Shelf packing, tallest first. Deterministic, so both sides agree on every cell."""
    cells = [(n, round(layout(t)[1] * h) + 8, h + 8) for n, (t, h, _) in STENCILS.items()] + [(n, w, h) for n, (w, h) in PICTURES.items()]
    cells.sort(key=lambda c: (-c[2], -c[1], c[0]))
    shelves, y, out = [], PAD, {}
    for n, w, h in cells:
        for s in shelves:
            if s[2] >= h and s[0] + w + PAD <= ATLAS_SIZE:
                out[n] = (s[0], s[1], s[0] + w, s[1] + h)
                s[0] += w + PAD * 2
                break
        else:
            if y + h + PAD > ATLAS_SIZE:
                raise ValueError("the atlas is full")
            shelves.append([PAD + w + PAD * 2, y, h])
            out[n] = (PAD, y, PAD + w, y + h)
            y += h + PAD * 2
    return out, y


ATLAS, USED_HEIGHT = _pack()

if __name__ == "__main__":
    print(len(ATLAS), "cells,", USED_HEIGHT, "of", ATLAS_SIZE, "rows used")
