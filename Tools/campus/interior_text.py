"""Lettering for room plates and wall signs: one glyph atlas, one quad per letter.

    Tools/.venv/bin/python Tools/campus/interior_text.py        writes Assets/textures/int_glyphs.hfa and the glyph table
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TABLE = os.path.join(HERE, "interior_glyphs.json")
CHARS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789.,:;-&/()'!?+#%\u2190\u2191\u2192\u2193\"@"
FONT = "/System/Library/Fonts/Supplemental/DIN Alternate Bold.ttf"
ARROWS = "/System/Library/Fonts/Supplemental/Arial Unicode.ttf"
W, H, CAP = 1024, 512, 60
ICONS = {"man": "\ue001", "woman": "\ue002", "stairs": "\ue003", "lift": "\ue004", "cup": "\ue005", "paw": "\ue006"}
_g = None


def glyphs():
    """char -> [u0, v0, u1, v1, x0, y0, x1, y1, advance], positions in capital heights with y up from the baseline."""
    global _g
    if _g is None:
        with open(TABLE) as f:
            _g = json.load(f)
    return _g


def width(s, h):
    g = glyphs()
    return sum(g[c][8] if c in g else 0.32 for c in s) * h


def write(mesh, mat, s, p, r, y, h):
    """Writes s from plan point p along direction r with the baseline at height y and capital height h."""
    g, x = glyphs(), 0.0
    n = (-r[1], 0, r[0])
    for c in s:
        if c not in g:
            x += 0.32 * h
            continue
        u0, v0, u1, v1, x0, y0, x1, y1, a = g[c]
        q = lambda xx, yy: (p[0] + r[0] * (x + xx * h), y + yy * h, p[1] + r[1] * (x + xx * h))
        mesh.quad(mat, q(x0, y0), q(x1, y0), q(x1, y1), q(x0, y1), n, ((u0, v1), (u1, v1), (u1, v0), (u0, v0)))
        x += a * h


# the same colours without cut-outs, for lettering made of true shapes
SOLID = {"int_text_white": "plastic_white", "int_text_dark": "int_wall_charcoal", "int_text_accent": "drywall_red", "int_text_black": "plastic_black"}


def can(s):
    """Does `cut` know every character of s?"""
    import matthews_base as M
    M.lettering(" ", 1.0)                                     # reads the table
    return all(c in M._glyphs or c in "\u2190\u2191\u2192\u2193" for c in s)


def cut(s, h):
    """(polygon, width) of a line of lettering as true shapes, base line at y = 0. The thin strokes of `write` are cut out of a picture:
    seen from the side or from far away they break up into specks, these do not."""
    import shapely
    from matthews_base import lettering
    from shapely.geometry import LineString
    out, x, word = [], 0.0, ""
    for c in s + "\0":
        if c not in "\u2190\u2191\u2192\u2193\0":
            word += c
            continue
        if word:
            g, w = lettering(word, h)
            out.append(shapely.transform(g, lambda p, x=x: p + (x, 0.0)))
            x, word = x + w, ""
        if c != "\0":                                          # an arrow: a line of the thickness of the letters with a pointed head
            d = {"\u2190": (-1, 0), "\u2191": (0, 1), "\u2192": (1, 0), "\u2193": (0, -1)}[c]
            L, k, m = 0.42 * h, 0.31 * h, np.array((x + 0.46 * h, 0.48 * h))
            d, q = np.array(d, float), np.array((-d[1], d[0]), float)
            tip = m + d * L
            out += [LineString([m - d * L, tip - d * 0.05 * h]).buffer(0.055 * h, cap_style="flat"),
                    LineString([tip - (d - q) * k, tip, tip - (d + q) * k]).buffer(0.055 * h, cap_style="flat", join_style="mitre")]
            x += 0.92 * h
    return shapely.simplify(shapely.union_all(out), min(0.007 * h, 0.002)), x


def icon(name, s):
    """Our own pictograms."""
    from PIL import Image, ImageDraw
    k = s * 4
    im = Image.new("L", (k, k), 0)
    d = ImageDraw.Draw(im)
    P = lambda *v: [x * k for x in v]
    if name in ("man", "woman"):
        d.ellipse(P(.39, .02, .61, .24), fill=255)
        if name == "man":
            d.rounded_rectangle(P(.30, .28, .70, .62), .05 * k, fill=255)
            d.rounded_rectangle(P(.34, .5, .48, .99), .04 * k, fill=255)
            d.rounded_rectangle(P(.52, .5, .66, .99), .04 * k, fill=255)
        else:
            d.polygon(P(.40, .28, .60, .28, .78, .72, .22, .72), fill=255)
            d.rounded_rectangle(P(.37, .6, .48, .99), .04 * k, fill=255)
            d.rounded_rectangle(P(.52, .6, .63, .99), .04 * k, fill=255)
    elif name == "stairs":
        for i in range(5):
            d.rectangle(P(.05 + .18 * i, .82 - .18 * i, .24 + .18 * i, .98), fill=255)
    elif name == "lift":
        d.rounded_rectangle(P(.12, .06, .88, .94), .06 * k, outline=255, width=int(.06 * k))
        d.polygon(P(.5, .2, .68, .45, .32, .45), fill=255)
        d.polygon(P(.5, .8, .68, .55, .32, .55), fill=255)
    elif name == "cup":
        d.rounded_rectangle(P(.12, .35, .68, .9), .1 * k, fill=255)
        d.arc(P(.56, .42, .9, .76), -100, 100, fill=255, width=int(.08 * k))
        for x in (.25, .4, .55):
            d.line(P(x, .08, x + .04, .18, x, .28), fill=255, width=int(.05 * k), joint="curve")
    else:
        d.ellipse(P(.27, .48, .73, .92), fill=255)
        for x, y in ((.08, .34), (.28, .1), (.54, .1), (.74, .34)):
            d.ellipse(P(x, y, x + .18, y + .27), fill=255)
    return im.resize((s, s), Image.LANCZOS)


def make():
    from PIL import Image, ImageDraw, ImageFont
    size = CAP
    while True:
        f = ImageFont.truetype(FONT, size)
        b = f.getbbox("H", anchor="ls")
        if -b[1] >= CAP:
            break
        size += 1
    fa = ImageFont.truetype(ARROWS, size)
    im = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(im)
    table, x, y, row = {}, 6, 6, 0
    for c in CHARS:
        ff = fa if c in "\u2190\u2191\u2192\u2193" else f
        b = ff.getbbox(c, anchor="ls")
        w, h = b[2] - b[0], b[3] - b[1]
        if x + w + 8 > W:
            x, y, row = 6, y + row + 10, 0
        d.text((x - b[0], y - b[1]), c, fill=255, font=ff, anchor="ls")
        m = 2
        table[c] = [round(v, 5) for v in ((x - m) / W, (y - m) / H, (x + w + m) / W, (y + h + m) / H, (b[0] - m) / CAP, (-b[3] - m) / CAP,
                                          (b[2] + m) / CAP, (-b[1] + m) / CAP, ff.getlength(c) / CAP)]
        x, row = x + w + 10, max(row, h)
    for name, c in ICONS.items():
        s, m = CAP + 12, 2
        if x + s + 8 > W:
            x, y, row = 6, y + row + 10, 0
        im.paste(icon(name, s), (x, y))
        table[c] = [round(v, 5) for v in ((x - m) / W, (y - m) / H, (x + s + m) / W, (y + s + m) / H, -m / CAP, (-6 - m) / CAP, (s + m) / CAP, (s - 6 + m) / CAP, 1.35)]
        x, row = x + s + 10, max(row, s)
    used = y + row
    with open(TABLE, "w") as f_:
        json.dump(table, f_, ensure_ascii=True)
    a = np.asarray(im)
    rgba = np.full((H, W, 4), 255, np.uint8)
    rgba[..., 3] = a
    return rgba, used


def save(rgba, name, srgb=True, alpha=True, block=4):
    """Writes a texture with mips, ASTC when the encoder of Tools/textures works, else raw."""
    from PIL import Image
    root = os.path.dirname(os.path.dirname(HERE))
    sys.path[:0] = [os.path.join(root, "Tools"), os.path.join(root, "Tools/textures")]
    import hfa
    try:
        import astc
        astc.lib()
    except Exception:
        astc = None
    h, w = rgba.shape[:2]
    arrays, i = {}, 0
    while True:
        img = np.asarray(Image.fromarray(rgba).resize((max(1, w >> i), max(1, h >> i)), Image.LANCZOS)) if i else rgba
        arrays[f"mip{i}"] = astc.encode(img, block, alpha=alpha) if astc else img.reshape(-1)
        i += 1
        if min(w, h) >> i < 4:
            break
    fmt = f"astc{block}x{block}" if astc else "rgba8"
    path = os.path.join(root, "Assets/textures", name + ".hfa")
    hfa.write(path, "texture", dict(width=w, height=h, format=fmt, srgb=srgb, mips=i), arrays)
    return path


if __name__ == "__main__":
    img, used = make()
    print("rows used", used, "of", H)
    if "--preview" in sys.argv:
        from PIL import Image
        Image.fromarray(img[..., 3]).save(sys.argv[sys.argv.index("--preview") + 1])
    print(save(img, "int_glyphs"))
