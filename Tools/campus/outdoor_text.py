"""Plain block lettering for road markings and signs: an original stroke font on a 4 x 6 grid."""
import numpy as np
import shapely
from shapely.geometry import LineString

# Each letter is a list of strokes, each stroke a list of grid points "xy" (x 0-4, y 0-6, y up). Halves use letters a-g for .5 steps.
_S = {
    "A": "00 26 40;11.5 31.5", "B": "00 06 26 35 34 23 03;23 32 31 20 00", "C": "45 36 16 05 01 10 30 41", "D": "00 06 26 44 42 20 00", "E": "40 00 06 46;03 33",
    "F": "00 06 46;03 33", "G": "45 36 16 05 01 10 30 41 43 23", "H": "00 06;40 46;03 43", "I": "20 26", "J": "46 41 30 10 01", "K": "00 06;46 03;13.8 40", "L": "06 00 40",
    "M": "00 06 22.5 46 40", "N": "00 06 40 46", "O": "10 01 05 16 36 45 41 30 10", "P": "00 06 36 45 44 33 03", "Q": "10 01 05 16 36 45 41 30 10;22 40", "R": "00 06 36 45 44 33 03;23 40",
    "S": "45 36 16 05 04 13 33 42 41 30 10 01", "T": "06 46;26 20", "U": "06 01 10 30 41 46", "V": "06 20 46", "W": "06 10 23.5 30 46", "X": "00 46;06 40", "Y": "06 23 46;23 20", "Z": "06 46 00 40",
    "0": "10 01 05 16 36 45 41 30 10", "1": "15 26 20", "2": "05 16 36 45 44 00 40", "3": "05 16 36 45 44 33 42 41 30 10 01;33 13", "4": "36 02 42;36 30", "5": "46 06 04 33 42 41 30 10 01",
    "6": "45 36 16 05 01 10 30 41 42 33 03", "7": "06 46 10", "8": "13 04 05 16 36 45 44 33 13 02 01 10 30 41 42 33", "9": "01 10 30 41 45 36 16 05 04 13 43", "-": "13 33", ".": "20 20.3",
    "&": "40 05 16 25 24 02 01 10 20 42", "'": "26 25", "/": "00 46", ">": "13 43;25 43 21", "<": "43 13;35 13 31", "^": "20 26;04 26 44",
}
_NARROW = {"I": 1.0, ".": 1.0, "'": 1.0}


def _pts(tok):
    x = float(tok[0])
    rest = tok[1:]
    if rest.startswith("."):
        return x, float(rest)
    # forms like "13.8": x=1, y=3.8 ; "22.5": x=2, y=2.5
    return x, float(rest)


GLYPHS = {k: [[_pts(t) for t in s.split()] for s in v.split(";")] for k, v in _S.items()}


def text(word, height, weight=0.16, spacing=1.35, width=0.62, align=0.5):
    """Shapely geometry of a line of text in a local frame: x to the right, y up, baseline at 0.

    weight is the stroke width as a part of the height, width the letter width as a part of the height.
    align 0, 0.5 or 1 places the origin at the left end, the centre or the right end. Returns (geometry, total width)."""
    sx, sy = width * height / 4, height * (1 - weight) / 6
    out, x = [], 0.0
    for ch in word.upper():
        if ch == " ":
            x += 3.0 * sx
            continue
        g = GLYPHS.get(ch)
        if g is None:
            continue
        w = _NARROW.get(ch, 4.0)
        off = x - (2.0 - w / 2) * sx if w < 4 else x
        for s in g:
            q = [(off + a * sx, weight * height / 2 + b * sy) for a, b in s]
            out.append(LineString(q).buffer(weight * height / 2, cap_style="flat", join_style="mitre", mitre_limit=1.6))
        x += w * sx + spacing * sx
    total = max(x - spacing * sx, 0.0)
    g = shapely.union_all(out)
    return shapely.transform(g, lambda c: c - (align * total, 0)), total


def place(geom, origin, right, up):
    """Puts text geometry into the plan: right and up are unit vectors in (x, z)."""
    o, r, u = np.asarray(origin, float), np.asarray(right, float), np.asarray(up, float)
    return shapely.transform(geom, lambda c: o + c[:, :1] * r + c[:, 1:] * u)
