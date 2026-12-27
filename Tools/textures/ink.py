"""A small drawing kit for printed things: posters, book spines, screens and signs.

Everything is drawn in units of the page, x to the right and y down, at twice the final size. The typefaces come with
macOS; only the rendered pictures ship, never a font.
"""
import math

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFont

import texlib as T

SYS, SUP = "/System/Library/Fonts/", "/System/Library/Fonts/Supplemental/"
FONTS = {
    "hel": (SYS + "HelveticaNeue.ttc", 0), "hel-b": (SYS + "HelveticaNeue.ttc", 1), "hel-m": (SYS + "HelveticaNeue.ttc", 10), "hel-l": (SYS + "HelveticaNeue.ttc", 7),
    "hel-c": (SYS + "HelveticaNeue.ttc", 4), "hel-k": (SYS + "HelveticaNeue.ttc", 9), "av": (SYS + "Avenir Next.ttc", 7), "av-d": (SYS + "Avenir Next.ttc", 2), "av-b": (SYS + "Avenir Next.ttc", 0),
    "av-h": (SYS + "Avenir Next.ttc", 8), "avc": (SYS + "Avenir Next Condensed.ttc", 5), "avc-b": (SYS + "Avenir Next Condensed.ttc", 0), "avc-h": (SYS + "Avenir Next Condensed.ttc", 8),
    "fut": (SUP + "Futura.ttc", 0), "fut-b": (SUP + "Futura.ttc", 2), "fut-c": (SUP + "Futura.ttc", 3), "fut-k": (SUP + "Futura.ttc", 4), "bask": (SUP + "Baskerville.ttc", 0), "bask-b": (SUP + "Baskerville.ttc", 1),
    "bask-i": (SUP + "Baskerville.ttc", 2), "did": (SUP + "Didot.ttc", 0), "did-i": (SUP + "Didot.ttc", 1), "did-b": (SUP + "Didot.ttc", 2), "rock": (SUP + "Rockwell.ttc", 0), "rock-b": (SUP + "Rockwell.ttc", 2),
    "gill": (SUP + "GillSans.ttc", 0), "gill-b": (SUP + "GillSans.ttc", 1), "gill-k": (SUP + "GillSans.ttc", 6), "type": (SUP + "AmericanTypewriter.ttc", 0), "type-b": (SUP + "AmericanTypewriter.ttc", 2),
    "note": (SYS + "Noteworthy.ttc", 1), "mark": (SYS + "MarkerFelt.ttc", 1), "mark-t": (SYS + "MarkerFelt.ttc", 0), "chalk": (SUP + "Chalkduster.ttf", 0), "hand": (SUP + "Bradley Hand Bold.ttf", 0),
    "sign": (SUP + "SignPainter.ttc", 1), "pho": (SUP + "Phosphate.ttc", 1), "pho-i": (SUP + "Phosphate.ttc", 0), "menlo": (SYS + "Menlo.ttc", 0), "menlo-b": (SYS + "Menlo.ttc", 1), "impact": (SUP + "Impact.ttf", 0),
    "hoef": (SUP + "Hoefler Text.ttc", 0), "hoef-b": (SUP + "Hoefler Text.ttc", 1), "hoef-i": (SUP + "Hoefler Text.ttc", 2), "opt": (SYS + "Optima.ttc", 0), "opt-b": (SYS + "Optima.ttc", 1), "din": (SUP + "DIN Alternate Bold.ttf", 0),
    "din-c": (SUP + "DIN Condensed Bold.ttf", 0), "cop": (SUP + "Copperplate.ttc", 2), "bod": (SUP + "Bodoni 72.ttc", 0), "bod-i": (SUP + "Bodoni 72.ttc", 1), "bod-b": (SUP + "Bodoni 72.ttc", 2), "coch": (SUP + "Cochin.ttc", 1),
    "round": (SUP + "Arial Rounded Bold.ttf", 0), "times": (SUP + "Times New Roman Bold.ttf", 0), "geo": (SUP + "Georgia Bold.ttf", 0),
}
_fonts = {}


def font(name, px):
    k = name, max(4, int(round(px)))
    if k not in _fonts:
        p, i = FONTS[name]
        _fonts[k] = ImageFont.truetype(p, k[1], index=i)
    return _fonts[k]


def tint(c, f):
    """Lighter (f > 0, towards white) or darker (f < 0, towards black)."""
    v = [int(c[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join("%02X" % int(round(a + ((255 if f > 0 else 0) - a) * abs(f))) for a in v)


class Page:
    def __init__(self, w, h, units, paper="#FFFFFF", ss=2):
        self.w, self.h, self.ss, self.k = w, h, ss, w * ss / units
        self.W, self.H = units, units * h / w
        self.im = Image.new("RGB", (w * ss, h * ss), paper)
        self.d = ImageDraw.Draw(self.im)

    def _s(self, pts):
        return [(x * self.k, y * self.k) for x, y in pts]

    def rect(self, x0, y0, x1, y1, fill, radius=0):
        q = [x0 * self.k, y0 * self.k, x1 * self.k - 1, y1 * self.k - 1]
        self.d.rounded_rectangle(q, radius * self.k, fill=fill) if radius else self.d.rectangle(q, fill=fill)

    def disc(self, x, y, r, fill, ry=None):
        ry = r if ry is None else ry
        self.d.ellipse([(x - r) * self.k, (y - ry) * self.k, (x + r) * self.k, (y + ry) * self.k], fill=fill)

    def ring(self, x, y, r, width, fill, a0=0, a1=360):
        """Arc in degrees, clockwise from the right, with its middle line at r."""
        o = r + width / 2
        self.d.arc([(x - o) * self.k, (y - o) * self.k, (x + o) * self.k, (y + o) * self.k], a0, a1, fill=fill, width=max(1, int(round(width * self.k))))

    def pie(self, x, y, r, a0, a1, fill):
        self.d.pieslice([(x - r) * self.k, (y - r) * self.k, (x + r) * self.k, (y + r) * self.k], a0, a1, fill=fill)

    def poly(self, pts, fill):
        self.d.polygon(self._s(pts), fill=fill)

    def line(self, pts, width, fill, caps=True):
        q, w = self._s(pts), max(1, int(round(width * self.k)))
        self.d.line(q, fill=fill, width=w, joint="curve")
        if caps:
            for x, y in (q[0], q[-1]):
                self.d.ellipse([x - w / 2, y - w / 2, x + w / 2, y + w / 2], fill=fill)

    def width(self, s, f, size, track=0.0):
        return font(f, 200).getlength(s) / 200 * size + track * size * max(0, len(s) - 1)

    def text(self, x, y, s, f, size, fill, anchor="ls", track=0.0, turn=0):
        """size: em size in page units. anchor: l, m or r and one of s (baseline), m (middle of a capital), t (top of a capital)."""
        w = self.width(s, f, size, track)
        fo = font(f, size * self.k)
        cap = -fo.getbbox("H", anchor="ls")[1] / self.k
        ox, oy = {"l": 0, "m": -w / 2, "r": -w}[anchor[0]], {"s": 0, "m": cap / 2, "t": cap}[anchor[1]]
        if turn:
            pad = size
            im = Image.new("L", (int((w + 2 * pad) * self.k), int((size * 1.6 + 2 * pad) * self.k)), 0)
            self._glyphs(ImageDraw.Draw(im), pad, pad + size, s, fo, size, 255, track)
            cx, cy = im.width / 2, im.height / 2
            r = im.rotate(turn, Image.Resampling.BICUBIC, expand=True)
            # where the anchor point lands after the turn
            ax, ay = (pad - ox) * self.k - cx, (pad + size - oy) * self.k - cy
            a = math.radians(turn)
            bx, by = ax * math.cos(a) + ay * math.sin(a), -ax * math.sin(a) + ay * math.cos(a)
            self.im.paste(fill, (int(round(x * self.k - bx - r.width / 2)), int(round(y * self.k - by - r.height / 2))), r)
        else:
            self._glyphs(self.d, x + ox, y + oy, s, fo, size, fill, track)
        return w

    def _glyphs(self, d, x, y, s, fo, size, fill, track):
        if not track:
            d.text((x * self.k, y * self.k), s, font=fo, fill=fill, anchor="ls")
            return
        for i, c in enumerate(s):
            d.text(((x + track * size * i) * self.k + fo.getlength(s[:i + 1]) - fo.getlength(c), y * self.k), c, font=fo, fill=fill, anchor="ls")

    def fit(self, x, y, w, s, f, fill, track=0.0, most=99):
        """A line of capitals set as large as the width w allows, its top at y. Returns the y of its baseline."""
        size = min(most, w / self.width(s, f, 1.0, track))
        cap = -font(f, 400).getbbox("H", anchor="ls")[1] / 400 * size
        b = font(f, 400).getbbox(s[0], anchor="ls")[0] / 400 * size
        self.text(x - b, y + cap, s, f, size, fill, "ls", track)
        return y + cap

    def block(self, x, y, w, lines, f, fill, gap=2.0, most=99):
        for s in lines:
            fi, c, s = (s if isinstance(s, tuple) else (f, fill, s))
            y = self.fit(x, y, w, s, fi, c, most=most) + gap
        return y - gap

    def para(self, x, y, lines, f, size, fill, lead=1.3, anchor="ls", track=0.0):
        for s in lines:
            self.text(x, y, s, f, size, fill, anchor, track)
            y += size * lead
        return y - size * lead

    def grid(self):
        h, w = self.im.height, self.im.width
        return ((np.arange(w, dtype=np.float32) + 0.5) / self.k)[None, :], ((np.arange(h, dtype=np.float32) + 0.5) / self.k)[:, None]

    def paint(self, mask, color):
        """color "#RRGGBB" or an sRGB array 0...1, laid down where mask (0...1) says."""
        m = Image.fromarray((np.clip(np.broadcast_to(mask, (self.im.height, self.im.width)), 0, 1) * 255).astype(np.uint8), "L")
        c = color if isinstance(color, str) else Image.fromarray((np.clip(np.broadcast_to(color, (self.im.height, self.im.width, 3)), 0, 1) * 255).astype(np.uint8), "RGB")
        self.im.paste(c, (0, 0), m) if isinstance(c, Image.Image) else self.im.paste(c, (0, 0, self.im.width, self.im.height), m)

    def fade(self, stops):
        """Vertical gradient over the whole page: [(y, color)]."""
        _, Y = self.grid()
        c = np.array([[int(k[i:i + 2], 16) / 255 for i in (1, 3, 5)] for _, k in stops])
        ys = [y for y, _ in stops]
        self.paint(1.0, np.dstack([np.interp(Y[:, 0], ys, c[:, i])[:, None] * np.ones((1, self.im.width)) for i in range(3)]))

    def wear(self, seed, amount=0.05):
        """Slight unevenness of a cheap print."""
        r = np.random.default_rng(seed)
        n = Image.fromarray((r.random((self.im.height // 6, self.im.width // 6)) * 255).astype(np.uint8), "L").resize(self.im.size, Image.Resampling.BICUBIC)
        self.im = ImageChops.multiply(self.im, Image.merge("RGB", [n.point(lambda v: int(255 * (1 - amount) + v * amount))] * 3))
        self.d = ImageDraw.Draw(self.im)

    def result(self):
        return self.im.resize((self.w, self.h), Image.Resampling.BOX)


def printed(im, white=0.76, black=0.024):
    """Linear albedo of a printed sheet: white is paper, black is ink."""
    a = T.to_linear(np.asarray(im.convert("RGB"), np.float32) / 255)
    return black + a * (white - black)
