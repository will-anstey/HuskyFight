#!/usr/bin/env python3
"""Paints the item atlas and the few tiling textures that the items need, and writes them as HFA textures.

usage: items_textures.py <work folder for PNG previews> [name ...]

Writes Assets/textures/prop_*.hfa, Assets/props/materials_items/materials.json and PNG copies for the Blender previews.
Everything here is drawn from scratch; there is no third-party artwork or font.
"""
import json
import math
import os
import random
import sys

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [HERE, os.path.join(ROOT, "Tools"), os.path.join(ROOT, "Tools/textures")]
import astc
import hfa
from items_layout import ATLAS, ATLAS_SIZE, BLACK, DRINKS, ICE, PICTURES, RED, SNACKS, STENCILS, WHITE, strokes

WORK = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.environ.get("TMPDIR", "/tmp"), "hf_items")
S = 4  # supersampling
CREAM, KRAFT, NAVY, DARK = (238, 226, 200), (188, 148, 104), (26, 36, 62), (12, 15, 20)


# ---------------------------------------------------------------- drawing helpers

class Cell:
    """A picture that is drawn at S times its size. Coordinates are cell pixels."""

    def __init__(self, w, h, bg=None):
        self.w, self.h = w, h
        self.im = Image.new("RGBA", (w * S, h * S), (*(bg or (0, 0, 0)), 255 if bg else 0))
        self.d = ImageDraw.Draw(self.im)

    def _p(self, pts):
        return [(x * S, y * S) for x, y in pts]

    def poly(self, pts, fill):
        self.d.polygon(self._p(pts), fill=fill)

    def rect(self, x0, y0, x1, y1, fill, r=0, outline=None, width=1):
        self.d.rounded_rectangle([x0 * S, y0 * S, x1 * S, y1 * S], r * S, fill=fill, outline=outline, width=int(width * S))

    def disc(self, x, y, r, fill, ry=None):
        ry = ry or r
        self.d.ellipse([(x - r) * S, (y - ry) * S, (x + r) * S, (y + ry) * S], fill=fill)

    def ring(self, x, y, r, width, fill, a0=0, a1=360):
        self.d.arc([(x - r) * S, (y - r) * S, (x + r) * S, (y + r) * S], a0, a1, fill=fill, width=int(width * S))

    def line(self, pts, width, fill, round_ends=True):
        self.d.line(self._p(pts), fill=fill, width=int(width * S), joint="curve")
        if round_ends:
            for x, y in (pts[0], pts[-1]):
                self.disc(x, y, width / 2, fill)

    def text(self, s, x, y, h, fill, align="c", stroke=0.17, gap=0.13, bridge=False, jitter=0.0, squeeze=1.0, max_w=None, seed=1):
        """Text whose box starts at y and is h tall. x is the centre, left or right edge according to align."""
        lines, cuts, total = strokes(s, stroke, gap)
        if max_w and total * h * squeeze > max_w:
            squeeze = max_w / (total * h)
        W = total * h * squeeze
        x0 = {"c": x - W / 2, "l": x, "r": x - W}[align]
        rnd = random.Random(seed)
        mask = Image.new("L", self.im.size, 0)
        d = ImageDraw.Draw(mask)
        t = stroke * h / 2
        for line in lines:
            pts = [(x0 + px * h * squeeze + rnd.uniform(-1, 1) * jitter * h, y + (1 - py) * h + rnd.uniform(-1, 1) * jitter * h) for px, py in line]
            closed = len(pts) > 2 and math.dist(line[0], line[-1]) < 1e-6
            if closed:
                pts[-1] = pts[0]
            if jitter:
                d.line(self._p(pts), fill=255, width=max(1, int(t * 2 * S)), joint="curve")
                for px, py in pts:
                    d.ellipse([(px - t) * S, (py - t) * S, (px + t) * S, (py + t) * S], fill=255)
                continue
            n = len(pts)
            L, R = [], []
            for i in range(n):
                a = pts[i - 1] if i > 0 else (pts[-2] if closed else None)
                b = pts[i + 1] if i < n - 1 else (pts[1] if closed else None)
                u = [((q[0] - p[0]), (q[1] - p[1])) for p, q in ((a, pts[i]), (pts[i], b)) if p and q]
                u = [(dx / max(math.hypot(dx, dy), 1e-9), dy / max(math.hypot(dx, dy), 1e-9)) for dx, dy in u]
                nx, ny = -sum(v[1] for v in u), sum(v[0] for v in u)
                ln = max(math.hypot(nx, ny), 1e-9)
                nx, ny = nx / ln, ny / ln
                c = max(nx * -u[0][1] + ny * u[0][0], 0.45)
                px, py = pts[i]
                if a is None:
                    px, py = px - u[0][0] * t, py - u[0][1] * t  # square ends
                elif b is None:
                    px, py = px + u[-1][0] * t, py + u[-1][1] * t
                L.append((px + nx * t / c, py + ny * t / c)), R.append((px - nx * t / c, py - ny * t / c))
            for i in range(n - 1):
                d.polygon(self._p([L[i], L[i + 1], R[i + 1], R[i]]), fill=255)
        if not set(s) & set(",/Q"):  # sharp corners must not overshoot the line
            d.rectangle([0, 0, self.w * S, y * S - 1], fill=0), d.rectangle([0, (y + h) * S, self.w * S, self.h * S], fill=0)
        if bridge:
            for c in cuts:
                g = 0.055 * h
                cx = x0 + c * h * squeeze
                d.rectangle([(cx - g) * S, (y - 2) * S, (cx + g) * S, (y + h + 2) * S], fill=0)
        self.im.paste(Image.new("RGBA", self.im.size, (*fill, 255)), (0, 0), mask)
        return W

    def flake(self, x, y, r, fill, w=None):
        """Six-armed snowflake."""
        w = w or r * 0.13
        for i in range(6):
            a = math.radians(60 * i + 30)
            c, s = math.cos(a), math.sin(a)
            self.line([(x, y), (x + c * r, y + s * r)], w, fill)
            for q in (0.45, 0.72):
                for b in (-1, 1):
                    e = a + b * math.radians(55)
                    l = r * (0.36 if q < 0.6 else 0.24)
                    self.line([(x + c * r * q, y + s * r * q), (x + c * r * q + math.cos(e) * l, y + s * r * q + math.sin(e) * l)], w * 0.85, fill)

    def grain(self, amount, seed=3):
        """Fine value noise over the opaque area."""
        a = np.asarray(self.im).astype(np.int16)
        r = np.random.default_rng(seed)
        a[..., :3] += r.normal(0, amount, a.shape[:2])[..., None].astype(np.int16)
        self.im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8), "RGBA")
        self.d = ImageDraw.Draw(self.im)

    def shade(self, fn):
        """Multiplies the colour by fn(x, y) with x and y in 0..1."""
        a = np.asarray(self.im).astype(np.float32)
        y, x = np.mgrid[0:a.shape[0], 0:a.shape[1]]
        a[..., :3] *= fn((x + 0.5) / a.shape[1], (y + 0.5) / a.shape[0])[..., None]
        self.im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8), "RGBA")
        self.d = ImageDraw.Draw(self.im)

    def done(self):
        # Resample with premultiplied alpha so that transparent pixels do not darken the edges.
        a = np.asarray(self.im).astype(np.float32) / 255
        a[..., :3] *= a[..., 3:]
        a = a.reshape(self.h, S, self.w, S, 4).mean((1, 3))
        a[..., :3] /= np.maximum(a[..., 3:], 1e-4)
        return a


def mix(a, b, t):
    return tuple(int(x + (y - x) * t) for x, y in zip(a, b))


# ---------------------------------------------------------------- pictures

def i_arrow(c):
    c.poly([(6, 24), (54, 24), (54, 8), (90, 32), (54, 56), (54, 40), (6, 40)], WHITE)


def i_chevrons(c):
    for i in range(-1, 9):
        x = i * 34
        c.poly([(x, 4), (x + 17, 4), (x + 33, 24), (x + 17, 44), (x, 44), (x + 16, 24)], WHITE if i % 2 else RED)


def i_snowflake(c):
    c.flake(48, 48, 42, WHITE, 6)


def i_ticks(c):
    for i in range(17):
        y = 8 + i * 15
        c.rect(4, y - 1.5, 4 + (34 if i % 4 == 0 else 18), y + 1.5, BLACK)
        if i % 4 == 0 and i:
            c.text(str(5 - i // 4), 50, y - 8, 16, BLACK)


def i_stripes(c):
    for i in range(-2, 18):
        c.poly([(i * 16, 32), (i * 16 + 8, 32), (i * 16 + 24, 0), (i * 16 + 16, 0)], WHITE)


def _dial(c, face, ink, hot, needle, cap):
    c.rect(0, 0, 160, 160, face)
    c.ring(80, 80, 72, 3, mix(face, ink, 0.4))
    c.ring(80, 80, 62, 10, hot, 350, 405)
    c.ring(80, 80, 62, 3, ink, 135, 350)
    for i in range(28):
        a = math.radians(135 + i * 10)
        r0, w = (44, 4) if i % 3 == 0 else (52, 2.2)
        c.line([(80 + math.cos(a) * r0, 80 + math.sin(a) * r0), (80 + math.cos(a) * 62, 80 + math.sin(a) * 62)], w, hot if i > 21 else ink, False)
    c.text("PSI", 80, 104, 16, ink)
    a = math.radians(135 + 178)
    q = (math.cos(a), math.sin(a))
    c.poly([(80 + q[0] * 56, 80 + q[1] * 56), (80 - q[1] * 5 - q[0] * 14, 80 + q[0] * 5 - q[1] * 14), (80 + q[1] * 5 - q[0] * 14, 80 - q[0] * 5 - q[1] * 14)], needle)
    c.disc(80, 80, 9, cap)


def gauge(c):
    _dial(c, (8, 16, 26), (130, 208, 255), (240, 40, 60), (255, 255, 255), (40, 60, 80))


def gauge_white(c):
    _dial(c, (232, 234, 228), (28, 30, 34), (206, 24, 44), (206, 24, 44), (28, 30, 34))


def led_bar(c):
    c.rect(0, 0, 128, 32, (10, 12, 16))
    for i in range(4):
        c.rect(6 + i * 30, 7, 30 + i * 30, 25, (120, 214, 255) if i < 3 else (24, 40, 54), 4)


def screen_cold(c):
    c.rect(0, 0, 128, 72, (4, 12, 18))
    c.text("-40*", 64, 8, 34, (150, 226, 255))
    c.text("READY", 64, 51, 13, (110, 240, 170))


def plate_warning(c):
    c.rect(0, 0, 128, 128, (246, 196, 30))
    c.rect(5, 5, 123, 123, (246, 196, 30), 6, (20, 20, 20), 4)
    c.poly([(64, 14), (114, 98), (14, 98)], (20, 20, 20))
    c.poly([(64, 27), (102, 91), (26, 91)], (246, 196, 30))
    c.flake(64, 71, 17, (20, 20, 20), 3.4)
    c.text("COLD!", 64, 102, 16, (20, 20, 20))


def _tape(c, text, seed):
    c.rect(0, 0, 256, 56, (226, 208, 160))
    c.shade(lambda x, y: 0.94 + 0.06 * np.sin(x * 60 + np.sin(y * 9) * 2) * np.cos(y * 40))
    c.text(text, 128, 14, 28, (34, 34, 60), jitter=0.028, stroke=0.13, max_w=232, seed=seed)


def tape_note(c):
    _tape(c, "SAM'S! HANDS OFF", 4)


def tape_note2(c):
    _tape(c, "TEST 14: IT WORKS", 9)


def sticker_flake(c):
    c.disc(48, 48, 46, WHITE), c.disc(48, 48, 41, (36, 116, 190)), c.flake(48, 48, 31, WHITE, 5)


def sticker_man(c):
    c.disc(48, 48, 46, WHITE), c.disc(48, 48, 41, RED)
    c.disc(48, 62, 21, WHITE), c.disc(48, 34, 14, WHITE)
    c.rect(34, 14, 62, 20, BLACK, 1), c.rect(39, 4, 57, 17, BLACK, 1)
    c.disc(43, 32, 2, BLACK), c.disc(53, 32, 2, BLACK)
    c.poly([(48, 35), (62, 38), (48, 39)], (240, 130, 30))
    for y in (55, 64, 73):
        c.disc(48, y, 2.2, BLACK)


def sticker_26(c):
    c.disc(48, 48, 46, WHITE), c.disc(48, 48, 41, BLACK), c.text("26", 48, 26, 44, WHITE)


def label_coolant(c):
    c.rect(0, 0, 256, 128, WHITE)
    c.rect(0, 0, 256, 34, RED)
    c.text("COOLANT", 128, 6, 22, WHITE)
    c.flake(50, 82, 32, (46, 130, 200), 5)
    c.text("BLUE STUFF", 168, 48, 18, BLACK, max_w=150)
    c.text("NOT A DRINK", 168, 76, 16, RED, max_w=150)
    c.rect(96, 102, 240, 106, BLACK), c.rect(96, 111, 200, 115, BLACK)


def label_pellets(c):
    c.rect(0, 0, 384, 112, RED)
    c.rect(0, 0, 384, 8, WHITE), c.rect(0, 104, 384, 112, WHITE)
    c.text("SNOW PELLETS", 218, 24, 36, WHITE, max_w=300)
    c.text("6 MM / 500 COUNT", 218, 74, 16, WHITE, max_w=290)
    c.flake(40, 56, 28, WHITE, 5)


def label_steam(c):
    c.rect(0, 0, 448, 176, CREAM)
    c.rect(0, 0, 448, 18, RED), c.rect(0, 158, 448, 176, RED)
    for x in (112, 336):
        c.text("STEAM", x, 34, 54, RED)
        c.text("FRESH FROM THE TUNNELS", x, 100, 14, BLACK, max_w=196)
        c.text("DO NOT SHAKE", x, 126, 18, BLACK, max_w=180)
    for x in (4, 224, 444):
        for k in (-9, 0, 9):
            c.line([(x + k + 4 * math.sin(i * 0.9 + k), 146 - i * 7) for i in range(16)], 3, mix(RED, CREAM, 0.35))


def label_ship(c):
    c.rect(0, 0, 208, 144, WHITE)
    c.rect(4, 4, 204, 140, WHITE, 0, BLACK, 2)
    c.text("TO:", 14, 14, 13, BLACK, "l"), c.text("TOP DOG", 52, 12, 20, BLACK, "l", max_w=144)
    c.text("SOMEWHERE ON CAMPUS", 52, 40, 11, BLACK, "l", max_w=144)
    c.rect(4, 60, 204, 62, BLACK)
    c.text("FROM:", 14, 70, 11, BLACK, "l"), c.text("MOM", 62, 68, 16, RED, "l")
    r = random.Random(5)
    x = 14
    while x < 190:
        w = r.choice([1.5, 2, 3, 4.5])
        c.rect(x, 94, x + w, 132, BLACK)
        x += w + r.choice([1.5, 2.5, 3.5])


def label_love(c):
    c.rect(0, 0, 128, 80, CREAM)
    c.text("STAY WARM!", 64, 14, 15, (60, 40, 34), jitter=0.03, stroke=0.13, max_w=108, seed=3)
    c.text("LOVE, MOM", 58, 44, 17, RED, jitter=0.03, stroke=0.14, max_w=92, seed=8)
    c.disc(108, 46, 5.4, RED), c.disc(117, 46, 5.4, RED), c.poly([(103, 49), (122, 49), (112.5, 61)], RED)


def label_sleeve(c):
    c.rect(0, 0, 384, 104, KRAFT)
    c.shade(lambda x, y: 0.93 + 0.07 * np.sin(x * 384 * 0.9))
    for x in (96, 288):
        c.text("EXTRA ICE", x, 34, 26, (74, 46, 30), jitter=0.02, stroke=0.15, max_w=128, seed=2)
        c.line([(x - 60, 72), (x - 20, 76), (x + 20, 71), (x + 60, 75)], 3, (74, 46, 30))
    c.flake(192, 52, 24, RED, 4), c.flake(4, 52, 24, RED, 4), c.flake(380, 52, 24, RED, 4)


def label_warmer(c):
    c.rect(0, 0, 128, 176, WHITE)
    c.rect(0, 0, 128, 14, RED), c.rect(0, 162, 128, 176, RED)
    c.disc(64, 74, 34, (250, 132, 30))
    for i in range(12):
        a = math.radians(i * 30)
        c.line([(64 + math.cos(a) * 41, 74 + math.sin(a) * 41), (64 + math.cos(a) * 52, 74 + math.sin(a) * 52)], 5, (250, 132, 30))
    c.disc(64, 74, 22, (255, 196, 60))
    c.disc(56, 70, 2.6, BLACK), c.disc(72, 70, 2.6, BLACK), c.ring(64, 73, 10, 2.6, BLACK, 25, 155)
    c.text("HAND", 64, 126, 13, BLACK), c.text("WARMER", 64, 143, 13, RED)


def carton_front(c):
    c.rect(0, 0, 128, 176, (228, 242, 250))
    c.poly([(0, 104), (32, 88), (64, 106), (96, 86), (128, 100), (128, 176), (0, 176)], (40, 132, 206))
    c.poly([(0, 126), (40, 110), (80, 130), (128, 116), (128, 176), (0, 176)], (24, 96, 170))
    c.rect(0, 14, 128, 58, RED)
    c.text("SLUSH", 64, 21, 30, WHITE, max_w=112)
    c.flake(64, 88, 21, (24, 96, 170), 4)
    c.text("2% MELTED", 64, 146, 14, WHITE, max_w=108)


def carton_side(c):
    c.rect(0, 0, 128, 176, (228, 242, 250))
    c.rect(0, 14, 128, 58, RED)
    c.text("SLUSH", 64, 27, 18, WHITE)
    c.rect(14, 68, 114, 164, WHITE, 0, BLACK, 2)
    c.text("COLD FACTS", 64, 74, 11, BLACK, max_w=88)
    for i, (a, b) in enumerate((("SNOW", "98%"), ("ICE", "40%"), ("MATH", "0%"), ("FUN", "110%"))):
        y = 92 + i * 17
        c.rect(18, y - 3, 110, y - 2, BLACK), c.text(a, 20, y + 2, 9, BLACK, "l"), c.text(b, 108, y + 2, 9, BLACK, "r")


def carton_roof(c):
    c.rect(0, 0, 128, 72, RED)
    c.text("OPEN HERE", 64, 26, 15, WHITE, max_w=100)
    c.line([(20, 54), (108, 54)], 2, WHITE)


def _cheese(c, seed=2):
    r = random.Random(seed)
    c.rect(0, 0, c.w, c.h, (238, 178, 70))
    for _ in range(90):
        x, y, q = r.uniform(0, c.w), r.uniform(0, c.h), r.uniform(5, 20)
        c.disc(x, y, q, mix((250, 214, 120), (222, 134, 44), r.random()), q * r.uniform(0.6, 1))
    c.im = c.im.filter(ImageFilter.GaussianBlur(3.2 * S))
    c.d = ImageDraw.Draw(c.im)
    for _ in range(26):
        x, y, q = r.uniform(0, c.w), r.uniform(0, c.h), r.uniform(1.5, 4)
        c.disc(x, y, q, (188, 92, 34), q * 0.8)
    c.im = c.im.filter(ImageFilter.GaussianBlur(0.8 * S))
    c.d = ImageDraw.Draw(c.im)


def pizza_top(c):
    _cheese(c)
    for i in range(26):  # herbs
        r = random.Random(i)
        x, y, a = r.uniform(10, 246), r.uniform(10, 280), r.uniform(0, 3)
        c.line([(x, y), (x + 5 * math.cos(a), y + 5 * math.sin(a))], 2.4, (62, 104, 40))


def pizza_side(c):
    c.rect(0, 0, 256, 32, (236, 200, 138))
    c.rect(0, 0, 256, 11, (240, 186, 80)), c.rect(0, 9, 256, 14, (190, 50, 30))
    c.im = c.im.filter(ImageFilter.GaussianBlur(1.4 * S))
    c.d = ImageDraw.Draw(c.im)


def pepperoni(c):
    c.rect(0, 0, 64, 64, (150, 32, 24))
    c.disc(32, 32, 28.5, (178, 46, 34))
    r = random.Random(5)
    for i in range(46):
        a, q = r.uniform(0, 6.283), 27 * math.sqrt(r.random())
        c.disc(32 + q * math.cos(a), 32 + q * math.sin(a), r.uniform(0.8, 2.6), r.choice([(206, 92, 62), (132, 24, 20), (222, 124, 84), (150, 34, 26)]))


def crust(c):
    r = np.random.default_rng(8)
    y, x = np.mgrid[0:c.h * S, 0:c.w * S] / S
    stops = np.array([[236, 196, 128], [214, 152, 82], [178, 104, 48], [206, 146, 82], [236, 200, 138]], float)
    t = np.clip(y / c.h, 0, 1) * 4
    i = np.minimum(t.astype(int), 3)
    a = stops[i] + (stops[i + 1] - stops[i]) * (t - i)[..., None]
    for _ in range(26):  # oven blisters
        cx, cy, k = r.uniform(0, c.w), r.uniform(c.h * 0.2, c.h * 0.8), r.uniform(2, 6)
        g = np.exp(-(((x - cx + c.w / 2) % c.w - c.w / 2) ** 2 + (y - cy) ** 2) / k ** 2)[..., None]
        a = a + (np.array([128, 66, 28]) - a) * g * r.uniform(0.3, 0.8)
    a = np.concatenate([a, np.full((*x.shape, 1), 255)], 2)
    c.im = Image.fromarray(a.clip(0, 255).astype(np.uint8), "RGBA")
    c.d = ImageDraw.Draw(c.im)


def _roll(col):
    """End of a rolled-up shirt: a spiral of cloth edges."""
    def fn(c):
        y, x = (np.mgrid[0:c.h * S, 0:c.w * S] + 0.5) / S - 48
        r, a = np.hypot(x, y) / 47, np.arctan2(y, x) / (2 * np.pi)
        t = (r * 5.2 - a + 0.05 * np.sin(a * 25)) % 1
        k = 0.50 + 0.62 * np.sin(np.pi * t) ** 0.55 - 0.10 * t
        k = k * np.clip(0.55 + r * 1.6, 0, 1)
        a = np.concatenate([np.array(col, float) * k[..., None], np.full((*x.shape, 1), 255)], 2)
        c.im = Image.fromarray(a.clip(0, 255).astype(np.uint8), "RGBA")
        c.d = ImageDraw.Draw(c.im)
    return fn


roll_red, roll_white, roll_grey = _roll((196, 18, 46)), _roll((232, 232, 228)), _roll((118, 122, 128))


def paper_check(c):
    c.rect(0, 0, 128, 128, (246, 243, 236))
    for i in range(4):
        c.rect(i * 32, 0, i * 32 + 16, 128, (226, 120, 124)), c.rect(0, i * 32, 128, i * 32 + 16, (226, 120, 124))
    for i in range(4):
        for j in range(4):
            c.rect(i * 32, j * 32, i * 32 + 16, j * 32 + 16, (198, 26, 44))


def coffee(c):
    top, low = np.array([166, 118, 78]), np.array([62, 34, 20])
    y, x = np.mgrid[0:c.h * S, 0:c.w * S]
    v = np.clip(y / (c.h * S) * 1.3 - 0.1 + 0.16 * np.sin(x / (c.w * S) * 12.566 + 3 * np.sin(y / (c.h * S) * 7)), 0, 1)[..., None]
    a = np.concatenate([top + (low - top) * v, np.full((*x.shape, 1), 255)], 2)
    c.im = Image.fromarray(a.astype(np.uint8), "RGBA")


def coffee_top(c):
    c.rect(0, 0, 128, 128, (120, 78, 48))
    for x, y, a in ((42, 44, 0.3), (86, 58, 1.0), (54, 88, 0.6)):
        q = [(x + 21 * math.cos(a + i * math.pi / 2), y + 21 * math.sin(a + i * math.pi / 2)) for i in range(4)]
        c.poly(q, (196, 160, 126)), c.poly([(x + (p - x) * 0.72, y + (k - y) * 0.72) for p, k in q], (170, 128, 92))


def vend_header(c):
    c.rect(0, 0, 512, 128, RED)
    c.shade(lambda x, y: 0.86 + 0.24 * np.exp(-((y - 0.5) * 2.6) ** 2))
    for x, y, r in ((44, 40, 24), (468, 88, 26), (92, 100, 13), (420, 26, 14), (470, 34, 9), (30, 98, 9)):
        c.flake(x, y, r, (255, 214, 220), r * 0.15)
    c.text("SNACK BREAK", 256, 34, 60, (255, 255, 255), max_w=320)


def vend_side(c):
    c.rect(0, 0, 128, 384, RED)
    for i in range(-3, 9):
        c.poly([(0, i * 64 + 32), (128, i * 64 - 32), (128, i * 64 - 4), (0, i * 64 + 60)], (150, 10, 32))
    for x, y, r in ((36, 60, 22), (90, 150, 28), (40, 246, 24), (92, 330, 20)):
        c.flake(x, y, r, WHITE, r * 0.15)


def vend_keypad(c):
    c.rect(0, 0, 96, 128, (24, 26, 32))
    c.rect(8, 6, 88, 30, (10, 40, 30), 3), c.text("B4", 48, 11, 14, (110, 255, 170))
    for i, k in enumerate("ABC123456789"):
        x, y = 10 + i % 3 * 27, 38 + i // 3 * 22
        c.rect(x, y, x + 22, y + 17, (206, 212, 218), 3), c.text(k, x + 11, y + 3.5, 10, BLACK)


def vend_pay(c):
    c.rect(0, 0, 96, 96, (14, 16, 24))
    for i, r in enumerate((14, 24, 34)):
        c.ring(28, 40, r, 5, (120, 214, 255), -45, 45)
    c.text("TAP", 48, 74, 14, (240, 250, 255))


def vend_glow(c):
    c.rect(0, 0, 32, 64, (232, 244, 255))


def locker_plate(c):
    c.rect(0, 0, 128, 56, (206, 208, 210), 0), c.rect(3, 3, 125, 53, (228, 229, 230), 4, BLACK, 2), c.text("204", 64, 12, 32, BLACK)


def poster(c):
    c.rect(0, 0, 160, 224, NAVY)
    c.poly([(0, 150), (52, 112), (96, 146), (128, 118), (160, 142), (160, 224), (0, 224)], WHITE)
    c.disc(118, 44, 18, (252, 228, 150))
    c.text("PUCK", 80, 68, 30, WHITE), c.text("DROP", 80, 104, 30, RED)
    c.disc(80, 172, 28, BLACK, 9), c.rect(52, 172, 108, 180, BLACK), c.disc(80, 180, 28, BLACK, 9), c.disc(80, 172, 28, (44, 46, 52), 9)
    c.text("7 PM. WEAR LAYERS.", 80, 204, 10, NAVY, max_w=140)


def photo(c):
    c.rect(0, 0, 96, 72, WHITE), c.rect(5, 5, 91, 56, (126, 184, 226)), c.rect(5, 42, 91, 56, (240, 246, 250))
    c.disc(36, 40, 10, WHITE), c.disc(36, 26, 7, WHITE), c.rect(29, 15, 43, 19, BLACK), c.rect(32, 9, 40, 17, BLACK)
    c.disc(66, 38, 9, RED), c.disc(66, 26, 7, (222, 176, 140)), c.disc(66, 21, 7, RED, 4)


def rug(c):
    c.rect(0, 0, 128, 128, NAVY)
    for i in range(4):
        for j in range(4):
            x, y = i * 32 + 16, j * 32 + 16
            c.poly([(x - 12, y), (x, y - 12), (x + 12, y), (x, y + 12)], RED if (i + j) % 2 else CREAM)
            c.poly([(x - 5, y), (x, y - 5), (x + 5, y), (x, y + 5)], NAVY)


def blanket(c):
    """Woven plaid that tiles."""
    c.rect(0, 0, 128, 128, (158, 22, 38))
    a = np.asarray(c.im).astype(np.float32)
    y, x = np.mgrid[0:a.shape[0], 0:a.shape[1]]
    u, v = x / a.shape[1], y / a.shape[0]
    band = lambda q, lo, hi: ((q > lo) & (q < hi)).astype(np.float32)
    for q in (u, v):
        for lo, hi, col, t in ((0.0, 0.25, (40, 12, 20), 0.45), (0.5, 0.56, (236, 224, 200), 0.6), (0.68, 0.74, (236, 224, 200), 0.6), (0.58, 0.66, (26, 40, 70), 0.5)):
            m = (band(q, lo, hi) * t)[..., None]
            a[..., :3] = a[..., :3] * (1 - m) + np.array(col) * m
    a[..., :3] *= (0.93 + 0.07 * np.sign(np.sin((x + y) * 0.7)))[..., None]
    c.im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8), "RGBA")


def knit_band(c):
    """Fair-isle style border, a small original pattern on a 32-stitch grid."""
    rows = ["................................", "#...#...#...#...#...#...#...#...", ".#.#.#.#.#.#.#.#.#.#.#.#.#.#.#.#", "................................",
            "...#...#.......#.......#...#....", "....#.#....#..#.#..#....#.#.....", ".#...#...#.#.#...#.#.#...#...#..", "....#.#....#..#.#..#....#.#.....",
            "...#...#.......#.......#...#....", "................................", ".#.#.#.#.#.#.#.#.#.#.#.#.#.#.#.#", "#...#...#...#...#...#...#...#..."]
    c.rect(0, 0, 256, 48, CREAM)
    for j, r in enumerate(rows):
        for i, k in enumerate(r):
            if k == "#":
                x, y = i * 8, j * 4
                c.poly([(x, y), (x + 4, y + 2), (x + 8, y), (x + 8, y + 3), (x + 4, y + 5), (x, y + 3)], RED)


def gores(c):
    for i in range(8):
        c.rect(i * 32, 0, i * 32 + 32, 64, RED if i % 2 else WHITE)


def _swatch(col):
    return lambda c: c.rect(0, 0, c.w, c.h, col)


SWATCH = {"red": RED, "white": WHITE, "black": BLACK, "orange": (244, 120, 24), "yellow": (250, 206, 60), "green": (52, 132, 78), "blue": (44, 108, 190), "cream": CREAM, "brown": (124, 78, 46), "pink": (240, 150, 170)}
globals().update({f"swatch_{k}": _swatch(v) for k, v in SWATCH.items()})


def _snack(i):
    name, bg, ink = SNACKS[i]

    def draw(c):
        r = random.Random(i * 7 + 1)
        c.rect(0, 0, 112, 152, bg)
        light, dark = mix(bg, (255, 255, 255), 0.35), mix(bg, (0, 0, 0), 0.28)
        kind = i % 4
        if kind == 0:
            c.disc(56, 96, 46, light), c.disc(56, 96, 34, mix(bg, ink, 0.25))
        elif kind == 1:
            c.poly([(0, 84), (112, 56), (112, 128), (0, 140)], light)
        elif kind == 2:
            for k in range(9):
                a = math.radians(k * 40)
                c.poly([(56, 94), (56 + 90 * math.cos(a), 94 + 90 * math.sin(a)), (56 + 90 * math.cos(a + 0.33), 94 + 90 * math.sin(a + 0.33))], light)
        else:
            c.rect(0, 70, 112, 126, dark), c.rect(0, 66, 112, 70, ink), c.rect(0, 126, 112, 130, ink)
        for _ in range(7):  # the snack itself
            x, y, q = 56 + r.uniform(-30, 30), 100 + r.uniform(-18, 18), r.uniform(7, 12)
            col = mix(mix(bg, ink, 0.55), (255, 214, 140), 0.45)
            c.disc(x, y, q, mix(col, (0, 0, 0), 0.25)), c.disc(x - 1, y - 1.5, q * 0.86, col), c.disc(x - q * 0.3, y - q * 0.35, q * 0.25, mix(col, (255, 255, 255), 0.6))
        words = name.split(" ")
        words = [" ".join(words[:-1]), words[-1]]
        for k, w in enumerate(words):
            c.text(w, 56, 20 + k * 23, 19, ink, max_w=98)
        for y in (0, 143):
            c.rect(0, y, 112, y + 9, mix(bg, (210, 214, 220), 0.55))
            for x in range(0, 112, 4):
                c.rect(x, y, x + 1.6, y + 9, mix(bg, (90, 94, 100), 0.5))
        c.shade(lambda x, y: 0.80 + 0.28 * np.sin(np.pi * np.clip(x, 0, 1)) ** 0.6 + 0.10 * np.exp(-((x - 0.24) * 14) ** 2))
    return draw


def _drink(i):
    name, bg, ink = DRINKS[i]

    def draw(c):
        c.rect(0, 0, 128, 128, bg)
        c.poly([(0, 92), (64, 72), (128, 92), (128, 128), (0, 128)], mix(bg, (0, 0, 0), 0.25))
        a, b = name.split(" ")
        for x in (0, 128, 64):
            c.text(a, x, 24, 19, ink, max_w=56), c.text(b, x, 47, 19, ink, max_w=56)
            c.flake(x, 98, 13, ink, 2.4)
    return draw


globals().update({f"snack_{i}": _snack(i) for i in range(len(SNACKS))})
globals().update({f"drink_{i}": _drink(i) for i in range(len(DRINKS))})


# ---------------------------------------------------------------- atlas

def stencil(name):
    text, h, col = STENCILS[name]
    x0, y0, x1, y1 = ATLAS[name]
    c = Cell(x1 - x0, y1 - y0)
    if name == "s_northeastern":  # varsity lettering with a dark outline
        c.text(text, c.w / 2, 4, h, BLACK, stroke=0.27, gap=0.03)
        c.text(text, c.w / 2, 4, h, col, stroke=0.17, gap=0.13)
        return c.done()
    c.text(text, c.w / 2, 4, h, col, bridge=True)
    a = c.done()
    # Paint dabbed through a stencil: thin in places, a little fuzzy at the edge.
    r = np.random.default_rng(len(text) * 31 + h)
    n = r.random((c.h // 6 + 2, c.w // 6 + 2)).astype(np.float32)
    n = np.asarray(Image.fromarray(n).resize((c.w, c.h), Image.BICUBIC))
    fine = r.random((c.h, c.w)).astype(np.float32)
    worn = np.clip((n * 0.7 + fine * 0.3 - 0.14) * 6, 0, 1)
    a[..., 3] *= 0.25 + 0.75 * worn
    a[..., :3] *= (0.90 + 0.10 * n)[..., None]
    return a


def bleed(a, steps=24):
    """Spreads colour into transparent pixels so that mip levels keep clean edges."""
    rgb, w = a[..., :3] * (a[..., 3:] > 0.02), (a[..., 3] > 0.02).astype(np.float32)
    for _ in range(steps):
        s, c = np.zeros_like(rgb), np.zeros_like(w)
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            s += np.roll(rgb * w[..., None], (dy, dx), (0, 1))
            c += np.roll(w, (dy, dx), (0, 1))
        m = (w == 0) & (c > 0)
        rgb[m], w[m] = s[m] / c[m][:, None], 1
    out = a.copy()
    out[..., :3] = np.where(w[..., None] > 0, rgb, 0.5)
    return out


def atlas():
    img = np.zeros((ATLAS_SIZE, ATLAS_SIZE, 4), np.float32)
    for name, (x0, y0, x1, y1) in ATLAS.items():
        if name in STENCILS:
            a = stencil(name)
        else:
            c = Cell(*PICTURES[name])
            globals()[name](c)
            a = c.done()
        img[y0:y1, x0:x1] = a
        # Repeat the border of opaque pictures into the padding.
        if a[..., 3].min() > 0.99:
            p = 5
            q = np.pad(a, ((p, p), (p, p), (0, 0)), mode="edge")
            Y0, X0 = max(0, y0 - p), max(0, x0 - p)
            img[Y0:y1 + p, X0:x1 + p] = q[Y0 - (y0 - p):, X0 - (x0 - p):][: ATLAS_SIZE - Y0, : ATLAS_SIZE - X0]
    return bleed(img)


# ---------------------------------------------------------------- tiling textures

def fbm(n, base, octaves, seed, gain=0.5):
    """Tiling value noise in 0..1."""
    r = np.random.default_rng(seed)
    out, amp, tot = np.zeros((n, n)), 1.0, 0.0
    for o in range(octaves):
        f = base * 2 ** o
        if f > n:
            break
        g = r.random((f, f))
        g = np.pad(g, ((1, 2), (1, 2)), mode="wrap")
        c = (np.arange(n) + 0.5) / n * f + 0.5
        i = c.astype(int)
        t = c - i
        t = t * t * (3 - 2 * t)
        a = g[i][:, i] * (1 - t)[None] + g[i][:, i + 1] * t[None]
        b = g[i + 1][:, i] * (1 - t)[None] + g[i + 1][:, i + 1] * t[None]
        out += amp * (a * (1 - t)[:, None] + b * t[:, None])
        tot += amp
        amp *= gain
    return out / tot


def normal_from(h, strength):
    """Height field (in texels) to an OpenGL normal map, +Y up."""
    dx = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) * 0.5 * strength
    dy = (np.roll(h, -1, 0) - np.roll(h, 1, 0)) * 0.5 * strength
    n = np.stack([-dx, dy, np.ones_like(h)], 2)
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    return np.dstack([n * 0.5 + 0.5, np.ones_like(h)])


def rgba(r, g=None, b=None, a=None):
    return np.dstack([r, r if g is None else g, r if b is None else b, np.ones_like(r) if a is None else a]).astype(np.float32)


def lerp3(t, stops):
    """Colour ramp over sRGB byte stops [(t, (r, g, b))]."""
    x = [s[0] for s in stops]
    return np.dstack([np.interp(t, x, [s[1][i] / 255 for s in stops]) for i in range(3)] + [np.ones_like(t)]).astype(np.float32)


def tape():
    """Woven cotton hockey tape, 40 mm per repeat."""
    n = 256
    y, x = np.mgrid[0:n, 0:n] / n
    k = 32
    weave = np.where((np.floor(x * k) + np.floor(y * k)) % 2 == 0, np.abs(np.sin(np.pi * x * k)), np.abs(np.sin(np.pi * y * k)))
    f = fbm(n, 8, 4, 5)
    h = weave * 0.8 + f * 1.4
    return {"prop_tape": rgba(np.clip(0.70 + 0.16 * weave + 0.24 * (f - 0.5), 0, 1)), "prop_tape_n": normal_from(h, 1.5)}


def frost():
    """Frosted pressure vessel: u runs around, v runs along. Clear patches let the cold glow out."""
    n = 512
    y, x = np.mgrid[0:n, 0:n] / n
    a, b, c = fbm(n, 4, 6, 11, 0.55), fbm(n, 24, 4, 12), fbm(n, 64, 3, 13)
    # Feathery crystals: ridged noise.
    ridge = 1 - np.abs(2 * fbm(n, 12, 5, 14, 0.6) - 1)
    ends = np.clip(1 - np.minimum(y, 1 - y) / 0.22, 0, 1) ** 1.3
    thick = np.clip(a * 0.9 + ridge * 0.45 + ends * 0.75 - 0.42, 0, 1)
    wiped = np.clip(fbm(n, 5, 2, 15) * 5 - 3.0, 0, 1) * (1 - ends)  # where a mitten rubbed the frost off
    thick = np.clip(thick * (1 - 0.6 * wiped), 0, 1)
    alb = lerp3(np.clip(thick + 0.12 * (c - 0.5), 0, 1), [(0, (92, 168, 214)), (0.45, (160, 208, 232)), (1, (236, 246, 250))])
    glow = np.clip(1 - thick * 1.05, 0, 1) ** 1.25 * (0.35 + 0.65 * np.sin(np.pi * y) ** 0.8) * (0.85 + 0.3 * b)
    em = np.dstack([glow * 0.30, glow * 0.76, glow * 1.0, np.ones_like(glow)]).astype(np.float32)
    orm = rgba(np.ones_like(a), np.clip(0.22 + 0.55 * thick + 0.1 * c, 0, 1), np.zeros_like(a))
    return {"prop_frost": alb, "prop_frost_e": np.clip(em, 0, 1), "prop_frost_n": normal_from(thick * 9 + c * 2.0, 0.8), "prop_frost_orm": orm}


def knit():
    """Stockinette stitches, 64 mm per repeat with 8 by 10 stitches."""
    n = 512
    y, x = np.mgrid[0:n, 0:n] / n
    u, v = (x * 8) % 1, y * 10
    s = np.where(u < 0.5, u, 1 - u) * 2          # 0 at the column edge, 1 at its centre
    w = (v + s * 0.85) % 1
    yarn = np.sin(np.pi * np.clip(w * 1.02, 0, 1)) ** 0.6 * np.clip(np.sin(np.pi * np.clip(s * 0.92 + 0.04, 0, 1)), 0, 1) ** 0.45
    ply = 0.5 + 0.5 * np.sin((w * 3 + s * 4) * 2 * np.pi)
    f = fbm(n, 32, 3, 21)
    h = yarn * 7 + ply * yarn * 1.1 + f * 1.2
    return {"prop_knit": rgba(np.clip(0.34 + 0.56 * yarn + 0.10 * ply * yarn + 0.10 * (f - 0.5), 0, 1)), "prop_knit_n": normal_from(h, 0.9)}


def nylon():
    """Ripstop fabric, 40 mm per repeat with a fine 5 mm grid over soft wrinkles."""
    n = 256
    y, x = np.mgrid[0:n, 0:n] / n
    k = 8
    line = lambda q: np.exp(-(((q * k + 0.5) % 1 - 0.5) * 16) ** 2)
    g = np.maximum(line(x), line(y))
    wv = 0.5 + 0.25 * (np.sin(x * n * np.pi / 2) + np.sin(y * n * np.pi / 2))
    f, w = fbm(n, 4, 4, 31), fbm(n, 2, 3, 33)
    crease = 1 - np.abs(2 * w - 1) ** 0.6
    return {"prop_nylon": rgba(np.clip(0.84 + 0.045 * g + 0.03 * wv + 0.10 * (f - 0.5), 0, 1)), "prop_nylon_n": normal_from(g * 0.45 + f * 6 + crease * 3 + wv * 0.3, 0.8)}


def layers():
    """Layer lines of a 3D print, 25.6 mm per repeat with 0.4 mm layers."""
    n = 256
    y, x = np.mgrid[0:n, 0:n] / n
    h = np.abs(np.sin(np.pi * y * 64)) ** 0.7 * 1.0 + fbm(n, 4, 3, 41) * 1.6
    return {"prop_layers_n": normal_from(h, 0.8)}


def envelope():
    """Airship skin, 4 m per repeat: a horizontal seam every 2 m, a vertical one every 4 m, faint wrinkles."""
    n = 512
    y, x = np.mgrid[0:n, 0:n] / n
    seam = lambda q, k, w: np.exp(-(((q * k + 0.5) % 1 - 0.5) / k * 4 / w) ** 2)
    s = np.maximum(seam(y, 2, 0.035), seam(x, 1, 0.035))
    f, g = fbm(n, 4, 5, 51), fbm(n, 16, 3, 52)
    pucker = np.sin(x * 2 * np.pi * 40) * seam(y, 2, 0.16) + np.sin(y * 2 * np.pi * 40) * seam(x, 1, 0.16)
    alb = np.clip(0.90 - 0.14 * s + 0.07 * (f - 0.5) + 0.02 * pucker, 0, 1)
    return {"prop_envelope": rgba(alb), "prop_envelope_n": normal_from(s * 1.6 + f * 9 + g * 1.5 + pucker * 0.6, 0.45)}


def fur():
    """Short faux fur, 80 mm per repeat."""
    n = 256
    a = np.zeros((n, n))
    r = np.random.default_rng(61)
    for _ in range(5200):  # combed hairs
        x, y, l = r.random() * n, r.random() * n, r.uniform(10, 24)
        q, v = r.normal(1.45, 0.35), r.uniform(0.35, 1)
        for t in np.linspace(0, 1, int(l)):
            i, j = int(y + math.sin(q) * l * t) % n, int(x + math.cos(q) * l * t + 3 * t * t) % n
            a[i, j] = max(a[i, j], v * (1 - 0.5 * t))
    a = a * 0.8 + 0.2 * (np.roll(a, 1, 1) + np.roll(a, -1, 1)) / 2
    return {"prop_fur": rgba(np.clip(0.42 + 0.58 * a, 0, 1)), "prop_fur_n": normal_from(a * 3.2, 0.9)}


# ---------------------------------------------------------------- output

def mips(a, srgb, normal=False):
    """Box-filtered chain in linear space, colour weighted by alpha."""
    lin = lambda v: np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)
    enc = lambda v: np.where(v <= 0.0031308, v * 12.92, 1.055 * np.maximum(v, 0) ** (1 / 2.4) - 0.055)
    f = a.astype(np.float64).copy()
    if srgb:
        f[..., :3] = lin(f[..., :3])
    out = [a]
    while min(f.shape[:2]) > 1:
        w = np.maximum(f[..., 3:], 1e-3)
        q = np.concatenate([f[..., :3] * w, w], 2)
        q = q.reshape(q.shape[0] // 2, 2, q.shape[1] // 2, 2, 4).mean((1, 3))
        q[..., :3] /= q[..., 3:]
        q[..., 3] = q[..., 3] * (f[..., 3].max() > 1e-3)
        f = q
        g = f.copy()
        if srgb:
            g[..., :3] = enc(g[..., :3])
        if normal:
            v = g[..., :3] * 2 - 1
            g[..., :3] = v / np.maximum(np.linalg.norm(v, axis=2, keepdims=True), 1e-6) * 0.5 + 0.5
        out.append(g.astype(np.float32))
    return out


def save(name, a, block=6, srgb=True, alpha=False, normal=False):
    os.makedirs(WORK, exist_ok=True)
    Image.fromarray(np.round(np.clip(a, 0, 1) * 255).astype(np.uint8), "RGBA").save(os.path.join(WORK, name + ".png"))
    arrays = {}
    chain = mips(a, srgb, normal)
    for i, m in enumerate(chain):
        q = np.round(np.clip(m, 0, 1) * 255).astype(np.uint8)
        arrays[f"mip{i}"] = astc.encode(q, block, (1, 1, 0.02, 0.02) if normal else (1, 1, 1, 1), alpha)
    path = os.path.join(ROOT, "Assets/textures", name + ".hfa")
    hfa.write(path, "texture", {"width": a.shape[1], "height": a.shape[0], "format": f"astc{block}x{block}", "srgb": srgb, "mips": len(chain)}, arrays)
    print(f"{name:18s} {a.shape[1]}x{a.shape[0]} astc{block}x{block} {os.path.getsize(path) / 1024:.0f} KB", flush=True)


def lin(c):
    return [round(((v / 255 + 0.055) / 1.055) ** 2.4 if v > 10 else v / 255 / 12.92, 4) for v in c]


def materials():
    """Item-only materials. Surfaces are HFCore.SurfaceTag values, emission is on the scale of ARCHITECTURE.md section 7.

    None of them has a tileSize: items_kit.TILES scales the UVs instead."""
    concrete, brick, metal, wood, glass, grass, dirt, carpet, tile, snow, fabric, foliage, water, asphalt, plastic, flesh = range(16)
    red, black, white, cream, ice = lin(RED), lin((26, 27, 30)), lin((236, 236, 232)), lin(CREAM), lin((120, 200, 250))
    m = {}

    def put(name, color, rough, metal_=0.0, surface=plastic, avg=None, **k):
        d = {"baseColor": [*color, k.pop("alpha", 1.0)], "roughness": rough, "metallic": metal_, "surface": surface}
        d["averageAlbedo"] = [round(v * (avg if isinstance(avg, float) else 1), 4) for v in (avg if isinstance(avg, list) else color)]
        d.update(k)
        m[name] = d
    one = [1.0, 1.0, 1.0]
    put("prop_items", one, 0.62, avg=[0.42, 0.33, 0.30], albedo="prop_items")
    put("prop_items_decal", one, 0.7, avg=[0.7, 0.68, 0.66], albedo="prop_items", flags=["alphaTest", "noSnow"])
    put("prop_items_gloss", one, 0.16, avg=[0.42, 0.33, 0.30], albedo="prop_items")
    put("prop_items_glow", one, 0.30, avg=[0.42, 0.33, 0.30], albedo="prop_items", emissiveMap="prop_items", emissive=[0.75, 0.75, 0.75], flags=["noSnow"])
    put("prop_items_lit", one, 0.35, avg=[0.3, 0.3, 0.32], albedo="prop_items", emissiveMap="prop_items", emissive=[1.8, 1.8, 1.8], flags=["noSnow"])
    put("prop_frost", one, 1.0, avg=[0.45, 0.66, 0.78], surface=glass, albedo="prop_frost", normal="prop_frost_n", orm="prop_frost_orm", emissiveMap="prop_frost_e", emissive=[3.2, 3.2, 3.2], flags=["noSnow"])
    put("prop_glow_ice", lin((190, 232, 255)), 0.3, emissive=[0.7, 2.9, 5.2], surface=glass, flags=["noSnow"])
    put("prop_glow_warm", lin((255, 138, 50)), 0.5, emissive=[2.4, 0.62, 0.08], flags=["noSnow"])
    put("prop_ice", lin((168, 216, 242)), 0.10, surface=glass, normal="prop_frost_n", emissive=[0.10, 0.34, 0.55])
    put("prop_clear", lin((226, 240, 248)), 0.06, alpha=0.22, surface=plastic, flags=["glass", "noSnow"])
    put("prop_lens", lin((24, 40, 92)), 0.04, 0.6, surface=glass, flags=["noSnow"])
    for n, c, r in (("black", lin((40, 41, 45)), 0.92), ("white", white, 0.9), ("red", red, 0.9)):
        put(f"prop_tape_{n}", c, r, avg=[v * 0.55 for v in c], surface=fabric, albedo="prop_tape", normal="prop_tape_n")
    for n, c in (("red", red), ("black", lin((34, 35, 39)))):
        put(f"prop_print_{n}", c, 0.52, normal="prop_layers_n")
    for n, c in (("red", red), ("cream", cream), ("grey", lin((120, 124, 130)))):
        put(f"prop_knit_{n}", c, 0.95, avg=[v * 0.5 for v in c], surface=fabric, albedo="prop_knit", normal="prop_knit_n", flags=["cloth"])
    for n, c in (("red", red), ("white", white), ("grey", lin((128, 132, 138))), ("black", lin((40, 41, 46)))):
        put(f"prop_cotton_{n}", c, 0.95, avg=[v * 0.5 for v in c], surface=fabric, albedo="prop_knit", normal="prop_knit_n", flags=["cloth"])
    for n, c in (("red", red), ("black", lin((30, 32, 38))), ("white", white)):
        put(f"prop_nylon_{n}", c, 0.55, avg=[v * 0.68 for v in c], surface=fabric, albedo="prop_nylon", normal="prop_nylon_n", flags=["cloth"])
    put("prop_fur", lin((214, 196, 170)), 0.95, avg=[0.36, 0.30, 0.22], surface=fabric, albedo="prop_fur", normal="prop_fur_n", flags=["cloth"])
    for n, c in (("red", red), ("white", white), ("black", lin((30, 32, 38)))):
        put(f"prop_envelope_{n}", c, 0.48, avg=[v * 0.78 for v in c], surface=fabric, albedo="prop_envelope", normal="prop_envelope_n")
    put("prop_copper", lin((206, 122, 74)), 0.34, 1.0, metal)
    put("prop_visor", lin((226, 120, 34)), 0.07, 0.75, surface=glass)
    # Cabs move, so their panels cannot use tileSize either. Pure metal and a perfect mirror would be black in there, because
    # reflections do not show the light of the cab's own lamp.
    # Alpha tested, so that its hole is cut out when it breaks and shows the steel behind it.
    put("prop_lift_mirror", lin((172, 178, 184)), 0.08, 0.50, surface=glass, flags=["noSnow", "alphaTest"])
    put("prop_lift_steel", [0.70, 0.71, 0.73], 0.38, 0.30, metal, [0.41, 0.415, 0.417], albedo="metal_brushed_albedo", normal="metal_brushed_normal", flags=["noSnow"])
    put("prop_lift_wood", one, 1.0, surface=wood, avg=[0.128, 0.0682, 0.039], albedo="wood_panel_walnut_albedo", normal="wood_panel_walnut_normal", orm="wood_panel_walnut_orm", flags=["noSnow"])
    put("prop_airship_propeller", lin((32, 33, 37)), 0.35, surface=metal)
    put("prop_led_green", lin((20, 90, 44)), 0.5, emissive=[0.14, 3.6, 0.7], flags=["noSnow"])
    put("prop_beacon", lin((96, 8, 10)), 0.08, surface=glass, flags=["noSnow"])
    put("prop_canopy_red", red, 0.6, avg=[v * 0.68 for v in red], surface=fabric, albedo="prop_nylon", normal="prop_nylon_n", flags=["cloth", "twoSided"])
    put("prop_canopy_white", white, 0.6, avg=[v * 0.68 for v in white], surface=fabric, albedo="prop_nylon", normal="prop_nylon_n", flags=["cloth", "twoSided"])
    put("prop_canopy_black", lin((30, 32, 38)), 0.6, surface=fabric, albedo="prop_nylon", normal="prop_nylon_n", flags=["cloth", "twoSided"])
    path = os.path.join(ROOT, "Assets/props/materials_items/materials.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write("{\n" + ",\n".join(f'  "{k}": {json.dumps(v)}' for k, v in m.items()) + "\n}\n")
    print(len(m), "materials")


if __name__ == "__main__":
    only = set(sys.argv[2:])
    want = lambda n: not only or n in only
    if want("materials"):
        materials()
    if want("atlas"):
        save("prop_items", atlas(), 6, True, True)
    for fn in (tape, frost, knit, nylon, layers, envelope, fur):
        if want(fn.__name__):
            for n, a in fn().items():
                nm = n.endswith("_n")
                save(n, a, 6 if nm else 8 if n != "prop_frost" else 6, not (nm or n.endswith("_orm")), False, nm)
