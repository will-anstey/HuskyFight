"""Book spines and screen pictures. All titles, names and pictures are invented."""
import math
import random

import numpy as np

import ink
import texlib as T
from registry import maps, mat

# ---------------------------------------------------------------- books. One metre of shelf in four rows, each a quarter of the image high.

TITLES = """Fluids in Motion|Signals and Noise|Organic Reactions|Field Notes on Rock|Harbor Cities|The Quiet Machine|Linear Systems|Notes on Weather|Bridges|Heat and Work|A History of Ice|Urban Rail|Coastal Birds
Chance for Engineers|The Night Shift|The Long Semester|Materials Under Load|Compilers by Hand|Old Maps of New Towns|Microbes at Sea|The Salt Road|Circuits|Music and Number|Rooms That Sound Good|Concrete|The Bee Year
Small Economies|Letters from the Fens|Robots That Listen|Tides|Data, Slowly|Law for Builders|Polymers|The Winter Garden|Ethics at Work|Plant Cells|Stone Walls|Vectors|How Rivers Move|Rules of Play|Northern Light
Paper Buildings|Thermal Design|Theory of Crowds|Kitchen Chemistry|Public Health|Orbits|The Late Bus|Learning to See|Bones and Joints|Glass|Two Hundred Knots|The Snow Line|Proofs, Mostly|Fields and Waves|A Short War
The Ferry Clerk|Speaking Plainly|Sleep|Light Metals|Neighbors|The Tenant|Cold Storage|First Aid for Bikes|Machines That Fold|Maps of the Ear""".replace("\n", "|").split("|")
NAMES = "Halvorsen Okafor Brandt Lindqvist Moreau Tanabe Pellegrin Osei Varga Whitlock Castellan Dhillon Ferreira Novak Ashby Koenig Marchetti Sandoval Thorne Yilmaz Abara Quill Rourke Saito Veldt Imani Drummond Petrov Lowell-Reyes Nakata".split()
CLOTH = "#6B1F24 #1F2F4A #22402F #2C2824 #5A3A22 #84765A #3F2A45 #7C3022 #2F4F58 #4A4B50 #57201C #1C3A3E".split()
BRIGHT = "#D94F30 #EDBE36 #2E7FB8 #E9E5DA #1D1D20 #3C9C66 #E3DAC4 #87509B #EC8A2B #17395C #C3D4D8 #B5253B #F0EFEA #55708A #0F6B6B #D8A7A0".split()
GOLD, SILVER = "#C9A65A", "#C4C6C8"
CLASSES = "QA QC QD QH TA TK TN NA PS PR HV HD GV BF RT ML".split()


def _label(p, r, x, w, bottom):
    """The call number sticker of a library."""
    lw = min(w - 2.5, 24)
    if lw < 10:
        return
    x0, y0 = x + (w - lw) / 2, bottom - r.uniform(44, 47)
    p.rect(x0, y0, x0 + lw, y0 + 27, "#EDEBE2", 0.8)
    s = min(5.4, lw / 3.6)
    for i, t in enumerate((r.choice(CLASSES), str(r.integers(9, 980)), "." + "ABCDFGHKLMNPRSTW"[r.integers(16)] + str(r.integers(12, 99)), str(r.integers(1968, 2025)))):
        p.text(x0 + lw / 2, y0 + 6 + i * 6.1, t, "hel-m", s, "#26262A", "ms")


def _title(p, r, x, w, y0, y1, title, author, face, small, color):
    """Reads from top to bottom, as on American spines; thick books carry it across."""
    a, b = y0 + 14, y1 - 54
    if w > 39 and r.random() < 0.65:
        words, lines = title.split(), []
        for q in words:
            if lines and len(lines[-1]) + len(q) < 8:
                lines[-1] += " " + q
            else:
                lines.append(q)
        s = min(13.0, *(0.80 * w / p.width(t, face, 1.0) for t in lines))
        y = a + 12 + s
        for t in lines:
            p.text(x + w / 2, y, t, face, s, color, "ms")
            y += s * 1.12
        p.text(x + w / 2, min(b, y + 16), author, small, min(6.5, 0.8 * w / p.width(author, small, 1.0)), color, "ms")
        return
    s = min(w * 0.56, 17, 0.70 * (b - a) / p.width(title, face, 1.0))
    p.text(x + w / 2, a, title, face, s, color, "lm", turn=-90)
    room = (b - a) - p.width(title, face, s) - 7
    t = min(w * 0.36, 8.5, room / max(1e-3, p.width(author, small, 1.0)))
    if t > 3.2:
        p.text(x + w / 2, b, author, small, t, color, "rm", turn=-90)


def _row(p, r, y, style, tilt, rough, ao):
    """One shelf row whose top is at y. Fills it exactly from 0 to 1000 mm."""
    k, w, books = p.w / 1000, [], []
    while sum(q[0] for q in books) < 985:
        kind = r.choice(("cloth", "paper", "text", "set"), p=style)
        if kind == "set":
            c, v, bw, h = r.choice(CLOTH), int(r.integers(3, 40)), r.uniform(28, 44), r.uniform(236, 245)
            books += [(bw * r.uniform(0.94, 1.06), kind, c, v + i, h, str(r.choice(TITLES)).upper()) if i == 0 else (bw * r.uniform(0.94, 1.06), kind, c, v + i, h, None) for i in range(int(r.integers(3, 7)))]
        else:
            lo, hi = dict(cloth=(18, 46), paper=(9, 30), text=(26, 56))[kind]
            books.append((r.uniform(lo, hi), kind, r.choice(CLOTH if kind == "cloth" else BRIGHT), 0, r.uniform(222, 246) if kind != "paper" else r.uniform(212, 244), None))
    f, x, name = 1000 / sum(q[0] for q in books), 0.0, ""
    for bw, kind, c, vol, h, head in books:
        w, name = bw * f, head or name
        y0, y1, u0, u1 = y + 250 - h, y + 250, x + 0.35, x + w - 0.35
        p.rect(u0, y0, u1, y1, c)
        title, author = str(r.choice(TITLES)), str(r.choice(NAMES))
        dark = np.mean([int(c[i:i + 2], 16) for i in (1, 3, 5)]) < 130
        if kind in ("cloth", "set"):
            fo = GOLD if r.random() < 0.7 else SILVER
            fo = fo if dark else "#2A211A"
            for q in ((6, 8.0), (10, 10.7)) if r.random() < 0.8 else ((8, 8.8),):
                p.rect(u0, y0 + q[0], u1, y0 + q[1], fo)
            p.rect(u0, y1 - 12, u1, y1 - 10.5, fo)
            if kind == "set":
                s = min(8.5, 0.8 * w / max(p.width(t, "bask-b", 1.0) for t in name.split()))
                for i, t in enumerate(name.split()):
                    p.text(x + w / 2, y0 + 30 + i * s * 1.2, t, "bask-b", s, fo, "ms")
                p.text(x + w / 2, y0 + 122, str(vol), "bask-b", min(17, w * 0.45), fo, "ms")
                p.text(x + w / 2, y0 + 138, str(1950 + vol), "bask", min(8, w * 0.25), fo, "ms")
            else:
                if w > 26 and r.random() < 0.4:
                    p.rect(u0 + 1.5, y0 + 20, u1 - 1.5, y0 + 74, ink.tint(c, -0.55))
                _title(p, r, x, w, y0, y1, title, author, r.choice(("bask-b", "hoef-b", "opt-b", "geo")), "bask", fo)
            gloss, bulge = r.uniform(0.80, 0.92), r.uniform(0.7, 1.2)
        else:
            fg = "#F6F3EA" if dark else str(r.choice(("#1A1A1D", "#17395C", "#7A1C22")))
            q = r.random()
            c2 = str(r.choice([v for v in BRIGHT if v != c and (np.mean([int(v[i:i + 2], 16) for i in (1, 3, 5)]) < 130) == dark]))
            if q < 0.35:
                p.rect(u0, y0, u1, y0 + r.uniform(18, 60), c2)
            elif q < 0.55:
                p.rect(u0, y1 - r.uniform(52, 90), u1, y1, c2)
            elif q < 0.7:
                for i in range(5):
                    p.rect(u0, y1 - 92 + i * 7, u1, y1 - 89 + i * 7, c2)
            _title(p, r, x, w, y0, y1, title.upper() if r.random() < 0.5 else title, author, r.choice(("hel-b", "fut-b", "avc-b", "gill-b", "rock-b", "av-h", "bod-b", "din")), "hel-m", fg)
            if w > 13:
                m, my = min(4.5, w * 0.22), y1 - 7.5          # an invented press mark
                [lambda: p.disc(x + w / 2, my, m, fg), lambda: p.poly([(x + w / 2 - m, my + m), (x + w / 2, my - m), (x + w / 2 + m, my + m)], fg), lambda: p.rect(x + w / 2 - m, my - m, x + w / 2 + m, my + m, fg)][r.integers(3)]()
            gloss, bulge = (r.uniform(0.30, 0.52), r.uniform(0.15, 0.4)) if kind == "paper" else (r.uniform(0.38, 0.62), r.uniform(0.5, 0.9))
        if r.random() < 0.86:
            _label(p, r, x, w, y1)
        X0, X1, Y0, Y1 = (int(round(v * k)) for v in (u0, u1, y0, y1))
        t = (np.arange(X0, X1) + 0.5 - X0) / max(1, X1 - X0) * 2 - 1
        tilt[Y0:Y1, X0:X1, 0] = bulge * (0.35 * t + 0.65 * np.sign(t) * np.abs(t) ** 6) + r.normal(0, 0.02)
        rough[Y0:Y1, X0:X1] = gloss
        ao[Y0:Y1, X0:X1] = (1 - 0.45 * np.abs(t) ** 10) * (1 - 0.35 * np.exp(-(Y1 - np.arange(Y0, Y1)) / (5 * k)))[:, None]
        x += w


@maps("book_spines", 2048, detail=2)
def book_spines(n):
    """Library shelves: cloth bindings with gilt titles, bound journals in sets, paperbacks and textbooks, most with a call number."""
    p, r = ink.Page(n, n, 1000, "#0C0A09"), T.rng("spines")
    tilt, rough, ao = np.zeros((n, n, 2), np.float32), np.full((n, n), 0.9, np.float32), np.full((n, n), 0.25, np.float32)
    for i, style in enumerate(((0.30, 0.40, 0.20, 0.10), (0.35, 0.05, 0.05, 0.55), (0.15, 0.35, 0.45, 0.05), (0.60, 0.15, 0.15, 0.10))):
        _row(p, r, i * 250, style, tilt, rough, ao)
    a = ink.printed(p.result(), 0.70, 0.016)
    weave, rub = T.grain(n, "cloth", 0.7), T.noise(n, "rub", 6, 220, 0.8, (1, 4))
    cloth = T.smooth(rough, 0.7, 0.8)
    a = a * np.exp(weave * 0.05 * cloth + rub * 0.035)[..., None] * (0.55 + 0.45 * ao)[..., None]
    return dict(albedo=a, tilt=tilt + T.tilt(weave * 0.00006, 1 / n) * cloth[..., None], rough=np.clip(rough + rub * 0.02, 0.2, 1), ao=ao)


mat("book_spines", "fabric", "book_spines", 1.0, guess="#6E4A3E")


# ---------------------------------------------------------------- screens. Pictures for the emissive map; 1.0 in the picture is the full level of the material.

def picture(p):
    return T.to_linear(np.asarray(p.result(), np.float32) / 255)


@maps("screen", (1024, 640))
def screen(size):
    """The picture of every screen that shows nothing special: a lecture slide, plain enough for a monitor, a television or a till."""
    p = ink.Page(*size, 160)
    p.fade([(0, "#12304F"), (60, "#16466B"), (100, "#0E2740")])
    p.rect(0, 0, 160, 9, "#0B1E33")
    p.text(6, 4.6, "WEEK 12", "av-b", 3.6, "#FFC857", "lm", 0.06)
    p.text(154, 4.6, "11 / 34", "av-d", 3.4, "#9FBBD0", "rm")
    p.text(8, 27, "How heat moves", "av-h", 13.5, "#FFFFFF")
    for i, s in enumerate(("through walls: conduction", "with the air: convection", "across the room: radiation")):
        y = 42 + i * 10
        p.disc(10.5, y - 1.8, 1.5, ("#FFC857", "#FF7D5C", "#66D0C2")[i])
        p.text(15, y, s, "av-d", 5.2, "#DCE8F1")
    x0, y0, x1, y1 = 90, 82, 150, 36
    for i in range(5):
        y = y0 + (y1 - y0) * i / 4
        p.line([(x0, y), (x1, y)], 0.25, "#3B688C", False)
    f = (lambda t: 0.90 * math.exp(-2.6 * t) + 0.06)
    g = (lambda t: 0.10 + 0.62 * (1 - math.exp(-2.2 * t)))
    pts = [(i / 60, f(i / 60), g(i / 60)) for i in range(61)]
    at = (lambda t, v: (x0 + (x1 - x0) * t, y0 + (y1 - y0) * v))
    p.poly([at(t, a) for t, a, _ in pts] + [at(1, 0), at(0, 0)], "#5C4A57")
    p.line([at(t, a) for t, a, _ in pts], 1.1, "#FF7D5C")
    p.line([at(t, b) for t, _, b in pts], 1.1, "#66D0C2")
    p.line([(x0, y1 - 2), (x0, y0), (x1 + 2, y0)], 0.6, "#DCE8F1")
    p.text(x1, y0 + 6, "time", "av", 3.8, "#9FBBD0", "rs")
    p.text(x0 + 13, y1 + 6, "wall", "av-d", 3.8, "#FF9C82")
    p.text(x1, y1 + 10, "room", "av-d", 3.8, "#8FE0D5", "rs")
    p.rect(8, 76, 70, 88, "#1D5A86", 2)
    p.text(12, 82, "Try it: touch a window in January.", "av-d", 3.6, "#FFFFFF", "lm")
    p.rect(0, 98.6, 160 * 11 / 34, 100, "#FFC857")
    return dict(albedo=picture(p))


mat("screen_on", "glass", None, None, (0.02, 0.02, 0.022), rough=0.12, metal=0.0, emissive=1.5 * np.array([0.93, 0.97, 1.0]), flags=["screen"], glow="screen")
@maps("screen_storm", (1024, 576))
def screen_storm(size):
    """What the televisions show: a weather report about the storm of the match."""
    p = ink.Page(*size, 160)
    p.fade([(0, "#0F2036"), (55, "#17395C"), (90, "#0C1A2D")])
    # chart: blocks of houses, the storm around them, the circle that is still quiet
    cx, cy = 116, 44
    r = random.Random(5)
    for i in range(-5, 6):
        for j in range(-4, 5):
            x, y = cx + i * 8.4 + j * 1.1, cy + j * 8.4 - i * 1.1
            w, h = r.uniform(3.4, 6.2), r.uniform(3.2, 5.8)
            p.poly([(x - w / 2, y - h / 2 + 0.4), (x + w / 2, y - h / 2 - 0.4), (x + w / 2, y + h / 2 - 0.4), (x - w / 2, y + h / 2 + 0.4)], "#2C5478")
    p.disc(cx, cy, 15.5, "#2F6E8C")
    for i in range(-1, 2):
        for j in range(-1, 2):
            x, y = cx + i * 8.4 + j * 1.1, cy + j * 8.4 - i * 1.1
            p.rect(x - 2.6, y - 2.3, x + 2.6, y + 2.3, "#8FD0E0", 0.5)
    for k in range(6):                                                       # arms of the storm
        a0 = k * math.pi / 3
        arm = [(cx + (17 + 22 * t) * math.cos(a0 + 1.5 * t), cy + (17 + 22 * t) * 0.98 * math.sin(a0 + 1.5 * t)) for t in np.linspace(0, 1, 24)]
        for m in range(len(arm) - 1):
            p.line(arm[m:m + 2], 1.2 + 4.6 * m / 23, "#DCEBF5" if k % 2 else "#A9C6DB")
    p.ring(cx, cy, 16.2, 1.0, "#FFFFFF")
    p.rect(0, 0, 76, 90, "#0F2036")
    p.poly([(76, 0), (86, 0), (72, 90), (62, 90)], "#0F2036")
    p.rect(0, 0, 160, 9.5, "#B81F2D")
    p.text(6, 5, "STORM DESK", "av-b", 4.4, "#FFFFFF", "lm", 0.08)
    p.rect(139, 2.2, 154, 7.4, "#FFFFFF", 0.8)
    p.text(146.5, 4.9, "LIVE", "av-b", 3.6, "#B81F2D", "mm", 0.06)
    p.text(7, 28, "Nor’easter", "av-h", 12.5, "#FFFFFF")
    p.text(7, 41, "warning", "av-h", 12.5, "#FFC857")
    for i, (k, v) in enumerate((("Wind", "70 mph"), ("Snow", "3 in / hour"), ("Classes", "cancelled"))):
        y = 53 + i * 7.6
        p.text(7, y, k, "av", 4.6, "#9FBBD0")
        p.text(29, y, v, "av-d", 4.6, "#FFFFFF")
    p.rect(0, 79, 160, 90, "#FFC857")
    p.text(6, 84.7, "The storm closes in from all sides. Stay inside the circle.", "av-d", 4.4, "#14243A", "lm")
    return dict(albedo=picture(p))


mat("screen_storm", "glass", None, None, (0.02, 0.02, 0.022), rough=0.12, metal=0.0, emissive=1.5 * np.array([0.93, 0.97, 1.0]), flags=["screen"], glow="screen_storm")
mat("screen_off", "glass", None, None, (0.012, 0.013, 0.014), rough=0.08, metal=0.0, flags=["screen"])
