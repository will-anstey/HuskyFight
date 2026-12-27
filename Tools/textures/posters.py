"""Two sheets of sixteen posters and notices for student events.

prop_posters and prop_posters_b are grids of 4 x 4 cells, cell i at column i % 4 and row i // 4, each 2 : 3 (0.61 x 0.915 m).
Titles sit in the upper part, because notice boards show only the top of a cell. Every event, name and picture is invented
and drawn here from simple shapes.
"""
import math

import numpy as np

import ink
import texlib as T
from registry import maps, mat

CELL = (512, 768)           # pixels; a page is 100 units wide and 150 high


def wave(x0, x1, y, a, l, phase=0.0, n=80):
    return [(x0 + (x1 - x0) * i / n, y + a * math.sin(2 * math.pi * ((x0 + (x1 - x0) * i / n) / l + phase))) for i in range(n + 1)]


def spin(pts, a, x=0.0, y=0.0, s=1.0):
    c, d = math.cos(math.radians(a)), math.sin(math.radians(a))
    return [(x + s * (u * c - v * d), y + s * (u * d + v * c)) for u, v in pts]


def star(x, y, r, n=5, inner=0.42, a=0):
    return spin([(math.sin(i * math.pi / n) * r * (1 if i % 2 == 0 else inner), -math.cos(i * math.pi / n) * r * (1 if i % 2 == 0 else inner)) for i in range(2 * n)], a, x, y)


def rays(p, x, y, color, n, far=220, a=0.0):
    for i in range(n):
        q = [(x, y)] + [(x + far * math.cos(t), y + far * math.sin(t)) for t in ((2 * math.pi * (i + k) / n) + math.radians(a) for k in (0, 0.5))]
        p.poly(q, color)


def dots(p, color, pitch, size, angle=30):
    """Halftone: size(X, Y) gives the dot radius from 0 to 1 of half the pitch."""
    X, Y = p.grid()
    a = math.radians(angle)
    u, v = (X * math.cos(a) + Y * math.sin(a)) / pitch, (Y * math.cos(a) - X * math.sin(a)) / pitch
    d = np.hypot(u - np.round(u), v - np.round(v)) * 2
    p.paint(np.clip((size(X, Y) - d) * pitch * p.k * 0.5 + 0.5, 0, 1), color)


def tabs(p, label, color="#222222", n=9, y=127, face="type-b"):
    """Tear-off strips at the bottom of a notice."""
    w = 100 / n
    for i in range(n):
        if i:
            p.line([(i * w, y), (i * w, 150)], 0.25, "#8C8A84", False)
        for k, t in enumerate(label):
            p.text(w * (i + (k + 0.8) / (len(label) + 0.6)), y + 11.6, t, face, min(3.0, 20.5 / p.width(t, face, 1.0)), color, "mm", turn=90)
    for i in range(50):
        p.line([(i * 2 + 0.3, y), (i * 2 + 1.3, y)], 0.25, "#8C8A84", False)


# ---------------------------------------------------------------- first sheet

def club_fair(p, r):
    cream, C = "#F5ECD8", ["#D8412F", "#1F3158", "#F2B632", "#2B8C84", "#F5ECD8"]
    p.rect(0, 0, 100, 150, cream)
    y = p.block(7, 8, 86, ["FALL CLUB", "FAIR"], "av-h", C[1], 2.8)
    p.text(7, y + 8.5, "200 groups. One quad. Free pins.", "av-d", 5.1, C[0])
    p.text(7, y + 15.5, "THU SEPT 18, 11 TO 3, KRENTZMAN QUAD", "av-b", 3.95, C[1])
    s, y0, last = 17.2, y + 20, -1
    for j in range(int((146 - y0) // s)):
        for i in range(5):
            x, v = 7 + i * s, y0 + j * s
            a, b, c = r.choice(5, 3, replace=False)
            kind = int((last + r.integers(1, 6)) % 6)
            last = kind
            p.rect(x, v, x + s, v + s, C[a])
            if kind == 0:
                q = int(r.integers(4))
                p.pie(x + s * (q in (1, 2)), v + s * (q in (2, 3)), s, (0, 90, 180, 270)[q], (90, 180, 270, 360)[q], C[b])
            elif kind == 1:
                p.pie(x + s / 2, v + s, s / 2, 180, 360, C[b])
                p.pie(x + s / 2, v + s / 2, s / 2, 180, 360, C[c])
            elif kind == 2:
                for k, h in ((s / 2, b), (s / 3, c), (s / 6, a)):
                    p.disc(x + s / 2, v + s / 2, k, C[h])
            elif kind == 3:
                p.poly([(x, v), (x + s, v), (x, v + s)] if r.random() < 0.5 else [(x + s, v), (x + s, v + s), (x, v + s)], C[b])
            elif kind == 4:
                for k in range(9):
                    p.disc(x + s * (1 + 2 * (k % 3)) / 6, v + s * (1 + 2 * (k // 3)) / 6, s * 0.10, C[b])
            else:
                for k in range(3):
                    p.rect(x, v + s * k / 3, x + s, v + s * (k + 0.5) / 3, C[b])


def coop(p, r):
    p.rect(0, 0, 100, 150, "#0E4B5A")
    y = p.block(7, 9, 74, ["CO-OP?"], "fut-b", "#FFFFFF")
    p.block(7, y + 4, 86, ["START HERE"], "fut-b", "#FFB238")
    for i in range(7):
        p.rect(7 + i * 12.6, 138 - i * 11.5, 100, 150, ink.tint("#F27D3A", -0.07 * i))
    x, y = 74, 65.5
    p.disc(x, y - 23, 4.4, "#FFE3C2")
    p.line([(x, y - 17), (x - 1, y - 8)], 6.6, "#123039")
    p.line([(x - 1, y - 7), (x - 4, y)], 2.8, "#123039")
    p.line([(x - 1, y - 7), (x + 3.5, y - 4), (x + 3, y - 1)], 2.8, "#123039")
    p.line([(x + 1, y - 17), (x + 7, y - 22)], 2.2, "#123039")
    p.line([(x - 2, y - 17), (x - 7, y - 11)], 2.2, "#123039")
    p.rect(x - 12, y - 11, x - 4, y - 5, "#FFB238", 0.8)
    p.para(7, 63, ["Drop-in advising", "Tuesdays and Thursdays", "2 to 4 pm, Stearns"], "av-d", 5.0, "#CFE9EC", 1.35)
    p.text(14, 146, "Bring a draft. Leave with a plan.", "av-b", 4.9, "#0E2A33")


def open_mic(p, r):
    p.rect(0, 0, 100, 150, "#2A1238")
    rays(p, 50, 96, "#3C1D50", 18, a=4)
    p.block(7, 9, 86, ["OPEN", "MIC"], "pho-i", "#FFD24A", 2.5)
    p.line([(50, 104), (50, 150)], 3.2, "#0F0717")
    p.poly([(43.5, 92), (56.5, 92), (53.5, 118), (46.5, 118)], "#120919")
    p.poly([(45, 92), (48, 92), (48.4, 117), (47, 117)], "#6A4B80")
    p.disc(50, 80, 14.5, "#C9C3D6")
    for k in range(-5, 6):
        w = math.sqrt(max(0, 14.5 ** 2 - (k * 2.5) ** 2))
        p.line([(50 - w, 80 + k * 2.5), (50 + w, 80 + k * 2.5)], 0.7, "#7C7490", False)
        p.line([(50 + k * 2.5, 80 - w), (50 + k * 2.5, 80 + w)], 0.7, "#7C7490", False)
    p.rect(35, 90, 65, 94.5, "#FF5D73", 2)
    p.ring(50, 80, 20, 1.4, "#FF5D73", 200, 250), p.ring(50, 80, 20, 1.4, "#FF5D73", 290, 340)
    p.ring(50, 80, 26, 1.4, "#FF5D73", 205, 245), p.ring(50, 80, 26, 1.4, "#FF5D73", 295, 335)
    p.para(7, 126, ["songs,", "stories,", "bad jokes"], "av-d", 5.6, "#F3E9FF", 1.25)
    p.para(93, 126, ["Fridays 8 pm", "the basement", "stage, Curry"], "av-d", 5.0, "#FFD24A", 1.4, "rs")


def lost_scarf(p, r):
    p.rect(0, 0, 100, 150, "#F7F5EF")
    p.block(8, 8, 84, ["LOST"], "impact", "#1C1C1E")
    p.text(50, 53, "ONE GREY SCARF, RED STRIPES", "type-b", 5.2, "#1C1C1E", "ms")
    c = [(x, 76 + 7 * math.sin(x / 11)) for x in np.linspace(14, 86, 90)]
    p.line([(x, y + 1.6) for x, y in c], 13, "#D5D2CA", False)
    p.line(c, 13, "#8E9196", False)
    for i in list(range(6, 18, 4)) + list(range(72, 86, 4)):
        (x0, y0), (x1, y1) = c[i], c[i + 2]
        a = math.atan2(y1 - y0, x1 - x0) + math.pi / 2
        p.line([(x0 - 6.4 * math.cos(a), y0 - 6.4 * math.sin(a)), (x0 + 6.4 * math.cos(a), y0 + 6.4 * math.sin(a))], 1.7, "#B3272D", False)
    for (x, y), d in ((c[0], -1), (c[-1], 1)):
        for k in range(7):
            p.line([(x, y - 5.6 + k * 1.9), (x + d * 6, y - 6.5 + k * 2.2 + r.normal(0, 0.5))], 0.8, "#6E7176")
    p.para(50, 97, ["Knitted by my grandmother.", "Last seen on the second floor of Snell,", "by the windows, on a Tuesday."], "type", 4.1, "#2A2A2C", 1.35, "ms")
    p.text(50, 119, "REWARD: COOKIES", "type-b", 6.4, "#B3272D", "ms")
    tabs(p, ["SCARF?", "ask for Mina", "Snell desk"])


def a_cappella(p, r):
    p.rect(0, 0, 100, 150, "#FF6A55")
    p.block(7, 9, 86, ["ZERO", "GUITARS"], "avc-h", "#FFF4E2", 3)
    faces = [(20, 104, 15, "#26335E"), (50, 96, 19, "#FFD166"), (81, 105, 14.5, "#1E8A7B"), (34, 128, 13, "#FFF4E2"), (66, 129, 13.5, "#7A2E5D")]
    for x, y, s, c in faces:
        for k in (1.28, 1.52):
            p.ring(x, y, s * k, 0.9, "#FFB3A4", 215, 325)
    for i, (x, y, s, c) in enumerate(faces):
        p.disc(x, y, s, c)
        d = "#1A1A28" if c in ("#FFD166", "#FFF4E2") else "#FFF4E2"
        p.disc(x, y + s * 0.30, s * (0.26, 0.38, 0.22, 0.30, 0.34)[i], d, s * (0.40, 0.42, 0.30, 0.42, 0.30)[i])
        for e in (-1, 1):
            p.ring(x + e * s * 0.38, y - s * 0.22, s * 0.16, s * 0.09, d, 180, 360) if i % 2 else p.disc(x + e * s * 0.38, y - s * 0.25, s * 0.09, d)
    p.text(7, 71, "An a cappella night: five groups, forty voices", "av-d", 3.95, "#40120C")
    p.text(93, 147, "SAT NOV 15, 7:30 PM", "av-b", 4.2, "#40120C", "rs")


CUP = """....#..#..#.....
.....#..#..#....
....#..#..#.....
................
.############...
.#----------####
.#----------#..#
.#----------#..#
.#----------#..#
.#----------####
.#----------#...
.#----------#...
..#--------#....
...########.....
################
.##############.""".splitlines()


def hackathon(p, r):
    p.rect(0, 0, 100, 150, "#0B1026")
    for i in range(26):
        p.line([(i * 4, 0), (i * 4, 150)], 0.12, "#17204A", False)
    for i in range(38):
        p.line([(0, i * 4), (100, i * 4)], 0.12, "#17204A", False)
    p.block(8, 9, 84, ["36 HOURS"], "menlo-b", "#5CFFB1")
    p.text(8, 34, "> build something strange_", "menlo-b", 5.4, "#E9F0FF")
    for j, row in enumerate(CUP):
        for i, c in enumerate(row):
            if c != ".":
                p.rect(18 + i * 4, 44 + j * 4, 18 + i * 4 + 3.8, 44 + j * 4 + 3.8, "#5CFFB1" if c == "#" and j > 3 else "#FF5FA2" if c == "#" else ("#7B4B2A" if j < 8 else "#5F3820"))
    p.para(8, 120, ["student hackathon, JAN 23 to 25", "ISEC atrium, teams of 1 to 4", "beginners very welcome", "sleep optional"], "menlo", 4.3, "#B9C6EE", 1.55)


def home_opener(p, r):
    p.rect(0, 0, 100, 150, "#B51226")
    for i in range(-4, 9):
        p.poly([(i * 26, 150), (i * 26 + 9, 150), (i * 26 + 9 + 62, 0), (i * 26 + 62, 0)], "#A30E20")
    y = p.block(7, 9, 86, ["WEAR RED", "BE LOUD"], "avc-h", "#FFFFFF", 3.5)
    p.line([(16, 72), (66, 126)], 5.0, "#17171A")
    p.line([(14.5, 70.4), (25, 81.8)], 6.0, "#EDEAE2")
    p.poly([(62, 124), (68, 119), (75, 126), (93, 126), (95, 131), (90, 134), (70, 134)], "#17171A")
    for k in range(4):
        p.line([(76 + k * 4, 126.5), (74.5 + k * 4, 133.6)], 1.0, "#EDEAE2", False)
    p.disc(34, 128, 10, "#000000", 3.6), p.rect(24, 124, 44, 128, "#000000"), p.disc(34, 124, 10, "#2B2B30", 3.6)
    p.para(93, 81, ["HOME OPENER", "FRI OCT 10", "7 PM"], "av-h", 6.2, "#FFFFFF", 1.25, "rs")
    p.text(50, 146, "student section opens at 6, bring your own voice", "av-d", 3.75, "#FFD9D9", "ms")


def last_train(p, r):
    p.fade([(0, "#0A0B10"), (90, "#1B1D28"), (150, "#050507")])
    X, Y = p.grid()
    a = np.abs((X - 50) / np.maximum(Y - 66, 0.5))
    p.paint(np.clip(1.15 - a * 1.5, 0, 1) * np.clip((Y - 66) / 6, 0, 1) * np.clip(1.25 - (Y - 66) / 90, 0, 1) * 0.85, "#F5D77E")
    p.block(9, 10, 82, ["THE LAST", "TRAIN"], "did-b", "#F3E7C4", 3.5)
    p.rect(36, 55, 64, 78, "#0C0D12", 4)
    p.rect(39.5, 58, 49, 66, "#F5D77E", 1), p.rect(51, 58, 60.5, 66, "#F5D77E", 1)
    p.disc(50, 72, 3.2, "#FFFBE8")
    p.paint(np.clip(1 - np.hypot(X - 50, Y - 72) / 16, 0, 1) ** 2 * 0.9, "#FFF3C4")
    for e in (-1, 1):
        p.poly([(50 + e * 5, 80), (50 + e * 6, 80), (50 + e * 33, 150), (50 + e * 28, 150)], "#1A1712")
    for k in range(9):
        y = 84 + 66 * (k / 8) ** 1.9
        w = 8 + (y - 80) * 0.52
        p.rect(50 - w, y, 50 + w, y + 0.6 + (y - 80) * 0.035, "#1A1712")
    p.rect(54, 97, 57.6, 118, "#050507", 1.6), p.disc(55.8, 94.6, 2.3, "#050507"), p.rect(52.4, 92.6, 59.2, 93.7, "#050507")
    p.text(50, 144, "MIDNIGHT MOVIE CLUB, SATURDAY 11:59 PM", "did-b", 3.7, "#F3E7C4", "ms", 0.03)


def black_hole(p, r):
    p.rect(0, 0, 100, 150, "#07070B")
    X, Y = p.grid()
    x, y = X - 50, (Y - 104) * 2.6 + (X - 50) * 0.35
    d, a = np.hypot(x, y), np.arctan2(y, x)
    n = np.sin(d * 1.9) * 0.25 + np.sin(d * 0.71 + 2 * a) * 0.2 + 0.7
    disk = np.clip((d - 17) / 5, 0, 1) * np.exp(-np.maximum(d - 21, 0) / 13) * n * (1 + 0.55 * np.cos(a + 0.5))
    hot = np.dstack([np.clip(disk * 2.2, 0, 1), np.clip(disk * 1.25 - 0.06, 0, 1), np.clip(disk * 0.9 - 0.22, 0, 1)])
    p.paint(np.clip(disk * 3, 0, 1), hot)
    h = np.hypot(X - 50, Y - 101)
    p.paint(np.clip((15.5 - h) * 6, 0, 1), "#000000")
    p.paint(np.exp(-((h - 16.4) / 0.55) ** 2), "#FFE3B0")
    front = np.where(Y > 104, disk, 0)
    p.paint(np.clip(front * 3, 0, 1) * (Y > 104), hot)
    for _ in range(90):
        q = r.uniform(0, 100), r.uniform(0, 150)
        if abs(q[1] - 104) > 24:
            p.disc(*q, r.uniform(0.08, 0.28), "#C9D2F2")
    p.block(7, 9, 86, ["HOW LOUD", "IS A BLACK", "HOLE?"], "fut-b", "#FFFFFF", 3.0, 21)
    p.para(7, 139, ["A public lecture without equations", "WED 6 PM, Churchill Hall"], "fut", 4.6, "#FFC98A", 1.4)


def roommate(p, r):
    p.rect(0, 0, 100, 150, "#FBE98B")
    p.block(8, 9, 84, ["ROOMMATE", "WANTED"], "mark", "#1D2A6B", 2.6)
    p.poly([(16, 72), (34, 56), (52, 72)], "#C2412D"), p.rect(20, 72, 48, 92, "#FFFDF2")
    p.rect(24, 76, 31, 83, "#7DB7D9"), p.rect(37, 78, 44, 92, "#1D2A6B"), p.line([(27.5, 76), (27.5, 83)], 0.5, "#FFFDF2", False)
    x, y = 72, 80
    p.disc(x, y + 6, 11, "#33333A", 8), p.disc(x - 4, y - 7, 6.6, "#33333A")
    p.poly([(x - 10, y - 9), (x - 9.4, y - 17), (x - 4.6, y - 12)], "#33333A"), p.poly([(x + 2.2, y - 9), (x + 1.4, y - 17), (x - 3.4, y - 12)], "#33333A")
    p.line([(x + 10, y + 8), (x + 17, y + 3), (x + 15, y - 6)], 2.0, "#33333A")
    p.disc(x - 6.4, y - 8, 1.0, "#FBE98B"), p.disc(x - 1.8, y - 8, 1.0, "#FBE98B")
    p.para(8, 101, ["sunny-ish room, short walk to campus", "must like: plants, quiet before nine,", "one loud cat (his name is Gerald)"], "note", 4.7, "#1D2A6B", 1.45)
    p.text(8, 123, "available from January", "note", 4.7, "#C2412D")
    tabs(p, ["ROOM?", "find Theo", "Hayden 12"], "#1D2A6B", face="mark-t")


def go_somewhere(p, r):
    p.fade([(0, "#FCE1B6"), (62, "#F6A56A"), (110, "#D9655A"), (150, "#7A2F52")])
    p.block(7, 9, 86, ["GO SOME", "WHERE"], "gill-k", "#5B1F3F", 3)
    p.disc(66, 78, 15, "#FFF4D6")
    for c, y, a, s in (("#C95A55", 92, 7, 1), ("#93385A", 104, 9, 2), ("#5B1F4A", 117, 8, 3), ("#331239", 131, 5, 4)):
        q = np.random.default_rng(s)
        xs = np.linspace(-5, 105, 14)
        ys = y - a * q.uniform(-0.6, 1.2, 14) * (np.arange(14) % 2 * 2 - 0.6)
        p.poly(list(zip(xs, ys)) + [(105, 150), (-5, 150)], c)
    p.poly(spin([(-9, 0), (9, 0), (1, 2.4)], -22, 30, 72), "#5B1F3F"), p.poly(spin([(-2, 0), (4, 0), (-4, -6)], -22, 30, 72), "#5B1F3F"), p.poly(spin([(-9, 0), (-7, 0), (-10.5, -3.6)], -22, 30, 72), "#5B1F3F")
    p.para(7, 137, ["global semester fair: 40 cities, one afternoon", "OCT 2, 12 to 4, indoor quad"], "gill-b", 4.0, "#FCE1B6", 1.4)


def blood_drive(p, r):
    p.rect(0, 0, 100, 150, "#FFF8F1")
    p.block(7, 9, 86, ["GIVE A PINT", "GET A COOKIE"], "fut-k", "#C9182B", 3)
    x, y, s = 35, 98, 20
    q = [(x + s * math.cos(t), y + s * math.sin(t)) for t in np.linspace(math.radians(-32), math.radians(212), 60)]
    p.poly(q + [(x - s * 0.42, y - s * 1.05), (x, y - s * 1.85), (x + s * 0.42, y - s * 1.05)], "#D61F33")
    p.ring(x, y + 1, 8, 1.5, "#FFF8F1", 25, 155), p.disc(x - 6, y - 3, 1.6, "#FFF8F1"), p.disc(x + 6, y - 3, 1.6, "#FFF8F1")
    p.ring(x, y, 15.5, 1.8, "#F2707C", 150, 205)
    p.disc(72, 104, 16.5, "#B9803F"), p.disc(72, 103, 16, "#D39A54")
    for a, b in ((64, 97), (75, 93), (81, 103), (70, 107), (61, 108), (78, 113), (69, 116)):
        p.disc(a, b, 1.9, "#4C2A17")
    p.disc(86, 92, 6.5, "#FFF8F1"), p.disc(81, 87.5, 3.4, "#FFF8F1")
    p.para(50, 131, ["CAMPUS BLOOD DRIVE", "WED + THU, 10 to 5, Curry"], "av-b", 5.4, "#3A1216", 1.35, "ms")
    p.text(50, 146.5, "walk in, or sign up at the front desk", "av", 3.9, "#3A1216", "ms")


def ropes(p, r):
    p.rect(0, 0, 100, 150, "#E9E2CF")
    p.block(7, 9, 86, ["LEARN", "THE ROPES"], "avc-h", "#1E3D36", 3)
    p.poly([(-6, 150), (30, 84), (44, 104), (66, 58), (108, 150)], "#1E3D36")
    p.poly([(66, 58), (55, 81), (61, 78), (65, 84), (70, 77), (76, 82)], "#FFFFFF"), p.poly([(30, 84), (23, 97), (28, 95), (32, 99), (37, 94)], "#FFFFFF")
    p.poly([(66, 58), (76, 82), (72, 100), (84, 118), (80, 150), (108, 150)], "#152C27")
    c = [(66 + 12 * math.sin(t * 1.25) * (0.25 + t / 9), 60 + t * 10.4) for t in np.linspace(0, 9, 140)]
    p.line(c, 1.5, "#F0692F")
    p.disc(64, 86, 2.2, "#F2C14E"), p.line([(64, 88), (65, 95)], 3.4, "#F2C14E"), p.line([(65, 95), (61, 100)], 1.6, "#F2C14E"), p.line([(65, 95), (68, 101)], 1.6, "#F2C14E"), p.line([(64, 89), (68, 83)], 1.4, "#F2C14E"), p.line([(64, 90), (59, 87)], 1.4, "#F2C14E")
    p.para(7, 135, ["climbing club, beginner nights", "Mondays 7 pm, shoes provided"], "av-b", 4.5, "#E9E2CF", 1.4)


def errands(p, r):
    p.rect(0, 0, 100, 150, "#F3D9C4")
    p.block(8, 10, 84, ["A COMEDY", "OF ERRANDS"], "bod-b", "#33202B", 4)
    p.rect(0, 122, 100, 150, "#6B3B3F")
    for i, c in enumerate(("#2F6F73", "#D9903D", "#8D3B4B", "#3E4F86", "#6F8A4B")):
        x = 6 + i * 18.4
        p.rect(x - 1.2, 63, x + 15.2, 122, "#FFF3E6")
        if i == 2:
            p.rect(x, 64.5, x + 14, 122, "#FFE08A")
            p.poly([(x, 64.5), (x + 5.5, 67), (x + 5.5, 126), (x, 122)], c)
            p.disc(x + 9.5, 91, 2.6, "#33202B"), p.rect(x + 7.4, 94, x + 12, 112, "#33202B", 2), p.rect(x + 7.8, 111, x + 9.2, 122, "#33202B"), p.rect(x + 10.2, 111, x + 11.6, 122, "#33202B")
            p.poly([(x, 122), (x + 14, 122), (x + 24, 150), (x - 6, 150)], "#C98C52")
            p.poly([(x + 7.5, 122), (x + 12, 122), (x + 17, 142), (x + 8, 142)], "#6B3B3F")
            continue
        p.rect(x, 64.5, x + 14, 122, c)
        for a, b in ((68, 88), (92, 117)):
            p.rect(x + 2.4, a, x + 11.6, b, ink.tint(c, -0.18))
        p.disc(x + 12.2, 92, 0.9, "#F2D27A")
    p.text(8, 56.5, "a play in two acts and one grocery list", "bod-i", 5.2, "#8D3B4B")
    p.para(8, 139, ["NOV 6, 7, 8 at 8 pm", "the studio theatre, Ryder"], "bask-b", 4.7, "#FFF4E4", 1.35)


def dodgeball(p, r):
    p.rect(0, 0, 100, 150, "#FFC928")
    y = p.block(7, 9, 86, ["DODGE.", "DUCK.", "SIGN UP."], "impact", "#1B1B1F", 2.6, 27)
    for x, v, s, a in ((66, 111, 17, 205), (24, 118, 9.5, 160), (90, 86, 5.5, 215)):
        for k in (-0.62, 0, 0.62):
            t = math.radians(a)
            ox, oy = -math.sin(t) * k * s, math.cos(t) * k * s
            p.line([(x + ox + math.cos(t) * s * 1.15, v + oy + math.sin(t) * s * 1.15), (x + ox + math.cos(t) * s * 2.2, v + oy + math.sin(t) * s * 2.2)], s * 0.10, "#1B1B1F")
        p.disc(x, v, s, "#D8232F"), p.disc(x - s * 0.1, v - s * 0.1, s * 0.86, "#E8444B")
        p.ring(x, v, s * 0.55, s * 0.07, "#B0182A", 20, 160), p.ring(x + s * 0.2, v - s * 0.9, s * 0.9, s * 0.07, "#B0182A", 60, 120)
        p.disc(x - s * 0.4, v - s * 0.45, s * 0.16, "#FF9AA0")
    p.para(7, 139, ["intramural dodgeball, teams of six", "Sundays at 5, Marino, court 2"], "av-b", 4.6, "#1B1B1F", 1.35)


def stargazing(p, r):
    p.fade([(0, "#0D1238"), (80, "#2B2A6B"), (125, "#7C4B8E"), (150, "#E08B86")])
    for _ in range(170):
        p.disc(r.uniform(0, 100), r.uniform(0, 118), abs(r.normal(0, 0.22)) + 0.08, "#E8ECFF")
    p.block(7, 10, 86, ["ROOFTOP", "STARS"], "fut-b", "#FFF3D1", 3)
    D = [(24, 78), (30, 69), (36, 76), (52, 80), (70, 78), (80, 68), (76, 84), (78, 100), (68, 90), (46, 92), (42, 106), (36, 90), (26, 86)]
    for a, b in ((0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (4, 6), (6, 7), (6, 8), (8, 9), (9, 10), (9, 11), (11, 12), (12, 0), (11, 2)):
        p.line([D[a], D[b]], 0.35, "#9FB1F0")
    for i, (x, y) in enumerate(D):
        p.poly(star(x, y, 2.1 if i in (0, 5, 7) else 1.4, 4, 0.32), "#FFF3D1")
    p.pie(76, 141, 13, 180, 360, "#1A1233"), p.rect(63, 141, 89, 150, "#1A1233"), p.poly([(73, 128), (76, 128), (87, 118), (85, 116)], "#1A1233")
    p.rect(0, 146, 100, 150, "#1A1233")
    p.para(7, 126, ["astronomy club", "first clear Tuesday, 9 pm", "bring a blanket"], "fut", 4.6, "#FFF3D1", 1.4)


# ---------------------------------------------------------------- second sheet

def therapy_dogs(p, r):
    p.rect(0, 0, 100, 150, "#BFE3DC")
    p.block(7, 9, 86, ["PET A DOG", "FAIL LESS"], "round", "#24443F", 3.5)
    p.disc(50, 158, 40, "#B9733D", 34)
    p.disc(50, 97, 25, "#C98348", 24)
    p.disc(25, 96, 8.5, "#7A4520", 19), p.disc(75, 96, 8.5, "#7A4520", 19)
    p.disc(50, 107, 13, "#F6E3C8", 11.5), p.poly([(46, 74), (54, 74), (53, 98), (47, 98)], "#F6E3C8")
    p.disc(50, 101.5, 5, "#2B1A12", 3.6), p.disc(48.4, 100.4, 1.2, "#8C7566", 0.8)
    p.line([(50, 104), (50, 109)], 0.9, "#2B1A12"), p.ring(45.5, 108, 4.5, 0.9, "#2B1A12", 10, 150), p.ring(54.5, 108, 4.5, 0.9, "#2B1A12", 30, 170)
    p.poly([(47, 111.5), (53, 111.5), (52.6, 117), (50, 119), (47.4, 117)], "#E8717A")
    for e in (-1, 1):
        p.disc(50 + e * 11, 91, 3.4, "#2B1A12"), p.disc(50 + e * 11 - 1, 89.8, 1.1, "#FFFFFF"), p.ring(50 + e * 11, 88, 6, 1.2, "#7A4520", 215, 325)
    p.rect(26, 128, 74, 134, "#D8412F", 3), p.disc(50, 137, 4, "#F2C14E")
    p.text(8, 47, "finals week, Snell lobby, noon to 2", "av-b", 4.4, "#2B4B49")


def bike_fix(p, r):
    p.rect(0, 0, 100, 150, "#F2E7D0")
    p.block(7, 9, 86, ["FREE", "BIKE FIX"], "din-c", "#C8482A", 3.5)
    x, y, s = 58, 112, 35
    for i in range(28):
        a = 2 * math.pi * i / 28
        b = a + (0.42 if i % 2 else -0.42)
        p.line([(x + 4 * math.cos(b), y + 4 * math.sin(b)), (x + (s - 2) * math.cos(a), y + (s - 2) * math.sin(a))], 0.35, "#4B6A6B", False)
    p.ring(x, y, s, 3.0, "#1D3B40"), p.ring(x, y, s - 2.6, 1.0, "#8FAFAE"), p.disc(x, y, 5, "#1D3B40"), p.disc(x, y, 2, "#F2E7D0")
    p.line([(x, y), (x - 26, y - 46), (x - 44, y - 44)], 2.8, "#C8482A"), p.line([(x - 26, y - 46), (x - 60, y)], 2.8, "#C8482A")
    p.poly(spin([(-3, -18), (3, -18), (2.2, 10), (6, 14), (6, 20), (2.5, 22), (2.5, 16), (-2.5, 16), (-2.5, 22), (-6, 20), (-6, 14), (-2.2, 10)], 38, 24, 112), "#E3A72F")
    p.rect(0, 137, 100, 150, "#1D3B40")
    p.text(50, 143.5, "Thursdays 4 to 6, Centennial Common", "av-b", 4.5, "#F2E7D0", "mm")


def salsa(p, r):
    p.rect(0, 0, 100, 150, "#D61F5B")
    for i, c in enumerate(("#E8432E", "#F2762E", "#F9A62B", "#FFD45E")):
        q = wave(0, 100, 74 + i * 16, 9, 62, 0.13 * i)
        p.poly(q + [(100, 150), (0, 150)], c)
    p.text(50, 43, "Salsa", "sign", 52, "#FFF2D8", "ms", turn=4)
    p.text(94, 58, "NIGHT", "av-h", 13, "#FFD45E", "rs", 0.08)
    c = "#3A0E2B"
    p.disc(41, 74, 4.4, c), p.line([(41, 80), (39, 97)], 7, c), p.line([(39, 97), (33, 114), (38, 132)], 3.8, c), p.line([(39, 97), (47, 113), (44, 133)], 3.8, c), p.line([(41, 82), (52, 78), (60, 68)], 2.7, c), p.line([(41, 82), (50, 90), (57, 92)], 2.7, c)
    c = "#8C1246"
    p.disc(64, 77, 4.2, c), p.line([(64, 83), (62, 97)], 6, c), p.poly([(58, 95), (67, 95), (80, 120), (52, 117)], c), p.line([(59, 116), (54, 134)], 3.0, c), p.line([(70, 117), (80, 131)], 3.0, c), p.line([(64, 84), (60, 68)], 2.5, c), p.line([(64, 85), (72, 92), (64, 96)], 2.5, c)
    p.text(50, 141, "no partner? no problem. lesson at 8, dancing at 9", "av-d", 3.8, "#3A0E2B", "ms")
    p.text(50, 147.5, "WED, Curry ballroom", "av-b", 4.6, "#3A0E2B", "ms")


def chess(p, r):
    p.rect(0, 0, 100, 150, "#EFE9DC")
    p.block(7, 9, 86, ["YOUR", "MOVE"], "did-b", "#1A1A1C", 3.5)
    y0, h = 86, 64
    at = (lambda u, v: (50 + (u - 4) * (8.6 + 19 * v), y0 + h * v ** 1.25))
    for j in range(5):
        for i in range(-2, 10):
            if (i + j) % 2:
                p.poly([at(i, j / 5), at(i + 1, j / 5), at(i + 1, (j + 1) / 5), at(i, (j + 1) / 5)], "#1A1A1C")
    p.poly([(41, 120), (60, 121), (100, 104), (100, 92)], "#6E675C")
    x, y, c = 48, 122, "#B8322A"
    p.disc(x, y, 14, c, 5), p.rect(x - 14, y - 4, x + 14, y, c), p.disc(x, y - 4, 14, ink.tint(c, 0.12), 5)
    p.poly([(x - 9, y - 6), (x + 9, y - 6), (x + 4, y - 34), (x - 4, y - 34)], c)
    p.disc(x, y - 34, 8, ink.tint(c, 0.12), 2.4), p.disc(x, y - 43, 8.6, c), p.disc(x - 3, y - 46, 2.2, "#E58A80")
    p.para(93, 73, ["chess club", "Tuesdays at 7", "Curry, 2nd floor"], "bask-i", 4.9, "#1A1A1C", 1.25, "rs")


def own_mug(p, r):
    p.rect(0, 0, 100, 150, "#F7F1E3")
    p.block(7, 9, 86, ["BRING YOUR", "OWN MUG"], "gill-k", "#2F4B3A", 3)
    C = ["#D65A31", "#2F7F79", "#E9B44C", "#2F4B3A", "#8FB9AA", "#A63D40", "#4A5D8A", "#EFA48B", "#6B8F47"]
    for i in range(9):
        x, y, c = 20 + (i % 3) * 28, 62 + (i // 3) * 25, C[i]
        p.ring(x + 10, y + 7, 4.4, 2.2, ink.tint(c, -0.15))
        p.rect(x - 9, y - 2, x + 9, y + 17, c, 2.5), p.rect(x - 9, y - 2, x + 9, y + 3, c), p.disc(x, y - 2, 9, ink.tint(c, 0.35), 2.4), p.disc(x, y - 1.7, 7.6, "#4A2C1A", 1.8)
        q = i % 4
        if q == 0:
            p.rect(x - 9, y + 6, x + 9, y + 9, "#F7F1E3")
        elif q == 1:
            for k in range(3):
                p.disc(x - 5 + k * 5, y + 8.5, 1.5, "#F7F1E3")
        elif q == 2:
            p.poly(star(x, y + 8.5, 4.4), "#F7F1E3")
        else:
            p.line(wave(x - 8.4, x + 8.4, y + 8.5, 1.8, 5.6), 1.0, "#F7F1E3", False)
    p.para(50, 138, ["Save thirty cents and one small planet.", "every campus cafe, all semester"], "gill-b", 4.8, "#2F4B3A", 1.4, "ms")


def game_night(p, r):
    p.rect(0, 0, 100, 150, "#23395B")
    p.block(7, 9, 86, ["GAME NIGHT"], "rock-b", "#F6C85F")
    p.text(7, 32, "The rules will be explained exactly once.", "rock", 4.4, "#DCE6F2")
    for x, y, s, a, c, n in ((34, 72, 17, -14, "#E4572E", 5), (70, 88, 14, 18, "#F4F1E8", 3)):
        p.poly(spin([(-s, -s), (s, -s), (s, s), (-s, s)], a, x + 1.6, y + 2), "#16263F")
        p.poly(spin([(-s, -s), (s, -s), (s, s), (-s, s)], a, x, y), c)
        d = "#23395B" if n == 3 else "#F4F1E8"
        for u, v in {5: ((-1, -1), (1, -1), (0, 0), (-1, 1), (1, 1)), 3: ((-1, -1), (0, 0), (1, 1))}[n]:
            (q,) = spin([(u * s * 0.55, v * s * 0.55)], a, x, y)
            p.disc(*q, s * 0.17, d)
    for i, c in enumerate(("#3BB273", "#F6C85F", "#E4572E", "#7768AE")):
        x, y = 16 + i * 22, 122
        p.poly([(x - 8, y + 9), (x + 8, y + 9), (x + 3, y - 6), (x - 3, y - 6)], c), p.disc(x, y - 9, 4.6, c), p.disc(x, y + 9, 8, ink.tint(c, -0.2), 2.4)
    p.para(50, 141, ["THURSDAYS 7 PM, SPEARE COMMON ROOM", "snacks if you bring them"], "av-b", 4.1, "#DCE6F2", 1.4, "ms")


def basement_radio(p, r):
    p.rect(0, 0, 100, 150, "#F4E4C1")
    for i, c in enumerate(("#E2703A", "#EFA93F", "#5B8E7D", "#2C5364", "#C44536", "#F4E4C1", "#2C5364")):
        p.disc(50, 104, 62 - i * 9, c)
    p.rect(0, 0, 100, 47, "#F4E4C1")
    p.block(7, 9, 86, ["BASEMENT", "RADIO"], "avc-h", "#C44536", 3)
    p.poly([(50, 76), (41, 128), (44.5, 128), (50, 92), (55.5, 128), (59, 128)], "#F4E4C1")
    for y in (100, 110, 120):
        w = (y - 78) * 0.17
        p.line([(50 - w, y), (50 + w, y)], 1.0, "#F4E4C1", False)
    p.disc(50, 75, 2.6, "#FFFFFF")
    p.rect(0, 131, 100, 150, "#2C5364")
    p.para(50, 139.5, ["student-run, mostly on time", "tune in under the stairs, Ell Hall"], "av-b", 4.6, "#F4E4C1", 1.4, "ms")


def out_loud(p, r):
    p.rect(0, 0, 100, 150, "#111114")
    p.poly([(8, 8), (92, 8), (92, 104), (50, 104), (30, 124), (32, 104), (8, 104)], "#F2EFE6")
    y = p.block(14, 15, 72, [("fut-k", "#111114", "SAY"), ("bod-b", "#D7263D", "it"), ("fut-k", "#111114", "OUT"), ("type-b", "#1B65A6", "LOUD")], None, None, 3.2, 36)
    p.text(92, 127.4, "poetry slam", "bod-i", 7, "#F2EFE6", "rs")
    p.para(92, 134, ["three minutes each, no props", "THU NOV 20, 8 PM, the basement stage"], "av-d", 3.9, "#F2EFE6", 1.45, "rs")


def integrals(p, r):
    p.rect(0, 0, 100, 150, "#2C4A3E")
    X, Y = p.grid()
    n = T.noise(1536, "chalk", 2, 40, 1.0)[: p.im.height, : p.im.width]
    p.paint(np.clip(n * 0.06 + 0.06, 0, 0.3), "#B8CFC2")
    p.rect(0, 0, 100, 3.5, "#8A5A33"), p.rect(0, 146.5, 100, 150, "#8A5A33"), p.rect(0, 0, 3.5, 150, "#8A5A33"), p.rect(96.5, 0, 100, 150, "#8A5A33")
    p.block(10, 12, 80, ["STUCK ON", "AN INTEGRAL?"], "chalk", "#F3F1E7", 4)
    f = (lambda x: 104 - 26 * math.exp(-((x - 44) / 15) ** 2) - 11 * math.exp(-((x - 74) / 9) ** 2))
    for i in range(24):
        x = 28 + i * 1.7
        p.line([(x, 112), (min(x + 7, 69), max(f(min(x + 7, 69)), 112 - 24))], 0.35, "#F4C95D", False) if f(x + 3) < 110 else None
    p.line([(14, 112), (90, 112)], 0.8, "#F3F1E7"), p.line([(18, 118), (18, 58)], 0.8, "#F3F1E7")
    p.line([(x, f(x)) for x in np.linspace(19, 89, 90)], 1.1, "#F08A7B")
    p.line([(28, 112), (28, f(28))], 0.6, "#F3F1E7"), p.line([(69, 112), (69, f(69))], 0.6, "#F3F1E7")
    p.text(28, 118, "a", "bask-i", 6, "#F3F1E7", "ms"), p.text(69, 118.6, "b", "bask-i", 6, "#F3F1E7", "ms")
    p.para(50, 129, ["so were we. free tutoring", "every day 10 to 8, Lake Hall"], "note", 5.6, "#F3F1E7", 1.5, "ms")


def bake_sale(p, r):
    p.rect(0, 0, 100, 150, "#FFE3E3")
    for i in range(0, 20, 2):
        p.rect(i * 5, 0, i * 5 + 5, 150, "#FFD3D6")
    p.block(7, 9, 86, ["BAKE", "SALE"], "coch", "#8A2846", 4)
    for x, y, s, c in ((30, 112, 1.0, "#F48FB1"), (69, 114, 1.12, "#8FD3C8"), (50, 92, 0.85, "#FFF1C9")):
        p.poly([(x - 13 * s, y), (x + 13 * s, y), (x + 9 * s, y + 19 * s), (x - 9 * s, y + 19 * s)], "#C27B4B")
        for k in range(-3, 4):
            p.line([(x + k * 3.7 * s, y), (x + k * 2.6 * s, y + 19 * s)], 0.7 * s, "#9C5C34", False)
        for k, (w, h) in enumerate(((15, 5.4), (11.5, 5.0), (7.5, 4.6), (3.5, 3.6))):
            p.disc(x, y - 1 * s - k * 5.4 * s, w * s, ink.tint(c, -0.05 * (k % 2)), h * s)
        p.disc(x, y - 24 * s, 3 * s, "#D7263D")
        for _ in range(12):
            a, b = r.uniform(-9, 9), r.uniform(-14, 2)
            if abs(a) < 12 + b * 0.5:
                p.line(spin([(-0.9, 0), (0.9, 0)], r.uniform(0, 180), x + a * s, y + b * s), 0.6, str(r.choice(["#F2C14E", "#3E7CB1", "#FFFFFF", "#D7263D"])))
    p.para(50, 141, ["for the spring build trip", "TUESDAY, Snell steps, until it is gone"], "coch", 4.6, "#8A2846", 1.3, "ms")


def found_glove(p, r):
    p.rect(0, 0, 100, 150, "#F9F9F6")
    y = p.block(8, 9, 84, ["FOUND"], "hel-k", "#111111")
    p.text(50, y + 9, "one left glove", "type-b", 8.6, "#111111", "ms")
    g = "#2F5D8C"
    x, y = 47, 100
    for a, l in ((-17, 25), (-5, 30), (6, 29), (17, 24)):
        q = spin([(0, 0), (0, -l)], a, x + a * 0.55, y - 9)
        p.line(q, 8.2, g)
    p.line([(x - 13, y + 6), (x - 25, y - 9)], 8.6, g)
    p.rect(x - 14, y - 15, x + 14, y + 14, g, 5), p.rect(x - 13, y + 12, x + 13, y + 24, "#E9B44C", 2)
    for k in range(9):
        p.line([(x - 11.5 + k * 2.9, y + 13), (x - 11.5 + k * 2.9, y + 23)], 0.6, "#B9842B", False)
    p.poly([(x - 1, y + 5), (x - 7, y - 2), (x - 5.5, y - 6), (x - 1, y - 3), (x + 3.5, y - 6), (x + 5, y - 2)], "#F9F9F6")
    p.text(75, 84, "it misses", "hand", 6.4, "#C2412D", "ms", turn=8), p.text(77, 91, "its friend", "hand", 6.4, "#C2412D", "ms", turn=8)
    tabs(p, ["GLOVE", "ask for Priya", "Ell Hall desk"], "#111111", face="type")


def snow_sculpture(p, r):
    p.fade([(0, "#8CC7E8"), (95, "#D3ECF7"), (150, "#FFFFFF")])
    p.block(7, 9, 86, ["SNOW DAY?", "SCULPT!"], "av-h", "#123A5C", 3.5)
    p.disc(20, 150, 50, "#FFFFFF", 26), p.disc(88, 152, 44, "#EDF7FC", 24)
    p.poly([(26, 128), (32, 88), (47, 80), (60, 90), (64, 128)], "#FFFFFF"), p.poly([(47, 80), (60, 90), (64, 128), (50, 128)], "#C4DFEE"), p.poly([(32, 88), (47, 80), (45, 96), (34, 104)], "#E2F1F8")
    p.poly([(38, 84), (42, 62), (54, 66), (55, 86)], "#FFFFFF"), p.poly([(49, 64), (54, 66), (55, 86), (50, 84)], "#C4DFEE")
    p.poly([(43, 72), (43, 75), (33, 75.5)], "#F08A3C"), p.disc(45.5, 69.5, 0.9, "#123A5C"), p.disc(50, 70, 0.9, "#123A5C")
    p.line([(61, 96), (76, 84)], 1.2, "#5A3B27"), p.line([(71, 88), (76, 90)], 0.9, "#5A3B27"), p.line([(33, 98), (18, 90)], 1.2, "#5A3B27")
    p.rect(39, 60, 57, 62.6, "#123A5C"), p.rect(42.5, 48.5, 53.5, 61, "#123A5C"), p.rect(42.5, 57, 53.5, 59.4, "#D8412F")
    for _ in range(70):
        p.disc(r.uniform(0, 100), r.uniform(44, 140), r.uniform(0.3, 0.8), "#FFFFFF")
    p.para(50, 139, ["the first storm over six inches", "Centennial Common, bring a shovel"], "av-b", 4.7, "#123A5C", 1.4, "ms")


def eat_the_world(p, r):
    p.rect(0, 0, 100, 150, "#F2B134")
    rays(p, 50, 112, "#F5C35B", 20)
    p.block(7, 9, 86, ["EAT THE", "WORLD"], "gill-k", "#7A1F2B", 3)
    for x in (34, 50, 66):
        q = [(x + 3 * math.sin(t * 1.6 + x), 88 - t * 5) for t in np.linspace(0, 6, 40)]
        p.line(q, 1.8, "#FFF3D6")
    p.line([(60, 96), (92, 62)], 1.7, "#7A1F2B"), p.line([(65, 98), (98, 68)], 1.7, "#7A1F2B")
    p.disc(50, 99, 34, "#B92D3A", 8.5), p.disc(50, 98.4, 31, "#FFF3D6", 6.8)
    for x, y, c in ((36, 97, "#4F8A4B"), (45, 99.5, "#E4572E"), (54, 96.5, "#F4D06F"), (62, 99, "#4F8A4B"), (50, 101.5, "#8C5A3C")):
        p.disc(x, y, 4.6, c, 2.5)
    p.pie(50, 99, 34, 0, 180, "#B92D3A"), p.disc(50, 99.2, 33.4, "#B92D3A", 0.6), p.rect(38, 129, 62, 135, "#8E1E2B", 2)
    for k in range(-3, 4):
        p.disc(50 + k * 7.6, 112 + 0.28 * abs(k) ** 1.5 * -1.6, 1.8, "#F2B134")
    p.para(50, 141, ["30 kitchens, 5 dollars, one very long table", "SAT SEPT 27, noon, West Village"], "gill-b", 4.2, "#7A1F2B", 1.35, "ms")


def robot_club(p, r):
    p.rect(0, 0, 100, 150, "#D9DEE4")
    p.block(7, 9, 86, ["WE BUILT", "A ROBOT"], "din", "#20252B", 3)
    p.text(93, 55, "now what?", "hand", 9, "#D8412F", "rs")
    p.line([(50, 64), (50, 74)], 1.4, "#20252B"), p.disc(50, 63, 2.6, "#D8412F")
    p.rect(26, 74, 74, 108, "#4E7CA1", 5), p.rect(30, 79, 70, 100, "#1B2733", 4)
    p.disc(41, 89, 5.4, "#7FE7D2"), p.disc(59, 89, 5.4, "#7FE7D2"), p.disc(42.2, 90.4, 2.3, "#1B2733"), p.disc(60.2, 90.4, 2.3, "#1B2733")
    p.rect(20.5, 84, 26, 98, "#35566F", 1.5), p.rect(74, 84, 79.5, 98, "#35566F", 1.5)
    for k in range(6):
        p.rect(37 + k * 4.4, 102.4, 40.2 + k * 4.4, 105.4, "#D9DEE4")
    p.rect(44, 108, 56, 112, "#35566F"), p.rect(30, 112, 70, 136, "#4E7CA1", 3), p.disc(50, 124, 6.5, "#F2C14E"), p.poly(star(50, 124, 4.6, 6, 0.55), "#20252B")
    p.line([(30, 116), (17, 122), (14, 112)], 3.4, "#35566F"), p.line([(70, 116), (84, 110), (88, 97)], 3.4, "#35566F"), p.ring(14, 108.5, 3.4, 1.8, "#35566F", 320, 220), p.ring(88.6, 93.6, 3.4, 1.8, "#35566F", 320, 220)
    p.rect(0, 136, 100, 150, "#20252B")
    p.text(50, 143, "robotics club, Tuesdays 6 pm, Richards 2nd floor", "av-b", 3.75, "#D9DEE4", "mm")


def breathe(p, r):
    p.fade([(0, "#F9E7DD"), (150, "#C7D9E8")])
    for i in range(7):
        p.disc(50, 96, 44 - i * 6, ("#F6D5C6", "#F3C1AE", "#EFAD98", "#E99A85", "#DD8675", "#CC7268", "#B65F5D")[i])
    p.text(50, 34, "breathe", "opt", 24, "#5A3A48", "ms", 0.02)
    p.para(50, 45, ["free morning yoga"], "opt", 6.0, "#5A3A48", 1.3, "ms")
    c = "#4A2C3C"
    p.disc(50, 82, 4.0, c), p.line([(50, 88), (50, 104)], 6.4, c), p.line([(50, 90), (40, 80), (50, 70)], 2.4, c), p.line([(50, 90), (60, 80), (50, 70)], 2.4, c)
    p.line([(50, 105), (32, 112), (48, 116)], 4.2, c), p.line([(50, 105), (68, 112), (52, 116)], 4.2, c)
    p.para(50, 137, ["weekdays 7:30, Marino studio B", "bring a mat, leave your phone"], "opt-b", 4.8, "#4A2C3C", 1.45, "ms")


def blue_hour(p, r):
    p.rect(0, 0, 100, 150, "#12265C")
    p.disc(74, 66, 13, "#F2E3B3"), p.disc(68, 62, 11.5, "#12265C")
    p.block(7, 9, 70, ["BLUE", "HOUR"], "fut-k", "#7FB4FF", 3)
    top, bot = wave(0, 100, 92, 9, 105, 0.05), wave(0, 100, 134, 9, 105, 0.05)
    p.poly(top + bot[::-1], "#F5F1E6")
    at = (lambda t, v: (100 * t, 92 + 42 * v + 9 * math.sin(2 * math.pi * (100 * t / 105 + 0.05))))
    for i in range(1, 14):
        p.line([at(i / 14, 0), at(i / 14, 1)], 0.5, "#12265C", False)
        if i % 7 not in (3, 0):
            p.poly([at((i - 0.32) / 14, 0), at((i + 0.32) / 14, 0), at((i + 0.32) / 14, 0.6), at((i - 0.32) / 14, 0.6)], "#0A1433")
    p.para(7, 67, ["the student jazz", "ensemble plays until", "the lights go out"], "fut", 4.5, "#BBD3FF", 1.35)
    p.text(7, 147.5, "SUN DEC 7, 4 PM, FENWAY CENTER", "fut-b", 4.5, "#F2E3B3")


SHEETS = [[club_fair, coop, open_mic, lost_scarf, a_cappella, hackathon, home_opener, last_train, black_hole, roommate, go_somewhere, blood_drive, ropes, errands, dodgeball, stargazing],
          [therapy_dogs, bike_fix, salsa, chess, own_mug, game_night, basement_radio, out_loud, integrals, bake_sale, found_glove, snow_sculpture, eat_the_world, robot_club, breathe, blue_hour]]


def sheet(k):
    w, h = CELL
    out = np.zeros((4 * h, 4 * w, 3), np.float32)
    for i, draw in enumerate(SHEETS[k]):
        r = T.rng(draw.__name__)
        p = ink.Page(w, h, 100)
        draw(p, r)
        p.wear(i, 0.07)
        out[i // 4 * h:(i // 4 + 1) * h, i % 4 * w:(i % 4 + 1) * w] = ink.printed(p.result())
    return dict(albedo=out)


@maps("prop_posters", (2048, 3072))
def prop_posters(size):
    return sheet(0)


@maps("prop_posters_b", (2048, 3072))
def prop_posters_b(size):
    return sheet(1)


for name in ("prop_posters", "prop_posters_b"):
    mat(name, "fabric", name, None, rough=0.62, metal=0.0, guess="#C9BDA6")
