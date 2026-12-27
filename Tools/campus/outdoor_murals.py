"""Painted walls: long friezes of our own along the busway, at its Ruggles Street end and at the day-care playground.

A picture is a list of (colour, shape) from back to front in metres, x along the wall as the viewer sees it and y up. What lies
behind something else is cut away before it goes on the wall, so no two layers of paint share a place and nothing flickers.
"""
import math

import numpy as np
import shapely
from shapely.affinity import rotate, scale, translate
from shapely.geometry import LineString, Point, Polygon, box

from outdoor_mesh import dir_yaw
from outdoor_parts import decal, unit

L = ("tile", "murals")
NAVY, TEAL, RED, GOLD, CREAM = ("world_paint_" + n for n in ("navy", "teal", "red", "gold", "cream"))

DOG = Polygon([(2.10, .95), (1.93, 1.05), (1.85, 1.10), (1.80, 1.33), (1.68, 1.12), (1.48, 1.02), (1.10, .93), (.70, .95), (.40, .92), (.14, 1.03), (-.14, 1.20), (-.27, 1.17), (-.20, 1.05), (.02, .88), (.24, .76),
               (.19, .60), (.02, .43), (-.20, .27), (-.40, .15), (-.47, .03), (-.34, .02), (-.20, .11), (.02, .25), (.26, .40), (.42, .49), (.34, .34), (.18, .17), (.09, .03), (.23, .01), (.34, .14), (.54, .33), (.68, .52),
               (.95, .53), (1.18, .48), (1.17, .30), (1.27, .11), (1.40, .01), (1.53, .03), (1.45, .15), (1.40, .33), (1.58, .36), (1.82, .25), (2.05, .27), (2.11, .36), (1.90, .39), (1.72, .52), (1.68, .68), (1.76, .80),
               (1.88, .84), (2.04, .86)]).buffer(0.02).buffer(-0.035).buffer(0.025)
FACE = Polygon([(2.09, .94), (1.93, 1.00), (1.86, .97), (1.80, .86), (1.70, .78), (1.66, .62), (1.50, .46), (1.62, .48), (1.72, .56), (1.70, .68), (1.77, .79), (1.88, .83), (2.04, .86)]).buffer(-0.006)


def dog(x, y, k, coat, mask, turn=0.0, left=False):
    f = lambda g: translate(rotate(scale(g, -k if left else k, k, origin=(0.85, 0)), turn, origin=(0.85, 0.5)), x - 0.85, y)
    eye = Point(1.86, 1.02).buffer(0.018, 6)
    return [(coat, f(DOG)), (mask, f(FACE)), (mask, f(eye))]


def flake(x, y, r, colour, turn=0.0):
    arms = []
    for k in range(6):
        a = math.radians(turn + 60 * k)
        p = lambda t, s=0.0: (x + math.cos(a + s) * r * t, y + math.sin(a + s) * r * t)
        arms.append(LineString([(x, y), p(1)]))
        for t in (0.45, 0.72):
            for s in (-1, 1):
                b, q = p(t), a + s * math.radians(55)
                arms.append(LineString([b, (b[0] + math.cos(q) * r * 0.27, b[1] + math.sin(q) * r * 0.27)]))
    return [(colour, shapely.union_all(arms).buffer(max(0.018, r * 0.055), cap_style="square"))]


def pine(x, y, h, colour):
    return [(colour, shapely.union_all([Polygon([(x - h * w, y + h * a), (x + h * w, y + h * a), (x, y + h * b)]) for a, b, w in ((0.12, 0.55, 0.26), (0.34, 0.78, 0.20), (0.56, 1.0, 0.14))] + [box(x - h * .03, y, x + h * .03, y + h * .2)]))]


def tower(x, w, y, h, colour, lit, rng, top=0):
    out = [(colour, Polygon([(x, y), (x + w, y), (x + w, y + h), (x + w / 2, y + h + top), (x, y + h)]))]
    n, m = max(1, int(w / 0.24)), int(h / 0.30)
    win = [box(x + w * (i + .28) / n, y + (j + .3) * .3, x + w * (i + .72) / n, y + (j + .72) * .3) for i in range(n) for j in range(1, m) if rng.random() < .55]
    return out + ([(lit, shapely.union_all(win))] if win else [])


def train(x, y, cars, body, stripe, glass, w=4.6, h=1.25):
    out = []
    for k in range(cars):
        a = x + k * (w + 0.16)
        shell = box(a, y, a + w, y + h).buffer(-0.12).buffer(0.12)
        if k == cars - 1:
            shell = shell.intersection(Polygon([(a, y), (a + w, y), (a + w, y + h * .35), (a + w - .45, y + h), (a, y + h)]).buffer(-0.05).buffer(0.05))
        win = [box(a + .3 + i * .72, y + .58, a + .84 + i * .72, y + 1.02).buffer(-0.05).buffer(0.05) for i in range(6)]
        out += [(body, shell), (stripe, shell.intersection(box(a, y + .28, a + w, y + .42))), (glass, shell.buffer(-0.04).intersection(shapely.union_all(win)))]
        out += [(glass, Point(a + d, y).buffer(.17, 8)) for d in (.7, 1.2, w - 1.2, w - .7)]
    return out


def wave(x0, x1, y, amp, length, phase, thick=None, low=-1.0):
    x = np.linspace(x0, x1, max(8, int((x1 - x0) / 0.45)))
    t = y + amp * np.sin(x / length * 2 * math.pi + phase) + 0.35 * amp * np.sin(x / length * 5.1 + phase * 2)
    under = np.full(len(x), low) if thick is None else t - thick
    return Polygon(np.r_[np.c_[x, t], np.c_[x, under][::-1]])


def long_run(W, H, rng):
    """Winter from night to day: a pack runs along three ribbons past woods, a city, a train and the snow."""
    P = [(NAVY, box(0, 0, W, H))]
    cuts, tones = np.linspace(0, W, 9), [NAVY, TEAL, CREAM, GOLD, RED, NAVY, TEAL, CREAM]
    lean = 1.1
    for a, b, c in zip(cuts[:-1], cuts[1:], tones):
        P.append((c, Polygon([(a - lean, 0), (b - lean, 0), (b + lean, H), (a + lean, H)])))
    s = W / 90.0
    # light in the sky
    P += [(CREAM, Point(9.0 * s, H * .68).buffer(.72, 24)), (NAVY, Point(9.36 * s, H * .74).buffer(.60, 24)), (RED, Point(29.5 * s, H * .60).buffer(1.05, 32)), (CREAM, Point(50.5 * s, H * .62).buffer(.95, 32)), (GOLD, Point(72.0 * s, H * .72).buffer(.62, 24))]
    # hills
    P += [(TEAL, wave(0, 12.5 * s, 1.05, .35, 9, .4)), (NAVY, wave(10 * s, 24 * s, .95, .42, 11, 2.0)), (GOLD, wave(22 * s, 35.5 * s, .80, .3, 8, 1.0)), (RED, wave(33 * s, 46.5 * s, .7, .28, 9, 3.0)),
          (NAVY, wave(44.5 * s, 57 * s, .85, .35, 10, .2)), (TEAL, wave(56 * s, 68.5 * s, .9, .3, 8, 2.2)), (CREAM, wave(67 * s, 79.5 * s, .75, .32, 10, .9)), (GOLD, wave(78.5 * s, W, .8, .32, 9, 2.6))]
    for x in (12.6, 13.9, 14.8, 16.3, 17.2, 18.8, 20.2):
        P += pine(x * s, .55 + rng.uniform(-.1, .15), rng.uniform(1.5, 2.5), CREAM if rng.random() < .3 else NAVY)
    x = 34.6
    for w, h, c, l, t in ((.9, 1.5, NAVY, GOLD, 0), (1.3, 2.3, NAVY, CREAM, 0), (1.0, 1.7, RED, CREAM, .3), (.8, 2.7, NAVY, GOLD, .25), (1.6, 1.2, NAVY, CREAM, 0), (1.0, 2.1, RED, GOLD, 0), (1.2, 1.4, NAVY, GOLD, .45), (.9, 2.5, NAVY, CREAM, 0), (1.3, 1.6, RED, CREAM, 0)):
        P += tower(x * s, w * s, .35, min(h, H - .75), c, l, rng, t)
        x += w + .12
    P += train(57.4 * s, .62, 2, CREAM, RED, NAVY)
    # three ribbons through the whole picture
    for k, c in enumerate((GOLD, CREAM, RED)):
        P.append((c, wave(0, W, H * .50 - .23 * k, .42, 21, .8, .17)))
    for x, y, r in ((2.2, .82, .42), (4.6, .66, .26), (6.4, .87, .33), (11.4, .86, .24), (24.5, .82, .36), (47.0, .84, .38), (54.0, .30, .30), (65.6, .84, .34), (69.2, .52, .26), (75.0, .84, .40), (81.0, .83, .30), (84.2, .62, .42), (88.0, .84, .30)):
        P += flake(x * s, y * H, r, CREAM if tones[min(7, int(x / 11.25))] != CREAM else (TEAL if x < 60 else RED), rng.uniform(0, 60))
    for x, y, k, coat, mask in ((4.2, .34, 1.35, CREAM, TEAL), (8.3, .22, 1.5, GOLD, NAVY), (23.6, .28, 1.45, NAVY, CREAM), (27.6, .20, 1.55, RED, CREAM), (31.6, .36, 1.3, NAVY, GOLD), (46.6, .24, 1.5, CREAM, NAVY), (50.7, .34, 1.4, NAVY, CREAM),
                                (70.0, .28, 1.4, NAVY, CREAM), (73.9, .20, 1.55, CREAM, RED), (82.0, .22, 1.55, NAVY, CREAM), (86.2, .34, 1.3, RED, CREAM)):
        P += dog(x * s, y, k, coat, mask, rng.uniform(-5, 5))
    return P


def star_dog(W, H, rng):
    """The end of the wall: one large sleeping dog under a sky of flakes."""
    r, c = min(1.5, H * .40), W * .52
    y0 = H * .17
    P = [(NAVY, box(0, 0, W, H)), (TEAL, wave(0, W, H * .56, .22, W * .8, .5)), (GOLD, wave(0, W, H * .25, .10, W * .55, 2.0)), (RED, wave(0, W, H * .13, .08, W * .4, .2))]
    m = int(W * 1.2)
    for k in range(m):
        P += flake((k + .5) / m * W, H * rng.uniform(.70, .93), rng.uniform(.14, .30), CREAM if k % 3 else GOLD, rng.uniform(0, 60))
    line = lambda g, w=.045: (NAVY, g.buffer(w))
    body = scale(Point(c, y0 + r * .80).buffer(1, 40), r * 1.70, r * .82)
    a = np.linspace(.30, -2.62, 30)                                 # the tail comes round from behind and covers the paws
    mid = np.c_[c + np.cos(a) * r * 1.52, y0 + r * .74 + np.sin(a) * r * .62]
    fat = r * .27 * np.sin(np.linspace(.35, 3.0, 30)) ** .6
    n = np.gradient(mid, axis=0)
    n = np.c_[-n[:, 1], n[:, 0]] / np.linalg.norm(n, axis=1)[:, None]
    tail = Polygon(np.r_[mid + n * fat[:, None], (mid - n * fat[:, None])[::-1]]).buffer(.03)
    hx, hy = c - r * 1.02, y0 + r * .92
    at = lambda q: Polygon([(hx + x * r, hy + y * r) for x, y in q])
    head = at([(-.78, -.30), (-.70, -.14), (-.46, .10), (-.40, .46), (-.42, .98), (-.10, .62), (.22, .64), (.50, 1.00), (.52, .44), (.58, .06), (.40, -.30), (.02, -.46), (-.50, -.44)]).buffer(.05).buffer(-.02)
    ears = shapely.union_all([at([(-.36, .52), (-.36, .84), (-.17, .60)]), at([(.26, .62), (.45, .86), (.45, .50)])])
    cap = at([(-.40, .46), (-.10, .62), (.22, .64), (.52, .44), (.58, .06), (.30, .30), (.06, .16), (-.06, .40), (-.24, .20), (-.46, .10)]).intersection(head)
    lid = lambda x, y: LineString([(hx + x * r + math.cos(t) * .11 * r, hy + y * r - math.sin(t) * .07 * r) for t in np.linspace(.1, 3.04, 9)]).buffer(.030)
    P += [line(body), (CREAM, body), (RED, body.intersection(translate(scale(body, 1.0, 1.0), r * .10, r * .42))), line(tail), (CREAM, tail), (RED, tail.intersection(translate(tail, r * .10, r * .13))), line(head), (CREAM, head), (RED, cap), (NAVY, ears),
          (NAVY, lid(-.26, .02)), (NAVY, lid(.22, -.02)), (NAVY, scale(Point(hx - .70 * r, hy - .22 * r).buffer(1, 12), .10 * r, .075 * r)), (NAVY, LineString([(hx - .62 * r, hy - .30 * r), (hx - .40 * r, hy - .34 * r), (hx - .22 * r, hy - .28 * r)]).buffer(.018))]
    return P


def garden(W, H, rng):
    """Playground wall: big plants, a snail, birds and a kite in plain shapes."""
    P = [(CREAM, box(0, 0, W, H)), (GOLD, Point(W * .82, H * .70).buffer(H * .20, 28)), (TEAL, wave(0, W, H * .26, .16, 7, .3)), (NAVY, wave(0, W, H * .13, .10, 5, 1.4))]
    for k in range(int(W / 1.7)):
        x, h, c = (k + .5) * 1.7 + rng.uniform(-.3, .3), rng.uniform(.42, .74) * H, (RED, NAVY, TEAL, GOLD)[k % 4]
        if abs(x - W * .82) < 1.2 or abs(x - W * .42) < 1.5:
            continue
        P.append((NAVY if c != NAVY else TEAL, LineString([(x + math.sin(t * 3) * .10, t * h) for t in np.linspace(0, 1, 8)]).buffer(.035)))
        for sg in (-1, 1):
            P.append((TEAL, rotate(scale(Point(x + sg * .26, h * .45).buffer(1, 12), .27, .09), sg * 32)))
        n, r = 5 + k % 4, rng.uniform(.17, .25)
        P += [(c, shapely.union_all([scale(Point(x + math.cos(a) * r, h + math.sin(a) * r).buffer(1, 10), r * .62, r * .62) for a in np.arange(n) * 2 * math.pi / n])), (CREAM if c != GOLD else RED, Point(x, h).buffer(r * .5, 12))]
    x, y = W * .42, H * .24
    P += [(RED, Point(x, y + .52).buffer(.58, 24)), (GOLD, Point(x + .05, y + .50).buffer(.40, 24)), (RED, Point(x + .02, y + .52).buffer(.24, 20)), (GOLD, Point(x + .05, y + .50).buffer(.09, 12)),
          (NAVY, LineString([(x - .75, y), (x + .60, y), (x + .92, y + .28), (x + 1.02, y + .62)]).buffer(.13)), (NAVY, shapely.union_all([LineString([(x + 1.02, y + .62), (x + d, y + 1.02)]).buffer(.022) for d in (.92, 1.18)] + [Point(x + d, y + 1.03).buffer(.05, 8) for d in (.92, 1.18)]))]
    for k, (bx, by) in enumerate(((.12, .84), (.22, .90), (.30, .82), (.60, .88), (.68, .80))):
        q, c = (bx * W, by * H), (NAVY, RED)[k % 2]
        P.append((c, shapely.union_all([scale(Point(q).buffer(1, 12), .20, .10), Polygon([(q[0] - .04, q[1] + .02), (q[0] - .22, q[1] + .27), (q[0] + .12, q[1] + .05)]), Polygon([(q[0] - .15, q[1]), (q[0] - .36, q[1] + .08), (q[0] - .33, q[1] - .08)])])))
    kx, ky = W * .54, H * .78
    P += [(RED, Polygon([(kx, ky + .42), (kx + .30, ky), (kx, ky - .5), (kx - .30, ky)])), (GOLD, Polygon([(kx, ky + .42), (kx + .30, ky), (kx, ky)])), (NAVY, LineString([(kx + math.sin(t * 5) * .15 * t, ky - .5 - t * H * .33) for t in np.linspace(0, 1, 14)]).buffer(.018))]
    return P


def visible(P, W, H):
    """Cuts away what lies behind other shapes. Small slivers go."""
    rest, out = box(0, 0, W, H), []
    for c, g in reversed(P):
        g = g if g.is_valid else g.buffer(0)
        v = g.intersection(rest)
        if v.area > 1e-4:
            out.append((c, v))
            rest = rest.difference(g)
    by = {}
    for c, g in out:
        by.setdefault(c, []).append(g)
    return {c: shapely.union_all(g) for c, g in by.items()}


def hang(S, P, line, foot, W, H, lift=0.014, layer=L):
    """Puts a picture on a wall along a polyline whose viewer sees it from left to right. foot(x, z): lower edge."""
    line = np.asarray(line, float)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
    paint = visible(P, W, H)
    for i in range(len(line) - 1):
        a, b = line[i], line[i + 1]
        if s[i] >= W or s[i + 1] - s[i] < 1e-3:
            continue
        r, cell = unit(b - a), box(s[i], -1, min(s[i + 1], W), H + 1)
        o = (a[0] - r[0] * s[i], foot(*((a + b) / 2)), a[1] - r[1] * s[i])
        for c, g in paint.items():
            q = g.intersection(cell)
            if q.area > 1e-5:
                decal(S, layer, c, q.simplify(0.004), o, (r[0], 0, r[1]), lift)


PLAYWALL = [(-248.7, -120.0), (-257.5, -101.3)]               # as seen from the pavement, left to right


def footprints():
    """Ground of the playground wall, for the furniture to keep away from."""
    return [LineString(PLAYWALL).buffer(0.7, cap_style="flat")]


def stretch(line, y, a, b):
    """The part of a closed wall between the points nearest to a and b: its line and the lowest top edge."""
    k = int(np.argmax(np.hypot(*(line[:-1] - (np.array(a) + b) / 2).T)))        # the seam goes to the far side
    line, y = (np.r_[v[:-1][k:], v[:-1][:k], v[:-1][k:k + 1]] for v in (line, y))
    k = [LineString(line).project(Point(q)) for q in (a, b)]
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
    q = np.unique(np.r_[min(k), s[(s > min(k)) & (s < max(k))], max(k)])
    if k[0] > k[1]:
        q = q[::-1]
    return np.c_[np.interp(q, s, line[:, 0]), np.interp(q, s, line[:, 1])], float(np.interp(q, s, y).min())


def build(S, l, ground):
    P, rng = S.furniture.p, np.random.default_rng(5)
    S.section(L, "exterior", 420)
    walls = getattr(S, "busway_walls", None)
    if walls:
        for a, b, picture, name in (((-84, 231), (-144, 298), long_run, "long run"), ((-147, 302), (-155.5, 311.5), star_dog, "sleeping dog")):
            mid = Point((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
            line, top = stretch(*min(walls, key=lambda w: LineString(w[0]).distance(mid)), a, b)
            y0 = max(P.y(*q) for q in line) + 0.10
            W, H = LineString(line).length, min(3.6, top - 0.06 - y0)
            print("  outdoor: mural", name, "%.1f x %.1f m" % (W, H), line[0].round(1), line[-1].round(1))
            if H > 1.8:
                hang(S, picture(W, H, rng), line, lambda *_: y0, W, H)
    q = np.array(PLAYWALL)
    W, H, m, u = np.linalg.norm(q[1] - q[0]), 2.7, q.mean(0), unit(q[1] - q[0])
    y, yaw = min(P.y(*v) for v in q), dir_yaw(*u)
    S.box(L, "concrete_smooth", (m[0], y + 1.42, m[1]), (0.14, 1.5, W / 2), yaw=yaw, tag="concrete", skip="-y")
    S.box(L, "metal_grey", (m[0], y + 2.95, m[1]), (0.19, 0.035, W / 2 + 0.05), yaw=yaw)
    out = np.array([-u[1], u[0]])                                  # towards the pavement
    hang(S, garden(W - 0.3, H, rng), q + out * 0.14 + u * 0.15, lambda *_: y + 0.12, W - 0.3, H)
    P.cover += [(m[0] - out[0] * 1.0 + u[0] * k, m[1] - out[1] * 1.0 + u[1] * k, 1.0, dir_yaw(*-out)) for k in (-7, 0, 7)]


def preview(P, W, H, path, k=40):
    from PIL import Image, ImageDraw
    im = Image.new("RGB", (int(W * k), int(H * k)), (128, 128, 128))
    d = ImageDraw.Draw(im)
    C = {NAVY: (30, 52, 102), TEAL: (34, 148, 156), RED: (206, 62, 48), GOLD: (236, 170, 58), CREAM: (243, 232, 208)}
    for c, g in visible(P, W, H).items():
        for p in shapely.get_parts(g):
            if p.geom_type == "Polygon":
                for t in shapely.get_parts(shapely.constrained_delaunay_triangles(p)):
                    d.polygon([(x * k, (H - y) * k) for x, y in t.exterior.coords], fill=C[c])
    im.save(path, quality=88)
