"""Draws storeys as labelled plans, for people to check them."""
import math
import os

import numpy as np
import shapely
from PIL import Image, ImageDraw, ImageFont

import interior_props as props
from interior_geom import fwd, polygons, right

FONT = "/System/Library/Fonts/Helvetica.ttc"
COLOR = {"corridor": "#f4ead2", "lobby": "#f9dfa6", "vestibule": "#f4ead2", "atrium": "#f9dfa6", "commons": "#fbe6c0", "quad": "#fbe6c0", "balcony": "#f4ead2",
         "lounge": "#ffd2b0", "classroom": "#cfe3f7", "seminar": "#d9e9f8", "lecture": "#a9cdf0", "complab": "#b9e0ea", "lab": "#c9efdf", "studio": "#d5efc9",
         "makerspace": "#c4e8b8", "office": "#e6dcf2", "openoffice": "#efe6f7", "conference": "#d9c9ec", "reception": "#efe0f4", "restroom": "#c8d2da",
         "storage": "#d6d6d0", "mech": "#c4c4bc", "server": "#c4c4d0", "stair": "#e4b8b8", "dining": "#ffe0a0", "servery": "#ffd080", "kitchen": "#f0c890",
         "cafe": "#ffcf90", "gym": "#f3d2a2", "fitness": "#f3dcba", "dance": "#f0d6c6", "locker": "#bcd0d8", "dorm": "#e3e9c6", "bath": "#c8d8e2", "living": "#eef0cc",
         "bedroom": "#e3e9c6", "auditorium": "#f2b8b0", "stage": "#e0a890", "stacks": "#e8dcc0", "study": "#d6ecd8", "tunnel": "#e8e0c8", "void": "#ffffff", "solid": "#8a8a86"}


def font(n):
    return ImageFont.truetype(FONT, n)


def sheet(images, cols, path, pad=8, bg="white"):
    rows = [images[i:i + cols] for i in range(0, len(images), cols)]
    W = max(sum(im.width + pad for im in r) for r in rows)
    H = sum(max(im.height for im in r) + pad for r in rows)
    S = Image.new("RGB", (W, H), bg)
    y = 0
    for r in rows:
        x = 0
        for im in r:
            S.paste(im, (x, y))
            x += im.width + pad
        y += max(im.height for im in r) + pad
    S.save(path, quality=88)
    return S.size


def outline(B, level, scale=9, title=None, grid=5):
    """Bare storey: outline, windows, doors and shafts with a metre grid."""
    fl = B.floors.get(level) or B.closed.get(level)
    W, H = B.size
    m = 26
    im = Image.new("RGB", (int(W * scale) + 2 * m, int(H * scale) + 2 * m + 14), "white")
    d = ImageDraw.Draw(im)
    P = lambda p: (m + p[0] * scale, m + 14 + p[1] * scale)
    for g in range(0, int(W) + 1, grid):
        d.line([P((g, 0)), P((g, H))], fill="#dddddd" if g % 10 else "#b0b0b0")
        if g % 10 == 0:
            d.text((P((g, 0))[0], 14), str(g), fill="#555555", font=font(10), anchor="mm")
    for g in range(0, int(H) + 1, grid):
        d.line([P((0, g)), P((W, g))], fill="#dddddd" if g % 10 else "#b0b0b0")
        if g % 10 == 0:
            d.text((12, P((0, g))[1]), str(g), fill="#555555", font=font(10), anchor="mm")
    for p in polygons(fl.outline):
        for r in (p.exterior, *p.interiors):
            d.line([P(c) for c in r.coords], fill="black", width=2)
    for a, b, y0, y1, k in fl.windows:
        d.line([P(a), P(b)], fill={"window": "#3090ff", "door": "#ff2020", "link": "#c020c0"}[k], width=4 if k == "window" else 7)
    from interior_stairs import Shaft
    for c in B.plan.cores:
        if level not in c.floors:
            continue
        s = Shaft(B, c)
        q = [P(v) for v in list(s.rect(-s.w / 2, s.w / 2, 0, s.d).exterior.coords)]
        d.polygon(q, fill="#90c890" if c.kind == "stair" else "#e0c860", outline="black")
        d.line([P(s.c), P(s.P(0, 0))], fill="black", width=2)
        d.text(P(s.c), ("S" if c.kind == "stair" else "E") + ("^" if c.roof else ""), fill="black", font=font(11), anchor="mm")
    for i, e in enumerate(B.entries):
        if e["level"] == level:
            q = P(e["p"])
            d.text((q[0], q[1] - 9), f"D{i}{'*' if e['main'] else ''}", fill="red", font=font(11), anchor="mm")
    d.text((2, 0), title or f"{B.plan.id}  L{level}  y {fl.y:.2f} H {fl.H:.2f}  {fl.outline.area:.0f} m2  {W:.0f} x {H:.0f}", fill="black", font=font(12))
    return im


def plan(B, level, scale=14, furniture=True, title=None, labels=True):
    """Finished storey with rooms, walls, doors, furniture, lights and loot."""
    fl = B.floors[level]
    b = fl.outline.bounds
    m = 20
    ox, oz = b[0], b[1]
    im = Image.new("RGB", (int((b[2] - b[0]) * scale) + 2 * m, int((b[3] - b[1]) * scale) + 2 * m + 16), "white")
    d = ImageDraw.Draw(im)
    P = lambda p: (m + (p[0] - ox) * scale, m + 16 + (p[1] - oz) * scale)
    for s in fl.spaces:
        for p in ([s.poly] if s.solid or not s.parts else s.parts):
            d.polygon([P(c) for c in p.exterior.coords], fill=COLOR.get(s.type, "#ffffff"))
            for r in p.interiors:
                d.polygon([P(c) for c in r.coords], fill="#ffffff")
        if s.floor_poly is not None:
            for p in polygons(shapely.difference(s.poly, s.floor_poly)):
                d.polygon([P(c) for c in p.exterior.coords], fill="#ffffff")
        if "lift" in s.opts:
            d.polygon([P(c) for c in s.poly.exterior.coords], fill="#e0c860")
        if s.void:
            c = [P(c) for c in s.poly.envelope.exterior.coords]
            d.line([c[0], c[2]], fill="#bbbbbb")
            d.line([c[1], c[3]], fill="#bbbbbb")
    for p in polygons(getattr(fl, "solid", None)):
        d.polygon([P(c) for c in p.exterior.coords], fill="#303030")
        for r in p.interiors:
            s = [s for s in fl.spaces if s.poly.contains(shapely.Point(r.representative_point() if hasattr(r, "representative_point") else r.coords[0]))]
            d.polygon([P(c) for c in r.coords], fill=None)
    # repaint rooms that lie inside wall rings
    for s in fl.spaces:
        for p in s.parts:
            d.polygon([P(c) for c in p.exterior.coords], fill=COLOR.get(s.type, "#ffffff") if not s.void else "#ffffff")
            for r in p.interiors:
                d.polygon([P(c) for c in r.coords], fill="#303030")
    for s in sorted(fl.spaces, key=lambda s: -s.poly.area):
        for p in s.parts:
            d.polygon([P(c) for c in p.exterior.coords], fill=COLOR.get(s.type, "#ffffff") if not s.void else "#ffffff")
            for r in p.interiors:
                d.polygon([P(c) for c in r.coords], fill="#303030")
    for w in fl.walls:
        if w.style == "open" and w.a is not None:
            d.line([P(w.p), P(w.q)], fill="#c0a878", width=1)
        elif w.style != "open":
            d.line([P(w.p), P(w.q)], fill="#303030", width=max(2, int(w.t * scale)))
        for o in w.ops:
            a, c = w.at(o.s0), w.at(o.s1)
            t = max(2, int(w.t * scale))
            if o.kind == "glass":
                d.line([P(a), P(c)], fill="#40a0ff", width=t)
            elif o.kind == "counter":
                d.line([P(a), P(c)], fill="#d09020", width=t)
            else:
                d.line([P(a), P(c)], fill="#ffffff", width=t + 1)
                if o.kind == "door":
                    f = fwd(o.yaw) * (o.s1 - o.s0) * (0.5 if (o.info == "double") else 0.95)
                    for h in ((a, c) if o.info == "double" else (a,) if ((c - a) @ right(o.yaw) > 0) != o.turn else (c,)):
                        d.line([P(h), P(h + f)], fill="#c02020", width=2)
    for p in polygons(fl.outline):
        for r in (p.exterior, *p.interiors):
            d.line([P(c) for c in r.coords], fill="black", width=3)
    for a, b_, y0, y1, k in sorted(fl.windows, key=lambda w: w[4] != "window"):
        d.line([P(a), P(b_)], fill={"window": "#30a0ff", "door": "#ff2020", "link": "#c020c0"}[k], width=4 if k == "window" else 7)
    if furniture:
        for name, x, y, z, yaw, sx, sy, sz, key in B.inst:
            if key != level and B.info.get(key, {}).get("floor") != level:
                continue
            if name.startswith("light_"):
                q = P((x, z))
                d.rectangle([q[0] - 2, q[1] - 2, q[0] + 2, q[1] + 2], fill="#ffd000")
                continue
            if name.startswith("sign_exit"):
                q = P((x, z))
                d.rectangle([q[0] - 3, q[1] - 2, q[0] + 3, q[1] + 2], fill="#ff0000")
                continue
            w, dd, cx, cz = props.footprint(name)
            r, f = right(yaw), fwd(yaw)
            c = np.array([x, z]) + r * cx * sx - f * cz * sz
            hw, hd = w * sx / 2, dd * sz / 2
            q = [P(c - r * hw - f * hd), P(c + r * hw - f * hd), P(c + r * hw + f * hd), P(c - r * hw + f * hd)]
            d.polygon(q, fill="#fbfbfb", outline="#606060")
            d.line([P(c), P(c + f * hd)], fill="#909090")
        for x, y, z, yaw, k in B.loot:
            if abs(y - fl.y) < 2.4:
                q = P((x, z))
                d.ellipse([q[0] - 3, q[1] - 3, q[0] + 3, q[1] + 3], fill=["#10a010", "#a01090", "#1040c0", "#c06010"][k])
    if labels:
        for s in fl.spaces:
            if s.solid or s.void or s.net is None:
                continue
            c = P(shapely.maximum_inscribed_circle(s.net, tolerance=0.3).coords[0] if s.net.area > 2 else s.net.representative_point().coords[0])
            t = (s.num + " " if s.num else "") + (s.name or s.type)
            d.text(c, t[:34], fill="#101010", font=font(max(9, int(scale * 0.72))), anchor="mm")
    n = sum(1 for i in B.inst if i[8] == level)
    d.text((4, 1), title or f"{B.plan.name}  level {level}  {fl.outline.area:.0f} m2  {len([s for s in fl.spaces if not s.solid])} spaces  {n} props"
           + ("  PROBLEMS: " + "; ".join(fl.problems)[:120] if fl.problems else ""), fill="black", font=font(13))
    return im
