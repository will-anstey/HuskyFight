"""Building names in raised letters, where the real ones are. Plain lettering only: no logos, seals or marks.

Each entry: text, place, height of the letters, optional material, spacing and depth.
Place: ent=n (centred on that entrance) or at=(x, z) with optional az (closest wall that faces this way), dx shifts along the
wall. y: ("head", m) above the door head, ("top", m) below the parapet top, ("level", n, m) or ("grade", m).
Four places follow the parts of the entrance, so that no name hangs in front of dark glass: ("lintel",) on the stone beam over the
(middle) door, ("transom",) on the glass over it, ("panel",) on the metal panel over that glass, ("canopy",) standing on the front
edge of the canopy. ("glass", m): on the pane that is there, m above the floor. plate=(material, margin[, more below[, white rim]]) puts a panel
behind.
"""
import math

DARK, WHITE, STEEL, RED, GOLD = "bld_sign_dark", "bld_sign_white", "chrome", "bld_sign_red", "bld_sign_gold"
PARKING = "bld_panel_blue", 0.16

SIGNS = {
    "ell_hall": [dict(text="NORTHEASTERN   UNIVERSITY", ent=0, y=("top", 1.55), h=0.66, space=0.30, mat=DARK), dict(text="ELL HALL", ent=0, y=("panel",), h=0.18, space=0.12, mat="bld_frame_silver"),
                 dict(text="346", ent=0, y=("transom",), h=0.17, space=0.06, mat=WHITE)],
    "richards_hall": [dict(text="RICHARDS HALL", ent=0, h=0.24, y=("lintel",), space=0.08, mat=DARK)],
    "dodge_hall": [dict(text="DODGE HALL", ent=0, h=0.24, y=("lintel",), space=0.08, mat=DARK)],
    "hayden_hall": [dict(text="HAYDEN HALL", ent=0, y=("transom",), h=0.17, space=0.10, mat=GOLD)],
    "churchill_hall": [dict(text="CHURCHILL HALL", ent=0, h=0.24, y=("lintel",), space=0.08, mat=DARK)],
    "mugar_life_sciences": [dict(text="MUGAR LIFE SCIENCES BUILDING", ent=0, h=0.24, y=("lintel",), space=0.08, mat=DARK)],
    "robinson_hall": [dict(text="ROBINSON HALL", ent=0, h=0.24, y=("lintel",), space=0.08, mat=DARK)],
    "hurtig_hall": [dict(text="HURTIG HALL", ent=0, h=0.26, y=("lintel",), space=0.08, mat=DARK)],
    "blackman_auditorium": [dict(text="BLACKMAN AUDITORIUM", ent=0, y=("level", 2, 0.10), h=0.30, space=0.10, mat=DARK)],
    "cabot_center": [dict(text="GODFREY LOWELL CABOT", ent=0, y=("level", 2, 2.6), h=0.46, space=0.10, mat=DARK), dict(text="PHYSICAL EDUCATION CENTER", ent=0, y=("level", 2, 1.8), h=0.46, space=0.10, mat=DARK)],
    "egan_research_center": [dict(text="EGAN ENGINEERING SCIENCE", ent=0, y=("level", 2, 2.35), h=0.36, space=0.16, mat=DARK, depth=0.03), dict(text="RESEARCH CENTER", ent=0, y=("level", 2, 1.65), h=0.36, space=0.16, mat=DARK, depth=0.03)],
    "snell_library": [dict(text="SNELL  LIBRARY", at=(17.3, 43.3), az=331, y=("level", 3, 0.20), h=0.62, space=0.13, mat=WHITE, depth=0.12, out=0.06),
                      dict(text="SNELL  LIBRARY", at=(17.0, 82.2), az=241, y=("level", 3, 0.20), h=0.62, space=0.13, mat=WHITE, depth=0.12, out=0.06)],
    "snell_engineering_center": [dict(text="GEORGE A. & LORRAINE C. SNELL", ent=0, y=("level", 2, 0.56), h=0.24, space=0.06, mat=DARK, dx=0.4), dict(text="ENGINEERING CENTER", ent=0, y=("level", 2, 0.16), h=0.24, space=0.06, mat=DARK, dx=0.4),
                                 dict(text="SNELL ENGINEERING CENTER", ent=1, y=("head", 0.27), h=0.27, space=0.10, mat=WHITE, out=0.12)],
    "dana_research_center": [dict(text="DANA RESEARCH CENTER", ent=0, y=("head", 0.7), h=0.30, space=0.08, mat=DARK)],
    "forsyth_building": [dict(text="FORSYTH BUILDING", ent=1, y=("head", 0.75), h=0.26, space=0.10, mat=DARK, out=0.17, depth=0.02)],
    "marino_center": [dict(text="MARINO", at=(-177.4, -119.5), az=266, y=("level", 2, 2.05), h=0.44, space=0.12, mat=DARK), dict(text="RECREATION CENTER", at=(-177.4, -119.5), az=266, y=("level", 2, 1.35), h=0.44, space=0.12, mat=DARK)],
    "speare_hall": [dict(text="SPEARE HALL", ent=0, y=("top", 0.56), h=0.34, space=0.14, mat=DARK, out=0.31), dict(text="SPEARE HALL", ent=3, y=("canopy",), h=0.26, space=0.16, mat=DARK),
                    dict(text="FRANK PALMER", at=(-58.0, -175.4), az=151, y=("grade", 2.75), h=0.22, space=0.09, mat=DARK), dict(text="SPEARE HALL", at=(-58.0, -175.4), az=151, y=("grade", 2.38), h=0.22, space=0.09, mat=DARK)],
    "stearns_center": [dict(text="RUSSELL B STEARNS CENTER", ent=1, y=("level", 2, -0.26), h=0.30, space=0.08, mat=DARK, out=0.07)],
    "knowles_center": [dict(text="ASA S. KNOWLES CENTER", ent=0, h=0.26, y=("lintel",), space=0.08, mat=DARK)],
    "dockser_hall": [dict(text="DOCKSER HALL", at=(-142.0, 51.3), az=150, y=("glass", 1.75), h=0.11, space=0.04, mat=WHITE)],
    "cargill_hall": [],                                                    # on the gate, see heroes/cargill_hall.py
    "kariotis_hall": [dict(text="GEORGE S. AND ELLEN KARIOTIS HALL", ent=0, y=("level", 2, -0.27), h=0.24, space=0.05, mat=DARK, out=0.06)],
    "lake_hall": [dict(text="43", ent=0, y=("transom", 0.02), h=0.16, space=0.05, mat=WHITE)],
    "meserve_hall": [dict(text="MESERVE HALL", ent=0, h=0.2, y=("lintel",), space=0.08, mat=DARK)],
    "holmes_hall": [dict(text="HOLMES HALL", ent=0, h=0.2, y=("lintel",), space=0.08, mat=DARK)],
    "nightingale_hall": [dict(text="NIGHTINGALE HALL", ent=0, h=0.2, y=("lintel",), space=0.08, mat=DARK)],
    "shillman_hall": [dict(text="NORTHEASTERN UNIVERSITY", follow=(108, 173), band=1, y=("top", 1.05), h=0.55, space=0.22, mat="prop_copper"),
                      dict(text="SHILLMAN HALL", follow=(108, 173), band=1, y=("level", 2, 0.10), h=0.42, space=0.20, mat="prop_copper"),
                      dict(text="ROBERT J. SHILLMAN HALL", at=(-122.0, 148.0), az=93, y=("level", 2, 0.35), h=0.30, space=0.12, mat="prop_copper")],
    "behrakis_health_sciences_center": [dict(text="BEHRAKIS HEALTH SCIENCES CENTER", follow=(15, 115), band=1, y=("level", 2, 0.03), h=0.34, space=0.16, mat=DARK)],
    "ryder_hall": [dict(text="RYDER HALL", ent=0, y=("head", 0.78), h=0.34, space=0.10, mat=DARK)],
    "west_village_h": [dict(text="KHOURY COLLEGE OF COMPUTER SCIENCES", ent=0, y=("head", 0.66), h=0.21, space=0.06, mat=DARK, out=2.10)],
    "west_village_f": [dict(text="JOHN D. O'BRYANT", at=(-216.6, 155.0), az=94, y=("level", 4, 0.40), h=0.42, space=0.12, mat="prop_copper"), dict(text="AFRICAN AMERICAN INSTITUTE", at=(-216.6, 155.0), az=94, y=("level", 4, -0.18), h=0.42, space=0.12, mat="prop_copper"), dict(text="WEST VILLAGE F", ent=0, y=("head", 0.85), h=0.26, space=0.08, mat=DARK)],
    "west_village_g": [dict(text="WEST VILLAGE G", ent=0, y=("canopy",), h=0.26, space=0.08, mat=WHITE)],
    "west_village_e": [dict(text="WEST VILLAGE E", ent=0, y=("canopy",), h=0.26, space=0.08, mat=WHITE)],
    "west_village_a_north": [dict(text="WEST VILLAGE A", ent=0, y=("canopy",), h=0.26, space=0.08, mat=WHITE)],
    "west_village_b": [dict(text="WEST VILLAGE B", ent=0, y=("canopy",), h=0.26, space=0.08, mat=WHITE)],
    "west_village_c": [dict(text="WEST VILLAGE C", ent=0, y=("canopy",), h=0.26, space=0.08, mat=WHITE)],
    "willis_hall": [dict(text="WILLIS HALL", ent=0, y=("canopy",), h=0.26, space=0.10, mat=DARK)],
    "east_village": [dict(text="EAST VILLAGE", ent=0, y=("canopy",), h=0.36, space=0.08, mat=WHITE)],
    "international_village": [dict(text="INTERNATIONAL VILLAGE", ent=0, y=("level", 2, -0.30), h=0.24, space=0.07, mat=WHITE, plate=("bld_panel_charcoal", 0.18), out=0.05)],
    "renaissance_park": [dict(text="RENAISSANCE PARK", ent=0, y=("level", 2, -0.02), h=0.3, space=0.10, mat=DARK, out=0.1)],
    "squashbusters": [dict(text="SquashBusters at Northeastern", at=(217.6, 116.6), az=160, y=("level", 2, -0.10), h=0.40, space=0.10, mat=DARK, depth=0.05, out=0.07)],
    "columbus_place": [dict(text="COLUMBUS PLACE", ent=0, y=("head", 0.7), h=0.28, space=0.10, mat=DARK)],
    "stetson_east": [dict(text="STETSON EAST", ent=0, y=("head", 0.75), h=0.28, space=0.10, mat=WHITE)],
    "stetson_west": [dict(text="STETSON WEST", ent=0, y=("head", 0.75), h=0.28, space=0.10, mat=WHITE)],
    "cullinane_hall": [dict(text="CULLINANE HALL", ent=0, h=0.22, y=("canopy",), space=0.08, mat=WHITE)],
    # on the concrete wall right of the plaza entrance
    "isec": [dict(text="Northeastern University", at=(151.4, 168.9), az=228, y=("grade", 2.62), h=0.24, space=0.03, mat=WHITE, depth=0.02, plate=("bld_panel_charcoal", 0.20, 0.26, 0.025), out=0.05),
             dict(text="INTERDISCIPLINARY SCIENCE AND ENGINEERING COMPLEX", at=(151.4, 168.9), az=228, y=("grade", 2.38), h=0.085, space=0.04, mat=WHITE, depth=0.02, out=0.054)],
    "columbus_garage": [dict(text="COLUMBUS GARAGE", at=(198.5, 143.3), az=132, y=("level", 2, 0.12), h=0.60, space=0.16, mat=DARK), dict(text="P", at=(198.5, 143.3), az=132, dx=-7.2, y=("level", 2, 0.02), h=0.80, mat=WHITE, plate=PARKING),
                        dict(text="PARKING", at=(177.4, 90.0), az=134, y=("grade", 3.15), h=0.46, space=0.14, mat=DARK)],
    "renaissance_garage": [dict(text="RENAISSANCE PARK GARAGE", at=(19.85, 312.15), az=132, y=("grade", 3.22), h=0.46, space=0.12, mat=DARK), dict(text="ENTER", at=(22.7, 309.0), az=132, y=("grade", 2.58), h=0.26, space=0.08, mat=WHITE),
                           dict(text="EXIT", at=(17.0, 315.3), az=132, y=("grade", 2.58), h=0.26, space=0.08, mat=WHITE), dict(text="P", at=(27.4, 303.8), az=132, y=("grade", 3.05), h=0.72, mat=WHITE, plate=PARKING)],
    "gainsborough_garage": [dict(text="GAINSBOROUGH GARAGE", at=(270.4, -167.4), az=42, y=("grade", 3.95), h=0.56, space=0.14, mat=DARK), dict(text="P", at=(270.4, -167.4), az=42, dx=-7.6, y=("grade", 3.82), h=0.80, mat=WHITE, plate=PARKING)],
    "west_village_garage": [dict(text="WEST VILLAGE GARAGE", at=(-230.5, 263.6), az=114, y=("grade", 3.35), h=0.40, space=0.10, mat=DARK)],
    "curry_student_center": [dict(text="CURRY STUDENT CENTER", at=(47.5, 7.0), az=242, y=("level", 2, 3.07), h=0.46, space=0.05, mat=DARK, out=0.755, depth=0.06)],
}


def apply(b, items=None):
    p = b.p
    for s in SIGNS.get(p.id, ()) if items is None else items:
        if "follow" in s:                                               # along a curved front
            es = b.run(s["follow"], s.get("band"), s.get("near"))
            if es:
                y = s["y"]
                y = b.p.decks[-1].y + b.p.decks[-1].parapet - y[1] if y[0] == "top" else b.height(y)
                b.follow(s["text"], es, y, s["h"], s.get("mat", DARK), s.get("space", 0.1), s.get("depth", 0.05), s.get("out", 0.02))
            continue
        if "ent" in s:
            if s["ent"] >= len(p.entrances):
                continue
            e = p.entrances[s["ent"]]
            i, x = e["edge"], (e["x0"] + e["x1"]) / 2
            head = e["y"] + max(d.height for d in p.doors if d.edge == i and d.floor == e["level"])
        else:
            best = None
            for j in range(len(p.edges)):
                a, d, n, ln = p.edge_frame(j)
                t = min(max((s["at"][0] - a[0]) * d[0] + (s["at"][1] - a[1]) * d[1], 0), ln)
                q = math.hypot(a[0] + d[0] * t - s["at"][0], a[1] + d[1] * t - s["at"][1])
                if "az" in s:
                    q += abs((p.edge_info[j].azimuth - s["az"] + 180) % 360 - 180) * 0.1
                if best is None or q < best[0]:
                    best = (q, j, t)
            _, i, x = best
            head = p.ground + 2.5
        x += s.get("dx", 0)
        ln = room = p.edge_info[i].length
        y, st = s["y"], b.styled(i)
        kind = y[0] if isinstance(y, tuple) else ""
        if kind in ("lintel", "transom", "panel"):
            q = b.lintels(e)
            q = q[len(q) // 2]
            a, c = (q[0], q[1]) if kind == "lintel" else q[4][len(q[4]) // 2]
            x, room = (a + c) / 2, c - a
        elif kind == "glass":
            a, c = min(((h[0], h[1]) for h in b.holes[i] if h[0] < x < h[1]), key=lambda h: h[1] - h[0], default=(0.0, ln))
            x, room = (a + c) / 2, c - a
        w = b.text_width(s["text"], s["h"], s.get("space", 0))
        if w > room - 0.3:                               # keep the name on its wall, beam or pane
            s = dict(s, h=s["h"] * (room - 0.3) / w)
            w = room - 0.3
        x = min(max(x, w / 2 + 0.15), ln - w / 2 - 0.15)
        if kind == "lintel":
            s, y = dict(s, out=(st["portal"] or (0, 0, 0))[2] + 0.004, depth=s.get("depth", 0.02)), q[2] + (q[3] - s["h"]) / 2
        elif kind == "transom":
            s, y = dict(s, out=0.018 - st["depth"], depth=0.006), (head + 0.12 + q[2]) / 2 - s["h"] / 2 + (y[1] if len(y) > 1 else 0)
        elif kind == "panel":
            t = min((h[3] for h in b.holes[i] if h[0] < x < h[1] and abs(h[2] - q[2]) < 0.05), default=q[2] + 1.0)
            s, y = dict(s, out=0.064 - st["depth"], depth=0.02), (q[2] + t) / 2 - s["h"] / 2
        elif kind == "canopy":
            c = e["opt"].get("canopy", st["canopy"])
            s, y = dict(s, out=c[1] - 0.10), head + c[2] + 0.225
        elif kind == "glass":
            s, y = dict(s, out=0.018 - st["depth"], depth=0.006), (e["y"] if "ent" in s else p.floors[0].y) + y[1]
        if isinstance(y, tuple):
            if y[0] == "head":
                y = head + y[1]
            elif y[0] == "top":
                y = max((k.y + k.parapet for a0, a1, k in b.tops[i] if k), default=p.height) - y[1]
            else:
                y = b.height(y)
        if s.get("plate"):
            m, r, low, rim = (*s["plate"], 0.0, 0.0)[:4]
            d = max(0.03, s.get("out", 0.015))
            if rim:                                      # a thin white line round the plate
                b.sign(i, x, y - r - low - rim, w + 2 * (r + rim), s["h"] + low + 2 * (r + rim), WHITE, d - 0.008)
            b.sign(i, x, y - r - low, w + 2 * r, s["h"] + low + 2 * r, m, d)
            s = dict(s, out=d + 0.004)
        b.letters(s["text"], i, x, y, s["h"], s.get("mat", DARK), s.get("depth", 0.045), s.get("space", 0.0), out=s.get("out", 0.015))
