"""Hand-made facts about every campus building: OSM outline, storeys, heights, facade rhythm, doors.

Heights above grade come from Data/gis/heights.json (City of Boston building layers) unless the research files say
otherwise. Coordinates are campus metres (x east, z south). `win` is a list of (conditions, pattern); see plan.select.
"""
import json
import os

import shapely
import shapely.affinity
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import linemerge

import wvf_plan
from styles import ARCH, BLADE_WALLS, ISEC_POD, SPEARE_FRONT, SPEARE_PLACE, SPEARE_YARD
from plan import ROOT, Local, blank, clean, curtain, cut, facing, lane, largest, osm_buildings, others, part, punched, ribbon, strip, within, without

_heights = None


def heights():
    global _heights
    if _heights is None:
        _heights = json.load(open(os.path.join(ROOT, "Data/gis/heights.json")))["buildings"]
    return _heights


def gis(osm, x, z, grow=0.7):
    """Mass whose outline is the public height part closest to a point."""
    def f(rest):
        ps = [Polygon(p["ring"]) for p in heights()[osm]]
        g = min(ps, key=lambda p: p.centroid.distance(Point(x, z)))
        return rest.intersection(g.buffer(grow, join_style="mitre"))
    return f


def recess(depth, az, trim=0.0, facet=None):
    """The outline without a strip along the walls that face between two compass directions: a ground floor behind columns.
    facet: length of the straight pieces of the wall behind a curved front, so that doors have room in it."""
    def f(rest):
        for line in facing(rest, az):
            if line.length > 2 * trim + 1.0:
                a = shapely.ops.substring(line, trim, line.length - trim) if trim else line
                if facet:
                    n = max(1, round(a.length / facet))
                    q = []
                    for k in range(n + 1):
                        u, v = (a.interpolate(min(max(a.length * k / n + e, 0), a.length)) for e in (-0.6, 0.6))
                        ln = u.distance(v)
                        c = a.interpolate(a.length * k / n)
                        q.append((c.x + (v.y - u.y) / ln * depth, c.y - (v.x - u.x) / ln * depth))
                    rest = rest.difference(Polygon([*a.coords, *q[::-1]]).buffer(0.02, join_style="mitre"))
                else:
                    rest = rest.difference(a.buffer(depth, cap_style="flat", join_style="mitre"))
        return largest(rest.buffer(-0.3, join_style="mitre").buffer(0.3, join_style="mitre"))
    return f


def pieces(osm, *pts):
    """Shape of a building that shares its OSM outline with another one: the public height parts closest to some points."""
    def f(_):
        ps = [Polygon(p["ring"]) for p in heights()[osm] if p["src"] == "R"]
        g = shapely.union_all([min(ps, key=lambda p: p.centroid.distance(Point(q))).buffer(0.4, join_style="mitre") for q in pts]).buffer(-0.4, join_style="mitre")
        return clean(largest(g.intersection(osm_buildings()[osm][1].buffer(0.05, join_style="mitre"))))
    return f


SNELL_ENG = Local(-39.9, 104.7, 150)                             # axes of Snell Engineering: the south corner, along the south-east wall and inwards
SPEARE = Local(-76.76, -213.84, 331.49)                          # axes of Speare Hall: the north corner and the front towards Speare Place
SNELL = Local(52.7, 23.5, 331.3)                                # axes of Snell Library: the north corner and the front towards the quad
SNELL_TOWER = SNELL.poly([(48.5, 0.0), (48.5, -8.0), (50.4, -10.1), (51.5, -10.1), (53.4, -8.1), (53.4, 0.0)])      # closed stair tower, built by the hero module

# Front doors of the closed buildings where they are known; the others get theirs on the side of the street.
FRONTS = {
    "davenport_commons_a": [(301.8, 104.4, 1, "double", {"az": 319})],
    "davenport_commons_b": [(343.4, 68.9, 1, "double", {"az": 319})],
    "780_columbus": [(137.4, 241.5, 1, "double", {"az": 324})],
    "768_columbus": [(184.5, 202.6, 1, "double", {"az": 323})],
    "10_coventry": [(220.6, 229.3, 1, "double", {"az": 54}), (214.8, 221.4, 1, "single", {"az": 54})],
    "lightview": [(229.9, 165.1, 2, "double", {"az": 319}), (233.9, 183.5, 1, "double", {"az": 235})],
    "fenway_center": [(75.3, -325.9, 1, "double", {"az": 132})],
    "kerr_hall": [(-240.3, -326.1, 1, "double", {"az": 296})],
    "smith_hall": [(-162.0, -377.0, 1, "double", {"az": 77})],
    "kennedy_hall": [(-147.0, -432.0, 1, "double", {"az": 77})],
    "gainsborough_garage": [(259.0, -182.0, 1, "double", {"az": 62})],
    "ymca_hastings_hall": [(73.0, -193.0, 3, "double", {"az": 332, "w": 1.8}), (103.0, -136.0, 1, "double", {"az": 152})],
}

T = []


def add(id, name, osm, tier, levels, g, roof, win, ents=(), **k):
    if not isinstance(win, list):
        win = [({}, win)]
    T.append(dict(id=id, name=name, osm=osm, tier=tier, levels=levels, g=g, roof=roof, win=win, ents=list(ents), **k))


def table():
    if T:
        return T
    track = lambda **c: [({**c, "level": 1}, curtain(2.7, 0.12, 2.75, 0.0)), ({**c, "level": 2}, curtain(2.7, 0.12, 0.10, 0.30))]      # glass walls of the track hall in Cabot
    KR = dict(kind="krentzman")
    # ------------------------------------------------ Krentzman Quad and the centre
    kr = lambda w, pitch, corner=1.0, frieze=1.25: strip(w, pitch, corner, sill=0.30, head=0.10, frieze=frieze)
    K = dict(parapet=0.15, style=dict(KR))                  # flat roofs with a thin projecting edge instead of a parapet
    add("ell_hall", "Ell Hall", "w88150272", 1, 4, 1.6, 18.65, [({"az": (300, 5)}, kr(2.0, 3.87, 2.03, 2.4)), ({}, kr(2.0, 3.87, 1.0, 2.4))],
        [(30.2, -97.5, 3, "double", {"w": 1.64, "h": 2.4, "transom": 0.78, "side": 1.35, "landing": 2.8})], ftf=3.95, **K)
    add("blackman_auditorium", "Blackman Auditorium", "w88153153", 1, 3, 1.6, 13.9,
        [({"level": 1, "az": (20, 100)}, kr(1.6, 5.2, 3.0)), ({}, blank())],
        [(80.0, -48.0, 2, "double", {"az": 61}), (44.2, -28.3, 1, "double", {"az": 241})], ftf=3.95, parapet=0.6, style=dict(KR))
    add("curry_student_center", "Curry Student Center", "w88150271", 1, 5, 0.15, 16.8,
        [({"near": (47.5, -22.2, 2.5)}, blank()), ({"level": (1, 2), "near": (46.15, 4.45, 2.0)}, curtain(1.9, 0.10)), ({"level": (1, 2), "az": (200, 280)}, curtain(1.9, 0.8)), ({"level": 1}, strip(1.9, 4.2, 1.2)), ({}, strip(1.35, 3.0, 1.0))],
        [(45.5, -19.0, 2, "double", {"az": 241}), (67.1, 19.1, 2, "double"), (80.0, -48.0, 1, "double")], f1=3.75, parapet=0.4, parapets={3: 0.83}, style=dict(KR), terrace=[(59.07, -2.21)],
        masses=[dict(poly=within((37.28, -9.80), (50.67, -17.00), (67.05, 13.48), (53.66, 20.67)), top=2),
                dict(poly=within((91.89, -40.63), (103.60, -46.93), (110.04, -34.95), (98.33, -28.65)), top=1), dict(top=5)])      # glass West Addition with a roof terrace, vestibule at the back
    add("dodge_hall", "Dodge Hall", "w29944923", 2, 4, 1.2, 17.5, kr(1.85, 3.6, 1.6),
        [(44.0, -137.0, 3, "double", {"w": 1.7, "h": 2.45, "transom": 0.8, "side": 1.2}), (57.0, -111.0, 1, "double", {"az": 150}), (74.0, -139.0, 1, "double", {"az": 61})],
        masses=[dict(poly=gis("w29944923", 66, -149), top=1, roof=6.6), dict(top=4)], ftf=4.0, **K)
    add("richards_hall", "Richards Hall", "w29942264", 1, 4, 1.5, 17.5, kr(1.95, 3.75, 1.6, 1.3),
        [(-12.4, -106.4, 3, "double", {"w": 1.7, "h": 2.45, "transom": 0.8, "side": 1.6, "landing": 2.4}), (-46.0, -98.0, 1, "double", {"az": 241})], ftf=4.0, **K)
    add("hayden_hall", "Hayden Hall", "w29865738", 2, 4, 1.5, 17.9, kr(1.85, 3.6, 1.6),
        [(-12.1, -24.7, 3, "double", {"w": 1.7, "h": 2.45, "transom": 0.8, "side": 1.2}), (21.0, -20.0, 1, "double", {"az": 61})], ftf=4.0, **K)
    add("richards_hayden_link", "Richards-Hayden Link", "w694291733", 2, 1, 1.5, 5.6, curtain(1.7, 0.6),
        [(2.3, -71.5, 1, "double", {"az": 61})], style=dict(KR), parapet=0.6)
    add("churchill_hall", "Churchill Hall", "w29618540", 2, 4, 0.3, 17.95, kr(1.85, 3.4, 1.4),
        [(-29.0, 9.0, 2, "double", {"az": 330, "w": 1.7}), (-12.0, 21.0, 1, "double", {"az": 61, "w": 1.7})], ftf=4.4, **K)
    add("mugar_life_sciences", "Mugar Life Sciences Building", "w29618478", 2, 4, 0.9, 19.05, kr(1.7, 3.4, 1.4),
        [(74.5, -98.0, 2, "double", {"az": 242, "w": 1.7}), (122.0, -69.0, 1, "double", {"az": 152, "w": 1.7}), (146.0, -92.0, 1, "double", {"az": 61, "w": 1.7})], ftf=4.25, **K)
    add("robinson_hall", "Robinson Hall", "w29804783", 2, 4, 0.45, 17.9, kr(1.75, 3.4, 1.4),
        [(126.0, -32.0, 2, "double", {"az": 332, "w": 1.7}), (158.0, -17.0, 1, "double", {"az": 152, "w": 1.7})], ftf=4.25, **K)
    add("hurtig_hall", "Hurtig Hall", "w29650835", 2, 4, 0.6, 18.9, kr(1.6, 3.3, 1.6),
        [(170.0, -75.0, 2, "double", {"az": 242, "w": 1.7}), (188.0, -66.0, 1, "double", {"az": 152, "w": 1.7})], ftf=4.5, **K)
    add("cullinane_hall", "Cullinane Hall", "w29741410", 2, 2, 0.15, 8.05, [({"level": 1}, punched(1.6, 2.2, 0.75, 3.2)), ({}, punched(1.6, 1.8, 0.8, 3.2))],
        [(152.0, -146.0, 1, "double", {"az": 332}), (156.0, -118.0, 1, "double", {"az": 243})], style=dict(kind="cullinane"))
    add("cabot_center", "Cabot Physical Education Center", "w29572600", 1, 2, 0.9, 11.1,
        [*track(az=(55, 65), near=(-86, -80, 15)), *track(az=(325, 335), near=(-121, -84, 24)), *track(az=(235, 245)),
         ({"level": 2}, blank()), ({"level": 1, "az": (325, 335)}, blank()), ({"level": 1}, punched(1.4, 1.5, 1.6, 5.4, 2.0)), ({}, blank())],
        [(-69.4, -66.9, 4, "double", {"az": 330, "canopy": False}), (-138.0, -55.0, 1, "double", {"az": 240}), (-89.0, -86.0, 1, "double", {"az": 60})], style=dict(kind="cabot"))
    add("barletta_natatorium", "Barletta Natatorium", "w181029628", 2, 2, 0.9, 11.1,
        [({"level": 2}, ribbon(1.5, 3.2, 1.6, 2.0)), ({}, blank())],
        [(-140.0, -5.0, 1, "double", {"az": 241}), (-50.0, 4.0, 1, "double", {"az": 151})], style=dict(kind="cabot"))
    add("forsyth_building", "Forsyth Building", "w29803810", 2, 2, 0.15, 9.2, punched(4.1, 2.5, 0.70, 5.4, 0.75),
        [(-118.0, 32.0, 1, "double", {"az": 250}), (-66.0, 36.0, 1, "double", {"az": 70})], style=dict(kind="forsyth"))
    # Snell Library in its own axes: s along the front to the south-west, t into the building. The storeys differ: an open
    # portico and arcade on the ground floor (public floor plans), terraces on level 4.
    sn = SNELL
    whole = sn.poly([(-0.5, 0), (32.7, 0), (32.7, -0.3), (48.5, -0.3), (48.5, 0), (55.8, 0), (55.8, 23.8), (60, 23.8), (60, 46.5), (63.5, 46.5), (63.5, 53.9), (72.8, 53.9), (72.8, 74.2), (48.2, 74.2), (48.2, 71.1),
                     (40.2, 71.1), (40.2, 68.8), (32, 68.8), (32, 66.5), (23.5, 66.5), (23.5, 63.7), (16, 63.7), (16, 61.1), (8.6, 61.1), (8.6, 58.5), (0.1, 58.5), (0.1, 55.8), (-8.5, 55.8), (-8.5, 53), (-16, 53), (-16, 31.6), (-0.5, 31.6)])
    back = [(72.8, 53.9), (72.8, 74.2), (48.2, 74.2), (48.2, 69), (32.4, 69), (32.4, 64), (16.6, 64), (16.6, 58.5), (0.4, 58.5), (0.4, 53), (-16, 53), (-16, 31.6), (-0.5, 31.6)]
    ground = shapely.MultiPolygon([sn.poly([(-0.5, 1.5), (23.8, 1.5), (31.0, 8.0), (44.0, 8.0), (52.3, 18.0), (52.3, 53.9), *back]), sn.rect(48.5, 3.2, 55.0, 8.2)])
    second = sn.poly([(-0.5, 0), (32.7, 0), (32.7, 8.2), (48.5, 8.2), (48.5, 0), (55, 0), (55, 8.2), (52.3, 8.2), (52.3, 23.8), (55.8, 23.8), (55.8, 46.5), (63.5, 46.5), (63.5, 53.9), *back])
    fourth = whole.difference(shapely.union_all([sn.rect(-1, -1, 31, 8.2), sn.rect(-16.5, 31, -8.3, 53.5), sn.rect(64.5, 53, 73.5, 75)]))
    fixed = lambda g: lambda rest: g
    group = lambda h, sill, n, gap: punched(1.22, h, sill, 7.9, 0.4, n=n, gap=gap)
    add("snell_library", "Snell Library", "w29566437", 1, 4, 1.5, 18.25,
        [({"level": 1, "az": (330, 333)}, curtain(1.8, 0.35)), ({"level": 1, "az": (200, 330)}, curtain(1.8, 0.35)), ({"level": 1}, group(1.5, 1.0, 3, 0.45)),
         ({"level": 2, "az": (235, 335), "near": (*sn(40, 8), 22)}, ribbon(1.9, 0.95, 1.3, 0.6)), ({"level": 2, "az": (238, 244)}, ribbon(1.9, 0.95, 1.3, 0.9)),
         ({"level": 3, "near": (*sn(40.6, 0), 3)}, ribbon(1.95, 0.95, 1.3, 0.5)), ({"level": 3, "az": (238, 244)}, group(1.75, 1.0, 5, 0.09)), ({"level": 4}, group(1.3, 1.2, 4, 0.42)), ({}, group(1.5, 1.05, 4, 0.42))],
        [(*sn(37.5, 8.0), 2, "double", {"az": 331.3, "free": 1}), (*sn(-0.5, 5.0), 2, "double", {"az": 61.3}), (*sn(52.3, 35.2), 2, "double", {"az": 241.3, "free": 1}), (*sn(51.7, 3.2), 1, "double", {"az": 331.3, "free": 1})],
        style=dict(kind="snell"), hero="snell_library", shape=fixed(whole.union(SNELL_TOWER.buffer(0.02, join_style="mitre")).buffer(0)), keep=True, parapet=1.0,
        masses=[dict(poly=fixed(ground), top=1, rest=False, multi=True), dict(poly=fixed(second), bottom=2, top=2, rest=False), dict(poly=fixed(whole), bottom=3, top=3, rest=False), dict(poly=fixed(fourth), bottom=4, top=4, rest=False)],
        aprons=[sn.poly([(-0.6, -1.6), (32.7, -1.6), (32.7, -4.2), (48.5, -4.2), (48.5, -10.6), (54.0, -10.6), (62.5, -6.5), (62.5, 23.0), (67.0, 23.0), (67.0, 47.5), (55.0, 47.5), (55.0, 0), (-0.6, 0)])])
    add("snell_engineering_center", "Snell Engineering Center", "w88147650", 2, 4, 0.9, 17.65,
        [({"near": (-24.9, 94.6, 1.2), "level": 1}, curtain(1.05, 0.10, 0.10, 0.05)), ({"near": (-24.9, 94.6, 1.2)}, curtain(1.05, 0.05, 0.04, 0.02)),      # glass shaft above the south-east doors
         ({"near": (-10.6, 69.0, 1.0)}, ribbon(2.1, 0.95, 1.5, 0.5, span=((1.2, 13.8), (21.8, 31.0)))), ({"near": (-8.7, 67.9, 1.5)}, ribbon(1.45, 1.1, 1.5, 0.6, span=(4.4, 31.7))),
         ({"level": 1}, ribbon(1.9, 0.9, 1.6, 2.4)), ({}, ribbon(1.45, 1.1, 1.5, 2.4))],
        [(-9.3, 66.9, 2, "double", {"side": 1.4, "landing": 2.9, "canopy": False}), (-24.4, 95.6, 2, "double", {"canopy": False}), (-57.0, 74.0, 1, "double", {"az": 331})],
        shape=lambda r: largest(r.difference(SNELL_ENG.rect(13.4, -0.5, 22.6, 1.1))),
        masses=[dict(poly=recess(2.2, (50, 70), 0.1), top=2), dict(poly=others(), bottom=3, top=4, rest=False)],
        style=dict(kind="brutal", wall="concrete_aggregate"))
    add("dana_research_center", "Dana Research Center", "w29948394", 2, 5, 0.9, 17.7, punched(1.5, 1.9, 0.8, 3.0, 1.2),
        [(-86.9, 110.5, 2, "double"), (-60.0, 122.0, 1, "double", {"az": 151})], style=dict(kind="brutal"))
    add("egan_research_center", "Egan Research Center", "w88147649", 2, 4, 0.3, 22.4,
        [({"level": (1, 3), "near": (-16.5, 111.8, 2.5)}, curtain(1.9, 1.6, 0.12, 0.35)), ({"level": 2, "near": (-16.5, 111.8, 2.5)}, blank()), ({}, ribbon(2.1, 0.85, 1.7, 1.8))],
        [(-16.9, 111.0, 2, "double"), (-65.0, 158.0, 1, "double", {"az": 316})], storeys={1: 5.5, 2: 5.4, 3: 5.4, 4: 5.8}, parapets={5: 1.95},
        masses=[dict(poly=lambda r: r.intersection(shapely.affinity.translate(r, 4.5 * 0.485, 4.5 * 0.875)), top=4, rest=False), dict(poly=others(), top=3, rest=False)],
        style=dict(kind="egan"))
    add("raytheon_amphitheater", "Raytheon Amphitheater", "w29806482", 2, 3, 0.3, 19.0,
        [({"level": 3}, blank()), ({"level": 2, "curved": True}, ribbon(1.8, 1.6, 1.7, 0.4)), ({"level": 1, "curved": True}, ribbon(1.8, 1.2, 1.7, 0.4)), ({}, blank())],
        [(-69.5, 160.5, 1, "double", {"az": 315})], storeys={1: 5.5, 2: 5.4, 3: 7.8}, closed=(3,), parapets={4: 0.5},
        masses=[dict(poly=lambda r: r.intersection(Point(-61.0, 174.0).buffer(7.0, 7)), top=3, rest=False), dict(poly=others(), top=2, rest=False)], style=dict(kind="egan"))
    add("latinx_center", "Latinx Student Cultural Center", "w29945725", 2, 2, 0.75, 7.8, punched(1.1, 1.6, 0.75, 2.4, 0.8),
        [(-108.5, 89.9, 1, "single", {"az": 263}), (-101.1, 102.3, 1, "single", {"az": 180})], style=dict(kind="house", wall="brick_red"))
    # ------------------------------------------------ law school and Forsyth Street
    add("knowles_center", "Knowles Center", "w29738909", 2, 4, 1.2, 18.0, strip(1.3, 2.7, 1.6),
        [(-191.2, -9.1, 2, "double"), (-204.6, -34.4, 1, "double", {"az": 332})], style=dict(KR))
    add("stearns_center", "Stearns Center", "w181027880", 2, 5, 1.2, 18.2, strip(1.3, 2.6, 1.4),
        [(-221.3, 6.3, 1, "double", {"az": 62}), (-228.0, 6.0, 2, "double", {"az": 151}), (-247.0, -6.0, 1, "single", {"az": 241})], style=dict(KR))
    add("cargill_hall", "Cargill Hall", "w181027878", 2, 1, 0.15, 4.4, punched(1.5, 1.6, 0.9, 4.0),
        [(-261.7, -3.3, 1, "double", {"az": 329}), (-251.2, 15.6, 1, "double", {"az": 154})], style=dict(kind="cargill"))
    add("kariotis_hall", "Kariotis Hall", "w181027881", 2, 3, 0.3, 12.3, [({"level": 3}, punched(2.5, 2.5, 0.55, 3.3, 0.5)), ({"level": 2}, punched(0.5, 2.2, 0.75, 1.9, 0.8)), ({}, punched(0.8, 0.8, 1.6, 2.6, 0.7))],
        [(-200.3, 43.9, 1, "double", {"az": 204}), (-211.3, 38.4, 1, "double", {"az": 301}), (-185.6, 37.8, 1, "single", {"az": 62})], style=dict(kind="brick", wall="brick_red"))
    add("dockser_hall", "Dockser Hall", "w181027879", 2, 4, 0.9, 17.3, [({"level": 1, "short": 9.7, "az": (55, 156)}, curtain(1.85, 0.12)), ({"short": 9.7, "az": (55, 66)}, blank()), ({"short": 8, "az": (145, 156)}, blank()), ({}, strip(1.15, 2.5, 1.6))],
        [(-139.3, 49.7, 2, "double", {"az": 150, "canopy": False}), (-178.8, 35.3, 1, "double", {"az": 241})], style=dict(kind="dockser"),
        shape=lambda r: largest(r.union(Local(-136.1, 47.9, 61).rect(-0.01, -0.14, 9.5, 1.0))))      # the glass corner stands slightly in front
    # ------------------------------------------------ United Drug group
    mill = punched(1.35, 2.1, 0.75, 2.15, 1.2, n=1)
    corner = dict(near=(-196.69, 65.05, 1.0))
    add("lake_hall", "Lake Hall", "w88149480", 2, 5, 0.9, 18.6, [(dict(corner, level=2), punched(0.72, 2.0, 0.75, 3.0, 1.2)), (corner, punched(1.45, 2.1, 0.75, 3.0, 0.9)), ({}, mill)],
        [(-196.69, 65.05, 1, "double", {"az": 301, "free": 1, "w": 1.56, "h": 2.15, "transom": 0.78, "side": 0.5}), (-156.9, 85.0, 1, "double", {"az": 94})], style=dict(kind="mill"))
    add("nightingale_hall", "Nightingale Hall", "w88149479", 2, 5, 0.9, 18.6, mill,
        [(-118.9, 113.4, 1, "double", {"az": 88}), (-139.0, 122.4, 1, "double", {"az": 183})], style=dict(kind="mill"))
    add("holmes_hall", "Holmes Hall", "w88149478", 2, 5, 0.9, 18.6, mill,
        [(-200.4, 114.5, 1, "double", {"az": 273}), (-182.9, 123.0, 1, "double", {"az": 93})], style=dict(kind="mill"))
    add("meserve_hall", "Meserve Hall", "w29650860", 2, 4, 0.9, 15.06, [({"az": (180, 186)}, blank()), ({}, mill)],
        [(-201.6, 134.5, 1, "double", {"az": 273}), (-190.0, 170.1, 1, "double", {"az": 183, "canopy": ("awning", 1.5, 0.35, "bld_awning_red")})], style=dict(kind="mill"))
    add("shillman_hall", "Shillman Hall", "w29574944", 1, 4, 0.3, 15.9,
        [({"curved": True, "level": 2}, curtain(1.75, 0.0, 0.62)), ({"curved": True}, curtain(1.75, 0.0, 0.30)), ({"level": 1, "az": (108, 173)}, punched(1.2, 1.4, 1.1, 2.8, 0.6)), ({}, punched(1.7, 1.9, 0.8, 3.6, 1.0))],
        [(-133.0, 170.4, 2, "double", {"az": 143, "free": 1}), (-152.1, 156.4, 1, "double", {"az": 3})], ftf=3.9,
        masses=[dict(poly=recess(3.0, (108, 173), 0.6, 5.6), top=1), dict(poly=others(), bottom=2, top=4, rest=False)],
        posts=[dict(az=(108, 173), pitch=5.6, r=0.42, inset=0.5, pair=1.5, mat="bld_curb_cream")], chord=1.75, style=dict(kind="shillman"))
    add("ryder_hall", "Ryder Hall", "w240326474", 1, 4, 0.9, 16.9, strip(4.15, 5.35, 0.7, 0.80, 0.10),
        [(-172.0, 247.5, 2, "double", {"az": 6}), (-137.2, 260.8, 1, "double", {"az": 96}), (-189.8, 286.0, 1, "double", {"az": 186})],
        masses=[dict(poly=cut(-212.35, 261.7, -138.2, 269.9, (-175, 252)), top=3), dict(top=4)], style=dict(kind="ryder"))
    # ------------------------------------------------ West Village
    dorm = punched(1.5, 1.6, 0.8, 3.1, 0.9)
    add("behrakis_health_sciences_center", "Behrakis Health Sciences Center", "w240326471", 1, 7, 0.3, 30.0,
        [({"level": 1}, curtain(1.7, 0.4)), ({"level": 2, "curved": True}, curtain(3.1, 0.0, 0.62)), ({"curved": True}, curtain(3.1, 0.0, 0.16)), ({"level": 2}, curtain(2.4, 0.1, 0.62)), ({}, curtain(2.4, 0.1, 0.16))],
        [(-225.4, 235.7, 2, "double", {"az": 75}), (-235.0, 221.1, 1, "double", {"az": 40}), (-261.9, 213.5, 1, "double", {"az": 7})], f1=4.8,
        masses=[dict(poly=recess(2.4, (15, 115), 0.6, 5.0), top=1), dict(poly=others(), bottom=2, top=7, rest=False)], posts=[dict(az=(15, 115), n=6, r=0.42, inset=0.7, mat="bld_panel_silver")], style=dict(kind="behrakis"))
    add("west_village_a_north", "West Village A North", "r11777452", 2, 13, 0.3, 42.8, [({"level": 1, "curved": True, "az": (95, 200)}, curtain(1.6, 0.15)), ({}, dorm)],
        [(-350.0, 141.3, 1, "double", {"az": 155}), (-351.8, 120.8, 1, "double", {"az": 347})], closed=tuple(range(7, 13)), style=dict(kind="wv"), passages=[lane((-347.2, 147.1), (-357.9, 110.4), 8.0)],
        masses=[dict(poly=without(lane((-345.5, 152.9), (-359.6, 104.6), 8.0)), top=2, multi=True), dict(poly=others(), bottom=3, top=13, rest=False)])
    add("west_village_a_south", "West Village A South", "r11777451", 2, 6, 0.3, 19.92, [({"level": 1, "curved": True, "az": (95, 140)}, curtain(1.6, 0.15)), ({}, dorm)],
        [(-373.09, 189.17, 1, "double", {"az": 120}), (-394.0, 186.6, 1, "double", {"az": 303})], style=dict(kind="wv"), passages=[lane((-366.8, 185.4), (-393.2, 174.1), 9.0)],
        masses=[dict(poly=without(lane((-359.4, 188.6), (-400.6, 170.9), 9.0)), top=4, multi=True), dict(poly=others(), bottom=5, top=6, rest=False)])
    add("west_village_b", "West Village B", "w29842451", 2, 7, 0.3, 23.2, [({"near": (-309.0, 183.8, 6)}, curtain(1.6, 0.25)), ({"level": 1, "curved": True}, curtain(1.6, 0.15)), ({}, dorm)],
        [(-314.5, 183.2, 1, "double", {"az": 186}), (-294.9, 176.1, 1, "double", {"az": 118})], style=dict(kind="wv"))
    add("west_village_c", "West Village C", "w29621703", 2, 7, 0.3, 23.2, [({"near": (-323.3, 201.1, 7)}, curtain(1.6, 0.25)), ({"level": 1, "curved": True}, curtain(1.6, 0.15)), ({}, dorm)],
        [(-323.3, 201.1, 1, "double", {"az": 8}), (-338.6, 221.7, 1, "double", {"az": 335})], style=dict(kind="wv"))
    add("west_village_e", "West Village E", "w29611936", 2, 8, 0.3, 27.8, punched(1.5, 1.6, 0.8, 3.0, 0.9),
        [(-294.4, 247.0, 1, "double", {"az": 43}), (-227.4, 284.0, 1, "double", {"az": 94})], style=dict(kind="wve"),
        masses=[dict(poly=lambda r: r.buffer(-1.6, join_style="mitre"), top=8, rest=False), dict(poly=lambda r: r, top=6, rest=False)])
    DECK = dict(slab=0.30, parapet=1.05, loot=0.8, style=dict(kind="garage"))                    # parking garages, see garages.py
    add("west_village_garage", "West Village Garage", "w181031026", 2, 1, 0.15, 3.6, blank(), [], **{**DECK, "parapet": 1.1})
    add("west_village_f", "West Village F", "w240326472", 2, 8, 0.3, 26.65,                       # storeys 3 to 7 follow the floor plans, see wvf_plan.py
        [({"level": (1, 2), "near": (-217.0, 160.0, 14), "az": (40, 100)}, curtain(1.5, 0.12)), ({"level": (3, 4, 5, 6, 7)}, blank()),
         ({"curved": True}, punched(1.7, 1.7, 0.8, 3.1, 0.4)), ({}, punched(1.7, 1.7, 0.8, 3.1, 0.9))],
        [(-265.1, 188.5, 2, "double", {"az": 185}), (-217.1, 163.0, 1, "double", {"az": 94}), (-245.6, 183.7, 1, "double", {"az": 94}), (-245.6, 150.0, 1, "double", {"az": 340})], f1=3.6, ftf=3.25,
        masses=wvf_plan.masses(), drawn="wvf_plan", simplify=0.0, roof_exits=(9,), parapets={3: 0.3, 4: 0.3, 5: 0.3, 6: 0.3}, style=dict(kind="wvf"))
    add("west_village_g", "West Village G", "w87905237", 2, 6, 0.3, 20.7, dorm,
        [(-306.3, 110.0, 1, "double", {"az": 275}), (-245.4, 42.0, 1, "double", {"az": 25})], style=dict(kind="wvg"))
    add("west_village_h", "West Village H", "w87905235", 1, 16, 0.3, 52.9,
        [*[({"near": q, "level": 1}, curtain(1.55, 0.05, 0.12, 0.05)) for q in BLADE_WALLS], *[({"near": q}, curtain(1.55, 0.05, 0.10, 0.05)) for q in BLADE_WALLS],
         ({"near": (-290.1, 28.2, 4.0), "level": 1}, punched(1.8, 3.0, 0.45, 3.3, 0.5)), ({"near": (-290.1, 28.2, 4.0), "level": (2, 3, 4)}, punched(1.8, 2.65, 0.5, 3.3, 0.5)), ({"near": (-290.1, 28.2, 4.0)}, punched(1.7, 2.1, 0.55, 3.3, 0.5)),
         ({"level": (1, 2, 3, 4), "az": (0, 110)}, curtain(1.7, 0.3)),
         ({"level": 1}, curtain(1.7, 0.5)), ({}, punched(1.7, 2.1, 0.55, 2.95, 0.6))],
        [(-287.8, 40.8, 2, "double", {"az": 64}), (-312.8, 65.6, 1, "double", {"az": 107}), (-320.3, 84.3, 1, "double", {"az": 199})],
        storeys={1: 4.3, 2: 3.9, 3: 3.9, 4: 3.9}, ftf=3.05, closed=tuple(range(7, 16)),
        masses=[dict(poly=part("w1008206602"), top=16), dict(poly=part("w1008206603"), top=16), dict(top=4)], style=dict(kind="wvh"))
    add("willis_hall", "Willis Hall", "w29860318", 2, 10, 0.3, 32.2, [({"level": tuple(range(5, 11)), "short": 16.0}, blank()), ({}, punched(1.6, 1.6, 0.8, 3.2, 1.0))],
        [(-227.5, 97.3, 1, "double", {"az": 62}), (-247.0, 135.0, 1, "double", {"az": 152})], closed=(7, 8, 9),
        masses=[dict(poly=gis("w29860318", -239, 94), top=10), dict(top=4, roof=14.3)], style=dict(kind="willis"))
    # ------------------------------------------------ north side of Huntington Avenue
    add("marino_center", "Marino Recreation Center", "w29871354", 1, 3, 0.3, 14.1,
        [({"level": 1, "az": (90, 190)}, curtain(1.8, 0.6)), ({"curved": True}, curtain(1.8, 0.05)), ({"az": (90, 190)}, strip(4.0, 5.0, 0.6)), ({"level": 1}, blank()), ({"az": (255, 290)}, blank()), ({}, ribbon(1.7, 1.4, 1.8, 2.4))],
        [(-150.0, -115.0, 2, "double", {"az": 170}), (-117.47, -130.82, 2, "double", {"az": 151, "w": 1.9}), (-187.0, -145.0, 1, "double", {"az": 241})], style=dict(kind="marino"))
    # Between the two wings lies an arcade: two storeys high towards the field (seven arches, photographs), one storey towards Speare Place. See heroes/speare_hall.py.
    arches = lambda x, n: [(x + ARCH * (k + 0.5) - 1.12, x + ARCH * (k + 0.5) + 1.12) for k in range(n)]
    yard, place = {"near": (-92.5, -180.8, 4)}, {"near": (*SPEARE(29.6, 0.6), 3)}
    add("speare_hall", "Speare Hall", "w181033637", 2, 4, 1.05, 15.1,
        [({**yard, "level": 1}, curtain(9.0, 0.0, 0.05, 0.05, span=[(0.45, 1.9), *arches(SPEARE_YARD, 7), (21.0, 24.0)])), ({**yard, "level": 2}, curtain(9.0, 0.0, 0.20, 0.05, span=[(0.45, 1.9), *arches(SPEARE_YARD, 7), (21.6, 23.2)])),
         ({**place, "level": 1}, curtain(9.0, 0.0, 0.05, 0.05, span=arches(SPEARE_PLACE, 8))), ({"az": (145, 156)}, strip(2.3, 3.6, 3.4)), ({}, strip(1.5, 3.2, 1.4))],
        [(*SPEARE(SPEARE_FRONT + SPEARE_PLACE + 4 * ARCH, 0.6), 2, "double", {"az": 331, "gap": ARCH - 2.0}), (-98.0, -140.0, 1, "double", {"az": 151}), (-137.0, -197.0, 1, "double", {"az": 241}), (-83.4, -185.7, 1, "double", {"az": 152})],
        shape=lambda g: largest(g.difference(SPEARE.poly([(SPEARE_FRONT, -1), (SPEARE_FRONT + 23.5, -1), (SPEARE_FRONT + 23.5, 0.6), (SPEARE_FRONT, 0.6)]))),
        masses=[dict(poly=cut(-103.1, -175.3, -93.1, -156.7, (-114, -172)), top=4), dict(poly=cut(-81.9, -186.4, -71.7, -168.1, (-77, -192)), top=4),
                dict(poly=cut(*SPEARE(0, 11.0), *SPEARE(60, 11.0), SPEARE(30, 16.0)), top=2), dict(top=1, roof=5.7)],
        parapet=0.3, parapets={3: 0.9}, style=dict(KR))
    add("stetson_east", "Stetson East", "w152566866", 2, 4, 1.0, 14.7,
        [({"level": 1, "near": (-134.5, -255.3, 5)}, curtain(1.7, 0.05)), ({"level": 1, "near": (-148.2, -280.0, 5)}, curtain(1.7, 0.3)), ({}, strip(1.5, 3.2, 1.4))],      # glass hall between the wings
        [(-143.5, -250.4, 2, "double"), (-149.3, -279.4, 2, "double"), (-139.0, -215.5, 1, "double", {"az": 151})],
        masses=[dict(poly=gis("w152566866", -155, -248), top=4), dict(poly=gis("w152566866", -122, -276), top=4), dict(top=1, roof=6.6)], style=dict(KR))
    add("stetson_west", "Stetson West", "w29809231", 2, 4, 1.0, 14.7, [({"level": 1, "near": (-160.6, -210.3, 4)}, curtain(1.9, 0.05, span=((0.5, 3.7), (4.45, 13.9), (14.65, 18.5)))), ({}, strip(1.5, 3.2, 1.4))],
        [(-196.7, -215.7, 2, "double"), (-171.4, -207.7, 1, "double"), (-158.0, -212.0, 1, "double", {"az": 152})],
        masses=[dict(poly=gis("w29809231", -185, -211), top=4), dict(top=1, roof=6.6)], style=dict(KR))
    # ------------------------------------------------ St. Botolph Street
    add("east_village", "East Village", "w485216231", 2, 17, 0.15, 60.5,
        [({"level": 1}, curtain(1.7, 0.4)), ({}, punched(1.7, 1.9, 0.6, 3.1, 0.6))],
        [(127.1, -147.1, 2, "double")], f1=5.0, closed=tuple(range(7, 17)), style=dict(kind="eastvillage"))
    # ------------------------------------------------ south of the railway
    # The laboratory wing wears a coat of ribbed metal half a metre in front of its walls (heroes/isec.py), whose lower edge sweeps up over the glass of the south corner.
    # Its machine floors stand back from the north-east front.
    sw, se = {"near": (152.9, 170.6, 3.0)}, {"near": (167.9, 170.7, 3.0)}
    add("isec", "ISEC", "w604056696", 1, 8, 0.15, 33.95,
        [({"near": ISEC_POD, "band": 0}, curtain(1.6, 0.05)), ({"level": (7, 8)}, blank()),
         ({**sw, "level": 1}, curtain(1.6, 0.05, 0.66, 0.05, span=((0.0, 5.2), (9.9, 19.4)))), ({**se, "level": 1}, curtain(1.6, 0.05, 0.66, 0.05)),
         *[({**sw, "level": l}, curtain(1.6, 0.05, 0.12, 0.05, span=(0.0, w))) for l, w in ((2, 19.4), (3, 19.4), (4, 8.0), (5, 6.4), (6, 4.8))],
         *[({**se, "level": l}, curtain(1.6, 0.05, 0.12, 0.05, span=(0.0, w))) for l, w in ((2, 11.2), (3, 8.0))], (se, blank()),
         ({"curved": True}, curtain(1.6, 0.05)), ({"level": 1}, curtain(1.7, 0.3)), ({}, ribbon(1.9, 0.9, 1.6, 1.6))],
        [(144.7, 164.3, 3, "double", {"az": 147}), (104.7, 131.2, 2, "double", {"az": 304}), (104.7, 131.2, 2, "double", {"az": 304, "level": 2}), (110.4, 167.3, 2, "double", {"az": 220}),
         (165.8, 151.2, 1, "double", {"az": 49})],
        storeys={1: 4.5, 7: 3.4, 8: 3.4}, ftf=4.5, closed=(7, 8), style=dict(kind="isec"), hero="isec",
        masses=[dict(poly=lambda r: part("w694280336")(r).intersection(Polygon([(172.96, 166.34), (154.4, 144.96), (140.7, 132.6), (128.8, 123.6), (112.15, 113.05), (90, 145), (150, 200)])), top=8), dict(top=6, multi=True)])
    # level 8 opens on the roof terrace; the machine floors behind the C-shaped wall are closed
    add("exp", "EXP", "w997766227", 1, 10, 0.15, 56.6,
        [({"level": (9, 10)}, blank()), ({}, curtain(1.6, 0.3))],
        [(77.3, 242.3, 2, "double", {"az": 139}), (81.3, 179.3, 2, "double", {"az": 43}), (81.3, 179.3, 2, "double", {"az": 43, "level": 2}), (93.8, 191.1, 1, "double", {"az": 43}),
         (45.3, 238.1, 1, "double", {"az": 235}), (35.3, 223.3, 1, "double", {"az": 256})],
        f1=4.0, storeys={9: 7.5, 10: 7.5}, ftf=5.35, closed=(9, 10), style=dict(kind="exp"), hero="exp",
        masses=[dict(poly=within((79, 240), (76.5, 238), (68, 224), (67, 221), (71, 210), (75, 204), (80, 203.5), (89.5, 213), (93, 214), (104, 203), (130, 178), (60, 140), (0, 200), (40, 275), (74, 247)), top=10),
                dict(poly=within((104, 203), (106, 204), (116, 212), (116, 222), (81, 250), (79, 241.5), (84, 238), (85, 234), (82, 226), (90, 213.5)), top=7), dict(top=8)])
    add("squashbusters", "SquashBusters Center", "w181014014", 2, 4, 0.15, 15.8,
        [({"level": 1}, curtain(1.8, 0.3)), ({"level": 4, "az": (60, 100)}, curtain(1.8, 0.8, 0.5, 0.4)), ({"level": 2, "az": (155, 165)}, curtain(1.8, 0.3, 0.55)), ({"level": 3, "az": (155, 165)}, curtain(1.8, 0.3)), ({}, blank())],
        [(216.8, 116.2, 2, "double", {"az": 160}), (217.8, 77.0, 1, "double", {"az": 89})], style=dict(kind="squash"), nolink=("columbus_garage",),
        masses=[dict(poly=recess(1.8, (60, 235)), top=1), dict(poly=others(), bottom=2, top=4, rest=False)], posts=[dict(az=(60, 235), pitch=6.4, r=0.24, inset=0.6)])
    add("columbus_garage", "Columbus Garage", "w29554852", 2, 6, 0.0, 16.3, ribbon(1.5, 1.05, 3.0, 1.0), [(212.8, 132.9, 1, "double", {"az": 132}), (189.8, 152.8, 1, "double", {"az": 132})],
        f1=3.6, **DECK)                                                                                     # its second level is as high as the footbridge that ends there
    add("ruggles_station", "Ruggles Station", "w29803203", 3, 1, 0.15, 10.5, curtain(2.0, 1.0), [], front=False, style=dict(kind="ruggles"), hero="ruggles")
    add("renaissance_park", "Renaissance Park", "w29554005", 2, 9, 0.3, 34.6,
        [({"level": 1}, punched(3.0, 2.8, 0.5, 4.6, 1.4)), ({}, punched(1.5, 1.8, 0.8, 4.6, 1.4, n=2, gap=0.2))],
        [(8.9, 387.2, 2, "double", {"az": 237}), (47.2, 394.0, 1, "double", {"az": 147})], f1=4.8, closed=(7, 8), style=dict(kind="renaissance"))
    add("renaissance_garage", "Renaissance Park Garage", "w301680529", 2, 10, 0.0, 29.3, ribbon(1.5, 1.05, 3.0, 1.0), [(10.2, 322.5, 1, "double", {"az": 133}), (42.3, 273.6, 1, "double", {"az": 41})], **DECK)
    add("international_village", "International Village", "w181005838", 1, 22, 0.3, 69.9,
        [({"level": (1, 2)}, curtain(1.8, 0.4)), ({}, punched(1.2, 1.9, 0.6, 2.9, 0.8))],
        [(-36.0, 387.8, 2, "double"), (-103.5, 431.7, 1, "double"), (-24.8, 425.4, 1, "double")],
        f1=4.0, ftf=3.08, closed=tuple(range(7, 22)),
        masses=[dict(poly=within((-100, 436), (-85, 436), (-85, 453), (-100, 453)), top=14), dict(poly=part("w485216232"), top=22), dict(poly=part("w485216234"), top=19), dict(poly=part("w694277702"), top=9), dict(poly=part("w694277703"), top=7), dict(top=2)],
        style=dict(kind="iv"), hero="international_village")
    add("columbus_place", "Columbus Place", "w29650867", 2, 6, 0.6, 24.6, punched(2.6, 2.4, 0.8, 4.0, 1.2),
        [(258.2, 141.0, 1, "double", {"az": 320}), (264.6, 178.9, 1, "double", {"az": 234})], style=dict(kind="mill"))
    # ------------------------------------------------ closed campus buildings
    row = punched(1.1, 1.8, 0.7, 2.6, 0.9)
    for id, name, osm, lv, g, rf, w in (
            ("davenport_commons_a", "Davenport Commons A", "w29624725", 6, 0.3, 19.0, punched(1.6, 1.6, 0.8, 3.4)),
            ("davenport_commons_b", "Davenport Commons B", "w29714352", 6, 0.3, 19.0, punched(1.6, 1.6, 0.8, 3.4)),
            ("780_columbus", "780 Columbus Avenue", "r15644103", 5, 0.6, 18.2, punched(1.8, 2.0, 0.8, 3.0)),
            ("768_columbus", "768 Columbus Avenue", "w405512608", 4, 0.6, 12.9, row),
            ("10_coventry", "10 Coventry Street", "w181011202", 6, 0.3, 19.1, punched(1.6, 1.7, 0.8, 3.2)),
            ("lightview", "LightView", "w665636671", 21, 0.3, 64.0, punched(1.8, 2.0, 0.6, 3.2, 0.6)),
            ("rubenstein_hall", "Rubenstein Hall", "r64073", 5, 0.6, 17.3, punched(1.5, 1.8, 0.8, 3.0)),
            ("burstein_hall", "Burstein Hall", "r64073", 4, 0.6, 13.7, punched(1.3, 1.7, 0.8, 2.8)),
            ("huntington_shops", "Huntington Avenue Shops", "w29742597", 1, 0.15, 4.4, punched(3.0, 2.6, 0.45, 4.4)),
            ("407_huntington", "407 Huntington Avenue", "w29615859", 5, 0.6, 16.6, row),
            ("337_huntington", "337 Huntington Avenue", "w88160454", 5, 1.0, 17.9, row),
            ("335_huntington", "335 Huntington Avenue", "w88160448", 5, 1.0, 17.8, row),
            ("319_huntington", "319 Huntington Avenue", "w88160451", 5, 1.0, 17.8, row),
            ("levine_hall", "Levine Hall", "w29575663", 4, 1.0, 13.8, row),
            ("light_hall", "Light Hall", "w29558523", 3, 0.9, 11.1, row),
            ("fenway_center", "Fenway Center", "w212126995", 1, 0.9, 7.4, punched(1.3, 3.6, 1.6, 3.6)),
            ("smith_hall", "Smith Hall", "w29801640", 3, 0.6, 11.6, row),
            ("kennedy_hall", "Kennedy Hall", "r64929", 5, 0.6, 14.9, row),
            ("asian_american_center", "Asian American Center", "w87788198", 3, 1.0, 12.6, row),
            ("melvin_hall", "Melvin Hall", "w29738400", 5, 0.9, 17.6, row),
            ("kerr_hall", "Kerr Hall", "w29806084", 6, 0.9, 19.4, row),
            ("cushing_hall", "Cushing Hall", "w29650811", 4, 0.9, 15.7, row),
            ("cahners_hall", "Cahners Hall", "w29600467", 4, 0.9, 12.0, row),
            ("loftman_hall", "Loftman Hall", "w1373698596", 5, 0.6, 15.0, row),
            ("jefferson_hall", "Jefferson Hall", "w1373698597", 5, 0.6, 15.0, row),
            ("burton_hall", "Burton Hall", "w87788191", 5, 0.6, 15.0, row),
            ("reynolds_hall", "Reynolds Hall", "w29554351", 5, 0.6, 15.0, row),
            ("chandler_hall", "Chandler Hall", "w87788195", 5, 0.6, 14.6, row),
            ("153_hemenway", "153 Hemenway Street", "w1373698595", 5, 0.6, 15.0, row),
            ("142_hemenway", "142-148 Hemenway Street", "w29867464", 5, 0.6, 17.0, row),
            ("140_the_fenway", "140 The Fenway", "w29552323", 4, 0.3, 16.4, punched(2.0, 1.9, 0.9, 3.3)),
            ("ymca_hastings_hall", "YMCA and Hastings Hall", "w29865786", 7, 1.2, 27.2, punched(1.4, 2.0, 0.8, 2.9)),
            ("power_plant", "Forsyth Street Power Plant", "w29650865", 1, 0.15, 8.5, punched(2.2, 3.6, 2.0, 4.6))):
        k = {}
        if id == "rubenstein_hall":
            k = dict(shape=pieces("r64073", (-408.2, 78.8)))
        if id == "fenway_center":
            k = dict(parapet=0.15)                                                          # pitched roofs in heroes/fenway_center.py
        if id == "burstein_hall":
            k = dict(shape=pieces("r64073", (-369.8, 61.4), (-391.8, 71.5), (-377.3, 81.1)))
        if id == "780_columbus":                                                            # set-back storey on the roof
            k = dict(masses=[dict(poly=gis("r15644103", 140.5, 247.9, -2.2), top=6, rest=False), dict(poly=others(), top=5, rest=False)], ftf=3.52, storeys={6: 3.7})
        if id == "lightview":
            k = dict(masses=[dict(poly=part("w694282103"), top=21), dict(poly=part("w694282102"), top=16), dict(top=5)], f1=4.4)
        if id == "ymca_hastings_hall":
            k = dict(masses=[dict(poly=gis("w29865786", 94, -175), top=7), dict(poly=gis("w29865786", 138, -188), top=4), dict(top=3)])
        add(id, name, osm, 3, lv, g, rf, w, FRONTS.get(id, []), style=dict(kind="closed"), **k)
    add("gainsborough_garage", "Gainsborough Garage", "w29719023", 2, 2, 0.0, 8.5, ribbon(1.5, 1.05, 3.0, 1.0), FRONTS["gainsborough_garage"], **DECK)
    return T


# ---------------------------------------------------------------- research files

def match_research(s, res):
    """Entry of the research files for a table row."""
    if s["id"] in res:
        return res[s["id"]]
    want = {s["id"], s["name"].lower(), {"marino_center": "marino_recreation_center", "cabot_center": "cabot_physical_education_center",
            "ymca_hastings_hall": "hastings_hall", "west_village_garage": "west_village_parking_garage"}.get(s["id"], s["id"])}
    for k, r in res.items():
        names = {k, k.replace("-", "_"), str(r.get("name", "")).lower()} | {str(a).lower() for a in r.get("aliases", []) or []}
        if want & names:
            return r
    return None


def merge_research(s, r):
    s = dict(s)
    s["research"] = r
    return s
