"""Storeys that follow the common scheme: corridors with rooms on both sides. One entry per building, in the building's own plan axes
(metres from the north-west corner of its outline, x along the main wall). Buildings with a module of their own are listed in HEROES.
"""
import importlib
import importlib.util

import numpy as np
import shapely

from interior_builder import Builder
from interior_layout import Layout, Spec
import interior_known as known
import interior_programs as pr
import interior_uses as uses

HEROES = {"marino_center": "interior_marino", "curry_student_center": "interior_curry", "stetson_east": "interior_steast", "international_village": "interior_iv", "west_village_h": "interior_wvh", "west_village_f": "interior_wvf", "snell_library": "interior_snell",
          **dict.fromkeys(("columbus_garage", "renaissance_garage", "gainsborough_garage", "west_village_garage"), "interior_garage"),
          "isec": "interior_isec", "exp": "interior_exp", "blackman_auditorium": "interior_blackman", "raytheon_amphitheater": "interior_blackman",
          "cabot_center": "interior_cabot", "barletta_natatorium": "interior_cabot", "squashbusters": "interior_squash"}
HEROES = {k: v for k, v in HEROES.items() if importlib.util.find_spec(v)}

# palettes ------------------------------------------------------------------------------------------------------------
KRENTZMAN = dict(floor_hall="terrazzo_light", floor_lobby="terrazzo_light", wall_hall="cmu_painted", accent="drywall_red")
MODERN = dict(floor_hall="carpet_grey", floor_lobby="concrete_polished", frame="metal_black", door="door_wood", rail="glass")
DORM = dict(floor_hall="carpet_grey", floor_dorm="vct_beige", door="door_wood", wall_hall="drywall_white")

T = {}


def ell_lobby(B, fl, L):
    """Stone lobby behind the three front doors, the husky on its marble block in the middle."""
    import interior_furnish as F
    for s in fl.spaces:
        if s.type == "lobby" and fl.level == 1:
            s.name, s.floor, s.wall, s.base, s.ceil_h = "Ell Hall Lobby", "int_terrazzo_warm", "int_stone_gold", "", 3.3
            s.opts["statue"] = True

            def furnish(R):
                c = np.array(R.net.centroid.coords[0])
                F.husky(R, c, F.yaw_of(R.door_point() - c), 0.95)
                F.lobby(R)
            s.furnish = furnish


def entry(id, lines, fill=pr.teaching, depth=17.0, palette=None, must=None, lobby=3.0, lobby_name=None, zones=None, base=None, wall_t=0.14, angle=None, w=2.2, after=None):
    T[id] = dict(lines=lines, fill=fill, depth=depth, palette=palette or {}, must=must or {}, lobby=lobby, lobby_name=lobby_name, zones=zones or {}, base=base,
                 wall_t=wall_t, angle=angle, w=w, after=after)


# teaching buildings around Krentzman Quad ------------------------------------------------------------------------------
entry("churchill_hall", [[(0, 8.2), (48, 8.2), 2.6]], palette=KRENTZMAN)
entry("ell_hall", [[(0, 13.4), (47, 13.4), 2.4]], palette=KRENTZMAN, after=ell_lobby)
entry("robinson_hall", [[(0, 10.2), (49.3, 10.2)]], pr.labs, palette=KRENTZMAN)
entry("hayden_hall", [[(35, 8), (8, 8), (8, 50.3), (35, 50.3)]], palette=KRENTZMAN)
entry("richards_hall", [[(0, 7.6), (29.3, 7.6), (29.3, 51.5), (0, 51.5)]], palette=KRENTZMAN)
entry("dodge_hall", {(1, 2): [[(12, 0), (12, 62), 2.4], [(12, 17), (21.6, 17), (21.6, 44), (12, 44)]], None: [[(12, 0), (12, 62), 2.4]]}, palette=KRENTZMAN)
entry("mugar_life_sciences", [[(14, 13.4), (14, 50), (46.5, 50), (46.5, 45.7), (62, 45.7)], [(0, 13.4), (14, 13.4)], [(14, 35), (51, 35)], [(51, 4.3), (51, 45.7)]], pr.labs, palette=KRENTZMAN)
entry("hurtig_hall", [[(0, 8.2), (48, 8.2)], [(0, 21), (48, 21)], [(13, 8.2), (13, 21)], [(36, 8.2), (36, 21)]], pr.labs, palette=KRENTZMAN)
entry("cullinane_hall", [[(20.6, 0), (20.6, 35.4), (0.5, 35.4)]], pr.labs)
entry("snell_engineering_center", [[(8.4, 9.5), (33.4, 9.5), (33.4, 22.5), (8.4, 22.5), (8.4, 9.5)]], pr.labs)
entry("dana_research_center", [[(0, 7.6), (43.5, 7.6)], [(0, 21.5), (43.6, 21.5)], [(12, 7.6), (12, 21.5)], [(35, 7.6), (35, 21.5)]], pr.labs)
entry("egan_research_center", [[(0, 14.9), (57.5, 14.9), (64, 16.8), (78.5, 20.8)]], pr.labs)
entry("forsyth_building", [[(9.6, 18.5), (46, 18.5), (46, 39), (9.6, 39), (9.6, 18.5), dict(depth=(9.2, 17))], [(27.8, 18.5), (27.8, 39)]], pr.departments)
# law, offices, humanities ------------------------------------------------------------------------------------------------
entry("dockser_hall", [[(9, 8), (22.5, 8), (22.5, 31), (9, 31), (9, 8)]], pr.departments)
entry("knowles_center", [[(8, 8), (31, 8), (31, 20.5), (8, 20.5), (8, 8)]], pr.departments)
entry("stearns_center", [[(8.6, 0), (8.6, 27), 2.0]], pr.offices)
entry("cargill_hall", [[(0, 9), (24, 9)], [(11, 9), (11, 22.5)]], pr.departments)
entry("kariotis_hall", [[(0.8, 8.8), (21.5, 8.8), 2.0]], pr.teaching)
entry("lake_hall", [[(9.5, 1), (9.5, 50)], [(9.5, 19.6), (41.6, 19.6)]], pr.departments)
entry("nightingale_hall", [[(0.4, 17), (26.4, 17)], [(26, 2), (28.3, 52.7)]], pr.departments)
entry("holmes_hall", [[(8.4, 0), (8.4, 20), 2.0], [(0, 9.6), (18, 9.6), 2.0]], pr.offices)
entry("meserve_hall", [[(7.4, 0), (7.4, 37), 1.9]], pr.offices)
entry("latinx_center", [[(0, 9), (8, 9), 1.9]], pr.offices)
entry("renaissance_park", [[(16.2, 4), (16.2, 46), 2.0], [(0, 46), (32.5, 46)], [(16.2, 28), (32.5, 28)]], pr.offices)
# health, arts ------------------------------------------------------------------------------------------------------------
entry("behrakis_health_sciences_center", [[(0.5, 18.4), (52, 18.4)], [(17, 18.4), (17, 9.8), (45, 9.8), (45, 18.4)]], pr.labs)
entry("shillman_hall", {(1, 3): [[(0, 34.9), (27, 34.9), (35.5, 26.4), (35.5, 0)]], None: [[(0, 34.9), (27, 34.9), (35.5, 26.4), (35.5, 0)]]}, pr.teaching)
entry("ryder_hall", [[(9.5, 10.5), (66, 10.5), (66, 30), (9.5, 30), (9.5, 10.5)], [(36, 10.5), (36, 30)]], pr.teaching)
# halls of residence --------------------------------------------------------------------------------------------------------
entry("west_village_a_north", [[(0.5, 10.8), (9, 10.3), (17, 12.6), (25, 17.6), (31, 23.4), (35.8, 30.2), 1.9]], pr.apartments, palette=DORM)
entry("west_village_a_south", [[(9.3, 2.9), (10, 10), (12.4, 20), (14.2, 28), (15.6, 40), (15, 50), (13.2, 60), (12.2, 71.5), (43, 71.5), 1.9]], pr.apartments, palette=DORM)
entry("west_village_b", [[(0.3, 9), (43.5, 9), 1.9], [(29.7, 9), (29.7, 46.2), 1.9]], pr.apartments, palette=DORM)
entry("west_village_c", [[(27.5, 3.4), (27.5, 43.5), 1.9], [(0.3, 43.5), (43.6, 43.5), 1.9]], pr.apartments, palette=DORM)
entry("west_village_e", [[(6.2, 13), (92, 13), 1.9]], pr.apartments, palette=DORM)
entry("west_village_f", {(1, 7): [[(4, 49.2), (38.4, 49.2), 1.9], [(24, 49.2), (24, 36), (36, 29), (63.8, 18), 1.9]], None: [[(4, 49.2), (38.4, 49.2), 1.9]]}, pr.apartments, palette=DORM)
entry("west_village_g", [[(41, 0.4), (33, 10), (25, 20), (18, 29), (13.6, 37), (10.4, 50), (10, 64), (11.5, 83), (42.8, 83), 1.9]], pr.apartments, palette=DORM)
entry("willis_hall", {(1, 4): [[(41, 0.4), (41, 47.8), (0.3, 47.8), 1.9]], None: [[(41, 0.4), (41, 47.8), 1.9]]}, pr.apartments, palette=DORM)
entry("speare_hall", {1: [[(10.3, 0), (10.3, 42.5), 1.9], [(50.2, 0), (50.2, 42.5), 1.9], [(10.3, 11), (50.2, 11), 1.9]], None: [[(10.3, 0), (10.3, 42.5), 1.9], [(50.2, 0), (50.2, 42.5), 1.9]]}, pr.dorms, palette=DORM)
entry("stetson_east", {(1, 2): [[(9.4, 6), (9.4, 77), 1.9], [(48.2, 0), (48.2, 62), 1.9], [(9.4, 42.5), (48.2, 42.5)]], None: [[(9.4, 6), (9.4, 77), 1.9], [(48.2, 0), (48.2, 62), 1.9]]}, pr.dorms, palette=DORM)
entry("stetson_west", {(1, 2): [[(9.8, 0), (9.8, 43), 1.9], [(9.8, 17), (44, 17)]], None: [[(9.8, 0), (9.8, 43), 1.9]]}, pr.dorms, palette=DORM)
entry("east_village", [[(1, 12), (68, 12), 1.9]], pr.dorms, palette=DORM)
entry("columbus_place", [[(8, 36.8), (8, 8.6), (34.9, 8.6), (34.9, 45.8), 1.9]], pr.offices, palette=MODERN)


def _pick(v, lv):
    """Value for a storey from a dict with levels, ranges (a, b) or None as the default."""
    if not isinstance(v, dict):
        return v
    if lv in v:
        return v[lv]
    for k, x in v.items():
        if isinstance(k, tuple) and k[0] <= lv <= k[1]:
            return x
    return v.get(None)


def draw(B, spec, levels=None):
    for lv, fl in sorted(B.floors.items()):
        if levels and lv not in levels:
            continue
        L = Layout(B, fl, _pick(spec["depth"], lv) or 17.0)
        for ln in _pick(spec["lines"], lv) or []:
            pts = [p for p in ln if isinstance(p, tuple)]
            opt = [p for p in ln if not isinstance(p, tuple)]
            w = next((o for o in opt if isinstance(o, (int, float))), spec["w"])
            kw = next((o for o in opt if isinstance(o, dict)), {})
            L.corridor(*pts, w=w, **kw)
        for z in _pick(spec["zones"], lv) or []:
            L.zone(*z[:3], **(z[3] if len(z) > 3 else {}))
        L.connect_all(lobby=spec["lobby"], lobby_name=spec["lobby_name"])
        L.paint()
        fill = _pick(spec["fill"], lv)
        L.rooms(fill(lv) if callable(fill) else fill, known.wanted(_pick(spec["must"], lv)))
        L.number(_pick(spec["base"], lv))
        fl.layout = L
        if spec["after"]:
            spec["after"](B, fl, L)


def squash_upper(B, fl, L):
    """The gym behind stair A gets its door from the corridor instead of from the changing room; the leftover of corridor in it goes."""
    if fl.level != 2:
        return
    at = lambda x, z: next(s for s in fl.spaces if s.poly.covers(shapely.Point(x, z)))
    clean = lambda *g: shapely.union_all(g).buffer(0.03, join_style="mitre").buffer(-0.03, join_style="mitre")
    hall, closet, gym = at(28.5, 36.0), at(29.8, 33.3), at(40.0, 42.0)
    if closet.opts.get("closet") and hall.type == "corridor" and gym.type == "fitness":
        east = shapely.box(31.3, 30.0, 60.0, 60.0)                                # beyond the front of stair A
        hall.poly, gym.poly = clean(closet.poly, hall.poly.difference(east)), clean(gym.poly, hall.poly.intersection(east))
        fl.spaces.remove(closet)


AFTER = dict(squashbusters=squash_upper)


def begin(plan):
    mod = HEROES.get(plan.id)
    if mod:
        return importlib.import_module(mod).draw(plan)
    spec, own = T.get(plan.id), known.fields(plan.id)
    if "draw" in own:
        return own["draw"](plan)
    if spec is None:
        fill = dict(library=pr.library, sports=pr.sports, science=pr.labs, offices=pr.offices, computing=pr.departments, residence=pr.dorms).get(uses.USE.get(plan.id), pr.teaching)
        spec = dict(lines=[], fill=fill, depth=17.0, palette={}, must={}, lobby=3.0, lobby_name=None, zones={}, base=None, wall_t=0.14, angle=None, w=2.2, after=AFTER.get(plan.id))
        auto = True
    else:
        auto = False
    spec = {**spec, **own}
    auto = auto and not spec["lines"]
    B = Builder(plan, spec["palette"], spec["angle"], spec["wall_t"])
    if auto:
        spec["lines"] = [[tuple(p) for p in B.frame.local(list(ln.coords))] for ln in plan.spines]
        B.notes.append("corridors from the footprint's axis")
    draw(B, spec)
    return B


def end(B):
    from interior_stairs import lift_shells
    lift_shells(B)
    for f in B.later:
        f()
