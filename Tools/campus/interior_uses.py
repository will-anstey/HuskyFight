"""Building use -> allowed room types. The generator swaps rooms that contradict the use of their building, the check reports those that are left.

Only types that say something about a use are listed. Corridors, lobbies, stairs, storage, restrooms, plant rooms, lounges, study rooms and
the like may stand anywhere.
"""

USE = {}
for use, ids in dict(
        science="robinson_hall hurtig_hall mugar_life_sciences cullinane_hall snell_engineering_center dana_research_center egan_research_center behrakis_health_sciences_center "
                "isec exp richards_hall hayden_hall forsyth_building",
        teaching="churchill_hall ell_hall dodge_hall shillman_hall ryder_hall kariotis_hall lake_hall nightingale_hall cargill_hall holmes_hall meserve_hall raytheon_amphitheater "
                 "richards_hayden_link",
        law="dockser_hall knowles_center", computing="west_village_h", offices="renaissance_park stearns_center columbus_place", library="snell_library",
        center="curry_student_center latinx_center", theatre="blackman_auditorium", sports="marino_center cabot_center barletta_natatorium squashbusters matthews_arena",
        residence="east_village international_village speare_hall stetson_east stetson_west west_village_a_north west_village_a_south west_village_b west_village_c west_village_e "
                  "west_village_f west_village_g willis_hall").items():
    USE.update({i: use for i in ids.split()})

TEACH = "classroom seminar lecture complab studio music gallery cafe conference office openoffice suite"
ALLOW = {k: set(v.split()) for k, v in dict(
    science=TEACH + " lab makerspace server dining servery kitchen",
    teaching=TEACH + " dining servery kitchen server",
    law="classroom seminar lecture stacks conference office openoffice suite cafe",
    computing=TEACH + " server makerspace",
    offices="conference office openoffice suite seminar server cafe",
    library="stacks complab seminar classroom studio makerspace music gallery conference office openoffice cafe kitchen server",
    center=TEACH + " dance auditorium stage shop kitchen dining servery mailroom",
    theatre="auditorium stage studio music gallery office conference",
    sports="gym fitness dance locker laundry office openoffice conference cafe kitchen shop bath seating sports pool",
    residence="dorm apartment living bedroom bath laundry mailroom music fitness dining servery kitchen cafe seminar shop").items()}
TELLING = set().union(*ALLOW.values()) | {"lab"}
# single rooms that a building of another use really has: (building, storeys or None, types)
EXTRA = [("snell_library", (1, 1), "lecture"), ("west_village_g", (1, 1), "classroom seminar"), ("west_village_f", (1, 2), "classroom seminar office openoffice conference"), ("international_village", (1, 1), "classroom seminar lecture office"),
         ("stetson_east", (1, 1), "office"), ("raytheon_amphitheater", None, "auditorium"), ("west_village_h", (5, 16), "dorm apartment living bedroom bath laundry lounge")]


def allowed(id, level, type):
    use = USE.get(id)
    if use is None or type not in TELLING or type in ALLOW[use]:
        return True
    return any(i == id and (lv is None or lv[0] <= level <= lv[1]) and type in t.split() for i, lv, t in EXTRA)


def fit(id, level, sp, area, k=0):
    """The wanted room, or the nearest kind that suits the building. k counts the rooms, so that neighbours differ."""
    if (sp.kw.get("opts") or {}).get("known") or allowed(id, level, sp.type):
        return sp
    from interior_layout import Spec as S                    # here, because the layout imports this module
    use, big = USE[id], area > 58
    small = {"library": S("seminar", name="Group Study", style="glass"), "residence": S("study", name="Study Room", style="glass"), "sports": S("office"), "theatre": S("music", name="Practice Room"),
             "offices": S("conference", name="Conference Room", style="glass"), "law": S("seminar"), "center": S("conference", style="glass")}.get(use, S("seminar"))
    large = {"library": (S("study", name="Silent Reading Room", style="glass"), S("stacks", name="Stacks"), S("complab", name="Computer Commons", style="glass")),
             "residence": (S("lounge", name="Common Room", style="glass", opts={"kitchen": True}), S("study", name="Study Lounge", style="glass"), S("fitness", name="Exercise Room")),
             "sports": (S("fitness", name="Exercise Room"), S("dance", name="Studio"), S("locker", name="Locker Room")), "theatre": (S("studio", name="Rehearsal Room"), S("storage", name="Scene Shop")),
             "offices": (S("openoffice", name="Offices"),), "law": (S("lecture", name="Moot Court"), S("classroom")), "center": (S("lounge", name="Lounge"),)}.get(use, (S("complab", name="Computer Lab"), S("classroom")))
    return (large[k % len(large)] if big else small).copy(area=area)


def wrong(B):
    """Rooms on finished floors that do not suit the building."""
    return [(lv, s) for lv, f in sorted(B.floors.items()) for s in f.spaces if not (s.solid or s.void or s.opts.get("known")) and not allowed(B.plan.id, lv, s.type)]
