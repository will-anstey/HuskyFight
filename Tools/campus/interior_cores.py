"""Stairs and lifts of the hand-drawn buildings, placed as in the published floor plans. plan.py calls `apply` before it decides
which stairs lead on to the roof.

Entry: (kind, clear rectangle x0, z0, x1, z1 in the building's plan axes, side of the door n s w e, storeys or None for all),
or ("keep", (x, z)) for the generated core nearest to that point, or ("turned", kind, centre, (width, depth), heading in degrees when you walk in,
storeys) for one in a wing at an angle.
"""
import math

import numpy as np

CORES = {
    "marino_center": [
        ("stair", (12.1, 1.1, 15.1, 7.6), "s", None), ("stair", (60.7, 45.8, 63.7, 52.3), "s", None),
        ("elevator", (16.9, 33.7, 19.0, 35.9), "s", None), ("elevator", (19.2, 33.7, 21.3, 35.9), "s", None)],
    "curry_student_center": [
        ("stair", (20.6, 0.9, 23.6, 7.1), "s", None), ("stair", (58.5, 51.2, 61.4, 57.4), "n", None),
        ("elevator", (30.3, 47.7, 32.4, 49.9), "s", None), ("elevator", (32.8, 47.7, 34.9, 49.9), "s", None)],
    "international_village": [
        ("keep", (67.8, 11.3)), ("keep", (62.2, 40.9)), ("keep", (70.4, 9.3)), ("keep", (71.1, 7.1)), ("keep", (71.8, 4.9)),
        ("stair", (8.5, 20.8, 14.5, 23.8), "w", (1, 2, 3, 4, 5, 6)), ("stair", (8.5, 40.0, 14.1, 43.0), "w", (1, 2, 3, 4, 5, 6)),
        ("elevator", (8.5, 43.3, 10.7, 45.4), "w", (1, 2, 3, 4, 5, 6)), ("elevator", (8.5, 45.6, 10.7, 47.7), "w", (1, 2, 3, 4, 5, 6))],
    "west_village_h": [
        ("stair", (48.0, 13.2, 51.0, 19.6), "n", None), ("elevator", (51.3, 13.2, 53.4, 15.4), "n", None), ("elevator", (53.6, 13.2, 55.7, 15.4), "n", None),
        ("elevator", (55.9, 13.2, 58.0, 15.4), "n", None), ("elevator", (58.2, 13.2, 60.3, 15.4), "n", None), ("stair", (60.6, 13.2, 63.6, 19.6), "n", None),
        ("turned", "stair", (8.63, 39.94), (3.0, 6.2), -45.27, (1, 2, 3, 4))],
    # Two pairs of lifts face each other between the two corridors, stair B stands in the bay at the south-east corner (architect's plans).
    "east_village": [
        ("stair", (19.2, 1.9, 22.2, 8.3), "s", None), ("stair", (65.85, 14.9, 68.85, 20.7), "n", None),
        ("elevator", (23.3, 3.9, 25.5, 6.0), "e", None), ("elevator", (23.3, 6.2, 25.5, 8.3), "e", None),
        ("elevator", (28.9, 5.4, 31.1, 7.5), "w", None), ("elevator", (28.9, 7.7, 31.1, 9.8), "w", None)],
    # The corridor runs along the north side of the south wing. The generated shafts opened to the other side, into bedrooms.
    "west_village_f": [
        ("stair", (21.9, 50.25, 24.9, 56.45), "n", None), ("elevator", (25.1, 50.25, 27.2, 52.45), "n", None), ("elevator", (27.4, 50.25, 29.5, 52.45), "n", None),
        ("stair", (3.4, 50.25, 6.4, 56.25), "n", None)],
    # One stair each opened into an office although the corridor ran past its side.
    "ryder_hall": [
        ("keep", (36.75, 24.91)), ("stair", (67.2, 28.5, 74.1, 31.5), "w", None), ("keep", (5.73, 6.57)), ("keep", (39.5, 26.81)), ("keep", (41.8, 26.81))],
    "forsyth_building": [("stair", (14.3, 10.8, 17.3, 17.3), "s", None), ("keep", (50.2, 38.64))],
    # Eight squash courts take the whole park side; the stairs stand behind the gallery, the lift opens on to the atrium.
    "squashbusters": [
        ("turned", "stair", (2.61, 15.4), (3.0, 5.6), -178.49, None), ("stair", (21.9, 37.2, 27.4, 40.2), "e", None), ("elevator", (19.5, 36.6, 21.6, 38.8), "n", None)],
    "snell_library": [
        ("elevator", (23.9, 45.5, 26.2, 47.8), "n", None), ("elevator", (26.6, 45.5, 28.9, 47.8), "n", None),
        ("stair", (18.25, 15.3, 23.75, 17.8), "e", None), ("stair", (20.9, 77.8, 23.9, 83.9), "n", None), ("stair", (63.8, 38.3, 72.6, 41.3), "w", None),
        ("elevator", (59.2, 38.9, 61.4, 41.1), "e", None)],
    # The lifts stand in the foyer at the way from Ell Hall; the stair by the stage gives the corridor behind it two metres.
    "blackman_auditorium": [
        ("keep", (2.19, 3.37)), ("stair", (35.1, 44.5, 40.6, 47.5), "w", None), ("elevator", (9.2, 0.55, 11.3, 2.75), "s", None), ("elevator", (11.6, 0.55, 13.7, 2.75), "s", None)],
    # Places of the published plans: the three stairs and the four lifts round a small lobby. The first two stairs lead on to the roof.
    "exp": [
        ("stair", (59.6, 41.3, 62.6, 48.4), "n", None), ("turned", "stair", (39.07, 16.84), (3.0, 7.2), -23.9, None), ("stair", (1.3, 45.25, 4.3, 52.4), "n", (1, 2, 3, 4, 5, 6, 7, 8)),
        ("elevator", (17.4, 36.6, 19.5, 38.8), "s", (1, 2, 3, 4, 5, 6, 7, 8)), ("elevator", (19.7, 36.6, 21.8, 38.8), "s", (1, 2, 3, 4, 5, 6, 7, 8)),
        ("elevator", (17.4, 43.6, 19.5, 45.8), "n", (1, 2, 3, 4, 5, 6, 7, 8)), ("elevator", (19.7, 43.6, 21.8, 45.8), "n", (1, 2, 3, 4, 5, 6, 7, 8))],
    # Stairs and lift along the wall to the Egan center, so that the curved hall keeps its whole width.
    "raytheon_amphitheater": [
        ("stair", (17.2, 0.7, 20.2, 8.2), "s", (1, 2)), ("stair", (17.2, 21.1, 20.2, 28.7), "n", (1, 2)), ("elevator", (18.0, 18.2, 20.2, 20.4), "w", (1, 2))],
    # Stair B next to the north-west door goes on to the roof. The other two stand where the architects' plan has them: behind the glass beside the
    # south-east door and at the end of the wing. The lifts open towards the atrium, behind the winding stair.
    "isec": [
        ("keep", (26.14, 11.29)), ("stair", (30.77, 62.75, 33.77, 69.25), "n", (1, 2, 3, 4, 5, 6)), ("turned", "stair", (48.86, 15.27), (3.0, 6.5), 165.0, (1, 2, 3, 4, 5, 6)),
        ("turned", "elevator", (11.17, 43.07), (2.1, 2.2), -119.3, (1, 2, 3, 4, 5, 6)), ("turned", "elevator", (12.32, 45.12), (2.1, 2.2), -119.3, (1, 2, 3, 4, 5, 6))],
    # One stair and the lift stand at the passage to the natatorium, the second stair between the training rooms and the restrooms.
    "cabot_center": [
        ("keep", (72.47, 51.36)), ("stair", (33.6, 49.8, 40.6, 52.8), "e", None), ("stair", (17.2, 49.8, 24.2, 52.8), "e", (1, 2)),
        ("elevator", (46.1, 50.6, 48.3, 52.8), "n", None)],
    # Stairs at the lobby of the pool, at the end of the wing, between pool and court, and at the far end of the concourse.
    "barletta_natatorium": [
        ("keep", (94.48, 28.84)), ("stair", (9.1, 29.9, 16.1, 32.9), "w", (1, 2)), ("stair", (9.7, 0.6, 16.7, 3.6), "e", (1, 2)),
        ("stair", (42.0, 58.6, 45.0, 65.6), "n", None), ("elevator", (43.0, 31.0, 45.2, 33.2), "w", None)],
    # The lifts stand on the other side of stair A, so that the doors of the auditorium open into a free foyer behind the lobby.
    "ell_hall": [
        ("keep", (25.33, 17.66)), ("keep", (44.53, 17.5)), ("elevator", (27.04, 14.68, 29.14, 16.88), "n", None), ("elevator", (29.34, 14.68, 31.44, 16.88), "n", None)],
}
YAW = dict(n=math.pi, s=0.0, w=math.pi / 2, e=-math.pi / 2)


def frame_of(plan):
    from interior_builder import main_angle
    from interior_geom import Frame
    th = main_angle(plan.footprint)
    f = Frame(0, 0, th)
    b = f.local_geom(plan.footprint).bounds
    o = f.world((b[0], b[1]))
    return Frame(o[0], o[1], th)


def apply(plan):
    import garages
    spec = CORES.get(plan.id) or garages.SPEC.get(plan.id, {}).get("cores")
    if not spec:
        return
    core = type(plan.cores[0]) if plan.cores else __import__("plan").Core
    f = frame_of(plan)
    levels = [x.level for x in plan.floors]
    out = []
    made = [(c, f.local((c.rect[0], c.rect[1]))) for c in plan.cores]
    for e in spec:
        if e[0] == "keep":
            out.append(min(made, key=lambda c: np.hypot(*(np.asarray(c[1]) - e[1])))[0])
            continue
        if e[0] == "turned":
            _, kind, c, (w, d), a, lv = e
            c = f.world(c)
            out.append(core(kind, (float(c[0]), float(c[1]), w, d), math.remainder(math.radians(a) + f.theta, 2 * math.pi), [l for l in levels if lv is None or l in lv]))
            continue
        kind, (x0, z0, x1, z1), side, lv = e
        c = f.world(((x0 + x1) / 2, (z0 + z1) / 2))
        w, d = (x1 - x0, z1 - z0) if side in "ns" else (z1 - z0, x1 - x0)
        yaw = (YAW[side] + f.theta + math.pi) % (2 * math.pi) - math.pi
        out.append(core(kind, (float(c[0]), float(c[1]), w, d), yaw, [l for l in levels if lv is None or l in lv]))
    plan.cores[:] = out
