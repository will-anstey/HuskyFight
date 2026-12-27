"""Sizes and collision of the props in Assets/props. Uses the real mesh metadata when the file exists, else the agreed sizes."""
import json
import math
import os
import struct

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DIR = os.path.join(ROOT, "Assets/props")

# width, depth, height
SIZE = {
    "chair_lecture": (.53, .62, .85), "chair_tablet": (.65, .75, .85), "chair_task": (.62, .62, .95), "chair_cafe": (.46, .52, .82),
    "armchair": (.8, .8, .8), "sofa": (1.9, .85, .8), "stool_lab": (.38, .38, .68), "stool_bar": (.38, .38, .76),
    "table_seminar": (1.8, .9, .74), "table_round": (1.2, 1.2, .74), "table_cafe": (.8, .8, .74), "table_study": (1.8, 1.0, .74),
    "desk_office": (1.6, .8, .75), "desk_dorm": (1.1, .6, .76), "desk_computer": (1.4, .75, 1.2), "bed_dorm": (1.0, 2.05, .9),
    "wardrobe": (.9, .6, 1.9), "shelf_books": (.9, .6, 2.1), "shelf_low": (.9, .35, 1.1), "shelf_lab": (1.0, .45, 1.9),
    "cabinet_file": (.46, .62, 1.32), "whiteboard_wall": (2.4, .06, 2.05), "screen_projector": (2.4, .08, 2.6), "screen_tv": (1.45, .08, 1.95),
    "podium": (.65, .5, 1.15), "lab_bench": (3.0, 1.5, .92), "fume_hood": (1.5, .85, 2.3), "lab_equipment": (.6, .5, .6),
    "counter_food": (1.8, .8, 1.05), "register": (.4, .4, .4), "kiosk_info": (.7, .4, 1.6), "printer": (.65, .7, 1.15), "fridge": (.75, .75, 1.85),
    "washer": (.69, .7, .95), "sink_counter": (1.2, .55, .9), "toilet": (.4, .68, .75), "stall": (.95, 1.5, 2.0), "mirror_wall": (1.2, .04, 2.0),
    "trash_bin": (.45, .45, .9), "recycling_bin": (.45, .45, .9), "plant_pot": (.55, .55, 1.4), "water_fountain": (.5, .45, 1.4),
    "extinguisher": (.22, .2, 1.3), "sign_exit_wall": (.32, .06, 2.55), "light_panel": (.6, 1.2, .05), "light_pendant": (.4, .4, .9),
    "light_strip": (1.5, .12, .08), "light_globe": (.35, .35, .35), "column_round": (.6, .6, 3.0), "elevator_doors": (1.5, .1, 2.35),
    "notice_board": (1.8, .05, 2.05), "poster": (.6, .02, 1.95), "banner": (.8, .03, 3.4), "treadmill": (.85, 2.0, 1.45), "bike_exercise": (.6, 1.2, 1.3),
    "rack_weights": (1.8, .6, 1.1), "bench_weights": (.75, 1.6, 1.2), "hoop_basketball": (1.8, 1.5, 3.95), "bleacher": (3.0, 2.4, 1.6),
    "ping_pong": (2.74, 1.52, .92), "piano": (1.5, 1.6, 1.1), "sculpture_plinth": (.6, .6, 1.7), "server_rack": (.6, 1.0, 2.0), "printer_3d": (.45, .45, .55),
    "workbench": (1.8, .75, .9), "locker_closed": (.38, .45, 1.85), "locker_open": (.38, .45, 1.85), "vending": (.95, .85, 1.85), "bin_closed": (.9, .6, .7),
    "door_wood": (.95, .05, 2.1), "door_wood_glass": (.95, .05, 2.1), "door_metal": (.95, .05, 2.1), "door_glass": (.95, .05, 2.1), "door_glass_double": (.95, .05, 2.3),
}

# nothing to bump into: flat on a wall, hanging from the ceiling, or standing on a table
SOFT = {"whiteboard_wall", "screen_projector", "screen_tv", "mirror_wall", "extinguisher", "sign_exit_wall", "light_panel", "light_pendant", "light_strip", "light_globe",
        "elevator_doors", "notice_board", "poster", "banner", "register", "lab_equipment", "printer_3d"}

_meta = {}


def meta(name):
    """Mesh metadata from the prop file, or None."""
    if name not in _meta:
        path, m = os.path.join(DIR, name + ".hfa"), None
        try:
            with open(path, "rb") as f:
                head = f.read(16)
                if head[:4] == b"HFA1":
                    m = json.loads(f.read(struct.unpack_from("<I", head, 4)[0]))["meta"]
        except (OSError, ValueError):
            pass
        _meta[name] = m
    return _meta[name]


def exists(name):
    return meta(name) is not None


def base(name):
    """Agreed prop that a variant such as chair_cafe_black derives from."""
    while name not in SIZE and "_" in name:
        name = name.rsplit("_", 1)[0]
    return name


def pick(name):
    """The variant when its file exists, else the base prop."""
    return name if name in SIZE or exists(name) else base(name)


def size(name):
    m = meta(name)
    if m:
        a, b = m["bounds"]["min"], m["bounds"]["max"]
        return b[0] - a[0], b[2] - a[2], b[1] - a[1]
    return SIZE.get(base(name), (.6, .6, 1.0))


def boxes(name):
    """Collision as (cx, cy, cz, hx, hy, hz, yaw) in the prop's own frame."""
    m = meta(name)
    if m is not None:
        return [(*c["center"], *c["half"], c.get("yaw", 0.0)) for c in m.get("collision") or []]
    b = base(name)
    if b in SOFT:
        return []
    w, d, h = SIZE.get(b, (.6, .6, 1.0))
    if b == "stall":
        return [(-w / 2 + .02, h / 2, 0, .02, h / 2, d / 2, 0), (w / 2 - .02, h / 2, 0, .02, h / 2, d / 2, 0), (-w / 2 + .1, h / 2, -d / 2 + .02, .1, h / 2, .02, 0)]
    return [(0, h / 2, 0, w / 2, h / 2, d / 2, 0)]


def footprint(name):
    """Width and depth used for placing, and the offset of the footprint centre from the pivot."""
    m = meta(name)
    if m:
        a, b = m["bounds"]["min"], m["bounds"]["max"]
        return b[0] - a[0], b[2] - a[2], (a[0] + b[0]) / 2, (a[2] + b[2]) / 2
    w, d, _ = size(name)
    return w, d, 0.0, 0.0
