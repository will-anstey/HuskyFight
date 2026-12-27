"""Lettering atlas: every string once, white with alpha, in Helvetica Neue Medium. Assets/materials/signs.json says where each
string is, so that a sign is one quad.

{"texture", "capHeight", "baseline", "strings": {text: {"uv": [u0, v0, u1, v1], "aspect": width / height}}}
A quad of height h shows capitals of capHeight * h that stand on the line baseline * h below its top edge.
"""
import json
import os

import numpy as np
from PIL import Image, ImageDraw

import ink
import texlib as T
from registry import maps, mat

SIZE, EM, ROW, BASE, PAD, SS = (2048, 4096), 40, 48, 0.78, 5, 3
OUT = os.path.join(os.path.dirname(T.OUT), "materials", "signs.json")

HALLS = """Ell Hall|Blackman Auditorium|Curry Student Center|Dodge Hall|Richards Hall|Hayden Hall|Churchill Hall|Mugar Life Sciences Building|Robinson Hall|Hurtig Hall|Cullinane Hall
Cabot Physical Education Center|Cabot Center|Barletta Natatorium|Forsyth Building|Snell Library|Snell Engineering Center|Dana Research Center|Egan Research Center|Raytheon Amphitheater
Latinx Student Cultural Center|Knowles Center|Stearns Center|Cargill Hall|Kariotis Hall|Dockser Hall|Lake Hall|Nightingale Hall|Holmes Hall|Meserve Hall|Shillman Hall|Ryder Hall
Behrakis Health Sciences Center|Behrakis Center|West Village|West Village A|West Village B|West Village C|West Village E|West Village F|West Village G|West Village H|Willis Hall
Marino Recreation Center|Marino Center|Speare Hall|Stetson East|Stetson West|East Village|Interdisciplinary Science and Engineering Complex|ISEC|EXP|SquashBusters Center|Renaissance Park
International Village|Columbus Place|Matthews Arena|Burstein Hall|Burton Hall|Cahners Hall|Chandler Hall|Cushing Hall|Davenport Commons|Fenway Center|Jefferson Hall|Kennedy Hall|Kerr Hall
Levine Hall|Light Hall|Loftman Hall|Melvin Hall|Rubenstein Hall|Smith Hall|White Hall|Williston Hall|Columbus Garage|Gainsborough Garage|Renaissance Garage|West Village Garage
Centennial Common|Krentzman Quad|Northeastern University|Ruggles|Ruggles Station"""
STREETS = """Huntington Avenue|Massachusetts Avenue|Columbus Avenue|Tremont Street|Ruggles Street|Forsyth Street|Forsyth Way|Leon Street|Parker Street|Hemenway Street|Gainsborough Street
Saint Botolph Street|Saint Stephen Street|Camden Street|Louis Prang Street|Field Street|Cabot Street|Westland Avenue|Northampton Street|Melnea Cass Boulevard|Speare Place|Opera Place|Greenleaf Street|Museum Road"""
PLAQUES = """Exit|Entrance|Main Entrance|Push|Pull|Open|Closed|Stairs|Stair A|Stair B|Stair C|Stair D|Elevator|In case of fire use stairs|Fire exit only|Restroom|Women|Men|All gender restroom|Information|Reception
Office|Classroom|Lecture Hall|Seminar Room|Computer Lab|Laboratory|Study Room|Quiet Study|Reading Room|Library|Bookstore|Food Court|Dining Hall|Cafe|Kitchen|Ballroom|Lounge|Mail Room|Laundry|Lobby
Gymnasium|Fitness Floor|Track|Pool|Court 1|Court 2|Court 3|Climbing Wall|Locker Rooms|Equipment|Ice Rink|Penalty Box|Home|Visitors|Tickets|Section A|Section B|Section C|Section D
Floor 1|Floor 2|Floor 3|Floor 4|Floor 5|Floor 6|Floor 7|Floor 8|Level 1|Level 2|Level 3|Basement|Roof|Staff only|Authorized personnel only|No entry|No smoking|Mechanical|Electrical|Storage|Custodian
Platform 1|Platform 2|Inbound|Outbound|Trains|Buses|Track 1|Track 2|To trains|Loading Dock|Deliveries|Visitor Parking|Bicycles only|Caution wet floor|High voltage|Quiet please|Please recycle|Trash|Recycling|Compost"""


def strings():
    names = [s for block in (HALLS, STREETS, PLAQUES) for line in block.split("\n") for s in line.split("|")]
    return list(dict.fromkeys(q for s in names for q in (s, s.upper()))) + [str(i) for i in range(10)] + [f"{i:03d}" for i in range(1, 500)]


def layout():
    """Rows of equal height, filled from the longest string to the shortest. Returns {text: (x, y, width)}."""
    f, rows, out = ink.font("hel-m", EM * SS), [], {}
    wide = {s: int(np.ceil(f.getlength(s) / SS)) + 2 * PAD for s in strings()}
    for s in sorted(wide, key=lambda s: (-wide[s], s)):
        i = next((i for i, x in enumerate(rows) if x + wide[s] <= SIZE[0]), None)
        if i is None:
            rows.append(0)
            i = len(rows) - 1
        out[s] = rows[i], i * ROW, wide[s]
        rows[i] += wide[s]
    if len(rows) * ROW > SIZE[1]:
        raise SystemExit(f"signs: {len(rows)} rows do not fit")
    return out


@maps("signs", SIZE)
def signs(size):
    W, H = size
    im, f, spots = Image.new("L", (W * SS, H * SS), 0), ink.font("hel-m", EM * SS), layout()
    d = ImageDraw.Draw(im)
    for s, (x, y, w) in spots.items():
        d.text(((x + PAD) * SS, (y + ROW * BASE) * SS), s, font=f, fill=255, anchor="ls")
    cap = -f.getbbox("H", anchor="ls")[1] / SS / ROW
    table = {s: dict(uv=[round(v, 6) for v in (x / W, y / H, (x + w) / W, (y + ROW) / H)], aspect=round(w / ROW, 4)) for s, (x, y, w) in sorted(spots.items())}
    with open(OUT, "w") as o:
        json.dump(dict(texture="signs_albedo", capHeight=round(cap, 4), baseline=BASE, strings=table), o, separators=(",", ":"))
    a = np.asarray(im, np.float32).reshape(H, SS, W, SS).mean((1, 3)) / 255
    return dict(albedo=np.ones((H, W, 3), np.float32), alpha=a)


mat("sign_letters", "metal", "signs", None, (0.050, 0.051, 0.055), rough=0.42, metal=0.0, flags=["alphaTest"], guess="#3F4043")
mat("sign_letters_white", "plastic", "signs", None, (0.800, 0.800, 0.785), rough=0.50, metal=0.0, flags=["alphaTest"], guess="#E6E6E4")
mat("sign_plate", "metal", "paint", 0.5, "#28303B", rough=0.44, metal=0.0, guess="#28303B")
