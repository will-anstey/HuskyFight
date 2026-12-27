"""Hand-measured site plan of the campus: what OpenStreetMap does not say about paving, lawns and planting beds.

Coordinates are campus metres (x east, z south), read off public aerial imagery and checked against the OSM outlines.
Materials are the shared names of docs/ARCHITECTURE.md plus a few `world_` ones (Assets/world/materials.json).
"""
import json
import math
import os

import numpy as np
import shapely
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon, box

def known(name, other):
    """A shared material, or its stand-in while it is not defined yet."""
    return name if name in json.load(open(os.path.join(os.path.dirname(__file__), "../../Assets/materials/materials.json"))) else other


BRICK, CONC, PAVER, ASPH, WORN = "brick_paver_red", "concrete_sidewalk", "paver_grey", "asphalt", "asphalt_worn"
HERR = known("brick_paver_herringbone", BRICK)          # plazas and quads; long walks have running bond along the way
LAWN, MULCH, DIRT, TURF, STONE = "grass_lawn", "mulch", "dirt", "turf_field", "world_stone_light"
SAND, COURT_BLUE, COURT_GREEN, PAVER_DARK = "world_sand", "world_court_blue", "world_court_green", "world_paver_dark"

HUNT = math.atan2(-0.485, 0.874)            # direction of Huntington Avenue in the (x, z) plane
RAIL = math.atan2(-0.74, 0.67)              # direction of the rail corridor and Columbus Avenue


def ellipse(cx, cz, a, b, turn=0.0, n=16):
    return affinity.rotate(affinity.scale(Point(cx, cz).buffer(1, n), a, b), turn, origin=(cx, cz), use_radians=True)


def strip(pts, w, cap="flat", join="round"):
    return LineString(pts).buffer(w / 2, cap_style=cap, join_style=join)


# ---------------------------------------------------------------- paved places: (name, material, pattern angle, polygon)
PAVED = [
    ("krentzman", HERR, HUNT, [(-26, -140), (25, -167), (40, -148), (51, -118), (54, -104), (35, -98), (21, -91), (7, -85), (-8, -98), (-21, -122)]),
    ("ell_west", HERR, HUNT, [(7, -85), (21, -91), (27, -80), (20, -62), (13, -58), (6, -66), (2, -78)]),
    ("cabot_court", WORN, HUNT, [(-86, -92), (-80, -93), (-74, -82), (-57, -92), (-50, -86), (-52, -78), (-63, -69), (-74, -74)]),
    ("library_quad", HERR, HUNT, [(-16, -3), (-7, -14), (24, -27), (31, -36), (41, -38), (50, -19), (66, 14), (58, 27), (31, 39), (8, 47), (-5, 39), (-9, 20)]),
    ("garden_walk", PAVER, HUNT, [(-46, 53), (-38, 51), (-27, 43), (-10, 36), (-4, 36), (-2, 42), (-12, 45), (-26, 52), (-37, 60), (-48, 62)]),
    ("egan_plaza", HERR, HUNT, [(-31, 103), (-20, 97), (-6, 89), (1, 82), (10, 84), (15, 99), (9, 106), (-3, 110), (-13, 115), (-26, 114)]),
    ("dana_terrace", CONC, HUNT, [(-101, 138), (-73, 133.5), (-64, 131), (-61, 134), (-71, 148), (-84, 157), (-90, 146), (-101, 145)]),
    ("science_quad", HERR, HUNT, [(100, -44), (103, -58), (117, -70), (131, -77), (143, -74), (148, -62), (160, -52), (153, -40), (138, -38), (117, -30)]),
    ("dodge_mugar", HERR, HUNT, [(55, -103), (70, -109), (84, -116), (84, -109), (72, -101), (61, -96)]),
    ("mugar_yard", WORN, HUNT, [(58, -98), (72, -104), (80, -88), (89, -70), (94, -60), (84, -55), (75, -57), (65, -78)]),
    ("mugar_south", HERR, HUNT, [(79, -62), (94, -60), (105, -64), (107, -54), (99, -44), (86, -45), (77, -54)]),
    ("mugar_front", CONC, HUNT, [(82, -112), (92, -118), (99, -107), (88, -101)]),
    ("curry_east", HERR, HUNT, [(103, -34), (116, -32), (126, -6), (131, 4), (124, 10), (117, 0), (106, -22)]),
    ("curry_south", CONC, HUNT, [(58, 14), (72, 8), (86, 22), (104, 24), (124, 13), (127, 20), (106, 32), (76, 36), (60, 28)]),
    # Law school, Forsyth Street
    ("law_court", CONC, HUNT, [(-247, 25), (-238, 18), (-215, 6), (-190, -7), (-160, -2), (-149, 5), (-146, 14), (-160, 17), (-186, 4), (-203, 13), (-201, 28),
                               (-213, 33), (-222, 40), (-229, 31)]),
    ("kariotis_front", HERR, HUNT, [(-229, 33), (-218, 33), (-205, 40), (-199, 45), (-200, 56), (-208, 57), (-222, 50), (-232, 42)]),
    # Centennial Common
    ("centennial_circle", HERR, 0.0, Point(-147.3, 193.8).buffer(7.9, 16)),
    ("shillman_steps", BRICK, 0.2, [(-155, 176), (-133, 169), (-122, 163), (-119, 144), (-124, 144), (-129, 160), (-139, 171), (-154, 175.5), (-150, 190), (-154, 190)]),
    ("common_west", BRICK, 0.12, [(-232, 200), (-219, 202), (-199, 203.5), (-198, 212.5), (-219, 211.5), (-232, 209)]),
    ("common_west_cap", ASPH, 0.0, Point(-194, 208).buffer(6.4, 16)),
    ("ryder_court", ASPH, 0.0, [(-140, 236), (-133, 230), (-128, 219), (-122, 219), (-126, 231), (-121, 239), (-112, 241), (-116, 247), (-122, 256), (-137, 258), (-141, 250)]),
    ("busway_foot", CONC, RAIL, [(-106, 229), (-91, 232), (-78, 224), (-72, 212), (-60, 199), (-52, 204), (-128, 286), (-141, 298), (-147, 297), (-121, 262), (-108, 245)]),
    # West Village
    ("wv_quad", HERR, 0.4, [(-352, 141), (-336, 139), (-316, 151), (-309, 160), (-315, 176), (-324, 190), (-334, 214), (-346, 219), (-361, 214), (-382, 203), (-377, 187),
                             (-366, 176), (-361, 152)]),
    ("wv_walk", BRICK, 0.4, [(-290, 8), (-273, -4), (-262, 6), (-250, 24), (-232, 35), (-222, 43), (-225, 50), (-250, 42), (-263, 44), (-280, 54), (-295, 74), (-302, 92),
                             (-305, 110), (-314, 124), (-332, 150), (-338, 146), (-323, 120), (-333, 106), (-347, 108), (-346, 98), (-331, 90), (-318, 84), (-311, 70), (-303, 50), (-291, 40)]),
    ("wv_field_street", BRICK, 0.9, [(-324, 184), (-315, 181), (-297, 184), (-291, 180), (-283, 184), (-272, 196), (-274, 210), (-292, 210), (-303, 214), (-310, 200), (-326, 196)]),
    ("willis_front", HERR, 0.3, [(-229, 90), (-213, 86), (-212, 100), (-217, 109), (-224, 103)]),
    # Speare Place and Stetson
    ("stetson_east_front", ASPH, HUNT, [(-146, -253), (-137, -251), (-127, -243), (-124, -235), (-127, -226), (-137, -213), (-144, -224)]),
    ("stetson_west_front", HERR, HUNT, [(-168, -207), (-157, -214), (-148, -213), (-133, -219), (-130, -213), (-146, -204), (-158, -199), (-163, -193), (-169, -200)]),
    # Bridge landing, plaza by EXP, Columbus Avenue
    ("isec_plaza", "isec", RAIL, [(106, 158), (110, 164), (120, 172), (135, 176), (146, 170), (150, 166), (160, 178), (164, 187), (124, 221), (112, 221), (116, 200), (112, 186), (104, 176), (99, 171)]),
    ("isec_loop", CONC, RAIL, [(72, 170), (68, 160), (76, 146), (84, 132), (94, 125), (107, 124), (110, 133), (98, 131), (91, 137), (90, 146), (91, 157), (82, 167), (90, 178), (80, 182)]),
    ("exp_south", CONC, RAIL, [(66, 264), (84, 248), (96, 236), (106, 232), (124, 223), (128, 226), (74, 272)]),
    ("exp_west", CONC, RAIL, [(41, 252), (29, 232), (33, 214), (38, 214), (38, 232), (52, 254), (66, 263), (60, 272)]),
    # International Village and Renaissance Park
    ("iv_plaza", HERR, 0.28, [(-46, 384), (-32, 362), (-9, 338), (8, 326), (22, 341), (1, 361), (-5, 367), (-14, 378), (2, 404), (14, 414), (-2, 429), (-13, 437), (-26, 422), (-36, 392)]),
    ("carter_plaza", STONE, RAIL, [(369, -28), (383, -40), (392, -32), (378, -18)]),
    ("carter_corner", CONC, RAIL, [(400, -43), (411, -45), (418, -38), (410, -29), (404, -33)]),
]

# Paving that is cut into a lawn: half circle in front of the sign wall on Huntington Avenue.
SIGN_ARC = dict(center=(3.6, -150.6), radius=8.6, out=(0.485, 0.874))
CUT_IN = [("sign_plaza", PAVER, HUNT, Point(3.6, -150.6).buffer(8.6, 16))]

# Ground plans of the pedestrian bridges (centrelines), kept free of other structures, and footprints that they fill completely.
BRIDGES = [
    [(7.2, 86.3), (9.3, 95.6), (11.5, 104.0), (21.2, 125.7), (34.1, 141.9), (51.5, 154.6), (64.5, 160.7), (73.3, 165.9), (88, 174), (105, 188), (112, 204), (117.9, 227.9)],
    [(164.0, 47.6), (158.4, 44.1), (137.7, 25.3)], [(135.8, 23.4), (160.3, -1.9)], [(158.4, 44.1), (133.5, 71.6)], [(299, -160), (325, -135)], [(308, -120), (322, -138), (327, -134)],
]

# Shoreline of the pond in the Back Bay Fens and of the river west of the footbridge.
WATER = [
    [(-452, -450), (-427, -440), (-383, -443), (-353, -435), (-327, -425), (-307, -422), (-295, -407), (-293, -383), (-295, -360), (-307, -340), (-323, -330), (-332, -313),
     (-340, -297), (-360, -280), (-383, -263), (-407, -247), (-430, -233), (-450, -233), (-448, -250), (-445, -267), (-430, -283), (-417, -303), (-412, -320), (-407, -327),
     (-393, -325), (-380, -333), (-365, -347), (-368, -367), (-378, -387), (-383, -400), (-400, -413), (-412, -420), (-423, -410), (-433, -402), (-450, -397), (-473, -395),
     (-485, -402), (-487, -413), (-480, -422), (-467, -430), (-457, -443)],
    [(-457, -237), (-450, -223), (-487, -210), (-520, -200), (-540, -190), (-566, -178), (-600, -168), (-660, -160), (-660, -196), (-600, -206), (-566, -222), (-540, -250), (-527, -237),
     (-522, -217), (-507, -212), (-493, -217), (-487, -230)],
]

# ---------------------------------------------------------------- lawns and beds that OpenStreetMap lacks
LAWNS = [
    ("centennial_oval", ellipse(-166.2, 210.2, 23.6, 16.7)),
    ("common_nw", [(-207, 187.5), (-183, 186), (-181, 190.5), (-187, 194), (-190, 196.5), (-194, 199.5), (-200, 203), (-207, 203.5)]),
    ("common_sw", [(-207, 213), (-201, 213), (-196, 217), (-190, 223), (-183, 227.5), (-176, 230), (-173.5, 231), (-173.5, 238.5), (-208, 235)]),
    ("common_south", [(-168.5, 231), (-157, 230.5), (-147, 226.5), (-140, 220), (-134, 217.5), (-129.5, 222), (-132, 230), (-140, 235), (-152, 239), (-161, 240.3), (-168.5, 239.5)]),
    ("wv_ne", [(-343.5, 150.5), (-332, 150.5), (-323, 155.5), (-320, 163), (-320.5, 172), (-326, 184.5), (-328.5, 185.5), (-342, 156)]),
    ("wv_west", [(-347.5, 153), (-353.5, 156.5), (-357, 164), (-360.5, 177), (-360.5, 183), (-333.5, 187), (-332.5, 185), (-346, 156)]),
    ("wv_south", [(-363.5, 187.5), (-334, 190.8), (-332, 194), (-337, 202.5), (-345, 206.5), (-355, 204.5), (-362.5, 199), (-365.5, 193)]),
    ("churchill_north", [(-59, 9), (-54, -6), (-40, -13), (-27, -11), (-27, -4), (-37, -5), (-44, -3), (-50, 1), (-54.5, 6)]),
    ("churchill_front", [(-50, 6.5), (-46, 1.5), (-40, -0.5), (-30, 0), (-32, 5), (-45, 11.5), (-51, 11.5)]),
    ("science_west", [(107, -57), (119, -66.5), (124, -58), (124, -52), (113.5, -46.5)]),
    ("science_east", [(134, -73.5), (143, -70), (148, -60), (141, -50.5), (138, -52), (138, -59), (131, -66)]),
    ("iv_south", [(-4.5, 418), (7.5, 411), (12.5, 420), (-0.5, 427)]),
    ("speare_front", [(-107.5, -145), (-53, -173.5), (-49.5, -166.5), (-104.5, -138)]),
    ("isec_hill", [(76, 163.5), (72.5, 158), (77, 148.5), (83, 141), (87, 143), (88, 150), (87, 156), (82, 161.5)]),
    ("isec_slope", [(92, 160), (91, 150), (92, 141), (97, 147), (104, 158), (100, 169), (86, 165.5)]),
]
BEDS = [
    ("library_n", [(-3, -11), (13, -18.5), (15, -14), (1, -5)]),
    ("snell_eng_garden_n", [(-45, 51.5), (-39, 49.5), (-28, 42), (-13, 35.5), (-13, 28), (-30, 34), (-46, 43)]),
    ("snell_eng_garden_s", [(-35, 60), (-26, 54), (-14, 47.5), (-11, 51), (-20, 57), (-31, 63)]),
    ("hayden_east", [(8, -84), (14, -66), (24, -49), (29, -37), (25, -33), (17, -43), (8, -60), (4.5, -70)]),
    ("dana_front", [(-107, 104), (-96, 107), (-91, 110), (-103, 117.5)]),
    ("dana_corner", [(-103, 121), (-90, 115), (-80, 128), (-77, 132), (-99, 137)]),
    ("terrace_south", [(-93, 147), (-88, 148), (-84, 158), (-90, 161), (-95, 156)]),
    ("law_1", [(-211, 9.5), (-189, -0.5), (-181, 13), (-203, 23)]),
    ("law_2", [(-227.5, 20.5), (-219, 15.5), (-214, 24.5), (-222.5, 29.5)]),
    ("law_3", [(-244.5, 28), (-233.5, 21.5), (-224, 32), (-224, 38), (-234, 36)]),
    ("wv_h_oval", [(-290.5, 49), (-289.5, 55), (-296, 66), (-300.5, 70), (-301.5, 64), (-298, 55)]),
    ("wv_h_round", Point(-306.5, 60).buffer(3.0, 10)),
    ("wv_h_long", [(-316, 68), (-311, 70.5), (-306, 76), (-310, 81), (-316.5, 85)]),
    ("wv_oval_n", ellipse(-317, 97.8, 5.4, 3.9)),
    ("wv_oval_s", ellipse(-317, 110.2, 5.4, 4.4)),
    ("science_n", [(118, -72), (130, -78.5), (132.5, -75), (121, -69)]),
    ("science_s", [(121, -38.5), (133, -42), (137, -38), (124, -32)]),
    ("curry_oval_n", ellipse(129.5, 12, 4.2, 2.4, 0.5)),
    ("curry_oval_s", ellipse(139, 3.5, 4.2, 2.4, 0.5)),
    ("marino_round", ellipse(-161, -106, 5.5, 3.6, HUNT)),
    ("exp_n1", [(83, 176.5), (96, 185.5), (104, 193), (100, 196), (86, 184)]),
    ("isec_steps_n", [(80, 169.5), (99, 172.5), (99, 176), (88, 173)]),
    ("carter_1", [(330, -76), (341, -86), (345, -82), (334, -71)]),
    ("carter_2", [(322, -57), (333, -68.5), (337, -65), (326, -53)]),
    ("carter_3", [(361, -23), (368, -29), (373, -23.5), (377, -18), (369, -10), (363, -15.5)]),
]

# Path widths and materials that differ from the defaults: way id -> (width, material, brick edge width)
PATHS = {
    829947866: (5.6, BRICK, 0), 220488898: (4.6, PAVER, 0), 102665157: (4.6, BRICK, 0), 102665166: (5.0, BRICK, 0), 205282947: (5.0, BRICK, 0),
    220488215: (3.4, BRICK, 0), 666138916: (5.0, BRICK, 0), 102665163: (5.0, PAVER, 0), 102665156: (5.0, BRICK, 0), 102665165: (4.6, BRICK, 0),
    8639095: (5.2, ASPH, 0.7), 220592079: (2.4, CONC, 0), 220481317: (3.6, CONC, 0), 220483755: (4.0, BRICK, 0), 220484730: (3.8, BRICK, 0),
    102665159: (5.6, ASPH, 0.8), 667761474: (4.0, CONC, 0), 680356314: (4.4, CONC, 0), 1454034082: (6.0, BRICK, 0), 693356990: (4.2, PAVER, 0),
    181024751: (5.4, ASPH, 1.0), 301735122: (4.0, ASPH, 0.5), 383938875: (4.6, ASPH, 0.5), 181024758: (5.4, ASPH, 0.5), 205284533: (4.0, ASPH, 0.4),
    350651978: (4.6, ASPH, 0.4), 213162446: (4.2, ASPH, 0), 181024752: (3.4, ASPH, 0), 1355690677: (3.4, ASPH, 0), 181024754: (4.0, ASPH, 0),
    8642499: (4.2, ASPH, 0.8), 8644075: (4.4, ASPH, 0.8), 1227867358: (4.2, ASPH, 0.8), 1289220187: (4.2, ASPH, 0.8),
    220527937: (2.6, BRICK, 0), 383939212: (2.8, BRICK, 0), 213162450: (6.0, BRICK, 0), 87905236: (5.0, BRICK, 0), 220615650: (5.0, BRICK, 0),
    8652316: (5.6, ASPH, 0.8), 1289220188: (4.4, ASPH, 0.5), 220615644: (2.6, ASPH, 0), 1198555029: (4.0, BRICK, 0), 946198652: (3.0, BRICK, 0),
    667761622: (5.0, BRICK, 0), 220615647: (3.2, BRICK, 0), 1137349535: (4.6, BRICK, 0), 1159890714: (4.0, BRICK, 0), 1159890715: (3.0, BRICK, 0),
    466467178: (6.4, ASPH, 0), 466467179: (6.8, ASPH, 0), 680356316: (3.6, ASPH, 0), 680356317: (3.0, CONC, 0), 1207473132: (3.0, BRICK, 0),
    945442398: (2.0, CONC, 0), 384189584: (3.6, ASPH, 0), 642277530: (3.0, ASPH, 0), 685455099: (4.0, BRICK, 0), 911553335: (4.0, BRICK, 0),
    570815191: (4.6, CONC, 0), 1290371146: (3.0, CONC, 0), 1487051617: (5.0, CONC, 0), 301735118: (4.0, CONC, 0), 205284543: (4.0, CONC, 0),
    205284540: (5.6, CONC, 0), 1207470881: (2.4, CONC, 0), 220484731: (3.0, ASPH, 0), 220526901: (2.6, ASPH, 0), 1253306025: (3.0, CONC, 0),
}
SKIP_PATHS = {89534010, 89534012, 1489633138, 666138918, 667495959, 667495960, 815054221, 1486430874, 301735120, 677137793, 220488217, 588769373,
              861231769, 1486402355, 1189178914, 1189181390, 1189181391, 677137796, 220615642, 220615643, 1042016378, 1042016382, 1198555026,
              1486236697, 1487515639, 666138917}

# Sidewalks: street -> (width behind the kerb, material, width of a brick band at the kerb)
WALKS = {
    "Huntington Avenue": (4.6, BRICK, 0), "Forsyth Street": (3.6, CONC, 0), "Forsyth Way": (2.8, CONC, 1.0), "Hemenway Street": (3.4, CONC, 1.1), "Leon Street": (3.8, BRICK, 0),
    "Columbus Avenue": (4.4, CONC, 1.3), "Massachusetts Avenue": (4.6, BRICK, 0), "Ruggles Street": (3.4, CONC, 0), "Parker Street": (3.0, CONC, 0),
    "Saint Botolph Street": (3.0, CONC, 0.9), "Gainsborough Street": (3.2, BRICK, 0), "Saint Stephen Street": (3.0, BRICK, 0), "Symphony Road": (3.0, BRICK, 0),
    "Opera Place": (3.2, BRICK, 0), "Speare Place": (2.4, CONC, 0), "Westland Avenue": (3.6, BRICK, 0), "Tremont Street": (4.0, CONC, 1.2), "Fenway": (3.0, CONC, 0),
    "Melnea Cass Boulevard": (3.6, CONC, 0),
}
WALK_DEFAULT = (2.7, CONC, 0)

# Streets with trees behind the kerb: distance between them.
STREET_TREES = {
    "Huntington Avenue": 10.5, "Forsyth Street": 11.0, "Forsyth Way": 9.0, "Hemenway Street": 10.0, "Leon Street": 12.0, "Columbus Avenue": 9.5, "Massachusetts Avenue": 11.0,
    "Ruggles Street": 12.0, "Parker Street": 11.0, "Saint Botolph Street": 9.0, "Gainsborough Street": 9.0, "Saint Stephen Street": 9.0, "Symphony Road": 9.0, "Opera Place": 10.0,
    "Westland Avenue": 10.0, "Tremont Street": 11.0, "Fenway": 10.0, "Camden Street": 12.0, "Coventry Street": 11.0, "Burke Street": 11.0, "Benton Street": 11.0,
    "Melnea Cass Boulevard": 12.0, "Greenleaf Street": 12.0, "Speare Place": 11.0,
}

# Grounds whose leftover space is lawn. Everything else falls back to worn asphalt behind buildings and small front gardens.
CAMPUS = [
    [(-168, -68), (30, -174), (96, -207), (150, -240), (218, -212), (240, -178), (228, -128), (246, -96), (168, 2), (96, 72), (22, 146), (-58, 214), (-112, 216), (-130, 60)],
    [(-332, 20), (-262, -20), (-168, -68), (-126, 60), (-96, 200), (-80, 226), (-152, 322), (-232, 326), (-418, 224), (-372, 120)],
    [(-200, -196), (-188, -300), (-112, -318), (-86, -240), (-44, -164), (-118, -124), (-180, -92), (-214, -150)],
    [(30, 182), (134, 76), (200, 70), (262, 126), (258, 158), (90, 290), (30, 268)],
    [(-134, 372), (-40, 330), (20, 326), (60, 384), (-20, 440), (-104, 486), (-146, 420)],
]

# Walls with a planted strip in front (metres). Buildings that stand directly in the paving are left out.
FOUNDATION = {
    "richards_hall": 1.7, "ell_hall": 1.7, "dodge_hall": 1.8, "hayden_hall": 1.6, "churchill_hall": 1.6, "mugar_life_sciences": 1.6, "robinson_hall": 1.6,
    "hurtig_hall": 1.4, "blackman_auditorium": 1.4, "cabot_center": 1.6, "snell_library": 1.8, "snell_engineering_center": 1.6, "dana_research_center": 1.8,
    "egan_research_center": 2.2, "knowles_center": 1.6, "stearns_center": 1.6, "dockser_hall": 1.6, "kariotis_hall": 1.4, "cargill_hall": 1.6, "speare_hall": 1.6,
    "stetson_east": 1.8, "stetson_west": 1.8, "ryder_hall": 1.6, "shillman_hall": 1.4, "willis_hall": 1.5, "west_village_a_north": 1.5, "west_village_a_south": 1.5,
    "west_village_b": 1.6, "west_village_c": 1.6, "west_village_e": 1.8, "west_village_f": 1.4, "west_village_g": 1.5, "meserve_hall": 1.4, "nightingale_hall": 1.3,
    "holmes_hall": 1.3, "international_village": 1.6, "renaissance_park": 1.4, "raytheon_amphitheater": 1.8, "forsyth_building": 1.2,
}


def flower(cx, cz, inner, reach, petals, width, turn=0.0):
    """Petal pattern of light paving."""
    g = [Point(cx, cz).buffer(inner, 12)]
    for k in range(petals):
        a = turn + 2 * math.pi * k / petals
        g.append(ellipse(cx + math.cos(a) * (inner + reach) / 2, cz + math.sin(a) * (inner + reach) / 2, (reach - inner) / 2 + 0.6, width, a, 8))
    return shapely.union_all(g)


def patterns(plans):
    """Inlaid paving patterns that lie on top of the plazas: (name, material, angle, polygon)."""
    out = [
        ("egan_flower", STONE, 0.3, flower(-12, 97, 1.2, 6.6, 8, 1.35, 0.2)),
        ("library_core", STONE, 0.0, Point(24.8, 8.4).buffer(1.6, 12)),
        ("library_star", PAVER_DARK, 0.0, flower(24.8, 8.4, 2.6, 9.6, 8, 1.1, 0.39)),
        ("library_circle", STONE, 0.0, Point(24.8, 8.4).buffer(11.0, 24)),
        ("science_core", PAVER_DARK, 0.0, Point(131, -55).buffer(2.2, 12)),
        ("science_circle", STONE, 0.0, Point(131, -55).buffer(5.8, 16)),
        ("krentzman_ring", STONE, 0.0, Point(16.4, -122.6).buffer(14.4, 24).difference(Point(16.4, -122.6).buffer(13.9, 24))),
        ("centennial_core", STONE, 0.0, Point(-147.3, 193.8).buffer(1.5, 12)),
        ("wv_h_ring", STONE, 0.0, Point(-306, 68.5).buffer(5.2, 16).difference(Point(-306, 68.5).buffer(3.6, 16))),
        ("dana_circle", STONE, 0.0, Point(-96, 122).buffer(2.4, 12)),
    ]
    # Light and dark bands that sweep around the curved front of the science building
    isec = plans["isec"].footprint
    plaza = Polygon(dict((n, p) for n, _, _, p in PAVED)["isec_plaza"])
    bands, d = [], 0.6
    for k, w in enumerate((1.6, 1.0, 2.2, 1.2, 1.4, 2.0, 1.1, 2.4, 1.2, 1.7, 2.6, 1.3, 1.9, 1.2, 2.2, 1.5, 2.0)):
        if k % 2:
            bands.append(isec.buffer(d + w, 12).difference(isec.buffer(d, 12)))
        d += w
    out.append(("isec_bands", PAVER_DARK, RAIL, shapely.union_all(bands).intersection(plaza)))
    return out


# ---------------------------------------------------------------- furniture with a known place (see outdoor_furniture.py)
def _round(a, r=16.6, cx=-96.0, cz=212.0):
    """On the outer lane of the Forsyth Street turning circle, driving anticlockwise."""
    return cx + r * math.cos(a), cz + r * math.sin(a), math.atan2(math.sin(a), math.cos(a))


def yaw_to(dx, dz):
    return math.atan2(dx, -dz)


NW, SE = yaw_to(-0.485, -0.874), yaw_to(0.485, 0.874)        # towards Huntington Avenue and away from it

# (prefab, x, z, yaw, radius)
OBJECTS = [
    ("sign_campus_centennial", -112.5, 164.0, yaw_to(1, 0.1), 0.7), ("sign_campus_isec", 128.0, 183.0, yaw_to(0.6, 0.7), 0.7), ("sign_campus_west", -219.0, 95.0, yaw_to(1, 0), 0.7),
    ("sign_campus_krentzman", 31.0, -147.5, NW, 0.7),
    ("banner_pole", -10.5, -145.5, NW, 0.35), ("banner_pole", 17.5, -160.5, NW, 0.35), ("banner_pole", 27.5, -165.5, NW, 0.35),
    ("banner_pole", -137.6, 181.6, 0.8, 0.35), ("banner_pole", -157.6, 183.8, -0.8, 0.35), ("banner_pole", -133.5, 200.0, 1.6, 0.35),
    ("banner_pole", -271.4, 41.6, 1.12, 0.35), ("banner_pole", -263.6, 35.0, 1.12, 0.35), ("banner_pole", -273.6, 19.4, 1.12, 0.35),        # forecourt of West Village H
    ("van_black",) + _round(-0.55) + (2.6,), ("van_black",) + _round(-0.05) + (2.6,), ("van",) + _round(2.75) + (2.6,),
    ("truck_food", -108.5, 180.5, yaw_to(-1, 0.25), 2.6), ("truck_food", 141.0, -46.0, yaw_to(-0.8, 0.5), 2.6),
]
OPEN_LAWNS = [ellipse(-166.2, 210.2, 21.5, 14.6), ellipse(16.4, -122.6, 12.2, 12.2), [(-338, 158), (-330, 156), (-325, 164), (-326, 178), (-331, 184)], [(-352, 160), (-347, 158), (-338, 180), (-355, 180)],
              [(-358, 191), (-338, 193.5), (-342, 202), (-356, 200)], [(-4, 0), (24, -14), (36, -10), (46, 10), (30, 30), (6, 38), (-4, 20)], [(2.5, -158), (14, -154), (2, -139), (-8, -142)]]
# Emergency phones: the first fourteen are the real ones of the north side, the others follow the south side notes.
PHONES = [(28, -57), (39.0, -104.8), (-56, -56), (28, 36), (-118, 33), (7, 127), (-104, -201), (-199, -214), (-18, -306), (151, -145), (253, -178), (-119, 114), (-202, 108), (-175, -38),
          (98.5, 124.2), (119.8, 224.5), (-232.6, 214.2), (-327.5, 187.5), (-20.0, 362.0), (166.0, 26.5),
          (55.1, 257.4), (-116.5, 219.4), (-191.9, 217.6), (-342.7, 111.5), (-370.5, 235.8), (-323.8, 253.8), (-215.6, 322.1), (247.8, 80.6), (370.8, -7.4), (405.5, -42.7)]
# Fences: (prefab, panel width, corner points, gaps (x, z, radius))
FENCES = [
    ("fence_chain", 3.0, [(371.0, -2.2), (323.4, 48.4), (233.7, -33.2), (256.5, -59.6), (278.6, -77.4), (371.0, -2.2)], [(347, 23, 3), (278, 8, 3), (245, -46, 3), (326, -39, 3)]),
]
# Loose groups of lawn chairs and picnic tables: x, z, number, spread
CHAIR_GROUPS = [(-155, 211, 6, 5), (-173, 205, 6, 5), (-164, 219, 5, 4), (-176, 216, 4, 4), (-330, 168, 5, 4), (-350, 194, 6, 5), (-351, 170, 4, 4), (14, -124, 6, 6), (-46, 4, 4, 3), (79, 151, 4, 3.5), (8, -152, 3, 3),
                (-80, -155, 5, 6), (-152, 190, 3, 3), (118, -20, 4, 4), (104, 14, 4, 5)]
TABLE_GROUPS = [(-279, 83, 4, 5), (127, 188, 5, 7), (100, 240, 5, 6), (48, 8, 4, 6), (8, 345, 5, 7), (-138, -238, 3, 5), (-127, 158, 3, 4), (-24, 106, 3, 5), (-262, 24, 3, 6), (-352, 118, 3, 5), (136, -48, 4, 6)]
