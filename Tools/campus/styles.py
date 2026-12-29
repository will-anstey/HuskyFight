"""Facade vocabulary of the campus: what the walls, windows, bands, roofs and entrances of every building style look like.

A style is a dict; keys that are missing come from BASE. Colours and proportions follow the research notes and photographs.
"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SURFACE = {n: i for i, n in enumerate("concrete brick metal wood glass grass dirt carpet tile snow fabric foliage water asphalt plastic flesh ice".split())}


# ---------------------------------------------------------------- materials that only buildings use

def lin(h):
    c = [int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    return [round(v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4, 4) for v in c]


def paint(h, rough=0.5, metal=0.0, tag="metal", **k):
    return dict(baseColor=[*lin(h), 1.0], roughness=rough, metallic=metal, surface=SURFACE[tag], averageAlbedo=lin(h), **k)


MATERIALS = {
    # window frames and infill panels
    "bld_frame_grey": paint("#A3ABAD", 0.45),
    "bld_frame_silver": paint("#C3C7C9", 0.35, 0.5),
    "bld_frame_bronze": paint("#4F4034", 0.45, 0.4),
    "bld_panel_cream": paint("#D8D3C2", 0.5),
    "bld_panel_white": paint("#DADCDC", 0.42),
    "bld_panel_silver": paint("#D2D5D8", 0.38, 0.35),
    "bld_seam_ash": paint("#8E949A", 0.45, 0.3),
    "bld_seam_dark": paint("#202326", 0.6),
    "bld_panel_ash": paint("#B7BCC2", 0.36, 0.45),
    "bld_bronze": paint("#857160", 0.40, 0.55),
    "bld_bronze_skin": paint("#474540", 0.45, 0.4),
    "bld_pale_front": paint("#BFD0D4", 0.08, 0.2),                    # skylights
    "bld_seam": paint("#8A8F93", 0.6),
    "bld_panel_grey": paint("#8B9197", 0.45, 0.2),
    "bld_panel_charcoal": paint("#3A3D41", 0.5, 0.2),
    "bld_panel_red": paint("#A32B26", 0.45),
    "bld_panel_yellow": paint("#DFA245", 0.5),
    "bld_panel_blue": paint("#2F5E9E", 0.45),
    "bld_panel_slate": paint("#3C474E", 0.5, 0.2),
    "bld_panel_oxblood": paint("#4A2B26", 0.42, 0.25),                 # panels between the windows of Speare Hall
    "bld_front_teal": paint("#23474C", 0.10, 0.25),
    "bld_base_brown": paint("#5A4C44", 0.8, tag="concrete"),            # painted foot of the Forsyth Building
    "bld_front_dark": paint("#1C2628", 0.05, 0.55),                    # clear glass before a dark room
    "bld_front_sky": paint("#5C86A0", 0.05, 0.6),                      # coated glass in front of slabs: mirrors the sky
    "bld_panel_teal": paint("#5C7F86", 0.35, 0.2),
    "bld_louver": paint("#72797E", 0.5, 0.3),
    "bld_steel": paint("#D6D9DB", 0.24, 0.95),
    # glass seen from far away or in storeys without an interior
    "bld_glass_dark": paint("#1B2226", 0.06, tag="glass", flags=["noSnow"]),
    "bld_glass_umber": paint("#2A1E18", 0.06, tag="glass", flags=["noSnow"]),
    "bld_glass_bronze": dict(paint("#5A4234", 0.03, tag="glass", flags=["glass"]), baseColor=[0.36, 0.25, 0.17, 0.16]),      # bronze glass that can break
    "bld_glass_teal": paint("#2B4C51", 0.06, tag="glass", flags=["noSnow"]),
    "bld_glass_aqua": paint("#4A8794", 0.06, tag="glass", flags=["noSnow"]),
    "bld_glass_sky": paint("#47769A", 0.04, 0.55, tag="glass", flags=["noSnow"]),
    "bld_glass_sky2": paint("#335B7A", 0.04, 0.55, tag="glass", flags=["noSnow"]),
    "bld_glass_sky3": paint("#8FB0C0", 0.07, 0.4, tag="glass", flags=["noSnow"]),
    "bld_glass_blue": paint("#28405A", 0.06, tag="glass", flags=["noSnow"]),
    "bld_glass_pale": paint("#7C9BA0", 0.12, tag="glass", flags=["noSnow"]),
    "bld_glass_room": dict(paint("#2A2E2E", 0.07, tag="glass", flags=["noSnow"]), emissive=[0.34, 0.31, 0.25]),
    "bld_glass_room_teal": dict(paint("#2B4C51", 0.07, tag="glass", flags=["noSnow"]), emissive=[0.24, 0.30, 0.28]),
    # a lit room behind curtains, a drawn blind, and the same behind clear glass that can break. The textures are nearly white (0.77, 0.75, 0.73 and
    # 0.74, 0.73, 0.72 on average), so the colours here are divided by that.
    "bld_glass_lit": dict(paint("#4A4338", 0.10, tag="glass", flags=["noSnow", "metricUV"]), emissive=[1.5, 1.17, 0.755], emissiveMap="curtain_folds_albedo", tileSize=1.6),
    "bld_blind": dict(paint("#B9B4A6", 0.35, tag="glass", flags=["noSnow", "metricUV"]), albedo="blind_slats_albedo", baseColor=[0.659, 0.622, 0.528, 1.0], tileSize=1.28),
    "bld_glass_blind": dict(paint("#C9C4B4", 0.05, tag="glass", flags=["glass", "metricUV"]), albedo="blind_slats_albedo", baseColor=[0.793, 0.753, 0.632, 0.93], tileSize=1.28),
    # stone, brick and render
    "bld_slate_purple": paint("#6E5A62", 0.6, tag="concrete"),
    "bld_slate_green": paint("#8E9A92", 0.6, tag="concrete"),
    "bld_granite_pink": dict(albedo="granite_grey_albedo", normal="granite_grey_normal", orm="granite_grey_orm", tileSize=1.2, baseColor=[1.0, 0.85, 0.76, 1.0], averageAlbedo=[0.344, 0.284, 0.246], flags=["metricUV"], surface=0),
    "bld_rust": paint("#5E2F25", 0.5, 0.2),
    "bld_frame_brown": paint("#41302A", 0.45, 0.3),
    "bld_copper": paint("#B0714B", 0.34, 0.65),
    "bld_leaded": paint("#262B33", 0.10, 0.15),                       # stained glass seen from outside
    "bld_curb_cream": paint("#CFC7B8", 0.8, tag="concrete"),
    # signs and awnings
    "bld_sign_dark": paint("#2A2622", 0.45, 0.6),
    "bld_sign_white": paint("#EDEDEA", 0.4),
    "bld_sign_gold": paint("#B8923F", 0.35, 0.8),
    "bld_sign_red": paint("#C8102E", 0.4),
    "bld_awning_red": paint("#A51D22", 0.8, tag="fabric"),
    "bld_crane_yellow": paint("#E6B220", 0.5),
    # Matthews Arena
    "bld_board_white": paint("#E6E9EA", 0.28, tag="plastic"),
    "bld_board_kick": paint("#5FA9D6", 0.32, tag="plastic"),
    "bld_board_cap": paint("#1D3E85", 0.32, tag="plastic"),
    "bld_arena_red": paint("#64201D", 0.42),
    "bld_arena_black": paint("#17181A", 0.55, 0.2),
    "bld_arena_olive": paint("#6E6B3A", 0.6),
    "bld_arena_floor": paint("#5C5E5D", 0.72, tag="concrete"),
    "bld_arena_step": paint("#7C7E7B", 0.7, tag="concrete"),
    "bld_arena_white": paint("#D6D5CD", 0.65, tag="concrete"),
    "bld_arena_grey": paint("#8E9192", 0.65, tag="concrete"),
    "bld_arena_dark": paint("#3E4144", 0.65, tag="concrete"),
    "bld_siding": paint("#A3AB9D", 0.45, 0.2),
    "bld_terracotta": paint("#CDBE9A", 0.72, tag="concrete"),
    "bld_terracotta_dark": paint("#A08E69", 0.78, tag="concrete"),
    "bld_gold": paint("#B58A3C", 0.32, 0.85),
    "bld_lamp_arena": dict(paint("#F4F4F0", 0.5, tag="plastic"), emissive=[15.0, 14.7, 13.8]),
    "bld_led_white": dict(paint("#404244", 0.4, tag="plastic"), emissive=[3.4, 3.4, 3.3]),
    "bld_led_amber": dict(paint("#40300C", 0.4, tag="plastic"), emissive=[4.2, 2.3, 0.25]),
    "bld_led_red": dict(paint("#401010", 0.4, tag="plastic"), emissive=[4.0, 0.22, 0.16]),
    "bld_led_screen": dict(paint("#0B0C10", 0.35, tag="plastic"), emissive=[0.05, 0.055, 0.075]),
    "bld_led_crimson": dict(paint("#300808", 0.35, tag="plastic"), emissive=[1.1, 0.05, 0.07]),
}


def write_materials():
    p = os.path.join(ROOT, "Assets/props/materials_buildings/materials.json")
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p + ".tmp", "w") as f:
        json.dump(MATERIALS, f, indent=1)
    os.replace(p + ".tmp", p)


# ---------------------------------------------------------------- styles

# The track hall of Cabot: glass from the brick base to the eaves, in rust-brown frames under a wide roof edge.
HALL = dict(zones=(), wall="bld_frame_brown", frame="bld_frame_brown", glass="glass_tinted", shut="bld_glass_teal", spandrel="bld_front_teal", pane=(1.35, 1.35), bands=(), coping=("bld_rust", 0.30, 0.55),
            plinth=("brick_grey_glazed", 2.62, 0.02), cap=0.09)

LABS = dict(wall="bld_panel_charcoal", glass="glass_tinted", shut="bld_glass_dark", plinth=("concrete_board", 0.80, 0.03))      # south corner of ISEC's lab wing
ISEC_POD = (116.0, 152.0, 35.0)                                       # middle of the round office part and a radius that takes in its walls

# The arcade of Speare Hall: distance of its arches, where they begin on the wall towards the field and on the one towards Speare Place, and where that wall begins.
ARCH, SPEARE_YARD, SPEARE_PLACE, SPEARE_FRONT = 2.63, 2.35, 1.23, 17.9
ARCADE = dict(frame="window_frame_bronze", glass="bld_glass_bronze", shut="bld_glass_umber", spandrel="bld_panel_oxblood", basement=False, portal=None, lamps=None, sill=None, depth=0.12, cols=1, rows=1, blinds=0.0,
              plinth=None)

# The glass blade of West Village H: walls of the thin front slab, (x, z, radius) of their middles.
BLADE_WALLS = ((-308.1, 20.9, 3.0), (-292.7, 15.3, 1.2), (-321.3, 30.6, 1.2), (-293.2, 18.3, 1.2), (-319.1, 32.1, 1.0))
BLADE = dict(wall="bld_front_sky", spandrel="bld_front_sky", glass="glass_tinted", shut="bld_glass_sky", closed=("bld_glass_sky", "bld_glass_sky", "bld_glass_sky2", "bld_glass_sky", "bld_glass_sky3", "bld_glass_sky2"),
             louver=None, cols=1, rows=1, fw=0.035, depth=0.05, cap=0.03, seams=None, bandsall=("bld_frame_silver", 0.17, 0.055), coping=("bld_frame_silver", 0.10, 0.03), blinds=0.2)

BASE = dict(
    wall="brick_red",            # skin of the storeys
    zones=(),                    # [(height, material)]: material up to that height. Heights: ("grade", m) or ("level", n, m)
    plinth=("granite_grey", 0.35, 0.03),
    reveal=None,                 # material of the window reveals, None: the wall itself
    frame="window_frame_dark", fw=0.055, bar=0.035, proud=0.045,
    depth=0.16,                  # glass behind the wall face
    lap=0.0,                     # how far the linings of the windows stand out in the room: measured rooms do not keep to the thickness of the wall to the millimetre
    past=0.12,                   # how far the solid part of a wall goes on into a corner that juts into the rooms; None: until the corner is full
    cols=None, rows=None, pane=(0.95, 1.15),        # fixed numbers of panes, or the target size of one. rows can also be the heights of the bars as shares: (0.3,)
    sash=False,                  # sliding sash with a meeting rail
    louver=None,                 # (share of the width, material) of an air grille beside the glass, on its left as seen from outside; with a third
                                 # element "l" or "r" on that side, and a post stands between the two
    flap=None,                   # (leaf, handle): what one sees of the air grille from inside is a flap of these materials, not a plain grey panel
    hopper=None,                 # (share of the height, share): two small lights below one large pane, and a solid panel in the head
    round_door=False,            # the glass over the doors ends in a round arch
    cap=0.05,                    # how far curtain wall mullions stand in front of the glass
    glass="glass_clear", shut="bld_glass_room", closed=("glass_opaque", "bld_glass_dark", "bld_glass_dark", "bld_glass_lit", "bld_blind"),
    blinds=0.0,                  # share of panes with something pale behind them
    spandrel="metal_panel_dark",
    sill=("limestone", 0.09, 0.05),                 # material, height, projection
    lintel=None, arch=0.0,
    bands=(),                    # [(height, thickness, projection, material)]
    cornice=(),                  # [(below the top, thickness, projection, material)]
    coping=("limestone", 0.10, 0.04), parapet_in=None, pt=0.30,
    roof="roof_membrane", roof2=None,
    kit=1.0,                     # density of rooftop equipment
    penthouse=None,              # (height, material, share of the roof)
    steps="granite_grey", cheek=None, rail="metal_black",
    portal=None,                 # (material, width, projection) of a frame round the doors
    canopy=None,                 # (kind, depth, height over the doors, material)
    lamps=None, door=None,
    ceiling="stucco_cream",
    groups=None,                 # {group of an opening: changes}: windows of one group that look different from the others on the same wall. Where this is
                                 # set, even to {}, the air grilles also show in the version for 115 to 400 m
    through=False,               # strips and glass walls go on over the joint between two bands of storeys
)

STYLES = {
    # Shepley Bulfinch, 1938 to 1965: pale glazed brick, tall window strips between brick piers.
    "krentzman": dict(
        wall="brick_grey_glazed", plinth=("limestone", 0.5, 0.03), frame="bld_frame_grey", fw=0.07, bar=0.05, cols=2, rows=4, depth=0.26, blinds=0.16,
        spandrel="bld_panel_cream", sill=("limestone", 0.134, 0.05), coping=("metal_panel_dark", 0.10, 0.10), basement=True,
        cheek="limestone", lamps="lantern", portal=("limestone", 0.42, 0.10), kit=1.4, roof="roof_membrane"),
    "brick": dict(wall="brick_red", frame="window_frame_dark", sash=True, sill=("limestone", 0.134, 0.05), lintel=("limestone", 0.20, 0.015),
                  bands=((("level", 2, -0.15), 0.2, 0.03, "limestone"),), canopy=("slab", 1.3, 0.4, "metal_panel_dark")),
    "house": dict(wall="brick_red", frame="window_frame_white", sash=True, cols=1, rows=2, sill=("granite_grey", 0.10, 0.05), kit=0.3,
                  lintel=("granite_grey", 0.18, 0.02), cornice=((0.55, 0.35, 0.10, "stucco_cream"), (0.20, 0.20, 0.28, "stucco_cream")), portal=("stucco_cream", 0.18, 0.12)),
    "cabot": dict(edges=(({"az": (55, 65), "near": (-86, -80, 15)}, HALL), ({"az": (325, 335), "near": (-121, -84, 24)}, HALL), ({"az": (235, 245), "near": (-133, -46, 9)}, HALL)), wall="concrete_panel", zones=((("level", 2, -0.6), "brick_grey_glazed"),), frame="window_frame_dark", depth=0.12, spandrel="bld_panel_charcoal",
                  sill=None, shut="bld_glass_room", bands=((("level", 2, -0.6), 0.25, 0.10, "concrete_smooth"),), coping=("metal_panel_silver", 0.12, 0.04),
                  canopy=("slab", 2.2, 0.35, "concrete_smooth"), kit=0.8, plinth=("concrete_smooth", 0.4, 0.03)),
    "forsyth": dict(wall="limestone", frame="bld_frame_bronze", cols=3, rows=2, fw=0.09, bar=0.11, depth=0.28, plinth=("bld_base_brown", 0.5, 0.05), spandrel="metal_panel_bronze", sill=("limestone", 0.15, 0.05), basement=True,
                    piers=("limestone", 0.75, 0.14), bands=((("level", 2, -0.45), 0.3, 0.06, "limestone"),),
                    cornice=((1.30, 0.12, 0.10, "limestone"), (1.12, 0.10, 0.17, "limestone"), (1.02, 0.20, 0.26, "limestone")), coping=("limestone", 0.16, 0.05), portal=("limestone", 0.5, 0.16), kit=1.0),
    "snell": dict(wall="concrete_aggregate", bands=tuple((("level", n, h), 0.40, 0.025, "concrete_smooth") for n, h in ((2, 0.06), (3, 0.06), (4, 0.06), (4, -0.62), (5, -0.30))), frame="window_frame_dark", fw=0.05, depth=0.30, cap=0.04, pane=(1.6, 2.4), sill=("concrete_smooth", 0.10, 0.02), coping=("concrete_smooth", 0.16, 0.03),
                  plinth=("concrete_smooth", 0.3, 0.02), joints=("concrete_smooth", 0.05, -0.01), kit=0.5, steps="bld_granite_pink", cheek="concrete_smooth", rail="metal_grey", pt=0.35),
    "brutal": dict(wall="concrete_smooth", frame="window_frame_dark", depth=0.28, pane=(1.5, 2.2), sill=None, coping=("concrete_smooth", 0.10, 0.03),
                   plinth=("concrete_smooth", 0.3, 0.02), canopy=("slab", 1.6, 0.4, "concrete_smooth"), steps="concrete_smooth", cheek="concrete_smooth", rail="metal_grey", kit=1.4),
    "egan": dict(wall="concrete_panel", frame="window_frame_dark", depth=0.18, pane=(1.7, 2.2), sill=None, glass="glass_tinted", shut="bld_glass_blue",
                 coping=("bld_panel_white", 0.14, 0.05), plinth=("concrete_smooth", 0.3, 0.02), kit=0.8, steps="concrete_smooth", rail="metal_grey"),
    "cullinane": dict(wall="brick_dark", frame="bld_frame_grey", arch=0.24, cols=2, rows=3, depth=0.18, sill=("limestone", 0.134, 0.05), coping=("metal_panel_dark", 0.10, 0.06),
                      cornice=((0.55, 0.16, 0.08, "brick_dark"), (0.32, 0.16, 0.15, "brick_dark")), plinth=("concrete_smooth", 0.5, 0.03), canopy=("slab", 1.2, 0.4, "metal_panel_dark"), kit=0.5),
    "squash": dict(wall="metal_panel_silver", frame="window_frame_dark", depth=0.12, cap=0.06, pane=(1.8, 1.9), sill=None, glass="glass_tinted", shut="bld_glass_teal", spandrel="bld_panel_slate",
                   coping=("bld_panel_slate", 0.22, 0.05), plinth=("concrete_smooth", 0.3, 0.02), kit=0.9, bands=((("level", 2, -0.02), 0.45, 0.04, "bld_panel_slate"),)),
    "cargill": dict(wall="concrete_smooth", frame="window_frame_dark", sill=None, plinth=None, kit=0.3, coping=("granite_dark", 0.10, 0.05),
                    zones=((("grade", 3.2), "bld_slate_purple"),)),
    "dockser": dict(wall="brick_grey_glazed", frame="window_frame_dark", cols=1, rows=3, depth=0.22, spandrel="metal_panel_dark", sill=("limestone", 0.134, 0.04),
                    coping=("metal_panel_dark", 0.12, 0.06), plinth=("granite_grey", 0.5, 0.04), canopy=("slab", 2.4, 0.4, "metal_panel_dark"),
                    penthouse=(3.2, "bld_louver", 0.35), rail="chrome"),
    "mill": dict(wall="brick_red", frame="bld_frame_brown", hopper=(0.27, 0.25), fw=0.07, bar=0.06, depth=0.20, arch=0.17, sill=("limestone", 0.201, 0.05),
                 bands=((("level", 2, -0.25), 0.134, 0.035, "brick_red"),), cornice=((0.85, 0.20, 0.10, "brick_red"), (0.60, 0.16, 0.18, "brick_red")),
                 coping=("granite_grey", 0.14, 0.06), plinth=("granite_grey", 0.8, 0.05), portal=("limestone", 0.35, 0.10), kit=0.9, roof="roof_membrane"),
    "shillman": dict(wall="brick_red", frame="window_frame_white", fw=0.05, depth=0.14, pane=(0.9, 1.1), spandrel="bld_panel_white", glass="glass_tinted", shut="bld_glass_teal",
                     edges=(({"curved": True}, dict(wall="bld_curb_cream", plinth=None, coping=("bld_curb_cream", 0.24, 0.08), sill=None, lintel=None, bands=((("level", 2, -0.01), 0.10, 0.06, "bld_curb_cream"),))),),
                     sill=("limestone", 0.134, 0.04), lintel=("limestone", 0.20, 0.02), bands=((("level", 2, -0.304), 0.3, 0.05, "limestone"), (("level", 4, -0.304), 0.3, 0.05, "limestone")),
                     coping=("limestone", 0.2, 0.06), plinth=("limestone", 0.6, 0.04), kit=1.0),
    "ryder": dict(wall="brick_red", frame="window_frame_white", fw=0.06, pane=(0.82, 0.85), depth=0.20, spandrel="stucco_cream", sill=("limestone", 0.201, 0.06),
                  bands=((("level", 5, -0.354), 0.35, 0.06, "stucco_cream"),), coping=("limestone", 0.14, 0.06), plinth=("concrete_smooth", 0.7, 0.05),
                  canopy=("slab", 2.6, 0.5, "metal_panel_silver"), kit=1.3),
    "behrakis": dict(wall="bld_panel_silver", frame="bld_frame_silver", fw=0.05, depth=0.06, cap=0.04, pane=(1.2, 1.7), spandrel="bld_panel_white", glass="glass_tinted", shut="bld_glass_teal", blinds=0.30,
                     sill=None, coping=("bld_panel_silver", 0.35, 0.08), plinth=("granite_grey", 0.3, 0.02), penthouse=(5.6, "metal_panel_silver", 0.62, 2.8), kit=0.0,
                     bands=((("level", 2, -0.02), 0.62, 0.05, "bld_panel_white"),),
                     canopy=("slab", 2.0, 0.6, "bld_panel_silver")),
    # West Village: brick crescents with glass corners and glass towers.
    "wv": dict(wall="brick_striped", frame="bld_frame_silver", fw=0.06, cols=2, rows=1, depth=0.10, surround=("bld_frame_silver", 0.08, 0.03), sill=None,
               coping=("terracotta_panel", 0.25, 0.05), plinth=("granite_grey", 0.3, 0.03), top=("terracotta_panel", 1), canopy=("slab", 1.8, 0.5, "metal_panel_dark"), kit=0.9),
    "wve": dict(wall="brick_red", zones=((("level", 7, 0.0), "brick_red"), (("level", 20, 0.0), "metal_panel_silver")), frame="bld_frame_silver", cols=2, rows=1, depth=0.10,
                sill=("concrete_smooth", 0.10, 0.03), coping=("metal_panel_silver", 0.2, 0.05), plinth=("concrete_smooth", 0.4, 0.03), canopy=("slab", 1.6, 0.5, "metal_panel_dark"),
                bands=((("level", 2, -0.2), 0.25, 0.03, "concrete_smooth"),)),
    # Storeys 3 to 7 follow the floor plans (wvf_plan.py): windows with the grille on the side where the plan has it, and glass walls from floor to ceiling. The
    # string course at storey 3 and the narrow ledges are in heroes/west_village_f.py.
    "wvf": dict(wall="sandstone_buff", frame="bld_panel_grey", cols=1, rows=1, depth=0.12, louver=(0.32, "bld_louver"), flap=("metal_white", "metal_black"), sill=("bld_panel_grey", 0.20, 0.01),
                coping=("bld_curb_cream", 0.2, 0.05),
                plinth=("granite_grey", 0.4, 0.03), canopy=("slab", 2.4, 0.5, "bld_panel_grey"), penthouse=(3.0, "metal_panel_silver", 0.3), spandrel="bld_panel_slate", through=True,
                groups={"grille l": dict(louver=(0.32, "bld_louver", "l")), "grille r": dict(louver=(0.32, "bld_louver", "r")), "plain": dict(louver=None), "roof": dict(louver=None, sill=None),
                        "curtain": dict(louver=None, sill=None, cols=None, rows=(0.29,), pane=(1.35, 9.0), fw=0.05, bar=0.045, proud=0.06)}, lap=0.005, past=None,
                edges=(({"band": 0}, dict(groups={}, through=False, spandrel="metal_panel_dark")),)),
    "wvg": dict(wall="brick_striped", frame="bld_frame_silver", cols=2, rows=1, depth=0.10, sill=None, surround=("bld_frame_silver", 0.07, 0.02), coping=("terracotta_panel", 0.22, 0.05),
                plinth=("concrete_smooth", 0.4, 0.03), canopy=("slab", 1.8, 0.5, "metal_panel_dark"), kit=1.0),
    "wvh": dict(edges=tuple(({"near": q}, BLADE) for q in BLADE_WALLS), wall="bld_panel_silver", frame="bld_frame_silver", fw=0.05, depth=0.08, cap=0.06, cols=1, rows=1, louver=(0.38, "bld_louver"), sill=None,
                spandrel="bld_panel_silver", shut="bld_glass_teal", coping=("bld_panel_silver", 0.15, 0.03), plinth=("granite_grey", 0.4, 0.03), canopy=("slab", 2.2, 0.6, "bld_panel_silver"), kit=0.6, seams=(None, 1)),
    "willis": dict(wall="concrete_smooth", frame="window_frame_dark", cols=2, rows=2, depth=0.16, sill=("concrete_smooth", 0.12, 0.04), coping=("concrete_smooth", 0.12, 0.04),
                   plinth=("concrete_smooth", 0.4, 0.02), bandsall=("concrete_smooth", 0.35, 0.03), canopy=("slab", 1.8, 0.5, "concrete_smooth")),
    "marino": dict(wall="concrete_panel", frame="bld_frame_bronze", depth=0.12, cap=0.08, pane=(1.8, 1.6), spandrel="bld_glass_teal", glass="glass_tinted", shut="bld_glass_teal", sill=None,
                   coping=("bld_panel_white", 0.3, 0.12), plinth=("granite_dark", 0.6, 0.04), kit=1.0, canopy=("awning", 1.4, 0.35, "bld_awning_red")),
    "eastvillage": dict(wall="bld_panel_silver", frame="bld_frame_silver", cols=2, rows=1, depth=0.08, sill=None, spandrel="bld_panel_charcoal", coping=("bld_panel_white", 0.3, 0.06),
                        plinth=("granite_dark", 0.4, 0.03), canopy=("slab", 2.4, 0.6, "metal_panel_dark"), kit=0.8, shut="bld_glass_room"),
    "garage": dict(wall="concrete_smooth", leaf="bld_panel_charcoal", frame=None, depth=0.30, sill=None, coping=("concrete_smooth", 0.10, 0.02), plinth=("concrete_smooth", 0.3, 0.02), roof="asphalt_worn", kit=0.0,
                   closed=("bld_garage_dark",), shut="bld_garage_dark", open=True),
    "renaissance": dict(wall="brick_red", zones=((("level", 2, -0.1), "limestone"),), frame="window_frame_dark", cols=1, rows=2, depth=0.18, sill=("limestone", 0.268, 0.05),
                        lintel=("limestone", 0.2, 0.02), bands=((("level", 2, -0.1), 0.35, 0.08, "limestone"), (("level", 9, -0.2), 0.3, 0.06, "limestone")),
                        cornice=((0.35, 0.35, 0.15, "limestone"),), coping=("limestone", 0.12, 0.08), plinth=("granite_grey", 0.8, 0.05), canopy=("awning", 1.2, 0.3, "bld_awning_red")),
    "isec": dict(edges=(({"near": ISEC_POD, "band": 0}, dict(wall="bld_panel_charcoal", glass="glass_tinted", shut="bld_glass_sky2", coping=("bld_panel_white", 0.25, 0.02), plinth=("concrete_smooth", 0.35, 0.02))),
                        ({"near": (152.9, 170.6, 3.0)}, LABS), ({"near": (167.9, 170.7, 3.0)}, LABS)), wall="bld_panel_ash", zones=((("level", 2, -0.05), "concrete_board"),), frame="window_frame_dark", fw=0.05, depth=0.08, cap=0.05, pane=(1.7, 2.0), spandrel="bld_panel_charcoal",
                 sill=None, shut="bld_glass_room", coping=("bld_panel_white", 0.25, 0.05), plinth=("granite_dark", 0.35, 0.02), canopy=("slab", 2.4, 0.5, "bld_panel_grey"), kit=0.0),
    "exp": dict(wall="bld_panel_charcoal", frame="window_frame_dark", fw=0.05, depth=0.10, cap=0.05, pane=(1.6, 2.4), spandrel="bld_panel_charcoal", sill=None, glass="glass_tinted", shut="bld_glass_blue",
                coping=("bld_panel_charcoal", 0.25, 0.06), plinth=("granite_dark", 0.3, 0.02), canopy=("slab", 2.4, 0.6, "metal_panel_dark"), kit=0.6),
    "iv": dict(wall="bld_panel_grey", frame="window_frame_dark", cols=1, rows=1, depth=0.08, sill=None, louver=(0.3, "bld_panel_charcoal"), spandrel="bld_panel_charcoal",
               coping=("bld_panel_charcoal", 0.2, 0.05), plinth=("granite_dark", 0.4, 0.03), canopy=("slab", 2.4, 0.6, "metal_panel_dark"), kit=0.9),
    "closed": dict(wall="brick_red", frame="window_frame_dark", sash=True, cols=1, rows=2, sill=("limestone", 0.10, 0.05), lintel=("limestone", 0.18, 0.02), kit=0.6,
                   cornice=((0.5, 0.25, 0.12, "stucco_cream"), (0.25, 0.25, 0.28, "stucco_cream")), portal=("limestone", 0.3, 0.1)),
    "ruggles": dict(wall="concrete_panel"),
}

# Buildings that differ from their style: the closed ones and a few special cases.
OWN = {
    "snell_engineering_center": dict(edges=(({"near": (-24.9, 94.7, 1.2)}, dict(glass="glass_tinted", shut="bld_glass_dark", spandrel="bld_leaded", wall="metal_panel_dark", depth=0.12, portal=None, coping=("concrete_smooth", 0.10, 0.03))),
                                            ({"near": (-10.6, 69.0, 1.0)}, dict(wall="brick_grey_glazed", glass="glass_tinted", shut="bld_glass_dark", portal=None)))),
    "ell_hall": dict(coping=("metal_panel_dark", 0.14, 0.38), kit=0.0, portal=None, blinds=0.12, infill="bld_panel_slate", cheek_body="limestone"),
    "richards_hall": dict(frame="bld_frame_grey", cheek_body="limestone"),
    "dodge_hall": dict(frame="window_frame_bronze", blinds=0.3),
    "hayden_hall": dict(frame="window_frame_bronze"),
    "churchill_hall": dict(frame="window_frame_bronze", blinds=0.3),
    "blackman_auditorium": dict(basement=False, kit=0.8),
    "richards_hayden_link": dict(basement=False, wall="limestone", rows=2, spandrel="metal_panel_dark", portal=None, kit=0.0),
    "stetson_east": dict(frame="window_frame_dark", edges=(({"near": (-134.5, -255.3, 5), "band": 0}, dict(zones=((("level", 2, -0.30), "brick_grey_glazed"), (("level", 9, 0.0), "bld_front_dark")), frame="window_frame_dark", coping=("metal_panel_dark", 0.12, 0.10), glass="glass_clear", shut="bld_glass_dark", spandrel="bld_front_dark",
                                               portal=None, canopy=("slab", 2.4, 0.45, "metal_panel_dark"), cols=1, rows=2)),)),
    "stetson_west": dict(frame="window_frame_bronze", edges=(({"near": (-160.6, -210.3, 4), "band": 0}, dict(zones=((("level", 2, -0.30), "brick_grey_glazed"), (("level", 9, 0.0), "bld_front_dark")), frame="bld_copper", coping=("bld_copper", 0.95, 1.45), glass="glass_tinted", shut="bld_glass_dark", spandrel="bld_front_dark",
                                               portal=None, cols=1, rows=2)),)),
    "speare_hall": dict(frame="window_frame_bronze", spandrel="bld_panel_oxblood", rows=2, through=True, edges=(({"near": (-92.5, -180.8, 4.0)}, dict(ARCADE, canopy=("slab", 1.9, 0.42, "bld_panel_white"))),
                                                                                                             ({"near": (-103.1, -199.2, 3.0), "band": 0}, ARCADE))),
    "knowles_center": dict(frame="window_frame_dark", spandrel="metal_panel_dark", cols=1),
    "stearns_center": dict(frame="window_frame_bronze", spandrel="metal_panel_dark", cols=1, edges=(({"az": (140, 165)}, dict(portal=None)),)),
    "curry_student_center": dict(edges=(({"near": (47.5, -22.2, 2.5)}, dict(portal=("concrete_smooth", 0.62, 0.22))), ({"near": (46.15, 4.45, 2.5)}, dict(frame="window_frame_dark", cols=1, rows=1)), ({"near": (52.0, 2.0, 21.0), "level": 2}, dict(coping=("concrete_aggregate", 0.10, 0.02), frame="window_frame_dark", cols=1, rows=1)))),
    "dana_research_center": dict(wall="brick_grey_glazed", cols=1, rows=2, sill=("concrete_smooth", 0.134, 0.04), penthouse=(3.0, "bld_panel_red", 0.4)),
    "willis_hall": dict(edges=(({"near": (-245.0, 125.0, 17.0)}, dict(wall="brick_red", bandsall=None, bands=((("level", 5, -0.35), 0.35, 0.04, "concrete_smooth"),))),)),
    "kariotis_hall": dict(bands=((("level", 2, -0.35), 0.45, 0.05, "concrete_smooth"), (("level", 3, -0.35), 0.45, 0.05, "concrete_smooth"), (("level", 4, -0.5), 0.5, 0.05, "concrete_smooth")),
                          frame="stucco_cream", lintel=None, pane=(0.5, 0.5), sash=False),
    "lake_hall": dict(quoins=("limestone", ((-192.0, 63.2), (-195.7, 63.5), (-197.6, 66.6))), arch=0.2, cornice=((1.15, 0.30, 0.20, "limestone"), (0.50, 0.16, 0.05, "limestone")), bands=(), plinth=("granite_grey", 0.4, 0.05),
                      edges=(({"near": (-196.69, 65.05, 1.0)}, dict(portal=None, reveal="limestone", glass="bld_glass_dark", shut="bld_glass_dark", round_door=True)),)),
    "latinx_center": dict(wall="brick_red", frame="window_frame_dark", cornice=()),
    "columbus_garage": dict(wall="concrete_smooth"),
    "renaissance_garage": dict(wall="concrete_panel", zones=((("level", 2, 0.0), "brick_red"), (("level", 20, 0.0), "concrete_panel")), rails="bld_panel_red"),
    "gainsborough_garage": dict(kind="garage"),
    "columbus_place": dict(arch=0.0, frame="window_frame_dark", hopper=None, cols=2, rows=3, sash=True, fw=0.055, bar=0.035, sill=("granite_grey", 0.201, 0.05), bands=((("level", 2, -0.25), 0.28, 0.05, "granite_grey"),)),
    # closed buildings
    "davenport_commons_a": dict(wall="brick_red", sash=False, cornice=(), coping=("bld_panel_white", 0.25, 0.06), lintel=None, bands=((("level", 2, -0.2), 0.25, 0.03, "limestone"),)),
    "davenport_commons_b": dict(wall="brick_red", sash=False, cornice=(), coping=("bld_panel_white", 0.25, 0.06), lintel=None, bands=((("level", 2, -0.2), 0.25, 0.03, "limestone"),)),
    "780_columbus": dict(wall="brick_buff", rows=2, cols=2),
    "10_coventry": dict(wall="brick_red", cornice=(), lintel=None, sash=False),
    "lightview": dict(wall="bld_panel_white", cornice=(), lintel=None, sash=False, sill=None, frame="window_frame_dark", depth=0.08, coping=("bld_panel_white", 0.3, 0.05)),
    "rubenstein_hall": dict(wall="brick_buff"),
    "burstein_hall": dict(wall="brick_buff"),
    "huntington_shops": dict(wall="stucco_cream", sash=False, cols=2, rows=1, leaf="metal_panel_dark", lintel=None, portal=None, cornice=((0.3, 0.3, 0.15, "limestone"),), canopy=("awning", 1.1, 0.25, "bld_awning_red")),
    "fenway_center": dict(wall="brick_tan", arch=0.60, cols=2, rows=3, sash=False, frame="limestone", lintel=None, cornice=((0.32, 0.18, 0.10, "limestone"),), kit=0.0, plinth=("granite_grey", 0.7, 0.06),
                          leaf="wood_panel_walnut", portal=("limestone", 0.4, 0.14)),
    "melvin_hall": dict(wall="brick_buff"), "kerr_hall": dict(wall="brick_red"), "cushing_hall": dict(wall="brick_red"),
    "kennedy_hall": dict(wall="brick_red"), "smith_hall": dict(wall="brick_buff"),
    "140_the_fenway": dict(wall="concrete_smooth", frame="window_frame_dark", sash=False, cornice=(), lintel=None, sill=None, coping=("concrete_smooth", 0.12, 0.03), depth=0.35, pane=(1.0, 1.0), rows=2, cols=2),
    "ymca_hastings_hall": dict(wall="brick_red", bands=((("level", 2, -0.2), 0.3, 0.06, "limestone"),)),
    "power_plant": dict(wall="brick_red", arch=0.4, sash=False, pane=(0.6, 0.6), cornice=()),
}

MATERIALS.update({
    "bld_garage_dark": paint("#121314", 0.9, tag="concrete"),
    # Stand-ins until (or unless) the texture library provides them.
    **{f"bld_mural_{c}": paint("#" + c, 0.8, tag="brick") for c in "f2c14e f78154 5fad56 4d9078 b4436c 2b4570 efe6d5".split()},
})


def style_of(plan):
    kind = plan.style.get("kind", "closed")
    s = dict(BASE)
    s.update(STYLES.get(kind, {}))
    if "wall" in plan.style:
        s["wall"] = plan.style["wall"]
    own = OWN.get(plan.id, {})
    if "kind" in own:
        s.update(STYLES[own["kind"]])
    s.update(own)
    return s
