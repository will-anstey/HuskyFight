"""Materials that only the environment props use, and the colours that the contact sheets use for shared ones."""
import json
import os

S = dict(concrete=0, brick=1, metal=2, wood=3, glass=4, grass=5, dirt=6, carpet=7, tile=8, snow=9, fabric=10, foliage=11, water=12,
         asphalt=13, plastic=14)


def _srgb(h):
    c = [int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    return [round(x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4, 4) for x in c]


def _m(color, rough, metal=0.0, surface="plastic", emissive=None, flags=None):
    c = _srgb(color)
    d = dict(baseColor=c + [1.0], roughness=rough, metallic=metal, averageAlbedo=c, surface=S[surface], tileSize=1.0)
    if emissive:
        d["emissive"] = emissive
    if flags:
        d["flags"] = flags
    return d


def _lit(color, rough, surface="plastic"):
    """For the inside of a vehicle: its vertex colours hold the light of the lamps, `emissive` is the light at 1 (props_lib.LAMP_FULL)."""
    return _m(color, rough, surface=surface, emissive=[2.5, 2.42, 2.28], flags=["lamplit"])


# Lawn chair colours follow photographs of the chairs on Centennial Common.
MATERIALS = {
    "prop_paint_orange": _m("#D9731A", 0.5, surface="wood"),
    "prop_paint_lime": _m("#8DB52B", 0.5, surface="wood"),
    "prop_paint_sky": _m("#3FA3CC", 0.5, surface="wood"),
    "prop_paint_crimson": _m("#8E1420", 0.5, surface="wood"),
    "prop_paint_cream": _m("#E6DFB8", 0.5, surface="wood"),
    "prop_paint_yellow": _m("#E3B112", 0.45, surface="metal"),
    "prop_paint_green": _m("#1E5B3A", 0.45, surface="metal"),
    "prop_paint_blue": _m("#1F4E8C", 0.4, surface="metal"),
    "prop_sign_red": _m("#B5121B", 0.4, surface="metal"),
    "prop_sign_green": _m("#0B5D3B", 0.4, surface="metal"),
    "prop_sign_white": _m("#E9EBEC", 0.4, surface="metal"),
    "prop_orange_plastic": _m("#E8541A", 0.5),
    "prop_reflective": _m("#DDE1E4", 0.22),
    "prop_porcelain": _m("#EEF0EF", 0.12, surface="tile"),
    "prop_epoxy_black": _m("#17181A", 0.28, surface="tile"),
    "prop_laminate_white": _m("#DCDDDA", 0.38, surface="wood"),
    "prop_laminate_grey": _m("#8B8F93", 0.42, surface="wood"),
    "prop_bronze": _m("#6A4D33", 0.44, 0.9, surface="metal"),
    "prop_bronze_dark": _m("#33241A", 0.5, 1.0, surface="metal"),
    "prop_fabric_rust": _m("#A8482A", 0.92, surface="fabric"),
    "prop_fabric_gold": _m("#D09A22", 0.92, surface="fabric"),
    "prop_fabric_teal": _m("#2F6C80", 0.92, surface="fabric"),
    "prop_vinyl_red": _m("#A31621", 0.5, surface="fabric"),
    "prop_mattress": _m("#3E5470", 0.75, surface="fabric"),
    "prop_banner_red": _m("#A9122A", 0.8, surface="fabric", flags=["twoSided"]),
    "prop_banner_black": _m("#1C1D20", 0.8, surface="fabric", flags=["twoSided"]),
    "prop_net": _m("#E4E6E8", 0.9, surface="fabric", flags=["twoSided"]),
    "prop_net_dark": _m("#24272B", 0.9, surface="fabric", flags=["twoSided"]),
    "prop_tarp": _m("#3C6E9C", 0.7, surface="fabric", flags=["twoSided"]),
    "prop_piano_black": _m("#0B0B0D", 0.08, surface="wood"),
    "prop_ivory": _m("#ECE7DA", 0.3),
    "prop_wood_court": _m("#B98A56", 0.35, surface="wood"),
    "prop_food_bread": _m("#B8783A", 0.7),
    "prop_food_sauce": _m("#A32E17", 0.45),
    "prop_food_cheese": _m("#E9C263", 0.5),
    "prop_food_green": _m("#55862B", 0.6, surface="foliage"),
    "prop_food_rice": _m("#EFE6CA", 0.7),
    "prop_food_brown": _m("#5B331A", 0.5),
    "prop_food_beet": _m("#5E1836", 0.4),
    "prop_food_carrot": _m("#DB7A1F", 0.5),
    "prop_screen_crimson": _m("#C1121F", 0.15, surface="glass", emissive=[0.95, 0.03, 0.05]),
    "prop_screen_pink": _m("#F2788F", 0.15, surface="glass", emissive=[1.45, 0.36, 0.50]),
    "prop_screen_cream": _m("#FFF3E2", 0.15, surface="glass", emissive=[1.5, 1.38, 1.18]),
    "prop_ember": _m("#FF8A2A", 0.8, emissive=[5.0, 1.75, 0.34]),
    "prop_tile_red": dict(_m("#A01C22", 0.25, surface="tile"), albedo="tile_white_albedo", normal="tile_white_normal", orm="tile_white_orm", tileSize=0.6096, flags=["metricUV"]),
    "prop_soil": _m("#3A2A1E", 1.0, surface="dirt"),
    "prop_leaf_indoor": _m("#3E6B2C", 0.55, surface="foliage", flags=["twoSided"]),
    "prop_leaf_dark": _m("#27481F", 0.5, surface="foliage", flags=["twoSided"]),
    # What is in glass or on it, and goes with it when it breaks: see campus/prop_panes.py.
    "prop_liquid_blue": _m("#2B7FC4", 0.08, surface="glass"),
    "prop_liquid_amber": _m("#C4761C", 0.08, surface="glass"),
    "prop_liquid_red": _m("#A8171F", 0.08, surface="glass"),
    "prop_liquid_green": _m("#1F4F2C", 0.08, surface="glass"),
    "prop_liquid_pale": _m("#B4C6BF", 0.08, surface="glass"),
    "prop_liquid_cap": _m("#E2E3E0", 0.42, surface="glass"),
    "prop_liquid_oats": _m("#B8783A", 0.7, surface="glass"),
    "prop_liquid_loops": _m("#D9731A", 0.5, surface="glass"),
    "prop_liquid_cocoa": _m("#5B331A", 0.5, surface="glass"),
    "prop_liquid_corn": _m("#E9C263", 0.5, surface="glass"),
    "prop_liquid_lid": _m("#1C1D1F", 0.46, surface="glass"),
    "prop_line_glass": _m("#E4E3DF", 0.6, surface="glass"),          # painted on the glass of a backboard
    # Emission is on the scale of docs/ARCHITECTURE.md section 7, where white paper indoors is 1.
    "prop_led_green": _m("#19C25A", 0.4, emissive=[0.2, 4.0, 0.9]),
    "prop_led_amber": _m("#F0A21A", 0.4, emissive=[4.0, 1.9, 0.2]),
    "prop_headlight": _m("#F2F4F5", 0.12, surface="glass", emissive=[1.2, 1.2, 1.1]),
    "prop_taillight": _m("#8E0A10", 0.18, surface="glass", emissive=[0.4, 0.012, 0.016]),
    "prop_lens_red_on": _m("#94261F", 0.2, surface="glass", emissive=[4.0, 0.18, 0.12]),
    "prop_lens_amber_on": _m("#F0A21A", 0.2, surface="glass", emissive=[4.0, 1.9, 0.2]),
    "prop_lens_green_on": _m("#19C25A", 0.2, surface="glass", emissive=[0.2, 4.0, 0.9]),
    "prop_lens_red": _m("#4A0A0C", 0.2, surface="glass"),
    "prop_lens_amber": _m("#5A3A08", 0.2, surface="glass"),
    "prop_lens_green": _m("#0A3A2A", 0.2, surface="glass"),
    "prop_map_ground": _m("#E8E2D2", 0.45),
    "prop_map_street": _m("#F8F7F2", 0.45),
    "prop_map_lawn": _m("#A9C48A", 0.45),
    "prop_map_building": _m("#A8604C", 0.45),
    "prop_twig_red": _m("#7E1B1E", 0.6, surface="wood"),
    "prop_wire": _m("#A3A8AB", 0.5, 0.85, surface="metal", flags=["twoSided"]),
    "prop_glass_dark": _m("#0A0D10", 0.06, surface="glass"),
    "prop_tire": _m("#17181A", 0.9, surface="plastic"),
    "prop_steel_rust": _m("#6A4632", 0.85, 0.5, surface="metal"),
    # Trains. What lies inside is lit by the car's own lamps, see Prop.lamp.
    "glass_train": dict(_m("#C9D3CF", 0.03, surface="glass", flags=["glass"]), baseColor=[0.55, 0.62, 0.60, 0.05]),
    "train_window_far": _m("#1A1D20", 0.08, surface="glass", emissive=[0.15, 0.147, 0.134]),
    "train_in_wall": _lit("#D6D8D5", 0.42),
    "train_in_floor": _lit("#4A4C50", 0.75),
    "train_in_dark": _lit("#1C1D1F", 0.7),
    "train_in_seat": _lit("#2F4A63", 0.6),
    "train_in_seat_rust": _lit("#B4531C", 0.6),
    "train_in_seat_grey": _lit("#8A8E92", 0.5),
    "train_in_yellow": _lit("#E3B112", 0.4, "metal"),
}
LAMPLIT = {k for k, v in MATERIALS.items() if "lamplit" in v.get("flags", ())}


def write(path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(MATERIALS, f, indent=1)
    os.replace(tmp, path)


# name: (sRGB colour, roughness, metallic, emission strength). Only for previews.
PREVIEW = {
    "wood_oak": ("#B98B5A", 0.5, 0, 0), "wood_dark": ("#4A2F1E", 0.45, 0, 0), "wood_ply": ("#CDA873", 0.45, 0, 0),
    "wood_panel_oak": ("#B08452", 0.5, 0, 0), "wood_panel_walnut": ("#5B3B26", 0.5, 0, 0),
    "metal_brushed": ("#A9ADB0", 0.35, 1, 0), "metal_black": ("#1B1C1E", 0.45, 0.4, 0), "metal_white": ("#E2E3E2", 0.45, 0, 0),
    "metal_red": ("#A51622", 0.4, 0, 0), "metal_grey": ("#7C8084", 0.45, 0.3, 0), "metal_galvanized": ("#9BA0A3", 0.5, 0.9, 0),
    "chrome": ("#DADDE0", 0.08, 1, 0), "brass": ("#C39A4B", 0.25, 1, 0), "plastic_black": ("#1D1E20", 0.5, 0, 0),
    "plastic_white": ("#E6E6E3", 0.45, 0, 0), "plastic_red": ("#B01A24", 0.42, 0, 0), "plastic_blue": ("#1F5FA8", 0.42, 0, 0),
    "plastic_grey": ("#8A8D90", 0.5, 0, 0), "rubber_black": ("#1A1A1B", 0.9, 0, 0), "fabric_grey": ("#6C7075", 0.95, 0, 0),
    "fabric_red": ("#A3202C", 0.95, 0, 0), "fabric_navy": ("#27364F", 0.95, 0, 0), "fabric_tan": ("#B59F7E", 0.95, 0, 0),
    "leather_black": ("#1C1B1B", 0.45, 0, 0), "leather_brown": ("#5B3622", 0.45, 0, 0), "paper_white": ("#EFEDE6", 0.8, 0, 0),
    "cardboard": ("#B38A5C", 0.9, 0, 0), "book_spines": ("#7A4A3A", 0.7, 0, 0), "whiteboard": ("#F2F4F4", 0.15, 0, 0),
    "screen_on": ("#4FA3E0", 0.2, 0, 1.2), "screen_storm": ("#4FA3E0", 0.2, 0, 1.2), "screen_off": ("#0B0C0F", 0.08, 0, 0), "mirror": ("#E8ECEE", 0.02, 1, 0),
    "water": ("#2B4B55", 0.05, 0, 0), "snow": ("#F2F5F8", 0.8, 0, 0), "prop_posters": ("#D8C9A8", 0.7, 0, 0), "prop_posters_b": ("#C9D2D8", 0.7, 0, 0), "tile_subway": ("#ECEAE4", 0.2, 0, 0), "ice_frost": ("#DCE8EE", 0.5, 0, 0),
    "light_panel": ("#FFFFFF", 0.5, 0, 3.0), "light_warm": ("#FFD9A0", 0.5, 0, 3.0), "sign_exit": ("#FF3020", 0.5, 0, 1.5),
    "led_blue": ("#2F7BFF", 0.4, 0, 4.0), "led_red": ("#FF2A1C", 0.4, 0, 3.0),
    "bark_grey": ("#7D766C", 0.95, 0, 0), "bark_brown": ("#5C4838", 0.95, 0, 0), "leaves_locust": ("#8FA23C", 0.7, 0, 0),
    "leaves_oak": ("#5E7A2E", 0.7, 0, 0), "leaves_maple": ("#6B8A34", 0.7, 0, 0), "leaves_elm": ("#5F8033", 0.7, 0, 0),
    "leaves_hedge": ("#3F6328", 0.7, 0, 0), "needles_pine": ("#2F4F33", 0.8, 0, 0), "ivy": ("#3E6B2C", 0.7, 0, 0),
    "car_red": ("#9E1420", 0.22, 0, 0), "car_black": ("#121316", 0.2, 0, 0), "car_white": ("#E8E9E8", 0.25, 0, 0),
    "car_silver": ("#A6AAAE", 0.25, 0.6, 0), "car_blue": ("#1C3F73", 0.22, 0, 0), "car_glass": ("#10161A", 0.05, 0, 0),
    "train_orange": ("#E0761A", 0.35, 0, 0), "train_green": ("#1C7A4A", 0.35, 0, 0), "train_purple": ("#7B2A7E", 0.35, 0, 0),
    "brick_red": ("#8E4A3A", 0.9, 0, 0), "granite_grey": ("#A3A29E", 0.6, 0, 0), "granite_dark": ("#3C3D40", 0.3, 0, 0),
    "limestone": ("#CFC6B2", 0.8, 0, 0), "concrete_smooth": ("#B4B1AA", 0.8, 0, 0), "concrete_panel": ("#A9A69F", 0.8, 0, 0),
    "concrete_sidewalk": ("#A8A59E", 0.85, 0, 0), "marble_light": ("#E3E1DC", 0.2, 0, 0), "drywall_white": ("#ECEBE7", 0.9, 0, 0),
    "glass_clear": ("#BFD6DC", 0.03, 0, 0), "glass_tinted": ("#35454A", 0.05, 0, 0), "glass_frosted": ("#D5E0E2", 0.6, 0, 0),
    "glass_opaque": ("#26323A", 0.08, 0, 0), "mulch": ("#4A3224", 1, 0, 0), "dirt": ("#5A4634", 1, 0, 0), "grass_lawn": ("#4F7A35", 0.95, 0, 0),
    "rubber_floor": ("#2A2B2D", 0.9, 0, 0), "acoustic_tile": ("#E4E3DE", 0.95, 0, 0), "ice_blue": ("#8CC8E8", 0.1, 0, 0),
    "wood_floor_maple": ("#C89B66", 0.4, 0, 0), "asphalt": ("#3A3B3D", 0.95, 0, 0), "turf_field": ("#3E7A3A", 0.95, 0, 0),
    "brick_dark": ("#4A322C", 0.9, 0, 0), "metal_panel_dark": ("#34373B", 0.4, 0.6, 0),
    "tile_white": ("#E9EAE8", 0.25, 0, 0), "concrete_polished": ("#A5A39E", 0.3, 0, 0),
}
