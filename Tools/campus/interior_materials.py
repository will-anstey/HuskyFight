"""Extra colours for the interiors, made from the shared material library by changing the tint.

    Tools/.venv/bin/python Tools/campus/interior_materials.py        writes Assets/props/materials_interior/materials.json
"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LIB = os.path.join(ROOT, "Assets/materials/materials.json")
OUT = os.path.join(ROOT, "Assets/props/materials_interior/materials.json")

# name -> (library material, colour)
TINTS = {
    "carpet": ("carpet_grey", dict(orange="#C8622A", teal="#2F7F84", mustard="#C09A3A", navy="#26364F", burgundy="#6A2434", charcoal="#3A3C40", sand="#A79B86", green="#5B7A4A", sky="#6E93B0", purple="#5A4A78", plum="#553059", lilac="#8E7499", taupe="#877E74")),
    "wall": ("drywall_white", dict(orange="#DE6B2C", teal="#1F8A8C", navy="#1E2F4C", mustard="#D9A62E", green="#5E8F4E", pink="#E2568A", charcoal="#3B3D42", purple="#5B4685", lime="#B4CF1E", sky="#7FB2D6",
                                   coral="#E5745C", slate="#6B7580", cream="#E9DFC8", red="#C4202F", blue="#1B3FBF", petrol="#0F5E6B", mint="#A9D3C0", ice="#B4CEDF", plum="#6B3A6E", lilac="#B9A2C4")),
    "fabric": ("fabric_grey", dict(orange="#D8702F", teal="#2D8C8E", mustard="#D2A034", burgundy="#7A2338", green="#5F8A50", white="#D8D6D0", charcoal="#3C3E44", blue="#2F5C9E", pink="#D9628F", plum="#6B3A6E", lilac="#A98BB5")),
    "floor": ("concrete_polished", dict(blue="#2C5AA0", green="#3F7F4F", red="#A62A2E", yellow="#D8B23A", grey="#7A7E84")),
}
SINGLE = {
    "int_slate_tile": ("terrazzo_dark", "#4A4D52"), "int_stone_gold": ("marble_light", "#D9B77A"), "int_marble_black": ("marble_light", "#1C1C1F"),
    "int_granite_black": ("granite_dark", "#2B2C30"), "int_wood_cherry": ("wood_oak", "#9A4A2C"), "int_wood_white": ("wood_oak", "#E4DCCB"), "int_terrazzo_warm": ("terrazzo_light", "#D8CBB6"),
    "int_tile_red": ("tile_subway", "#B3222D"), "int_tile_long": ("plastic_red", "#B8202A"), "int_tile_teal": ("tile_subway", "#2A8587"), "int_tile_yellow": ("tile_subway", "#E0B53C"), "int_tile_black": ("tile_subway", "#26272A"),
    "int_felt_white": ("fabric_grey", "#E6E4DE"), "int_metal_orange": ("metal_white", "#E0682A"), "int_metal_yellow": ("metal_white", "#E4B32C"), "int_metal_teal": ("metal_white", "#1F8A8C"),
    "int_floor_blue": ("resin_floor", "#2C5AA0"),
    "int_concrete_tan": ("concrete_polished", "#B59C7C"), "int_concrete_white": ("concrete_board", "#D9D6CF"), "int_glass_floor": ("tile_white", "#BFDCC6"),
    "int_wood_birch": ("wood_ply", "#DEC59A"), "int_wood_amber": ("wood_ply", "#D9983A"), "int_tile_cream": ("tile_white", "#E8DDC6"), "int_tile_slate": ("tile_white", "#4A484C"),
    "int_stone_brown": ("sandstone_buff", "#7E6A54"),
    "int_water_pool": ("water", "#2C98AA"),
}
# materials that glow: colour and strength (1 = as bright as white paper in daylight)
GLOW = {
    "int_glow_white": ("#FFF8EC", 5.0), "int_glow_green": ("#C6F2CE", 1.1), "int_glow_purple": ("#7A3CFF", 4.0), "int_glow_red": ("#FF2436", 2.6), "int_glow_pink": ("#FF7AA8", 2.2),
    "int_glow_amber": ("#FFB45A", 4.0),
}
LED_TEXT = {"int_text_led_red": ("#FF2436", 3.0)}        # lettering that glows, for Builder.sign: any material but int_text_* would give solid blocks
SKYLIGHT = ("#D9E6F5", 0.62)       # milky glass in a roof: its colour and the share of the daylight that comes through


def linear(h):
    v = [int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    return [round(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4, 4) for c in v]


def tint(lib, src, colour):
    """Copy of a library material whose mean colour becomes `colour`."""
    d = json.loads(json.dumps(lib[src]))
    base, avg = d.get("baseColor", [1, 1, 1, 1]), d.get("averageAlbedo", [0.5] * 3)
    want = linear(colour)
    tex = [a / max(b, 1e-3) for a, b in zip(avg, base)] if d.get("albedo") else [1.0] * 3
    d["baseColor"] = [round(min(w / max(t, 0.05), 1.6), 4) for w, t in zip(want, tex)] + [1.0]
    d["averageAlbedo"] = [round(b * t, 4) for b, t in zip(d["baseColor"], tex)]
    return d


# props that only change a material: new name -> (prop, material, new material)
PROPS = {"chair_cafe_amber": ("chair_cafe", "plastic_red", "int_wood_amber")}


def variants():
    """Copies of small props in a colour that only the interiors need."""
    import sys
    sys.path.insert(0, os.path.join(ROOT, "Tools"))
    for n, (src, a, b) in PROPS.items():
        import hfa
        r = hfa.read(os.path.join(ROOT, f"Assets/props/{src}.hfa"))
        kind, meta, arrays = r if len(r) == 3 else ("mesh", *r)
        meta = json.loads(json.dumps(meta).replace(f'"{a}"', f'"{b}"').replace(f'"{src}"', f'"{n}"'))
        hfa.write(os.path.join(ROOT, f"Assets/props/{n}.hfa"), kind, meta, arrays)


def main():
    lib = json.load(open(LIB))
    try:
        own = {k: v for k, v in json.load(open(OUT)).items() if k.startswith("int_text")}
    except FileNotFoundError:
        own = {}
    for kind, (src, cs) in TINTS.items():
        for n, c in cs.items():
            own[f"int_{kind}_{n}"] = tint(lib, src, c)
    for n, (src, c) in SINGLE.items():
        own[n] = tint(lib, src, c)
    for n, (c, k) in GLOW.items():
        d = json.loads(json.dumps(lib["light_panel"]))
        d["baseColor"], d["averageAlbedo"], d["emissive"] = [*linear(c), 1.0], linear(c), [round(v * k, 3) for v in linear(c)]
        own[n] = d
    for n, (c, k) in LED_TEXT.items():
        own[n] = dict(json.loads(json.dumps(own["int_text_white"])), baseColor=[*linear(c), 1.0], averageAlbedo=linear(c), emissive=[round(v * k, 3) for v in linear(c)])
    c, k = linear(SKYLIGHT[0]), SKYLIGHT[1]
    own["int_skylight"] = dict(baseColor=[*(round(v * 0.45, 4) for v in c), 1.0], averageAlbedo=[round(v * 0.45, 4) for v in c], roughness=0.35, metallic=0.0,
                               emissive=[round(v * k, 3) for v in c], flags=["daylit"], surface=lib["light_panel"]["surface"])
    # Closed blinds, for walls that stand across a window of the outer wall (backs.py). Unlike bld_blind this is not glass.
    own["int_blind"] = dict(albedo="blind_slats_albedo", baseColor=[0.70, 0.67, 0.58, 1.0], averageAlbedo=[0.515, 0.492, 0.419], roughness=0.6, metallic=0.0, tileSize=1.28, flags=["metricUV"], surface=0)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT + ".tmp", "w") as f:
        json.dump(own, f, indent=1)
    os.replace(OUT + ".tmp", OUT)
    print(len(own), "materials ->", OUT)
    variants()


if __name__ == "__main__":
    main()
