"""Extra materials of the outdoor chunks, prefix `world_`. Writes Assets/world/materials.json and the textures world_*.

    Tools/.venv/bin/python Tools/campus/outdoor_materials.py [--textures]
"""
import json
import os
import sys

import numpy as np

from outdoor_mesh import ROOT

LIB = os.path.join(ROOT, "Assets/materials/materials.json")
OUT = os.path.join(ROOT, "Assets/world/materials.json")

# name: (shared material whose textures are used, tint, changes)
TINTED = {
    "world_stone_light": ("limestone", (1.12, 1.12, 1.14), dict(tileSize=2.0)),
    "world_sand": ("concrete_smooth", (1.08, 0.90, 0.66), dict(tileSize=2.0, surface=6)),
    "world_court_blue": ("concrete_smooth", (0.11, 0.24, 0.56), dict(roughness=0.8)),
    "world_court_green": ("concrete_smooth", (0.20, 0.42, 0.27), dict(roughness=0.8)),
    "world_paver_dark": ("paver_grey", (0.50, 0.50, 0.52), {}),
    "world_paver_light": ("concrete_aggregate", (1.32, 1.24, 1.12), dict(tileSize=3.0)),
    "world_bus_lane_red": ("asphalt_worn", (2.6, 0.62, 0.50), {}),
    "world_bike_green": ("asphalt_worn", (0.7, 3.2, 1.3), {}),
    "world_rail_head": ("metal_brushed", (0.80, 0.78, 0.75), {}),
    "world_vault_skin": ("metal_panel_silver", (0.80, 0.71, 0.53), {}),
    "world_deck_brown": ("ceiling_exposed", (0.23, 0.20, 0.175), {}),
    "world_steel_blue": ("metal_white", (0.385, 0.46, 0.585), {}),
    "world_paint_navy": ("concrete_smooth", (0.045, 0.085, 0.20), {}),
    "world_paint_teal": ("concrete_smooth", (0.10, 0.52, 0.55), {}),
    "world_paint_red": ("concrete_smooth", (1.05, 0.12, 0.09), {}),
    "world_paint_gold": ("concrete_smooth", (1.45, 0.82, 0.14), {}),
    "world_paint_cream": ("concrete_smooth", (1.65, 1.52, 1.25), {}),
    "world_steel_primer": ("metal_white", (0.40, 0.135, 0.085), {}),
    "world_net_orange": ("metal_white", (1.0, 0.27, 0.05), {}),
    "world_machine_yellow": ("metal_white", (0.98, 0.56, 0.045), {}),
    "world_site_white": ("metal_white", (0.96, 0.97, 0.96), {}),
    "world_kerb_light": ("granite_curb", (0.84, 0.82, 0.79), {}),
    "world_turf_clay": ("dirt", (1.9, 0.95, 0.62), {}),
    "world_gravel_path": ("gravel_ballast", (1.75, 1.62, 1.35), dict(tileSize=1.2)),
    "world_dome_fabric": ("concrete_smooth", (1.75, 1.82, 1.98), dict(roughness=0.55, emissive=[0.30, 0.32, 0.35], surface=10)),
    "world_plywood_orange": ("wood_ply", (1.35, 0.42, 0.16), {}),
    "world_play_blue": ("track_rubber", (0.42, 2.80, 5.20), {}),
    "world_play_green": ("track_rubber", (0.58, 3.55, 2.20), {}),
    "world_play_sand": ("track_rubber", (1.85, 5.50, 4.50), {}),
    "world_brick_tile_dark": ("brick_paver_red", (0.52, 0.48, 0.45), {}),
}


def textures():
    """Chain link, weathering steel and glass blocks."""
    sys.path.insert(0, os.path.join(ROOT, "Tools/textures"))
    import texlib as T
    n = 512
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32) / n
    # chain link: 8 x 8 diamonds on 0.48 m, wire 4.5 mm (drawn a little wider so that it survives filtering)
    u, v = (xx + yy) * 8, (xx - yy) * 8
    w = 0.085
    a, b = np.abs((u + 0.5) % 1 - 0.5), np.abs((v + 0.5) % 1 - 0.5)
    d = np.minimum(a, b)
    alpha = np.clip((w - d) / 0.03 + 0.5, 0, 1)
    over = ((np.floor(u + 0.5) + np.floor(v + 0.5)) % 2 == 0)
    near = np.where((a < b) ^ over, 1.0, 0.86)
    shade = (0.45 + 0.35 * np.sqrt(np.clip(1 - (d / (w * 1.15)) ** 2, 0, 1))) * near
    T.write_albedo("world_chain_link_albedo", np.dstack([shade * 0.98, shade, shade * 1.02]).astype(np.float32), "astc4x4", alpha=alpha.astype(np.float32))
    # weathering steel: orange brown rust with darker vertical streaks
    m = 1024
    big, mid, fine = T.noise(m, "corten1", 1, 12, 1.0), T.noise(m, "corten2", 10, 90, 0.8), T.grain(m, "corten3", 0.8)
    streak = T.noise(m, "corten4", 2, 160, 0.7, (1, 14))
    t = np.clip(0.5 + 0.16 * big + 0.12 * mid + 0.16 * streak + 0.07 * fine, 0, 1)[..., None]
    dark, light = T.to_linear(np.array([0x5E, 0x33, 0x22]) / 255.0), T.to_linear(np.array([0xB8, 0x66, 0x36]) / 255.0)
    col = (dark * (1 - t) + light * t).astype(np.float32)
    h = mid * 0.0006 + fine * 0.0003
    tilt = T.tilt(h.astype(np.float32), 2.0 / m)
    avg = T.write_albedo("world_corten_albedo", col)
    T.write_normal("world_corten_normal", tilt)
    T.write_orm("world_corten_orm", 1.0, np.clip(0.78 + 0.05 * big + 0.05 * fine, 0.4, 1).astype(np.float32), 0.15, tilt)
    # glass blocks 0.2 m with white joints, green tint
    q = 512
    yy, xx = np.mgrid[0:q, 0:q].astype(np.float32) / q
    gx, gy = (xx * 4) % 1, (yy * 4) % 1
    e = np.minimum(np.minimum(gx, 1 - gx), np.minimum(gy, 1 - gy))
    joint = np.clip((0.045 - e) / 0.01 + 0.5, 0, 1)
    wave = np.sin(gx * 9.4) * 0.5 + np.sin(gy * 9.4 + np.floor(xx * 4) * 1.3) * 0.5
    glass = np.stack([0.20 + 0.03 * wave, 0.36 + 0.05 * wave, 0.28 + 0.04 * wave], -1)
    col = glass * (1 - joint[..., None]) + np.array([0.62, 0.64, 0.6]) * joint[..., None]
    height = np.where(joint > 0.5, -0.003, 0.004 * np.clip(e * 6, 0, 1) + 0.0008 * wave)
    tilt = T.tilt(T.blur(height.astype(np.float32), 1.5), 0.8 / q)
    T.write_albedo("world_glass_block_albedo", col.astype(np.float32))
    T.write_normal("world_glass_block_normal", tilt)
    T.write_orm("world_glass_block_orm", 1.0, (0.12 + 0.6 * joint).astype(np.float32), 0.0, tilt)
    far_facades(T)
    return avg


def far_facades(T):
    """Four facades for the city beyond the map: 8 bays x 8 floors, a quarter of the windows lit in the emissive map."""
    n, k = 1024, 128
    y, x = np.mgrid[0:k, 0:k].astype(np.float32) / k            # one bay: x to the right, y downwards, 0 to 1
    rng = np.random.default_rng(2026)
    edge = lambda v, a, b, s=0.012: np.clip((v - a) / s + 0.5, 0, 1) * np.clip((b - v) / s + 0.5, 0, 1)
    KINDS = dict(brick=((0.235, 0.088, 0.058), (0.42, 0.38, 0.33), [(0.31, 0.69, 0.24, 0.80)]), stone=((0.46, 0.41, 0.33), (0.58, 0.54, 0.47), [(0.22, 0.78, 0.26, 0.80)]),
                 band=((0.44, 0.44, 0.43), (0.20, 0.21, 0.22), [(0.0, 0.485, 0.30, 0.82), (0.515, 1.0, 0.30, 0.82)]), glass=((0.13, 0.17, 0.20), (0.30, 0.32, 0.34), [(0.02, 0.48, 0.03, 0.72), (0.52, 0.98, 0.03, 0.72)]))
    for name, (wall, trim, wins) in KINDS.items():
        col, rough, metal, glow = np.zeros((n, n, 3), np.float32), np.zeros((n, n), np.float32), np.zeros((n, n), np.float32), np.zeros((n, n, 3), np.float32)
        noise = 1 + 0.10 * T.noise(n, "far" + name, 3, 60, 0.8) + 0.05 * T.noise(n, "farv" + name, 2, 200, 0.6, (1, 10))
        for j in range(8):
            for i in range(8):
                c, r, m, e = np.ones((k, k, 3), np.float32) * wall, np.full((k, k), 0.85, np.float32), np.zeros((k, k), np.float32), np.zeros((k, k, 3), np.float32)
                if name == "brick":
                    c *= (0.93 + 0.14 * ((np.floor(y * 45) + np.floor(x * 15 + 0.5 * (np.floor(y * 45) % 2))) % 3 == 0))[..., None]
                if name in ("brick", "stone"):                  # sill, lintel, a cornice line every floor of the stone house
                    for a, b, u, v in wins:
                        s = np.maximum(edge(x, a - 0.03, b + 0.03) * edge(y, v, v + 0.045), edge(x, a - 0.03, b + 0.03) * edge(y, u - 0.06, u))[..., None]
                        c = c * (1 - s) + np.array(trim) * s
                    if name == "stone":
                        s = edge(y, 0.0, 0.035)[..., None]
                        c = c * (1 - s) + np.array(trim) * 0.8 * s
                if name == "glass":
                    c = np.ones((k, k, 3), np.float32) * wall * (0.8 + 0.4 * edge(y, 0.72, 1.0))[..., None]
                    r[:], m[:] = 0.22, 0.75
                    s = np.maximum(1 - edge(x % 0.5, 0.014, 0.486), 1 - edge(y, 0.012, 0.988))[..., None]
                    c = c * (1 - s) + np.array(trim) * s
                if name == "band":
                    s = edge(y, 0.27, 0.30)[..., None] + edge(y, 0.82, 0.845)[..., None]
                    c = c * (1 - s) + np.array(trim) * s
                for a, b, u, v in wins:
                    q = edge(x, a, b) * edge(y, u, v)
                    t = rng.random()
                    sky = np.array((0.16, 0.22, 0.28) if name == "glass" else (0.030, 0.040, 0.050)) * rng.uniform(0.75, 1.25)
                    g = np.ones((k, k, 3), np.float32) * sky
                    if t < 0.45 and name != "glass":           # blinds
                        d = u + (v - u) * rng.uniform(0.2, 0.75)
                        g = np.where((y < d)[..., None], np.array((0.34, 0.32, 0.28)) * rng.uniform(0.6, 1.1), g)
                    if name in ("brick", "stone"):              # frame and meeting rail
                        f = np.maximum(1 - edge(x, a + 0.025, b - 0.025), np.maximum(1 - edge(y, u + 0.02, v - 0.02), edge(y, (u + v) / 2 - 0.012, (u + v) / 2 + 0.012)))
                        f = np.maximum(f, edge(x, (a + b) / 2 - 0.01, (a + b) / 2 + 0.01) * (name == "stone"))[..., None]
                        g = g * (1 - f) + np.array((0.42, 0.41, 0.39)) * f
                    c = c * (1 - q[..., None]) + g * q[..., None]
                    r = r * (1 - q) + (0.10 if name == "glass" else 0.14) * q
                    m = m * (1 - q) + (0.85 if name == "glass" else 0.0) * q
                    if rng.random() < (0.30 if name in ("band", "glass") else 0.24):
                        warm = np.array([(1.0, 0.62, 0.30), (1.0, 0.74, 0.46), (0.86, 0.93, 1.0)][rng.choice(3, p=(0.5, 0.35, 0.15) if name in ("brick", "stone") else (0.1, 0.4, 0.5))])
                        e += (warm * rng.uniform(0.35, 1.0) * (0.75 + 0.25 * y[..., None])) * q[..., None]
                q = np.s_[j * k:(j + 1) * k, i * k:(i + 1) * k]
                col[q], rough[q], metal[q], glow[q] = c, r, m, e
        T.write_albedo(f"world_far_{name}_albedo", np.clip(col * noise[..., None], 0.004, 0.9).astype(np.float32))
        T.write_orm(f"world_far_{name}_orm", 1.0, rough, metal)
        T.write_albedo(f"world_far_{name}_glow", np.clip(glow, 0, 1).astype(np.float32))


FAR = {  # name: (facade, tint)
    "world_far_brick_1": ("brick", (1.0, 1.0, 1.0)), "world_far_brick_2": ("brick", (0.70, 0.78, 0.85)), "world_far_brick_3": ("brick", (1.5, 2.0, 1.9)),
    "world_far_stone_1": ("stone", (1.0, 1.0, 1.0)), "world_far_stone_2": ("stone", (0.72, 0.78, 0.88)),
    "world_far_band_1": ("band", (1.0, 1.0, 1.0)), "world_far_band_2": ("band", (0.62, 0.56, 0.48)), "world_far_glass_1": ("glass", (1.45, 1.5, 1.55)), "world_far_glass_2": ("glass", (1.5, 1.5, 1.35)),
}
PLAIN = {  # name: (colour, roughness, metallic, surface tag)
    "world_far_roof_1": ((0.11, 0.11, 0.115), 0.92, 0.0, 0), "world_far_roof_2": ((0.40, 0.40, 0.39), 0.85, 0.0, 0), "world_far_roof_3": ((0.22, 0.20, 0.185), 0.9, 0.0, 0),
    "world_far_yard": ((0.105, 0.115, 0.062), 0.95, 0.0, 5), "world_far_leaf_1": ((0.36, 0.20, 0.045), 0.9, 0.0, 11), "world_far_leaf_2": ((0.33, 0.105, 0.03), 0.9, 0.0, 11), "world_far_leaf_3": ((0.055, 0.085, 0.035), 0.9, 0.0, 11),
}


def write():
    lib = json.load(open(LIB))
    out = {}
    for name, (base, tint, extra) in TINTED.items():
        if base not in lib:
            continue
        d = dict(lib[base])
        t = np.array(list(d.get("baseColor") or (1, 1, 1, 1))[:3]) * tint
        d["baseColor"] = [round(float(v), 4) for v in t] + [1.0]
        d["averageAlbedo"] = [round(float(min(v * k, 0.9)), 4) for v, k in zip(d.get("averageAlbedo", (0.4, 0.4, 0.4)), tint)]
        d.update(extra)
        if "roughness" in extra:
            d.pop("orm", None)
        out[name] = d
    out["world_chain_link"] = dict(albedo="world_chain_link_albedo", roughness=0.45, metallic=0.6, tileSize=0.48, averageAlbedo=[0.5, 0.5, 0.52], flags=["alphaTest", "twoSided", "metricUV", "noSnow"], surface=2)
    out["world_weathering_steel"] = dict(baseColor=[0.74, 0.77, 0.88, 1.0], albedo="world_corten_albedo", normal="world_corten_normal", orm="world_corten_orm", tileSize=2.0, averageAlbedo=[0.27, 0.105, 0.045], flags=["metricUV"], surface=2)
    out["world_glass_block"] = dict(albedo="world_glass_block_albedo", normal="world_glass_block_normal", orm="world_glass_block_orm", tileSize=0.8, averageAlbedo=[0.24, 0.38, 0.31], flags=["metricUV", "noSnow"], surface=4)
    for name, (tex, tint) in FAR.items():
        out[name] = dict(albedo=f"world_far_{tex}_albedo", orm=f"world_far_{tex}_orm", emissiveMap=f"world_far_{tex}_glow", emissive=[0.55, 0.55, 0.55], baseColor=[*tint, 1.0], tileSize=27.2,
                         averageAlbedo=[round(v * w, 3) for v, w in zip(dict(brick=(0.19, 0.10, 0.075), stone=(0.36, 0.33, 0.27), band=(0.29, 0.29, 0.29), glass=(0.16, 0.21, 0.26))[tex], tint)], flags=["metricUV"], surface=1)
    for name, (c, r, m, tag) in PLAIN.items():
        out[name] = dict(baseColor=[*c, 1.0], roughness=r, metallic=m, averageAlbedo=list(c), surface=tag)
    out["world_far_ground"] = dict(baseColor=[0.12, 0.115, 0.095, 1], roughness=0.95, metallic=0.0, averageAlbedo=[0.12, 0.115, 0.095], surface=6)
    out["world_far_wall"] = dict(baseColor=[0.32, 0.27, 0.235, 1], roughness=0.9, metallic=0.0, averageAlbedo=[0.32, 0.27, 0.235], surface=1)
    out["world_far_tower"] = dict(baseColor=[0.30, 0.33, 0.36, 1], roughness=0.35, metallic=0.2, averageAlbedo=[0.30, 0.33, 0.36], surface=4)
    out["world_far_glass"] = dict(baseColor=[0.10, 0.145, 0.19, 1], roughness=0.12, metallic=0.4, averageAlbedo=[0.10, 0.145, 0.19], surface=4)
    out = {k: v for k, v in out.items() if k not in lib}                 # definitions of the materials agent win
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT + ".tmp", "w") as f:
        json.dump(out, f, indent=1)
    os.replace(OUT + ".tmp", OUT)
    return out


if __name__ == "__main__":
    if "--textures" in sys.argv or not os.path.exists(os.path.join(ROOT, "Assets/textures/world_corten_orm.hfa")):
        textures()
    elif "--far" in sys.argv or not os.path.exists(os.path.join(ROOT, "Assets/textures/world_far_glass_glow.hfa")):
        sys.path.insert(0, os.path.join(ROOT, "Tools/textures"))
        import texlib
        far_facades(texlib)
    print(len(write()), "materials in", OUT)
