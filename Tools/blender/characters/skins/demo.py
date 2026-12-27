"""The shortest complete skin, for trying out the kit. HF_DEMO=style picks the hair. Not part of the game:
    HF_CHAR_ASSETS=/some/folder HF_DEMO=bob ./build.sh demo"""
import os

from kit import hair as K
from kit import paint as P
from kit import wear as W
from kit.geo import smoothstep
from kit.sdf import V

STYLE = os.environ.get("HF_DEMO", "short")


def hairdo(H, style):
    n, e, c, crown, chin = H.j["neck"], H.marks["ear_r"], K.center(H), H.p("crown"), H.p("menton")
    spine = [(1.20, "chest"), (n[2] - 0.02, "chest"), (n[2] + 0.05, "neck"), (chin[2] + 0.04, "head")]
    if style == "short":
        return K.cap(H, lambda q: 0.007 + 0.016 * smoothstep(e[2] + 0.02, crown[2] - 0.02, q[:, 2]), K.back(H, part=-0.03), edge=60, color="#3A2A1E", light="#7A5A3A")
    if style == "coils":
        return K.coils(H, 0.016, color="#14100E", light="#3A2E28") + K.beard(H, 0.006, full=False, color="#14100E")
    if style == "curls":
        return K.coils(H, 0.026, size=0.012, depth=0.006, taper=0.35, tris=1100, color="#4A2E1A", light="#8A5A34") + K.beard(H, 0.009, color="#4A2E1A", light="#8A5A34")
    if style == "bob":
        return K.bob(H, color="#17161A", light="#3E3D46", grey=0.15)
    if style == "bun":
        b = V(0, c[1] - 0.112, c[2] + 0.050)
        return K.cap(H, 0.011, K.towards(b), edge=70, color="#8A3E1A", light="#D07A3E") + K.lump(H, b, (0.044, 0.036, 0.042), color="#8A3E1A", light="#D07A3E")
    if style == "braid":
        k = K.nape(H)
        way = [k, k + V(0, -0.022, -0.05), V(0, -0.142, 1.30), V(0.004, -0.150, 1.16)]
        return K.cap(H, 0.011, K.towards(k), edge=50, color="#17130F", light="#4A3A2C") + K.braid(H, way, 0.024, joints=spine, color="#17130F", light="#4A3A2C")
    if style == "locs":
        return K.cap(H, 0.008, K.down(H), tris=500, color="#120D0A", light="#3A2C22") + K.locs(H, joints=spine, color="#1A120D", light="#5A4030")
    raise SystemExit(f"no hair style {style}")


def build(H):
    j = H.j
    parts = [H.head(2300, tone="#C68E63", brows="#2A1C14", chest=0.03, density=2.0, hair="#2A1C14", hairline=0.052), H.eyes(), H.lashes(), H.teeth(), H.hand(620, tone="#C68E63")]
    parts += hairdo(H, STYLE)
    top, outer = W.top(H, ease=0.018, hem=0.90, neck=dict(rx=0.080, ry=0.076, base=1.43), color="#4A55E8", weave="knit", band=0.05, cuff=0.045, zip="#C8CCD4")
    parts += [top] + ([W.hood(H, outer, color="#4A55E8", weave="knit", seams=False)] + W.cords(H, outer) if STYLE not in ("bun", "braid", "locs") else [])
    parts.append(W.trousers(H, color="#24324F", jeans=True, top=1.0))
    parts.append(W.shoes(H, "sneaker", accent="#4A55E8", stripe="#4A55E8", heel_tab="#4A55E8"))
    return parts, {}
