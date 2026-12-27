"""The thirteen characters: names, builds, faces and palettes. No Blender needed."""
import json
import os

import numpy as np

import paths

# body: values of body.Body, look: values of face.shape, palette: sRGB colours used by the outfits.
SKINS = {
    "khoury": dict(name="Merge Conflict", subtitle="Khoury College of Computer Sciences", accent="#4A55E8", bio="It worked on her machine. Now it has to work in the final circle.",
                   body=dict(gender=1.0, stature=1.75, lift=0.030, belly=0.012, waist=0.012, hips=0.006, shoulders=0.002, bust=0.0),
                   look=dict(face_l=2, face_w=-1, eye=0.06, cheekbone=1.5, nose_l=1.5, nose_w=-1, lip_up=-0.2, smile=0.6, age=0.3, chin_w=-1.5, jaw_w=-2.0, brow_up=1.8),
                   skin="#F0C9AE", hair="#2A2A2E", eyes="#4A5A3A", top="#4A55E8", bottom="#1C1F2B", shoes="#F2F3F6", trim="#3DF2C4"),
    "cos": dict(name="Peer Reviewed", subtitle="College of Science", accent="#FFD23F", bio="Controls for every variable except the one sprinting at him.",
                body=dict(gender=0.0, stature=1.70, belly=0.040, waist=0.025, chest=0.014, arms=0.004, legs=0.006, neck=0.004, shoulders=0.004),
                look=dict(face_w=4, face_l=-2, cheek=4, nose_w=4.5, bridge=-1.5, lip_up=1.8, lip_low=1.8, jaw_w=3, chin_w=2, eye=0.07, smile=0.65, brow=1.0, neck_soft=4),
                skin="#7A4A30", hair="#1B1512", eyes="#2A160C", top="#F4F6F8", bottom="#1F2A44", shoes="#F6F6F4", trim="#FFD23F"),
    "coe": dict(name="Load Bearing", subtitle="College of Engineering", accent="#F26A1B", bio="She built the cover you're hiding behind. She can also un-build it.",
                body=dict(gender=0.95, stature=1.68, shoulders=0.010, chest=0.006, arms=0.007, legs=0.008, hips=0.010, glutes=0.008, bust=0.004),
                look=dict(face_w=2, cheek=2.5, nose_w=3.8, bridge=-1.8, lip_up=1.8, lip_low=2.0, jaw_w=1.0, eye=0.10, eye_tilt=2, smile=0.35, cheekbone=2.0, chin_l=-1),
                skin="#6C4530", hair="#1E1714", eyes="#23130A", top="#46535F", bottom="#46535F", shoes="#B98A54", trim="#F26A1B"),
    "bouve": dict(name="On Rounds", subtitle="Bouvé College of Health Sciences", accent="#17B3A6", bio="Patches up the whole squad and still makes his 7 a.m. clinical.",
                  body=dict(gender=0.0, stature=1.86, shoulders=0.022, chest=0.020, waist=-0.004, arms=0.009, legs=0.007, neck=0.007, soften=0.15),
                  look=dict(jaw_w=4, chin_w=3, chin_out=2, nose_l=2, nose_out=1.5, bridge=2.0, brow=2.5, eye=0.03, smile=0.55, face_l=2, lip_up=0.3, cheekbone=1.5),
                  skin="#B97F56", hair="#1A1614", eyes="#3A2010", top="#17B3A6", bottom="#149C91", shoes="#F2F4F4", trim="#FF8370"),
    "dmsb": dict(name="Elevator Pitch", subtitle="D'Amore-McKim School of Business", accent="#CFAF80", bio="Has a five-year plan, a two-minute pitch and a ten-second exit strategy.",
                 body=dict(gender=0.5, stature=1.77, waist=-0.010, shoulders=0.006, belly=-0.006, legs=-0.003),
                 look=dict(face_l=3, face_w=-2, cheekbone=3.0, jaw_w=1.0, chin_w=-1, nose_l=1, nose_w=1.2, bridge=0.8, lip_up=1.0, lip_low=1.0, eye=0.07, eye_tilt=3, brow_up=1.5, brow_tilt=1.0, smile=0.25),
                 skin="#9A6540", hair="#17161A", eyes="#2C170B", top="#CFAF80", bottom="#1F2D4A", shoes="#3B2418", trim="#C8102E"),
    "camd": dict(name="Final Crit", subtitle="College of Arts, Media and Design", accent="#D6337C", bio="Calls every near miss 'negative space.'",
                 body=dict(gender=0.0, stature=1.88, shoulders=-0.006, chest=-0.014, waist=-0.014, arms=-0.005, legs=-0.006, neck=-0.002, soften=0.6),
                 look=dict(face_l=6, face_w=-4, nose_l=3.5, nose_out=2.5, bridge=1.5, nose_w=-1.0, jaw_w=-3, chin_w=-2, chin_l=2, ear=0.08, ear_out=3, eye=0.06, brow_up=1.5, smile=0.45, cheek=-1.5),
                 skin="#F3D2BC", hair="#B5522B", eyes="#3E6A72", top="#EDEBE4", bottom="#D6337C", shoes="#EFEDE6", trim="#21B8D6"),
    "cssh": dict(name="Primary Source", subtitle="College of Social Sciences and Humanities", accent="#2F6B45", bio="Reads the room, the map and the footnotes before making a move.",
                 body=dict(gender=1.0, stature=1.80, chest=0.018, waist=0.024, belly=0.018, hips=0.026, glutes=0.018, arms=0.010, legs=0.012, bust=0.010, neck=0.003),
                 look=dict(face_w=4, cheek=5, nose_w=4.2, bridge=-1.0, lip_up=2.6, lip_low=2.6, eye=0.11, jaw_w=1.0, chin_l=-1, smile=0.6, neck_soft=5, forehead=1.5, brow_up=0.8),
                 skin="#3F271B", hair="#231914", eyes="#1D0F08", top="#2F6B45", bottom="#C05A2B", shoes="#5A3A26", trim="#F0E6D2"),
    "cps": dict(name="Second Shift", subtitle="College of Professional Studies", accent="#9AD4F5", bio="Clocked out at five, dropped in at six, acing both.",
                body=dict(gender=0.95, stature=1.68, waist=-0.004, arms=0.002, legs=0.001, soften=0.2, lift=0.026),
                look=dict(face_w=2, face_l=-1, cheekbone=3.2, bridge=-2.0, nose_w=1.5, nose_l=-1, eye=0.05, eye_tilt=4, lid_heavy=0.8, lip_up=0.4, lip_low=0.8, jaw_w=1.0, chin_w=-1, smile=0.5),
                skin="#E0B48C", hair="#3B2A20", eyes="#2A180E", top="#9AD4F5", bottom="#3A3F47", shoes="#9AA0A6", trim="#FF8A1F"),
    "law": dict(name="Moot Point", subtitle="School of Law", accent="#4F2380", bio="Objects to that elimination, in writing, with citations.",
                body=dict(gender=1.0, stature=1.73, waist=-0.006, chest=-0.004, arms=-0.002),
                look=dict(face_l=2, face_w=-1, eye=0.12, eye_tilt=2, nose_l=2, nose_out=1.0, bridge=1.2, lip_up=0.9, lip_low=0.9, cheekbone=2, jaw_w=-1.5, chin_w=-1.5, brow_up=1.0, smile=0.4),
                skin="#C68E63", hair="#1A120D", eyes="#3A2110", top="#4F2380", bottom="#34363D", shoes="#1A1A1E", trim="#F3EFE4"),
    "mills": dict(name="Coast to Coast", subtitle="Mills College at Northeastern", accent="#6E8FB5", bio="Flew in from Oakland with one tote bag and zero snow experience.",
                  body=dict(gender=0.0, stature=1.77, belly=0.060, waist=0.036, chest=0.016, hips=0.018, arms=0.008, legs=0.010, neck=0.006, soften=0.7),
                  look=dict(face_w=5, cheek=6, nose_w=2.2, nose_l=1, jaw_w=3, chin_l=-1, eye=0.08, smile=0.8, neck_soft=8, ear=0.05, brow_up=1.0, bridge=0.5),
                  skin="#D9AE8A", hair="#3A2618", eyes="#4A3018", top="#F6F0E0", bottom="#6E8FB5", shoes="#C9B48E", trim="#E0A82E"),
    "hockey": dict(name="Road Trip", subtitle="Northeastern Hockey", accent="#C8102E", bio="No home rink this season. Every building on campus will do.",
                   style="skates",
                   body=dict(gender=0.0, stature=1.77, lift=0.075, shoulders=0.020, chest=0.018, arms=0.008, legs=0.012, glutes=0.010, neck=0.008, soften=0.2),
                   look=dict(jaw_w=4, chin_w=2.5, chin_out=2, brow=2, nose_l=1.5, nose_out=1.0, face_w=1.5, eye=0.03, smile=0.4, lip_up=-0.5, bridge=1.0),
                   skin="#E8B998", hair="#6B4A2E", eyes="#3F6688", top="#16171C", bottom="#16171C", shoes="#F4F4F2", trim="#C8102E"),
    "aoun": dict(name="President Aoun", subtitle="Office of the President", accent="#1C2541", bio="Robot-proof, storm-proof, and first to every commencement.",
                 body=dict(gender=0.0, stature=1.76, lift=0.016, belly=0.005, waist=0.001, shoulders=0.005, chest=-0.002, arms=-0.003, soften=0.8),
                 look=dict(age=0.75, smile=1.0, face_w=1.0, face_l=1.5, nose_l=3.0, nose_out=2.5, nose_w=1.8, bridge=1.8, ear=0.08, ear_out=1.5, brow=1.5, lip_up=-0.6, lip_low=-0.2, jaw_w=0.5, cheek=1.0, eye=0.0, lid_heavy=0.6, forehead=1.5, mouth_w=2.0),
                 skin="#E2B799", hair="#2A2523", eyes="#3A2412", top="#1C2541", bottom="#1C2541", shoes="#15120F", trim="#3C62C0"),
    "husky": dict(name="Top Dog", subtitle="First of the pack", accent="#C8102E", bio="Never missed a snow day. Never missed a snack, either.",
                  body=dict(gender=0.15, stature=1.74, shoulders=0.014, chest=0.024, waist=-0.004, arms=0.006, legs=0.008, neck=0.020, soften=0.5, head=1.10),
                  look=dict(), skin="#98A1A9", hair="#33383F", eyes="#6FC3E8", top="#1E2028", bottom="#98A1A9", shoes="#F3EFE6", trim="#C8102E"),
}
SKINS["demo"] = dict(name="Demo", subtitle="", accent="#4A55E8", bio="", body=dict(gender=0.5, stature=1.74, lift=0.016), look=dict(), skin="#C68E63", hair="#2A1C14", eyes="#3A2412", top="#4A55E8", bottom="#24324F", shoes="#F1F1EE", trim="#4A55E8")
for _k, _s in SKINS.items():                                 # room for the soles of shoes
    if _k not in ("husky", "hockey"):
        _s["body"].setdefault("lift", 0.016)
ORDER = ["hockey", "husky", "aoun", "cos", "coe", "khoury", "bouve", "dmsb", "camd", "cssh", "cps", "law", "mills"]
DEFAULT = "husky"


def write():
    """roster.json lists every skin whose mesh exists."""
    from kit.export import linear
    rows = []
    for k in ORDER:
        if os.path.exists(os.path.join(paths.ASSETS, k + ".hfa")):
            s = SKINS[k]
            rows.append({"id": k, "name": s["name"], "subtitle": s["subtitle"], "bio": s["bio"], "mesh": k, "accent": [round(float(x), 4) for x in linear(s["accent"])]})
            if "style" in s:
                rows[-1]["style"] = s["style"]
    p = os.path.join(paths.ASSETS, "roster.json")
    with open(f"{p}.{os.getpid()}", "w") as f:
        json.dump(rows, f, indent=1, ensure_ascii=False)
    os.replace(f"{p}.{os.getpid()}", p)
    return rows


if __name__ == "__main__":
    print(len(write()), "skins in roster.json")
