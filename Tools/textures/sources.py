"""Downloads CC0 texture sets from ambientCG and Poly Haven, checks each licence, and keeps docs/CREDITS.md up to date.

Downloads are untrusted data: every set gets its own new folder under the work folder, only the named image maps are
taken out of an archive, and nothing from a download is ever executed. Run with python3 -I.
"""
import io
import json
import os
import re
import shutil
import time
import urllib.error
import urllib.request
import zipfile

import numpy as np
from PIL import Image

from astc import WORK

Image.MAX_IMAGE_PIXELS = 9000 * 9000
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = os.path.join(WORK, "src")
LEDGER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sources.json")   # what was used, where it came from and what its page said
UA = {"User-Agent": "Mozilla/5.0 (compatible; texture-fetch/1.0)"}
ACG = {"color": "Color", "normal": "NormalGL", "rough": "Roughness", "height": "Displacement", "ao": "AmbientOcclusion", "metal": "Metalness", "opacity": "Opacity"}
USED = set()   # keys loaded while the current texture set is built
PH = {"color": ("Diffuse", "diff", "col_01", "Color"), "normal": ("nor_gl",), "rough": ("Rough",), "height": ("Displacement",), "ao": ("AO",), "metal": ("Metal",)}


def get(url, tries=5):
    for i in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503) or i == tries - 1:
                raise
        except (urllib.error.URLError, TimeoutError):
            if i == tries - 1:
                raise
        time.sleep(4 * (i + 1))


def ledger():
    return json.load(open(LEDGER)) if os.path.exists(LEDGER) else {}


def _licence(site, asset, page):
    """Reads the licence statement from the asset's own page. Anything but CC0 stops the build."""
    text = re.sub(r"<[^>]+>", " ", get(page).decode("utf-8", "replace"))
    if not re.search(r"\bCC0\b|creativecommons\.org/publicdomain/zero", text) and "publicdomain/zero" not in get(page).decode("utf-8", "replace"):
        raise SystemExit(f"{site} {asset}: no CC0 statement on {page}")
    return "CC0 1.0"


def _record(key, entry):
    d = ledger()
    d[key] = entry
    with open(LEDGER, "w") as f:
        json.dump(dict(sorted(d.items())), f, indent=1)


def fetch(key, res="1K"):
    """key: "acg:Bricks051" or "ph:red_brick". Returns the folder with color.jpg, normal.jpg and so on."""
    site, asset = key.split(":")
    folder = os.path.join(SRC, f"{site}_{asset}_{res}")
    if os.path.exists(os.path.join(folder, "done")):
        return folder
    if shutil.disk_usage(os.path.expanduser("~")).free < 3.5e9:
        raise SystemExit("less than 3.5 GB free: stopping before the next download")
    shutil.rmtree(folder, ignore_errors=True)
    os.makedirs(folder)
    if site == "acg":
        page = f"https://ambientcg.com/a/{asset}"
        lic = _licence(site, asset, page)
        url = f"https://ambientcg.com/get?file={asset}_{res}-JPG.zip"
        with zipfile.ZipFile(io.BytesIO(get(url))) as z:
            for info in z.infolist():
                base = os.path.basename(info.filename)
                for k, tag in ACG.items():
                    if base.endswith((f"_{tag}.jpg", f"_{tag}.png")) and info.file_size < 200e6:
                        with open(os.path.join(folder, k + os.path.splitext(base)[1]), "wb") as f:
                            f.write(z.read(info))
        title, author = asset, "ambientCG (Lennart Demes)"
    else:
        page = f"https://polyhaven.com/a/{asset}"
        lic = _licence(site, asset, page)
        files = json.loads(get(f"https://api.polyhaven.com/files/{asset}"))
        info = json.loads(get(f"https://api.polyhaven.com/info/{asset}"))
        url = page
        for k, names in PH.items():
            for n in names:
                hit = next((files[m] for m in files if m.lower() == n.lower()), None)
                if hit and res.lower() in hit and "jpg" in hit[res.lower()]:
                    with open(os.path.join(folder, k + ".jpg"), "wb") as f:
                        f.write(get(hit[res.lower()]["jpg"]["url"]))
                    break
        title, author = info["name"], "Poly Haven (" + ", ".join(info.get("authors", {})) + ")"
    maps = sorted(f for f in os.listdir(folder))
    if not any(f.startswith("color") for f in maps):
        raise SystemExit(f"{key}: no colour map in the download, found {maps}")
    _record(key, {"title": title, "author": author, "licence": lic, "page": page, "download": url, "resolution": res})
    open(os.path.join(folder, "done"), "w").close()
    return folder


def load(key, what="color", res="1K"):
    """Float32 image in 0...1. Colour comes back in linear light; everything else as stored. None when the set has no such map."""
    USED.add(key)
    folder = fetch(key, res)
    p = next((os.path.join(folder, f) for f in os.listdir(folder) if f.startswith(what + ".")), None)
    if not p:
        return None
    im = Image.open(p)
    if im.mode in ("I;16", "I"):
        a = np.asarray(im, np.float32) / 65535
    else:
        a = np.asarray(im.convert("RGB"), np.float32) / 255
        if what not in ("color", "normal"):
            a = a.mean(-1)
    if what == "color":
        a = np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)
    return a.astype(np.float32)


def drop(key, res="1K"):
    site, asset = key.split(":")
    shutil.rmtree(os.path.join(SRC, f"{site}_{asset}_{res}"), ignore_errors=True)


def write_credits(used):
    """used: {source key: [material names]}. Rewrites only the texture section of docs/CREDITS.md."""
    path = os.path.join(ROOT, "docs", "CREDITS.md")
    begin, end = "<!-- textures:begin (written by Tools/textures/build.py) -->", "<!-- textures:end -->"
    d = ledger()
    rows = [f"- {d[k]['title']} by {d[k]['author']}, {d[k]['licence']}, {d[k]['page']} (used in {', '.join(sorted(used[k]))})" for k in sorted(used) if used[k]]
    block = "\n".join([begin, "## Textures", "", "Photo-scanned source sets. Each licence was read on the asset's own page when it was downloaded.", ""] + rows + [
        "", "All other textures, the poster art, the leaf cards and the book spines are original work, generated by `Tools/textures`.",
        "The lettering atlas is rendered with Helvetica Neue. Posters, book spines and the lecture slide use this and other typefaces that come with macOS.",
        "Only the rendered pictures ship, no font files.", end])
    text = open(path).read() if os.path.exists(path) else "# Credits\n"
    if begin in text and end in text:
        text = text[:text.index(begin)] + block + text[text.index(end) + len(end):]
    else:
        text = text.rstrip("\n") + "\n\n" + block + "\n"
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        f.write(text)
    os.replace(tmp, path)
