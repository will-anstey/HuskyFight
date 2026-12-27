"""Downloads the few CC0 orchestral and percussion recordings that music.py plays (about 250 MB, not shipped).

Usage: python3 -I fetch_samples.py <folder>

samples.json names every file with its git blob checksum. Both libraries are by Versilian Studios (Sam Gossner) and
contributors under CC0 1.0. Files already present and intact are kept."""
import concurrent.futures
import hashlib
import json
import pathlib
import sys
import urllib.parse
import urllib.request

LIBRARIES = {"vsco": ("sgossner/VSCO-2-CE", "440300901dfe9275fd84e0b7763af1f8443ae62e"),
             "vcsl": ("sgossner/VCSL", "c1ea7bcc3c7309650ab0da9d15c9cd1fbc4a4c7e")}


def intact(data, sha):
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest() == sha


def fetch(folder, item):
    lib, path, sha = item
    out = folder / lib / path.replace("/", "__")
    if out.exists() and intact(out.read_bytes(), sha):
        return 0
    repo, commit = LIBRARIES[lib]
    url = f"https://raw.githubusercontent.com/{repo}/{commit}/{urllib.parse.quote(path)}"
    for attempt in range(4):
        try:
            data = urllib.request.urlopen(url, timeout=60).read()
        except OSError:
            continue
        if intact(data, sha):
            out.write_bytes(data)
            return len(data)
    raise SystemExit(f"could not fetch an intact copy of {path}")


if __name__ == "__main__":
    folder = pathlib.Path(sys.argv[1])
    items = json.loads((pathlib.Path(__file__).parent / "samples.json").read_text())
    for lib in LIBRARIES:
        (folder / lib).mkdir(parents=True, exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(6) as pool:
        got = sum(pool.map(lambda i: fetch(folder, i), items))
    print(f"{len(items)} files ready in {folder}, {got / 1e6:.0f} MB downloaded")
