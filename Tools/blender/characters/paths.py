"""Folders used by the character tools."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
ASSETS = os.environ.get("HF_CHAR_ASSETS") or os.path.join(ROOT, "Assets", "characters")          # another folder for trials
BASE_BLEND = os.path.join(HERE, "base", "human_base.blend")
_job = os.environ.get("CLAUDE_JOB_DIR")
TMP = os.environ.get("HF_CHAR_TMP") or (os.path.join(_job, "tmp", "characters") if _job else "/tmp/huskyfight-characters")
CACHE = os.path.join(TMP, "cache")
PREVIEW = os.path.join(TMP, "prev")
for _d in (CACHE, PREVIEW):
    os.makedirs(_d, exist_ok=True)
for _d in (os.path.join(ROOT, "Tools"), HERE):
    if _d not in sys.path:
        sys.path.insert(0, _d)


def args():
    """Arguments for the script: everything after "--" inside Blender, all of them in plain Python."""
    if "--" in sys.argv:
        return sys.argv[sys.argv.index("--") + 1:]
    return [] if "bpy" in sys.modules else sys.argv[1:]
