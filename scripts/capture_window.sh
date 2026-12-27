#!/bin/zsh
# usage: capture_window.sh out.png [pid]  -  captures the real on-screen game window
set -euo pipefail
here="${0:A:h}/.."
id=$("$here/build/hf-tool" window-id ${2:-})
screencapture -x -o -l "$id" "$1"
