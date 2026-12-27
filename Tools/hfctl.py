#!/usr/bin/env python3
"""Drives a running game started with --automation <socket>.

usage: hfctl.py <socket> "command" ["command" ...]
"""
import socket
import sys

s = socket.socket(socket.AF_UNIX)
s.settimeout(120)
s.connect(sys.argv[1])
f = s.makefile("rw")
bad = False
for c in sys.argv[2:]:
    f.write(c + "\n")
    f.flush()
    r = f.readline().rstrip("\n")
    print(r)
    bad |= r.startswith("error") or not r
sys.exit(bad)
