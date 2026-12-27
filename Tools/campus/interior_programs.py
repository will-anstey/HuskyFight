"""Room programmes: which rooms fill the space along the corridors, by kind of building."""
from interior_layout import Spec

S = Spec
CLASS = S("classroom", 66, 6.8, 11.5)
SEM = S("seminar", 34, 4.6, 8.0)
LECT = S("lecture", 135, 10, 17)
COMP = S("complab", 60, 6.5, 11)
LAB = S("lab", 84, 7.2, 13)
SUPPORT = S("lab", 34, 4.2, 6.5, name="Instrument Room", opts={"small": True})
SUITE = S("suite", 92, 8.2, 14)
OFF = S("office", 15, 2.8, 4.2)
CONF = S("conference", 28, 4.4, 7, style="glass")
COPY = S("copy", 12, 2.4, 3.6)
STO = S("storage", 10, 1.8, 4)
REST = S("restrooms", 44, 6.0, 8.4)
LOUNGE = S("lounge", 40, 5, 9, open=True, name="Lounge")
STUDY = S("study", 36, 4.6, 8, style="glass", name="Study Room")
STUDIO = S("studio", 80, 7, 13)
DBL = S("dorm", 23, 3.6, 4.5)
QUAD = S("dorm", 36, 4.4, 6.0, opts={"beds": 4})
SINGLE = S("dorm", 13, 2.7, 3.4, opts={"beds": 1})
PAIR = S("pair", 44, 6.4, 8.4)                                 # two rooms with a bathroom between them
APT1 = S("apartment", 54, 6.6, 8.8)
APT2 = S("apartment", 80, 9.6, 12.5)
STU = S("apartment", 30, 3.9, 5.0, name="Studio")
KITCH = S("lounge", 34, 4.5, 7, name="Common Room", style="glass", opts={"kitchen": True})
LAUNDRY = S("laundry", 24, 3.6, 5.5, name="Laundry")
MECH = S("mech", 24, 3.0, 7.0)


class Fill:
    """Repeats a pattern of rooms, chosen by how deep the space beside the corridor is."""

    def __init__(self, deep, mid=None, shallow=None, huge=None, shift=0):
        self.deep, self.mid, self.shallow, self.huge = deep, mid or [OFF], shallow or [STO], huge or [LECT, LAB]
        self.i = {}
        self.shift = shift

    def __call__(self, cell, rem):
        D = cell.depth
        k = "huge" if D > 11.8 else "deep" if D >= 5.7 else "mid" if D >= 2.9 else "shallow"
        lst = getattr(self, k)
        key = (k, cell.n[0] + 2 * cell.n[1] > 0)
        i = self.i.get(key, self.shift if key[1] else self.shift + len(lst) // 2)
        for t in range(len(lst)):
            s = lst[(i + t) % len(lst)]
            if s.lo <= rem * 1.12 or t == len(lst) - 1:
                self.i[key] = i + t + 1
                return s.copy()
        return None


def teaching(shift=0):
    return Fill([CLASS, CLASS, SEM, SUITE, CLASS], [OFF, OFF, OFF, SEM, COPY, OFF], [STO], [LECT, CLASS, LECT, LAB], shift)


def departments(shift=0):
    return Fill([SUITE, SUITE, SEM, CLASS, SUITE], [OFF, OFF, OFF, OFF, CONF, OFF, COPY], [STO], [SUITE, CLASS, LAB], shift)


def labs(shift=0):
    return Fill([LAB, SUPPORT, LAB, SUITE, LAB], [OFF, OFF, OFF, SUPPORT, OFF], [STO], [LAB, LAB, LECT], shift)


READ = S("study", 120, 8.0, 15, name="Silent Reading Room", style="glass")
GROUP = S("seminar", 20, 3.3, 5.0, name="Group Study", style="glass")
BOOKS = S("stacks", 130, 8.5, 18, name="Stacks")
PCS = S("complab", 90, 7.5, 13, name="Computer Commons", style="glass")
LOCK = S("locker", 70, 7.0, 12, name="Locker Room")
FIT = S("fitness", 130, 9.0, 18, name="Exercise Room", style="glass")
DANCE = S("dance", 110, 8.5, 14, name="Studio", style="glass")
COURT = S("gym", 480, 18.0, 34, name="Court")
GAMES = S("lounge", 90, 8.0, 14, name="Game Room", style="glass")
READING = S("study", 60, 6.5, 12, name="Study Lounge", style="glass")
MUSIC = S("music", 22, 3.4, 5.0, name="Practice Room")


def library(shift=0):
    return Fill([GROUP, READ, GROUP, BOOKS, GROUP, PCS], [GROUP, GROUP, OFF, GROUP], [STO], [BOOKS, READ, BOOKS, PCS], shift)


def sports(shift=0):
    return Fill([LOCK, FIT, OFF, DANCE, LOCK, OFF], [OFF, OFF, STO, OFF], [STO], [COURT, FIT, COURT, DANCE], shift)


def commons(shift=0):
    return Fill([READING, KITCH, MUSIC, GAMES, READING, FIT, LAUNDRY], [STUDY, MUSIC, STO, STUDY], [STO], [GAMES, FIT, READING, DANCE], shift)


def dorms(shift=0):
    return Fill([DBL], [SINGLE], [STO], [QUAD, DBL], shift)


def pairs(shift=0):
    """Rooms that share a bathroom with the next one; single rooms where the space is too shallow for that."""
    rest = dorms(shift)
    return lambda cell, rem: PAIR.copy() if cell.depth >= 5.2 and rem >= 5.9 else rest(cell, rem)


def apartments(shift=0):
    return Fill([APT2, APT1, APT2], [STU], [STO], [APT2, APT1], shift)


def offices(shift=0):
    return Fill([SUITE, SUITE, CONF, SUITE], [OFF, OFF, CONF, OFF, OFF, COPY], [STO], [SUITE, SUITE], shift)
