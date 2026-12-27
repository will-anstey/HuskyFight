"""Where a point lies on a body, from the joints alone. Used while modelling and again while painting."""
import numpy as np


class Places:
    j = {}

    def along(self, bone, end, points):
        """Position 0..1 along a bone and distance from its axis."""
        a, b = self.j[bone], self.j[end]
        d = b - a
        t = (np.asarray(points) - a) @ d / (d @ d)
        return t, np.linalg.norm(points - (a + np.outer(np.clip(t, 0, 1), d)), axis=1)

    def arm(self, points, side="r"):
        """0 at the shoulder, 1 at the elbow, 2 at the wrist, 3 at the knuckles."""
        return self._limb(points, [f"{n}_{side}" for n in ("upperarm", "forearm", "hand", "middle1")])

    def leg(self, points, side="r"):
        """0 at the hip, 1 at the knee, 2 at the ankle."""
        return self._limb(points, [f"{n}_{side}" for n in ("thigh", "shin", "foot")])

    def _limb(self, points, names):
        points = np.asarray(points, float)
        best, out = np.full(len(points), 1e9), np.zeros(len(points))
        for i in range(len(names) - 1):
            a, b = self.j[names[i]], self.j[names[i + 1]]
            d = b - a
            t = (points - a) @ d / (d @ d)
            lo, hi = (-1.0 if i == 0 else 0.0), (2.0 if i == len(names) - 2 else 1.0)
            tc = np.clip(t, lo, hi)
            r = np.linalg.norm(points - (a + tc[:, None] * d), axis=1)
            m = r < best
            best[m], out[m] = r[m], i + tc[m]
        return out

    def foot_frame(self):
        """Origin on the floor below the right ankle and the directions to the side, forward and up."""
        a, t = self.j["foot_r"], self.j["toes_r"]
        f = np.array([t[0] - a[0], t[1] - a[1], 0.0])
        f /= np.linalg.norm(f)
        return np.array([a[0], a[1], 0.0]), np.stack([[f[1], -f[0], 0], f, [0, 0, 1.0]])
