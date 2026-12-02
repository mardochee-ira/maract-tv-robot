"""3D cartoon characters with a skeleton: walk, talk, gesture, jump, emotions."""
import numpy as np

def rx(a): c, s = np.cos(a), np.sin(a); return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
def ry(a): c, s = np.cos(a), np.sin(a); return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
def rz(a): c, s = np.cos(a), np.sin(a); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])

DEFAULT = dict(x=0.0, z=0.0, yaw=0.0, bob=0.0, lift=0.0, lean=0.0, twist=0.0,
               head_yaw=0.0, head_pitch=0.0, head_roll=0.0,
               legs=[(0.0, 0.0), (0.0, 0.0)],                # (hip pitch, knee bend) for left/right
               arms=[(0.0, 0.25, 0.25), (0.0, 0.25, 0.25)],  # (shoulder pitch fwd, roll out, elbow bend)
               mouth=0.0, smile=0.0, brows=0.0, blink=0.0, look=(0.0, 0.0))

class Character:
    def __init__(self, name, skin, top, bottom, shoes, hair, hair_col=(25, 20, 20), sleeves=True, extra=None, scale=1.0):
        self.name, self.skin, self.top, self.bottom, self.shoes = name, skin, top, bottom, shoes
        self.hair, self.hair_col, self.sleeves, self.extra, self.s = hair, hair_col, sleeves, extra or {}, scale
        self.head_world = np.zeros(3)

    def draw(self, R, p):
        q = dict(DEFAULT); q.update(p); s = self.s
        oid = R.new_id()
        base = np.array([q["x"], q["lift"], q["z"]])
        Ry = ry(q["yaw"])
        W = lambda v: base + Ry @ (np.asarray(v, float) * s)
        hip_y = 0.86 + q["bob"]
        pelvis = np.array([0, hip_y, 0])
        # spine with lean (forward) and twist
        Rsp = ry(q["twist"]) @ rx(q["lean"])
        chest = pelvis + Rsp @ np.array([0, 0.44, 0])
        neck = pelvis + Rsp @ np.array([0, 0.56, 0])
        # ---- legs
        for i, side in enumerate((-1, 1)):
            hp, kb = q["legs"][i]
            hip = pelvis + np.array([0.095 * side, -0.02, 0])
            th = rx(-hp) @ np.array([0, -0.41, 0])
            knee = hip + th
            sh = rx(-hp + kb) @ np.array([0, -0.40, 0])
            ankle = knee + sh
            toe = ankle + rx(-hp + kb) @ np.array([0, 0.0, 0.13]) + np.array([0, -0.01, 0])
            R.capsule(W(hip), W(knee), 0.09, 0.075, self.bottom, oid)
            R.capsule(W(knee), W(ankle), 0.074, 0.062, self.bottom, oid)
            R.capsule(W(ankle), W(toe), 0.058, 0.062, self.shoes, oid)
        # ---- torso
        R.capsule(W(pelvis + np.array([0, 0.02, 0])), W(pelvis + Rsp @ np.array([0, 0.14, 0])), 0.15, 0.165, self.extra.get("belt", self.bottom), oid)
        R.capsule(W(pelvis + Rsp @ np.array([0, 0.16, 0])), W(chest), 0.17, 0.195, self.top, oid)
        if self.extra.get("hood"):
            R.capsule(W(neck + Rsp @ np.array([-0.08, -0.02, -0.09])), W(neck + Rsp @ np.array([0.08, -0.02, -0.09])), 0.07, 0.07, self.extra["hood"], oid)
        R.capsule(W(chest), W(neck + Rsp @ np.array([0, 0.05, 0])), 0.06, 0.055, self.skin, oid)
        # ---- arms
        for i, side in enumerate((-1, 1)):
            pitch, roll, elbow, *rest = q["arms"][i]; ein = rest[0] if rest else 0.0
            sh = chest + Rsp @ np.array([0.215 * side, -0.02, 0])
            Rup = rx(-pitch) @ rz(roll * side)
            el = sh + Rup @ np.array([0, -0.28, 0])
            Rfo = Rup @ rx(-elbow) @ rz(-ein * side)
            hand = el + Rfo @ np.array([0, -0.26, 0])
            sleeve = self.top if self.sleeves else self.skin
            R.capsule(W(sh), W(el), 0.072, 0.06, sleeve, oid)
            R.capsule(W(el), W(hand), 0.058, 0.05, sleeve if self.sleeves == "long" else self.skin, oid)
            R.sphere(W(hand + Rfo @ np.array([0, -0.03, 0])), 0.058, self.skin, oid)
        # ---- head
        Rh = Ry @ Rsp @ ry(q["head_yaw"]) @ rx(-q["head_pitch"]) @ rz(q["head_roll"])
        hc_local = neck + Rsp @ np.array([0, 0.17, 0.0])
        hc = W(hc_local); self.head_world = hc + np.array([0, 0.2 * s, 0])
        H = lambda v: hc + Rh @ (np.asarray(v, float) * s)
        hr = 0.155
        R.sphere(hc, hr * s, self.skin, oid)
        for side in (-1, 1): R.sphere(H((0.148 * side, -0.005, -0.005)), 0.036 * s, self.skin, oid)
        R.sphere(H((0, -0.012, 0.152)), 0.024 * s, self.skin, oid, spec=0.4)      # nose
        # eyes
        lx, ly = q["look"]
        for side in (-1, 1):
            e = np.array([0.056 * side, 0.03, 0.128])
            if q["blink"] > 0.5:
                R.capsule(H(e + [-0.028, 0, 0.012]), H(e + [0.028, 0, 0.012]), 0.008 * s, 0.008 * s, (40, 25, 25), oid)
            else:
                R.sphere(H(e), 0.036 * s, (250, 250, 248), oid, spec=0.5)
                R.sphere(H(e + [0.012 * lx, 0.010 * ly, 0.028]), 0.019 * s, (35, 25, 20), oid, spec=0.9)
        # brows: q["brows"] >0 = worried/sad (inner ends up), <0 = angry
        for side in (-1, 1):
            inner = np.array([0.025 * side, 0.088 + 0.018 * q["brows"], 0.142])
            outer = np.array([0.085 * side, 0.088 - 0.008 * q["brows"], 0.128])
            R.capsule(H(inner), H(outer), 0.010 * s, 0.009 * s, self.hair_col, oid)
        # mouth: smile >0 happy, <0 sad ; mouth = openness 0..1
        sm, mo = q["smile"], q["mouth"]
        mid_y = -0.072 - 0.012 * sm
        l = np.array([-0.045, -0.066 + 0.010 * sm, 0.135]); r_ = np.array([0.045, -0.066 + 0.010 * sm, 0.135])
        m = np.array([0, mid_y, 0.148])
        rad = (0.010 + 0.022 * mo) * s
        R.capsule(H(l), H(m - [0, 0.006 * mo, 0]), 0.009 * s, rad, (95, 30, 35), oid)
        R.capsule(H(m - [0, 0.006 * mo, 0]), H(r_), rad, 0.009 * s, (95, 30, 35), oid)
        if mo > 0.35:
            R.capsule(H(m + [-0.022, 0.012, 0.012]), H(m + [0.022, 0.012, 0.012]), 0.007 * s, 0.007 * s, (245, 245, 240), oid)
        # hair
        self.draw_hair(R, H, oid, s)
        for k, v in self.extra.items():
            if k == "earrings":
                for side in (-1, 1): R.sphere(H((0.15 * side, -0.07, 0.0)), 0.022 * s, v, oid, spec=0.9)
        return hc

    def draw_hair(self, R, H, oid, s):
        c = self.hair_col
        if self.hair == "short":
            for th in np.linspace(0, np.pi * 0.62, 7):
                for ph in np.linspace(0, 2 * np.pi, 16, endpoint=False):
                    v = np.array([np.sin(th) * np.cos(ph), np.cos(th), np.sin(th) * np.sin(ph)])
                    if v[2] > 0.55 and v[1] < 0.75: continue          # keep the forehead free
                    R.sphere(H(v * 0.128), 0.05 * s, c, oid, spec=0.05, rim=0.15)
        elif self.hair == "braids":
            for ph in np.linspace(-np.pi * 0.9, np.pi * 0.9, 9):     # cornrow lines front -> back
                for th in np.linspace(0.15, 1.45, 9):
                    v = np.array([np.sin(ph) * np.sin(th) * 0.9, np.cos(th) * 0.95 + 0.05, np.cos(ph) * np.sin(th) * 0.35 - np.sin(th) * 0.55])
                    v = v / np.linalg.norm(v)
                    R.sphere(H(v * 0.13), 0.04 * s, c, oid, spec=0.15, rim=0.1)
            R.sphere(H((0, 0.15, -0.09)), 0.085 * s, c, oid)       # bun
        elif self.hair == "grey":
            for th in np.linspace(0.2, np.pi * 0.6, 6):
                for ph in np.linspace(0, 2 * np.pi, 14, endpoint=False):
                    v = np.array([np.sin(th) * np.cos(ph), np.cos(th), np.sin(th) * np.sin(ph)])
                    if v[2] > 0.4 and v[1] < 0.8: continue
                    R.sphere(H(v * 0.13), 0.04 * s, c, oid)

# ---------------- animation helpers (return partial param dicts) ----------------
def walk(t, speed=1.0):
    ph = t * 2 * np.pi * 1.7 * speed
    l = (0.45 * np.sin(ph), max(0, 0.75 * np.sin(ph - 1.2)) + 0.05)
    r = (0.45 * np.sin(ph + np.pi), max(0, 0.75 * np.sin(ph + np.pi - 1.2)) + 0.05)
    return dict(legs=[l, r], bob=0.025 * abs(np.cos(ph)) - 0.02,
                arms=[(-0.45 * np.sin(ph), 0.12, 0.35), (-0.45 * np.sin(ph + np.pi), 0.12, 0.35)],
                twist=0.08 * np.sin(ph), head_roll=0.03 * np.sin(ph))

def idle(t, seed=0):
    b = np.sin(t * 2 * np.pi / 3.2 + seed)
    return dict(bob=0.006 * b, arms=[(0.05, 0.18 + 0.02 * b, 0.25), (0.05, 0.18 + 0.02 * b, 0.25)],
                head_pitch=0.02 * np.sin(t * 0.7 + seed), head_yaw=0.06 * np.sin(t * 0.45 + seed),
                legs=[(0.02, 0.04), (-0.02, 0.04)])

def talk_gesture(t, amt, seed=0):
    g = np.sin(t * 3.1 + seed); h = np.sin(t * 2.3 + seed * 2)
    return dict(arms=[(0.55 + 0.35 * g * amt, 0.30, 1.25 + 0.3 * h * amt), (0.45 + 0.3 * h * amt, 0.28, 1.1 + 0.35 * g * amt)],
                head_pitch=0.07 * np.sin(t * 6.0) * amt, head_yaw=0.12 * np.sin(t * 1.3 + seed))

def hands_on_head():
    return dict(arms=[(0.5, 2.6, 1.8, -0.8), (0.5, 2.6, 1.8, -0.8)], head_pitch=0.12)

def point(side=1, t=0):
    a = [(0.05, 0.2, 0.25), (0.05, 0.2, 0.25)]
    a[1 if side > 0 else 0] = (1.45, 0.05, 0.05 + 0.08 * np.sin(t * 7))
    return dict(arms=a)

def arms_up(t):
    w = np.sin(t * 9)
    return dict(arms=[(0.2, 2.7 + 0.15 * w, 0.3), (0.2, 2.7 - 0.15 * w, 0.3)])

def jump(t, period=0.7):
    ph = (t % period) / period
    h = max(0, np.sin(ph * np.pi)) * 0.32
    crouch = 0.15 * max(0, -np.sin(ph * np.pi * 2)) if ph > 0.85 or ph < 0.08 else 0
    leg = 0.25 * (h > 0.02)
    return dict(lift=h, bob=-crouch, legs=[(leg, leg * 1.6), (leg, leg * 1.6)])

def merge(*ds):
    out = {}
    for d in ds:
        for k, v in d.items():
            out[k] = v
    return out

def blink_at(t, seed=0):
    rng = np.random.default_rng(seed); times = np.cumsum(2.3 + 2 * rng.random(40))
    return 1.0 if np.any((t > times) & (t < times + 0.13)) else 0.0
