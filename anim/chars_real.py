"""More realistic adult characters (same animation parameters as chars.py)."""
import numpy as np
from chars import rx, ry, rz, DEFAULT

def mix(c, k): return tuple(int(min(255, x * k)) for x in c)

class RealCharacter:
    def __init__(self, name, skin, top, bottom, shoes, hair, hair_col=(22, 18, 18), sleeves="long",
                 extra=None, scale=1.0, female=False):
        self.name, self.skin, self.top, self.bottom, self.shoes = name, skin, top, bottom, shoes
        self.hair, self.hair_col, self.sleeves, self.extra, self.s, self.f = hair, hair_col, sleeves, extra or {}, scale, female
        self.head_world = np.zeros(3)

    def draw(self, R, p):
        q = dict(DEFAULT); q.update(p); s = self.s
        oid = R.new_id() + 1000
        base = np.array([q["x"], q["lift"], q["z"]]); Ry = ry(q["yaw"])
        W = lambda v: base + Ry @ (np.asarray(v, float) * s)
        hip_y = 0.93 + q["bob"]; pelvis = np.array([0, hip_y, 0])
        Rsp = ry(q["twist"]) @ rx(q["lean"])
        chest = pelvis + Rsp @ np.array([0, 0.43, 0]); neck = pelvis + Rsp @ np.array([0, 0.56, 0])
        sk, sp = self.skin, dict(spec=0.12, rim=0.18)
        hw = 0.075 if not self.f else 0.085
        # legs
        for i, side in enumerate((-1, 1)):
            hp, kb = q["legs"][i]
            hip = pelvis + np.array([hw * side, -0.03, 0])
            knee = hip + rx(-hp) @ np.array([0, -0.44, 0])
            ankle = knee + rx(-hp + kb) @ np.array([0, -0.43, 0])
            fwd = rx(-hp + kb) @ np.array([0, 0, 1])
            R.capsule(W(hip), W(knee), 0.085, 0.064, self.bottom, oid, **sp)
            R.capsule(W(knee), W(ankle), 0.062, 0.045, self.bottom, oid, **sp)
            heel = ankle + np.array([0, -0.035, -0.03]); toe = heel + fwd * 0.2 + np.array([0, 0.005, 0])
            R.capsule(W(heel), W(toe), 0.045, 0.04, self.shoes, oid, spec=0.3)
            R.capsule(W(heel + [0, -0.03, 0]), W(toe + [0, -0.028, 0.01]), 0.022, 0.02, (235, 235, 230), oid)   # sole
        # hips + torso
        R.capsule(W(pelvis + [-hw * 0.6, 0.01, 0]), W(pelvis + [hw * 0.6, 0.01, 0]), 0.105, 0.105, self.bottom, oid, **sp)
        waist = pelvis + Rsp @ np.array([0, 0.16, 0])
        R.capsule(W(pelvis + Rsp @ np.array([0, 0.06, 0])), W(waist), 0.135, 0.13 if not self.f else 0.115, self.top, oid, **sp)
        R.capsule(W(waist), W(chest + Rsp @ np.array([0, -0.04, 0])), 0.13 if not self.f else 0.115, 0.155, self.top, oid, **sp)
        for side in (-1, 1):   # chest/shoulder mass
            R.capsule(W(chest + Rsp @ np.array([0.05 * side, -0.05, 0.0])), W(chest + Rsp @ np.array([0.15 * side, -0.015, 0])), 0.1, 0.068, self.top, oid, **sp)
        if self.extra.get("hood"):
            R.capsule(W(neck + Rsp @ np.array([-0.09, -0.06, -0.07])), W(neck + Rsp @ np.array([0.09, -0.06, -0.07])), 0.06, 0.06, self.extra["hood"], oid, **sp)
            for side in (-1, 1):  # hoodie strings
                R.capsule(W(chest + Rsp @ np.array([0.035 * side, 0.0, 0.15])), W(chest + Rsp @ np.array([0.04 * side, -0.16, 0.15])), 0.006, 0.006, (235, 230, 220), oid)
        R.capsule(W(chest + Rsp @ np.array([0, 0.02, 0])), W(neck + Rsp @ np.array([0, 0.06, 0.01])), 0.052, 0.046, sk, oid, **sp)
        # arms + hands with fingers
        for i, side in enumerate((-1, 1)):
            pitch, roll, elbow, *rest = q["arms"][i]; ein = rest[0] if rest else 0.0
            sh = chest + Rsp @ np.array([0.19 * side, -0.015, 0])
            Rup = rx(-pitch) @ rz(roll * side); el = sh + Rup @ np.array([0, -0.29, 0])
            Rfo = Rup @ rx(-elbow) @ rz(-ein * side); wr = el + Rfo @ np.array([0, -0.26, 0])
            sl = self.top if self.sleeves else sk
            R.capsule(W(sh), W(el), 0.07, 0.052, sl, oid, **sp)
            R.capsule(W(el), W(wr), 0.05, 0.036, sl if self.sleeves == "long" else sk, oid, **sp)
            Rw = Ry @ Rfo
            palm = wr + Rfo @ np.array([0, -0.05, 0.0])
            R.capsule(W(wr + Rfo @ np.array([0, -0.01, 0])), W(palm), 0.035, 0.038, sk, oid, **sp)
            for k, off in enumerate((-0.026, -0.009, 0.009, 0.026)):
                a = palm + Rfo @ np.array([off * side, -0.025, 0.006])
                b = a + Rfo @ np.array([off * 0.3 * side, -0.065 + 0.008 * abs(k - 1.5), 0.012])
                R.capsule(W(a), W(b), 0.011, 0.009, sk, oid, **sp)
            th0 = palm + Rfo @ np.array([0.03 * side, 0.0, 0.02])
            R.capsule(W(th0), W(th0 + Rfo @ np.array([0.02 * side, -0.04, 0.03])), 0.012, 0.01, sk, oid, **sp)
        # head
        Rh = Ry @ Rsp @ ry(q["head_yaw"]) @ rx(-q["head_pitch"]) @ rz(q["head_roll"])
        hc = W(neck + Rsp @ np.array([0, 0.115, 0.01])); self.head_world = hc + np.array([0, 0.17 * s, 0])
        Hh = lambda v: hc + Rh @ (np.asarray(v, float) * s)
        R.sphere(Hh((0, 0.022, -0.005)), 0.104 * s, sk, oid, **sp)                 # cranium
        R.capsule(Hh((0, -0.03, 0.02)), Hh((0, -0.072, 0.04)), 0.078, 0.05, sk, oid, **sp)   # jaw/chin
        for side in (-1, 1):
            R.sphere(Hh((0.045 * side, -0.028, 0.03)), 0.05, sk, oid, **sp)      # cheeks
            R.capsule(Hh((0.103 * side, 0.01, -0.005)), Hh((0.103 * side, -0.025, 0.0)), 0.013, 0.011, mix(sk, 0.95), oid)  # ears
        R.capsule(Hh((0, 0.025, 0.094)), Hh((0, -0.012, 0.108)), 0.008, 0.011, sk, oid, **sp)    # nose bridge
        R.sphere(Hh((0, -0.019, 0.106)), 0.013, sk, oid, spec=0.25)                    # nose tip
        for side in (-1, 1): R.sphere(Hh((0.012 * side, -0.024, 0.099)), 0.0085, mix(sk, 0.92), oid)
        # eyes with lids
        lx, ly = q["look"]
        for side in (-1, 1):
            e = np.array([0.034 * side, 0.016, 0.083])
            R.sphere(Hh(e), 0.0165 * s, (238, 236, 230), oid, spec=0.7)
            ir = e + np.array([0.004 * lx, 0.003 * ly, 0.013])
            R.sphere(Hh(ir), 0.0088 * s, (70, 42, 25), oid, spec=0.9)
            R.sphere(Hh(ir + [0, 0, 0.003]), 0.0045 * s, (12, 8, 8), oid, spec=1.0)
            lid_y = 0.026 - 0.016 * q["blink"]
            R.capsule(Hh(e + [-0.019, lid_y - 0.016 + 0.006, 0.004]), Hh(e + [0.019, lid_y - 0.016 + 0.006, 0.004]), 0.011 + 0.004 * q["blink"], 0.011 + 0.004 * q["blink"], mix(sk, 0.97), oid, **sp)
            R.capsule(Hh(e + [-0.017, -0.014, 0.006]), Hh(e + [0.017, -0.014, 0.006]), 0.006, 0.006, mix(sk, 0.97), oid)    # lower lid
            if self.f:
                R.capsule(Hh(e + [-0.018, 0.008 - 0.016 * q["blink"], 0.012]), Hh(e + [0.019, 0.007 - 0.016 * q["blink"], 0.011]), 0.0035, 0.0035, (15, 10, 10), oid)  # lashes
            br = q["brows"]
            R.capsule(Hh(e + [-0.012 * side, 0.026 + 0.008 * br, 0.008]), Hh(e + [0.018 * side, 0.026 - 0.004 * br, 0.002]), 0.0055, 0.0045, self.hair_col, oid)
        # lips + mouth
        sm, mo = q["smile"], q["mouth"]
        lipc = self.extra.get("lips", mix(sk, 0.78))
        cy = -0.047 - 0.004 * mo
        for side in (-1, 1):
            R.capsule(Hh((0, cy + 0.004, 0.1)), Hh((0.024 * side, cy + 0.003 + 0.006 * sm, 0.094)), 0.0058, 0.0042, lipc, oid, spec=0.35)
            R.capsule(Hh((0, cy - 0.008 - 0.016 * mo, 0.098)), Hh((0.022 * side, cy - 0.004 + 0.006 * sm - 0.006 * mo, 0.093)), 0.0068, 0.0042, lipc, oid, spec=0.35)
        if mo > 0.08:
            R.capsule(Hh((-0.016, cy - 0.003 - 0.007 * mo, 0.1)), Hh((0.016, cy - 0.003 - 0.007 * mo, 0.1)), 0.004 + 0.007 * mo, 0.004 + 0.007 * mo, (55, 20, 25), oid)
            if mo > 0.3: R.capsule(Hh((-0.012, cy - 0.001, 0.103)), Hh((0.012, cy - 0.001, 0.103)), 0.003, 0.003, (235, 232, 225), oid)
        self.draw_hair(R, Hh, oid, s)
        if self.extra.get("earrings"):
            for side in (-1, 1): R.sphere(Hh((0.104 * side, -0.04, 0.0)), 0.012 * s, self.extra["earrings"], oid, spec=1.0)
        return hc

    def draw_hair(self, R, Hh, oid, s):
        c = self.hair_col; rng = np.random.default_rng(1)
        if self.hair == "short":
            for th in np.linspace(0.0, 1.35, 11):
                for ph in np.linspace(0, 2 * np.pi, 26, endpoint=False):
                    v = np.array([np.sin(th) * np.cos(ph), np.cos(th), np.sin(th) * np.sin(ph)])
                    if v[2] > 0.25 and v[1] < 0.72: continue
                    if v[1] < -0.05: continue
                    R.sphere(Hh(v * 0.101 + [0, 0.024, -0.005]), (0.017 + 0.003 * rng.random()) * s, c, oid, spec=0.05, rim=0.12)
        elif self.hair == "braids":
            for ph in np.linspace(-1.25, 1.25, 11):
                for th in np.linspace(0.05, 2.1, 16):
                    v = np.array([np.sin(ph) * 0.9, np.cos(th), -np.sin(th)])
                    v[0] *= np.sin(th) * 0.9 + 0.35
                    v = v / np.linalg.norm(v)
                    if v[2] > 0.3 and v[1] < 0.7: continue
                    R.sphere(Hh(v * 0.104 + [0, 0.024, -0.005]), 0.016 * s, c, oid, spec=0.2, rim=0.1)
            R.sphere(Hh((0, 0.115, -0.07)), 0.058 * s, c, oid, spec=0.15)
            R.sphere(Hh((0, 0.15, -0.045)), 0.042 * s, c, oid, spec=0.15)
