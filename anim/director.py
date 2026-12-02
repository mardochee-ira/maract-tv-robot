"""Story file (YAML) + voice lines -> fully animated 3D vertical video.
Usage: python director.py stories/ep001.yaml voices_dir out.mp4 [--fast]"""
import sys, os, json, wave, subprocess, numpy as np, yaml
from multiprocessing import Pool
from PIL import Image, ImageDraw, ImageFont
from engine import Camera, Renderer, cinematic
from room import build_room
from chars import walk, idle, talk_gesture, hands_on_head, point, arms_up, jump, merge, blink_at
from chars_real import RealCharacter

W, H, FPS = 1080, 1920, 30
RW, RH = (540, 960) if os.environ.get("FAST") else (720, 1280)
G, K, WH = (33, 196, 93), (17, 17, 17), (255, 255, 255)
AF = "/usr/share/fonts/truetype/google-fonts/ofl/anton/Anton-Regular.ttf"
if not os.path.exists(AF): AF = os.path.join(os.path.dirname(__file__), "Anton-Regular.ttf")
font = lambda n: ImageFont.truetype(AF, n)

LOOKS = {   # default looks (can be overridden in config/characters.yaml under "look")
    "kevin": dict(skin=(118, 76, 52), top=(38, 150, 78), bottom=(50, 62, 96), shoes=(245, 245, 245), hair="short", extra={"hood": (32, 132, 68)}),
    "grace": dict(skin=(104, 66, 44), top=(214, 163, 48), bottom=(62, 44, 66), shoes=(140, 70, 45), hair="braids", female=True,
                  extra={"earrings": (232, 192, 70), "lips": (118, 58, 50)}),
    "daniel": dict(skin=(96, 64, 46), top=(40, 55, 95), bottom=(90, 80, 70), shoes=(60, 40, 30), hair="short", hair_col=(170, 170, 165),
                   extra={"glasses": True}),
}
MOOD = {"sad": dict(brows=0.9, smile=-0.6, lean=0.08, hp=0.12), "happy": dict(brows=-0.1, smile=0.85, lean=0, hp=-0.05),
        "surprised": dict(brows=0.5, smile=0.1, lean=-0.03, hp=-0.08), "serious": dict(brows=-0.35, smile=-0.1, lean=0.02, hp=0.03),
        "calm": dict(brows=0.0, smile=0.25, lean=0, hp=0.0), "angry": dict(brows=-0.8, smile=-0.5, lean=0.05, hp=0.05)}
DEFAULT_ACT = {"sad": "hands_on_head", "happy": "open_arms", "surprised": "hands_up", "serious": "point", "calm": "explain", "angry": "point"}

def ease(a): a = np.clip(a, 0, 1); return a * a * (3 - 2 * a)
def lerp(a, b, t): return a + (b - a) * t

def wav_env(path, n_frames, start):
    with wave.open(path) as w:
        a = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768; sr = w.getframerate()
    e = np.zeros(n_frames)
    for i in range(n_frames):
        s = int((i / FPS - start) * sr)
        if 0 <= s < len(a): e[i] = np.sqrt(np.mean(a[s:s + sr // FPS] ** 2))
    if (e > 0).any(): e /= np.percentile(e[e > 0], 90) + 1e-9
    out, v = np.zeros(n_frames), 0
    for i in range(n_frames): v = e[i] if e[i] > v else v * 0.55 + e[i] * 0.45; out[i] = min(1, v)
    return out

def wav_len(p):
    with wave.open(p) as w: return w.getnframes() / w.getframerate()

class Plan:
    """Turns the story into a timeline of scenes and lines."""
    def __init__(self, story, chars_cfg, voices_dir):
        self.story = story; self.cast = {}
        for cid, cfg in chars_cfg.items():
            look = dict(LOOKS.get(cid, LOOKS["kevin"])); look.update(cfg.get("look3d", {}) or {})
            look = {k: (tuple(v) if isinstance(v, list) else v) for k, v in look.items()}
            self.cast[cid] = RealCharacter(cfg.get("name", cid.upper()), look["skin"], look["top"], look["bottom"], look["shoes"],
                                           look["hair"], look.get("hair_col", (22, 18, 18)), extra=look.get("extra"), female=look.get("female", False))
        lines = json.load(open(os.path.join(voices_dir, "lines.json")))
        self.scenes = []; t = 0.0; n = 0; prev = set()
        for si, sc in enumerate(story["scenes"]):
            who = sc["characters"]; newcomers = [c for c in who if c not in prev]
            enter = 1.0 if newcomers else 0.25
            ls = []; lt = enter
            for ln in sc["lines"]:
                n += 1; info = next((x for x in lines if x.get("scene") == si + 1 and x["who"] == ln["who"] and x["text"] == ln["text"]), None)
                f = os.path.join(voices_dir, info["file"]) if info else None
                d = wav_len(f) if f and os.path.exists(f) else 2.0
                ls.append(dict(who=ln["who"], text=ln["text"], mood=ln.get("mood", "calm"), act=ln.get("act"), start=lt, dur=d, wav=f))
                lt += d + 0.35
            dur = lt + 0.4
            self.scenes.append(dict(i=si, start=t, dur=dur, who=who, new=newcomers, lines=ls, subtitle=sc.get("subtitle", ""), place=sc.get("place", "")))
            for l in ls:
                l["env"] = wav_env(l["wav"], int(dur * FPS) + 2, l["start"]) if l["wav"] and os.path.exists(l["wav"]) else None
            t += dur; prev = set(who)
        self.end = dict(start=t, dur=2.8)
        self.total = t + self.end["dur"]
        self.all_cast = list(dict.fromkeys(c for s in self.scenes for c in s["who"]))

    def positions(self, who):
        if len(who) == 1: return {who[0]: (0.0, 0.25, 0.05)}
        if len(who) == 2: return {who[0]: (-0.45, 0.25, 0.5), who[1]: (0.5, 0.15, -0.5)}
        xs = np.linspace(-0.9, 0.9, len(who)); return {c: (x, 0.2, -0.3 * np.sign(x)) for c, x in zip(who, xs)}

    def actor_params(self, sc, cid, lt, cam_x):
        x, z, face = self.positions(sc["who"])[cid]
        p = merge(idle(lt + sum(map(ord, cid)) % 7), dict(x=x, z=z, yaw=face, blink=blink_at(lt, sum(map(ord, cid)) % 97)))
        # entrance walk
        if cid in sc["new"] and lt < 1.0:
            side = -1 if x <= 0 else 1; x0 = x + side * 1.0
            return merge(walk(lt), dict(x=lerp(x0, x, ease(lt / 1.0) * 0.2 + lt * 0.8), z=z, yaw=-side * np.pi / 2, blink=0))
        if cid in sc["new"] and lt < 1.35:
            side = -1 if x <= 0 else 1; p["yaw"] = lerp(-side * np.pi / 2, face, ease((lt - 1.0) / 0.35))
        speaking = None
        for l in sc["lines"]:
            if l["who"] == cid and l["start"] - 0.1 <= lt <= l["start"] + l["dur"] + 0.2: speaking = l
        last = None
        for l in sc["lines"]:
            if l["who"] == cid and l["start"] <= lt: last = l
        mood = MOOD.get((speaking or last or {"mood": "calm"})["mood"], MOOD["calm"])
        p.update(brows=mood["brows"], smile=mood["smile"], lean=mood["lean"], head_pitch=mood["hp"])
        if speaking:
            fi = min(int(lt * FPS), len(speaking["env"]) - 1) if speaking["env"] is not None else 0
            m = speaking["env"][fi] if speaking["env"] is not None else 0.5 * (np.sin(lt * 18) > 0)
            act = speaking["act"] or DEFAULT_ACT.get(speaking["mood"], "explain")
            k = (lt - speaking["start"]) / max(0.1, speaking["dur"])
            p = merge(p, talk_gesture(lt, 1.0 if m > 0.12 else 0.4, sum(map(ord, cid)) % 5))
            if act == "hands_on_head" and k > 0.55: p = merge(p, hands_on_head())
            elif act == "point" and k > 0.3: p = merge(p, point(1 if x < 0 else -1, lt))
            elif act == "hands_up" and k < 0.5: p = merge(p, dict(arms=[(1.2, 0.6, 1.6), (1.2, 0.6, 1.6)]))
            elif act == "open_arms": p = merge(p, dict(arms=[(0.6, 0.9, 0.5), (0.6, 0.9, 0.5)]))
            elif act == "jump" and k > 0.4: p = merge(p, jump(lt), arms_up(lt))
            elif act == "wave": p = merge(p, dict(arms=[(0.05, 0.2, 0.25), (0.3, 2.5, 0.6 + 0.4 * np.sin(lt * 10))]))
            p["mouth"] = m
            p["head_yaw"] = p.get("head_yaw", 0) + 0.25 * (-np.sign(x)) * (len(sc["who"]) > 1) * 0.5
        else:
            # listening: look at the speaker, small nods
            for l in sc["lines"]:
                if l["who"] != cid and l["start"] <= lt <= l["start"] + l["dur"]:
                    p["head_pitch"] = p.get("head_pitch", 0) + 0.06 * np.sin(lt * 4.5)
            p["mouth"] = 0
        return p

    def frame_state(self, t):
        for sc in self.scenes:
            if t < sc["start"] + sc["dur"]:
                lt = t - sc["start"]
                spk = next((l for l in sc["lines"] if l["start"] - 0.2 <= lt <= l["start"] + l["dur"] + 0.2), None)
                tx = self.positions(sc["who"])[spk["who"]][0] * 0.12 if spk else 0
                close = spk is not None and len(sc["who"]) > 1 and (sc["lines"].index(spk) % 2 == 1)
                dist = lerp(4.9, 4.3, ease(lt / sc["dur"])) - (0.8 if close else 0)
                cam = Camera((tx + 0.15 * np.sin(t * 0.35), 1.38, dist), (tx, 1.12 if not close else 1.25, 0), RW, RH, 40)
                actors = [(self.cast[c], self.actor_params(sc, c, lt, tx)) for c in sc["who"]]
                return sc, lt, cam, actors, spk
        lt = t - self.end["start"]; cast = self.all_cast[:3]
        xs = np.linspace(-0.55, 0.55, len(cast)) if len(cast) > 1 else [0]
        actors = [(self.cast[c], merge(jump(lt + 0.2 * i, 0.72), arms_up(lt + i), dict(x=x, z=0.3, yaw=-0.15 * x, smile=1, mouth=0.5)))
                  for i, (c, x) in enumerate(zip(cast, xs))]
        return None, lt, Camera((0, 1.2, 5.6), (0, 1.25, 0), RW, RH, 40), actors, None

PLAN = None
def shadow(R, cam, x, z, lift):
    from PIL import ImageFilter
    pts = [tuple(cam.project((x + 0.3 * np.cos(a), 0.0, z + 0.2 * np.sin(a)))[0]) for a in np.linspace(0, 2 * np.pi, 24)]
    m = Image.new("L", (cam.W, cam.H)); ImageDraw.Draw(m).polygon(pts, fill=int(120 / (1 + 3 * lift)))
    a = np.asarray(m.filter(ImageFilter.GaussianBlur(7)), np.float32)[..., None] / 255
    R.color *= (1 - a * (R.ids[..., None] < 1000))

def render(fi):
    t = fi / FPS; sc, lt, cam, actors, spk = PLAN.frame_state(t)
    bc, bd, bi, nid = build_room(cam)
    R = Renderer(cam); R.color[:] = bc; R.depth[:] = bd; R.ids[:] = bi; R.next_id = nid
    for ch, p in actors: shadow(R, cam, p.get("x", 0), p.get("z", 0), p.get("lift", 0))
    heads = []
    for ch, p in actors: ch.draw(R, p); heads.append((ch.name, cam.project(ch.head_world)[0] * (W / RW)))
    focus = np.mean([cam.to_cam(np.array([p.get("x", 0), 1.2, p.get("z", 0)]))[2] * -1 for _, p in actors])
    img = Image.fromarray(cinematic(R, focus=focus, dof=2.2, seed=fi)).resize((W, H), Image.LANCZOS)
    return overlay(img, sc, lt, t, heads, spk)

def tc(d, xy, s, f, fill, stroke=0):
    d.text(xy, s, font=f, fill=fill, anchor="mm", stroke_width=stroke, stroke_fill=K, align="center")

def wrap(text, n=30):
    out, line = [], ""
    for w_ in text.split():
        if len(line) + len(w_) + 1 > n: out.append(line); line = w_
        else: line = (line + " " + w_).strip()
    return "\n".join(out + [line])

def overlay(img, sc, lt, t, heads, spk):
    d = ImageDraw.Draw(img); pop = min(1, lt / 0.18)
    if sc is not None:
        sz = min(1, lt / 0.3)
        for name, (hx, hy) in heads:
            if sz > 0.1 and 0 < hx < W:
                tw, th = int(max(150, 34 * len(name)) * sz), int(66 * sz)
                d.rounded_rectangle((hx - tw // 2, hy - th - 26, hx + tw // 2, hy - 26), 16, fill=G)
                d.polygon([(hx - 13, hy - 26), (hx + 13, hy - 26), (hx, hy - 8)], fill=G)
                if sz > 0.6: tc(d, (hx, hy - 26 - th // 2), name, font(42), WH)
        a = 1.0 if sc["i"] == 0 else (max(0, 1 - lt / 0.5) if sc["i"] == 1 else 0)
        cap = PLAN.story.get("caption", "")
        if a > 0 and cap:
            ov = Image.new("RGBA", img.size, (0, 0, 0, 0)); od = ImageDraw.Draw(ov)
            fs = 76 if len(cap) < 26 else 60
            od.rounded_rectangle((60, 80, 1020, 210), 22, fill=G + (int(255 * a),))
            od.text((540, 145), cap, font=font(fs), fill=K + (int(255 * a),), anchor="mm")
            img = Image.alpha_composite(img.convert("RGBA"), ov).convert("RGB"); d = ImageDraw.Draw(img)
        if spk: tc(d, (540, 1470), "\"" + wrap(spk["text"]) + "\"", font(48), WH, 4)
        tc(d, (540, 1690), sc["subtitle"], font(int(180 * (0.7 + 0.3 * pop))), WH, 14)
    else:
        ov = Image.new("RGBA", img.size, (0, 0, 0, 0)); ImageDraw.Draw(ov).rectangle((0, 0, W, 560), fill=(255, 255, 255, 235))
        img = Image.alpha_composite(img.convert("RGBA"), ov).convert("RGB"); d = ImageDraw.Draw(img)
        tc(d, (540, 150), "FOLLOW", font(int(170 * pop) + 1), K); tc(d, (540, 300), CHANNEL, font(105), G)
        d.rounded_rectangle((220, 395, 860, 515), 60, fill=G); tc(d, (540, 455), "FOLLOW FOR MORE", font(62), WH)
        rng = np.random.default_rng(int(t * 15))
        for _ in range(70):
            x, y = int(rng.integers(0, W)), int((rng.integers(0, H) + lt * 700) % H)
            d.rectangle((x, y, x + 16, y + 9), fill=G if rng.random() < .6 else K)
        tc(d, (540, 1720), "FOLLOW", font(int(180 * (0.7 + 0.3 * pop))), WH, 14)
    d.rectangle((0, 0, W, 14), fill=(60, 60, 60)); d.rectangle((0, 0, int(W * t / PLAN.total), 14), fill=G)
    d.text((W - 28, H - 28), "AI-generated", font=font(30), fill=(235, 235, 235), anchor="rd", stroke_width=2, stroke_fill=(40, 40, 40))
    return img

def build_audio(path):
    SR = 48000; n = int(PLAN.total * SR); mix = np.zeros(n); rng = np.random.default_rng(0)
    def load(p):
        with wave.open(p) as w:
            a = np.frombuffer(w.readframes(w.getnframes()), np.int16) / 32768; sr = w.getframerate()
        return np.interp(np.arange(0, len(a) * SR / sr) * sr / SR, np.arange(len(a)), a)
    def step(at, vol=0.1):
        L = int(0.06 * SR); i = int(at * SR)
        if i >= n: return
        s = np.convolve(rng.normal(0, 1, L) * np.exp(-np.linspace(0, 9, L)) * vol, np.ones(12) / 12, "same"); mix[i:i + L] += s[:n - i]
    for sc in PLAN.scenes:
        for l in sc["lines"]:
            if l["wav"] and os.path.exists(l["wav"]):
                v = load(l["wav"]); i = int((sc["start"] + l["start"]) * SR); mix[i:i + len(v)] += v[:max(0, n - i)]
        if sc["new"]:
            for k in np.arange(0.1, 1.0, 1 / 3.4): step(sc["start"] + k)
        if sc["i"] > 0:
            L = int(0.4 * SR); i = int((sc["start"] - 0.2) * SR); mix[i:i + L] += rng.normal(0, 1, L) * np.hanning(L) * 0.05
    for k in np.arange(PLAN.end["start"] + 0.3, PLAN.total, 0.72): step(k, 0.18)
    tt = np.arange(n) / SR
    pad = sum(np.sin(2 * np.pi * f * tt) for f in (110, 164.8, 220, 277.2)) * 0.011
    beat = np.sin(2 * np.pi * 55 * tt) * np.exp(-((tt * 2) % 1) * 18) * 0.05 * (tt > PLAN.end["start"])
    mix += (pad + beat) * np.minimum(1, tt) * np.minimum(1, (PLAN.total - tt) / 0.8)
    st = np.repeat((np.clip(mix, -1, 1) * 32767).astype(np.int16)[:, None], 2, 1)
    with wave.open(path, "wb") as w: w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR); w.writeframes(st.tobytes())

def init(story_path, voices_dir, chars_path):
    global PLAN, CHANNEL
    story = yaml.safe_load(open(story_path)); chars = yaml.safe_load(open(chars_path))
    CHANNEL = os.environ.get("CHANNEL", "MarAcT_TV")
    PLAN = Plan(story, chars, voices_dir)

if __name__ == "__main__":
    story_path, voices_dir, out = sys.argv[1], sys.argv[2], sys.argv[3]
    chars_path = os.environ.get("CHARS", "config/characters.yaml")
    init(story_path, voices_dir, chars_path)
    N = int(PLAN.total * FPS); print("frames", N, "seconds", round(PLAN.total, 1), flush=True)
    tmp = out + ".v.mp4"
    p = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
                          "-c:v", "libx264", "-preset", "veryfast", "-crf", "21", "-pix_fmt", "yuv420p", tmp], stdin=subprocess.PIPE)
    with Pool(os.cpu_count(), initializer=init, initargs=(story_path, voices_dir, chars_path)) as pool:
        for k, im in enumerate(pool.imap(render, range(N), chunksize=4)):
            p.stdin.write(im.tobytes())
            if k % 150 == 0: print("frame", k, "/", N, flush=True)
    p.stdin.close(); p.wait()
    build_audio(out + ".a.wav")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", tmp, "-i", out + ".a.wav", "-c:v", "copy", "-c:a", "aac", "-b:a", "160k",
                    "-ar", "48000", "-shortest", out], check=True)
    os.remove(tmp); os.remove(out + ".a.wav"); print("DONE", out)
