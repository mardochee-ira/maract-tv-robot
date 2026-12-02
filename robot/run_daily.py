"""MarAcT_TV daily robot (runs on GitHub Actions, free).
1 pick next story -> 2 voices (Kokoro) -> 3 animated 3D video -> 4 post to YouTube / Instagram / Facebook -> 5 remember.
Every step has a backup; one platform failing never stops the others."""
import os, sys, json, glob, subprocess, traceback, datetime, time
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
STATE = "state/posted.json"
LOG = []
def log(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.append(s)
def run(cmd, **kw):
    log("$", cmd); r = subprocess.run(cmd, shell=True, **kw); return r.returncode

def load_state():
    return json.load(open(STATE)) if os.path.exists(STATE) else {"posted": [], "history": []}

def pick_story(state):
    """Main: next story from the bank. Backup 1: write a new one with a free AI. Backup 2: re-run the oldest story."""
    bank = sorted(glob.glob("stories/ep*.yaml"))
    for f in bank:
        sid = os.path.basename(f)[:-5]
        if sid not in state["posted"]: return sid, f
    log("story bank empty -> trying to write a new story with a free AI")
    try:
        from write_story import write_new_story
        f = write_new_story(len(bank) + 1)
        if f: return os.path.basename(f)[:-5], f
    except Exception: log("AI story failed", traceback.format_exc())
    if bank:
        log("backup: re-using the oldest story"); f = bank[0]; return os.path.basename(f)[:-5], f
    raise SystemExit("no story available")

def make_video(sid, f):
    """Main: full 3D animation. Backup: same engine at lower quality (faster)."""
    if run(f"python kaggle/ep_voices.py {sid}") != 0: log("voices step returned an error")
    vdir = f"out/{sid}"
    if not os.path.exists(f"{vdir}/lines.json"): raise RuntimeError("no voices were made")
    mp4 = f"out/{sid}.mp4"
    env = dict(os.environ, CHARS="config/characters.yaml", CHANNEL=CFG.get("channel_name", "MarAcT_TV"))
    rc = subprocess.run(["python", "anim/director.py", f, vdir, mp4], env=env).returncode
    if rc != 0 or not os.path.exists(mp4):
        log("render failed -> backup render at lower quality")
        env["FAST"] = "1"
        subprocess.run(["python", "anim/director.py", f, vdir, mp4], env=env)
    if not os.path.exists(mp4): raise RuntimeError("video was not made")
    return mp4

def title_and_text(story):
    title = f"{story.get('title', 'Life Lesson')} | {story.get('series', 'Life Lessons')} #Shorts"
    lesson = story.get("lesson", "")
    desc = (f"{lesson}\n\nA short animated story from {CFG.get('channel_name', 'MarAcT_TV')}. New lesson every day!\n"
            "This video is AI-generated (animation and voices).\n#Shorts #LifeLessons #animation #story")
    return title[:100], desc

def post_all(mp4, story):
    title, desc = title_and_text(story); res = {}
    plat = CFG.get("platforms", {})
    if plat.get("youtube", True):
        try:
            from youtube import upload as yt_upload
            res["youtube"] = yt_upload(mp4, title, desc)
        except Exception as e: res["youtube"] = f"FAILED: {e}"; log(traceback.format_exc())
    if plat.get("instagram", True) or plat.get("facebook", True):
        try:
            from meta import post as meta_post
            res.update(meta_post(mp4, f"{title}\n\n{desc}", instagram=plat.get("instagram", True), facebook=plat.get("facebook", True)))
        except Exception as e: res["meta"] = f"FAILED: {e}"; log(traceback.format_exc())
    return res

CFG = yaml.safe_load(open("config/schedule.yaml"))

if __name__ == "__main__":
    sys.path.insert(0, os.path.join(ROOT, "robot"))
    state = load_state()
    today = datetime.datetime.utcnow().strftime("%Y-%m-%d")
    done_today = sum(1 for h in state["history"] if h.get("date") == today and h.get("ok"))
    if done_today >= int(CFG.get("videos_per_day", 3)) and os.environ.get("FORCE") != "1":
        log("daily limit reached, nothing to do"); sys.exit(0)
    sid, f = pick_story(state)
    log("story:", sid)
    story = yaml.safe_load(open(f))
    entry = {"date": today, "time": datetime.datetime.utcnow().strftime("%H:%M"), "story": sid}
    try:
        mp4 = make_video(sid, f)
        entry["results"] = post_all(mp4, story) if os.environ.get("NO_POST") != "1" else {"note": "test run, not posted"}
        entry["ok"] = any(isinstance(v, str) and v.startswith("http") for v in entry["results"].values()) or os.environ.get("NO_POST") == "1"
    except Exception as e:
        entry["ok"] = False; entry["error"] = str(e); log(traceback.format_exc())
    if entry.get("ok") and os.environ.get("NO_POST") != "1": state["posted"].append(sid)
    state["history"].append(entry); state["history"] = state["history"][-200:]
    os.makedirs("state", exist_ok=True); json.dump(state, open(STATE, "w"), indent=1)
    with open(os.environ.get("GITHUB_STEP_SUMMARY", "/dev/null"), "a") as fh:
        fh.write(f"### {sid}\n```\n{json.dumps(entry, indent=1)}\n```\n")
    log("RESULT", json.dumps(entry))
