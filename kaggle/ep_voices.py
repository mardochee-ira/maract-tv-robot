# Make every voice line of one episode (Kokoro-ONNX, CPU). Usage: python ep_voices.py ep001
import os, sys, subprocess, json, traceback
EP = sys.argv[1] if len(sys.argv) > 1 else "ep001"
RAW = "https://raw.githubusercontent.com/mardochee-ira/maract-tv-robot/main"
OUT = ("/kaggle/working/out" if os.path.isdir("/kaggle/working") else "out") + f"/{EP}"
os.makedirs(OUT, exist_ok=True)
def sh(c): print("$", c, flush=True); subprocess.run(c, shell=True)
sh("pip -q install kokoro-onnx soundfile pyyaml 2>&1 | tail -2")
M = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0"
for f in ["kokoro-v1.0.onnx", "voices-v1.0.bin"]:
    if not os.path.exists(f): sh(f"wget -q {M}/{f} -O {f}")
if os.path.exists(f"stories/{EP}.yaml"):
    import shutil; shutil.copy(f"stories/{EP}.yaml", "story.yaml"); shutil.copy("config/characters.yaml", "chars.yaml")
else:
    sh(f"wget -q {RAW}/stories/{EP}.yaml -O story.yaml; wget -q {RAW}/config/characters.yaml -O chars.yaml")
import yaml, soundfile as sf
from kokoro_onnx import Kokoro
story, chars = yaml.safe_load(open("story.yaml")), yaml.safe_load(open("chars.yaml"))
k = Kokoro("kokoro-v1.0.onnx", "voices-v1.0.bin")
lines = []
n = 0
for si, sc in enumerate(story["scenes"]):
    for ln in sc["lines"]:
        n += 1
        v = chars[ln["who"]]["voice"]
        lang = "en-gb" if v.startswith("b") else "en-us"
        try:
            a, sr = k.create(ln["text"], voice=v, speed=1.0, lang=lang)
            name = f"{n:02d}_s{si+1}_{ln['who']}.wav"
            sf.write(f"{OUT}/{name}", a, sr)
            lines.append({"file": name, "scene": si + 1, "who": ln["who"], "text": ln["text"], "seconds": round(len(a) / sr, 2)})
            print("ok", name, round(len(a) / sr, 2), flush=True)
        except Exception:
            print("ERROR", traceback.format_exc(), flush=True)
json.dump(lines, open(f"{OUT}/lines.json", "w"), indent=1)
print("EP VOICES DONE", len(lines))
