# Voices test with Kokoro-ONNX (light, CPU-only, works on Python 3.13; also runs on GitHub Actions)
import os, subprocess, time, traceback
OUT = "/kaggle/working/out" if os.path.isdir("/kaggle/working") else "out"
os.makedirs(OUT, exist_ok=True)
LOG = open(f"{OUT}/log_voices.txt", "a")
def log(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()
def sh(c):
    log("$", c); r = subprocess.run(c, shell=True, capture_output=True, text=True)
    log(r.stdout[-1500:]); log(r.stderr[-1500:]); return r.returncode
t0 = time.time()
sh("pip -q install kokoro-onnx soundfile 2>&1 | tail -3")
M = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0"
for f in ["kokoro-v1.0.onnx", "voices-v1.0.bin"]:
    if not os.path.exists(f):
        sh(f"wget -q {M}/{f} -O {f}")
LINES = [
    ("kevin", "am_michael", "en-us", "Three months ago I lent Eric fifty thousand. Now he doesn't answer my calls."),
    ("grace", "af_heart", "en-us", "Kevin, only lend money you can live without."),
    ("daniel", "bm_george", "en-gb", "Son, in forty years of business, no real boss asked a worker to pay first."),
]
try:
    import soundfile as sf
    from kokoro_onnx import Kokoro
    k = Kokoro("kokoro-v1.0.onnx", "voices-v1.0.bin")
    for name, voice, lang, text in LINES:
        samples, sr = k.create(text, voice=voice, speed=1.0, lang=lang)
        sf.write(f"{OUT}/{name}_line1.wav", samples, sr)
        log("voice", name, round(len(samples) / sr, 1), "s")
except Exception:
    log("VOICE ERROR", traceback.format_exc())
log("VOICES DONE in", round(time.time() - t0), "s")
