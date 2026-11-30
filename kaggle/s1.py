# Stage 1 test: character portraits (RealVisXL, SDXL) + voices (Kokoro)
import subprocess, os, sys, time, json, traceback
OUT = "/kaggle/working/out"; os.makedirs(OUT, exist_ok=True)
LOG = open(f"{OUT}/log.txt", "a")
def log(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()
def sh(c):
    log("$", c); r = subprocess.run(c, shell=True, capture_output=True, text=True)
    log(r.stdout[-1500:]); log(r.stderr[-1500:]); return r.returncode
t0 = time.time()
sh("nvidia-smi --query-gpu=name,memory.total --format=csv")
sh("python -V; pip list 2>/dev/null | grep -iE '^(torch|numpy|diffusers|transformers|accelerate|librosa|opencv-python) '")
sh("df -h /kaggle/working /tmp | tail -2; free -g | head -2")
sh("apt-get -qq update >/dev/null 2>&1; apt-get -qq -y install espeak-ng >/dev/null 2>&1; which espeak-ng")
sh("pip -q install kokoro soundfile 'misaki[en]' 2>&1 | tail -3")

PORTRAITS = {
 "kevin": "photo of a young African man, 24 years old, short black hair, light stubble, slim, wearing a green hoodie, friendly expression, looking at the camera, head and shoulders, simple living room background, soft window light, 85mm lens, photorealistic, natural skin texture",
 "grace": "photo of an African woman, 29 years old, braided hair tied up, small gold earrings, mustard yellow blouse, confident warm smile, looking at the camera, head and shoulders, simple living room background, soft window light, 85mm lens, photorealistic, natural skin texture",
 "daniel": "photo of an older African man, 60 years old, short grey hair and grey beard, round glasses, navy shirt, kind eyes, looking at the camera, head and shoulders, simple living room background, soft window light, 85mm lens, photorealistic, natural skin texture",
}
NEG = "cartoon, anime, painting, 3d render, deformed face, blurry, extra fingers, text, watermark, logo"
try:
    import torch
    from diffusers import StableDiffusionXLPipeline
    GPU = torch.cuda.is_available()
    DEV, DT = ("cuda", torch.float16) if GPU else ("cpu", torch.float32)
    SEEDS, STEPS = ((11, 22), 28) if GPU else ((11,), 20)   # CPU is slow: 1 portrait each
    log("device:", DEV)
    try:
        pipe = StableDiffusionXLPipeline.from_pretrained("SG161222/RealVisXL_V5.0", torch_dtype=DT, variant="fp16" if GPU else None, use_safetensors=True)
    except Exception as e:
        log("fp16 variant missing, loading default:", e)
        pipe = StableDiffusionXLPipeline.from_pretrained("SG161222/RealVisXL_V5.0", torch_dtype=DT, use_safetensors=True)
    pipe = pipe.to(DEV)
    for name, prompt in PORTRAITS.items():
        for seed in SEEDS:
            g = torch.Generator(DEV).manual_seed(seed)
            img = pipe(prompt, negative_prompt=NEG, width=832, height=1216, num_inference_steps=STEPS, guidance_scale=5.0, generator=g).images[0]
            img.save(f"{OUT}/{name}_{seed}.png"); log("saved", name, seed, round(time.time() - t0), "s")
    del pipe; torch.cuda.empty_cache()
except Exception:
    log("PORTRAIT ERROR", traceback.format_exc())

LINES = [
 ("kevin", "a", "am_michael", "Three months ago I lent Eric fifty thousand. Now he doesn't answer my calls."),
 ("grace", "a", "af_heart", "Kevin, only lend money you can live without."),
 ("daniel", "b", "bm_george", "Son, in forty years of business, no real boss asked a worker to pay first."),
]
try:
    import numpy as np, soundfile as sf
    from kokoro import KPipeline
    pipes = {}
    for name, lang, voice, text in LINES:
        if lang not in pipes: pipes[lang] = KPipeline(lang_code=lang)
        parts = [a for _, _, a in pipes[lang](text, voice=voice)]
        audio = np.concatenate([p.cpu().numpy() if hasattr(p, "cpu") else np.asarray(p) for p in parts])
        sf.write(f"{OUT}/{name}_line1.wav", audio, 24000); log("voice", name, round(len(audio) / 24000, 1), "s audio")
except Exception:
    log("VOICE ERROR", traceback.format_exc())

# small preview sheet so results can be checked quickly
try:
    from PIL import Image
    ims = [Image.open(f"{OUT}/{n}_{s}.png").resize((208, 304)) for n in PORTRAITS for s in (11, 22) if os.path.exists(f"{OUT}/{n}_{s}.png")]
    if ims:
        sheet = Image.new("RGB", (208 * len(ims), 304), "white")
        for i, im in enumerate(ims): sheet.paste(im, (208 * i, 0))
        sheet.save(f"{OUT}/preview.jpg", quality=80)
except Exception:
    log("PREVIEW ERROR", traceback.format_exc())
log("STAGE1 DONE in", round(time.time() - t0), "s")
