# Stage 2 test: Kevin talks (portrait -> voice -> InfiniteTalk lip-sync), all on Kaggle's free GPU.
# Uses InfiniteTalk's compressed (int8 + speed LoRA) model so it fits Kaggle's disk and memory.
import subprocess, os, sys, time, json, traceback, glob, shutil
OUT = "/kaggle/working/out"; os.makedirs(OUT, exist_ok=True)
W = "/kaggle/temp" if os.path.isdir("/kaggle/temp") else "/tmp/work"; os.makedirs(W, exist_ok=True)  # big temporary disk (not saved as output)
LOG = open(f"{OUT}/log2.txt", "a")
def log(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()
def sh(c, tail=1500):
    log("$", c); r = subprocess.run(c, shell=True, capture_output=True, text=True)
    log(r.stdout[-tail:]); log(r.stderr[-tail:]); return r.returncode
t0 = time.time()
def step(name): log(f"\n===== {name}  (+{round(time.time()-t0)}s) =====")

step("environment")
sh("nvidia-smi --query-gpu=name,memory.total --format=csv; python -V")
sh("python -c 'import torch;print(torch.__version__, torch.version.cuda)'")
sh(f"df -h / /kaggle/working {W} | tail -3; free -g | head -2")

step("1. portrait of Kevin (RealVisXL)")
PORTRAIT = f"{OUT}/kevin.png"
try:
    import torch
    from diffusers import StableDiffusionXLPipeline
    pipe = StableDiffusionXLPipeline.from_pretrained("SG161222/RealVisXL_V5.0", torch_dtype=torch.float16, use_safetensors=True, cache_dir=f"{W}/hf").to("cuda")
    prompt = ("photo of a young African man, 24 years old, short black hair, light stubble, slim, wearing a green hoodie, "
              "sad thoughtful expression, looking at the camera, upper body, sitting in a small living room in the evening, "
              "warm lamp light, 50mm lens, photorealistic, natural skin texture")
    neg = "cartoon, anime, painting, 3d render, deformed face, blurry, extra fingers, text, watermark, logo"
    g = torch.Generator("cuda").manual_seed(11)
    img = pipe(prompt, negative_prompt=neg, width=832, height=1216, num_inference_steps=28, guidance_scale=5.0, generator=g).images[0]
    img.save(PORTRAIT); log("portrait saved")
    del pipe; torch.cuda.empty_cache()
    shutil.rmtree(f"{W}/hf", ignore_errors=True)
except Exception:
    log("PORTRAIT ERROR", traceback.format_exc())

step("2. Kevin's voice (Kokoro)")
VOICE = f"{OUT}/kevin_line1.wav"
sh("apt-get -qq update >/dev/null 2>&1; apt-get -qq -y install espeak-ng >/dev/null 2>&1")
sh("pip -q install kokoro soundfile 'misaki[en]' 2>&1 | tail -2")
try:
    import numpy as np, soundfile as sf
    from kokoro import KPipeline
    kp = KPipeline(lang_code="a")
    parts = [a for _, _, a in kp("Three months ago I lent Eric fifty thousand. Now he doesn't answer my calls.", voice="am_michael")]
    audio = np.concatenate([p.cpu().numpy() if hasattr(p, "cpu") else np.asarray(p) for p in parts])
    sf.write(VOICE, audio, 24000); log("voice seconds:", round(len(audio) / 24000, 1))
except Exception:
    log("VOICE ERROR", traceback.format_exc())

step("3. install InfiniteTalk")
os.chdir(W)
sh("git clone -q https://github.com/MeiGen-AI/InfiniteTalk")
os.chdir(f"{W}/InfiniteTalk")
# requirements without the heavy/unneeded ones (gradio, xfuser, dashscope)
sh("grep -viE 'gradio|xfuser|dashscope' requirements.txt > req2.txt; pip -q install -r req2.txt 2>&1 | tail -5", tail=3000)
sh("pip -q install librosa pyloudnorm 2>&1 | tail -2")
# xformers matching the installed torch (no torch reinstall)
sh("pip -q install xformers --no-deps 2>&1 | tail -2; python -c 'import xformers.ops;print(\"xformers ok\")'")
# use the single fp8 T5 file for both int8/fp8 modes
sh("sed -i 's/f\"t5_{quant}.safetensors\"/\"t5_fp8.safetensors\"/; s/f\"t5_map_{quant}.json\"/\"t5_map_fp8.json\"/' wan/modules/t5.py; grep -n 't5_fp8\\|t5_map_fp8' wan/modules/t5.py")

step("4. download compact models (~32 GB)")
sh("pip -q install -U 'huggingface_hub[hf_transfer]' 2>&1 | tail -1")
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
from huggingface_hub import hf_hub_download, snapshot_download
WAN = f"{W}/weights/Wan2.1-I2V-14B-480P"
try:
    snapshot_download("Wan-AI/Wan2.1-I2V-14B-480P", local_dir=WAN,
                      allow_patterns=["config.json", "Wan2.1_VAE.pth", "models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth",
                                      "google/umt5-xxl/*", "xlm-roberta-large/*"])
    snapshot_download("TencentGameMate/chinese-wav2vec2-base", local_dir=f"{W}/weights/chinese-wav2vec2-base")
    hf_hub_download("TencentGameMate/chinese-wav2vec2-base", "model.safetensors", revision="refs/pr/1", local_dir=f"{W}/weights/chinese-wav2vec2-base")
    for f in ["quant_models/infinitetalk_single_int8_lora.safetensors", "quant_models/infinitetalk_single_int8_lora.json",
              "quant_models/t5_fp8.safetensors", "quant_models/t5_map_fp8.json", "single/infinitetalk.safetensors"]:
        if f.startswith("single/"):
            continue  # not needed in quant mode (kept here for reference)
        hf_hub_download("MeiGen-AI/InfiniteTalk", f, local_dir=f"{W}/weights/InfiniteTalk")
    log("downloads done")
except Exception:
    log("DOWNLOAD ERROR", traceback.format_exc())
sh(f"du -sh {W}/weights/*; df -h {W} | tail -1")

step("5. make Kevin talk")
json.dump({"prompt": "A young African man in a green hoodie sits in a small living room in the evening, warm lamp light, "
                     "talking to the camera with a sad, worried face, natural small head movements.",
           "cond_video": PORTRAIT, "cond_audio": {"person1": VOICE}}, open("kevin.json", "w"))
cmd = ("python generate_infinitetalk.py"
       f" --ckpt_dir {WAN} --wav2vec_dir {W}/weights/chinese-wav2vec2-base"
       f" --infinitetalk_dir {W}/weights/InfiniteTalk/single/infinitetalk.safetensors"
       f" --quant int8 --quant_dir {W}/weights/InfiniteTalk/quant_models/infinitetalk_single_int8_lora.safetensors"
       " --input_json kevin.json --size infinitetalk-480 --sample_steps 8 --sample_text_guide_scale 1.0"
       " --sample_audio_guide_scale 2.0 --sample_shift 2 --mode streaming --motion_frame 9"
       f" --num_persistent_param_in_dit 0 --save_file {OUT}/kevin_talk")
rc = sh(cmd + " 2>&1 | tail -60", tail=6000)
log("generate exit code", rc)
sh(f"ls -la {OUT}")
log("STAGE2 DONE in", round(time.time() - t0), "s")
