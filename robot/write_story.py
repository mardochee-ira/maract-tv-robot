"""Backup story writer: asks a free AI (Gemini, then Groq) for a new episode in our exact format.
Keys (optional GitHub secrets): GEMINI_API_KEY, GROQ_API_KEY."""
import os, json, re, requests, yaml

PROMPT = """Write ONE new short animated episode for the series "Life Lessons" (English, for young adults in Africa).
Characters you may use (ids): kevin (young hustler, 24, too trusting), grace (his smart big sister, 29), daniel (wise retired businessman, 60).
Rules: 3 or 4 scenes, total speech about 25 seconds, each line under 16 words, one clear practical lesson about money, work, time or friendship.
Moods allowed: sad, happy, surprised, serious, calm, angry. Optional act: hands_on_head, point, open_arms, hands_up, wave, jump.
Return ONLY YAML in exactly this structure:
id: {id}
series: Life Lessons
title: <short title>
lesson: <one sentence>
caption: "<UPPERCASE HOOK, max 28 characters>"
scenes:
  - place: "<short place>"
    characters: [kevin]
    subtitle: <ONE UPPERCASE WORD>
    lines:
      - {{who: kevin, mood: sad, text: "<line>"}}
"""

def ask_gemini(p):
    k = os.environ.get("GEMINI_API_KEY")
    if not k: return None
    for model in ("gemini-2.5-flash", "gemini-2.0-flash"):
        r = requests.post(f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={k}",
                          json={"contents": [{"parts": [{"text": p}]}]}, timeout=90)
        if r.ok: return r.json()["candidates"][0]["content"]["parts"][0]["text"]
    return None

def ask_groq(p):
    k = os.environ.get("GROQ_API_KEY")
    if not k: return None
    r = requests.post("https://api.groq.com/openai/v1/chat/completions", headers={"Authorization": f"Bearer {k}"},
                      json={"model": "llama-3.3-70b-versatile", "messages": [{"role": "user", "content": p}]}, timeout=90)
    return r.json()["choices"][0]["message"]["content"] if r.ok else None

def write_new_story(n):
    sid = f"ep{n:03d}"
    for ask in (ask_gemini, ask_groq):
        try:
            txt = ask(PROMPT.format(id=sid))
            if not txt: continue
            txt = re.sub(r"^```(yaml)?|```$", "", txt.strip(), flags=re.M).strip()
            st = yaml.safe_load(txt)
            assert st["scenes"] and all(sc["lines"] for sc in st["scenes"])
            st["id"] = sid
            path = f"stories/{sid}.yaml"; yaml.safe_dump(st, open(path, "w"), sort_keys=False, allow_unicode=True)
            return path
        except Exception as e:
            print("story writer failed:", e)
    return None
