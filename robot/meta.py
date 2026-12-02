"""Post the video as an Instagram Reel and a Facebook Page video (official free Meta Graph API).
The video is first put on a public GitHub Release (free) so Meta can download it.
Needs GitHub secrets: META_PAGE_TOKEN, FB_PAGE_ID, IG_USER_ID."""
import os, time, json, subprocess, requests
G = "https://graph.facebook.com/v21.0"

def public_url(path):
    tag = "v-" + time.strftime("%Y%m%d-%H%M%S")
    subprocess.run(["gh", "release", "create", tag, path, "--title", tag, "--notes", "video file"], check=True)
    repo = os.environ["GITHUB_REPOSITORY"]
    return f"https://github.com/{repo}/releases/download/{tag}/{os.path.basename(path)}"

def post(path, caption, instagram=True, facebook=True):
    tok, page, ig = os.environ.get("META_PAGE_TOKEN"), os.environ.get("FB_PAGE_ID"), os.environ.get("IG_USER_ID")
    out = {}
    if not tok:
        return {"instagram": "SKIPPED: Meta keys not set yet", "facebook": "SKIPPED: Meta keys not set yet"}
    url = public_url(path)
    if instagram and ig:
        try:
            r = requests.post(f"{G}/{ig}/media", data=dict(media_type="REELS", video_url=url, caption=caption[:2100],
                                                            share_to_feed="true", access_token=tok), timeout=60).json()
            cid = r["id"]
            for _ in range(40):
                st = requests.get(f"{G}/{cid}", params=dict(fields="status_code", access_token=tok), timeout=30).json().get("status_code")
                if st == "FINISHED": break
                if st == "ERROR": raise RuntimeError("Instagram could not process the video")
                time.sleep(15)
            pub = requests.post(f"{G}/{ig}/media_publish", data=dict(creation_id=cid, access_token=tok), timeout=60).json()
            out["instagram"] = f"https://www.instagram.com/ (media id {pub['id']})" if "id" in pub else f"FAILED: {pub}"
        except Exception as e: out["instagram"] = f"FAILED: {e}"
    if facebook and page:
        try:
            r = requests.post(f"{G}/{page}/videos", data=dict(file_url=url, description=caption[:5000], access_token=tok), timeout=120).json()
            out["facebook"] = f"https://www.facebook.com/{page}/videos/{r['id']}" if "id" in r else f"FAILED: {r}"
        except Exception as e: out["facebook"] = f"FAILED: {e}"
    return out
