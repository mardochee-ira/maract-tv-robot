import numpy as np
from engine import Renderer, plane_bg

def room_builder(pos, dw, dc):
    H, W = dw.shape[:2]
    col = np.zeros((H, W, 3), np.float32); dep = np.full((H, W), np.inf, np.float32)
    def hit(nrm_axis, val):
        d = dw[..., nrm_axis]
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (val - pos[nrm_axis]) / d
        t[(t <= 0) | ~np.isfinite(t)] = np.inf
        return t
    t_floor = hit(1, 0.0); t_back = hit(2, -2.2); t_left = hit(0, -2.8); t_right = hit(0, 2.8)
    t_all = np.stack([t_floor, t_back, t_left, t_right]); which = t_all.argmin(0); t = t_all.min(0)
    P = pos + dw * t[..., None]
    # floor: wooden planks
    f = which == 0
    plank = np.floor(P[..., 0] / 0.22)
    tone = 0.9 + 0.1 * np.sin(plank * 12.9898) * np.cos(plank * 4.1)
    seam = (np.abs((P[..., 0] / 0.22) % 1) < 0.03)
    wood = np.array([176, 128, 86]) / 255
    col[f] = (wood * tone[..., None] * (1 - 0.35 * seam[..., None]))[f]
    fade = np.clip(1.15 - (np.abs(P[..., 2] + 0.2)) * 0.12, 0.6, 1.1)
    col[f] *= fade[f][:, None]
    # walls
    w = which >= 1
    wall = np.array([232, 220, 200]) / 255
    col[w] = wall
    b = which == 1
    # window on the back wall
    win = b & (P[..., 0] > 0.5) & (P[..., 0] < 1.8) & (P[..., 1] > 1.05) & (P[..., 1] < 2.15)
    frame = b & (P[..., 0] > 0.44) & (P[..., 0] < 1.86) & (P[..., 1] > 0.99) & (P[..., 1] < 2.21) & ~win
    sky = np.array([150, 200, 235]) / 255
    col[win] = (sky[None, :] * (0.9 + 0.12 * (P[..., 1][win][:, None] - 1.0)))
    cross = win & ((np.abs(P[..., 0] - 1.15) < 0.025) | (np.abs(P[..., 1] - 1.6) < 0.025))
    col[frame | cross] = np.array([248, 248, 245]) / 255
    # picture frame on the wall
    pic = b & (P[..., 0] > -1.6) & (P[..., 0] < -0.8) & (P[..., 1] > 1.3) & (P[..., 1] < 1.9)
    pin = pic & (P[..., 0] > -1.55) & (P[..., 0] < -0.85) & (P[..., 1] > 1.35) & (P[..., 1] < 1.85)
    col[pic] = np.array([60, 45, 35]) / 255
    col[pin] = np.array([33, 196, 93]) / 255 * 0.85
    # skirting board
    sk = w & (P[..., 1] < 0.1)
    col[sk] = np.array([245, 242, 236]) / 255
    # soft light falloff on walls
    col[w] *= np.clip(1.08 - 0.12 * np.abs(P[..., 0][w] - 0.4)[:, None] - 0.05 * (2.4 - P[..., 1][w])[:, None], 0.7, 1.1)
    dep = (t * -dc[..., 2]).astype(np.float32)
    return np.clip(col, 0, 1), dep

def build_room(cam):
    col, dep = plane_bg(cam, room_builder)
    R = Renderer(cam); R.load_background(col, dep)
    # sofa (back left)
    oid = R.new_id(); c = (70, 95, 140)
    R.capsule((-2.2, 0.32, -1.75), (-0.6, 0.32, -1.75), 0.3, 0.3, c, oid)
    R.capsule((-2.2, 0.72, -2.0), (-0.6, 0.72, -2.0), 0.22, 0.22, c, oid)
    for x in (-2.25, -0.55): R.capsule((x, 0.35, -1.5), (x, 0.55, -1.9), 0.17, 0.17, (60, 82, 125), oid)
    R.sphere((-1.7, 0.66, -1.62), 0.16, (33, 196, 93), R.new_id())          # cushion
    # plant (right)
    oid = R.new_id(); R.capsule((2.2, 0.0, -1.7), (2.2, 0.38, -1.7), 0.2, 0.17, (200, 120, 80), oid)
    rng = np.random.default_rng(3); oid = R.new_id()
    for _ in range(26):
        v = rng.normal(0, 1, 3); v[1] = abs(v[1]) * 1.3
        R.sphere(np.array([2.2, 0.75, -1.7]) + v * 0.22, 0.12, (40 + rng.integers(0, 30), 140 + rng.integers(0, 40), 70), oid)
    # floor lamp (left)
    oid = R.new_id(); R.capsule((-2.4, 0.0, -0.9), (-2.4, 1.6, -0.9), 0.025, 0.025, (50, 50, 55), oid)
    R.sphere((-2.4, 1.72, -0.9), 0.2, (255, 236, 190), oid, spec=0.0, rim=0.6)
    return R.color.copy(), R.depth.copy(), R.ids.copy(), R.next_id
