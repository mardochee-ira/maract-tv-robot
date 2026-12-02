"""Tiny CPU 3D engine: z-buffered sphere/capsule impostors + planes, soft lighting, toon outlines.
World: metres, y up. Camera looks toward -z by default."""
import numpy as np

def norm(v): return v / (np.linalg.norm(v) + 1e-9)

class Camera:
    def __init__(self, pos, target, W, H, fov_deg=40):
        self.W, self.H = W, H
        self.pos = np.array(pos, float)
        f = norm(np.array(target, float) - self.pos)
        r = norm(np.cross(f, [0, 1, 0])); u = np.cross(r, f)
        self.R = np.stack([r, u, -f])                    # world -> camera (camera looks along -z)
        self.f = (H / 2) / np.tan(np.radians(fov_deg) / 2)
    def to_cam(self, p): return self.R @ (np.asarray(p, float) - self.pos)
    def project(self, p):
        c = self.to_cam(p); z = -c[2]
        return np.array([self.W / 2 + self.f * c[0] / z, self.H / 2 - self.f * c[1] / z]), z

LIGHT = norm(np.array([-0.45, 0.75, 0.55]))   # in camera space, from upper-left-front

class Renderer:
    def __init__(self, cam):
        self.cam = cam; W, H = cam.W, cam.H
        self.color = np.zeros((H, W, 3), np.float32)
        self.depth = np.full((H, W), np.inf, np.float32)
        self.ids = np.zeros((H, W), np.int32); self.next_id = 1

    def load_background(self, color, depth):
        self.color[:] = color; self.depth[:] = depth; self.ids[:] = 0

    def sphere(self, c, r, col, oid=None, light=LIGHT, spec=0.25, rim=0.3):
        cam = self.cam; pc = cam.to_cam(c); z = -pc[2]
        if z < 0.05: return
        sx = cam.W / 2 + cam.f * pc[0] / z; sy = cam.H / 2 - cam.f * pc[1] / z
        rs = cam.f * r / z
        x0, x1 = int(max(0, sx - rs - 1)), int(min(cam.W, sx + rs + 2))
        y0, y1 = int(max(0, sy - rs - 1)), int(min(cam.H, sy + rs + 2))
        if x0 >= x1 or y0 >= y1: return
        ys, xs = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        dx = (xs + 0.5 - sx) / rs; dy = (ys + 0.5 - sy) / rs
        d2 = dx * dx + dy * dy; m = d2 < 1
        if not m.any(): return
        nz = np.sqrt(np.clip(1 - d2, 0, 1))
        dep = z - r * nz
        win = m & (dep < self.depth[y0:y1, x0:x1])
        if not win.any(): return
        nx, ny = dx, -dy
        lam = np.clip(nx * light[0] + ny * light[1] + nz * light[2], 0, 1)
        hv = norm(light + np.array([0, 0, 1]))
        sp = np.clip(nx * hv[0] + ny * hv[1] + nz * hv[2], 0, 1) ** 24 * spec
        rm = (1 - nz) ** 3 * rim
        sky = 0.5 + 0.5 * ny
        col = np.asarray(col, np.float32) / 255
        shade = 0.30 + 0.12 * sky + 0.78 * lam
        rgb = col[None, None, :] * shade[..., None] + (sp + rm)[..., None]
        blk = self.color[y0:y1, x0:x1]; blk[win] = rgb[win]
        self.depth[y0:y1, x0:x1][win] = dep[win]
        if oid is None: oid = self.next_id
        self.ids[y0:y1, x0:x1][win] = oid

    def capsule(self, a, b, ra, rb, col, oid=None, **kw):
        a, b = np.asarray(a, float), np.asarray(b, float)
        L = np.linalg.norm(b - a); n = max(2, int(L / (min(ra, rb) * 0.12)) + 1)
        for t in np.linspace(0, 1, n):
            self.sphere(a + (b - a) * t, ra + (rb - ra) * t, col, oid, **kw)

    def new_id(self):
        self.next_id += 1; return self.next_id

    def finish(self, outline=2, outline_col=(28, 22, 22)):
        img = np.clip(self.color, 0, 1) ** (1 / 1.15)
        ids, d = self.ids, self.depth
        e = np.zeros(ids.shape, bool)
        for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
            a = ids[max(0, dy):, max(0, dx):ids.shape[1] + min(0, dx)]
            b = ids[:ids.shape[0] - dy, max(0, -dx):ids.shape[1] - max(0, dx)]
            da = d[max(0, dy):, max(0, dx):d.shape[1] + min(0, dx)]
            db = d[:d.shape[0] - dy, max(0, -dx):d.shape[1] - max(0, dx)]
            diff = (a != b) & ((a > 0) | (b > 0)) & (np.abs(np.where(np.isinf(da), 99, da) - np.where(np.isinf(db), 99, db)) > 0.04)
            e[max(0, dy):, max(0, dx):ids.shape[1] + min(0, dx)] |= diff
        if outline > 1:
            from scipy.ndimage import binary_dilation
            e = binary_dilation(e, iterations=outline - 1)
        img[e] = np.array(outline_col) / 255
        return (img * 255).astype(np.uint8)

def plane_bg(cam, build):
    """Ray-trace static planes once: build(points[H,W,3], hit_normal) -> colors. Returns color, depth."""
    W, H = cam.W, cam.H
    ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)
    dc = np.stack([(xs + 0.5 - W / 2) / cam.f, -(ys + 0.5 - H / 2) / cam.f, -np.ones_like(xs)], -1)
    dw = dc @ cam.R            # camera dir -> world dir (R is orthonormal)
    return build(cam.pos, dw, dc)

def cinematic(R, focus=None, dof=3.0, ao=0.55, grain=0.02, seed=0):
    """Realistic post-process: ambient occlusion from depth, depth of field, bloom, colour grade, vignette, grain."""
    from scipy.ndimage import gaussian_filter
    img = np.clip(R.color, 0, 1).astype(np.float32)
    d = np.where(np.isfinite(R.depth), R.depth, 60).astype(np.float32)
    H, W = d.shape
    # ambient occlusion: pixels behind nearby closer geometry get darker
    occ = np.clip((d - gaussian_filter(d, 7)) * 2.2, 0, 1) + np.clip((d - gaussian_filter(d, 18)) * 0.8, 0, 1)
    img *= (1 - ao * np.clip(occ, 0, 0.8))[..., None]
    # subsurface warmth on characters' shadowed skin/cloth
    chars = R.ids > 1000
    lum = img.mean(-1, keepdims=True)
    img = np.where(chars[..., None], img + (0.06 * (1 - lum)) * np.array([1.0, 0.35, 0.15]), img)
    # depth of field
    if focus is not None and dof > 0:
        blur = np.stack([gaussian_filter(img[..., c], dof) for c in range(3)], -1)
        coc = np.clip(np.abs(d - focus) / 2.5, 0, 1)[..., None]
        img = img * (1 - coc) + blur * coc
    # bloom
    br = np.clip(img - 0.78, 0, 1)
    img += 0.55 * np.stack([gaussian_filter(br[..., c], 10) for c in range(3)], -1)
    # grade: gentle S-curve, warm highlights, cool shadows
    img = np.clip(img, 0, 1)
    img = img * img * (3 - 2 * img) * 0.35 + img * 0.65
    img = img * np.array([1.04, 1.0, 0.95]) + (1 - img) * np.array([0.0, 0.005, 0.02])
    yy, xx = np.mgrid[0:H, 0:W]
    vig = 1 - 0.28 * (((xx - W / 2) / (W / 1.2)) ** 2 + ((yy - H / 2) / (H / 1.1)) ** 2)
    img *= vig[..., None]
    img += np.random.default_rng(seed).normal(0, grain, img.shape)
    return (np.clip(img, 0, 1) ** (1 / 1.1) * 255).astype(np.uint8)
