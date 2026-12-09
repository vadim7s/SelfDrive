r"""HERO CAR (8 Dec 2026, Vadim: OUR car = the real Model 3 as a TEAL LINE DRAWING, schematic, to fit the clips' look).
The view bank (assets\model3_teal\, made by map_visuals\model3_views.py) holds the car photographed from every direction
through a narrow lens: colour + cut-out (e*.png) and depth (d_e*.png). The line art is made here from those:
  silhouette  = the cut-out's outline (bright)
  feature lines = depth creases (panels, arches, bumpers) + depth steps (mirrors, wheels) + colour edges (windows, lights),
                with specks and bead chains dropped
  fill        = a faint glassy tint, shaded by the car's own light and dark
A scene picks the view that matches where its camera sits relative to the car, scales it to its pixels per metre at the
car and draws it. Used by mapview.py (map films) and map_visuals\make_map_visuals.py (diagrams).
  view_angles(v_fwd, v_right, v_up) -> (az, el) deg, from the car-centre -> camera vector in the CAR's frame
  draw(img, cx, cy, ppm, az, el, line, sil, fill, ...)  img = HxWx3 uint8, colours in img's channel order, in place"""
import json
import math
import os

import cv2
import numpy as np

DIR = os.environ.get("HERO_BANK") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "model3_teal")
TH_CREASE, TH_DIFF, CANNY_W, MIN_LEN, SMOOTH = 0.08, 40, 70, 22, 2.5   # tuned on the 8 Dec test views
THRU_R, THRU_DZ, WHEEL_BLUR = 0.35, 0.5, 2.0                        # seen-through test radius (m), depth (m)
_META, _CACHE = None, {}


def meta():
    global _META
    if _META is None:
        _META = json.load(open(os.path.join(DIR, "meta.json")))
    return _META


def available():
    return os.path.exists(os.path.join(DIR, "meta.json"))


def length():
    return 2 * meta()["extent"][0]


def centre_height():
    return meta()["box_centre_height"]


def view_angles(v_fwd, v_right, v_up):
    az = math.degrees(math.atan2(v_right, v_fwd)) % 360.0
    el = math.degrees(math.atan2(v_up, math.hypot(v_fwd, v_right)))
    return az, el


def thin(b):
    """Zhang-Suen thinning: a bool line mask -> 1 px centre lines (so every stroke can be redrawn at ONE even weight)"""
    im = np.pad(b.astype(np.uint8), 1)
    while True:
        changed = False
        for step in (0, 1):
            P = [im[1:-1, 1:-1]] + [np.roll(np.roll(im, -dy, 0), -dx, 1)[1:-1, 1:-1] for dy, dx in
                                     ((-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1))]
            p1, p2, p3, p4, p5, p6, p7, p8, p9 = P
            nb = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9
            seq = [p2, p3, p4, p5, p6, p7, p8, p9, p2]
            tr = sum(((seq[i] == 0) & (seq[i + 1] == 1)).astype(np.uint8) for i in range(8))
            c1 = (p2 * p4 * p6 == 0) if step == 0 else (p2 * p4 * p8 == 0)
            c2 = (p4 * p6 * p8 == 0) if step == 0 else (p2 * p6 * p8 == 0)
            rm = (p1 == 1) & (nb >= 2) & (nb <= 6) & (tr == 1) & c1 & c2
            if rm.any():
                im[1:-1, 1:-1][rm] = 0; changed = True
        if not changed:
            return im[1:-1, 1:-1] > 0


def height_map(z, pitch_deg, fpx, cam_h):
    """height above the ground (m) of every pixel: z = planar depth (m), camera pitched down pitch_deg, focal fpx (px),
    camera cam_h m above the ground, principal point at the picture centre"""
    p = math.radians(pitch_deg)
    v = np.arange(z.shape[0], dtype=np.float32)[:, None] - z.shape[0] / 2
    return cam_h - z * math.sin(p) - v / fpx * z * math.cos(p)


def line_art(rgb, m, diff, z, glass, height, ppm):
    """feature lines (bool, 1 px) of one view of the car - a drawing in the style of a clean car outline:
      PART lines  = where the paint ends: body vs glass / lights / trim / plate / tyres, door seams. 'diff' = how much a
                    pixel changed between the green and the red car: painted body changes, nothing else does.
                    Specular highlights are white in both paints -> put back into the body, not drawn.
      CREASES     = sharp bends of the painted body (depth normals)
      WHEELS      = colour edges inside the low unpainted parts: tyre, rim, spokes
      nothing inside the glass (seats, the far side) and no plate letters.
    rgb BGR uint8, m = cut-out incl. glass, z = planar depth (m), glass bool, height = m above the ground per pixel."""
    r = max(3, int(THRU_R * ppm))                                      # SEEN THROUGH the glass: much deeper than the
    zm = np.where(m, z, 1e4).astype(np.float32)                        # near side around it (the far side's doors,
    near = cv2.erode(zm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))   # seats): never body
    glass = glass | (m & (z - near > THRU_DZ))
    glass = cv2.morphologyEx(glass.astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 0
    hsv = cv2.cvtColor(rgb, cv2.COLOR_BGR2HSV)
    hi = (hsv[:, :, 2] > 185) & (hsv[:, :, 1] < 110)
    el5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    body = m & ((cv2.GaussianBlur(diff, (0, 0), 1.5) > TH_DIFF) | hi)
    body = cv2.morphologyEx(cv2.morphologyEx(body.astype(np.uint8), cv2.MORPH_OPEN, el5), cv2.MORPH_CLOSE, el5)
    body = (cv2.GaussianBlur(body.astype(np.float32), (0, 0), 1.5) > 0.5) & m & ~glass
    n, lab, st, _ = cv2.connectedComponentsWithStats((m & ~body).astype(np.uint8), connectivity=4)
    small = np.zeros(n, bool); small[1:] = st[1:, cv2.CC_STAT_AREA] < 80
    body |= small[lab]
    upper = glass | (height > 0.92)                                    # glass and whatever is seen through it
    inner = cv2.erode(m.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    part = (cv2.morphologyEx(body.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0) & inner
    zb = cv2.GaussianBlur(z, (0, 0), 1.0)
    gx = cv2.Sobel(zb, cv2.CV_32F, 1, 0, ksize=3) / 8 * ppm
    gy = cv2.Sobel(zb, cv2.CV_32F, 0, 1, ksize=3) / 8 * ppm
    nrm = np.dstack([-gx, -gy, np.ones_like(gx)]); nrm /= np.linalg.norm(nrm, axis=2, keepdims=True)
    cre = np.zeros_like(z)
    for dy, dx in ((0, 2), (2, 0)):
        cre = np.maximum(cre, 1 - (nrm * np.roll(np.roll(nrm, dy, 0), dx, 1)).sum(2))
    bodyi = cv2.erode(body.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    low = cv2.erode(((~body) & (~upper) & inner).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    lum = cv2.GaussianBlur(cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY), (0, 0), WHEEL_BLUR)
    if low.any():                                                      # stretch the contrast in the wheels (often in
        lo, hi_ = np.percentile(lum[low], (3, 97))                     # shade) so the rim reads in every view
        lum = np.clip((lum.astype(np.float32) - lo) / max(8.0, hi_ - lo) * 255, 0, 255).astype(np.uint8)
    wheel = (cv2.Canny(lum, CANNY_W, CANNY_W * 2.5) > 0) & low
    feat = part | ((cre > TH_CREASE) & bodyi) | wheel
    feat = cv2.morphologyEx(feat.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) > 0
    return thin(feat)


def _smooth(c, sig, closed):
    c = c.astype(np.float32)
    if len(c) < 5:
        return c
    k = np.exp(-0.5 * (np.arange(-3 * sig, 3 * sig + 1) / sig) ** 2); k /= k.sum()
    r = len(k) // 2
    pad = np.concatenate([c[-r:], c, c[:r]]) if closed else np.concatenate([np.repeat(c[:1], r, 0), c, np.repeat(c[-1:], r, 0)])
    return np.stack([np.convolve(pad[:, j], k, "valid") for j in (0, 1)], 1).astype(np.float32)


def vectorise(feat, m, centre):
    """1 px lines + cut-out -> smooth polylines (float px, relative to `centre`): (silhouette, lines)"""
    centre = np.float32(centre)
    sil = []
    cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    for c in cs:
        if len(c) > 30:
            sil.append(_smooth(c[:, 0], 2.5, True) - centre)
    lines = []
    cs, _ = cv2.findContours(feat.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    for c in cs:
        if len(c) >= 2 * MIN_LEN:                                      # a 1 px line is traced there and back
            q = _smooth(c[:, 0], SMOOTH, True)
            q = cv2.approxPolyDP(np.ascontiguousarray(q, np.float32).reshape(-1, 1, 2), 0.4, True)[:, 0]
            lines.append(q - centre)
    return sil, lines


def _view(az, el):
    md = meta()
    el_ = int(round(min(90.0, max(0.0, el)) / md["el_step"]) * md["el_step"])
    az_ = int(round(az / md["az_step"]) * md["az_step"]) % 360
    if not os.path.exists(os.path.join(DIR, f"e{el_:02d}_a{az_:03d}.png")):  # a gap in the bank: the nearest view there is
        have = [(int(f_[1:3]), int(f_[5:8])) for f_ in os.listdir(DIR) if f_.startswith("e") and f_.endswith(".png")]
        el_, az_ = min(have, key=lambda q: abs(q[0] - el) + min(abs(q[1] - az) % 360, 360 - abs(q[1] - az) % 360))
    k = (el_, az_)
    if k not in _CACHE:
        nm = f"e{el_:02d}_a{az_:03d}.png"
        rgba = cv2.imread(os.path.join(DIR, nm), cv2.IMREAD_UNCHANGED)
        z16 = cv2.imread(os.path.join(DIR, "d_" + nm), cv2.IMREAD_UNCHANGED)
        bp = os.path.join(DIR, "b_" + nm)
        m = rgba[:, :, 3] > 127
        diff = cv2.imread(bp, cv2.IMREAD_UNCHANGED) if os.path.exists(bp) else (m * 255).astype(np.uint8)
        glass = z16 == 65534
        z = z16.astype(np.float32) / 65535 * md["zspan"] + md["dist"] - md["zspan"] / 2
        z[glass | ~m] = md["dist"] + md["zspan"] / 2
        ht = height_map(z, el_, md["ppm"] * md["dist"], md["dist"] * math.sin(math.radians(el_)) + md["box_centre_height"])
        feat = line_art(np.ascontiguousarray(rgba[:, :, :3]), m, diff, z, glass, ht, md["ppm"])
        S = m.shape[0]
        sil, lines = vectorise(feat, m, (S / 2, S / 2))
        lum = cv2.cvtColor(np.ascontiguousarray(rgba[:, :, :3]), cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
        _CACHE[k] = dict(mask=m.astype(np.uint8), lum=lum, centre=(S / 2, S / 2), sil=sil, lines=lines, key=k)
        if len(_CACHE) > 300:
            _CACHE.pop(next(iter(_CACHE)))
    return _CACHE[k]


def view_up(el, az):
    """the view camera's UP direction in the car frame (fwd, left, up) for bank view (el, az): the picture's 'up'"""
    e, a = math.radians(el), math.radians(az)
    h = np.array([math.cos(a), -math.sin(a), 0.0])                     # car -> camera, horizontal (az 90 = car's right)
    return math.cos(e) * np.array([0, 0, 1.0]) - math.sin(e) * h


def place(project, centre, fwd, left, cam_pos):
    """where and how to draw the car in a scene. project(P world 3D) -> screen (x, y); centre = the car's box centre,
    fwd / left = the car's unit axes, all in world coordinates (z up). Returns (cx, cy, az, el, rot) or None."""
    centre, fwd, left = np.asarray(centre, float), np.asarray(fwd, float), np.asarray(left, float)
    v = np.asarray(cam_pos, float) - centre
    az, el = view_angles(v @ fwd, -(v @ left), v[2])
    k = _view(az, el)["key"]
    u = view_up(*k)
    u_w = u[0] * fwd + u[1] * left + u[2] * np.array([0, 0, 1.0])
    s0, s1 = project(centre), project(centre + 0.4 * u_w)
    if s0 is None or s1 is None:
        return None
    d = np.asarray(s1, float) - np.asarray(s0, float)
    rot = math.degrees(math.atan2(d[0], -d[1]))                        # clockwise on screen from straight up
    rot = (rot + 180) % 360 - 180
    w = min(1.0, max(0.0, (el - 50.0) / 30.0)); w = w * w * (3 - 2 * w)  # the turn matters looking DOWN; lower, a
    rot *= w                                                           # rigid turn reads as a spin: keep upright
    return float(s0[0]), float(s0[1]), az, el, rot


def draw(img, cx, cy, ppm, az, el, line, sil=None, fill=None, fill_a=0.16, sil_w=2.0, line_w=1.4, glow=0.0, alpha=1.0,
         rot=0.0):
    """draw the line-art car, box centre at screen (cx, cy), ppm screen px per metre, picture turned rot deg clockwise.
    Colours in img's channel order. glow > 0 adds a soft blurred copy of the lines (map films; the diagrams get
    theirs from finish())."""
    draw_art(img, _view(az, el), cx, cy, ppm / meta()["ppm"], rot, line, sil, fill, fill_a, sil_w, line_w, glow, alpha)


def draw_art(img, art, cx, cy, s, rot, line, sil=None, fill=None, fill_a=0.16, sil_w=2.0, line_w=1.4, glow=0.0,
             alpha=1.0):
    """the pen: art = dict(mask, lum, centre, sil, lines) -> smooth anti-aliased strokes at an even weight + faint fill
    (+ glow), the art's centre at screen (cx, cy), scaled s, turned rot deg clockwise. Also used by the turntable."""
    th = math.radians(rot)
    A = np.float32([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]]) * s
    tf = lambda P: P @ A.T + np.float32([cx, cy])
    if not art["sil"]:
        return
    pts = np.concatenate([tf(p) for p in art["sil"]])
    pad = int(4 * glow) + int(sil_w) + 4
    H, W = img.shape[:2]
    a0, b0 = max(0, int(pts[:, 0].min()) - pad), max(0, int(pts[:, 1].min()) - pad)
    a1, b1 = min(W, int(pts[:, 0].max()) + pad + 1), min(H, int(pts[:, 1].max()) + pad + 1)
    if a0 >= a1 or b0 >= b1 or (b1 - b0) * (a1 - a0) > 4e7:
        return
    w_, h_ = a1 - a0, b1 - b0
    o = np.float32([a0, b0])
    M = np.hstack([A, (np.float32([cx, cy]) - o - A @ np.float32(art["centre"]))[:, None]])
    ms = cv2.warpAffine(art["mask"].astype(np.float32), M, (w_, h_), flags=cv2.INTER_LINEAR)
    ls = cv2.warpAffine(art["lum"], M, (w_, h_), flags=cv2.INTER_LINEAR)
    SH = 4                                                              # sub-pixel bits for the strokes
    q = lambda P: [np.round((tf(p) - o) * (1 << SH)).astype(np.int32).reshape(-1, 1, 2) for p in P]
    L = np.zeros((h_, w_), np.uint8); E = np.zeros((h_, w_), np.uint8)
    cv2.polylines(L, q(art["lines"]), True, 255, max(1, int(round(line_w))), cv2.LINE_AA, SH)
    cv2.polylines(E, q(art["sil"]), True, 255, max(1, int(round(sil_w))), cv2.LINE_AA, SH)
    fs, edge = L.astype(np.float32) / 255, E.astype(np.float32) / 255
    roi = img[b0:b1, a0:a1].astype(np.float32)
    line, sil = np.float32(line), np.float32(sil if sil is not None else line)
    fill = np.float32(fill if fill is not None else line)
    fa = (ms * fill_a * (0.45 + 0.9 * ls) * alpha)[..., None]
    roi = roi * (1 - fa) + fill * fa
    la = fs[..., None] * alpha
    roi = roi * (1 - la) + line * la
    sa = edge[..., None] * alpha
    roi = roi * (1 - sa) + sil * sa
    if glow:
        g = cv2.GaussianBlur(np.maximum(fs, edge), (0, 0), glow)[..., None] * alpha
        roi = roi + line * g * 0.8
    img[b0:b1, a0:a1] = np.clip(roi, 0, 255).astype(np.uint8)


def shadow(img, ground_px, strength=0.5, blur=None):
    """soft contact shadow: ground_px = the car's 4 footprint corners on screen (Nx2)"""
    sh = np.zeros(img.shape[:2], np.uint8)
    cv2.fillPoly(sh, [np.round(np.asarray(ground_px) * 16).astype(np.int32)], 255, cv2.LINE_AA, 4)
    span = np.ptp(np.asarray(ground_px), 0).max()
    sh = cv2.GaussianBlur(sh, (0, 0), blur or max(2.0, span * 0.06)).astype(np.float32)[..., None] / 255.0
    img[:] = (img * (1 - strength * sh)).astype(np.uint8)
