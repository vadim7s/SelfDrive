r"""MAP VIEW (26 Nov): draws a world-map state as a tilted 3D tile around my car - the look of the video.
    render(scene, view) -> 1920x1080 BGR
scene (CAR frame: x forward from the car CENTRE, y left, metres; built by map_film.scene_at):
    road     [polygon]                       asphalt between the kerbs
    kerbs    [polyline]                      fitted kerb lines (drawn as a pink lip)
    lanes    [(polyline, alpha)]             lane paint (white, soft glow)
    cars     [(x, y, heading, length, alpha)] parked cars (solid, lit)
    spots    [(polygon, label, alpha, selected)]  free spaces (green glow; the selected one pulses)
    t        seconds (for the pulse)
view: yaw (deg, 0 = behind my car looking forward, + = orbit to the left), pitch (deg down), dist (m), fov (deg),
      look (x, y) point in the car frame the camera looks at.
Style follows the comeback-video map (road purple-grey, white paint, pink kerb, blue cars), my car = clear glass.
The window: 6 car lengths ahead (was 4), 3 behind, 9 m each side; it fades out at its edges like a lit tile."""
import math

import cv2
import numpy as np

import hero_car as HC                                  # contact shadow only
import hero_line as HL                                 # OUR car: the Model 3 line drawing (8 Dec)

W, H = 1920, 1080
CAR_L, CAR_W = 4.72, 1.85
WIN = (-3 * CAR_L - CAR_L / 2, 6 * CAR_L + CAR_L / 2, -12.0, 12.0)       # x0 x1 y0 y1 around the car centre
BG = (24, 17, 13)                       # BGR background (as the explainers)
GROUND = (44, 36, 32)
ROAD = (92, 60, 74)                     # purple-grey asphalt
LANE = (245, 245, 245)
HL_CAM = (200, 150, 40)                  # HILITE areas (BGR): camera = blue, local map (satnav) = orange
HL_SAT = (30, 130, 255)
ROUTE = (255, 150, 60)                 # satnav blue (BGR): the GPS route the student is told to follow
TRUTH = (0, 190, 255)                # amber (BGR): the sim's truth map, drawn over mine
KERB = (190, 70, 230)                   # pink (BGR)
CAR_BLUE = (215, 120, 40)
SPOT = (120, 255, 130)
GLASS = (255, 235, 200)
PED = (200, 70, 255)                                             # PEDESTRIANS (8 Dec, Vadim: their own colour): magenta
                                                                 # (BGR) - used by nothing else on the map
MOVER = (92, 196, 255)                                          # moving cars: warm amber (BGR), apart from parked
DOTS, GRIDLINE = (40, 32, 28), (52, 44, 40)
LIGHT = np.array([-0.4, 0.5, 0.75]); LIGHT = LIGHT / np.linalg.norm(LIGHT)

# 26 Nov: palettes after Vadim's reference (charcoal + glowing teal, translucent teal layers); the road a PALE teal.
# Colours are RGB here (readable), turned to BGR by set_palette. 'spot' = the complementary accent.
PALETTES = {
    "comeback": None,                                                # the original purple / pink / blue look
    "teal_coral": dict(bg=(27, 29, 31), ground=(17, 18, 20), road=(64, 98, 98), lane=(180, 255, 246), kerb=(64, 242, 230),
                       car=(28, 118, 124), spot=(255, 138, 91), glass=(225, 255, 250), dots=(42, 48, 50), grid=(44, 56, 58)),
    "teal_amber": dict(bg=(27, 29, 31), ground=(33, 37, 39), road=(74, 110, 108), lane=(200, 255, 248), kerb=(64, 242, 230),
                       car=(24, 98, 106), spot=(255, 190, 70), glass=(225, 255, 250), dots=(42, 48, 50), grid=(44, 56, 58)),
    "teal_magenta": dict(bg=(24, 25, 30), ground=(31, 33, 40), road=(60, 92, 96), lane=(170, 255, 245), kerb=(64, 242, 230),
                         car=(36, 86, 120), spot=(255, 92, 200), glass=(225, 255, 250), dots=(40, 44, 52), grid=(42, 52, 60)),
}


# 26 Nov: the road as the SAME teal laid thinly over the charcoal (opacity 6 / 12 / 20 %) - almost black, teal-tinted
for _op in (6, 12, 20):
    _bg, _teal = (27, 29, 31), (64, 242, 230)
    PALETTES[f"teal_road{_op}"] = dict(PALETTES["teal_coral"], road=tuple(int(b_ + _op / 100 * (t_ - b_)) for b_, t_ in zip(_bg, _teal)))


def set_palette(name):
    """switch the look (module colours) - 'comeback' restores the original"""
    global BG, GROUND, ROAD, LANE, KERB, CAR_BLUE, SPOT, GLASS, DOTS, GRIDLINE
    p = PALETTES[name]
    if p is None:
        BG, GROUND, ROAD, LANE, KERB = (24, 17, 13), (44, 36, 32), (92, 60, 74), (245, 245, 245), (190, 70, 230)
        CAR_BLUE, SPOT, GLASS, DOTS, GRIDLINE = (215, 120, 40), (120, 255, 130), (255, 235, 200), (40, 32, 28), (52, 44, 40)
        return
    bgr = lambda c: (c[2], c[1], c[0])
    BG, GROUND, ROAD, LANE, KERB = bgr(p["bg"]), bgr(p["ground"]), bgr(p["road"]), bgr(p["lane"]), bgr(p["kerb"])
    CAR_BLUE, SPOT, GLASS, DOTS, GRIDLINE = bgr(p["car"]), bgr(p["spot"]), bgr(p["glass"]), bgr(p["dots"]), bgr(p["grid"])


class Cam:
    def __init__(self, view):
        yaw, pitch = math.radians(view.get("yaw", 0.0)), math.radians(view.get("pitch", 35.0))
        dist, self.fov = view.get("dist", 30.0), view.get("fov", 38.0)
        lx, ly = view.get("look", (3.0, 0.0))
        self.target = np.array([lx, ly, 0.0])
        back = np.array([-math.cos(yaw) * math.cos(pitch), -math.sin(yaw) * math.cos(pitch), math.sin(pitch)])
        self.pos = self.target + dist * back
        f = self.target - self.pos; f /= np.linalg.norm(f)
        r = np.cross(f, [0, 0, 1.0]); r /= np.linalg.norm(r)
        u = np.cross(r, f)
        self.R = np.stack([r, u, f])                    # world -> camera (x right, y up, z forward)
        self.fpx = W / 2 / math.tan(math.radians(self.fov / 2))

    def project(self, P):
        P = np.atleast_2d(np.asarray(P, np.float64))
        if P.shape[1] == 2:
            P = np.c_[P, np.zeros(len(P))]
        q = (P - self.pos) @ self.R.T
        z = np.maximum(q[:, 2], 0.05)
        return np.stack([W / 2 + self.fpx * q[:, 0] / z, H / 2 - self.fpx * q[:, 1] / z], 1), q[:, 2]


def clip_to_window(poly):
    """clip a ground polygon to the window rectangle (Sutherland-Hodgman)"""
    x0, x1, y0, y1 = WIN
    pts = [tuple(p) for p in poly]
    for edge in ((0, x0, 1), (0, x1, -1), (1, y0, 1), (1, y1, -1)):
        ax, v, sg = edge
        out = []
        for i in range(len(pts)):
            a, b = pts[i - 1], pts[i]
            ina, inb = sg * (a[ax] - v) >= 0, sg * (b[ax] - v) >= 0
            if inb:
                if not ina:
                    t = (v - a[ax]) / (b[ax] - a[ax]); out.append(tuple(a[k] + t * (b[k] - a[k]) for k in range(2)))
                out.append(b)
            elif ina:
                t = (v - a[ax]) / (b[ax] - a[ax]); out.append(tuple(a[k] + t * (b[k] - a[k]) for k in range(2)))
        pts = out
        if not pts:
            return np.zeros((0, 2))
    return np.array(pts)


def in_window(P, margin=0.0):
    x0, x1, y0, y1 = WIN
    return (P[:, 0] >= x0 + margin) & (P[:, 0] <= x1 - margin) & (P[:, 1] >= y0 + margin) & (P[:, 1] <= y1 - margin)


def _poly(img, pts, col, alpha=1.0):
    if len(pts) < 3 or alpha <= 0:
        return
    q = np.round(pts * 16).astype(np.int32)
    if alpha >= 0.999:
        cv2.fillPoly(img, [q], col, cv2.LINE_AA, 4)
    else:
        lay = img.copy()
        cv2.fillPoly(lay, [q], col, cv2.LINE_AA, 4)
        cv2.addWeighted(lay, alpha, img, 1 - alpha, 0, img)


def _line(img, pts, col, width, closed=False):
    if len(pts) < 2:
        return
    cv2.polylines(img, [np.round(pts * 16).astype(np.int32)], closed, col, max(1, int(width)), cv2.LINE_AA, 4)


def car_mesh(x, y, th, L=CAR_L, Wd=CAR_W):
    """a simple car body: rounded footprint, lower body 0.18-0.78 m, glasshouse to a 1.42 m roof. -> faces [(3D pts)]"""
    def ring(l, w, r, n=4):
        pts = []
        for cx, cy, a0 in ((l / 2 - r, w / 2 - r, 0), (-l / 2 + r, w / 2 - r, 90), (-l / 2 + r, -w / 2 + r, 180), (l / 2 - r, -w / 2 + r, 270)):
            for k in range(n + 1):
                a = math.radians(a0 + 90 * k / n)
                pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
        return np.array(pts)
    c, s = math.cos(th), math.sin(th)
    rot = lambda P, dx=0.0: np.stack([x + (P[:, 0] + dx) * c - P[:, 1] * s, y + (P[:, 0] + dx) * s + P[:, 1] * c], 1)
    base = rot(ring(L, Wd, 0.45))
    belt = rot(ring(L * 0.97, Wd * 0.97, 0.45))
    roof = rot(ring(L * 0.46, Wd * 0.74, 0.3), -0.15)
    z0, z1, z2 = 0.18, 0.78, 1.42
    faces = []
    n = len(base)
    for i in range(n):
        j = (i + 1) % n
        faces.append(np.array([[*base[i], z0], [*base[j], z0], [*belt[j], z1], [*belt[i], z1]]))
    # glasshouse: belt ring to roof ring (same point count)
    for i in range(n):
        j = (i + 1) % n
        faces.append(np.array([[*belt[i], z1], [*belt[j], z1], [*roof[j], z2], [*roof[i], z2]]))
    faces.append(np.c_[roof, np.full(n, z2)])
    faces.append(np.c_[belt, np.full(n, z1)])                   # bonnet / boot deck (under the glasshouse)
    return faces


def _shade(face, base_col, cam, ambient=0.45):
    a, b, c = face[0], face[1], face[2]
    nrm = np.cross(b - a, c - a)
    if np.linalg.norm(nrm) < 1e-9:
        return base_col, 0
    nrm /= np.linalg.norm(nrm)
    to_cam = cam.pos - face.mean(0)
    if nrm @ to_cam < 0:
        nrm = -nrm
    k = ambient + (1 - ambient) * max(0.0, float(nrm @ LIGHT))
    return tuple(int(min(255, v * k)) for v in base_col), k


def draw_person(img, cam, x, y, alpha, h=2.2):
    """a pedestrian as a TOILET-SIGN FIGURE (8 Dec, Vadim): a flat pictogram standing upright at its spot, always facing
    the viewer - round head, square-shouldered body, arms apart from it, two legs - with a soft ring on the ground and
    a glow. Drawn a little taller than life (h) so it reads from the chase camera."""
    if alpha <= 0.02:
        return
    ang = np.linspace(0, 2 * np.pi, 24)
    ring = np.c_[x + 0.6 * np.cos(ang), y + 0.6 * np.sin(ang)]
    lay = np.zeros_like(img)
    _line(lay, cam.project(ring)[0], PED, 2, True)
    (fx, fy), (tx, ty) = cam.project(np.array([[x, y, 0.0], [x, y, h]]))[0]
    Hp = max(10.0, fy - ty)                                              # figure height on screen (px)
    cx = (fx + tx) / 2

    def rect(x0, y0, x1, y1, r=0.0):                                    # figure units: x across (0 = centre), y down from the top (0..1)
        P = np.array([[cx + x0 * Hp, ty + y0 * Hp], [cx + x1 * Hp, ty + y0 * Hp], [cx + x1 * Hp, ty + y1 * Hp], [cx + x0 * Hp, ty + y1 * Hp]])
        cv2.fillPoly(lay, [np.round(P * 16).astype(np.int32)], PED, cv2.LINE_AA, 4)
        if r > 0:                                                        # rounded top corners (shoulders)
            for xc in (x0 + r, x1 - r):
                cv2.circle(lay, (int(round((cx + xc * Hp) * 16)), int(round((ty + (y0 + r) * Hp) * 16))), int(round(r * Hp * 16)), PED, -1, cv2.LINE_AA, 4)
    hr = 0.09                                                           # head radius
    cv2.circle(lay, (int(round(cx * 16)), int(round((ty + hr * Hp) * 16))), int(round(hr * Hp * 16)), PED, -1, cv2.LINE_AA, 4)
    rect(-0.13, 0.235, 0.13, 0.56, 0.04)                                 # body (square shoulders, slightly rounded)
    rect(-0.13, 0.5, -0.035, 1.0)                                        # left leg (a clear gap between the legs)
    rect(0.035, 0.5, 0.13, 1.0)                                          # right leg
    rect(-0.25, 0.255, -0.18, 0.6, 0.035)                                # arms, clearly apart from the body
    rect(0.18, 0.255, 0.25, 0.6, 0.035)
    glow = cv2.GaussianBlur(lay, (0, 0), 3)                              # soft glow: must not fill the gaps
    m = (lay.max(2, keepdims=True) > 0).astype(np.float32) * alpha
    img[:] = np.clip(img * (1 - m) + lay * m + glow * (0.35 * alpha), 0, 255).astype(np.uint8)


def draw_hero(img, cam, x, y, th, alpha=1.0):
    """OUR car as a teal car-manual LINE DRAWING of the Model 3 (hero_line.py: true 3D lines, right from any camera),
    on a soft contact shadow. Map frame: x ahead, y LEFT."""
    L = HL.length()
    fp = np.array([[x + a * math.cos(th) - b * math.sin(th), y + a * math.sin(th) + b * math.cos(th)]
                   for a, b in ((-L / 2 - 0.1, -1.0), (L / 2 + 0.1, -1.0), (L / 2 + 0.1, 1.0), (-L / 2 - 0.1, 1.0))])
    HC.shadow(img, cam.project(fp)[0], 0.55 * alpha)
    HL.draw(img, cam.project, (x, y, 0.0), (math.cos(th), math.sin(th), 0.0), (-math.sin(th), math.cos(th), 0.0), KERB,
            sil=LANE, fill=KERB, fill_a=0.22, sil_w=2.5, line_w=1.6, glow=3.0, alpha=alpha)


def draw_car(img, cam, x, y, th, L, col, alpha, glass=False):
    faces = car_mesh(x, y, th, L)
    order = sorted(range(len(faces)), key=lambda i: -np.linalg.norm(faces[i].mean(0) - cam.pos))
    # soft shadow on the ground
    sh = np.array([[x + a * math.cos(th) - b * math.sin(th), y + a * math.sin(th) + b * math.cos(th)]
                   for a, b in ((-L / 2 - 0.15, -1.05), (L / 2 + 0.15, -1.05), (L / 2 + 0.15, 1.05), (-L / 2 - 0.15, 1.05))])
    shadow = np.zeros(img.shape[:2], np.uint8)
    cv2.fillPoly(shadow, [np.round(cam.project(sh)[0] * 16).astype(np.int32)], 255, cv2.LINE_AA, 4)
    shadow = cv2.GaussianBlur(shadow, (0, 0), 9).astype(np.float32)[..., None] / 255.0
    img[:] = (img * (1 - 0.45 * alpha * shadow)).astype(np.uint8)
    # the few lines that read as a car: silhouette, waist line, roof edge, 4 pillars (no facet lines)
    n = (len(faces) - 2) // 2
    belt = np.array([f[3] for f in faces[:n]])                  # each lower face's belt corner, in ring order
    roof = faces[-2]
    allp = cam.project(np.concatenate(faces))[0]
    hull = cv2.convexHull(allp.astype(np.float32))[:, 0, :]
    pillars = [np.array([belt[i], roof[i]]) for i in (2, 7, 12, 17) if i < len(roof)]
    if glass:
        lay = img.copy()
        for i in order:
            p, _ = cam.project(faces[i])
            c_, k = _shade(faces[i], col, cam, 0.6)
            _poly(lay, p, c_, 1.0)
        cv2.addWeighted(lay, 0.18 * alpha, img, 1 - 0.18 * alpha, 0, img)
        edges = np.zeros_like(img)
        _line(edges, hull, GLASS, 3, True)
        _line(edges, cam.project(belt)[0], GLASS, 2, True)
        _line(edges, cam.project(roof)[0], GLASS, 2, True)
        for pl in pillars:
            _line(edges, cam.project(pl)[0], GLASS, 2)
        glow = cv2.GaussianBlur(edges, (0, 0), 4)
        cv2.addWeighted(img, 1.0, edges, 0.7 * alpha, 0, img)
        cv2.addWeighted(img, 1.0, glow, 0.9 * alpha, 0, img)
    else:
        lay = img.copy()
        for i in order:
            p, _ = cam.project(faces[i])
            c_, k = _shade(faces[i], col, cam)
            _poly(lay, p, c_, 1.0)
        dark = tuple(int(v * 0.45) for v in col)
        _line(lay, cam.project(roof)[0], tuple(int(min(255, v * 1.25)) for v in col), 1, True)
        _line(lay, hull, dark, 2, True)
        cv2.addWeighted(lay, alpha, img, 1 - alpha, 0, img)


def _road_surface(tile, cam, rr, scale=2, blur=1.5):
    """paint the road where the MAP says road (raster in the street frame), exactly in perspective: every screen pixel's
    ray is dropped onto the ground, looked up in the raster (bilinear), smoothed and faded -> junctions, ramps, any shape"""
    R_, s0, d1, res, (cx, cy, th) = rr
    h, w = H // scale, W // scale
    v, u = np.mgrid[0:h, 0:w].astype(np.float32)
    dirs = np.stack([(u * scale - W / 2) / cam.fpx, -(v * scale - H / 2) / cam.fpx, np.ones_like(u)], -1) @ cam.R
    dz = dirs[..., 2]
    t = np.where(dz < -1e-4, -cam.pos[2] / np.minimum(dz, -1e-4), np.inf)
    x, y = cam.pos[0] + t * dirs[..., 0], cam.pos[1] + t * dirs[..., 1]
    x0, x1, y0, y1 = WIN
    ok = np.isfinite(t) & (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)
    c, s_ = math.cos(th), math.sin(th)
    S = cx + x * c - y * s_; D = cy + x * s_ + y * c
    mj = np.where(ok, (S - s0) / res - 0.5, -10).astype(np.float32)
    mi = np.where(ok, (d1 - D) / res - 0.5, -10).astype(np.float32)
    src = cv2.GaussianBlur(R_.astype(np.float32) / 255.0, (0, 0), blur)
    a = cv2.remap(src, mj, mi, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    a = np.clip((a - 0.35) / 0.3, 0, 1); a = a * a * (3 - 2 * a)                     # soft edge: 0.35 .. 0.65
    a = cv2.resize(a, (W, H), interpolation=cv2.INTER_LINEAR)[..., None]
    tile[:] = (tile * (1 - a) + np.array(ROAD, np.float32) * a).astype(np.uint8)


def render(scene, view):
    cam = Cam(view)
    img = np.full((H, W, 3), BG, np.uint8)
    if scene.get("sunset"):                                            # driving into the sunset: warm sky, sun ahead
        hy = float(cam.project([(400.0, 0.0, 0.0)])[0][0, 1])           # the horizon straight ahead
        ys = np.arange(H, dtype=np.float32)[:, None]
        top, mid = np.array([60, 28, 34], np.float32), np.array([70, 140, 245], np.float32)   # BGR: dusk violet -> amber
        u = np.clip((ys - (hy - 520)) / 520, 0, 1)[..., None]
        sky = top * (1 - u) + mid * u
        dusk = np.exp(-np.clip(ys - hy, 0, None) / 260.0)[..., None]              # ground below the horizon: dusk haze
        ground = np.array(BG, np.float32)[None, None, :] * (1 - dusk) + np.array([78, 52, 70], np.float32) * dusk
        col = np.where((ys < hy)[..., None], sky, ground)                        # [H, 1, 3]

        img = np.broadcast_to(col, (H, W, 3)).astype(np.uint8).copy()
        sp, _ = cam.project([(1000.0, 0.0, 105.0)])                     # the sun, ~6 deg up, straight ahead
        glow = np.zeros((H, W), np.float32)
        cv2.circle(glow, (int(sp[0, 0]), int(sp[0, 1])), 38, 1.0, -1, cv2.LINE_AA)
        halo = cv2.GaussianBlur(glow, (0, 0), 90) * 2.5 + cv2.GaussianBlur(glow, (0, 0), 12)
        img = np.clip(img + halo[..., None] * np.array([150, 215, 255], np.float32), 0, 255).astype(np.uint8)
        band = np.exp(-((ys - hy) / 22.0) ** 2)                         # a warm haze line on the horizon
        img = np.clip(img + band[..., None] * np.array([40, 90, 140], np.float32), 0, 255).astype(np.uint8)
    yy, xx = np.mgrid[0:H:40, 0:W:40]
    if not scene.get("sunset"):
        img[yy + 20, xx + 20] = DOTS                                    # the explainers' dot grid
    # ---- the ground tile (everything flat is drawn here, then faded at the window's edge) ----
    tile = np.zeros_like(img)
    x0, x1, y0, y1 = WIN
    win = np.array([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])
    _poly(tile, cam.project(win)[0], GROUND)
    for gx in np.arange(math.ceil(x0), x1, 2.0):                      # faint 2 m grid on the ground
        _line(tile, cam.project([(gx, y0), (gx, y1)])[0], GRIDLINE, 1)
    for gy in np.arange(math.ceil(y0), y1, 2.0):
        _line(tile, cam.project([(x0, gy), (x1, gy)])[0], GRIDLINE, 1)
    if scene.get("road_raster_far") is not None:                       # 7 Dec: the far look-ahead's road, coarse, under
        _road_surface(tile, cam, scene["road_raster_far"], blur=0.8)     # the fine near raster
    if scene.get("road_raster") is not None:
        _road_surface(tile, cam, scene["road_raster"])
    elif scene.get("road") is not None and len(scene["road"]) >= 3:
        _poly(tile, cam.project(clip_to_window(scene["road"]))[0], ROAD)
    for poly, label, alpha in scene.get("junctions", []):           # junction box: a lighter wash + glowing outline
        P = clip_to_window(poly)
        if len(P) >= 3:
            q = cam.project(P)[0]
            _poly(tile, q, tuple(int(min(255, v * 1.6 + 20)) for v in ROAD), 0.55 * alpha)
            _line(tile, q, tuple(int(v * alpha) for v in KERB), 2, True)
    for poly, label, alpha, sel in scene.get("spots", []):
        P = clip_to_window(poly)
        if len(P) < 3:
            continue
        pulse = 0.75 + 0.25 * math.sin(scene.get("t", 0.0) * 4.0) if sel else 0.7
        _poly(tile, cam.project(P)[0], tuple(int(v * 0.45) for v in SPOT), 0.55 * alpha * pulse)
    paint = np.zeros_like(img)
    for item in scene.get("lanes", []):                                # (polylines, alpha[, colour]) - colour: HILITE (9 Dec)
        pl, alpha = item[:2]
        lc = item[2] if len(item) > 2 else LANE
        for seg in pl:
            seg = seg[in_window(seg)]
            if len(seg) >= 2:
                _line(paint, cam.project(seg)[0], tuple(int(v * alpha) for v in lc), 6 if len(item) > 2 else 3)
    for kb in scene.get("kerbs", []):                                  # (polyline, alpha, dotted[, colour])
        pl, alpha = kb[0], kb[1]
        dotted = kb[2] if len(kb) > 2 else False
        pl = pl[in_window(pl)]
        if len(pl) < 2:
            continue
        col = tuple(int(v * alpha) for v in (kb[3] if len(kb) > 3 else KERB))
        if not dotted:
            _line(paint, cam.project(pl)[0], col, 7 if len(kb) > 3 else 5)
        else:                                                          # an unsure edge: dotted, 0.5 m on / 0.7 m off
            ds = np.r_[0, np.cumsum(np.hypot(*np.diff(pl, axis=0).T))]
            for a0 in np.arange(0, ds[-1], 1.2):
                seg = np.array([np.interp(q, ds, pl[:, 0]) for q in (a0, a0 + 0.5)]), np.array([np.interp(q, ds, pl[:, 1]) for q in (a0, a0 + 0.5)])
                _line(paint, cam.project(np.stack(seg, 1))[0], col, 4)
    for pl in scene.get("outline", []):                                # seen road edges round corners / side roads
        pl = pl[in_window(pl)]
        if len(pl) >= 2:
            _line(paint, cam.project(pl)[0], KERB, 5)
    for pl, alpha in scene.get("ways", []):                            # the ways on at a junction: soft arrows
        pl = pl[in_window(pl)]
        if len(pl) >= 3:
            col = tuple(int(v * 0.8 * alpha) for v in LANE)
            _line(paint, cam.project(pl)[0], col, 4)
            d = pl[-1] - pl[-3]
            d = d / (np.linalg.norm(d) + 1e-6)
            n_ = np.array([-d[1], d[0]])
            head = np.array([pl[-1] + d * 0.9, pl[-1] + n_ * 0.7, pl[-1] - n_ * 0.7])
            _poly(paint, cam.project(head)[0], col)
    for poly, label, alpha, sel in scene.get("spots", []):
        P = clip_to_window(poly)
        if len(P) >= 3:
            _line(paint, cam.project(P)[0], tuple(int(v * alpha) for v in SPOT), 4, True)
    if scene.get("hl"):                                                # HILITE (9 Dec): where each part of the map came from
        for pls, col in zip(scene["hl"], (HL_CAM, HL_SAT)):
            m_ = np.zeros(tile.shape[:2], np.uint8)
            for pl in pls:
                pl = pl[in_window(pl)]
                for a_, b_ in zip(pl[:-1], pl[1:]):                    # a 6 m wide band round every line, in WORLD metres
                    d_ = b_ - a_
                    n_ = np.array([-d_[1], d_[0]]) / (np.linalg.norm(d_) + 1e-6) * 3.0
                    q, _ = cam.project(np.array([a_ + n_, b_ + n_, b_ - n_, a_ - n_]))
                    if np.isfinite(q).all():
                        cv2.fillConvexPoly(m_, np.round(q).astype(np.int32), 255, cv2.LINE_AA)
            m_ = cv2.GaussianBlur(cv2.morphologyEx(m_, cv2.MORPH_CLOSE, np.ones((61, 61), np.uint8)), (0, 0), 6)
            a = (m_.astype(np.float32) / 255 * 0.45)[..., None]
            tile = (tile * (1 - a) + np.array(col, np.float32) * a).astype(np.uint8)
    tile = cv2.add(tile, paint)
    tile = cv2.add(tile, (cv2.GaussianBlur(paint, (0, 0), 6) * 0.8).astype(np.uint8))      # glow
    rt = scene.get("route")                                            # GPS ROUTE (30 Nov): satnav blue ribbon + arrowhead
    if rt is not None and len(rt) >= 2:
        ok = in_window(rt, 2.5)
        stop = int(np.argmin(ok[1:])) + 1 if not ok[1:].all() else len(rt)          # up to the first exit from the view
        arc = np.r_[0, np.cumsum(np.hypot(*np.diff(rt, axis=0).T))]
        rt = rt[:stop][(arc[:stop] <= 25.0) & ok[:stop]]                            # arrow ends 25 m on: inside the shot
        if len(rt) >= 2:
            over = tile.copy()
            _line(over, cam.project(rt)[0], ROUTE, 30)
            d = rt[-1] - rt[max(0, len(rt) - 4)]
            d = d / (np.linalg.norm(d) + 1e-6)
            n_ = np.array([-d[1], d[0]])
            _poly(over, cam.project(np.array([rt[-1] + d * 1.6, rt[-1] + n_ * 1.1, rt[-1] - n_ * 1.1]))[0], ROUTE)
            tile = cv2.addWeighted(over, 0.8, tile, 0.2, 0)
    if scene.get("ghost"):                                             # TRUTH MAP ghost: CARLA's road, thin amber
        for pl, kind in scene.get("truth", []):
            pl = pl[in_window(pl)]
            if len(pl) >= 2:
                _line(tile, cam.project(pl)[0], TRUTH, 3 if kind == "edge" else 2)
    # fade the tile out toward the window edge
    mask = np.zeros((H, W), np.uint8)
    inner = np.array([(x0 + 2.5, y0 + 2.0), (x1 - 3.0, y0 + 2.0), (x1 - 3.0, y1 - 2.0), (x0 + 2.5, y1 - 2.0)])
    cv2.fillPoly(mask, [np.round(cam.project(inner)[0] * 16).astype(np.int32)], 255, cv2.LINE_AA, 4)
    mask = cv2.GaussianBlur(mask, (0, 0), 45).astype(np.float32)[..., None] / 255.0
    hard = np.zeros((H, W), np.uint8)
    cv2.fillPoly(hard, [np.round(cam.project(win)[0] * 16).astype(np.int32)], 255, cv2.LINE_AA, 4)
    mask = np.minimum(mask * 1.25, hard.astype(np.float32)[..., None] / 255.0)
    img = (img * (1 - mask) + tile * mask).astype(np.uint8)
    # ---- the cars, far to near (parked: solid; mine: glass) ----
    things = [(x, y, th, L, a, False) for x, y, th, L, a in scene.get("cars", [])]
    things += [(x, y, th, L, a, "mover") for x, y, th, L, a in scene.get("movers", [])]
    things.append((0.0, 0.0, 0.0, CAR_L, 1.0, True))
    things += [(x, y, 0.0, 0.0, a, "ped") for x, y, a in scene.get("peds", [])]
    things.sort(key=lambda c: -np.linalg.norm(np.array([c[0], c[1], 0.7]) - cam.pos))
    for x, y, th, L, a, glass in things:
        if glass is False and not in_window(np.array([[x, y]]), 1.0)[0]:     # moving cars: shown far beyond the tile
            continue
        if glass == "ped":
            draw_person(img, cam, x, y, a); continue
        if glass is True and HL.available():                         # OUR car = the teal Model 3 (8 Dec)
            draw_hero(img, cam, x, y, th, a); continue
        draw_car(img, cam, x, y, th, L, MOVER if glass == "mover" else (GLASS if glass else CAR_BLUE), a, glass is True)
    # ---- labels (on top) ----
    for poly, label, alpha in scene.get("junctions", []):
        c = clip_to_window(poly)
        if len(c) and alpha > 0.3:
            p, _ = cam.project(np.c_[c.mean(0)[None, :], [[0.6]]])
            (tw, th_), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_DUPLEX, 0.9, 2)
            org = (int(p[0, 0]) - tw // 2, int(p[0, 1]))
            cv2.putText(img, label, org, cv2.FONT_HERSHEY_DUPLEX, 0.9, (0, 0, 0), 5, cv2.LINE_AA)
            cv2.putText(img, label, org, cv2.FONT_HERSHEY_DUPLEX, 0.9, tuple(int(v * alpha) for v in KERB), 2, cv2.LINE_AA)
    for poly, label, alpha, sel in scene.get("spots", []):
        if label and alpha > 0.3:
            c = clip_to_window(poly)
            if len(c):
                p, z = cam.project(np.c_[c.mean(0)[None, :], [[1.2]]])          # floats just above the space
                org = (int(p[0, 0]), int(p[0, 1]))
                (tw, th_), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_DUPLEX, 1.1, 2)
                org = (org[0] - tw // 2, org[1] + th_ // 2)
                cv2.putText(img, label, org, cv2.FONT_HERSHEY_DUPLEX, 1.1, (0, 0, 0), 6, cv2.LINE_AA)
                cv2.putText(img, label, org, cv2.FONT_HERSHEY_DUPLEX, 1.1, tuple(min(255, int(v * 0.5 + 128)) for v in SPOT), 2, cv2.LINE_AA)
    return img
