r"""WORLD MAP (26 Nov, Vadim): a steady, good-looking map around the car, built for parking now and forward driving later.
  WINDOW   a rectangle around my car: 6 car lengths ahead (was 4), 3 behind, 9 m to each side.
  HISTORY  every frame's camera classes (road / lane line / kerb+footpath / vehicle) are laid into ONE street map in a
           fixed frame (my car moves, the street does not), so the map keeps what it saw.
  STEADY   nothing is drawn from raw pixels. What is drawn are FITTED shapes:
             kerbs      - a smooth curve per side (road -> kerb boundary, robust quadratic along the street);
             lane lines - offsets parallel to the kerb (peaks of the lane-paint histogram), dashes where the paint is;
             cars       - known-size boxes along the kerb (from the NEAR edges of vehicles, which flat projection
                          does not smear), tracked by position;
             free spots - the gaps between parked cars that fit my car (+0.8 m).
           Every shape is eased toward its newest fit (Smoother), so the picture never twitches.
Frames: the STREET frame - s along the street (my drive-up direction), d to the left; metres.
Input: worldmap_data.py cache. Drawing: mapview.render(state, view). Film: map_film.py."""
import math

import cv2
import numpy as np

import bev as B
import tesla_rig as T

ROAD, LANE, KERB, VEH = 1, 2, 3, 4
UNKNOWN = 255                                    # not seen (outside a camera, or my own body)
CAR_L, CAR_W, CENTRE = 4.72, 1.85, 1.39          # Model 3; car centre is 1.39 m ahead of the rear axle
WIN_FWD, WIN_BACK, WIN_SIDE = 6 * CAR_L + CAR_L / 2, 3 * CAR_L + CAR_L / 2, 12.0   # from the car centre
RES = 0.1
PX0, PX1, PY = -17.0, 35.0, 15.0                 # projection grid around the rear axle (car frame)
MAX_RANGE = {"front": 32.0, "back": 13.0, "left_repeater": 15.0, "right_repeater": 15.0}
KERB_GAP, PARKED_W = 0.30, 1.90                  # parked cars: 0.3 m off the kerb, 1.9 m wide
import os as _os
BUMPER_H = float(_os.environ.get("BUMPER_H", "0.0"))
NEAR_KERB_MIN = float(_os.environ.get("NEAR_KERB_MIN", "1"))   # car sides as kerb evidence: min near-edge hits per cell   # lowest visible part of a parked car (m), tuned on the sim truth


class Projector:
    """camera class maps -> one class per ground cell around the car (car frame: x fwd from the rear axle, y left)"""
    def __init__(self):
        rig = T.rig()
        xs = np.arange(PX0, PX1, RES) + RES / 2
        ys = np.arange(PY, -PY, -RES) - RES / 2
        self.gx, self.gy = np.meshgrid(xs, ys, indexing="ij")          # rows = x (fwd), cols = y (left -> right)
        P = np.stack([self.gx, self.gy, np.zeros_like(self.gx)], -1).reshape(-1, 3)
        under = (np.abs(self.gx - CENTRE) < CAR_L / 2 + 0.15) & (np.abs(self.gy) < CAR_W / 2 + 0.15)
        best = np.full(P.shape[0], -1.0)
        self.owner = np.full(P.shape[0], -1)
        self.maps, self.cam_xy = {}, {}
        for k, cam in enumerate(T.CAMS):
            p = rig[cam]
            R = B.rot(*(math.radians(p[a]) for a in ("yaw_deg", "pitch_down_deg", "roll_deg")))
            c = np.array(p["xyz_m"])
            q = (P - c) @ R
            f = T.W / 2 / math.tan(math.radians(T.PINHOLE_FOV[cam] / 2))
            z = np.maximum(q[:, 2], 1e-6)
            u, v = f * q[:, 0] / z + T.W / 2, f * q[:, 1] / z + T.H / 2
            dist = np.hypot(P[:, 0] - c[0], P[:, 1] - c[1])
            ok = (q[:, 2] > 0.3) & (u >= 0) & (u < T.W - 1) & (v >= 0) & (v < T.H - 1) & (dist < MAX_RANGE[cam])
            ok &= ~under.ravel()
            score = np.where(ok, q[:, 2] / np.linalg.norm(q, axis=1), -1)
            take = score > best
            best[take], self.owner[take] = score[take], k
            sh = self.gx.shape
            self.maps[cam] = ((u / 2).reshape(sh).astype(np.float32), (v / 2).reshape(sh).astype(np.float32))
            self.uv_full = getattr(self, "uv_full", {}); self.uv_full[cam] = (u.reshape(sh).astype(np.float32), v.reshape(sh).astype(np.float32))
            self.cam_xy[cam] = c[:2]
            self.cam_z = getattr(self, "cam_z", {}); self.cam_z[cam] = float(c[2])
            self.cam_Rc = getattr(self, "cam_Rc", {}); self.cam_Rc[cam] = (R, c, f)
        self.owner = self.owner.reshape(self.gx.shape)
        best = best.reshape(self.gx.shape)
        d = np.hypot(self.gx - CENTRE, self.gy)
        self.weight = np.where(self.owner >= 0, np.clip(best, 0, 1) / (1 + (d / 9.0) ** 2), 0).astype(np.float32)
        # near-edge bins: for vehicles, the nearest cell along each 1-degree ray from the camera that owns it
        self.ray_bin, self.ray_dist = np.zeros(self.gx.shape, np.int32), np.zeros(self.gx.shape, np.float32)
        self.perp = np.zeros(self.gx.shape, np.float32)
        for k, cam in enumerate(T.CAMS):
            m = self.owner == k
            cx, cy = self.cam_xy[cam]
            a = np.degrees(np.arctan2(self.gy - cy, self.gx - cx))
            self.ray_bin[m] = (k * 400 + np.floor(a[m]) + 180).astype(np.int32)
            self.ray_dist[m] = np.hypot(self.gx - cx, self.gy - cy)[m]
            self.perp[m] = np.abs(np.sin(np.radians(a[m])))      # 1 = the ray looks straight across the street

    def classes(self, cm, body):
        out = np.full(self.gx.shape, UNKNOWN, np.uint8)            # 0 = seen, not road/lane/kerb/car (grass, barrier...)
        for k, cam in enumerate(T.CAMS):
            c = cm[cam].copy()
            bm = body[cam]
            if bm.shape != c.shape:                                   # a camera recorded at another size (7 Dec: full-res front)
                bm = cv2.resize(bm.astype(np.uint8), (c.shape[1], c.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
            c[bm] = UNKNOWN                                           # my own body: not seen
            w = cv2.remap(c, *self.maps_for(cam, c.shape), cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=UNKNOWN)
            m = self.owner == k
            out[m] = w[m]
        return out

    def maps_for(self, cam, shape):
        """remap tables for a class map of this size (any resolution; half the pinhole size is the stored default)"""
        s = shape[1] / T.W
        if abs(s - 0.5) < 1e-6:
            return self.maps[cam]
        key = (cam, shape)
        self._mcache = getattr(self, "_mcache", {})
        if key not in self._mcache:
            u, v = self.uv_full[cam]
            self._mcache[key] = ((u * s).astype(np.float32), (v * s).astype(np.float32))
        return self._mcache[key]

    def near_vehicle(self, cls):
        """cells that are the nearest vehicle cell along their camera ray (the side of a parked car facing me)"""
        m = (cls == VEH) & (self.owner >= 0)
        if not m.any():
            return np.zeros((0, 2))
        idx = np.flatnonzero(m)
        b, dd = self.ray_bin.ravel()[idx], self.ray_dist.ravel()[idx]
        o = np.lexsort((dd, b))
        first = np.r_[True, b[o][1:] != b[o][:-1]]
        sel = idx[o][first]
        gx, gy = self.gx.ravel()[sel], self.gy.ravel()[sel]
        mine = (np.abs(gx - CENTRE) < CAR_L / 2 + 1.0) & (np.abs(gy) < CAR_W / 2 + 0.9)    # my own body at the image edges
        far = np.where(self.owner.ravel()[sel] == T.CAMS.index("front"), 30.0, 12.0)   # the front camera sees cars 30 m out
        sel = sel[(self.ray_dist.ravel()[sel] < far) & ~mine]
        # BUMPER HEIGHT: the nearest part of a car a camera sees is the bottom of its bumper / sill, ~BUMPER_H above the
        # road. Flat-ground projection puts it too far out along the ray; pull it back by (h_cam - h) / h_cam.
        own = self.owner.ravel()[sel]
        x, y = self.gx.ravel()[sel].copy(), self.gy.ravel()[sel].copy()
        for k, cam in enumerate(T.CAMS):
            m = own == k
            cx, cy = self.cam_xy[cam]
            # car ENDS (rays along the street) show the bumper's underside; car SIDES go almost down to the road
            along = np.cos(np.arctan2(y[m] - cy, x[m] - cx)) ** 2
            f = np.clip((self.cam_z[cam] - BUMPER_H * along) / self.cam_z[cam], 0.0, 1.0)
            x[m] = cx + (x[m] - cx) * f; y[m] = cy + (y[m] - cy) * f
        return np.stack([x, y], 1)


FAR_MAX = float(_os.environ.get("FAR_MAX", "140"))   # 7 Dec (detection baseline: 0 % found past 100 m; the 1280 x 960
FAR_CAMS = {"front": (8.0, FAR_MAX)}                  # front camera shows 58-66 % of cars at 100-140 m)
SPLIT_FAR_W = float(_os.environ.get("SPLIT_FAR_W", "0.5"))   # m: a FARTHER car peeking out beside a nearer one may be
                                                      # this narrow (the nearer side still needs min_w: not a wheel)          # image-space car finder: camera -> (min, max) ground range of a wheel (m)
V0_SD = float(_os.environ.get("V0_SD", "15"))
MOV_K = float(_os.environ.get("MOV_K", "2.5"))
SIG_K = float(_os.environ.get("SIG_K", "1.0"))
FAR_OFF = 1.6                                # car centre lies 1.6 m beyond its nearest wheel contact (sim truth, town3)


def _split_cars(bot, R, c, f, sc, min_w=1.4):
    """column pieces of one vehicle blob: split where the blob's bottom steps by 2+ rows (a nearer car beside a
    further one), but only if BOTH sides are at least min_w m wide at their own range (a wheel below a sill is not
    a car) -> [(col0, col1)]"""
    w = len(bot)
    best, k_ = 1, None
    for k in range(1, w):
        st_ = abs(int(bot[k]) - int(bot[k - 1]))
        if st_ >= 2 and st_ > best:
            def wide(lo, hi, mw):
                d = R @ np.array([0.0, (sc * (bot[lo:hi].max() + 0.5) - T.H / 2) / f, 1.0])
                if d[2] > -1e-4:
                    return False
                r = -c[2] / d[2]                                  # ray length to the road ~ the range
                return (hi - lo) * sc / f * r >= mw
            far_left = bot[:k].max() < bot[k:].max()              # the side whose lowest row is HIGHER is farther away
            if wide(0, k, SPLIT_FAR_W if far_left else min_w) and wide(k, w, min_w if far_left else SPLIT_FAR_W):
                best, k_ = st_, k
    if k_ is None:
        return [(0, w)]
    a = _split_cars(bot[:k_], R, c, f, sc, min_w)
    b = _split_cars(bot[k_:], R, c, f, sc, min_w)
    return a + [(k_ + p, k_ + q) for p, q in b]


def far_cars(pr, cm, body):
    """FAR CARS (Vadim, 26 Nov: 'cars can be detected a lot further out'): the ground grid ends ~30 m ahead, the
    front camera sees cars at 100 m. Each vehicle blob in the class map: its LOWEST pixel = a wheel on the road ->
    flat-ground range along that pixel's ray; the car centre lies FAR_OFF beyond it (away from me); its sideways
    centre = the blob's middle column at that range. Car frame (x fwd from the rear axle, y left) -> [(x, y, L)]"""
    out = []
    for cam, (r0, r1) in FAR_CAMS.items():
        R, c, f = pr.cam_Rc[cam]
        m = ((cm[cam] == VEH) & ~body[cam]).astype(np.uint8)
        n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        sc = T.W / m.shape[1]                                     # class maps are half the pinhole size
        pieces = []
        for k in range(1, n):
            u0, v0, w, h, a = st[k]
            if a < 3 or v0 + h >= m.shape[0] - 1:                 # touching the image bottom: the grid's job
                continue
            sub = lab[v0:v0 + h, u0:u0 + w] == k
            bot = v0 + h - 1 - np.argmax(sub[::-1], 0)            # lowest row of the blob in each column
            for p0, p1 in _split_cars(bot, R, c, f, sc):         # two cars that touch in the picture: one each
                pieces.append((u0 + p0, u0 + p1, bot[p0:p1].max()))
        for u_a, u_b, vlow in pieces:
            vb = vlow + 0.5                                       # lowest row of the car (a tyre on the road)
            d = R @ np.array([(sc * (u_a + u_b) / 2 - T.W / 2) / f, (sc * vb - T.H / 2) / f, 1.0])
            if d[2] > -1e-4:
                continue
            g = c - c[2] / d[2] * d
            rng = math.hypot(g[0] - c[0], g[1] - c[1])
            if not (r0 <= rng <= r1) or abs(g[1]) > 15:
                continue
            ux = (g[:2] - c[:2]) / rng                             # away from me along the ray
            out.append((float(g[0] + FAR_OFF * ux[0]), float(g[1] + FAR_OFF * ux[1]), 4.6))
    return out


PERSON = 5                                            # class code of a person (seg_bev palette; CARLA C_LUT)
PED_RANGE = (1.5, float(_os.environ.get("PED_MAX", "140")))   # m: pedestrian finder range (front camera)
PED_FOOT_Z = float(_os.environ.get("PED_FOOT_Z", "0.12"))   # m: feet stand on the PAVEMENT, a kerb above the road
                                                      # (7 Dec: on the road plane, people came out +6 % too far)
PED_W = float(_os.environ.get("PED_W", "0.75"))       # m: one person's width in the picture (a wider blob = a group)


def far_peds(pr, cm, body):
    """PEDESTRIANS (7 Dec, detection baseline: 0 % found, no layer). Same idea as far_cars on the FRONT camera: each
    person blob in the class map, its LOWEST pixel = the feet on the road / pavement -> flat-ground range along that
    pixel's ray; the person stands 0.2 m beyond the feet's front edge. A blob wider than one person at its range
    (people walking together merge in a class picture) is cut into round(width / PED_W) people, and each piece's own
    lowest row sets its range. A blob shorter than 0.6 m tall at its range is noise (a bag, a sign), taller than
    2.6 m is not one standing person (a poster, a bus advert). Car frame (x fwd from the rear axle, y left) ->
    [(x, y, 0.6)]"""
    out = []
    cam = "front"
    R, c, f = pr.cam_Rc[cam]
    m = ((cm[cam] == PERSON) & ~body[cam]).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    sc = T.W / m.shape[1]
    r0, r1 = PED_RANGE

    cls = cm[cam]

    def foot_z(ua, ub, vb):
        """what the feet stand on: the class just BELOW them; road / lane paint = the road plane (crossing), anything
        else (footpath, kerb, grass) = a pavement PED_FOOT_Z up (7 Dec: one height for all put crossers 8 % short)"""
        below = cls[vb + 1:vb + 4, ua:ub]
        below = below[(below != PERSON) & (below != UNKNOWN)]
        if below.size == 0:
            return PED_FOOT_Z
        return 0.0 if np.isin(below, (ROAD, LANE)).mean() >= 0.5 else PED_FOOT_Z

    def ground(u, v, zf=PED_FOOT_Z):
        d = R @ np.array([(sc * u - T.W / 2) / f, (sc * v - T.H / 2) / f, 1.0])
        if d[2] > -1e-4:
            return None, None
        g = c + (zf - c[2]) / d[2] * d
        return g, math.hypot(g[0] - c[0], g[1] - c[1])
    for k in range(1, n):
        u0, v0, w, h, a = st[k]
        if a < 4 or v0 + h >= m.shape[0] - 1:
            continue
        sub = lab[v0:v0 + h, u0:u0 + w] == k
        g, rng = ground(u0 + w / 2, v0 + h - 0.5)
        if g is None or not (r0 <= rng <= r1):
            continue
        mpp = sc / f * rng                                        # metres per class-map pixel at this range
        if not (0.6 <= h * mpp <= 2.6):
            continue
        npp = max(1, int(round(w * mpp / PED_W)))
        cols = np.linspace(0, w, npp + 1).round().astype(int)
        for p0, p1 in zip(cols[:-1], cols[1:]):
            colm = sub[:, p0:p1].any(0)
            if p1 <= p0 or colm.mean() < 0.3:
                continue
            rows = np.where(sub[:, p0:p1].any(1))[0]
            vb = v0 + rows.max()
            g, rng = ground(u0 + (p0 + p1) / 2, vb + 0.5, foot_z(u0 + p0, u0 + p1, vb))
            if g is None or not (r0 <= rng <= r1) or abs(g[1]) > 20:
                continue
            ux = (g[:2] - c[:2]) / rng
            out.append((float(g[0] + 0.2 * ux[0]), float(g[1] + 0.2 * ux[1]), 0.6))
    return out


class StreetGrid:
    """class evidence in the STREET frame (s along, d left), 10 cm cells, laid down frame after frame"""
    def __init__(self, s0, s1, d0, d1):
        self.s0, self.d1 = s0, d1
        self.ns, self.nd = int((s1 - s0) / RES), int((d1 - d0) / RES)
        self.acc = np.zeros((7, self.nd, self.ns), np.float32)       # road lane kerb veh seen near-veh ground-seen-square-on
        self.s = s0 + (np.arange(self.ns) + 0.5) * RES
        self.d = d1 - (np.arange(self.nd) + 0.5) * RES

    def idx(self, s, d):
        j = ((s - self.s0) / RES).astype(np.int64); i = ((self.d1 - d) / RES).astype(np.int64)
        ok = (j >= 0) & (j < self.ns) & (i >= 0) & (i < self.nd)
        return i * self.ns + j, ok

    def add(self, pr, cls, near, pose):
        x, y, th = pose
        c, s_ = math.cos(th), math.sin(th)
        S = x + pr.gx * c - pr.gy * s_; D = y + pr.gx * s_ + pr.gy * c
        flat, ok = self.idx(S.ravel(), D.ravel())
        w = pr.weight.ravel()
        cl = cls.ravel()
        seen = ok & (cl != UNKNOWN) & (w > 0)                     # background (grass, barrier) counts as seen too
        n = self.ns * self.nd
        for ch, code in enumerate((ROAD, LANE, KERB, VEH)):
            m = seen & (cl == code)
            self.acc[ch].ravel()[:] += np.bincount(flat[m], w[m], n)
        self.acc[4].ravel()[:] += np.bincount(flat[seen], w[seen], n)
        sq = seen & np.isin(cl, (ROAD, LANE, KERB)) & (pr.perp.ravel() > 0.85)            # ground seen square-on
        self.acc[6].ravel()[:] += np.bincount(flat[sq], w[sq], n)
        if len(near):                                             # near-vehicle POINTS (car frame, bumper-corrected)
            f2, ok2 = self.idx(x + near[:, 0] * c - near[:, 1] * s_, y + near[:, 0] * s_ + near[:, 1] * c)
            self.acc[5].ravel()[:] += np.bincount(f2[ok2], minlength=n).astype(np.float32)

    def prob(self, ch):
        return self.acc[ch] / np.maximum(self.acc[4], 1e-6)


class RollingGrid(StreetGrid):
    """THE ROLLING EGO GRID (26 Nov): a FIXED-size evidence grid around my car (street-aligned, so no resampling blur),
    scrolled by whole cells as I move: the cells that leave behind are dropped, new ones ahead start empty.
    Memory and time per frame stay the same however far I drive. What must outlive the window is kept in the
    VECTOR layer (kerb lines, the parked-car strip, cars, spaces - see Smoother), which is the map itself."""
    def __init__(self, back=22.0, ahead=36.0, side=16.0):
        self.back, self.ahead, self.side = back, ahead, side
        super().__init__(-back, ahead, -side, side)
        self.c_s = self.c_d = None                                  # the cell-snapped centre in the street frame

    def recentre(self, s, d):
        """move the window to the car (street frame), shifting the evidence by whole cells"""
        cs, cd = round(s / RES) * RES, round(d / RES) * RES
        if self.c_s is None:
            self.c_s, self.c_d = cs, cd
        js, id_ = int(round((cs - self.c_s) / RES)), int(round((cd - self.c_d) / RES))
        if js or id_:
            a = np.zeros_like(self.acc)
            # new column j shows old column j + js; new row i shows old row i - id_ (rows run from +d down)
            sj0, sj1 = max(0, js), min(self.ns, self.ns + js)
            si0, si1 = max(0, -id_), min(self.nd, self.nd - id_)
            if sj1 > sj0 and si1 > si0:
                a[:, si0 + id_:si1 + id_, sj0 - js:sj1 - js] = self.acc[:, si0:si1, sj0:sj1]
            self.acc = a
            self.c_s, self.c_d = cs, cd
        self.s0, self.d1 = self.c_s - self.back, self.c_d + self.side
        self.s = self.s0 + (np.arange(self.ns) + 0.5) * RES
        self.d = self.d1 - (np.arange(self.nd) + 0.5) * RES


def robust_quad(s, d, w, iters=4, c=0.25):
    """weighted quadratic d(s) with Huber re-weighting; s centred for conditioning"""
    sm = s.mean()
    A = np.stack([np.ones_like(s), s - sm, (s - sm) ** 2], 1)
    ww = w.copy()
    for _ in range(iters):
        W_ = np.sqrt(ww)[:, None]
        p, *_ = np.linalg.lstsq(A * W_, d * W_[:, 0], rcond=None)
        r = np.abs(d - A @ p)
        ww = w * np.where(r < c, 1.0, c / np.maximum(r, 1e-6))
    return lambda q: p[0] + p[1] * (q - sm) + p[2] * (q - sm) ** 2


def runs(mask, min_len):
    """[start, end) index runs of True at least min_len long"""
    m = np.r_[False, mask, False].astype(np.int8)
    a, b = np.flatnonzero(np.diff(m) == 1), np.flatnonzero(np.diff(m) == -1)
    return [(i, j) for i, j in zip(a, b) if j - i >= min_len]


def robust_line(s, d, w, iters=5, c=0.2):
    """weighted straight line d(s) with Huber re-weighting"""
    sm = s.mean()
    A = np.stack([np.ones_like(s), s - sm], 1)
    ww = w.copy()
    for _ in range(iters):
        W_ = np.sqrt(ww)[:, None]
        p, *_ = np.linalg.lstsq(A * W_, d * W_[:, 0], rcond=None)
        r = np.abs(d - A @ p)
        ww = w * np.where(r < c, 1.0, c / np.maximum(r, 1e-6))
    return lambda q: p[0] + p[1] * (np.asarray(q) - sm)


def close_open(mask, close_n, open_n):
    """1-D close (fill gaps < close_n cells) then open (drop runs < open_n). Kernels are made ODD so they are centred:
    26 Nov - even kernels shift the result a cell forward in OpenCV, which moved every car end forward along the
    street and made the free space read 0.3 m long."""
    m = mask.astype(np.uint8)[None, :]
    if close_n > 1:
        k = close_n | 1
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((1, k), np.uint8), anchor=(k // 2, 0), borderType=cv2.BORDER_REPLICATE)
    if open_n > 1:
        k = open_n | 1
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((1, k), np.uint8), anchor=(k // 2, 0), borderType=cv2.BORDER_REPLICATE)
    return m[0].astype(bool)


class Fitter:
    """the shapes, fitted from the street grid as it is now"""
    def __init__(self, g):
        self.g = g

    def kerbs(self, car_d):
        """per side: (s samples, d samples) of the road -> kerb boundary, or None"""
        g = self.g
        pr, pk, pv, seen = g.prob(0) + g.prob(1), g.prob(2), g.prob(3), g.acc[4]
        pts = {}
        for side in (1, -1):
            pts_s, pts_d, pts_w = [], [], []
            for j in range(0, g.ns, 2):
                col_seen = seen[:, j] > 0.6
                if col_seen.sum() < 20:
                    continue
                order = np.argsort(np.abs(g.d - car_d) if side else g.d)
                dd = g.d
                sel = (side * (dd - car_d) > 1.0) & col_seen
                if not sel.any():
                    continue
                idx = np.flatnonzero(sel)
                idx = idx[np.argsort(side * (dd[idx] - car_d))]                     # outward from my lane
                k_ = (1.0 - pr[idx, j] - pv[idx, j]) > np.maximum(pr[idx, j], 0.35)   # road ENDS: kerb, grass or barrier
                # the first spot where 3 of the next 4 cells read kerb/footpath
                hit = np.convolve(k_.astype(int), np.ones(10, int), "valid") >= 8   # a metre of solid non-road (not a streak)
                if hit.any():
                    i0 = int(np.argmax(hit))
                    pts_s.append(g.s[j]); pts_d.append(dd[idx[i0]] - side * RES / 2)
                    pts_w.append(min(seen[idx[i0], j], 5.0))
                # parked cars hide the kerb: their near side (sharp, not smeared) + 2.2 m = the kerb behind them
                nv = np.flatnonzero((g.acc[5][:, j] >= NEAR_KERB_MIN) & (side * (dd - car_d) > 0.8) & (side * (dd - car_d) < 5.0))
                if len(nv):
                    face = dd[nv[np.argmin(side * (dd[nv] - car_d))]]
                    pts_s.append(g.s[j]); pts_d.append(face + side * (PARKED_W + KERB_GAP)); pts_w.append(3.0)
            if len(pts_s) >= 15:
                pts[side] = (np.array(pts_s), np.array(pts_d), np.array(pts_w))
        self.last_pts = pts                                  # (kept: where each edge was actually seen)
        return self.joint_kerbs(pts)

    def joint_kerbs(self, pts, max_deg=3.0, lam=400.0, iters=6, c=0.2):
        """both kerbs as PARALLEL straight lines with one shared direction, held near the street direction
        (ridge on the slope, |slope| <= 3 deg); Huber re-weighting drops smeared car pixels read as kerb"""
        if not pts:
            return {}
        sides = sorted(pts)
        S = np.concatenate([pts[k][0] for k in sides]); D = np.concatenate([pts[k][1] for k in sides])
        Wt = np.concatenate([pts[k][2] for k in sides])
        sm = S.mean()
        A = np.zeros((len(S), len(sides) + 1))
        o = 0
        for i, k in enumerate(sides):
            n = len(pts[k][0]); A[o:o + n, i] = 1.0; o += n
        A[:, -1] = S - sm
        ww = Wt.copy()
        for _ in range(iters):
            W_ = np.sqrt(ww)[:, None]
            AA = np.r_[A * W_, np.r_[np.zeros(len(sides)), math.sqrt(lam)][None, :]]
            bb = np.r_[D * W_[:, 0], 0.0]
            p, *_ = np.linalg.lstsq(AA, bb, rcond=None)
            r = np.abs(D - A @ p)
            ww = Wt * np.where(r < c, 1.0, c / np.maximum(r, 1e-6))
        b = float(np.clip(p[-1], -math.tan(math.radians(max_deg)), math.tan(math.radians(max_deg))))
        bp = self.paint_direction(max_deg)
        if bp is not None:                                               # lane paint knows the street's direction best
            b = bp
        out = {}
        for i, k in enumerate(sides):
            s_, d_, _ = pts[k]
            a = float(np.median(d_ - b * (s_ - sm)))                     # re-centre with the clamped slope
            f = (lambda a_, b_: (lambda q: a_ + b_ * (np.asarray(q) - sm)))(a, b)
            good = np.abs(d_ - f(s_)) < 0.4
            if good.sum() >= 12:
                out[k] = (f, float(s_[good].min()), float(s_[good].max()), int(good.sum()))
        return out

    def paint_direction(self, max_deg=3.0, step_deg=0.05):
        """the street direction from LANE PAINT (flat, so it projects without smear): the slope that lines the paint up
        most sharply across the street (sharpest histogram of d - slope * s). None if there is too little paint."""
        g = self.g
        m = (g.prob(1) > 0.4) & (g.acc[4] > 0.6)
        if m.sum() < 150:
            return None
        ii, jj = np.nonzero(m)
        S, D, Wt = g.s[jj], g.d[ii], g.acc[4][ii, jj]
        S = S - S.mean()
        best, bb = -1.0, 0.0
        for deg in np.arange(-max_deg, max_deg + 1e-9, step_deg):
            b = math.tan(math.radians(deg))
            h = np.bincount(np.floor((D - b * S) / 0.1 - (D - b * S).min() / 0.1).astype(int), Wt)
            sc = float((h ** 2).sum())
            if sc > best:
                best, bb = sc, b
        return bb

    def lanes(self, kerbs):
        """lane lines as offsets from a reference kerb: [(ref side, offset, s-runs)]; peaks closer than 0.8 m merge"""
        g = self.g
        if not kerbs:
            return []
        ref = 1 if 1 in kerbs else -1
        f = kerbs[ref][0]
        pl, seen = g.prob(1), g.acc[4]
        off = ref * (f(g.s)[None, :] - g.d[:, None])             # metres out from the kerb, into the road
        width = np.abs(f(g.s) - kerbs[-ref][0](g.s)) if -ref in kerbs else np.full(g.ns, 24.0)
        m = (pl > 0.3) & (seen > 0.6) & (off > 1.0) & (off < width[None, :] - 1.0)
        if m.sum() < 30:
            return []
        h, e = np.histogram(off[m], bins=np.arange(0, 24, 0.1), weights=seen[m])
        h = np.convolve(h, [0.25, 0.5, 0.25], "same")
        peaks = [i for i in range(1, len(h) - 1) if h[i] >= h[i - 1] and h[i] >= h[i + 1] and h[i] > max(8.0, 0.15 * h.max())]
        keep = []
        for i in sorted(peaks, key=lambda i: -h[i]):
            if all(abs(i - j) > 8 for j in keep):
                keep.append(i)
        out = []
        for i in sorted(keep)[:8]:
            o = (e[i] + e[i + 1]) / 2
            occ = close_open((m & (np.abs(off - o) < 0.2)).any(0), 6, 3)   # dashes: join < 0.6 m gaps, drop specks
            out.append((ref, o, [(g.s[a], g.s[b - 1]) for a, b in runs(occ, 4)]))
        return out

    def cars(self, kerbs, car_s=-1e9):
        """parked-car occupancy along each kerb: {side: (0/1 per street cell, seen per cell)} - near-vehicle edges in
        the parking band AND the cells there read 'vehicle'. The Smoother eases this profile and cuts it into boxes."""
        g = self.g
        out = {}
        for side, (f, lo, hi, _) in kerbs.items():
            off = side * (f(g.s)[None, :] - g.d[:, None])          # metres out from this kerb (into the road)
            band = (off > KERB_GAP - 0.2) & (off < KERB_GAP + PARKED_W + 0.7)
            occ = (g.acc[5] * band).sum(0) >= 2.0
            veh = ((g.prob(3) > 0.5) & (g.acc[4] > 0.15) & band).sum(0) >= 6     # far cells gather weight slowly:
            seen = ((g.acc[4] > 0.15) & band).sum(0) >= 6                          # a ratio needs only a little
            core = (off > KERB_GAP + 0.3) & (off < KERB_GAP + PARKED_W - 0.3)                   # where a car body would be
            free = ((g.acc[6] > 0.4) & core).sum(0) >= 0.4 * core.sum(0)   # ground seen square-on ACROSS it: no car
            on = close_open(occ & veh & ~free, 2, 3)
            prof = on.astype(np.float32)
            # AHEAD of me the front camera only sees a parked car's REAR face: known shape -> a 4.6 m car starts there
            # (0.6 = a guess, drawn see-through until I pass it and the side cameras confirm it)
            n46 = int(4.6 / RES)
            for a, b in runs(on, 3):
                if g.s[a] > car_s + 2.0 and (b - a) * RES < 3.5:
                    stop = min(g.ns, a + n46)
                    ext = np.arange(b, stop)
                    ext = ext[~free[ext]]
                    prof[ext] = np.maximum(prof[ext], 0.6)
            out[side] = (prof, (prof > 0) | free)                  # update only where there is a car or seen ground:
                                                                   # out of view = kept (memory), never dropped
        return out


class Smoother:
    """what is on screen eases toward the newest fit, at the film's frame rate -> nothing twitches"""
    def __init__(self, g_s, rate=0.10):
        self.g_s, self.rate, self.kerb, self.lanes, self.cars, self.prof = g_s, rate, {}, {}, [], {}
        self.kerb_fuse = {}

    def add_junctions(self, found):
        """junction objects: matched by overlap along the street, ends eased, confidence grows with each sighting"""
        for s0, s1, kind, side in found or []:
            best = next((j for j in self.junctions if j["s0"] - 3 < s1 and s0 < j["s1"] + 3 and j["kind"] == kind), None)
            if best is None:
                self.junctions.append(dict(s0=s0, s1=s1, kind=kind, side=side, hits=1, alpha=0.0))
            else:
                best["s0"] += 0.2 * (s0 - best["s0"]); best["s1"] += 0.2 * (s1 - best["s1"]); best["hits"] += 1
        for j in self.junctions:
            if j["hits"] >= 2:                                    # show fast: a junction ahead is news (was 3 / +0.06)
                j["alpha"] = min(1.0, j["alpha"] + 0.15)

    def update(self, kerbs, lanes, cars, s_grid, g_s=None, kerb_conf=None, kerb_segs=None):
        """g_s: the street positions of the evidence columns the car profiles came from (they move with a rolling grid)"""
        a = self.rate
        if g_s is not None:
            self.g_s = g_s
        if not hasattr(self, "kerb_support"):
            self.kerb_support = {}
        if not hasattr(self, "junctions"):
            self.junctions = []
        for sd, sg in (kerb_segs or {}).items():                 # where each edge has been SEEN (union, kept)
            sup = self.kerb_support.setdefault(sd, np.zeros(len(s_grid), bool))
            for a0, a1 in sg:
                sup[(s_grid >= a0) & (s_grid <= a1)] = True
        for side, (f, lo, hi, n) in kerbs.items():
            # FUSE the line over time (the window forgets; the vector layer must not): each frame's fit votes with
            # the number of kerb points behind it, into one running line (offset at s_ref + slope)
            s_ref = float(s_grid[len(s_grid) // 2])
            a_new, b_new = float(f(s_ref)), float(f(s_ref + 1.0) - f(s_ref))
            fu = self.kerb_fuse.setdefault(side, dict(a=a_new, b=b_new, w=0.0))
            w = float(n)
            fu["a"] = (fu["w"] * fu["a"] + w * a_new) / (fu["w"] + w)
            fu["b"] = (fu["w"] * fu["b"] + w * b_new) / (fu["w"] + w)
            fu["w"] = min(fu["w"] + w, 20000.0)
            d = fu["a"] + fu["b"] * (s_grid - s_ref)
            if side not in self.kerb:
                self.kerb[side] = dict(d=d, lo=lo, hi=hi, alpha=0.0)
            k = self.kerb[side]
            k["d"] += a * (d - k["d"]); k["lo"] = min(k["lo"], lo); k["hi"] = max(k["hi"], hi)   # seen once = kept
            k["alpha"] = min(1.0, k["alpha"] + 0.03)
            c_ = (kerb_conf or {}).get(side, 1.0)
            k["conf"] = k.get("conf", c_) + 0.05 * (c_ - k.get("conf", c_))      # eased: solid / dotted / hidden
        for ref, o, segs in lanes:                                # a lane = its offset from the kerb (0.9 m buckets)
            L = min((v for v in self.lanes.values() if v["ref"] == ref), key=lambda v: abs(v["o"] - o), default=None)
            if L is None or abs(L["o"] - o) > 0.9:
                L = self.lanes.setdefault((ref, round(o, 1)), dict(ref=ref, o=o, segs=segs, alpha=0.0))
            L["o"] += a * (o - L["o"]); L["segs"] = segs; L["alpha"] = min(1.0, L["alpha"] + 0.03)
        for side, (occ, seen) in cars.items():                    # parked cars: ease the occupancy PROFILE
            o = np.interp(s_grid, self.g_s, occ, left=0.0, right=0.0)          # outside the window: no evidence (np.interp
            sn = np.interp(s_grid, self.g_s, seen.astype(np.float32), left=0.0, right=0.0) > 0.5   # would repeat the edge)
            p = self.prof.setdefault(side, np.zeros_like(s_grid))
            up = o[sn] > p[sn]                                     # a car RISES fast (it is seen) and FALLS slowly
            p[sn] += np.where(up, 0.25, 0.06) * (o[sn] - p[sn])    # (only where ground is seen) -> early, no flicker
        raw = []
        step = s_grid[1] - s_grid[0]
        for side, p in self.prof.items():
            on = close_open(p > 0.5, 1, 2)
            for i, j in runs(on, int(2.0 / step)):
                s0, s1 = s_grid[i], s_grid[j - 1] + step
                n = max(1, int(round((s1 - s0) / 4.9)))           # two cars touching -> split (pieces fill the run:
                                                                  # the run's outer ends - the edges of a free space - stay put)
                for k in range(n):
                    a0, a1 = s0 + (s1 - s0) * k / n, s0 + (s1 - s0) * (k + 1) / n
                    raw.append(dict(side=side, mid=(a0 + a1) / 2, len=float(max(a1 - a0, 3.0)),
                                    conf=float(np.clip((p[i:j].mean() - 0.5) * 4, 0, 1))))
        # the boxes on screen follow the raw ones: matched to the nearest previous box, eased (no cell-size jumps)
        used = set()
        for c in self.cars:
            best = min((k for k, r in enumerate(raw) if r["side"] == c["side"] and k not in used),
                       key=lambda k: abs(raw[k]["mid"] - c["mid"]), default=None)
            if best is not None and abs(raw[best]["mid"] - c["mid"]) < 2.5:
                r = raw[best]; used.add(best)
                # ease the two ENDS (not centre + length: those lagged apart and left the ends 0.4-0.7 m out, which
                # made the free space look bigger): proportional, capped at 8 cm a frame -> glides, then settles
                e0, e1 = c["mid"] - c["len"] / 2, c["mid"] + c["len"] / 2
                t0, t1 = r["mid"] - r["len"] / 2, r["mid"] + r["len"] / 2
                step = lambda e, t: e + float(np.sign(t - e)) * min(abs(t - e) * 0.25, 0.08)
                e0, e1 = step(e0, t0), step(e1, t1)
                c["mid"], c["len"] = (e0 + e1) / 2, e1 - e0
                c["alpha"] += 0.08 * (r["conf"] - c["alpha"])
            else:
                c["alpha"] -= 0.04                                 # not seen any more: fade out
        for k, r in enumerate(raw):
            if k not in used:
                self.cars.append(dict(side=r["side"], mid=r["mid"], len=r["len"], alpha=0.0))
        self.cars = [c for c in self.cars if c["alpha"] > -0.01]


def junctions(g, lane_d, min_extra=4.0, min_len=5.0):
    """JUNCTIONS and SIDE ROADS from the road itself (26 Nov, Vadim: in town this matters most): going out from my lane,
    how far does the road reach on each side, column by column along the street? Where it suddenly reaches 4+ m
    further than usual on BOTH sides for 5+ m -> a junction; on ONE side -> a side road. -> [(s0, s1, kind)]"""
    M = ((g.prob(0) + g.prob(1)) > 0.5) & (g.acc[4] > 0.15)
    M = cv2.morphologyEx(M.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((11, 1), np.uint8)) > 0     # close < 1 m gaps across
    seen = g.acc[4] > 0.15
    r_c = int(np.clip((g.d1 - lane_d) / RES, 0, g.nd - 1))
    ext = {}
    for side, rows in ((1, np.arange(r_c, -1, -1)), (-1, np.arange(r_c, g.nd))):
        Ms, Ss = M[rows], seen[rows]
        stop = np.where((~Ms).any(0), np.argmax(~Ms, 0), len(rows))
        e = stop.astype(np.float32) * RES
        e[~Ss[0]] = np.nan                                            # my own row unseen: unknown (running into the unseen
        #                                                             is fine: the road reaches AT LEAST that far)
        ext[side] = e
    out = []
    base = {sd: np.nanmedian(e) if np.isfinite(e).sum() > 20 else np.nan for sd, e in ext.items()}
    if not all(np.isfinite(list(base.values()))):
        return out
    wide = {sd: np.nan_to_num(ext[sd], nan=0.0) > base[sd] + min_extra for sd in ext}
    for kind, mask in (("junction", wide[1] & wide[-1]), ("side road", wide[1] ^ wide[-1])):
        for a_, b_ in runs(close_open(mask, 11, 5), int(min_len / RES)):
            side = 0 if kind == "junction" else (1 if wide[1][a_:b_].mean() > 0.5 else -1)
            out.append((float(g.s[a_]), float(g.s[b_ - 1]), kind, side))
    return out


def car_boxes(pts, my_x=None):
    """THIS frame's cars from the near-vehicle points (car frame, x fwd from the rear axle, y left): points linked
    within 1 m are one car; a visible face is completed into a 4.6 x 1.9 m car extending AWAY from me (aligned with
    my street). -> [(x, y, length)] box centres"""
    if len(pts) < 4:
        return []
    my_x = CENTRE if my_x is None else my_x
    cell = 0.5
    ij = np.floor(pts / cell).astype(int); ij -= ij.min(0)
    M = np.zeros(ij.max(0) + 1, np.uint8); M[ij[:, 0], ij[:, 1]] = 1
    n, lab = cv2.connectedComponents(cv2.dilate(M, np.ones((3, 3), np.uint8)))
    lab_p = lab[ij[:, 0], ij[:, 1]]
    out = []
    for k in range(1, n):
        q = pts[lab_p == k]
        if len(q) < 4:
            continue
        x0, x1, y0, y1 = q[:, 0].min(), q[:, 0].max(), q[:, 1].min(), q[:, 1].max()
        if x1 - x0 > 7 or y1 - y0 > 3.5:                        # a parked row / a wall of cars: the parked layer's job
            continue
        L = max(4.6, x1 - x0)
        xc = (x0 + L / 2) if (x0 + x1) / 2 > my_x else (x1 - L / 2)        # extend away from me along the street
        yc = (y0 + y1) / 2 + np.sign((y0 + y1) / 2) * max(0.0, 1.9 - (y1 - y0)) / 2
        out.append((float(xc), float(yc), float(L)))
    return out


class Tracker:
    """MOVING CARS (26 Nov, Vadim): this frame's boxes -> tracks in the STREET frame. Along the street each track is a
    small KALMAN filter (position + speed) that knows how good each sighting is: a car 80 m out is a few pixels, its
    range good to metres; one 15 m out to decimetres. Across: eased. A track shows after 3 hits, coasts up to 0.6 s
    unseen. Moving = its speed is over 3 m/s AND clearly more than its own uncertainty (no jittery far 'movers')."""
    QA = float(_os.environ.get("QA", "3.0"))                    # how hard a car may change speed (m/s^2)

    def __init__(self):
        self.tracks, self.nid = [], 0

    @staticmethod
    def sigma(r):                                                # range error of one sighting r m away (front camera:
        return max(0.4, 0.25 + SIG_K * r * r / 1024.0)          # half a pixel row at 1.56 m up, f 328 px)

    def step(self, t, boxes, me_s=None):
        for tr in self.tracks:                                   # predict to now
            dt = t - tr["t"]
            if dt > 0:
                P = tr["P"]; q = self.QA ** 2
                tr["s"] += tr["vs"] * dt; tr["d"] += tr["vd"] * dt; tr["t"] = t
                tr["P"] = np.array([[P[0, 0] + 2 * dt * P[0, 1] + dt * dt * P[1, 1] + q * dt ** 4 / 4, P[0, 1] + dt * P[1, 1] + q * dt ** 3 / 2],
                                    [P[0, 1] + dt * P[1, 1] + q * dt ** 3 / 2, P[1, 1] + q * dt * dt]])
        rng = lambda s_: abs(s_ - me_s) if me_s is not None else 0.0
        pairs = []
        for i, tr in enumerate(self.tracks):
            for j, (s_, d_, L_) in enumerate(boxes):
                R_ = self.sigma(rng(s_)) ** 2
                m2 = (s_ - tr["s"]) ** 2 / (tr["P"][0, 0] + R_) + (d_ - tr["d"]) ** 2 / 0.8 ** 2
                if m2 < 9.0:
                    pairs.append((m2, i, j))
        used_t, used_b = set(), set()
        for m2, i, j in sorted(pairs):
            if i in used_t or j in used_b:
                continue
            tr, (s_, d_, L_) = self.tracks[i], boxes[j]
            R_ = self.sigma(rng(s_)) ** 2; P = tr["P"]
            K = P[:, 0] / (P[0, 0] + R_); r_ = s_ - tr["s"]
            tr["s"] += K[0] * r_; tr["vs"] += K[1] * r_
            tr["P"] = P - np.outer(K, P[0, :])
            rd = d_ - tr["d"]
            tr["d"] += 0.3 * rd; tr["vd"] = 0.8 * tr["vd"] + 0.02 * rd / 0.1
            tr["L"] += 0.2 * (L_ - tr["L"]); tr["hits"] += 1; tr["miss"] = 0
            used_t.add(i); used_b.add(j)
        for i, tr in enumerate(self.tracks):
            if i not in used_t:
                tr["miss"] += 1
        for j, (s_, d_, L_) in enumerate(boxes):
            if j not in used_b:
                self.tracks.append(dict(id=self.nid, t=t, s=s_, d=d_, vs=0.0, vd=0.0, L=L_, hits=1, miss=0, s0=s_, t0=t,
                                        P=np.diag([self.sigma(rng(s_)) ** 2, V0_SD ** 2])))
                self.nid += 1
        self.tracks = [tr for tr in self.tracks if tr["miss"] <= 6]
        out = []
        for tr in self.tracks:
            if tr["hits"] >= 3:
                sv = math.sqrt(max(tr["P"][1, 1], 0.0))
                out.append(dict(tr, moving=bool(tr["hits"] >= 4 and t - tr["t0"] > 0.6 and abs(tr["vs"]) > max(3.0, MOV_K * sv))))
        return out


def fuse_kerbs(fused, kerbs, cap=20000.0):
    """the window forgets, the map must not: each frame's kerb line votes (with its number of kerb points) into one
    running line per side (offset at s = 0 + slope); the seen stretch [lo, hi] only grows. -> kerbs in the same form"""
    out = {}
    for side, (f, lo, hi, n) in kerbs.items():
        a_new, b_new = float(f(0.0)), float(f(1.0) - f(0.0))
        fu = fused.setdefault(side, dict(a=a_new, b=b_new, w=0.0, lo=lo, hi=hi))
        fu["a"] = (fu["w"] * fu["a"] + n * a_new) / (fu["w"] + n)
        fu["b"] = (fu["w"] * fu["b"] + n * b_new) / (fu["w"] + n)
        fu["w"] = min(fu["w"] + n, cap); fu["lo"] = min(fu["lo"], lo); fu["hi"] = max(fu["hi"], hi)
    for side, fu in fused.items():
        out[side] = ((lambda a_, b_: (lambda q: a_ + b_ * np.asarray(q)))(fu["a"], fu["b"]), fu["lo"], fu["hi"], int(fu["w"]))
    return out


def build(cache, every=1, t_start=None, rolling=True):
    """the whole film's worth of map states (one per camera frame) from a worldmap_data cache.
    t_start (default: auto) skips anything before my last big turn (a U-turn: dead-reckoning heading drifts there,
    which would lay those frames down crooked)."""
    z = np.load(cache)
    ts, P = z["ts"], z["pose"].copy()
    P[:, 3] = np.unwrap(P[:, 3])                                 # heading near +-180 deg must not read as a U-turn
    t_rev = float(z["t_rev"])
    hd = lambda t: np.interp(t, P[:, 0], P[:, 3])
    if t_start is None:
        far = [t for t in P[:, 0] if t < t_rev and abs(hd(t) - hd(t_rev)) > math.radians(35)]
        t_start = (max(far) + 0.5) if far else 0.0
    keep = ts >= t_start
    ts = ts[keep]
    cms = {c: z[c][keep] for c in T.CAMS}
    body = {c: cv2.dilate(((v == VEH).mean(0) >= 0.6).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0 for c, v in cms.items()}
    pose = lambda t: np.array([np.interp(t, P[:, 0], P[:, k]) for k in (1, 2, 3)])
    # the street frame: my heading on the straight drive-up just before reversing, so s runs along the street
    m = (P[:, 0] >= t_start) & (P[:, 0] <= t_rev)
    a = float(np.median(P[m, 3])) if m.any() else 0.0
    print(f"  map from t {t_start:.1f} s (reverse at {t_rev:.1f} s), street heading {math.degrees(a):.0f} deg", flush=True)
    R = np.array([[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]])
    to_street = lambda p: np.r_[R @ p[:2], p[2] - a]
    sp = np.array([to_street(p) for p in P[P[:, 0] >= t_start, 1:]])
    s_range = (sp[:, 0].min() - 22, sp[:, 0].max() + 28)
    g = RollingGrid() if rolling else StreetGrid(s_range[0], s_range[1], sp[:, 1].min() - 14, sp[:, 1].max() + 14)
    import time as _t
    ms = []
    drive = (P[:, 0] >= t_start) & (P[:, 0] <= t_rev)
    lane_d = float(np.median([to_street(p)[1] for p in P[drive, 1:]])) if drive.any() else 0.0
    pr = Projector()
    fit = Fitter(g)
    trk = Tracker()
    fused = {}
    out = []
    for i in range(0, len(ts), every):
        ps = to_street(pose(ts[i]))
        t0_ = _t.perf_counter()
        if rolling:
            g.recentre(ps[0] + CENTRE * math.cos(ps[2]), ps[1] + CENTRE * math.sin(ps[2]))
        cls = pr.classes({c: cms[c][i] for c in T.CAMS}, body)
        nv = pr.near_vehicle(cls)
        cth, sth = math.cos(ps[2]), math.sin(ps[2])             # this frame's car boxes -> street frame -> tracker
        fb = far_cars(pr, {c: cms[c][i] for c in T.CAMS}, body)       # front camera image: cars out to 100 m
        cb = [b_ for b_ in car_boxes(nv) if not any(math.hypot(b_[0] - q[0], b_[1] - q[1]) < 3.0 for q in fb)]
        bx = [(ps[0] + x_ * cth - y_ * sth, ps[1] + x_ * sth + y_ * cth, L_) for x_, y_, L_ in fb + cb]
        movers = trk.step(float(ts[i]), bx, ps[0])
        if len(nv):                                             # a MOVING car leaves no smear in the static map
            keep = np.ones(len(nv), bool)
            for tr in movers:
                if tr.get("moving"):
                    xs_ = (tr["s"] - ps[0]) * cth + (tr["d"] - ps[1]) * sth
                    ys_ = -(tr["s"] - ps[0]) * sth + (tr["d"] - ps[1]) * cth
                    keep &= ~((np.abs(nv[:, 0] - xs_) < tr["L"] / 2 + 1.0) & (np.abs(nv[:, 1] - ys_) < 1.6))
            nv = nv[keep]
        g.add(pr, cls, nv, ps)
        win_k = fit.kerbs(lane_d)                           # measured from my drive-up line ...
        k = fuse_kerbs(fused, win_k)                        # ... and fused over time
        # CERTAINTY of each edge now: how much of the window supports it, and does it agree with the fused line?
        conf = {}
        for sd in k:
            if sd in win_k:
                sup = min(1.0, win_k[sd][3] / (0.25 * g.ns / 2))
                gap_ = abs(float(win_k[sd][0](ps[0])) - float(k[sd][0](ps[0])))
                conf[sd] = sup * float(np.clip(1.0 - (gap_ - 0.4) / 0.8, 0.0, 1.0))
            else:
                conf[sd] = 0.0
        # where along the street each edge was SEEN (so a kerb line is not drawn across a junction's mouth)
        segs = {}
        for sd, (S_, D_, _) in getattr(fit, "last_pts", {}).items():
            if sd in k:
                on = S_[np.abs(D_ - k[sd][0](S_)) < 0.4]
                if len(on):
                    bins = np.zeros(int((g.ns * RES) / 0.5) + 1, bool)
                    bins[np.clip(((on - g.s0) / 0.5).astype(int), 0, len(bins) - 1)] = True
                    bins = close_open(bins, 5, 1)                       # gaps < 2.5 m closed
                    segs[sd] = [(g.s0 + a * 0.5, g.s0 + b * 0.5) for a, b in runs(bins, 4)]
        # the ROAD SURFACE as the map sees it (0.2 m cells): shows junctions, ramps, side roads - any shape
        rr = np.where(g.acc[4] > 0.15, g.prob(0) + g.prob(1) + g.prob(3), 0.0)      # cars stand ON road (traffic: no outline round them)
        rr = cv2.resize(rr, (g.ns // 2, g.nd // 2), interpolation=cv2.INTER_AREA)
        sr = cv2.resize((g.acc[4] > 0.15).astype(np.float32), (g.ns // 2, g.nd // 2), interpolation=cv2.INTER_AREA) > 0.5
        st_ = dict(t=float(ts[i]), pose=ps, kerbs=k, kerb_conf=conf, lanes=fit.lanes(k), cars=fit.cars(k, ps[0] + CENTRE * math.cos(ps[2])),
                   g_s=g.s.copy(), kerb_segs=segs, junctions=junctions(g, lane_d), road_raster=((np.clip(rr, 0, 1) * 255).astype(np.uint8), g.s0, g.d1, 2 * RES),
                   seen_raster=sr, movers=movers)
        ms.append((_t.perf_counter() - t0_) * 1000)
        out.append(st_)
        if i % 50 == 0:
            print(f"  map t {ts[i]:5.1f} s: kerbs {sorted(k)}  lanes {len(out[-1]['lanes'])}  cars {len(out[-1]['cars'])}", flush=True)
    print(f"  MAP COST per camera frame ({'rolling ' + str(g.ns) + 'x' + str(g.nd) if rolling else 'street ' + str(g.ns) + 'x' + str(g.nd)}"
          f" cells): median {np.median(ms):.0f} ms, 95% {np.percentile(ms, 95):.0f} ms; evidence grid {g.acc.nbytes / 1e6:.1f} MB", flush=True)
    return dict(states=out, grid=g, street_angle=a, R=R, pose_fn=lambda t: to_street(pose(t)), t_rev=t_rev,
                t_parked=float(z["t_parked"]), t_start=float(t_start), s_range=s_range)


def spots_side(sm, side, min_len=CAR_L + 0.8):
    """free spaces along one kerb: gaps between neighbouring confirmed parked cars that fit my car + 0.8 m"""
    cs = sorted((c for c in sm.cars if c["side"] == side and c["alpha"] > 0.5), key=lambda c: c["mid"])
    out = []
    for a, b in zip(cs[:-1], cs[1:]):
        s0, s1 = a["mid"] + a["len"] / 2, b["mid"] - b["len"] / 2
        if s1 - s0 >= min_len:
            out.append(dict(s0=s0, s1=s1, len=s1 - s0, alpha=min(a["alpha"], b["alpha"])))
    return out
