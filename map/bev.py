"""Bird's-eye map (BEV) from the 4 Tesla camera views, built in plain, showable steps.

THE IDEA (one sentence per step, each step is also a picture - see layers()):
 1. CAMERAS     - the car has 4 cameras (front, back, two side repeaters looking backwards).
 2. GROUND GRID - lay a 20 x 20 m grid of 10 cm squares on the road around the car (car in the middle).
 3. LOOK-UP     - for every square, work out where it appears in each camera picture (we know where each camera
                  sits and which way it points - that is the calibration).
 4. CHOOSE      - each square is painted by the camera that sees it most head-on ("footprints" picture).
 5. MAP         - paint every square with that camera's colour at that spot -> a top-down picture of the road.
    Caveat that is also a feature: the method assumes everything is flat road, so anything standing up
    (cars, kerbs, poles) gets stretched away from the camera. Flat paint stays sharp, tall things smear.
 6. SLOT        - the target gap is a rectangle drawn on that map (see draw_slot); tracking = the rectangle
                  stays fixed on the ground while the car moves, so on the car-centred map it slides
                  and turns opposite to the car's motion.
Works the same for CARLA and for real footage, because both arrive as the same pinhole views (tesla_rig.py).
Map axes: up = car forward, right = car's right. Car frame: origin rear axle, x forward, y left (metres)."""
import math

import cv2
import numpy as np

import tesla_rig as T

RES = 0.10                     # metres per map pixel
SIZE_M = 20.0                  # map is SIZE_M x SIZE_M
N = int(SIZE_M / RES)          # 200 x 200 cells
CAR_CENTRE_X = -T.REAR_AXLE_X  # car centre is 1.39 m ahead of the rear axle
CAR_L, CAR_W = 4.72, 1.85      # Model 3 footprint
MAX_RANGE = {"front": 14.0, "back": 9.0, "left_repeater": 12.0, "right_repeater": 12.0}
COLOURS = {"front": (60, 200, 255), "back": (255, 120, 60), "left_repeater": (80, 220, 80), "right_repeater": (220, 80, 220)}


def rot(yaw, pitch_down, roll):
    """camera (x right, y down, z forward) -> car frame (x fwd, y left, z up). Same convention as cam_extrinsics."""
    base = np.array([[0, 0, 1.0], [-1, 0, 0], [0, -1, 0]])
    cy, sy, cp, sp, cr, sr = (math.cos(yaw), math.sin(yaw), math.cos(pitch_down), math.sin(pitch_down),
                              math.cos(roll), math.sin(roll))
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    return rz @ ry @ rx @ base


def to_px(x, y):
    """car-frame point (x fwd from rear axle, y left) -> map pixel (col, row)."""
    xc = np.asarray(x) - CAR_CENTRE_X
    return (SIZE_M / 2 - np.asarray(y)) / RES, (SIZE_M / 2 - xc) / RES


def grid():
    """car-frame (x, y) of every map cell centre."""
    col, row = np.meshgrid(np.arange(N) + 0.5, np.arange(N) + 0.5)
    return SIZE_M / 2 - row * RES + CAR_CENTRE_X, SIZE_M / 2 - col * RES


class Bev:
    def __init__(self):
        rig = T.rig()
        gx, gy = grid()
        P = np.stack([gx, gy, np.zeros_like(gx)], -1).reshape(-1, 3)
        under_car = (np.abs(gx - CAR_CENTRE_X) < CAR_L / 2 + 0.1) & (np.abs(gy) < CAR_W / 2 + 0.1)
        self.maps, best, self.owner = {}, np.full(N * N, -1.0), np.full(N * N, -1)
        for k, cam in enumerate(T.CAMS):
            p = rig[cam]
            R = rot(*(math.radians(p[a]) for a in ("yaw_deg", "pitch_down_deg", "roll_deg")))
            c = np.array(p["xyz_m"])
            q = (P - c) @ R                                     # ground point in camera coordinates
            f = T.W / 2 / math.tan(math.radians(T.PINHOLE_FOV[cam] / 2))
            z = np.maximum(q[:, 2], 1e-6)
            u, v = f * q[:, 0] / z + T.W / 2, f * q[:, 1] / z + T.H / 2
            dist = np.hypot(P[:, 0] - c[0], P[:, 1] - c[1])
            ok = (q[:, 2] > 0.3) & (u >= 0) & (u < T.W - 1) & (v >= 0) & (v < T.H - 1) & (dist < MAX_RANGE[cam])
            ok &= ~under_car.ravel()
            score = np.where(ok, q[:, 2] / np.linalg.norm(q, axis=1), -1)   # cos(angle off the camera's axis)
            take = score > best
            best[take], self.owner[take] = score[take], k
            self.maps[cam] = (u.reshape(N, N).astype(np.float32), v.reshape(N, N).astype(np.float32), ok.reshape(N, N))
        self.owner = self.owner.reshape(N, N)

    def compose(self, views):
        """views: {cam: BGR pinhole view} -> top-down BGR map (N x N)."""
        out = np.zeros((N, N, 3), np.uint8)
        for k, cam in enumerate(T.CAMS):
            if cam not in views:
                continue
            u, v, _ = self.maps[cam]
            warped = cv2.remap(views[cam], u, v, cv2.INTER_LINEAR)
            m = self.owner == k
            out[m] = warped[m]
        return out

    def footprints(self):
        out = np.full((N, N, 3), 30, np.uint8)
        for k, cam in enumerate(T.CAMS):
            out[self.owner == k] = COLOURS[cam]
        return out


# ---------- drawing helpers (all on an upscaled copy so text stays readable) ----------
SCALE = 4


def up(img, nearest=False):
    return cv2.resize(img, (N * SCALE, N * SCALE), interpolation=cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR)


def _pts(corners):
    c, r = to_px(corners[:, 0], corners[:, 1])
    return (np.stack([c, r], 1) * SCALE).astype(np.int32)


def box(x, y, yaw_deg, length, width):
    """corners (car frame) of a rectangle centred (x, y), heading yaw_deg (0 = same way as our car)."""
    a = math.radians(yaw_deg)
    f, l = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
    return np.array([[x, y] + s * f * length / 2 + t * l * width / 2 for s, t in ((1, 1), (1, -1), (-1, -1), (-1, 1))])


def draw_car(img, colour=(255, 255, 255)):
    cv2.polylines(img, [_pts(box(CAR_CENTRE_X, 0, 0, CAR_L, CAR_W))], True, colour, 2)
    tip = _pts(np.array([[CAR_CENTRE_X + CAR_L / 2 - 0.2, 0], [CAR_CENTRE_X + CAR_L / 2 - 1.0, 0.5], [CAR_CENTRE_X + CAR_L / 2 - 1.0, -0.5]]))
    cv2.fillPoly(img, [tip], colour)                            # arrow = which way the car faces
    return img


def draw_box(img, corners, colour, label=None, fill=0.0):
    p = _pts(corners)
    if fill:
        ov = img.copy()
        cv2.fillPoly(ov, [p], colour)
        img[:] = cv2.addWeighted(ov, fill, img, 1 - fill, 0)
    cv2.polylines(img, [p], True, colour, 2)
    if label:
        c = p.mean(0).astype(int)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(img, (c[0] - tw // 2 - 4, c[1] - th - 4), (c[0] + tw // 2 + 4, c[1] + 6), (15, 20, 25), -1)
        cv2.putText(img, label, (c[0] - tw // 2, c[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 1)
    return img


def draw_slot(img, corners, label="TARGET SLOT"):
    return draw_box(img, corners, (60, 255, 60), label, fill=0.30)


def caption(img, text, sub=None):
    cv2.rectangle(img, (0, 0), (img.shape[1], 70 if sub else 44), (15, 20, 25), -1)
    cv2.putText(img, text, (14, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (240, 240, 240), 2)
    if sub:
        cv2.putText(img, sub, (14, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (190, 190, 190), 1)
    return img


def scale_bar(img):
    h = img.shape[0]
    x0, y0 = 20, h - 24
    cv2.line(img, (x0, y0), (x0 + int(5 / RES * SCALE), y0), (240, 240, 240), 3)
    cv2.putText(img, "5 m", (x0 + 4, y0 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (240, 240, 240), 2)
    return img
