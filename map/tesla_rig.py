"""Tesla Model 3 camera rig (4 TeslaCam feeds) for CARLA + the matching real-footage remap.
Both worlds meet in the same PINHOLE views: CARLA renders them directly, real footage is remapped into them
through the calibrated lenses (runs\\lens_fit.json, runs\\repeater_pose.json; calibrated 21 Nov 2026).
Real footage is mirrored on request (Australia parks on the left kerb, CARLA Town03 on the right):
flip each feed left-right, swap left/right repeaters."""
import json
import os

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REAR_AXLE_X = -1.39                    # rear axle relative to the CARLA Model 3 actor origin (measured in park_clip)
W, H = 640, 480                        # pinhole view size used by both worlds
PINHOLE_FOV = {"front": 52.0, "back": 120.0, "left_repeater": 72.0, "right_repeater": 72.0}   # 80 shows black edges
CAMS = ["front", "back", "left_repeater", "right_repeater"]


def rig():
    return json.load(open(os.path.join(HERE, "runs", "tesla_rig.json")))          # built by build_rig.py


def carla_transform(cam):
    """carla.Transform of a camera relative to the ego actor (CARLA: x fwd, y RIGHT, yaw clockwise, pitch + = up)."""
    import carla
    p = rig()[cam]
    x, y, z = p["xyz_m"]
    return carla.Transform(carla.Location(x=x + REAR_AXLE_X, y=-y, z=z),
                           carla.Rotation(yaw=-p["yaw_deg"], pitch=-p["pitch_down_deg"], roll=p.get("roll_deg", 0.0)))


def _rays(cam):
    f = W / 2 / np.tan(np.radians(PINHOLE_FOV[cam] / 2))
    u, v = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
    return np.stack([(u - W / 2) / f, (v - H / 2) / f, np.ones_like(u)], -1).reshape(-1, 3)


def real_maps(cam):
    """cv2.remap maps: pinhole view pixel -> real 1280x960 TeslaCam pixel."""
    lens = json.load(open(os.path.join(HERE, "runs", "lens_fit.json")))
    P = _rays(cam)
    if cam == "back":
        L = lens["back_fisheye"]
        rr = np.hypot(P[:, 0], P[:, 1])
        th = np.arctan2(rr, P[:, 2])
        rd = L["f"] * th * (1 + L["k1"] * th * th)
        s = rd / np.maximum(rr, 1e-9)
        px = np.stack([L["cx"] + P[:, 0] * s, L["cy"] + P[:, 1] * s], 1)
    elif cam == "front":
        f = 640 / np.tan(np.radians(52 / 2))                    # front was fitted as a plain pinhole at 1280 px
        px = np.stack([640 + P[:, 0] * f, 480 + P[:, 1] * f], 1)
    else:
        L = lens[cam]
        K = np.array([[L["fx"], 0, L["cx"]], [0, L["fy"], L["cy"]], [0, 0, 1]])
        px = cv2.projectPoints(P.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), K, np.array(L["dist"]))[0].reshape(-1, 2)
    m = px.reshape(H, W, 2).astype(np.float32)
    return m[..., 0], m[..., 1]


def real_views(frames, mirror=True):
    """frames: {cam: BGR 1280x960} -> {cam: BGR pinhole view}; mirrored to CARLA's right-hand traffic if asked."""
    out = {}
    for cam, img in frames.items():
        mx, my = real_maps(cam)
        out[cam] = cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    if mirror:
        out = {({"left_repeater": "right_repeater", "right_repeater": "left_repeater"}.get(c, c)): cv2.flip(v, 1)
               for c, v in out.items()}
    return out
