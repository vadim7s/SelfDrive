r"""HERO CAR LINE DRAWING (8 Dec 2026, Vadim: OUR car as a car-manual line drawing - smooth lines, right at any angle).
Draws the Model 3 line model (assets\model3_3d\model3_lines.npz, made by map_visuals\model3_mesh_build.py from the
modelled car by itsvipergfx, Sketchfab, CC BY 4.0 - credit it) through ANY camera:
  - the car's surface (a point cloud, glass filled in) is splatted into a small depth buffer -> the OUTLINE (its
    contour, smoothed) and the hidden-line test
  - every 3D feature curve and wheel circle is projected; the parts behind the car's own surface are dropped; each
    visible run is ONE smooth anti-aliased stroke
Car frame: metres, x ahead, y LEFT, z up, origin on the ground under the box centre.
  draw(img, project, pos, fwd, left, line, sil=None, fill=None, ...)
     project(P Nx3 world) -> (uv Nx2 screen px, depth N metres along the view)      (img's own pixels)
     pos = world point of the car-frame origin; fwd / left = world unit vectors (z up)"""
import math
import os

import cv2
import numpy as np

PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "model3_3d", "model3_lines.npz")
_M = None


def available():
    return os.path.exists(PATH)


def model():
    global _M
    if _M is None:
        z = np.load(PATH)
        split = lambda a, n: np.split(a, np.cumsum(n)[:-1])
        _M = dict(cloud=z["cloud"].astype(np.float32), curves=split(z["curves"], z["curve_len"]) + split(z["wheels"], z["wheel_len"]),
                  extent=z["extent"], box_z=float(z["box_z"]),
                  tris=z["tris"].astype(np.float32) if "tris" in z.files else None)   # mesh model: exact outline
        _M["all"] = np.concatenate(_M["curves"])
        _M["len"] = np.array([len(c) for c in _M["curves"]])
        _M["metres"] = np.array([np.linalg.norm(np.diff(c, axis=0), axis=1).sum() for c in _M["curves"]])   # for detail
    return _M


def length():
    return 2 * float(model()["extent"][0])


def centre_height():
    return float(model()["box_z"])


def _smooth_closed(c, sig):
    if len(c) < 7:
        return c.astype(np.float32)
    k = np.exp(-0.5 * (np.arange(-int(3 * sig), int(3 * sig) + 1) / sig) ** 2); k /= k.sum()
    r = len(k) // 2
    pad = np.concatenate([c[-r:], c, c[:r]]).astype(np.float32)
    return np.stack([np.convolve(pad[:, j], k, "valid") for j in (0, 1)], 1).astype(np.float32)


def draw(img, project, pos, fwd, left, line, sil=None, fill=None, fill_a=0.10, sil_w=2.5, line_w=1.6, glow=0.0,
         alpha=1.0, tol=0.09, detail=30.0):
    """detail: only curves at least this many screen px long are drawn (small cars stay clean: outline, windows, tyres)"""
    M = model()
    pos, fwd, left = (np.asarray(a, np.float32) for a in (pos, fwd, left))
    R = np.stack([fwd, left, np.float32([0, 0, 1])], 0)               # car -> world (rows)
    W = lambda P: P @ R + pos
    uv, dep = project(W(M["cloud"]))
    ok = np.isfinite(uv).all(1) & (dep > 0.3)
    if ok.sum() < 100:
        return
    uv, dep = uv[ok], dep[ok]
    H_, W_ = img.shape[:2]
    lo, hi = np.floor(uv.min(0)) - 8, np.ceil(uv.max(0)) + 8
    if hi[0] < 0 or hi[1] < 0 or lo[0] >= W_ or lo[1] >= H_:
        return
    # buffer scale: about one cloud point per buffer pixel (points are 1.2 cm apart)
    ref = np.median(np.abs(dep))
    span = (hi - lo).max()
    ppm_est = span / (np.ptp(M["cloud"][:, 0]) + 0.5)
    q = max(1.0, ppm_est * 0.012 * 1.6)
    bw, bh = int((hi[0] - lo[0]) / q) + 2, int((hi[1] - lo[1]) / q) + 2
    if bw * bh > 2.5e7:
        return
    bu = ((uv - lo) / q).astype(np.int32)
    zb = np.full(bh * bw, np.inf, np.float32)
    np.minimum.at(zb, bu[:, 1] * bw + bu[:, 0], dep.astype(np.float32))
    zb = zb.reshape(bh, bw)
    fin = np.isfinite(zb)
    zf = np.where(fin, zb, 1e6).astype(np.float32)
    zf = np.minimum(zf, cv2.erode(zf, np.ones((3, 3), np.uint8)))      # close pinholes (nearest neighbour wins)
    mask = (zf < 1e5).astype(np.uint8)
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k5), cv2.MORPH_OPEN, k5)   # no spurs, no pits
    cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cs = [c for c in cs if cv2.contourArea(c) > 0.002 * bw * bh]
    full = np.zeros_like(mask); cv2.drawContours(full, cs, -1, 1, -1)
    # outline: the buffer contour, in screen px, smoothed (photo model) - or the mesh triangles filled (exact)
    silp = [_smooth_closed(c[:, 0].astype(np.float32) * q + lo + q * 0.5, 5.0) for c in cs]
    a0, b0 = max(0, int(lo[0])), max(0, int(lo[1]))
    a1, b1 = min(W_, int(hi[0]) + 1), min(H_, int(hi[1]) + 1)
    w_, h_ = a1 - a0, b1 - b0
    if w_ <= 0 or h_ <= 0:
        return
    o = np.float32([a0, b0]); SH = 4
    exact = None
    if M["tris"] is not None:
        T = M["tris"]
        tu, td = project(W(T.reshape(-1, 3)))
        tu, td = tu.reshape(-1, 3, 2), td.reshape(-1, 3)
        good = np.isfinite(tu).all((1, 2)) & (td > 0.3).all(1)
        polys = np.round((tu[good] - o) * (1 << SH)).astype(np.int32)
        exact = np.zeros((h_, w_), np.uint8)
        cv2.fillPoly(exact, list(polys), 1, cv2.LINE_8, SH)
        ec, _ = cv2.findContours(exact, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        ec = [c for c in ec if cv2.contourArea(c) > 20]
        sg = float(np.clip(0.012 * ppm_est, 1.0, 6.0))                 # smooth away mesh facets, not shape
        silp = [_smooth_closed(c[:, 0].astype(np.float32) + o, sg) for c in ec]
    # curves: project, hidden-line test against the buffer
    cu, cd = project(W(M["all"]))
    bi = ((cu - lo) / q)
    xi, yi = np.clip(bi[:, 0].astype(int), 0, bw - 1), np.clip(bi[:, 1].astype(int), 0, bh - 1)
    zl = cv2.dilate(np.where(zf < 1e5, zf, 0), np.ones((3, 3), np.uint8))[yi, xi]   # FARTHEST surface nearby: lenient
    vis = np.isfinite(cu).all(1) & (cd > 0.3) & (cd <= zl + tol) & (full[yi, xi] > 0)
    Lr = np.zeros((h_, w_), np.uint8); Er = np.zeros((h_, w_), np.uint8)
    runs = []
    for c0, n, mm in zip(np.r_[0, np.cumsum(M["len"])[:-1]], M["len"], M["metres"]):
        if mm * ppm_est < detail:
            continue
        v = vis[c0:c0 + n]
        if not v.any():
            continue
        idx = np.arange(n)[v]
        for rr in np.split(idx, np.where(np.diff(idx) > 1)[0] + 1):
            if len(rr) >= 3:
                runs.append(np.round((cu[c0 + rr] - o) * (1 << SH)).astype(np.int32).reshape(-1, 1, 2))
    cv2.polylines(Lr, runs, False, 255, max(1, int(round(line_w))), cv2.LINE_AA, SH)
    cv2.polylines(Er, [np.round((p - o) * (1 << SH)).astype(np.int32).reshape(-1, 1, 2) for p in silp], True, 255,
                  max(1, int(round(sil_w))), cv2.LINE_AA, SH)
    # fill: the outline area (soft)
    F_ = np.zeros((h_, w_), np.float32)
    if exact is not None:
        solid = np.zeros_like(exact); cv2.drawContours(solid, ec, -1, 1, -1)   # overlapping parts: fill the OUTLINE
        F_ = cv2.GaussianBlur(solid.astype(np.float32), (0, 0), 0.8)
    else:
        fm = cv2.resize(full.astype(np.float32), None, fx=q, fy=q, interpolation=cv2.INTER_LINEAR)
        ox, oy = int(round(lo[0])) - a0, int(round(lo[1])) - b0
        ys, xs = max(0, oy), max(0, ox)
        ye, xe = min(h_, oy + fm.shape[0]), min(w_, ox + fm.shape[1])
        if ye > ys and xe > xs:
            F_[ys:ye, xs:xe] = fm[ys - oy:ye - oy, xs - ox:xe - ox]
    roi = img[b0:b1, a0:a1].astype(np.float32)
    line = np.float32(line); sil = np.float32(sil if sil is not None else line); fill = np.float32(fill if fill is not None else line)
    fa = (F_ * fill_a * alpha)[..., None]
    roi = roi * (1 - fa) + fill * fa
    la = (Lr.astype(np.float32) / 255)[..., None] * alpha
    roi = roi * (1 - la) + line * la
    sa = (Er.astype(np.float32) / 255)[..., None] * alpha
    roi = roi * (1 - sa) + sil * sa
    if glow:
        g = cv2.GaussianBlur(np.maximum(Lr, Er).astype(np.float32) / 255, (0, 0), glow)[..., None] * alpha
        roi = roi + line * g * 0.8
    img[b0:b1, a0:a1] = np.clip(roi, 0, 255).astype(np.uint8)


def pinhole(cam_pos, target, f_px, cx, cy):
    """a simple camera (z up, no roll) -> project() for draw(); handy for tests and the turntable"""
    cam_pos, target = np.asarray(cam_pos, np.float32), np.asarray(target, np.float32)
    fw = target - cam_pos; fw /= np.linalg.norm(fw)
    rt = np.cross(fw, [0, 0, 1.0]).astype(np.float32)
    if np.linalg.norm(rt) < 1e-6:
        rt = np.float32([0, -1, 0])
    rt /= np.linalg.norm(rt)
    up = np.cross(rt, fw)

    def project(P):
        d = P - cam_pos
        z = d @ fw
        zz = np.maximum(z, 1e-3)
        return np.stack([cx + f_px * (d @ rt) / zz, cy - f_px * (d @ up) / zz], 1), z
    return project
