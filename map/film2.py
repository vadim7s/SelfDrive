r"""Film + scores for WORLD MAP v2 (worldmap2.py) on a sim drive, with the sim's truth ghost (amber) - see
WORLDMAP_V2_DESIGN.md. Same scores as map_film.py, so v1 and v2 compare like for like.
    rl_env\python.exe film2.py <name> [still|noscore|nofilm]      (name = runs\worldmap_sim\<name>.npz)
-> runs\worldmap_sim\map2_<name>.mp4 + SCORE lines"""
import math
import os
import shutil
import subprocess
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import map_film as MF                                   # noqa: E402
import mapview as MV                                    # noqa: E402
import worldmap as WM                                   # noqa: E402
import worldmap2 as W2                                  # noqa: E402
import road_truth as RT                                 # noqa: E402
from scipy.spatial import cKDTree                       # noqa: E402

FPS = 30


class _F:                                               # what map_film.truth_lines needs
    def __init__(self, m):
        self.m = dict(pose_fn=m["pose_fn"])


SHOW_STANDING = os.environ.get("SHOW_STANDING") == "1"   # 8 Dec (braking test): also draw tracked cars STANDING on my road
HILITE = tuple(float(v) for v in os.environ["HILITE"].split(",")) if os.environ.get("HILITE") else None   # 9 Dec (video):
FILM_T0 = 0.0
CAM_SHARP = 30.0                                        # m: the camera's sharp map (VO: 'a sharp map for only 30')
SAT_COL = (30, 150, 255)                                # film s t0,t1: the satnav's lines in ORANGE (BGR), the camera's as usual
GW = None                                               # GPS MAP mode (7 Dec, real drives): OpenStreetMap ways
_LAYER_CACHE = {}


def _gps_scene(sc, st, to_car, cx, cy, th):
    """the road from the GPS MAP (OSM placed by GPS + the eased camera nudge); the camera gives only the cars"""
    import gpsmap as G
    if st.get("map_ok", True):
        key = id(st.get("edge_off"))                                  # layers are world-frame: build them ONCE per map
        if _LAYER_CACHE.get("key") != key:                            # frame (10 Hz), not per film frame (30 fps)
            mx, my, mth = st.get("map_pose", st["pose"])   # scoring pass: no separate map pose
            mcx, mcy = mx + WM.CENTRE * math.cos(mth), my + WM.CENTRE * math.sin(mth)
            _LAYER_CACHE.update(key=key, v=G.layers(GW, G.place_fn(st.get("gps_err"), st.get("snap_e"), mcx, mcy),
                                                    mcx, mcy, mth, st.get("edge_off")))
        rr, kb, ln = _LAYER_CACHE["v"]
        sc["road_raster"], sc["road_raster_far"] = rr + ((cx, cy, th),), None
        sc["kerbs"] = [(to_car(P), 1.0, False) for P in kb]
        sc["lanes"] = [([to_car(P) for P in ln], 1.0)] if ln else []
    else:                                                             # MAP OUT OF DATE here -> the camera's own road,
        def calm(P):                                                  # CALM: solid kerbs 6 m+, 35 m ahead at most
            return P[(P[:, 0] > -12) & (P[:, 0] < 35)]
        kb = [(calm(P), a_, d_) for P, a_, d_ in sc["kerbs"] if not d_]
        sc["kerbs"] = [(P, a_, d_) for P, a_, d_ in kb if len(P) >= 2 and np.hypot(*np.diff(P, axis=0).T).sum() >= 6.0]
        sc["lanes"] = [([calm(P) for P in L if len(calm(P)) >= 2], a_) for L, a_ in sc["lanes"]]
        sc["road_raster_far"] = None
    sc["movers"] = []
    for tr in st["movers"]:                                          # every tracked car, parked ones too
        if tr["miss"] > 2:
            continue
        p = to_car(np.array([[tr["x"], tr["y"]]]))[0]
        a_ = float(np.clip((tr["hits"] - 2) / 4, 0, 1)) * float(np.clip(1 - tr["miss"] / 3, 0, 1))
        hd = math.atan2(tr["vy"], tr["vx"]) - th if tr["moving"] else 0.0
        sc["movers"].append((p[0], p[1], hd, tr["L"], a_))
    return sc


def scene(st, t, truth, ghost):
    x, y, th = st["pose"]
    cx, cy = x + WM.CENTRE * math.cos(th), y + WM.CENTRE * math.sin(th)
    c, s_ = math.cos(th), math.sin(th)
    to_car = lambda P: np.stack([(P[:, 0] - cx) * c + (P[:, 1] - cy) * s_, -(P[:, 0] - cx) * s_ + (P[:, 1] - cy) * c], 1)
    sc = dict(t=t, cars=[], spots=[], road=None, road_raster=st["road_raster"] + ((cx, cy, th),), ghost=ghost,
              road_raster_far=(st["far_raster"] + ((cx, cy, th),)) if st.get("far_raster") is not None else None)
    sc["kerbs"] = [(to_car(P), 1.0, not kerb) for P, kerb in st["edges"]]          # kerb: solid, soft edge: dotted
    LP = st.get("lane_paint")                                                        # tracked lanes: paint only (dashes stay dashes)
    LP = st["lanes"] if LP is None else LP
    sc["lanes"] = [([to_car(P) for P in LP], 1.0)] if LP else []
    sc["movers"] = []
    for tr in st["movers"]:
        p = to_car(np.array([[tr["x"], tr["y"]]]))[0]
        a_ = float(np.clip((tr["hits"] - 2) / 4, 0, 1)) * float(np.clip(1 - (tr["miss"] - 2) / 4, 0, 1))
        if tr["moving"]:
            sc["movers"].append((p[0], p[1], math.atan2(tr["vy"], tr["vx"]) - th, tr["L"], a_))
        elif SHOW_STANDING and abs(p[1]) < 6 and p[0] > 0:          # braking test: a car STANDING on my road ahead
            sc["movers"].append((p[0], p[1], 0.0, tr["L"], a_))
    sc["peds"] = []                                                  # PEDESTRIANS (8 Dec): tracked, seen lately
    for tr in st.get("peds", []):
        if tr["miss"] <= 2:
            p = to_car(np.array([[tr["x"], tr["y"]]]))[0]
            sc["peds"].append((p[0], p[1], float(np.clip((tr["hits"] - 2) / 3, 0, 1)) * float(np.clip(1 - tr["miss"] / 3, 0, 1))))
    sc["truth"] = [(to_car(P), k) for P, k in truth if len(P) >= 2 and np.hypot(*(P - [cx, cy]).T).min() < 60]
    if GW is not None:
        return _gps_scene(sc, st, to_car, cx, cy, th)
    hl = HILITE is not None and HILITE[0] <= t - FILM_T0 <= HILITE[1]
    sat_pls = []
    for P, kind, src in st.get("ahead", []):                         # AHEAD: past what the camera resolves
        a_ = 0.6 if src == "gps" else 0.3                             # satnav-snapped brighter than a guess
        if hl and src == "gps":                                       # HILITE: the local map's part -> its AREA
            sat_pls.append(to_car(P))
        if kind == "lane":
            sc["lanes"].append(([to_car(P)], a_))
        else:
            sc["kerbs"].append((to_car(P), a_, True))
    if hl:                                                            # HILITE (9 Dec): tinted AREAS, camera vs local map
        cam_pls = [P[(P[:, 0] > -6) & (P[:, 0] < CAM_SHARP)] for P, _, _ in sc["kerbs"][:len(st["edges"])]]
        cam_pls += [P[(P[:, 0] > -6) & (P[:, 0] < CAM_SHARP)] for L, _ in sc["lanes"][:1] for P in L]
        sc["hl"] = ([P for P in cam_pls if len(P) >= 2], sat_pls)
    return sc


def town_of(d, name):
    """the town a sim drive was recorded in (from its recorder log)"""
    import re
    if os.environ.get("TOWN"):                          # drives recorded before the recorder log existed
        return os.environ["TOWN"]
    p = os.path.join(d, name + "_rec.log")
    if os.path.exists(p):
        m_ = re.search(r"\((Town\w+)\): ", open(p, encoding="utf8", errors="ignore").read())
        if m_:
            return m_.group(1)
    return None


def road_score(S, rt):
    """TRUTH v2 (the town's road file): per map frame, every truth point the cameras have SEEN, -10..30 m ahead and
    within 15 m sideways -> distance to the nearest drawn map line of its kind. Edges: near the painted edge OR the
    kerb across a shoulder counts."""
    EP, EK, LN = rt["edge_paint"].astype(float), rt["edge_kerb"].astype(float), rt["lines"].astype(float)
    tE, tL = cKDTree(EP), cKDTree(LN)
    res = {"edge": [], "line": []}
    for st in S:
        x, y, th = st["pose"]
        cx, cy = x + WM.CENTRE * math.cos(th), y + WM.CENTRE * math.sin(th)
        c, s_ = math.cos(th), math.sin(th)
        R_, s0, d1, r_ = st["road_raster"]
        sr = st["seen_raster"]

        def seen(P):
            j = ((P[:, 0] - s0) / r_).astype(int); i = ((d1 - P[:, 1]) / r_).astype(int)
            ok = (i >= 0) & (i < sr.shape[0]) & (j >= 0) & (j < sr.shape[1])
            out = np.zeros(len(P), bool); out[ok] = sr[i[ok], j[ok]]
            return out

        def local(P):
            return np.stack([(P[:, 0] - cx) * c + (P[:, 1] - cy) * s_, -(P[:, 0] - cx) * s_ + (P[:, 1] - cy) * c], 1)
        ME = np.concatenate([P for P, _ in st["edges"]]) if st["edges"] else np.zeros((0, 2))
        ML = np.concatenate(st["lanes"]) if st["lanes"] else np.zeros((0, 2))
        kE, kL = (cKDTree(ME) if len(ME) else None), (cKDTree(ML) if len(ML) else None)
        ie = tE.query_ball_point([cx, cy], 36.0)
        if ie:
            ie = np.array(ie); q = local(EP[ie])
            m_ = (q[:, 0] > -10) & (q[:, 0] < 30) & (np.abs(q[:, 1]) < 15) & (seen(EP[ie]) | seen(EK[ie]))
            if m_.any():
                d_ = np.minimum(kE.query(EP[ie][m_])[0], kE.query(EK[ie][m_])[0]) if kE else np.full(m_.sum(), np.inf)
                res["edge"] += list(zip(q[m_, 0], d_))
        il = tL.query_ball_point([cx, cy], 36.0)
        if il:
            il = np.array(il); q = local(LN[il])
            m_ = (q[:, 0] > -10) & (q[:, 0] < 30) & (np.abs(q[:, 1]) < 15) & seen(LN[il])
            if m_.any():
                d_ = kL.query(LN[il][m_])[0] if kL else np.full(m_.sum(), np.inf)
                res["line"] += list(zip(q[m_, 0], d_))
    for kind, nm in (("edge", "road edges"), ("line", "lane lines")):
        A = np.array(res[kind]) if res[kind] else np.zeros((0, 2))
        for lo, hi in ((-10, 0), (0, 10), (10, 20), (20, 30)):
            m_ = (A[:, 0] > lo) & (A[:, 0] < hi) if len(A) else np.zeros(0, bool)
            if m_.sum():
                d_ = A[m_, 1]
                print(f"SCORE2 road file  {nm:10s} {lo:>3}..{hi:<2} m: within 0.5 m {np.mean(d_ < 0.5) * 100:3.0f} %, "
                      f"within 1 m {np.mean(d_ < 1) * 100:3.0f} %, not drawn (>3 m) {np.mean(d_ > 3) * 100:3.0f} %, "
                      f"median off {np.median(d_[d_ < 3]) * 100 if (d_ < 3).any() else float('nan'):.0f} cm  ({m_.sum()} points)")


TD_OFF = 1.39                                            # the truth camera sits over the car's origin, 1.39 m ahead of the rear axle


def lane_lines(paint, mpp):
    """paint seen from above -> only LANE LINES: long, thin marks (dashes, solid lines), not zebra crossings, stop
    lines or arrows (the map draws lines only)"""
    n, lab, st, _ = cv2.connectedComponentsWithStats(paint.astype(np.uint8), connectivity=8)
    keep = np.zeros(n, bool)
    for k in range(1, n):
        if st[k, 4] < 4:
            continue
        ij = np.argwhere(lab[st[k, 1]:st[k, 1] + st[k, 3], st[k, 0]:st[k, 0] + st[k, 2]] == k).astype(float)
        ij -= ij.mean(0)
        ev = np.linalg.svd(ij, compute_uv=False) / math.sqrt(len(ij))
        long_, wide = 4 * ev[0] * mpp, 4 * (ev[1] if len(ev) > 1 else 0) * mpp
        keep[k] = long_ > 1.5 and wide < 0.45 and long_ > 5 * wide
    return keep[lab]


def overhead_score(S, z):
    """TRUTH FROM ABOVE (freeway_rec 'topdown': CARLA segmentation from 80 m straight up, image top = my forward):
    true road EDGES = road pixels touching kerb / footpath / anything not road (vehicles and unseen excluded); true
    PAINT = lane-line pixels. Per map frame, -10..30 m ahead, 15 m sideways, only where the map's cameras have SEEN:
      found     - share of true points with a drawn map line of their kind within 0.5 m
      precision - share of drawn map points with a true point of their kind within 0.5 m (made-up lines score low)"""
    TD, mpp = z["topdown"], float(z["td_mpp"])
    raw = "td_raw" in z.files
    n = TD.shape[1]
    rr, cc = np.mgrid[0:n, 0:n]
    X = (n / 2 - rr - 0.5) * mpp; Y = (n / 2 - cc - 0.5) * mpp           # car-origin frame: x ahead, y left
    BINS = ((-10, 0), (0, 10), (10, 20), (20, 30))
    acc = {k: {b: [0, 0, 0, 0, 0, 0] for b in BINS} for k in ("edge", "line", "dash")}  # found, n_true, right, n_drawn, <1 m, >2 m
    k8 = np.ones((3, 3), np.uint8)
    for k, st in enumerate(S):
        if k >= len(TD):
            break
        td = TD[k]
        if raw:                                  # raw CARLA tags: trees, poles, lights, signs, people, vehicles HIDE the
            hide = np.isin(td, (5, 6, 7, 8, 9, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21))    # ground (not edges)
            td = np.where(td == 1, WM.ROAD, np.where(td == 24, WM.LANE, np.where(td == 2, WM.KERB, 0))).astype(np.uint8)
            td[hide] = WM.VEH
        road = np.isin(td, (WM.ROAD, WM.LANE))
        veh = cv2.dilate((td == WM.VEH).astype(np.uint8), k8, iterations=2) > 0
        veh_1m = cv2.dilate(veh.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0    # hidden within 1 m: kerb unknowable
        other = cv2.morphologyEx((~road & ~veh).astype(np.uint8), cv2.MORPH_OPEN, k8) > 0   # no poles / lamp arms / cables
        edge_t = road & (cv2.dilate(other.astype(np.uint8), k8) > 0)
        line_t = lane_lines(td == WM.LANE, mpp)
        x, y, th = st["pose"]
        ox, oy = x + TD_OFF * math.cos(th), y + TD_OFF * math.sin(th)
        c, s_ = math.cos(th), math.sin(th)
        R_, s0, d1, r_ = st["road_raster"]
        sr = st["seen_raster"]
        win = (X > -10 + TD_OFF - WM.CENTRE) & (X < 30) & (np.abs(Y) < 15)
        Wx, Wy = ox + X * c - Y * s_, oy + X * s_ + Y * c                # world position of every truth pixel
        j = ((Wx - s0) / r_).astype(int); i = ((d1 - Wy) / r_).astype(int)
        ok = (i >= 0) & (i < sr.shape[0]) & (j >= 0) & (j < sr.shape[1])
        seen = np.zeros(td.shape, bool); seen[ok] = sr[i[ok], j[ok]]
        to_o = lambda P: np.stack([(P[:, 0] - ox) * c + (P[:, 1] - oy) * s_, -(P[:, 0] - ox) * s_ + (P[:, 1] - oy) * c], 1)
        ME = np.concatenate([P for P, _ in st["edges"]]) if st["edges"] else np.zeros((0, 2))
        ML = np.concatenate(st["lanes"]) if st["lanes"] else np.zeros((0, 2))
        LP = st.get("lane_paint")
        MD = (np.concatenate(LP) if LP else np.zeros((0, 2))) if LP is not None else ML
        for kind, T_, M in (("edge", edge_t, ME), ("line", line_t, ML), ("dash", line_t, MD)):
            sel = T_ & win & seen
            tp = np.stack([X[sel], Y[sel]], 1)
            mp = to_o(M) if len(M) else np.zeros((0, 2))
            mp = mp[(mp[:, 0] > -10 + TD_OFF - WM.CENTRE) & (mp[:, 0] < 30) & (np.abs(mp[:, 1]) < 15)] if len(mp) else mp
            dt = cKDTree(mp).query(tp)[0] if len(mp) and len(tp) else np.full(len(tp), np.inf)
            if len(mp):                                            # precision only where the truth can see the ground
                pr_ = np.clip((n / 2 - mp[:, 0] / mpp).astype(int), 0, n - 1); pc_ = np.clip((n / 2 - mp[:, 1] / mpp).astype(int), 0, n - 1)
                mp = mp[~veh_1m[pr_, pc_]]
            allt = np.stack([X[T_], Y[T_]], 1)
            dm = cKDTree(allt).query(mp)[0] if len(mp) and len(allt) else np.full(len(mp), np.inf)
            xc_t, xc_m = tp[:, 0] - TD_OFF + WM.CENTRE, mp[:, 0] - TD_OFF + WM.CENTRE if len(mp) else np.zeros(0)
            for b in BINS:
                mt = (tp[:, 0] + TD_OFF - WM.CENTRE >= b[0]) & (tp[:, 0] + TD_OFF - WM.CENTRE < b[1])
                mm = (mp[:, 0] + TD_OFF - WM.CENTRE >= b[0]) & (mp[:, 0] + TD_OFF - WM.CENTRE < b[1]) if len(mp) else np.zeros(0, bool)
                a_ = acc[kind][b]
                a_[4] += int((dt[mt] < 1.0).sum()); a_[5] += int((dt[mt] > 2.0).sum())
                a_[0] += int((dt[mt] < 0.5).sum()); a_[1] += int(mt.sum()); a_[2] += int((dm[mm] < 0.5).sum()); a_[3] += int(mm.sum())
    for kind, nm in (("edge", "road edges"), ("line", "lane paint"), ("dash", "drawn dash")):
        for b in BINS:
            f_, nt, r2, nd, f1, far = acc[kind][b]
            if nt:
                print(f"SCORE2 from above {nm:10s} {b[0]:>3}..{b[1]:<2} m: found {f_ / nt * 100:3.0f} % of {nt} true points, "
                      f"precision {r2 / max(nd, 1) * 100:3.0f} % of {nd} drawn | within 1 m {f1 / nt * 100:3.0f} %, none within 2 m {far / nt * 100:3.0f} %")


def weave(S, rt, every=5, chunk=32):
    """WEAVE (7 Dec): where the TRUE line is straight, how far does ours wander off a straight line? Drawn lines cut
    into 8 m chunks (32 points); a chunk counts when the road file's truth beside it (within 0.7 m) spans 6 m+ and is
    straight (RMS < 2 cm from its own best line); score = the chunk's RMS from its own best line, cm."""
    if rt is None:
        return
    def rms(Q):
        c = Q.mean(0); sv = np.linalg.svd(Q - c, compute_uv=False)
        return sv[-1] / math.sqrt(len(Q))
    for nm, key, T_ in (("road edges", "edges", np.r_[rt["edge_paint"], rt["edge_kerb"]].astype(float)), ("lane lines", "lanes", rt["lines"].astype(float))):
        tree, res = cKDTree(T_), []
        for st in S[::every]:
            for P in st[key]:
                P = W2.resample(np.asarray(P[0] if key == "edges" else P, float), 0.25)
                for a in range(0, len(P) - chunk + 1, chunk):
                    Q = P[a:a + chunk]
                    ids = sorted(set(i for l_ in tree.query_ball_point(Q, 0.7) for i in l_))
                    if len(ids) < 10:
                        continue
                    TQ = T_[ids]
                    if np.ptp(TQ @ (Q[-1] - Q[0]) / (np.linalg.norm(Q[-1] - Q[0]) + 1e-9)) < 6.0 or rms(TQ) > 0.02:
                        continue
                    res.append(rms(Q))
        r = np.array(res) if res else np.zeros(1)
        print(f"SCORE2 weave {nm:10s}: on truly straight 8 m stretches, RMS off straight median {np.median(r) * 100:.1f} cm, "
              f"90% {np.percentile(r, 90) * 100:.1f} cm ({len(res)} stretches)")


def edge_quality(S, ahead=(-10.0, 30.0)):
    """EDGE LOOK scores (7 Dec): WOBBLE = how far edge points move between map frames (world frame, so a still street
    should not move at all: distance from each point to the previous frame's nearest edge point, within 1 m);
    JAGGED = RMS sideways step of the edge from a straight chord over 1 m (0.25 m resampled points), in cm."""
    wob, jag, prev = [], [], None
    for st in S:
        x, y, th = st["pose"]; c, s_ = math.cos(th), math.sin(th)
        segs = []
        for P, _ in st["edges"]:
            P = np.asarray(P, float)
            ax = (P[:, 0] - x) * c + (P[:, 1] - y) * s_
            m_ = (ax > ahead[0]) & (ax < ahead[1])
            if m_.sum() >= 5:
                segs.append(P[m_])
        if segs:
            for P in segs:
                R = W2.resample(P, 0.25)
                if len(R) >= 5:
                    mid = 0.5 * (R[:-4] + R[4:])
                    jag.append(np.linalg.norm(R[2:-2] - mid, axis=1))
            A = np.concatenate(segs)
            if prev is not None and len(prev):
                dd, _ = cKDTree(prev).query(A)
                wob.append(dd[dd < 1.0])
            prev = A
        else:
            prev = None
    w = np.concatenate(wob) if wob else np.zeros(1)
    j = np.concatenate(jag) if jag else np.zeros(1)
    print(f"SCORE2 edge look: WOBBLE median {np.median(w) * 100:.1f} cm/frame, 95% {np.percentile(w, 95) * 100:.1f} cm; "
          f"JAGGED rms {np.sqrt(np.mean(j ** 2)) * 100:.1f} cm, 95% {np.percentile(j, 95) * 100:.1f} cm (from a 1 m chord)")


def corrupt_satnav(sat, z, mode):
    """STRESS (7 Dec): a satnav map that is wrong along the MIDDLE THIRD of this drive (the scorer keeps the true file)
      drop  - no lane lines there (missing data)
      shift - lane lines there 1.75 m sideways (re-striped for roadworks, satnav not updated)"""
    P = z["pose"][:, 1:3]
    n = len(P)
    mid = P[n // 3: 2 * n // 3]
    tr = cKDTree(mid)
    L = sat["lines"].astype(float)
    d, ix = tr.query(L)
    m = d < 20.0
    if mode == "drop":
        sat["lines"] = L[~m]
    elif mode == "shift":
        k = np.clip(ix[m], 1, len(mid) - 2)
        u = mid[k + 1] - mid[k - 1]; u /= np.hypot(u[:, 0], u[:, 1])[:, None] + 1e-9
        L[m] += 1.75 * np.stack([-u[:, 1], u[:, 0]], 1)
        sat["lines"] = L
    print(f"SATNAV CORRUPTED ({mode}): {int(m.sum())} lane-line points along the middle third")
    return sat


def hud(img, st):
    """speed, look-ahead and GPS state, bottom-left"""
    g_ = st.get("gps", "none")
    if not st.get("map_ok", True):
        g_ = "offmap"
    txt = [f"{st.get('speed', 0) * 3.6:3.0f} km/h", f"looks {st.get('reach', 0):3.0f} m ahead",
           {"ok": "GPS map (OpenStreetMap), camera-nudged" if FRONT_REAL else "GPS: rough, snapped to camera", "held": "GPS LOST: satnav held by dead reckoning + camera",
            "lost": "GPS LOST: camera only, far part guessed", "none": "no satnav", "offmap": "MAP OUT OF DATE here: camera road"}[g_]]
    for k_, s_ in enumerate(txt):
        y_ = img.shape[0] - 40 - 36 * (len(txt) - 1 - k_)
        col = (80, 80, 255) if (g_ in ("lost", "offmap") and k_ == 2) else ((80, 200, 255) if (g_ == "held" and k_ == 2) else (235, 235, 235))
        cv2.putText(img, s_, (40, y_), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 5, cv2.LINE_AA)
        cv2.putText(img, s_, (40, y_), cv2.FONT_HERSHEY_SIMPLEX, 0.9, col, 2, cv2.LINE_AA)


def legend(img):
    """HILITE (9 Dec): which part of the map came from where, top-left"""
    import mapview as MV_
    for k_, (col, s_) in enumerate(((MV_.HL_CAM, "drawn by the camera"), (MV_.HL_SAT, "from the local map (satnav)"))):
        y_ = 70 + 52 * k_
        cv2.rectangle(img, (40, y_ - 30), (110, y_ + 4), col, -1)
        col = tuple(min(255, int(v * 1.25 + 30)) for v in col)
        cv2.putText(img, s_, (128, y_), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 0), 6, cv2.LINE_AA)
        cv2.putText(img, s_, (128, y_), cv2.FONT_HERSHEY_SIMPLEX, 1.1, col, 2, cv2.LINE_AA)


def ahead_score(S, rt, every=3):
    """AHEAD (7 Dec): the road file's lane lines and edges 30 m+ ahead, up to the map's reach, |side| < 12 m ->
    is a drawn line of that kind (near, far, or carried on ahead) within 0.5 / 1 m? Bands 30-45-60-80-110 m.
    Also: of the carried-on lines, share within 1 m of truth, by source (gps-snapped / guess)."""
    if rt is None:
        return
    BANDS = ((30, 45), (45, 60), (60, 80), (80, 110))
    T_ = {"lane": rt["lines"].astype(float), "edge": np.r_[rt["edge_paint"], rt["edge_kerb"]].astype(float)}
    TT = {k: cKDTree(v) for k, v in T_.items()}
    PAINT = cKDTree(np.r_[rt["lines"], rt["edge_paint"]].astype(float))    # a carried-on lane may be an outer white line
    hit = {(k, b): [0, 0, 0] for k in T_ for b in BANDS}
    src = {s: [0, 0] for s in ("gps", "guess")}
    for st in S[::every]:
        x, y, th = st["pose"]; reach = st.get("reach", 40.0)
        if reach <= 45:
            continue
        cx, cy = x + WM.CENTRE * math.cos(th), y + WM.CENTRE * math.sin(th); c, s_ = math.cos(th), math.sin(th)
        drawn = {"lane": [np.asarray(P) for P in st["lanes"]], "edge": [np.asarray(P) for P, _ in st["edges"]]}
        for P, kind, so in st.get("ahead", []):
            drawn[kind].append(P)
            dd = (PAINT if kind == "lane" else TT[kind]).query(P)[0]
            src[so][0] += int((dd < 1.0).sum()); src[so][1] += len(P)
        for kind in T_:
            ids = TT[kind].query_ball_point([cx, cy], reach + 2)
            if not ids:
                continue
            Q = T_[kind][ids]
            ax, sd = (Q[:, 0] - cx) * c + (Q[:, 1] - cy) * s_, -(Q[:, 0] - cx) * s_ + (Q[:, 1] - cy) * c
            M = np.concatenate(drawn[kind]) if drawn[kind] else np.zeros((0, 2))
            dq = cKDTree(M).query(Q)[0] if len(M) else np.full(len(Q), np.inf)
            for b in BANDS:
                m_ = (ax >= b[0]) & (ax < min(b[1], reach)) & (np.abs(sd) < 12)
                h = hit[(kind, b)]; h[0] += int((dq[m_] < 0.5).sum()); h[1] += int((dq[m_] < 1.0).sum()); h[2] += int(m_.sum())
    for kind, nm in (("edge", "road edges"), ("lane", "lane lines")):
        for b in BANDS:
            h = hit[(kind, b)]
            if h[2]:
                print(f"SCORE2 ahead {nm:10s} {b[0]:>3}..{b[1]:<3} m: within 0.5 m {h[0] / h[2] * 100:3.0f} %, within 1 m {h[1] / h[2] * 100:3.0f} % ({h[2]} true points)")
    for so, (a_, n_) in src.items():
        if n_:
            print(f"SCORE2 ahead carried-on lines ({so:5s}): {a_ / n_ * 100:3.0f} % of {n_} points within 1 m of a true line")


LABEL_BGR = {WM.ROAD: (90, 90, 90), WM.LANE: (245, 245, 245), WM.KERB: (190, 70, 230), WM.VEH: (215, 120, 40),
             0: (60, 110, 60), WM.UNKNOWN: (20, 20, 20)}


def _inset_frame(img, fr, label):
    w_, h_ = 640, 480
    fr = cv2.resize(fr, (w_, h_), interpolation=cv2.INTER_NEAREST)
    x0, y0 = img.shape[1] - w_ - 30, 30
    cv2.rectangle(img, (x0 - 3, y0 - 3), (x0 + w_ + 2, y0 + h_ + 2), (235, 235, 235), 2, cv2.LINE_AA)
    img[y0:y0 + h_, x0:x0 + w_] = fr
    cv2.putText(img, label, (x0 + 12, y0 + h_ - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, label, (x0 + 12, y0 + h_ - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1, cv2.LINE_AA)


def front_inset_labels(img, cm):
    """drives recorded before colour front footage existed: the front camera's class picture, coloured"""
    fr = np.zeros(cm.shape + (3,), np.uint8)
    for k, col in LABEL_BGR.items():
        fr[cm == k] = col
    _inset_frame(img, fr, "FRONT CAMERA (sim labels - no colour recorded)")


def front_inset(img, cap, t, seek):
    """FRONT CAMERA INSET (7 Dec, Vadim: to check the map against what the car really sees): the sim's colour front
    camera (recorded at 30 fps on the map's clock, frame = t x 30) in the top-right corner, 640 x 480, thin frame."""
    k = int(round(t * 30))
    if seek or int(cap.get(cv2.CAP_PROP_POS_FRAMES)) != k:
        cap.set(cv2.CAP_PROP_POS_FRAMES, k)
    ok, fr = cap.read()
    if not ok:
        return
    w_, h_ = 640, 480
    fr = cv2.resize(fr, (w_, h_), interpolation=cv2.INTER_AREA)
    x0, y0 = img.shape[1] - w_ - 30, 30
    cv2.rectangle(img, (x0 - 3, y0 - 3), (x0 + w_ + 2, y0 + h_ + 2), (235, 235, 235), 2, cv2.LINE_AA)
    img[y0:y0 + h_, x0:x0 + w_] = fr
    lab = "FRONT CAMERA (real)" if FRONT_REAL else "FRONT CAMERA (sim)"
    cv2.putText(img, lab, (x0 + 12, y0 + h_ - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, lab, (x0 + 12, y0 + h_ - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1, cv2.LINE_AA)


FRONT_REAL = False


def main(name, mode=""):
    global FRONT_REAL
    MV.set_palette(os.environ.get("MAP_PALETTE", "teal_road6"))
    d = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs", "worldmap_sim")
    cache = os.path.join(d, name + ".npz")
    z = np.load(cache)
    town_ = town_of(d, name)
    FRONT_REAL = name.startswith("real_")
    sat = RT.load(town_) if town_ and os.environ.get("SATNAV", "1") != "0" else None    # the town's road file = satnav map
    if "sat_lines" in z.files and os.environ.get("SATNAV", "1") != "0":   # a real drive: satnav from OpenStreetMap
        sat = {"lines": z["sat_lines"], "edge_paint": z["sat_edges"]}
    if sat is not None and os.environ.get("SAT_CORRUPT"):
        sat = corrupt_satnav(dict(sat), z, os.environ["SAT_CORRUPT"])
    m = W2.build(cache, satnav=sat)
    S = m["states"]
    global GW
    if "way_pts" in z.files and os.environ.get("GPSMAP", "1") != "0":   # real drive: draw the GPS MAP
        import gpsmap as G
        GW = G.ways(z)
        sh_e, n_ok = np.zeros(2), 0
        for st in S:                                                  # the camera nudge, CALM: capped 3 m, eased
            sn = st.get("snap")
            if sn is not None and np.hypot(*sn[1]) < 3.0:
                sh_e += (0.2 if n_ok else 1.0) * (np.asarray(sn[1]) - sh_e); n_ok += 1
                st["snap_e"] = (sn[0], sh_e.copy())
            else:
                st["snap_e"] = (0.0, sh_e.copy()) if n_ok else None
        print(f"GPS MAP: camera nudge found in {n_ok} of {len(S)} map frames")
        G.fuse(GW, S)
    edge_quality(S)
    weave(S, RT.load(town_) if town_ else None)
    ahead_score(S, RT.load(town_) if town_ else None)
    if "topdown" in z.files:
        overhead_score(S, z)
    town = town_of(d, name)
    if town:
        road_score(S, RT.load(town))
    truth = MF.truth_lines(_F(m), z) if "nav_lanes" in z.files else []
    oc, hit, n_true, errs, false_ = [], {}, {}, {}, {}
    BINS = ((-8, 30), (30, 60), (60, 100))
    VT = z["veh_truth"] if "veh_truth" in z.files else None
    for i, st in enumerate(S):                                    # SCORES, once per map frame
        sc = scene(st, st["t"], truth, False)
        if truth:
            oc += MF.outline_check(sc)
        if VT is not None:
            x, y, th = st["pose"]; c, s_ = math.cos(th), math.sin(th)
            mv = [((tr["x"] - x) * c + (tr["y"] - y) * s_, -(tr["x"] - x) * s_ + (tr["y"] - y) * c) for tr in st["movers"] if tr["moving"]]
            tv = [(a + WM.CENTRE, b) for a, b, _, _, v in VT[i] if np.isfinite(a) and v > 3 and abs(b) < 12]
            ta = [(a + WM.CENTRE, b) for a, b, _, _, v in VT[i] if np.isfinite(a)]
            for lo, hi in BINS:
                for q in tv:
                    if lo < q[0] < hi:
                        n_true[lo] = n_true.get(lo, 0) + 1
                        dd = [math.hypot(q[0] - a[0], q[1] - a[1]) for a in mv]
                        if dd and min(dd) < max(2.5, 0.06 * q[0]):
                            hit[lo] = hit.get(lo, 0) + 1; errs.setdefault(lo, []).append(min(dd))
                false_[lo] = false_.get(lo, 0) + sum(1 for a in mv if lo < a[0] < hi and not any(
                    math.hypot(q[0] - a[0], q[1] - a[1]) < max(3.0, 0.06 * a[0]) for q in ta))
    if os.environ.get("FIRST_SEEN") == "1" and VT is not None:    # 8 Dec (braking test): when did the MAP first see the
        run = 0                                                       # STANDING car(s) - 3 map frames in a row
        for i, st in enumerate(S):
            x, y, th = st["pose"]; c, s_ = math.cos(th), math.sin(th)
            mv = [((tr["x"] - x) * c + (tr["y"] - y) * s_, -(tr["x"] - x) * s_ + (tr["y"] - y) * c) for tr in st["movers"]]
            stand = [(a + WM.CENTRE, b) for a, b, _, _, v in VT[i] if np.isfinite(a) and v < 0.5 and a > -2]
            seen = [q for q in stand if any(math.hypot(q[0] - a[0], q[1] - a[1]) < max(3.0, 0.06 * q[0]) for a in mv)]
            run = run + 1 if seen else 0
            if run == 3:
                print(f"FIRST_SEEN standing car: map frame t={S[i - 2]['t']:.2f} s (3 in a row from there), "
                      f"{seen[0][0]:.0f} m ahead at t={st['t']:.2f} s", flush=True)
                break
        else:
            print("FIRST_SEEN standing car: NEVER seen by the map", flush=True)
    if oc:
        A = np.array([(x_, d_) for x_, d_, _ in oc]); K = np.array([k_ for *_, k_ in oc])
        for kind, nm in (("edge", "road edges"), ("line", "lane lines")):
            for lo, hi in ((-10, 0), (0, 10), (10, 20), (20, 30)):
                m_ = (K == kind) & (A[:, 0] > lo) & (A[:, 0] < hi)
                if m_.sum():
                    d_ = A[m_, 1]
                    print(f"SCORE2 truth map {nm:10s} {lo:>3}..{hi:<2} m: within 0.5 m {np.mean(d_ < 0.5) * 100:3.0f} %, "
                          f"within 1 m {np.mean(d_ < 1) * 100:3.0f} %, not drawn (>3 m) {np.mean(d_ > 3) * 100:3.0f} %, "
                          f"median off {np.median(d_[d_ < 3]) * 100 if (d_ < 3).any() else float('nan'):.0f} cm  ({m_.sum()} points)")
    for lo, hi in BINS:
        if n_true.get(lo):
            print(f"SCORE2 moving cars {lo}..{hi} m: found {hit.get(lo, 0) / n_true[lo] * 100:.0f} % of {n_true[lo]} car-frames "
                  f"(median {np.median(errs[lo]) if errs.get(lo) else float('nan'):.2f} m off); false moving boxes {false_.get(lo, 0)}")
    if "nofilm" in mode:
        return
    view = dict(yaw=0.0, pitch=30.0, dist=34.0, fov=44.0, look=(8.0, 0.0))
    rmax = max(st.get("reach", 40.0) for st in S)
    FR = float(os.environ.get("FILM_REACH", "0"))                  # 8 Dec (video hero): show the map this far ahead even
    rmax = max(rmax, FR)                                           # at town speed (pedestrians 20-70 m out)
    if rmax > 45:                                                  # a long look-ahead: higher, further camera, longer tile
        view = dict(yaw=0.0, pitch=26.0, dist=62.0, fov=44.0, look=(min(rmax, 110) * 0.25, 0.0))
    for k_, e_ in (("pitch", "FILM_PITCH"), ("dist", "FILM_DIST")):     # 8 Dec (braking test): frame my car AND the far car
        if os.environ.get(e_):
            view[k_] = float(os.environ[e_])
    if os.environ.get("FILM_LOOK"):
        view["look"] = (float(os.environ["FILM_LOOK"]), 0.0)
    ts = np.array([st["t"] for st in S])
    global FILM_T0
    FILM_T0 = ts[0]
    n = int((ts[-1] - ts[0]) * FPS)
    still = "still" in mode
    marks = {int(n * q) for q in (0.2, 0.4, 0.6, 0.8)} if still else None
    fpath = os.path.join(os.path.dirname(d), "video", f"{name}_front.mp4")      # the sim's own front camera, colour
    use_front = os.environ.get("FRONT", "1") != "0"                 # Vadim 7 Dec: ALWAYS show the front camera
    cap = cv2.VideoCapture(fpath) if use_front and os.path.exists(fpath) else None
    if cap is not None:
        print("front camera inset:", fpath)
    elif use_front:
        print("front camera inset: no colour footage for this drive -> the front camera's LABEL picture instead")
    if not still:
        out = os.path.join(d, f"map2_{name}.mp4")
        ff = subprocess.Popen([shutil.which("ffmpeg"), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{MV.W}x{MV.H}",
                               "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", out], stdin=subprocess.PIPE)
    for k in range(n):
        if still and k not in marks:
            continue
        t = ts[0] + k / FPS
        i = int(np.clip(np.searchsorted(ts, t), 0, len(S) - 1))
        st = dict(S[i], pose=m["pose_fn"](t), map_pose=S[i]["pose"])   # shapes from the last map frame, my car where it is now
        win0 = MV.WIN
        if rmax > 45:
            MV.WIN = (win0[0], max(win0[1], st.get("reach", 40.0), FR), -16.0, 16.0)
        img = MV.render(scene(st, t, truth, os.environ.get("GHOST", "1") != "0"), view)
        MV.WIN = win0
        hud(img, st)
        if HILITE is not None and HILITE[0] <= k / FPS <= HILITE[1]:
            legend(img)
        if cap is not None:
            front_inset(img, cap, t, still)
        elif use_front:
            front_inset_labels(img, z["front"][int(np.clip(np.searchsorted(z["ts"], t), 0, len(z["ts"]) - 1))])
        if still:
            p_ = os.path.join(d, f"map2_{name}_{t:04.1f}s.jpg")
            cv2.imwrite(p_, cv2.resize(img, (960, 540))); print("still:", p_)
        else:
            ff.stdin.write(img.tobytes())
    if not still:
        ff.stdin.close(); ff.wait()
        print("film:", out)


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0] if a else "turns1", " ".join(a[1:]))
