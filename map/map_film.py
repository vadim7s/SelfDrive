r"""MAP FILM (26 Nov): one real park shown through the world map (worldmap.py) in the 3D tile view (mapview.py).
Camera moves by keyframes (behind me on the drive-up, swings to the side when the free space is found, higher for
the reverse). Shapes ease toward their newest fit at 30 fps (worldmap.Smoother).
Run: C:\AI\FullSimDriving\rl_env\python.exe map_film.py <park=5> [still] [speed=1.5]
Out (PRIVATE until checked - built from my real cameras, though no picture of them is shown):
    seg_phaseA\tesla_PRIVATE\worldmap\map_park<k>.mp4 (+ still_*.jpg), steadiness report in the log"""
import math
import os
import shutil
import subprocess
import sys

import cv2
import numpy as np

import mapview as MV
import worldmap as WM

OFF_CAM = 1.39                                                  # truth is at the car centre, the map at the rear axle

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs", "real_maps")
FPS = 30


def ease(u):
    u = min(max(u, 0.0), 1.0)
    return u * u * (3 - 2 * u)


def view_at(t, keys):
    """keys: [(time, {yaw, pitch, dist, look})] -> eased in between"""
    if t <= keys[0][0]:
        return keys[0][1]
    for (ta, a), (tb, b) in zip(keys[:-1], keys[1:]):
        if t <= tb:
            k = ease((t - ta) / max(1e-6, tb - ta))
            out = {}
            for n in a:
                if n == "look":
                    out[n] = tuple(a[n][i] + (b[n][i] - a[n][i]) * k for i in range(2))
                else:
                    out[n] = a[n] + (b[n] - a[n]) * k
            return out
    return keys[-1][1]


class Outline:
    """THE DRIVABLE OUTLINE (26 Nov, Vadim: a junction = the other ways the car could go, shown by their kerbs): every
    map frame's road raster is eased into one street-frame canvas (the window forgets, this remembers); its smoothed
    boundary is traced, and kept ONLY where the far side was SEEN not-road (a real edge). Where the road runs into the
    unseen the outline stays open - that is a way on. Wide roads: no seen edge -> no line (limited, by design)."""
    def __init__(self, s_lo, s_hi, d_lo, d_hi, res=0.2):
        self.S0, self.D1, self.res = s_lo, d_hi, res
        self.road = np.zeros((int((d_hi - d_lo) / res) + 1, int((s_hi - s_lo) / res) + 1), np.float32)
        self.seen = np.zeros(self.road.shape, bool)

    def add(self, rr, seen):
        R_, s0, d1, res = rr[:4]
        j0, i0 = int(round((s0 - self.S0) / res)), int(round((self.D1 - d1) / res))
        h, w = R_.shape
        a0, b0 = max(0, i0), max(0, j0)
        a1, b1 = min(self.road.shape[0], i0 + h), min(self.road.shape[1], j0 + w)
        if a1 <= a0 or b1 <= b0:
            return
        new = R_[a0 - i0:a1 - i0, b0 - j0:b1 - j0].astype(np.float32) / 255.0
        sn = seen[a0 - i0:a1 - i0, b0 - j0:b1 - j0]
        old, was = self.road[a0:a1, b0:b1], self.seen[a0:a1, b0:b1]
        old[sn] = np.where(was[sn], old[sn] + 0.3 * (new[sn] - old[sn]), new[sn])
        was |= sn

    def lines(self, s_c, back=24.0, ahead=40.0, min_len=1.6):
        """-> polylines (N x 2, street s / d) of SEEN road edges near s_c"""
        c0 = max(0, int((s_c - back - self.S0) / self.res))
        c1 = min(self.road.shape[1], int((s_c + ahead - self.S0) / self.res))
        if c1 - c0 < 10:
            return []
        f = cv2.GaussianBlur(self.road[:, c0:c1], (0, 0), 2.5)
        f = cv2.resize(f, None, fx=2, fy=2, interpolation=cv2.INTER_LINEAR)                    # 0.1 m: smoother trace
        sn = cv2.resize(self.seen[:, c0:c1].astype(np.uint8), None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST) > 0
        road = (f > 0.5).astype(np.uint8)
        edge = cv2.dilate(((road == 0) & sn).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0   # seen not-road nearby
        cs, _ = cv2.findContours(road, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        r2, out = self.res / 2, []
        H_, W_ = road.shape
        for c in cs:
            c = c[:, 0, :]
            if len(c) < 20:
                continue
            ok = edge[c[:, 1], c[:, 0]] & (c[:, 0] > 2) & (c[:, 0] < W_ - 3) & (c[:, 1] > 2) & (c[:, 1] < H_ - 3)
            if ok.all():
                runs_ = [(0, len(c))]
            else:                                                 # rotate so a run never wraps round the end
                k = int(np.argmin(ok))
                c, ok = np.roll(c, -k, 0), np.roll(ok, -k)
                runs_ = WM.runs(ok, int(min_len / r2))
            for a_, b_ in runs_:
                q = c[a_:b_].astype(np.float32)
                if len(q) >= 13:                                  # 1.3 m moving average along the line: steady
                    k_ = np.ones(13, np.float32) / 13
                    q = np.stack([np.convolve(np.pad(q[:, i], 6, mode="edge"), k_, "valid") for i in (0, 1)], 1)
                q = q[::4]
                if len(q) >= 2:
                    out.append(np.stack([self.S0 + (c0 * 2 + q[:, 0] + 0.5) * r2, self.D1 - (q[:, 1] + 0.5) * r2], 1))
        return out


def truth_lines(f, z):
    """TRUTH MAP (Vadim, 27 Nov: 'the same map drawn from the sim'): CARLA's lanes across the road at every map frame
    (nav_lanes: left offset lo, hi, lane type) chained frame to frame into street-frame polylines: 'edge' = the outer
    sides of the road surface, 'line' = every boundary inside it. Junction frames break the lines (cross-section
    only: side roads are not in it). -> [(N x 2 street s / d, kind)]"""
    L, ts, J = z["nav_lanes"], z["ts"], z["nav_junction"]
    open_, done = [], []
    for k in range(len(ts)):
        x, y, th = f.m["pose_fn"](float(ts[k]))
        cx, cy = x + WM.CENTRE * math.cos(th), y + WM.CENTRE * math.sin(th)
        r = L[k][np.isfinite(L[k][:, 0])]
        r = r[(r[:, 2] <= 5) & (r[:, 2] != 3)]                    # road surface lanes: not sidewalk / border, and not
        # SHOULDER - CARLA renders those strips as kerb/footpath (segmentation tag 'sidewalk'; town5 check, 27 Nov)
        if J[k] or not len(r):
            done += open_; open_ = []
            continue
        lo, hi = r[:, 0].min(), r[:, 1].max()
        dr = r[r[:, 2] == 1]                                      # painted lines: a side of a DRIVING lane
        inner = sorted({round(v, 2) for v in np.r_[dr[:, 0], dr[:, 1]] if lo + 0.2 < v < hi - 0.2})
        nxt = []
        for o, kind in [(lo, "edge"), (hi, "edge")] + [(v, "line") for v in inner]:
            p = (cx - o * math.sin(th), cy + o * math.cos(th))
            j = next((q for q in open_ if q["kind"] == kind and abs(q["o"] - o) < 0.4), None)
            if j is None:
                j = dict(kind=kind, pts=[])
            else:
                open_.remove(j)
            j["o"] = o; j["pts"].append(p); nxt.append(j)
        done += open_; open_ = nxt
    return [(np.array(q["pts"]), q["kind"]) for q in done + open_ if len(q["pts"]) >= 2]


def outline_check(sc):
    """per map frame: each truth point (-10..30 m) -> distance to the nearest DRAWN map line of its kind (inf: none)"""
    pts = lambda L: np.concatenate(L) if L else np.zeros((0, 2))
    me = {"edge": pts([kb[0] for kb in sc["kerbs"]] + list(sc.get("outline", []))),
          "line": pts([p for it in sc["lanes"] for p in it[0]])}
    out = []
    for P, kind in sc["truth"]:
        for q in P[(P[:, 0] > -10) & (P[:, 0] < 30)]:
            M = me[kind]
            out.append((q[0], np.hypot(*(M - q).T).min() if len(M) else np.inf, kind))
    return out


class Film:
    def __init__(self, cache):
        self.m = WM.build(cache)
        self.cache = cache
        g = self.m["grid"]
        self.s_grid = np.arange(self.m["s_range"][0], self.m["s_range"][1], 0.25)
        self.sm = WM.Smoother(g.s, 0.10)
        self.states = self.m["states"]
        st_t = np.array([s["t"] for s in self.states])
        self.state_at = lambda t: self.states[int(np.clip(np.searchsorted(st_t, t), 0, len(self.states) - 1))]
        # which side the parked cars are on, and the space I end up in (for "selected")
        last = self.states[-1]
        self.final = self.m["pose_fn"](self.m["t_parked"])
        ks = last["kerbs"]                                       # the kerb I end up next to
        self.park_side = min(ks, key=lambda sd: abs(ks[sd][0](self.final[0]) - self.final[1])) if ks else 1
        rrs = [st["road_raster"] for st in self.states if st.get("road_raster") is not None]
        self.outline = None
        if rrs and "seen_raster" in self.states[0]:
            d_hi = max(r[2] for r in rrs)
            d_lo = min(r[2] - r[0].shape[0] * r[3] for r in rrs)
            self.outline = Outline(self.m["s_range"][0] - 5, self.m["s_range"][1] + 45, d_lo - 1, d_hi + 1, rrs[0][3])
        self._ol = []

    def layout_check(self, t, bounds):
        """compare what is DRAWN level with my car with the road layout ('satnav'): lane lines and sure edges, metres
        to my left. -> (fraction of layout lines matched within 0.5 m, their offsets, edge offsets)"""
        b = np.sort(bounds[np.isfinite(bounds)])
        if len(b) < 2:
            return None
        x, y, th = self.m["pose_fn"](t)
        s_c = x + WM.CENTRE * math.cos(th); d_c = y + WM.CENTRE * math.sin(th)
        mine = []
        for L in self.sm.lanes.values():
            kd = self.kerb_d(L["ref"], np.array([s_c]))
            if kd is not None and L["alpha"] > 0.3:
                mine.append(float(kd[0] - L["ref"] * L["o"] - d_c) * math.cos(th))
        lines, edges = b[1:-1], b[[0, -1]]
        errs = [min(abs(np.array(mine) - l_)) for l_ in lines] if mine else []
        found = (np.mean([e_ < 0.5 for e_ in errs]) if errs else 0.0) if lines.size else 1.0
        e_err = []
        for sd, k in self.sm.kerb.items():
            if k.get("conf", 1.0) >= 0.3:
                yk = float(np.interp(s_c, self.s_grid, k["d"]) - d_c) * math.cos(th)
                e_err.append(min(abs(edges - yk)))
        return found, np.array([e_ for e_ in errs if e_ < 0.5]), np.array(e_err)

    def kerb_d(self, side, s):
        k = self.sm.kerb.get(side)
        return None if k is None else np.interp(s, self.s_grid, k["d"])

    def scene_at(self, t):
        st = self.state_at(t)
        self.sm.update(st["kerbs"], st["lanes"], st["cars"], self.s_grid, st.get("g_s"), st.get("kerb_conf"), st.get("kerb_segs"))
        if st.get("t") != getattr(self, "_jt", None):           # one sighting per map frame, not per film frame
            self._jt = st.get("t"); self.sm.add_junctions(st.get("junctions"))
            if self.outline is not None:
                self.outline.add(st["road_raster"], st["seen_raster"])
                x_, y_, th_ = self.m["pose_fn"](t)
                self._ol = self.outline.lines(x_ + WM.CENTRE * math.cos(th_))
        x, y, th = self.m["pose_fn"](t)
        cx, cy = x + WM.CENTRE * math.cos(th), y + WM.CENTRE * math.sin(th)
        for j in self.sm.junctions:                              # for the score: where was I when it first showed?
            if "shown_at" not in j and j["alpha"] > 0.3:
                j["shown_at"] = cx
        c, s_ = math.cos(th), math.sin(th)
        to_car = lambda S, D: np.stack([(S - cx) * c + (D - cy) * s_, -(S - cx) * s_ + (D - cy) * c], 1)
        tl_ = [(P[np.abs(P[:, 0] - cx) < 45], k_) for P, k_ in (getattr(self, "truth", None) or [])]
        truth = [(to_car(P[:, 0], P[:, 1]), k_) for P, k_ in tl_ if len(P) >= 2]
        win_s = np.arange(cx - 30, cx + 32, 0.25)
        sc = dict(t=t, kerbs=[], lanes=[], cars=[], spots=[], road=None, truth=truth, ghost=getattr(self, "ghost", False))
        if st.get("road_raster") is not None:                  # the road surface as the map sees it (any shape)
            sc["road_raster"] = st["road_raster"] + ((cx, cy, th),)
        for side, k in self.sm.kerb.items():
            m = (self.s_grid >= k["lo"]) & (self.s_grid <= k["hi"]) & (np.abs(self.s_grid - cx) < 32)
            if m.sum() > 2:
                c_ = k.get("conf", 1.0)                       # certain: solid / unsure: dotted / too unsure: not drawn
                sup = getattr(self.sm, "kerb_support", {}).get(side)
                m2 = m & sup if sup is not None else m        # only where the edge was SEEN (not across a junction)
                if c_ >= 0.3:
                    for a_, b_ in WM.runs(m2, 4):
                        sl = slice(a_, b_)
                        sc["kerbs"].append((to_car(self.s_grid[sl], k["d"][sl]), k["alpha"] * min(1.0, 0.4 + c_), c_ < 0.6))
        sure = lambda sd: sd in self.sm.kerb and self.sm.kerb[sd].get("conf", 1.0) >= 0.3
        kp, ko = self.kerb_d(self.park_side, win_s), self.kerb_d(-self.park_side, win_s)
        # the road surface is bounded only by edges sure enough to draw; otherwise it runs out to the window's edge
        lft = self.kerb_d(1, win_s) if sure(1) else np.full_like(win_s, cy + 30.0)
        rgt = self.kerb_d(-1, win_s) if sure(-1) else np.full_like(win_s, cy - 30.0)
        sc["road"] = np.r_[to_car(win_s, lft), to_car(win_s[::-1], rgt[::-1])]
        if kp is not None:
            for L in self.sm.lanes.values():
                for s0, s1 in L["segs"]:
                    ss = np.arange(max(s0, win_s[0]), min(s1, win_s[-1]) + 0.01, 0.25)
                    if len(ss) >= 2:
                        kr = self.kerb_d(L["ref"], ss)
                        if kr is not None:
                            sc["lanes"].append(([to_car(ss, kr - L["ref"] * L["o"])], L["alpha"]))
        for car in self.sm.cars:
            kd = self.kerb_d(car["side"], np.array([car["mid"] - 1, car["mid"], car["mid"] + 1]))
            if kd is None or car["alpha"] <= 0:
                continue
            if any(j["alpha"] > 0.3 and j["s0"] - 1 < car["mid"] < j["s1"] + 1 and (j["kind"] == "junction" or j["side"] == car["side"])
                   for j in self.sm.junctions):                  # a car in a junction's mouth is traffic, not parked
                continue
            d = kd[1] - car["side"] * (WM.KERB_GAP + WM.PARKED_W / 2)
            hd = math.atan2(kd[2] - kd[0], 2.0)
            p = to_car(np.array([car["mid"]]), np.array([d]))[0]
            sc["cars"].append((p[0], p[1], hd - th, car["len"], car["alpha"]))
        # the drivable outline: seen road edges round corners and into side roads (not where a fitted kerb already is)
        for pl in self._ol:
            far = np.ones(len(pl), bool)
            for sd, k in self.sm.kerb.items():
                if k.get("conf", 1.0) >= 0.3:
                    inr = (pl[:, 0] >= k["lo"]) & (pl[:, 0] <= k["hi"])
                    far &= ~(inr & (np.abs(pl[:, 1] - np.interp(pl[:, 0], self.s_grid, k["d"])) < 0.8))
            for a_, b_ in WM.runs(far, 4):
                sc.setdefault("outline", []).append(to_car(pl[a_:b_, 0], pl[a_:b_, 1]))
        # junctions = the WAYS ON: an arrow straight on and into each side road (no box, no label)
        for j in self.sm.junctions:
            if j["alpha"] <= 0.02 or (j["s1"] < cx - 4):
                continue
            sm_ = (j["s0"] + j["s1"]) / 2
            sides = (1, -1) if j["kind"] == "junction" else (j["side"],)
            tq = np.linspace(0, 1, 16)[:, None]
            for sd in sides:                                     # a quarter turn from my lane into the arm
                P0, P1, P2 = np.array([sm_ - 7, cy]), np.array([sm_, cy]), np.array([sm_, cy + sd * 7.5])
                B = (1 - tq) ** 2 * P0 + 2 * (1 - tq) * tq * P1 + tq ** 2 * P2
                sc.setdefault("ways", []).append((to_car(B[:, 0], B[:, 1]), j["alpha"]))
            ss = np.linspace(sm_ - 7, sm_ + 8, 12)
            sc.setdefault("ways", []).append((to_car(ss, np.full_like(ss, cy)), j["alpha"]))
        for tr in st.get("movers", []):                         # MOVING cars: on their speed to this very moment
            if not tr.get("moving"):
                continue
            dt = float(np.clip(t - st["t"], 0, 0.3))
            p = to_car(np.array([tr["s"] + tr["vs"] * dt]), np.array([tr["d"] + tr["vd"] * dt]))[0]
            a_ = float(np.clip((tr["hits"] - 2) / 4, 0, 1)) * float(np.clip(1 - (tr["miss"] - 2) / 4, 0, 1))
            sc.setdefault("movers", []).append((p[0], p[1], (0.0 if tr["vs"] > 0 else math.pi) - th, tr["L"], a_))
        for sp in WM.spots_side(self.sm, self.park_side):
            ss = np.linspace(sp["s0"], sp["s1"], 12)
            kd = self.kerb_d(self.park_side, ss)
            if kd is None:
                continue
            inner = kd - self.park_side * WM.KERB_GAP
            outer = kd - self.park_side * (WM.KERB_GAP + WM.PARKED_W)
            poly = np.r_[to_car(ss, inner), to_car(ss[::-1], outer[::-1])]
            sel = sp["s0"] - 0.5 <= self.final[0] + WM.CENTRE <= sp["s1"] + 0.5
            sc["spots"].append((poly, f"{sp['len']:.1f} m", sp["alpha"], sel))
        return sc


class FrontInset:
    """the REAL front camera in the top-right corner of the map film (Vadim, 26 Nov: judge the map by eye).
    Sim drives: runs\\video\\<name>_front.mp4 at 30 fps, frame k = time k / 30 s."""
    def __init__(self, path, fps=30.0):
        self.cap = cv2.VideoCapture(path) if os.path.exists(path) else None
        self.fps, self.k, self.fr = fps, -1, None

    def at(self, t):
        if self.cap is None:
            return None
        want = int(round(t * self.fps))
        if want < self.k or want > self.k + 60:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, want); self.k = want - 1
        while self.k < want:
            ok, fr = self.cap.read()
            if not ok:
                break
            self.fr, self.k = fr, self.k + 1
        return self.fr

    def paste(self, img, t):
        fr = self.at(t)
        if fr is None:
            return img
        h, w = img.shape[:2]
        iw = w // 4; ih = int(iw * fr.shape[0] / fr.shape[1]); x0, y0 = w - iw - 28, 28
        img[y0 - 2:y0 + ih + 2, x0 - 2:x0 + iw + 2] = (200, 235, 230)
        img[y0:y0 + ih, x0:x0 + iw] = cv2.resize(fr, (iw, ih), interpolation=cv2.INTER_AREA)
        cv2.putText(img, "FRONT CAMERA", (x0 + 10, y0 + ih - 12), cv2.FONT_HERSHEY_DUPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(img, "FRONT CAMERA", (x0 + 10, y0 + ih - 12), cv2.FONT_HERSHEY_DUPLEX, 0.6, (230, 250, 245), 1, cv2.LINE_AA)
        return img


def source(src):
    """'5' = my real park 5 (PRIVATE cache), 'sim:street1' = a sim drive (runs\worldmap_sim) -> (cache, out dir, name)"""
    if src.startswith("sim:"):
        d = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs", "worldmap_sim")
        return os.path.join(d, src[4:] + ".npz"), d, src[4:]
    return os.path.join(OUT, f"park{src}_10hz.npz"), OUT, f"park{src}"


def main(src="sim:street1", still=False, speed=1.0):
    pal = os.environ.get("MAP_PALETTE", "teal_road6")       # 26 Nov: Vadim chose the near-black teal road (visual only)
    MV.set_palette(pal)
    cache, out_dir, name = source(src)
    inset = FrontInset(os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs", "video", f"{name}_front.mp4"))
    f = Film(cache)
    T0, T_end = f.m["t_start"], f.m["t_parked"] + 1.5
    t_rev = f.m["t_rev"]
    # MAIN VIEW = above and behind, looking ahead as I drive (Vadim); two short spins to the side: when the free
    # space comes up, and to watch the reverse; then back behind
    ps = f.park_side                                           # +1: the kerb is on my left -> orbit out to my right
    chase = dict(yaw=0.0, pitch=24.0, dist=28.0, fov=42.0, look=(11.0, 0.0))
    side = dict(yaw=ps * 80.0, pitch=34.0, dist=24.0, fov=42.0, look=(-1.0, ps * 1.5))
    keys = [(T0, chase), (t_rev - 4.0, chase),
            (t_rev - 1.5, side), (t_rev + 1.0, side),
            (t_rev + 3.5, dict(yaw=ps * 35.0, pitch=50.0, dist=24.0, fov=42.0, look=(-2.0, ps * 1.0))),
            (T_end - 2.5, dict(yaw=ps * 35.0, pitch=50.0, dist=24.0, fov=42.0, look=(-2.0, ps * 1.0))),
            (T_end, dict(chase, look=(4.0, 0.0)))]
    cruise = f.m["t_parked"] - t_rev < 0.5                     # no park (freeway): chase, with a slow spin each way
    if cruise:
        T_end = f.m["t_parked"] - 0.2
        D = T_end - T0
        spin = lambda yw: dict(yaw=yw, pitch=16.0, dist=30.0, fov=46.0, look=(10.0, 0.0))
        chase = dict(yaw=0.0, pitch=9.0, dist=30.0, fov=46.0, look=(10.0, 0.0))       # low: my car, the horizon and the sun
        # junctions (from the road layout): stay in the FORWARD chase view from ~30 m before until 2 s after; spin only
        # in the two longest junction-free stretches (Vadim, 26 Nov)
        zc = np.load(f.cache)
        busy = np.zeros(int(D * 10) + 2, bool)
        if "nav_junction" in zc.files:
            for tt, j_, ah in zip(zc["ts"], zc["nav_junction"], zc["nav_junction_ahead"]):
                if j_ or 0 <= ah < 30:
                    k0 = int((tt - T0) * 10)
                    busy[max(0, k0):min(len(busy), k0 + 21)] = True
        free = sorted(WM.runs(~busy, 60), key=lambda r: -(r[1] - r[0]))[:2]          # >= 6 s junction-free
        keys = [(T0, chase)]
        for (a_, b_), yw in sorted(zip(sorted(free), (70.0, -70.0))):
            ta, tb = T0 + a_ / 10 + 0.5, T0 + b_ / 10 - 0.5
            m_ = (ta + tb) / 2
            keys += [(ta, chase), (m_ - 0.6, spin(yw)), (m_ + 0.6, spin(yw)), (tb, chase)]
        keys += [(T_end, chase)]
        keys = sorted(keys, key=lambda k_: k_[0])
        print("  camera: forward through junctions; spins at", [round(k_[0], 1) for k_ in keys], flush=True)
    sunset = "freeway" in name
    os.makedirs(out_dir, exist_ok=True)
    n = int((T_end - T0) / speed * FPS)
    if still:
        marks = {int(n * q) for q in (0.15, 0.4, 0.55, 0.62, 0.75, 0.97)}
    else:
        out = os.path.join(out_dir, f"map_{name}" + ("_truth" if os.environ.get("GHOST", "1") == "1" and "nav_lanes" in np.load(f.cache).files else "") + ".mp4")
        ff = subprocess.Popen([shutil.which("ffmpeg"), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{MV.W}x{MV.H}",
                               "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", out], stdin=subprocess.PIPE)
    steady, prev = [], None                                       # how far drawn shapes move frame to frame (street frame)
    z_ = np.load(f.cache)                                         # sim truth: when does each parked car first show?
    truth_mid = ([float(np.mean([f.m["R"] @ q for q in b], 0)[0]) for b in z_["truth_boxes"]] if "truth_boxes" in z_.files else [])
    first_seen = {}
    lay = []                                                      # GPS proxy: map vs the road layout, per map frame
    nav = (z_["nav_bounds"], z_["ts"]) if "nav_bounds" in z_.files else None
    if "nav_lanes" in z_.files:                                   # the layout check reads the same truth (no shoulders)
        nb = np.full(z_["nav_bounds"].shape, np.nan)
        for k_, L_ in enumerate(z_["nav_lanes"]):
            r_ = L_[np.isfinite(L_[:, 0])]; r_ = r_[(r_[:, 2] <= 5) & (r_[:, 2] != 3)]
            u_ = np.unique(np.round(np.r_[r_[:, 0], r_[:, 1]], 2))[:nb.shape[1]]; nb[k_, :len(u_)] = u_
        nav = (nb, z_["ts"])
    f.truth = truth_lines(f, z_) if "nav_lanes" in z_.files else None
    f.ghost = f.truth is not None and os.environ.get("GHOST", "1") == "1"     # the truth map drawn thin (amber) over mine
    oc = []
    last_k = -1
    for i in range(n):
        t = T0 + i * speed / FPS
        sc = f.scene_at(t)
        now = {("k", sd): float(np.mean(k["d"])) for sd, k in f.sm.kerb.items()}
        now.update({("c", c["side"], round(c["mid"])): c["mid"] for c in f.sm.cars})
        if prev:
            common = set(now) & set(prev)
            if common:
                steady.append(max(abs(now[k_] - prev[k_]) for k_ in common))
        prev = now
        if nav is not None:
            k_ = int(np.argmin(np.abs(nav[1] - t)))
            if k_ != last_k and abs(nav[1][k_] - t) < 0.06:
                last_k = k_
                lay.append(f.layout_check(t, nav[0][k_]))
                if f.truth:
                    oc += outline_check(sc)
        if truth_mid:
            xs, ys, ths = f.m["pose_fn"](t)
            me = xs + WM.CENTRE * math.cos(ths)
            for c in f.sm.cars:
                if c["side"] == f.park_side and c["alpha"] > 0.3:
                    k_ = int(np.argmin([abs(m_ - c["mid"]) for m_ in truth_mid]))
                    if abs(truth_mid[k_] - c["mid"]) < 2.5 and k_ not in first_seen:
                        first_seen[k_] = truth_mid[k_] - me
        if still:
            if i in marks:
                cv2.imwrite(os.path.join(out_dir, f"still_{name}_{pal}_{t:04.1f}s.jpg"), cv2.resize(MV.render(dict(sc, sunset=sunset), view_at(t, keys)), (960, 540)))
            continue
        ff.stdin.write(inset.paste(MV.render(dict(sc, sunset=sunset), view_at(t, keys)), t).tobytes())
        if i % 150 == 0:
            print(f"  film {t:5.1f} s / {T_end:.0f} s   cars {len(sc['cars'])}  spots {len(sc['spots'])}", flush=True)
    if not still:
        ff.stdin.close(); ff.wait()
        print("film:", out)
    if lay:
        L = [x for x in lay if x is not None]
        found = np.array([x[0] for x in L]); err = np.concatenate([x[1] for x in L]) if L else np.zeros(0)
        e_err = np.concatenate([x[2] for x in L]) if L else np.zeros(0)
        print(f"GPS-PROXY lane lines: {np.mean(found) * 100:.0f} % of the layout's lane lines drawn within 0.5 m "
              f"(median offset {np.median(err) * 100 if len(err) else float('nan'):.0f} cm); road edges drawn: "
              f"{len(e_err)} checks, median off {np.median(e_err) * 100 if len(e_err) else float('nan'):.0f} cm  (rough reference)")
    if oc:                                                        # TRUTH MAP: my drawn lines vs CARLA's, by range
        A = np.array([(x_, d_) for x_, d_, _ in oc]); K = np.array([k_ for *_, k_ in oc])
        for kind, name_ in (("edge", "road edges"), ("line", "lane lines")):
            for lo, hi in ((-10, 0), (0, 10), (10, 20), (20, 30)):
                m_ = (K == kind) & (A[:, 0] > lo) & (A[:, 0] < hi)
                if m_.sum():
                    d_ = A[m_, 1]
                    print(f"SCORE truth map {name_:10s} {lo:>3}..{hi:<2} m: drawn within 0.5 m {np.mean(d_ < 0.5) * 100:3.0f} %, "
                          f"within 1 m {np.mean(d_ < 1) * 100:3.0f} %, not drawn (>3 m) {np.mean(d_ > 3) * 100:3.0f} %, "
                          f"median off {np.median(d_[d_ < 3]) * 100 if (d_ < 3).any() else float('nan'):.0f} cm  ({m_.sum()} points)")
    if "nav_junction" in z_.files:                                # junctions: layout vs map (rough reference)
        nj, nt = z_["nav_junction"], z_["ts"]
        sj = np.array([f.m["pose_fn"](t_)[0] + WM.CENTRE for t_ in nt])
        lay_j = [(float(sj[a_]), float(sj[b_ - 1])) for a_, b_ in WM.runs(nj.astype(bool), 2)]
        got = [(j["s0"], j["s1"], j["kind"], j.get("shown_at", np.nan)) for j in f.sm.junctions if j["alpha"] > 0.5]
        for a_, b_ in lay_j:
            hit = [g_ for g_ in got if g_[0] < b_ + 3 and g_[1] > a_ - 3]
            if hit:
                g_ = min(hit, key=lambda x: abs((x[0] + x[1]) / 2 - (a_ + b_) / 2))
                print(f"GPS-PROXY junction {a_:.0f}-{b_:.0f} m: FOUND as {g_[2]} {g_[0]:.0f}-{g_[1]:.0f} m "
                      f"(ends {g_[0] - a_:+.1f} / {g_[1] - b_:+.1f} m); shown {a_ - g_[3]:.0f} m BEFORE I reached it")
            else:
                print(f"GPS-PROXY junction {a_:.0f}-{b_:.0f} m: MISSED")
        extra = [g_ for g_ in got if not any(g_[0] < b_ + 3 and g_[1] > a_ - 3 for a_, b_ in lay_j)]
        print(f"GPS-PROXY junctions: layout {len(lay_j)}, map {len(got)}, map-only (not in layout) {len(extra)}: "
              f"{[(round(x[0]), round(x[1]), x[2]) for x in extra]}")
    if "veh_truth" in z_.files and len(z_["veh_truth"]):          # moving cars: map vs the sim's truth
        VT = z_["veh_truth"]
        for lo, hi in ((-8, 30), (30, 60), (60, 100)):                # near (the ground grid) / far (the front camera image)
            hit, errs, false_, n_true = 0, [], 0, 0
            for st, vt in zip(f.states, VT[-len(f.states):]):
                ps = st["pose"]; cth, sth = math.cos(ps[2]), math.sin(ps[2])
                mv = [((tr["s"] - ps[0]) * cth + (tr["d"] - ps[1]) * sth, -(tr["s"] - ps[0]) * sth + (tr["d"] - ps[1]) * cth)
                      for tr in st.get("movers", []) if tr.get("moving")]
                # truth movers: > 3 m/s (the layer's own 'moving'); a hit / a false box: within 2.5 m or 6 % of the range
                # (far out one pixel row is metres); a box is false only if NO true car (any speed) is that close
                tv = [(x_ + OFF_CAM, y_) for x_, y_, _, _, v_ in vt if np.isfinite(x_) and v_ > 3.0 and lo < x_ + OFF_CAM < hi and abs(y_) < 12]
                ta = [(x_ + OFF_CAM, y_) for x_, y_, _, _, v_ in vt if np.isfinite(x_)]
                n_true += len(tv)
                for q in tv:
                    dd = [math.hypot(q[0] - a_[0], q[1] - a_[1]) for a_ in mv]
                    if dd and min(dd) < max(2.5, 0.06 * q[0]):
                        hit += 1; errs.append(min(dd))
                false_ += sum(1 for a_ in mv if lo < a_[0] < hi and not any(math.hypot(q[0] - a_[0], q[1] - a_[1]) < max(3.0, 0.06 * a_[0]) for q in ta))
            if n_true:
                print(f"SCORE moving cars {lo}..{hi} m ahead (truth): found {hit / n_true * 100:.0f} % of {n_true} car-frames "
                      f"within max(2.5 m, 6 %) (median {np.median(errs) if errs else float('nan'):.2f} m off); false moving boxes {false_}")
    if first_seen:
        ahead = sorted(v for v in first_seen.values())
        print(f"FIRST SEEN: {len(first_seen)} of {len(truth_mid)} parked cars; distance ahead of my car when its box first shows: "
              f"{[round(v, 1) for v in ahead]} m (window shows {MV.WIN[1]:.0f} m ahead)")
    if steady:
        st = np.array(steady) * 100
        print(f"STEADINESS: kerbs + parked cars move per frame: median {np.median(st):.2f} cm, 99% {np.percentile(st, 99):.2f} cm, "
              f"max {st.max():.2f} cm")
    score(f)
    print("parked side", f.park_side, "| final", np.round(f.final, 2), "| cars", [(c['side'], round(c['mid'], 1), round(c['len'], 1)) for c in f.sm.cars])


def score(f):
    """sim only: the map against the truth (kerb line, parked-car ends, the free space) in the street frame"""
    z = np.load(f.cache)
    if "truth_boxes" not in z.files:
        return
    R = f.m["R"]
    tk = np.array([R @ p for p in z["truth_kerb"]])
    k = f.sm.kerb.get(f.park_side)
    if k is not None:
        m = (tk[:, 0] > k["lo"]) & (tk[:, 0] < k["hi"])
        err = np.interp(tk[m, 0], f.s_grid, k["d"]) - tk[m, 1]
        print(f"SCORE kerb (parking side): mean offset {np.mean(err) * 100:+.0f} cm, spread {np.std(err) * 100:.0f} cm, tilt {np.degrees(np.polyfit(tk[m, 0], err, 1)[0]):+.2f} deg, ends {err[0]*100:+.0f} / {err[-1]*100:+.0f} cm over {tk[m,0][-1]-tk[m,0][0]:.0f} m")
    tb = [np.array([R @ p for p in b]) for b in z["truth_boxes"]]
    ends = sorted((b[:, 0].min(), b[:, 0].max()) for b in tb)
    print("   truth cars:", [(round(a, 1), round(b, 1)) for a, b in ends], "kerb truth d", round(float(np.median(tk[:, 1])), 2), "slope", round(float(np.polyfit(tk[:, 0], tk[:, 1], 1)[0]), 4))
    errs = []
    for c in f.sm.cars:
        if c["side"] != f.park_side or c["alpha"] < 0.5:
            continue
        a0, a1 = c["mid"] - c["len"] / 2, c["mid"] + c["len"] / 2
        t0, t1 = min(ends, key=lambda e: abs((e[0] + e[1]) / 2 - c["mid"]))
        errs += [a0 - t0, a1 - t1]
        print(f"   car {a0:6.1f}..{a1:6.1f}  truth {t0:6.1f}..{t1:6.1f}")
    if errs:
        e = np.abs(errs) * 100
        print(f"SCORE parked-car ends: median {np.median(e):.0f} cm, worst {e.max():.0f} cm ({len(errs) // 2} cars of {len(tb)})")
    gaps = [b0 - a1 for (a0, a1), (b0, b1) in zip(ends[:-1], ends[1:]) if b0 - a1 > 5.0]
    sp = WM.spots_side(f.sm, f.park_side)
    print(f"SCORE free space: true {[round(g, 2) for g in gaps]} m, map {[round(s['len'], 2) for s in sp]} m")
    for (a0, a1), (b0, b1) in zip(ends[:-1], ends[1:]):
        if b0 - a1 > 5.0:
            for s_ in sp:
                if s_["s0"] < b0 and s_["s1"] > a1:
                    print(f"SCORE space ends: rear {(s_['s0'] - a1) * 100:+.0f} cm, front {(s_['s1'] - b0) * 100:+.0f} cm "
                          f"(+ = further forward); length error {(s_['len'] - (b0 - a1)) * 100:+.0f} cm")


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0] if a else "sim:street1", "still" in a, float(next((x for x in a if x.replace('.', '').isdigit() and '.' in x), 1.0)))
