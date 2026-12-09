r"""WORLD MAP v2 (27 Nov, Vadim: "the map must help all driving scenarios") - see WORLDMAP_V2_DESIGN.md.
v1 (worldmap.py) pins everything to one straight street; v2 has no street at all:
  EVIDENCE  a WORLD-aligned rolling grid around my car (0.1 m, whole-cell scrolling: no resampling blur).
  EDGES     traced along the boundary of the seen road (any shape: bends, corners, side roads); an edge counts
            only where the far side was SEEN and is not road (an unseen frontier is not an edge). Footpath beyond
            = KERB (solid), otherwise a soft edge (dotted).
  LANES     each lane-paint mark (a dash, or a stretch of solid line) -> its centre line, from its own shape.
  MOVERS    a 2D Kalman tracker (x, y, vx, vy) in the world: a car turning at a junction stays one track.
Frames: WORLD (x, y, heading from the cache's pose). Car frame: x ahead from the car CENTRE, y left.
Same inputs as v1 (worldmap_data / freeway_rec caches). Film + scores: film2.py."""
import math
import os

import cv2
import numpy as np
from scipy.spatial import cKDTree

import tesla_rig as T
import worldmap as WM

CENTRE_M = 1.39                                   # car centre ahead of the rear axle (= worldmap.CENTRE)
HALF = 40.0                                       # the grid reaches 40 m every way from my car
SEEN_MIN = 0.15
EDGE_SMOOTH = 15                                  # contour points (0.1 m) averaged along an edge
LANE_P = float(os.environ.get("LANE_P", "0.25"))      # paint share of a cell's sightings that makes it paint
LANE_FAT = float(os.environ.get("LANE_FAT", "0.3"))   # a mark wider than this (spread, m) is a blob, not a line
LANE_MINL = float(os.environ.get("LANE_MINL", "0.8"))  # shortest mark kept (m)
LANE_BLUR = float(os.environ.get("LANE_BLUR", "0"))    # paint evidence blur (cells) before the threshold
EDGE_BLUR, EDGE_MIN = 2.5, 20                     # evidence blur (cells, 0.25 m) before tracing; shortest edge kept (cells)
HOLE_MAX = 12.0                                   # m^2: smaller holes in the road are filled, not outlined
EDGE_IN = -0.08                                   # into the road (+) / out (-). Calibrated on the TRUTH FROM ABOVE (27 Nov):
                                                  # the traced edge sits 0.05-0.18 m inside the rendered road on all 4
                                                  # drives. (The earlier +0.32 was against CARLA's painted-lane edge, which
                                                  # stops short of the rendered road - wrong reference.)
LANE_TILE = 20                                    # cells (2 m): tile size for cutting merged paint blobs
CHAIN_GAP, CHAIN_DEG, CHAIN_SIDE = 6.0, 12.0, 0.35  # dashes join into one line: gap, angle, sideways step


class WorldGrid(WM.RollingGrid):
    def __init__(self, half=HALF):
        super().__init__(back=half, ahead=half, side=half)


def _cells_to_world(g, ij):
    return np.stack([g.s0 + (ij[:, 1] + 0.5) * WM.RES, g.d1 - (ij[:, 0] + 0.5) * WM.RES], 1)


def edges(g):
    """-> [(N x 2 world points, is_kerb)]: the road's outline where it is a real, seen boundary"""
    seen = g.acc[4] > SEEN_MIN
    pr = (g.acc[0] + g.acc[1] + g.acc[3]) / np.maximum(g.acc[4], 1e-6)       # cars stand ON the road
    pr = cv2.GaussianBlur(np.where(seen, pr, 0).astype(np.float32), (0, 0), EDGE_BLUR) / np.maximum(
        cv2.GaussianBlur(seen.astype(np.float32), (0, 0), EDGE_BLUR), 1e-3)                # smooth evidence: no zig-zag
    road = ((pr > 0.5) & seen).astype(np.uint8)
    road = cv2.morphologyEx(road, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    road = cv2.morphologyEx(road, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    hc, hh = cv2.findContours(road, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)       # fill small HOLES in the road (a shadow
    if hh is not None:                                                             # under a car, a manhole): no edge ring
        for k_, h_ in enumerate(hh[0]):
            if h_[3] >= 0 and cv2.contourArea(hc[k_]) < HOLE_MAX / WM.RES ** 2:
                cv2.drawContours(road, hc, k_, 1, -1)
    other = (seen & (road == 0)).astype(np.uint8)                              # seen, and not road
    near_other = cv2.dilate(other, np.ones((7, 7), np.uint8)) > 0
    kerb = (g.acc[2] / np.maximum(g.acc[4], 1e-6) > 0.3) & seen
    near_kerb = cv2.dilate(kerb.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    rb = cv2.GaussianBlur(road.astype(np.float32), (0, 0), 3.0)
    gx, gy = cv2.Sobel(rb, cv2.CV_32F, 1, 0, ksize=5), cv2.Sobel(rb, cv2.CV_32F, 0, 1, ksize=5)   # points INTO the road
    cs, _ = cv2.findContours(road, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    out = []
    for c in cs:
        c = c[:, 0, ::-1]                                                      # (i, j)
        if len(c) < 20:
            continue
        ok = near_other[c[:, 0], c[:, 1]]
        ok &= (c[:, 0] > 1) & (c[:, 0] < g.nd - 2) & (c[:, 1] > 1) & (c[:, 1] < g.ns - 2)    # the grid's own border is no edge
        P = _cells_to_world(g, c.astype(np.float64))
        nx, ny = gx[c[:, 0], c[:, 1]], -gy[c[:, 0], c[:, 1]]              # image rows run down = world y up
        nn = np.hypot(nx, ny) + 1e-6
        P = P + EDGE_IN * np.stack([nx / nn, ny / nn], 1)
        k = np.ones(EDGE_SMOOTH) / EDGE_SMOOTH
        Ps = np.stack([np.convolve(np.r_[P[-7:, a], P[:, a], P[:7, a]], k, "valid") for a in (0, 1)], 1)[:len(P)]
        kb = near_kerb[c[:, 0], c[:, 1]]
        for a, b in WM.runs(ok, EDGE_MIN):                                     # >= 2 m of real boundary
            seg = Ps[a:b:2]
            if len(seg) >= 3:
                out.append((seg, bool(kb[a:b].mean() > 0.5)))
    return out


def lanes(g):
    """-> [N x 2 world points]: the centre line of every lane-paint mark"""
    seen = g.acc[4] > SEEN_MIN
    pl = g.acc[1] / np.maximum(g.acc[4], 1e-6)
    if LANE_BLUR > 0:                                     # patchy (learned) paint: smooth the evidence first
        pl = cv2.GaussianBlur(np.where(seen, pl, 0).astype(np.float32), (0, 0), LANE_BLUR) / np.maximum(
            cv2.GaussianBlur(seen.astype(np.float32), (0, 0), LANE_BLUR), 1e-3)
    m = ((pl > LANE_P) & seen).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    out, groups = [], []
    for k in range(1, n):
        if st[k, 4] < 6:
            continue
        ij = np.argwhere(lab[st[k, 1]:st[k, 1] + st[k, 3], st[k, 0]:st[k, 0] + st[k, 2]] == k) + [st[k, 1], st[k, 0]]
        if min(st[k, 2], st[k, 3]) * WM.RES > 3.0:        # MERGED paint (7 Dec): a solid line touching junction marks makes
            tl = ij // LANE_TILE                          # one blob metres wide, which then failed 'thin'; cut it into
            _, inv = np.unique(tl, axis=0, return_inverse=True)   # 2 m tiles and judge each piece as its own mark
            inv = np.asarray(inv).ravel()
            groups += [ij[inv == q] for q in range(inv.max() + 1) if (inv == q).sum() >= 6]
        else:
            groups.append(ij)
    for ij in groups:
        P = _cells_to_world(g, ij.astype(np.float64))
        c = P.mean(0)
        u, sv, vt = np.linalg.svd(P - c, full_matrices=False)
        ax = vt[0]
        t = (P - c) @ ax
        L = t.max() - t.min()
        wide = sv[1] / math.sqrt(len(P))
        if L > 4.0:                                       # a long line: width measured LOCALLY, per 1.5 m piece (7 Dec:
            nb_ = int(math.ceil(L / 1.5))                 # across a 60 m line the slightest bend read as 'fat', and the
            b_ = np.clip(((t - t.min()) / L * nb_).astype(int), 0, nb_ - 1)   # solid centre lines were never drawn)
            ws = []
            for q in range(nb_):
                Q = P[b_ == q]
                if len(Q) >= 4:
                    ws.append(np.linalg.svd(Q - Q.mean(0), compute_uv=False)[-1] / math.sqrt(len(Q)))
            wide = float(np.median(ws)) if ws else wide
        if L < LANE_MINL or wide > LANE_FAT:                                   # a speck, or a fat blob (not a line)
            continue
        if L <= 4.0:
            out.append(np.array([c + ax * t.min(), c + ax * t.max()]))
        else:                                                                  # a long (maybe curved) line: 1.5 m pieces
            nb = int(math.ceil(L / 1.5))
            b = np.clip(((t - t.min()) / L * nb).astype(int), 0, nb - 1)
            pts = [P[b == q].mean(0) for q in range(nb) if (b == q).any()]
            if len(pts) >= 2:
                out.append(np.array(pts))
    return [resample(P) for P in chain(out)]


def resample(P, step=0.25):
    """a polyline -> points every 0.25 m along it"""
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]
    if d[-1] < step:
        return P
    q = np.arange(0, d[-1] + 1e-6, step)
    return np.stack([np.interp(q, d, P[:, 0]), np.interp(q, d, P[:, 1])], 1)


def chain(segs):
    """dashes -> continuous lane lines: join two marks end to end when the gap is short, they point the same way and
    the second lies on the first's line (greedy, shortest gap first; each end used once)"""
    if len(segs) < 2:
        return segs
    ends = []                                                              # (segment, which end, point, outward dir)
    for i, P in enumerate(segs):
        for e, (a, b) in enumerate(((P[1], P[0]), (P[-2], P[-1]))):
            u = b - a; u = u / (np.linalg.norm(u) + 1e-9)
            ends.append((i, e, b, u))
    cos_ = math.cos(math.radians(CHAIN_DEG))                              # all end pairs at once (7 Dec: speed)
    I = np.array([e[0] for e in ends]); Pp = np.array([e[2] for e in ends]); U = np.array([e[3] for e in ends])
    Wv = Pp[None, :, :] - Pp[:, None, :]                                   # w = q - p for (a, b)
    gap = np.hypot(Wv[..., 0], Wv[..., 1])
    uw = np.einsum("ak,abk->ab", U, Wv)
    cr = np.abs(U[:, None, 0] * Wv[..., 1] - U[:, None, 1] * Wv[..., 0])
    ok = (np.triu(np.ones_like(gap, bool), 1) & (I[:, None] != I[None, :]) & (gap <= CHAIN_GAP)
          & (-(U @ U.T) >= cos_) & (uw >= 0) & (cr <= CHAIN_SIDE + 0.03 * gap))
    A_, B_ = np.nonzero(ok)
    cand = list(zip(gap[A_, B_].tolist(), A_.tolist(), B_.tolist()))
    par = list(range(len(segs)))
    find = lambda x: x if par[x] == x else find(par[x])
    used, nb = set(), {}
    for gap, a, b in sorted(cand):
        i, j = ends[a][0], ends[b][0]
        if a in used or b in used or find(i) == find(j):
            continue
        used |= {a, b}; par[find(i)] = find(j)
        nb[a], nb[b] = b, a
    out, done = [], set()
    for i in range(len(segs)):
        if i in done:
            continue
        e0 = 2 * i                                                         # walk to one end of the chain
        cur, e = i, 0
        while (2 * cur + e) in nb:
            o = nb[2 * cur + e]; cur, e = ends[o][0], 1 - ends[o][1]
            if cur == i:
                break
        pts, start = [], (cur, e)                                          # now walk forward from there
        cur, e = start
        while True:
            done.add(cur)
            P = segs[cur] if e == 0 else segs[cur][::-1]
            pts.append(P)
            k_ = 2 * cur + (1 - e)
            if k_ not in nb or ends[nb[k_]][0] in done:
                break
            o = nb[k_]; cur, e = ends[o][0], ends[o][1]
        out.append(np.concatenate(pts))
    return out


BLIND_X = 1.4                                     # beside me no camera sees past x 1.35-1.5 m from the rear axle
                                                  # (front wheels' blind spot; sim truth, 4 drives, 27 Nov)


def car_boxes(pts):
    """THIS frame's near cars from the near-vehicle points (car frame, x fwd from the rear axle, y left). v1's rule
    (a visible face completed into a 4.6 x 1.9 m car extending AWAY from me along my heading), plus CARS BESIDE ME
    (27 Nov, turns): their side face smears outward when projected flat (so a wide cluster is still one car), the
    box sits 0.95 m beyond the face NEAREST me, and when the visible part stops at the blind spot beside my front
    wheels the car is grown FORWARD into it, not backward. -> [(x, y, L)]"""
    if len(pts) < 4:
        return []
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
        ym = (y0 + y1) / 2
        if x1 - x0 > 7 and y1 - y0 <= 3.5:                         # a ROW of parked / queued cars: car-length boxes
            nc = max(2, int(round((x1 - x0) / 5.2)))
            yc = ym + np.sign(ym) * max(0.0, 1.9 - (y1 - y0)) / 2
            for xc in x0 + (np.arange(nc) + 0.5) * (x1 - x0) / nc:
                out.append((float(xc), float(yc), 4.6))
            continue
        beside = min(abs(y0), abs(y1)) > 1.2 and np.sign(y0) == np.sign(y1) and x1 > -8
        if x1 - x0 > 7 or (y1 - y0 > (5.0 if beside else 3.5)):
            continue
        L = max(4.6, x1 - x0)
        if beside:
            face = y0 if ym > 0 else y1                            # the side face nearest me
            yc = face + np.sign(ym) * 0.95
            if x1 - x0 < 4.6 and x1 > BLIND_X - 0.5:
                xc = x0 + L / 2                                    # runs on into the blind spot
            else:
                xc = (x0 + L / 2) if (x0 + x1) / 2 > WM.CENTRE else (x1 - L / 2)
        else:
            xc = (x0 + L / 2) if (x0 + x1) / 2 > WM.CENTRE else (x1 - L / 2)
            yc = ym + np.sign(ym) * max(0.0, 1.9 - (y1 - y0)) / 2
        out.append((float(xc), float(yc), float(L)))
    return out


TRK_2PT = os.environ.get("TRK_2PT", "1") != "0"


class Tracker2D:
    """MOVING CARS in the world: per track a constant-velocity Kalman filter (x, y, vx, vy). A sighting's error is
    long along my line of sight (range from one camera: v1's sigma(r)) and short across it (0.4 m)."""
    def __init__(self):
        self.tracks, self.nid = [], 0

    QA = float(os.environ.get("QA2", "6.0"))              # how hard a car may change velocity (m/s^2, any direction)
    MISS_SHOW = int(os.environ.get("MISS_SHOW", "2"))     # a track unseen for more map frames than this is not shown moving
    AGE_MIN = float(os.environ.get("AGE_MIN", "0.3"))     # s before a track may count as moving

    def step(self, t, boxes, me):
        q = self.QA ** 2
        for tr in self.tracks:
            dt = t - tr["t"]
            if dt > 0:
                F = np.eye(4); F[0, 2] = F[1, 3] = dt
                G = np.array([[dt * dt / 2, 0], [0, dt * dt / 2], [dt, 0], [0, dt]])
                tr["X"] = F @ tr["X"]; tr["P"] = F @ tr["P"] @ F.T + q * G @ G.T; tr["t"] = t

        def Rm(p):
            v = p - me; r = float(np.hypot(*v)) + 1e-6; u = v / r
            Q = np.array([[u[0], -u[1]], [u[1], u[0]]])
            return Q @ np.diag([WM.Tracker.sigma(r) ** 2, 0.4 ** 2]) @ Q.T
        pairs = []
        for i, tr in enumerate(self.tracks):
            for j, (x, y, L) in enumerate(boxes):
                S = tr["P"][:2, :2] + Rm(np.array([x, y]))
                r_ = np.array([x, y]) - tr["X"][:2]
                m2 = float(r_ @ np.linalg.solve(S, r_))
                if m2 < 9.0:
                    pairs.append((m2, i, j))
        ut, ub = set(), set()
        for m2, i, j in sorted(pairs):
            if i in ut or j in ub:
                continue
            tr, (x, y, L) = self.tracks[i], boxes[j]
            Hm = np.eye(2, 4)
            S = Hm @ tr["P"] @ Hm.T + Rm(np.array([x, y]))
            K = tr["P"] @ Hm.T @ np.linalg.inv(S)
            tr["X"] = tr["X"] + K @ (np.array([x, y]) - tr["X"][:2])
            tr["P"] = (np.eye(4) - K @ Hm) @ tr["P"]
            tr["L"] += 0.2 * (L - tr["L"]); tr["hits"] += 1; tr["miss"] = 0
            ut.add(i); ub.add(j)
        for i, tr in enumerate(self.tracks):
            if i not in ut:
                tr["miss"] += 1
        if TRK_2PT:                                               # TWO-POINT START (7 Dec: freeway cars at 15-30 m
            for j, (x, y, L) in enumerate(boxes):                 # tracked 54 %: a new car's speed starts at 0 +- 15
                if j in ub:                                       # m/s, a 28 m/s car falls out of the gate): an unmatched
                    continue                                      # box near a track born LAST frame and unmatched now
                best = None                                       # continues it, with the speed between the two
                for i, tr in enumerate(self.tracks):
                    if i in ut or tr["hits"] != 1 or tr["miss"] != 1:
                        continue
                    dt = t - tr["t0"]
                    if dt <= 0:
                        continue
                    d_ = math.hypot(x - tr["X"][0], y - tr["X"][1])
                    if d_ < 45.0 * dt + 2.0 and (best is None or d_ < best[0]):
                        best = (d_, i, dt)
                if best is not None:
                    _, i, dt = best
                    tr = self.tracks[i]
                    v = (np.array([x, y]) - tr["X"][:2]) / dt
                    R0 = Rm(np.array([x, y]))
                    P0 = np.zeros((4, 4)); P0[:2, :2] = R0; P0[2:, 2:] = 2 * R0 / dt ** 2
                    tr.update(X=np.array([x, y, v[0], v[1]]), P=P0, hits=2, miss=0, t=t)
                    ut.add(i); ub.add(j)
        for j, (x, y, L) in enumerate(boxes):
            if j not in ub:
                R0 = Rm(np.array([x, y]))
                P0 = np.zeros((4, 4)); P0[:2, :2] = R0; P0[2, 2] = P0[3, 3] = WM.V0_SD ** 2
                self.tracks.append(dict(id=self.nid, t=t, t0=t, X=np.array([x, y, 0.0, 0.0]), P=P0, L=L, hits=1, miss=0))
                self.nid += 1
        self.tracks = [tr for tr in self.tracks if tr["miss"] <= 6]
        out = []
        for tr in self.tracks:
            if tr["hits"] >= 3:
                v = tr["X"][2:]; sp = float(np.hypot(*v))
                sv = math.sqrt(max(float(v @ tr["P"][2:, 2:] @ v) / max(sp * sp, 1e-6), 0.0))   # speed's own error
                out.append(dict(id=tr["id"], x=float(tr["X"][0]), y=float(tr["X"][1]), vx=float(v[0]), vy=float(v[1]),
                                shown=bool(tr["miss"] <= self.MISS_SHOW),          # seen lately: a car is THERE (any speed)
                                L=tr["L"], hits=tr["hits"], miss=tr["miss"], t0=tr["t0"],
                                moving=bool(tr["hits"] >= 4 and t - tr["t0"] > self.AGE_MIN and tr["miss"] <= self.MISS_SHOW
                                            and sp > max(3.0, WM.MOV_K * sv))))
        return out


EDGE_TRACK = os.environ.get("EDGE_TRACK", "1") != "0"
ET_STEP = 0.25                                   # m between a tracked edge's points
ET_MATCH = float(os.environ.get("ET_MATCH", "0.6"))   # m: a fresh trace this close (sideways) re-confirms a tracked point
ET_AMIN = float(os.environ.get("ET_AMIN", "0.15"))    # slowest blend toward a fresh trace (an old, sure edge)
ET_CONFIRM = int(os.environ.get("ET_CONFIRM", "1"))                                  # sightings before a point is drawn
ET_STALE = 15                                    # map frames unconfirmed before a point is dropped
ET_NEWMIN = int(os.environ.get("ET_NEWMIN", "4"))   # fresh points (0.25 m) unclaimed before they start a new edge
ET_TRIM = 3                                      # points (0.75 m) cut off each end of a fresh trace
ST_TOL = float(os.environ.get("ST_TOL", "0.04"))   # m RMS: a stretch this close to a straight line IS straight
ST_MIN = int(os.environ.get("ST_MIN", "20"))        # points (5 m): shortest stretch that may be straightened
ST_BOW = 0.04                                    # m: a stretch that bows more than this (quadratic fit) is a curve
LANE_TRACK = os.environ.get("LANE_TRACK", "1") != "0"
LP_RATE = 0.3                                    # paint vote blend per sighting
LP_MIN = 2                                       # points (0.5 m): shortest drawn dash / gap
ET_SMOOTH = 7                                    # points (1.75 m) in the along-edge smoothing window


def _normals(P):
    t = np.gradient(P, axis=0)
    t /= np.hypot(t[:, 0], t[:, 1])[:, None] + 1e-9
    return np.stack([-t[:, 1], t[:, 0]], 1)


def _box(v, k):
    """moving average along a line, ends shrink the window (no pull toward zero)"""
    k = min(k, len(v) - (1 - len(v) % 2))                  # odd, and no longer than the line ('same' needs that)
    if len(v) < 3 or k < 3:
        return v
    w = np.ones(k)
    one = np.convolve(np.ones(len(v)), w, "same")
    return np.convolve(v, w, "same") / one


def straighten(S, tol=None, minpts=None):
    """STRAIGHT STAYS STRAIGHT (7 Dec, Vadim: a straight line must not weave). Greedy along the line: a stretch of
    5 m+ that sits within ST_TOL (RMS) of one straight line, and does not bow (quadratic fit < ST_BOW), is replaced by
    that line; curves keep their smoothed shape. Joins are blended over ~1 m so nothing kinks."""
    tol = ST_TOL if tol is None else tol
    minpts = ST_MIN if minpts is None else minpts
    n = len(S)
    if n < minpts:
        return S
    c0 = S.mean(0)
    X, Y = S[:, 0] - c0[0], S[:, 1] - c0[1]
    cs = [np.r_[0, np.cumsum(v)] for v in (X, Y, X * X, Y * Y, X * Y)]

    def rms(i, j):                                                  # RMS distance to the best line, points i..j-1, O(1)
        m = j - i
        sx, sy, sxx, syy, sxy = (c[j] - c[i] for c in cs)
        a, b, d = sxx / m - (sx / m) ** 2, sxy / m - sx * sy / m ** 2, syy / m - (sy / m) ** 2
        lam = 0.5 * (a + d) - math.sqrt(max(0.25 * (a - d) ** 2 + b * b, 0.0))
        return math.sqrt(max(lam, 0.0))

    def fit(i, j):
        Q = S[i:j]; c = Q.mean(0)
        _, _, vt = np.linalg.svd(Q - c, full_matrices=False)
        u = vt[0]; s = (Q - c) @ u; e = (Q - c) @ np.array([-u[1], u[0]])
        bow = np.polyfit(s, e, 2)[0] * (s.max() - s.min()) ** 2 / 4 if len(s) >= 3 else 0.0
        return c, u, s, abs(bow)

    L, w, i = S.copy(), np.zeros(n), 0
    while i <= n - minpts:
        j = i + minpts
        if rms(i, j) > tol:
            i += 3
            continue
        step = minpts                                               # gallop, then halve back (7 Dec: speed)
        while j + step <= n and rms(i, j + step) <= tol:
            j += step
            step *= 2
        while step > 1:
            step //= 2
            if j + step <= n and rms(i, j + step) <= tol:
                j += step
        c, u, s, bow = fit(i, j)
        while bow > ST_BOW and j - i > minpts:                      # a gentle curve: shorten until it is not one
            j -= 4
            c, u, s, bow = fit(i, j)
        if bow > ST_BOW:
            i += 2
            continue
        L[i:j] = c + s[:, None] * u
        w[i:j] = 1.0
        i = j
    if not w.any():
        return S
    k = 5
    wb = np.convolve(w, np.ones(k) / k, "same") * w                 # ramp in/out over the first/last points of a stretch
    return wb[:, None] * L + (1 - wb[:, None]) * S


class EdgeTracker:
    """TRACKED EDGES (7 Dec, Vadim: "track key edges through our memory buffer and smooth them as we go").
    edges(g) re-traces the road outline from scratch every frame, so the line shivers and zig-zags. Here every edge is
    a lasting polyline in the WORLD (a point every 0.25 m) with per point: sightings, last seen, kerb vote. Each frame:
      1 MATCH   each tracked point finds the fresh trace beside it (within ET_MATCH, measured across the edge only)
      2 NUDGE   it moves part of the way across (1 / sightings, never below ET_AMIN); the nudges are smoothed along the
                edge first, so the line bends as a whole and never kinks
      3 GROW    fresh trace nobody claimed extends a tracked edge from its end, or starts a new one
      4 FORGET  points unconfirmed for ET_STALE frames, or out of the memory window, go
      5 SMOOTH  each edge is re-spaced, and DRAWN smoothed along itself (the stored line is not, so curves keep shape)
    Drawn: points seen ET_CONFIRM+ times, in runs of 2 m+. Output shape = edges(g): [(N x 2 world, is_kerb)]."""
    def __init__(self, trim=ET_TRIM, vote=None):
        """trim: points cut off each end of a fresh trace; vote(P) -> (0/1 per point, valid per point) replaces the
        fresh trace's flag as the per-point vote 'k' (LANES: paint here or a gap, read from the memory grid)"""
        self.T, self.f, self.trim, self.vote, self.drawn = [], 0, trim, vote, []

    def _new(self, P, kerb):
        n = len(P)
        return dict(P=P.copy(), h=np.ones(n), last=np.full(n, self.f), k=np.full(n, 1.0 if kerb else 0.0))

    def step(self, fresh, centre, half=HALF):
        self.f += 1
        F = [(resample(np.asarray(P, float), ET_STEP), kb) for P, kb in fresh]
        tm = self.trim
        F = [(P[tm:len(P) - tm], kb) for P, kb in F if len(P) > 2 * tm + 2]  # a trace's ends hook round the
                                                                   # unseen frontier: never part of the edge
        if F:
            A = np.concatenate([P for P, _ in F])
            K = np.concatenate([np.full(len(P), 1.0 if kb else 0.0) for P, kb in F])
            used = np.zeros(len(A), bool)
            tree = cKDTree(A)
        for tr in self.T:                                          # 1 MATCH + 2 NUDGE
            if not F:
                break
            P, N = tr["P"], _normals(tr["P"])
            dd, ix = tree.query(P)
            off = np.einsum("ij,ij->i", A[ix] - P, N)
            m_ = dd < ET_MATCH
            if not m_.any():
                continue
            o = np.where(m_, off, 0.0)
            cov = _box(m_.astype(float), ET_SMOOTH)                # share of the window that was matched: tapers the
            o = _box(o, ET_SMOOTH) / np.maximum(cov, 1e-6) * cov   # nudge to 0 where matching stops (no kink)
            a = np.maximum(ET_AMIN, 1.0 / (tr["h"] + 1.0))
            P += (a * o)[:, None] * N
            tr["h"][m_] += 1
            tr["last"][m_] = self.f
            tr["k"][m_] += 0.2 * (K[ix[m_]] - tr["k"][m_])
            near = tree.query_ball_point(P[m_], ET_MATCH)          # the fresh points this edge accounts for
            for lst in near:
                used[lst] = True
        if F:                                                       # 3 GROW
            ofs = 0
            for P, kb in F:
                u = used[ofs:ofs + len(P)]
                ofs += len(P)
                for a0, b0 in WM.runs(~u, 1):
                    seg = P[a0:b0]
                    if not self._extend(seg, kb) and len(seg) >= ET_NEWMIN:
                        self.T.append(self._new(seg, kb))
        self._dedupe()
        self._join()
        keep = []                                                   # 4 FORGET + 5 SMOOTH
        for tr in self.T:
            ok = (self.f - tr["last"] <= ET_STALE) & (np.abs(tr["P"] - centre).max(1) < half - 1.0)
            gap = np.r_[np.hypot(*np.diff(tr["P"], axis=0).T) > 4 * ET_STEP, False]     # a jump splits the edge
            for a0, b0 in WM.runs(ok, 4):
                cut = np.r_[a0, a0 + 1 + np.flatnonzero(gap[a0:b0 - 1]), b0]
                for c0, c1 in zip(cut[:-1], cut[1:]):
                    if c1 - c0 >= 4:
                        keep.append(self._smooth({k: v[c0:c1].copy() for k, v in tr.items()}))
        self.T = keep
        if self.vote is not None:                                   # per point vote from the memory (lanes: paint / gap)
            for tr in self.T:
                v, ok = self.vote(tr["P"])
                tr["k"][ok] += LP_RATE * (v[ok] - tr["k"][ok])
        out, self.drawn = [], []
        for tr in self.T:
            for a0, b0 in WM.runs(tr["h"] >= ET_CONFIRM, 8):
                D = self._drawn(tr["P"][a0:b0])
                out.append((D, bool(tr["k"][a0:b0].mean() > 0.5)))
                self.drawn.append((D, tr["k"][a0:b0].copy()))
        return out

    def _extend(self, seg, kb, whole=None):
        """join fresh trace (or a whole track: whole=) onto the end of a tracked edge it continues (end within 1.5 m, within 45 deg)"""
        best = None                                                    # all tracks' ends at once (7 Dec: speed)
        T_ = [tr for tr in self.T if len(tr["P"]) >= 2]
        if not T_:
            return False
        js = min(4, len(seg) - 1)
        Ends, Inw = [], []
        for tr in T_:
            P = tr["P"]; j = min(4, len(P) - 1)
            Ends += [P[-1], P[0]]; Inw += [P[-1] - P[-1 - j], P[0] - P[j]]
        Ends, Inw = np.array(Ends), np.array(Inw)
        Inw /= np.hypot(Inw[:, 0], Inw[:, 1])[:, None] + 1e-9
        for fwd, s_, o_ in ((True, seg[0], seg[js] - seg[0]), (False, seg[-1], seg[-1 - js] - seg[-1])):
            o_ = o_ / (np.linalg.norm(o_) + 1e-9)
            d = np.hypot(*(Ends - s_).T)
            ok = (d < 1.5) & (Inw @ o_ > 0.7)
            if ok.any():
                k = int(np.flatnonzero(ok)[np.argmin(d[ok])])
                if best is None or d[k] < best[0]:
                    best = (float(d[k]), T_[k // 2], k % 2 == 0, fwd)
        if best is None:
            return False
        _, tr, at_tail, seg_fwd = best
        s = seg if seg_fwd else seg[::-1]
        if not at_tail:
            for k in tr:
                tr[k] = tr[k][::-1].copy()
        u = tr["P"][-1] - tr["P"][-min(5, len(tr["P"]))]
        keep = (s - tr["P"][-1]) @ u > 0                           # nothing that folds back behind the end
        n = int(keep.sum())
        if n == 0:
            return True
        if whole is None:
            h, last, k = np.ones(n), np.full(n, self.f), np.full(n, 1.0 if kb else 0.0)
        else:                                                      # a whole track joins: it keeps its own history
            o = (lambda v: v if seg_fwd else v[::-1])
            h, last, k = o(whole["h"])[keep], o(whole["last"])[keep], o(whole["k"])[keep]
        tr["P"] = np.vstack([tr["P"], s[keep]])
        tr["h"], tr["last"], tr["k"] = np.r_[tr["h"], h], np.r_[tr["last"], last], np.r_[tr["k"], k]
        return True

    def _join(self):
        """pieces of one edge become one track: an end within 1.5 m of another's end, pointing on into it"""
        changed = True
        while changed and len(self.T) > 1:
            changed = False
            for i in range(len(self.T)):
                a = self.T.pop(i)
                if len(a["P"]) >= 2 and self._extend(a["P"], a["k"].mean() > 0.5, a):
                    changed = True
                    break
                self.T.insert(i, a)

    def _dedupe(self):
        """one edge, one track: where two tracks lie on top of each other (within ET_MATCH), the better-seen one keeps it"""
        if len(self.T) < 2:
            return
        order = sorted(range(len(self.T)), key=lambda i: -self.T[i]["h"].mean() * len(self.T[i]["h"]))
        kept, pts = [], []
        for i in order:
            tr = self.T[i]
            if pts:
                dd, _ = cKDTree(np.concatenate(pts)).query(tr["P"])
                free = dd > ET_MATCH
                if not free.all():
                    for a0, b0 in WM.runs(free, 4):
                        kept.append({k: v[a0:b0].copy() for k, v in tr.items()})
                        pts.append(tr["P"][a0:b0])
                    continue
            kept.append(tr)
            pts.append(tr["P"])
        self.T = kept

    @staticmethod
    def _drawn(P):
        """the line as drawn: smoothed along itself (stored points stay unsmoothed, so curves never shrink frame by frame)"""
        if len(P) < 3:
            return P
        S = np.stack([_box(P[:, 0], ET_SMOOTH), _box(P[:, 1], ET_SMOOTH)], 1)
        S[0], S[-1] = P[0], P[-1]
        return straighten(S)

    def _smooth(self, tr):
        """re-space the stored points every ET_STEP (growth and nudges bunch them up)"""
        P = tr["P"]
        d = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]
        if d[-1] < ET_STEP:
            tr["P"] = P
            return tr
        q = np.arange(0, d[-1] + 1e-6, ET_STEP)
        tr["P"] = np.stack([np.interp(q, d, P[:, 0]), np.interp(q, d, P[:, 1])], 1)
        for k in ("h", "last", "k"):
            tr[k] = np.interp(q, d, tr[k].astype(float))
        tr["h"], tr["last"] = np.round(tr["h"]), np.round(tr["last"])
        return tr


def _fill_short(m, k):
    """close runs of the other value shorter than k (a 0.25 m flicker is neither a dash nor a gap)"""
    m = m.copy()
    for v in (True, False):
        for a0, b0 in WM.runs(m == v, 1):
            if b0 - a0 < k and a0 > 0 and b0 < len(m):
                m[a0:b0] = not v
    return m



# ------------------------------------------------------------------------------------------------------------------
# FAR AHEAD (7 Dec, Vadim: "at 100 km/h the map may not be forward looking enough" -> change the map first)
#   reach    = how far ahead the map looks, from my speed: REACH_S seconds, never under REACH_MIN, at most REACH_MAX
#   FAR GRID = the front camera's ground beyond the fine grid, in coarse 0.4 m cells (a 100 m look-ahead at 0.1 m would
#              be 30x the memory); its road outline feeds the SAME edge tracker, so far edges join the near ones
#   AHEAD    = lines carried on past what the camera resolves: from the SATNAV map (road file) placed by rough GPS and
#              SNAPPED to the camera's own near lines (GPS only says the shape ahead, the camera says where); when GPS
#              is lost, the near lines are extended on their own curvature (a guess, drawn fainter)
REACH_S = float(os.environ.get("REACH_S", "3.5"))
REACH_MIN, REACH_MAX = 40.0, float(os.environ.get("REACH_MAX", "110"))
FAR_RES = 0.4
FAR_X0 = 26.0                                     # far cells start here (m ahead of the rear axle); the fine grid ends ~32 m
FAR_SIDE = 16.0
FAR_HALF = 125.0                                  # far grid: a world-aligned square this far every way (0.4 m cells)
GPS_SIDE, GPS_ALONG, GPS_JIT = 2.0, 4.0, 0.15     # rough GPS (as the 30 Nov student test): drift sideways / along, jitter
SNAP_RIGID = os.environ.get("SNAP_RIGID", "1") != "0"
SNAP_DEAD = float(os.environ.get("SNAP_DEAD", "0.4"))   # deg: smaller satnav turns are noise, not heading error
SAT_DIRECT = os.environ.get("SAT_DIRECT", "1") != "0"
HOLD_S = 5.0                                      # s without a good camera snap before held satnav is given up
ODO_SIDE, ODO_ALONG, ODO_DEG = float(os.environ.get("ODO_SIDE", "0.01")), 0.005, float(os.environ.get("ODO_DEG", "0.2"))
GPS_LOSS = os.environ.get("GPS_LOSS", "")         # "a-b": seconds with no GPS (fallback shown); "all": never any


class FarProjector:
    """front camera only, ground cells FAR_X0..REACH_MAX ahead (car frame from the rear axle), 0.4 m"""
    def __init__(self, pr):
        R, c, f = pr.cam_Rc["front"]
        xs = np.arange(FAR_X0, REACH_MAX + CENTRE_M + 2, FAR_RES) + FAR_RES / 2
        ys = np.arange(FAR_SIDE, -FAR_SIDE, -FAR_RES) - FAR_RES / 2
        self.gx, self.gy = np.meshgrid(xs, ys, indexing="ij")
        P = np.stack([self.gx, self.gy, np.zeros_like(self.gx)], -1).reshape(-1, 3)
        q = (P - c) @ R
        z = np.maximum(q[:, 2], 1e-6)
        u, v = f * q[:, 0] / z + T.W / 2, f * q[:, 1] / z + T.H / 2
        self.ok = ((q[:, 2] > 0.3) & (u >= 0) & (u < T.W - 1) & (v >= 0) & (v < T.H - 1)).reshape(self.gx.shape)
        self.u, self.v = u.reshape(self.gx.shape).astype(np.float32), v.reshape(self.gx.shape).astype(np.float32)
        self.dist = np.hypot(self.gx - CENTRE_M, self.gy)
        self._m = {}

    def classes(self, cm, body):
        c = cm["front"].copy()
        bm = body["front"]
        if bm.shape != c.shape:
            bm = cv2.resize(bm.astype(np.uint8), (c.shape[1], c.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
        c[bm] = WM.UNKNOWN
        s = c.shape[1] / T.W
        if s not in self._m:
            self._m[s] = (self.u * s, self.v * s)
        w = cv2.remap(c, *self._m[s], cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=WM.UNKNOWN)
        w[~self.ok] = WM.UNKNOWN
        return w


class FarGrid:
    """coarse world-aligned rolling evidence grid (road, lane, kerb, veh, seen), whole-cell scrolling like WorldGrid"""
    def __init__(self, half=FAR_HALF, res=FAR_RES):
        self.res, self.half = res, half
        self.n = int(2 * half / res)
        self.acc = np.zeros((5, self.n, self.n), np.float32)
        self.cx = self.cy = None

    def recentre(self, x, y):
        cx, cy = round(x / self.res) * self.res, round(y / self.res) * self.res
        if self.cx is None:
            self.cx, self.cy = cx, cy
        js, is_ = int(round((cx - self.cx) / self.res)), int(round((cy - self.cy) / self.res))
        if js or is_:
            a = np.zeros_like(self.acc)
            n = self.n
            sj0, sj1 = max(0, js), min(n, n + js)
            si0, si1 = max(0, -is_), min(n, n - is_)
            if sj1 > sj0 and si1 > si0:
                a[:, si0 + is_:si1 + is_, sj0 - js:sj1 - js] = self.acc[:, si0:si1, sj0:sj1]
            self.acc = a
            self.cx, self.cy = cx, cy
        self.x0, self.y1 = self.cx - self.half, self.cy + self.half

    def idx(self, X, Y):
        j = ((X - self.x0) / self.res).astype(np.int64); i = ((self.y1 - Y) / self.res).astype(np.int64)
        ok = (j >= 0) & (j < self.n) & (i >= 0) & (i < self.n)
        return i * self.n + j, ok

    def add(self, fp, cls, pose, reach):
        x, y, th = pose
        c, s_ = math.cos(th), math.sin(th)
        keep = (cls != WM.UNKNOWN) & (fp.dist <= reach + 2.0)
        X = x + fp.gx[keep] * c - fp.gy[keep] * s_; Y = y + fp.gx[keep] * s_ + fp.gy[keep] * c
        flat, ok = self.idx(X, Y)
        cl, w = cls[keep][ok], (1.0 / (1.0 + (fp.dist[keep][ok] / 40.0) ** 2)).astype(np.float32)
        flat = flat[ok]
        nn = self.n * self.n
        for ch, code in enumerate((WM.ROAD, WM.LANE, WM.KERB, WM.VEH)):
            m = cl == code
            self.acc[ch].ravel()[:] += np.bincount(flat[m], w[m], nn)
        self.acc[4].ravel()[:] += np.bincount(flat, w, nn)

    def to_world(self, ij):
        return np.stack([self.x0 + (ij[:, 1] + 0.5) * self.res, self.y1 - (ij[:, 0] + 0.5) * self.res], 1)


def far_edges(fg, pose, near_to=28.0, reach=REACH_MAX):
    """the road outline in the FAR grid, only beyond near_to m from my car and within reach (the fine grid owns the
    near part): an edge only where the far side was seen and is not road -> [(N x 2 world, False)]"""
    seen = fg.acc[4] > 0.05
    pr = (fg.acc[0] + fg.acc[1] + fg.acc[3]) / np.maximum(fg.acc[4], 1e-6)
    pr = cv2.GaussianBlur(np.where(seen, pr, 0).astype(np.float32), (0, 0), 1.0) / np.maximum(
        cv2.GaussianBlur(seen.astype(np.float32), (0, 0), 1.0), 1e-3)
    road = ((pr > 0.5) & seen).astype(np.uint8)
    road = cv2.morphologyEx(road, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    other = cv2.dilate((seen & (road == 0)).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    x, y, th = pose
    cx, cy = x + CENTRE_M * math.cos(th), y + CENTRE_M * math.sin(th)
    cs, _ = cv2.findContours(road, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    out = []
    for c in cs:
        c = c[:, 0, ::-1]
        if len(c) < 10:
            continue
        P = fg.to_world(c.astype(np.float64))
        ax = (P[:, 0] - cx) * math.cos(th) + (P[:, 1] - cy) * math.sin(th)
        ok = other[c[:, 0], c[:, 1]] & (ax > near_to) & (ax < reach)
        k = np.ones(5) / 5
        Ps = np.stack([np.convolve(np.r_[P[-2:, a], P[:, a], P[:2, a]], k, "valid") for a in (0, 1)], 1)[:len(P)]
        for a0, b0 in WM.runs(ok, 8):                                      # >= 3 m of far boundary
            out.append((Ps[a0:b0], False))
    return out


class RoughGPS:
    """rough GPS as the 30 Nov test: a slow drift up to GPS_SIDE sideways and GPS_ALONG along my heading, plus jitter.
    STRESS switches (7 Dec, robustness): GPS_SCALE (x drift), GPS_BIAS="side,along" (constant, m), GPS_JUMP="a-b:m"
    (sideways jump for a..b s, multipath), GPS_HEAD (deg: slow heading error amplitude).
    err(t, heading) -> (dx, dy world, dtheta rad), or None while the signal is lost"""
    def __init__(self, seed=7):
        r = np.random.default_rng(seed)
        self.ph = r.uniform(0, 2 * math.pi, 4)
        self.r = r
        a, b = (GPS_LOSS.split("-") + [""])[:2] if GPS_LOSS and GPS_LOSS != "all" else ("", "")
        self.loss = (float(a), float(b)) if a else None
        self.scale = float(os.environ.get("GPS_SCALE", "1"))
        bs = os.environ.get("GPS_BIAS", "")
        self.bias = tuple(float(v) for v in bs.split(",")) if bs else (0.0, 0.0)
        js = os.environ.get("GPS_JUMP", "")
        self.jump = (tuple(float(v) for v in js.split(":")[0].split("-")), float(js.split(":")[1])) if js else None
        self.head = math.radians(float(os.environ.get("GPS_HEAD", "0")))

    def lost(self, t):
        return GPS_LOSS == "all" or (self.loss is not None and self.loss[0] <= t <= self.loss[1])

    def err(self, t, th):
        if self.lost(t):
            return None
        side = self.scale * GPS_SIDE * math.sin(2 * math.pi * t / 41.0 + self.ph[0]) + self.bias[0]
        along = self.scale * GPS_ALONG * math.sin(2 * math.pi * t / 57.0 + self.ph[1]) + self.bias[1]
        if self.jump and self.jump[0][0] <= t <= self.jump[0][1]:
            side += self.jump[1]
        j = self.r.normal(0, GPS_JIT, 2)
        c, s_ = math.cos(th), math.sin(th)
        dth = self.head * math.sin(2 * math.pi * t / 33.0 + self.ph[2])
        return np.array([along * c - side * s_ + j[0], along * s_ + side * c + j[1], dth])


class RealGPS:
    """REAL GPS (7 Dec, real clip): the car's recorded GPS fixes (gps_xy per map frame, local metres) against the
    dead-reckoned pose -> the same err(t, th) as RoughGPS (believed - true position; heading taken as right)"""
    def __init__(self, ts, gps_xy, pose):
        self.ts, self.g, self.p = ts, gps_xy, pose

    def lost(self, t):
        return GPS_LOSS == "all"

    def err(self, t, th):
        if self.lost(t):
            return None
        g = [np.interp(t, self.ts, self.g[:, k]) for k in (0, 1)]
        p = [np.interp(t, self.p[:, 0], self.p[:, k]) for k in (1, 2)]
        return np.array([g[0] - p[0], g[1] - p[1], 0.0])


def _place(A, gps_err, cx, cy):
    """satnav points as the GPS places them: the car believed at (true + error) with heading (true + dtheta), so in my
    frame every point is turned by -dtheta round me and shifted by -error"""
    dth = gps_err[2] if len(gps_err) > 2 else 0.0
    B = A - gps_err[:2] - [cx, cy]
    c, s_ = math.cos(-dth), math.sin(-dth)
    return np.stack([B[:, 0] * c - B[:, 1] * s_, B[:, 0] * s_ + B[:, 1] * c], 1) + [cx, cy]


def _snap(sat, ours, cx, cy, max_deg=4.0, ang0=0.0):
    """RIGID snap (7 Dec, robustness: a 1 deg GPS heading error put lines 1.7 m out at 100 m and the shift-only snap
    could not fix it): rotation round my car + shift that put the satnav points onto the camera's own lines.
    Works OUTWARD, because far out the lanes (3.5 m apart) all look alike: shift only from 3-25 m, then rotation +
    shift (Procrustes) from 3-45 m, then everything out to the reach with tight gates. -> (dtheta, shift) or None"""
    if len(sat) < 10 or len(ours) < 10:
        return None
    C0 = np.array([cx, cy])
    rs, ro = np.hypot(*(sat - C0).T), np.hypot(*(ours - C0).T)
    ang, sh = ang0, np.zeros(2)                                     # start from last frame's turn (it changes slowly)

    def apply(P, a, s):
        c, s_ = math.cos(a), math.sin(a)
        B = P - C0
        return np.stack([B[:, 0] * c - B[:, 1] * s_, B[:, 0] * s_ + B[:, 1] * c], 1) + C0 + s

    ok_any = False
    for r_max, gate, rigid in ((25, 6.0, False), (25, 3.5, False), (25, 1.5, False), (45, 1.5, True), (45, 1.0, True),
                               (45, 1.0, True), (1e9, 1.0, True), (1e9, 0.6, True), (1e9, 0.6, True)):
        S_, O_ = sat[rs < r_max], ours[ro < r_max]
        if len(S_) < 10 or len(O_) < 10:
            continue
        Q = apply(S_, ang, sh)
        d, ix = cKDTree(O_).query(Q)
        m = d < gate
        if m.sum() < 8:
            if not ok_any:
                return None
            continue
        ok_any = True
        A_, B_ = Q[m], O_[ix[m]]
        if rigid and SNAP_RIGID:
            ca, cb = A_.mean(0), B_.mean(0)
            H = (A_ - ca).T @ (B_ - cb)
            da = math.atan2(H[0, 1] - H[1, 0], H[0, 0] + H[1, 1])
            ang_new = float(np.clip(ang + da, -math.radians(max_deg), math.radians(max_deg)))
            da = ang_new - ang
            c, s_ = math.cos(da), math.sin(da)
            v = ca - sh - C0                                        # where the matched centroid lands after the turn
            ca_r = np.array([v[0] * c - v[1] * s_, v[0] * s_ + v[1] * c]) + C0 + sh
            ang, sh = ang_new, sh + (cb - ca_r)
        else:
            sh = sh + np.median(B_ - A_, axis=0)
    if not ok_any:
        return None
    # TRUST A TURN ONLY WHEN IT IS THERE (7 Dec A/B: a free rotation every frame cost 16 points at 60-80 m with no
    # heading error at all): ignore turns under SNAP_DEAD, ease 25 % toward the new one, then re-fit the shift alone
    raw = ang                                                       # this frame's estimate, for the caller's history
    ang = ang0                                                      # the turn APPLIED is decided by the caller from a
    for gate in (1.5, 1.0, 0.6):                                    # ~1 s history; refit the shift at that turn
        Q = apply(sat, ang, sh)
        d, ix = cKDTree(ours).query(Q)
        m = d < gate
        if m.sum() >= 8:
            sh = sh + np.median(ours[ix[m]] - Q[m], axis=0)
    return ang, sh, raw


def _apply_snap(P, snap, cx, cy):
    a, s = snap[0], snap[1]
    c, s_ = math.cos(a), math.sin(a)
    B = P - [cx, cy]
    return np.stack([B[:, 0] * c - B[:, 1] * s_, B[:, 0] * s_ + B[:, 1] * c], 1) + [cx, cy] + s


def _chain_points(P, u, gap=1.2):
    """unordered satnav points (0.5 m apart) -> polylines, each sorted along my heading u"""
    if len(P) < 4:
        return []
    tr = cKDTree(P)
    pairs = tr.query_pairs(gap, output_type="ndarray")
    par = np.arange(len(P))

    def find(x):
        while par[x] != x:
            par[x] = par[par[x]]; x = par[x]
        return x
    for a_, b_ in pairs:
        ra, rb = find(a_), find(b_)
        if ra != rb:
            par[ra] = rb
    roots = np.array([find(i) for i in range(len(P))])
    out = []
    for r in np.unique(roots):
        Q = P[roots == r]
        if len(Q) >= 8:
            out.append(Q[np.argsort(Q @ u)])
    return out


def _walk(start, u, pts, tree, reach_pt, cx, cy, th, reach, step=1.0):
    """follow aligned satnav points from a line's end: each step 0.5 m along, snapped to the nearest satnav point
    within 0.5 m; stops at the reach or after 1.5 m with nothing to follow -> polyline (may be just the start)"""
    out, p, miss = [start], start.copy(), 0
    c, s_ = math.cos(th), math.sin(th)
    for _ in range(int(2 * reach / step)):
        q = p + u * step
        d, i = tree.query(q)
        if d < 0.6:
            q, miss = 0.5 * (q + pts[i]), 0
        else:
            miss += 1
            if miss > 2:
                break
        if len(out) >= 3:
            v = q - out[-3]; v /= np.linalg.norm(v) + 1e-9
            u = 0.7 * u + 0.3 * v; u /= np.linalg.norm(u) + 1e-9
        p = q
        out.append(p.copy())
        if (p[0] - cx) * c + (p[1] - cy) * s_ > reach:
            break
    return np.array(out)


def _extrapolate(D, cx, cy, th, reach, step=0.5):
    """no GPS: carry a line on past its end on its own shape. Only lines with 20 m+ behind their end; direction from
    the last 15 m, bend from the last 40 m (quadratic), capped at a 1 km radius - a guess must not swing: at 80 m a
    wrong bend of 1/150 m is 21 m off, of 1/1000 m it is 3 m (7 Dec: the first cap drew 87 % of guesses > 1 m off)"""
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(D, axis=0).T))]
    if d[-1] < 20.0:
        return None
    Q15, Q40 = D[d >= d[-1] - 15.0], D[d >= d[-1] - 40.0]
    u = Q15[-1] - Q15[0]; u /= np.linalg.norm(u) + 1e-9
    nrm = np.array([-u[1], u[0]])
    s, e = (Q40 - Q40[-1]) @ u, (Q40 - Q40[-1]) @ nrm
    a2 = float(np.clip(np.polyfit(s, e, 2)[0], -1 / 2000.0, 1 / 2000.0)) if len(Q40) >= 8 else 0.0
    c, s_ = math.cos(th), math.sin(th)
    L = reach - ((D[-1][0] - cx) * c + (D[-1][1] - cy) * s_)
    if L < 2.0:
        return None
    ss = np.arange(0, L, step)
    return D[-1] + ss[:, None] * u + (a2 * ss ** 2)[:, None] * nrm


def ahead_lines(lanes, edges, sat, gps_err, pose, reach, ang0=0.0):
    """-> [(polyline world, kind 'lane'|'edge', source 'gps'|'guess')], snap shift used (or None)"""
    x, y, th = pose
    cx, cy = x + CENTRE_M * math.cos(th), y + CENTRE_M * math.sin(th)
    c, s_ = math.cos(th), math.sin(th)
    ahead = lambda P: (P[:, 0] - cx) * c + (P[:, 1] - cy) * s_
    out, shift = [], None
    groups = (("lane", [np.asarray(P) for P in lanes]), ("edge", [np.asarray(P) for P, _ in edges]))
    S = None
    if sat is not None and gps_err is not None:
        near = []                                                    # satnav as the GPS places it: off by my GPS error
        for kind, key in (("lane", "lines"), ("edge", "edge_paint")):
            A = sat[key].astype(float)
            r = np.hypot(A[:, 0] - cx, A[:, 1] - cy)
            near.append(_place(A[r < reach + 20], gps_err, cx, cy))
        Lc = np.concatenate(groups[0][1]) if groups[0][1] else np.zeros((0, 2))
        Ec = np.concatenate(groups[1][1]) if groups[1][1] else np.zeros((0, 2))
        ours = np.concatenate([Lc[(ahead(Lc) > 3) & (ahead(Lc) < 30)] if len(Lc) else Lc,   # camera lanes near, camera
                               Ec[(ahead(Ec) > 3) & (ahead(Ec) < reach)] if len(Ec) else Ec])   # edges out to the reach
        both = np.concatenate(near)                                  # (far edges give the leverage to see a turn)
        sn = both[(ahead(both) > 3) & (ahead(both) < reach)] if len(both) else both
        shift = _snap(sn, ours, cx, cy, ang0=ang0)
        if shift is not None:                                        # lanes may follow ANY painted satnav line: the
            paint_pts = _apply_snap(np.concatenate(near), shift, cx, cy)    # outer white lines are 'edges' in the road file
            S = {"lane": (paint_pts, cKDTree(paint_pts))}
            if len(near[1]):
                ep = _apply_snap(near[1], shift, cx, cy)
                S["edge"] = (ep, cKDTree(ep))
    for kind, Ls in groups:
        for D in Ls:
            if len(D) < 8:
                continue
            a_end = ahead(D[-1:])[0]
            a_beg = ahead(D[:1])[0]
            if max(a_end, a_beg) < 10 or max(a_end, a_beg) > reach - 2:
                continue
            if a_beg > a_end:                                           # walk from the end that points ahead
                D = D[::-1]
            u = D[-1] - D[-min(9, len(D))]; u /= np.linalg.norm(u) + 1e-9
            if u @ np.array([c, s_]) < 0.7:                             # only lines that run ahead of me
                continue
            ext = None
            if S is not None and kind in S:
                pts, tree = S[kind]
                W_ = _walk(D[-1].copy(), u, pts, tree, None, cx, cy, th, reach)
                if len(W_) >= 6:
                    ext = (W_, "gps")
            if ext is None and kind == "lane":                          # guess only lanes: the far camera finds edges
                E = _extrapolate(D, cx, cy, th, reach)
                if E is not None:
                    ext = (E, "guess")
            if ext is not None:
                out.append((straighten(ext[0], minpts=12), kind, ext[1]))
    if S is not None and SAT_DIRECT:                                 # satnav lanes the camera has no line for (worn
        drawn = [P for P, k_, _ in out if k_ == "lane"] + groups[0][1]   # paint, rain): drawn from the snapped satnav
        DT = cKDTree(np.concatenate(drawn)) if drawn else None
        pts = S["lane"][0]
        sd = -(pts[:, 0] - cx) * s_ + (pts[:, 1] - cy) * c
        m = (ahead(pts) > 3) & (ahead(pts) < reach) & (np.abs(sd) < 12)
        if DT is not None and m.any():
            m[m] = DT.query(pts[m])[0] > 1.2
        cam_lanes = sum(1 for P in groups[0][1] if len(P) >= 8)
        for Q in _chain_points(pts[m], np.array([c, s_])):
            # SATNAV OUT OF DATE (7 Dec, stress 'shift'): a satnav lane lying where the camera SEES lanes but none here,
            # within the camera's paint range, is contradicted -> not drawn. With no camera lanes at all (worn paint,
            # rain) the satnav is all there is, so it stays.
            if cam_lanes >= 2 and (ahead(Q) < 30).sum() >= 5:
                continue
            out.append((straighten(Q, minpts=12), "lane", "gps"))
    return out, shift


class W2Live:
    """the v2 map ONE FRAME AT A TIME (27 Nov: for live driving). body = per-camera masks of my own car in the
    class maps (None: the stored rig masks, runs\body_masks.npz). step(t, pose rear axle world, {cam: class map 320x240})
    -> state dict (as build() returns per frame)"""
    def __init__(self, body=None, satnav=None):
        """satnav: the town's road file (road_truth.load) = the SATNAV map; None = no satnav, the far part is a guess"""
        if body is None:
            bm = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs", "body_masks.npz"))
            body = {c: bm[c] for c in T.CAMS}
        self.body, self.g, self.pr, self.trk, self.ms = body, WorldGrid(), WM.Projector(), Tracker2D(), []
        self.ptrk = Tracker2D()                                   # PEDESTRIANS (7 Dec): own tracks, same filter
        self.et = EdgeTracker() if EDGE_TRACK else None
        self.lt = EdgeTracker(trim=0, vote=self._paint_vote) if LANE_TRACK else None
        self.fp, self.fg, self.sat, self.gps = FarProjector(self.pr), FarGrid(), satnav, RoughGPS()
        self.prev, self.v = None, 0.0
        self.sat_ok_t, self.lost_t, self.lost_d, self._tprev, self.ang = None, None, 0.0, 0.0, 0.0
        self.ang_hist = []

    def _paint_vote(self, P):
        """per tracked lane point: is there paint here (the memory grid's paint share, best of the 3 x 3 cells round
        it, above LANE_P) -> (vote, valid); a cell never seen gives no vote"""
        g = self.g
        j = np.round((P[:, 0] - g.s0) / WM.RES - 0.5).astype(int); i = np.round((g.d1 - P[:, 1]) / WM.RES - 0.5).astype(int)
        v, ok = np.zeros(len(P)), np.zeros(len(P), bool)
        pl, seen = self._pl                                         # computed once per frame (7 Dec: speed)
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                ii, jj = i + di, j + dj
                inn = (ii >= 0) & (ii < g.nd) & (jj >= 0) & (jj < g.ns)
                s_ = np.zeros(len(P), bool); s_[inn] = seen[ii[inn], jj[inn]]
                p_ = np.zeros(len(P)); p_[inn] = pl[ii[inn], jj[inn]]
                ok |= s_
                v = np.maximum(v, np.where(s_ & (p_ > LANE_P), 1.0, 0.0))
        return v, ok

    def step(self, t, ps, cms):
        import time as _t
        g, pr, trk, body = self.g, self.pr, self.trk, self.body
        t0_ = _t.perf_counter()
        c, s = math.cos(ps[2]), math.sin(ps[2])
        g.recentre(ps[0] + WM.CENTRE * c, ps[1] + WM.CENTRE * s)
        cls = pr.classes(cms, body)
        nv = pr.near_vehicle(cls)
        fb = WM.far_cars(pr, cms, body)
        cb = [b for b in car_boxes(nv) if not any(math.hypot(b[0] - q[0], b[1] - q[1]) < 3.0 for q in fb)]
        bx = [(ps[0] + x * c - y * s, ps[1] + x * s + y * c, L) for x, y, L in fb + cb]
        movers = trk.step(float(t), bx, ps[:2])
        pb = [(ps[0] + x * c - y * s, ps[1] + x * s + y * c, L) for x, y, L in WM.far_peds(pr, cms, body)]
        peds = self.ptrk.step(float(t), pb, ps[:2])
        if len(nv):                                                # a moving car leaves no smear in the static map
            keep = np.ones(len(nv), bool)
            for tr in movers:
                if tr["moving"]:
                    xs = (tr["x"] - ps[0]) * c + (tr["y"] - ps[1]) * s
                    ys = -(tr["x"] - ps[0]) * s + (tr["y"] - ps[1]) * c
                    keep &= ~((np.abs(nv[:, 0] - xs) < tr["L"] / 2 + 1.0) & (np.abs(nv[:, 1] - ys) < 1.6))
            nv = nv[keep]
        g.add(pr, cls, nv, ps)
        if self.prev is not None and t > self.prev[0]:             # my speed (m/s), eased: sets how far ahead to look
            v_ = math.hypot(ps[0] - self.prev[1][0], ps[1] - self.prev[1][1]) / (t - self.prev[0])
            self.v = v_ if self.v == 0 else 0.7 * self.v + 0.3 * v_
        self.prev = (float(t), np.array(ps[:2], float))
        reach = float(np.clip(REACH_S * self.v, REACH_MIN, REACH_MAX))
        self.fg.recentre(ps[0] + CENTRE_M * c, ps[1] + CENTRE_M * s)
        self.fg.add(self.fp, self.fp.classes(cms, body), ps, reach)
        ed, ln = edges(g), lanes(g)
        if reach > REACH_MIN:                                      # far road outline joins the near edges
            ed = ed + far_edges(self.fg, ps, reach=reach)
        if self.et is not None:                                    # tracked through memory, smoothed as we go
            ed = self.et.step(ed, np.array([g.c_s, g.c_d]), half=max(HALF, reach + 6.0))
        paint = None
        if self.lt is not None:                                    # lane LINES tracked like edges; paint/gap per point
            self._pl = (g.acc[1] / np.maximum(g.acc[4], 1e-6), g.acc[4] > SEEN_MIN)
            self.lt.step([(P, False) for P in ln], np.array([g.c_s, g.c_d]))
            ln, paint = [], []
            for D, k in self.lt.drawn:
                ln.append(D)                                        # the whole line, through its gaps (for steering)
                for a0, b0 in WM.runs(_fill_short(k > 0.5, LP_MIN), LP_MIN):
                    paint.append(D[a0:b0])                          # only where paint is (for the eye: dashes stay dashes)
        gerr = self.gps.err(float(t), ps[2]) if self.sat is not None else None
        gps = "none" if self.sat is None else ("lost" if gerr is None else "ok")
        if gps == "ok":
            self.lost_d, self.lost_t = 0.0, None
        elif gps == "lost" and self.sat_ok_t is not None:          # GPS LOST: keep the satnav by DEAD RECKONING from
            if self.lost_t is None:                                 # the last good snap; odometry drifts (~1 % of the
                self.lost_t, self.lost_d = float(t), 0.0            # distance sideways, 0.5 % along, 0.2 deg per 100 m),
            self.lost_d += self.v * (float(t) - self._tprev)        # and the camera snap keeps correcting it
            if float(t) - self.sat_ok_t <= HOLD_S:
                d_ = self.lost_d
                cth, sth = math.cos(ps[2]), math.sin(ps[2])
                side, along = ODO_SIDE * d_, ODO_ALONG * d_
                gerr = np.array([along * cth - side * sth, along * sth + side * cth, math.radians(ODO_DEG) * d_ / 100.0])
                gps = "held"
        ahead, snap = ahead_lines(ln, ed, self.sat, gerr, ps, reach, self.ang) if reach > REACH_MIN else ([], None)
        if snap is not None:                                       # TRUST A TURN ONLY WHEN IT PERSISTS (7 Dec A/B:
            self.sat_ok_t = float(t)                                # a turn trusted every frame cost 6-16 points with
            self.ang_hist = (self.ang_hist + [snap[2]])[-10:]       # no heading error): median of the last ~1 s of
            med = float(np.median(self.ang_hist))                   # estimates, dead band SNAP_DEAD, eased
            target = med if abs(med) > math.radians(SNAP_DEAD) else 0.0
            self.ang += 0.3 * (target - self.ang)
        self._tprev = float(t)
        rr = np.where(g.acc[4] > SEEN_MIN, g.prob(0) + g.prob(1) + g.prob(3), 0.0)
        rr = cv2.resize(rr, (g.ns // 2, g.nd // 2), interpolation=cv2.INTER_AREA)
        sr = cv2.resize((g.acc[4] > SEEN_MIN).astype(np.uint8), (g.ns // 2, g.nd // 2), interpolation=cv2.INTER_NEAREST) > 0
        ev = lambda ch: (np.clip(cv2.resize(np.where(g.acc[4] > SEEN_MIN, g.prob(ch), 0.0).astype(np.float32), (g.ns // 2, g.nd // 2),
                                            interpolation=cv2.INTER_AREA), 0, 1) * 255).astype(np.uint8)
        self.ms.append((_t.perf_counter() - t0_) * 1000)
        fg = self.fg                                                # far road surface (0.8 m, for the eye only)
        fr = np.where(fg.acc[4] > 0.05, (fg.acc[0] + fg.acc[1] + fg.acc[3]) / np.maximum(fg.acc[4], 1e-6), 0.0)
        fr = cv2.resize(fr.astype(np.float32), (fg.n // 2, fg.n // 2), interpolation=cv2.INTER_AREA)
        far_raster = ((np.clip(fr, 0, 1) * 255).astype(np.uint8), fg.x0, fg.y1, 2 * fg.res) if reach > REACH_MIN else None
        return dict(t=float(t), pose=ps, edges=ed, lanes=ln, lane_paint=paint, ahead=ahead, reach=reach, speed=self.v,
                    far_raster=far_raster,
                    gps=gps, gps_err=gerr, snap=snap, movers=movers, peds=peds, seen_raster=sr, evidence=(ev(2), ev(1)),
                    road_raster=((np.clip(rr, 0, 1) * 255).astype(np.uint8), g.s0, g.d1, 2 * WM.RES))


def build(cache, every=1, satnav=None):
    """-> dict(states=[per map frame: t, pose (rear axle, world), edges, lanes, movers, road_raster], pose_fn, grid)"""
    z = np.load(cache)
    ts, P = z["ts"], z["pose"].copy()
    P[:, 3] = np.unwrap(P[:, 3])
    cms = {c: z[c] for c in T.CAMS}
    bmp = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs", "body_masks.npz")
    if os.path.exists(bmp) and os.environ.get("BODY_FROM_DATA") != "1":
        # MY BODY = the rig's MEASURED masks (7 Dec, detection baseline: guessing it as 'vehicle in >= 60 % of frames'
        # masked out a LEAD CAR holding a steady gap ahead on the freeway - 2074 front pixels, the real front mask is 0)
        bm = np.load(bmp)
        body = {c: cv2.resize(bm[c].astype(np.uint8), (v.shape[2], v.shape[1]), interpolation=cv2.INTER_NEAREST) > 0
                for c, v in cms.items()}
    else:
        body = {c: cv2.dilate(((v == WM.VEH).mean(0) >= 0.6).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0 for c, v in cms.items()}
    pose = lambda t: np.array([np.interp(t, P[:, 0], P[:, k]) for k in (1, 2, 3)])
    live = W2Live(body, satnav)
    if "gps_xy" in z.files:                                       # a real drive: its own GPS places the satnav
        live.gps = RealGPS(ts, z["gps_xy"], P)
    out = []
    npw = os.environ.get("NO_PAINT", "")                         # STRESS: worn paint (no lane class) for a..b s
    npw = tuple(float(v) for v in npw.split("-")) if npw else None
    for i in range(0, len(ts), every):
        fr = {k: cms[k][i] for k in T.CAMS}
        if npw and npw[0] <= ts[i] <= npw[1]:
            fr = {k: np.where(v == WM.LANE, WM.ROAD, v).astype(v.dtype) for k, v in fr.items()}
        st = live.step(ts[i], pose(ts[i]), fr)
        out.append(st)
        if i % 60 == 0:
            print(f"  map2 t {ts[i]:5.1f} s: edges {len(st['edges'])} ({sum(k for _, k in st['edges'])} kerb)  lane marks "
                  f"{len(st['lanes'])}  movers {sum(m['moving'] for m in st['movers'])}", flush=True)
    print(f"  MAP2 COST per camera frame: median {np.median(live.ms):.0f} ms, 95% {np.percentile(live.ms, 95):.0f} ms; "
          f"grid {live.g.acc.nbytes / 1e6:.0f} MB", flush=True)
    return dict(states=out, pose_fn=pose, grid=live.g)
