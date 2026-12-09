r"""ROAD TRUTH from CARLA's road files (no CARLA server): every road edge and painted lane line of a town, as points
every 0.5 m in the drive caches' world frame (x, -y of CARLA). Replaces the cross-section-at-my-car truth for turns,
which lost lanes across medians and inside junctions (27 Nov).
  edge_paint : the outer side of the driving / parking / bike lanes
  edge_kerb  : the same point pushed out across any shoulder strips (= edge_paint where there is no shoulder).
               Towns differ on whether a shoulder is road (Town05: rendered as footpath), so an edge counts as
               found when the map is near EITHER.
  lines      : boundaries between two road lanes that carry paint (solid or broken: drawn continuous).
Junction interiors are left out (no edges or lines there).
    rl_env\python.exe road_truth.py Town03 [Town07 ...]   -> runs\road_truth\<town>.npz"""
import os
import sys

import numpy as np

XODR = os.path.join(os.environ.get("CARLA_ROOT", r"C:\CARLA"), "CarlaUE4", "Content", "Carla", "Maps", "OpenDrive")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs", "road_truth")


def build(town):
    import carla
    m = carla.Map(town, open(os.path.join(XODR, town + ".xodr"), encoding="utf-8").read())
    LT = carla.LaneType
    ROADY = {LT.Driving, LT.Parking, LT.Biking, LT.Bidirectional}

    def side(wp, sign):                                   # sign +1 = the lane's right side
        r = wp.transform.get_right_vector(); l_ = wp.transform.location; h = sign * wp.lane_width / 2
        return (l_.x + r.x * h, -(l_.y + r.y * h))

    def nb(wp, sign):
        return wp.get_right_lane() if sign > 0 else wp.get_left_lane()

    ep, ek, ln, seen = [], [], [], set()
    for wp in m.generate_waypoints(0.5):
        if wp.lane_type not in ROADY or wp.is_junction:
            continue
        for sign in (1, -1):
            n = nb(wp, sign)
            p = side(wp, sign)
            key = (round(p[0] * 4), round(p[1] * 4))
            if key in seen:
                continue
            seen.add(key)
            if n is None or n.lane_type not in ROADY:     # the road's edge
                q, w = p, n
                for _ in range(4):                        # out across shoulder strips (same side, outward)
                    if w is None or w.lane_type != LT.Shoulder:
                        break
                    q = side(w, sign if w.lane_id * wp.lane_id > 0 else -sign)
                    w = nb(w, sign if w.lane_id * wp.lane_id > 0 else -sign)
                ep.append(p); ek.append(q)
            else:
                mk = wp.right_lane_marking if sign > 0 else wp.left_lane_marking
                if str(mk.type) not in ("NONE", "Other", "Grass", "Curb"):
                    ln.append(p)
    os.makedirs(OUT, exist_ok=True)
    out = os.path.join(OUT, town + ".npz")
    np.savez_compressed(out, edge_paint=np.array(ep, np.float32), edge_kerb=np.array(ek, np.float32), lines=np.array(ln, np.float32))
    print(f"{town}: {len(ep)} edge points, {len(ln)} lane-line points -> {out}", flush=True)


def load(town):
    p = os.path.join(OUT, town + ".npz")
    if not os.path.exists(p):
        build(town)
    return np.load(p)


if __name__ == "__main__":
    for t in sys.argv[1:] or ["Town03"]:
        build(t)
