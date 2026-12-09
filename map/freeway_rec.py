r"""FREEWAY TEST FOR THE WORLD MAP (26 Nov, Vadim): 100 km/h on a straight CARLA freeway, driving into the sunset.
Finds the longest straight stretch of a freeway lane (Town06 if installed, else Town04/05), drives it kinematically at 27.8 m/s (placed each frame,
ticked twice so every sensor shows the same moment), and records
  - the 4 Tesla-rig cameras' CARLA class pictures at 10 Hz (same cache format as the parking drives -> worldmap.build);
  - a cinematic CHASE camera at 30 fps, sun low ahead (warm grade, vignette) -> runs\video\freeway_chase.mp4.
No other traffic yet: the map has no 'moving car' layer, and cars in the outer lane would read as parked on the shoulder.
One CARLA job; CARLA shut down at the end.
IN-TOWN mode (26 Nov, Vadim: junctions matter in town): 40 km/h, daytime, the straightest street that crosses the most
junctions (straight through each one), Town05 grid if installed, else Town03 / Town10HD.
TRAFFIC (26 Nov, Vadim): a 4th argument N spawns N cars on autopilot near the route; lights on my street held green,
cross streets red (I am placed, not driven, so I cannot stop); every map frame also saves the true moving cars
around me (veh_truth: x ahead, y left, heading, length, speed - in my car's frame) to score a moving-car layer.
Run: C:\AI\FullSimDriving\rl_env\python.exe freeway_rec.py [name=freeway1] [seconds=22] [freeway|town] [traffic=0]
Out: runs\worldmap_sim\<name>.npz, runs\video\<name>_chase.mp4"""
import math
import os
import queue
import shutil
import subprocess
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))       # carla_server, config, seg_check
import carla                                                    # noqa: E402

import carla_server as srv                                      # noqa: E402
import config as C                                              # noqa: E402
import tesla_rig as T                                           # noqa: E402
from seg_check import C_LUT                                     # noqa: E402

OUT = os.environ.get("REC_OUT") or os.path.join(HERE, "runs", "worldmap_sim")
VID = os.path.join(HERE, "runs", "video")
FPS, MAP_EVERY, V = 30, 3, 100 / 3.6
FULL_FRONT = os.environ.get("FULL_FRONT") == "1"  # 7 Dec (detection baseline): the front camera at the REAL TeslaCam's
FW, FH = ((int(os.environ.get("FRONT_W", "1280")), int(os.environ.get("FRONT_W", "1280")) * 3 // 4) if FULL_FRONT
          else (T.W, T.H))                         # full resolution, 1280 x 960 (same lens / field of view), class + colour
STOP_AHEAD = float(os.environ.get("STOP_AHEAD", "0"))  # 8 Dec (braking test): a car STANDING in my lane this many m
                                                    # along my route (hazards on); 0 = none
BRAKE_T = float(os.environ.get("BRAKE_T", "0"))     # ... and I brake at 7 m/s^2 from this second (= when the MAP first saw
BRAKE_A = 7.0                                       # it, from a first pass without braking: film2.py FIRST_SEEN=1); 0 = never
PED_CLEAR = float(os.environ.get("PED_CLEAR", "0"))  # 8 Dec (video): walkers kept this many m off my route, same side (0 = off)
WALKERS = int(os.environ.get("WALKERS", "0"))     # PEDESTRIANS (7 Dec): N walkers on the pavements near my route, AI-walked
FAST = os.environ.get("FAST") == "1"              # DATASET mode (27 Nov, prediction test): 10 Hz, map cameras only, no
if FAST:                                          # films, no camera above, ONE tick per frame (the film mode ticks twice
    FPS, MAP_EVERY = 10, 1                        # per frame, so its traffic runs at double speed - kept for old drives)
W, H = 1920, 1080
OFF = 1.39
TD_H, TD_FOV, TD_PX = 80.0, 60.0, 1024             # the truth camera above my car: height (m), field of view, pixels


def dyaw(a, b):
    return abs((a - b + 180) % 360 - 180)


def straight_next(w, step, y_ref=None):
    """the next waypoint STRAIGHT ON: at a junction the branches start with the same heading, so judge each by where
    it points 8 m further on, against the street's heading y_ref"""
    nx = w.next(step)
    if not nx:
        return None
    y_ref = w.transform.rotation.yaw if y_ref is None else y_ref
    def k(c):
        f = c.next(8.0)
        return dyaw((f[0] if f else c).transform.rotation.yaw, y_ref)
    return min(nx, key=k)


def straight_run(m, wp, step=5.0, max_len=900.0, tol_deg=1.0):
    """how far a lane goes straight from wp (yaw within tol of the start), and how many junctions it crosses"""
    y0, n, w, nj, inj = wp.transform.rotation.yaw, 0.0, wp, 0, wp.is_junction
    while n < max_len:
        w = straight_next(w, step, y0)
        if w is None or dyaw(w.transform.rotation.yaw, y0) > tol_deg or w.lane_type != carla.LaneType.Driving:
            break
        nj += int(w.is_junction and not inj); inj = w.is_junction
        n += step
    return n, nj


LANE_CODE = {"Driving": 1, "Parking": 2, "Shoulder": 3, "Biking": 4, "Bidirectional": 5, "Sidewalk": 6, "Border": 7}


def turn_route(m, w0, plan, length, step=0.5):
    """HARD DRIVES (27 Nov): a lane-centre path that, at each junction, takes the next turn of the plan
    ('L' / 'R' / 'S'). -> (points x y z yaw, road ids, turns taken as a string)"""
    pts, roads, taken, w, k, inj = [], set(), "", w0, 0, False
    order, loops = [], 0
    while len(pts) * step < length:
        tf = w.transform
        pts.append((tf.location.x, tf.location.y, tf.location.z, tf.rotation.yaw)); roads.add(w.road_id)
        if not order or order[-1] != w.road_id:
            loops += int(w.road_id in order)                    # back on a road I already drove: a loop (roundabout)
            order.append(w.road_id)
        nx = w.next(step)
        if not nx:
            break
        if len(nx) > 1 and not inj:                              # a choice at a junction: judge each branch 25 m on
            def turn_of(c):
                f = c.next(25.0)
                d = ((f[0] if f else c).transform.rotation.yaw - tf.rotation.yaw + 180) % 360 - 180
                return "S" if abs(d) < 30 else ("R" if d > 0 else "L")   # CARLA yaw grows clockwise: right turn = +
            want = plan[k % len(plan)]
            fresh = [c for c in nx if (c.next(25.0) or [c])[0].road_id not in order]   # prefer roads not yet driven
            opts = {turn_of(c): c for c in (fresh or nx)}
            ch = want if want in opts else next(iter(opts))
            taken += ch; k += 1
            w = opts[ch]
        else:
            w = nx[0]
        inj = w.is_junction
    turn_route.loops = loops
    return np.array(pts), roads, taken


def nav_layout(m, tf, max_lanes=12):
    """THE GPS PROXY (Vadim, 26 Nov): what a satnav map would tell the car - the lane boundaries across the road at
    the car (metres to the LEFT, right-handed, from the car's centre line), the two outermost = road edges; whether
    I'm in a junction and how far ahead the next one is. A rough reference, not exact truth (a real satnav puts the
    car a few metres off). From CARLA's road map."""
    loc = tf.location
    H = -math.radians(tf.rotation.yaw)
    wp = m.get_waypoint(loc, project_to_road=True, lane_type=carla.LaneType.Driving)
    lanes, seen = [wp], {(wp.road_id, wp.lane_id)}
    road_types = (carla.LaneType.Driving, carla.LaneType.Parking, carla.LaneType.Shoulder, carla.LaneType.Biking,
                  carla.LaneType.Bidirectional)                 # all of it up to the kerb (town streets: parking lanes)
    walk = road_types + (carla.LaneType.Sidewalk, carla.LaneType.Border)
    flip = {"get_left_lane": "get_right_lane", "get_right_lane": "get_left_lane"}
    for first in ("get_left_lane", "get_right_lane"):
        w, step = wp, first
        for _ in range(max_lanes):
            nw = getattr(w, step)()
            if nw is None or nw.lane_type not in walk or (nw.road_id, nw.lane_id) in seen:
                break
            if nw.lane_id * w.lane_id < 0:                     # crossed the centre line: 'left' turns round (27 Nov fix:
                step = flip[step]                              # before, the far oncoming lanes were lost -> 3.4 m 'edge error')
            seen.add((nw.road_id, nw.lane_id)); lanes.append(nw); w = nw
            if nw.lane_type == carla.LaneType.Sidewalk:
                break
    offs, typed = [], []
    for w in lanes:
        dX, dY = w.transform.location.x - loc.x, -(w.transform.location.y - loc.y)
        yl = -dX * math.sin(H) + dY * math.cos(H)
        typed.append((yl - w.lane_width / 2, yl + w.lane_width / 2, LANE_CODE.get(str(w.lane_type), 9)))
        if w.lane_type in road_types:
            offs += [yl - w.lane_width / 2, yl + w.lane_width / 2]
    b = np.unique(np.round(np.array(offs), 2))
    nav_layout.typed = sorted(typed)                           # TRUTH MAP: every lane across the road with its type
    ahead, w = -1.0, wp
    for k in range(1, 31):                                     # next junction within 60 m along my lane
        nx = w.next(2.0)
        if not nx:
            break
        w = nx[0]
        if w.is_junction:
            ahead = 2.0 * k
            break
    return b, bool(wp.is_junction), ahead


def grade(img, vig):
    f = img.astype(np.float32) / 255.0
    f = np.clip((f - 0.5) * 1.1 + 0.5, 0, 1)
    g = f.mean(2, keepdims=True)
    f = np.clip(g + (f - g) * 1.2, 0, 1) * np.array([0.93, 1.0, 1.07], np.float32)
    return np.clip(f * vig * 255, 0, 255).astype(np.uint8)


def main(name="freeway1", secs=22.0, mode="freeway", traffic=0):
    town_mode = mode in ("town", "turns")
    turns = mode == "turns"
    V = (30 if turns else 40 if town_mode else 100) / 3.6
    C.CARLA_ARGS = ["-RenderOffScreen", "-quality-level=Epic"]
    C.TICK_TIMEOUT_S, C.TIMEOUT_S = 60.0, 60.0
    srv.kill()
    if not srv.start():
        raise SystemExit("CARLA did not start")
    os.makedirs(OUT, exist_ok=True); os.makedirs(VID, exist_ok=True)
    try:
        client = carla.Client(C.HOST, C.PORT)
        client.set_timeout(180.0)
        have = [m_.split("/")[-1] for m_ in client.get_available_maps()]
        town = os.environ.get("TOWN") if os.environ.get("TOWN") in have else None
        town = town or next((t for t in (("Town05", "Town03", "Town10HD") if town_mode else ("Town06", "Town04", "Town05")) if t in have), None)
        if town is None:
            raise SystemExit(f"no freeway map installed: {have}")
        print(f"  maps installed: {sorted(have)} -> {town}", flush=True)
        world = client.load_world(town)
        st = world.get_settings()
        st.synchronous_mode, st.fixed_delta_seconds = True, 1.0 / FPS
        world.apply_settings(st)
        m = world.get_map()
        if turns:                                               # a route with turns: the start that takes the most
            plan = os.environ.get("PLAN", "LRSLRRLS")
            need = V * (secs + 3.0)
            cands = [w for w in m.generate_waypoints(25.0) if w.lane_type == carla.LaneType.Driving and not w.is_junction]
            rng = np.random.default_rng(int(os.environ.get("SEED", "3")))
            best = None
            near = [float(v) for v in os.environ["NEAR"].split(",")] if os.environ.get("NEAR") else None
            if near:                                                    # 8 Dec (video): routes THROUGH a place (Town03
                cands = [w for w in cands if 30 < math.hypot(w.transform.location.x - near[0],   # roundabout): start
                                                             w.transform.location.y - near[1]) < 110]   # nearby
            for w in rng.choice(cands, size=min(300, len(cands)), replace=False):
                P_, r_, tk = turn_route(m, w, plan, need + 40)
                if turn_route.loops:                                    # no circling (27 Nov: Town03 roundabout loops)
                    continue
                sc = len(r_) * 100 + sum(1 for c_ in tk if c_ != "S") * 300 + len(P_) * 0.5     # many roads, then turns
                if near:
                    dn = np.hypot(P_[:, 0] - near[0], P_[:, 1] - near[1])
                    j_ = int(np.argmin(dn))
                    if dn[j_] > near[2] or not (0.2 < j_ / len(P_) < 0.7):     # must pass through it, mid-drive
                        continue
                if len(P_) * 0.5 >= need and (best is None or sc > best[0]):
                    best = (sc, P_, r_, tk, w)
            if best is None:
                raise SystemExit("no turns route found" + (" through NEAR" if os.environ.get("NEAR") else ""))
            _, P, my_roads, tk, best = best
            if os.environ.get("NEAR"):
                nx_, ny_, _ = (float(v) for v in os.environ["NEAR"].split(","))
                print(f"  passes {np.hypot(P[:, 0] - nx_, P[:, 1] - ny_).min():.1f} m from NEAR ({nx_:.0f}, {ny_:.0f})", flush=True)
            print(f"  turns route: {len(P) * 0.5:.0f} m, junction choices '{tk}' (plan {plan})", flush=True)
        else:
            # the longest straight: try many freeway-lane starts (lanes with 2+ neighbours going the same way)
            need = V * (secs + 3.0)
            cands = [w for w in m.generate_waypoints(25.0) if w.lane_type == carla.LaneType.Driving and not w.is_junction]
            rng = np.random.default_rng(3)
            best, best_len = None, 0.0
            best_sc, best_nj = -1.0, 0
            for w in rng.choice(cands, size=min(600 if town_mode else 400, len(cands)), replace=False):
                ln, nj = straight_run(m, w, max_len=need + 10, tol_deg=2.5 if town_mode else 1.0)
                if town_mode:                                       # most junctions crossed, then length
                    sc = nj * 1000 + min(ln, need)
                else:
                    same = sum(1 for nb in (w.get_left_lane(), w.get_right_lane())
                               if nb and nb.lane_type == carla.LaneType.Driving and nb.lane_id * w.lane_id > 0)
                    sc = ln if same >= 1 else -1
                if sc > best_sc:
                    best, best_len, best_nj, best_sc = w, ln, nj, sc
                if not town_mode and best_len >= need:
                    break
            print(f"  straight {'street' if town_mode else 'freeway lane'}: {best_len:.0f} m (need {need:.0f}), "
                  f"{best_nj} junctions, road {best.road_id} lane {best.lane_id}", flush=True)
            secs = min(secs, max(8.0, best_len / V - 3.5))              # as long as the straight allows
            # the path: waypoints every 0.5 m, smooth placement by distance
            pts, w, my_roads = [], best, set()
            for _ in range(int(min(best_len, need + 40) / 0.5)):
                tf = w.transform
                my_roads.add(w.road_id)
                pts.append((tf.location.x, tf.location.y, tf.location.z, tf.rotation.yaw))
                w = straight_next(w, 0.5, best.transform.rotation.yaw)
                if w is None:
                    break
            P = np.array(pts)
        yaw0 = float(P[0, 3])
        sun = carla.WeatherParameters.ClearSunset
        sun.sun_azimuth_angle, sun.sun_altitude_angle, sun.cloudiness = (yaw0 + 180) % 360, 6.0, 20.0
        sun.fog_density, sun.wetness = 3.0, 0.0
        if town_mode:                                           # daytime, sun high behind-left (clear streets)
            sun = carla.WeatherParameters.ClearNoon
            sun.sun_azimuth_angle, sun.sun_altitude_angle, sun.cloudiness, sun.wetness = (yaw0 + 140) % 360, 45.0, 15.0, 0.0
        world.set_weather(sun)
        bp = world.get_blueprint_library()
        eb = bp.find("vehicle.tesla.model3"); eb.set_attribute("color", "170,172,176")
        ego = world.spawn_actor(eb, carla.Transform(carla.Location(P[0, 0], P[0, 1], P[0, 2] + 40), carla.Rotation(yaw=yaw0)))
        ego.set_simulate_physics(False)
        actors, qs = [ego], {}
        dims = {cam: ((FW, FH) if cam == "front" else (T.W, T.H)) for cam in T.CAMS}
        for cam in T.CAMS:
            c = bp.find("sensor.camera.semantic_segmentation")
            c.set_attribute("image_size_x", str(dims[cam][0])); c.set_attribute("image_size_y", str(dims[cam][1]))
            c.set_attribute("fov", str(T.PINHOLE_FOV[cam]))
            s = world.spawn_actor(c, T.carla_transform(cam), attach_to=ego)
            q = queue.Queue(); s.listen(q.put); qs[cam] = q; actors.append(s)
        qi = None
        if FULL_FRONT:                                      # VISIBILITY TRUTH (7 Dec, detection scoring only): which
            ib = bp.find("sensor.camera.instance_segmentation")   # actor each front pixel belongs to (G + 256 B = id)
            ib.set_attribute("image_size_x", str(FW)); ib.set_attribute("image_size_y", str(FH))
            ib.set_attribute("fov", str(T.PINHOLE_FOV["front"]))
            isn = world.spawn_actor(ib, T.carla_transform("front"), attach_to=ego)
            qi = queue.Queue(); isn.listen(qi.put); actors.append(isn)
        qr = {}
        if os.environ.get("RGB") == "1":                    # LEARNED-SEGMENTATION TEST (27 Nov): the same 4 views in colour
            for cam in T.CAMS:                              # (same mount + lens), saved as JPEGs for the segmenter
                c = bp.find("sensor.camera.rgb")
                for k_, v_ in (("image_size_x", T.W), ("image_size_y", T.H), ("fov", T.PINHOLE_FOV[cam]), ("motion_blur_intensity", 0.0)):
                    c.set_attribute(k_, str(v_))
                s = world.spawn_actor(c, T.carla_transform(cam), attach_to=ego)
                q = queue.Queue(); s.listen(q.put); qr[cam] = q; actors.append(s)
                os.makedirs(os.path.join(OUT, f"{name}_rgb", cam), exist_ok=True)
        # TRUTH FROM ABOVE (27 Nov): a segmentation camera 80 m straight above my car (image top = my forward, right =
        # my right): the RENDERED road, kerb and paint around me, exact (no flat-ground projection, no occlusion)
        tdb = bp.find("sensor.camera.semantic_segmentation")
        qt = qc = qf = None
        if FAST:
            tdb = None
        if tdb is not None:
          tdb.set_attribute("image_size_x", str(TD_PX)); tdb.set_attribute("image_size_y", str(TD_PX)); tdb.set_attribute("fov", str(TD_FOV))
          td = world.spawn_actor(tdb, carla.Transform(carla.Location(z=TD_H), carla.Rotation(pitch=-90.0)), attach_to=ego)
          qt = queue.Queue(); td.listen(qt.put); actors.append(td)
        if not FAST:
            cb = bp.find("sensor.camera.rgb")
            for k, v in (("image_size_x", W), ("image_size_y", H), ("fov", 75), ("motion_blur_intensity", 0.0), ("bloom_intensity", 0.9)):
                cb.set_attribute(k, str(v))
            chase = world.spawn_actor(cb, carla.Transform(carla.Location(x=-9.5, z=3.6), carla.Rotation(pitch=-9.0)), attach_to=ego)
            qc = queue.Queue(); chase.listen(qc.put); actors.append(chase)
            # the REAL front camera picture (same mount + lens as the map's front camera), to show beside the map
            fb = bp.find("sensor.camera.rgb")
            for k, v in (("image_size_x", FW if FULL_FRONT else 960), ("image_size_y", FH if FULL_FRONT else 720),
                         ("fov", T.PINHOLE_FOV["front"]), ("motion_blur_intensity", 0.0)):
                fb.set_attribute(k, str(v))
            front = world.spawn_actor(fb, T.carla_transform("front"), attach_to=ego)
            qf = queue.Queue(); front.listen(qf.put); actors.append(front)
        ds = np.r_[0, np.cumsum(np.hypot(np.diff(P[:, 0]), np.diff(P[:, 1])))]
        others = []
        if traffic:
            tm = client.get_trafficmanager(8000)
            tm.set_synchronous_mode(True); tm.set_random_device_seed(5); tm.set_global_distance_to_leading_vehicle(2.5)
            for tl in world.get_actors().filter("traffic.traffic_light"):      # my street green, the rest red, frozen
                mine = any(wq.road_id in my_roads for wq in tl.get_affected_lane_waypoints())
                tl.set_state(carla.TrafficLightState.Green if mine else carla.TrafficLightState.Red); tl.freeze(True)
            # flowing traffic: every ~22 m along my route, in the OTHER driving lanes of my road (beside me, oncoming)
            sps, mine_ids = [], set()
            for k_ in range(0, len(P), 44):
                wq = m.get_waypoint(carla.Location(P[k_, 0], P[k_, 1], P[k_, 2]), lane_type=carla.LaneType.Driving)
                mine_ids.add((wq.road_id, wq.lane_id))
                for nb in (wq.get_left_lane(), wq.get_right_lane()):
                    if nb is not None and nb.lane_type == carla.LaneType.Driving and (nb.road_id, nb.lane_id) not in mine_ids:
                        sps.append(carla.Transform(nb.transform.location + carla.Location(z=0.5), nb.transform.rotation))
                        nb2 = nb.get_left_lane() if nb.lane_id * wq.lane_id < 0 else None      # the far oncoming lane too
                        if nb2 is not None and nb2.lane_type == carla.LaneType.Driving:
                            sps.append(carla.Transform(nb2.transform.location + carla.Location(z=0.5), nb2.transform.rotation))
            rng.shuffle(sps)
            vbs = [b_ for b_ in bp.filter("vehicle.*") if int(b_.get_attribute("number_of_wheels")) == 4
                   and not b_.id.endswith(("carlacola", "cybertruck", "t2", "t2_2021", "firetruck", "ambulance", "fusorosa"))]
            for sp in sps[:traffic]:
                a_ = world.try_spawn_actor(vbs[int(rng.integers(len(vbs)))], sp)
                if a_ is not None:
                    a_.set_autopilot(True, 8000); others.append(a_)
                    tm.auto_lane_change(a_, False)                      # stay out of my lane (I cannot brake)
                    tm.ignore_lights_percentage(a_, 100.0)              # my street flows (cross streets wait at red)
                    tm.vehicle_percentage_speed_difference(a_, float(rng.uniform(-10, 30)))
            actors += others
            for _ in range(20):                                   # let them pull away from their spawn points
                world.tick()
            print(f"  traffic: {len(others)} cars on autopilot near the route", flush=True)
        if STOP_AHEAD:                                            # BRAKING TEST: a car standing in my lane, hazards on
            s_ = 3.0 + STOP_AHEAD
            sx, sy, sz = (float(np.interp(s_, ds, P[:, j])) for j in range(3))
            syw = float(np.degrees(np.unwrap(np.radians(P[:, 3])))[min(len(P) - 1, int(np.searchsorted(ds, s_)))])
            sb = bp.find("vehicle.toyota.prius"); sb.set_attribute("color", "150,20,20")
            stopper = world.spawn_actor(sb, carla.Transform(carla.Location(sx, sy, sz + 0.05), carla.Rotation(yaw=syw)))
            stopper.set_simulate_physics(False)
            try:
                stopper.set_light_state(carla.VehicleLightState(carla.VehicleLightState.LeftBlinker | carla.VehicleLightState.RightBlinker))
            except Exception:
                pass
            others.append(stopper); actors.append(stopper)
            print(f"  standing car in my lane {STOP_AHEAD:.0f} m along the route; brake at {BRAKE_T:.1f} s" if BRAKE_T
                  else f"  standing car in my lane {STOP_AHEAD:.0f} m along the route; NO braking (first pass)", flush=True)
        walkers = []
        if WALKERS:                                               # pavements within 60 m of my route; some cross roads
            wrng = np.random.default_rng(int(os.environ.get("SEED", "3")) + 11)
            world.set_pedestrians_cross_factor(float(os.environ.get("CROSS", "0.3")))
            world.set_pedestrians_seed(int(os.environ.get("SEED", "3")))
            wbs = bp.filter("walker.pedestrian.*")
            route = P[::20, :2]
            locs, tries = [], 0
            while len(locs) < WALKERS * 3 and tries < WALKERS * 400:
                tries += 1
                l_ = world.get_random_location_from_navigation()
                if l_ is not None and np.hypot(route[:, 0] - l_.x, route[:, 1] - l_.y).min() < 60:
                    if PED_CLEAR and np.hypot(route[:, 0] - l_.x, route[:, 1] - l_.y).min() < PED_CLEAR:
                        continue                                  # not on / beside my road
                    locs.append(l_)
            wctl = bp.find("controller.ai.walker")
            for l_ in locs:
                if len(walkers) >= WALKERS:
                    break
                wb = wbs[int(wrng.integers(len(wbs)))]
                if wb.has_attribute("is_invincible"):
                    wb.set_attribute("is_invincible", "true")
                a_ = world.try_spawn_actor(wb, carla.Transform(l_ + carla.Location(z=1.0)))
                if a_ is not None:
                    walkers.append(a_)
            world.tick()
            ctls = []
            for a_ in walkers:
                c_ = world.spawn_actor(wctl, carla.Transform(), attach_to=a_)
                ctls.append(c_)
            world.tick()
            def side(x, y):                                       # which side of my route a point is on (+1 left, -1 right)
                j = int(np.argmin(np.hypot(route[:, 0] - x, route[:, 1] - y))); j = min(j, len(route) - 2)
                d_ = route[j + 1] - route[j]
                return np.sign(d_[0] * (y - route[j, 1]) - d_[1] * (x - route[j, 0]))

            def goal(a_):
                """PED_CLEAR (8 Dec, video: nobody near OUR car): a short walk on the SAME side of my road, staying clear
                of it, so nobody uses the crossings in front of me; else anywhere (they cross roads)"""
                if not PED_CLEAR:
                    return world.get_random_location_from_navigation()
                w = a_.get_location(); sd = side(w.x, w.y)
                for _ in range(200):
                    g = world.get_random_location_from_navigation()
                    if g is None or math.hypot(g.x - w.x, g.y - w.y) > 25:
                        continue
                    if np.hypot(route[:, 0] - g.x, route[:, 1] - g.y).min() >= PED_CLEAR and side(g.x, g.y) == sd:
                        return g
                return w
            for c_, a_ in zip(ctls, walkers):
                c_.start(); c_.go_to_location(goal(a_)); c_.set_max_speed(float(wrng.uniform(1.0, 2.0)))
            actors += ctls + walkers
            for _ in range(10):
                world.tick()
            print(f"  pedestrians: {len(walkers)} walkers near the route", flush=True)
        yy, xx = np.mgrid[0:H, 0:W]
        vig = (1 - 0.45 * (((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2) / 2).astype(np.float32)[..., None]
        vid = os.path.join(VID, f"{name}_chase.mp4")
        ff = ff2 = None
        if not FAST:
            ff = subprocess.Popen([shutil.which("ffmpeg"), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
                                   "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "17", "-pix_fmt", "yuv420p", vid], stdin=subprocess.PIPE)
            fvid = os.path.join(VID, f"{name}_front.mp4")
            fwh = f"{FW}x{FH}" if FULL_FRONT else "960x720"
            ff2 = subprocess.Popen([shutil.which("ffmpeg"), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", fwh,
                                    "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p", fvid], stdin=subprocess.PIPE)
        rec = dict(ts=[], pose=[], nav=[], lanes=[], td=[], junc=[], junc_ahead=[], veh=[], ped=[], veh_vis=[], ped_vis=[],
                   **{c: [] for c in T.CAMS})
        vis_n = {}
        n = int(secs * FPS)
        s, v_now = 3.0, V
        for k in range(n):
            if k:                                                    # start a little in, past the lane's first wobble
                if BRAKE_T and k / FPS > BRAKE_T:                    # braking: 7 m/s^2 down to a stop, then stand
                    v_new = max(0.0, v_now - BRAKE_A / FPS)
                    s += (v_now + v_new) / 2 / FPS; v_now = v_new
                else:
                    s += V / FPS
            x, y, z = (float(np.interp(s, ds, P[:, j])) for j in range(3))
            yw = float(np.degrees(np.unwrap(np.radians(P[:, 3])))[min(len(P) - 1, int(np.searchsorted(ds, s)))])
            ego.set_transform(carla.Transform(carla.Location(x, y, z + 0.05), carla.Rotation(yaw=yw)))
            if not FAST:
                world.tick()
            fid = world.tick()
            take_map = k % MAP_EVERY == 0
            for cam, q in qr.items():
                im = q.get(timeout=60)
                while im.frame < fid:
                    im = q.get(timeout=60)
                if take_map:
                    a = np.frombuffer(im.raw_data, np.uint8).reshape(T.H, T.W, 4)[:, :, :3]
                    cv2.imwrite(os.path.join(OUT, f"{name}_rgb", cam, f"{len(rec['ts']):04d}.jpg"), a, [cv2.IMWRITE_JPEG_QUALITY, 93])
            for cam, q in qs.items():
                im = q.get(timeout=60)
                while im.frame < fid:
                    im = q.get(timeout=60)
                if take_map:
                    a = np.frombuffer(im.raw_data, np.uint8).reshape(dims[cam][1], dims[cam][0], 4)
                    rec[cam].append(C_LUT[a[:, :, 2]].copy() if (cam == "front" and FULL_FRONT)   # 7 Dec: full-res front
                                    else cv2.resize(C_LUT[a[:, :, 2]], (T.W // 2, T.H // 2), interpolation=cv2.INTER_NEAREST))
            if qi is not None:
                im = qi.get(timeout=60)
                while im.frame < fid:
                    im = qi.get(timeout=60)
                if take_map:
                    a = np.frombuffer(im.raw_data, np.uint8).reshape(FH, FW, 4)
                    keep = np.isin(a[:, :, 2], (12, 13, 14, 15, 16, 17, 18, 19))          # people, riders, vehicles
                    ids = a[:, :, 1][keep].astype(np.int64) + 256 * a[:, :, 0][keep].astype(np.int64)
                    u_, c_ = np.unique(ids, return_counts=True)
                    vis_n = dict(zip(u_.tolist(), c_.tolist()))
            if qt is not None:
              im = qt.get(timeout=60)
              while im.frame < fid:
                im = qt.get(timeout=60)
            if qt is not None and take_map:
                a = np.frombuffer(im.raw_data, np.uint8).reshape(TD_PX, TD_PX, 4)
                rec["td"].append(cv2.resize(a[:, :, 2].copy(), (TD_PX // 2, TD_PX // 2), interpolation=cv2.INTER_NEAREST))   # RAW CARLA tags
            if FAST:
                pass
            else:
              im = qc.get(timeout=60)
              while im.frame < fid:
                im = qc.get(timeout=60)
              ff.stdin.write(np.ascontiguousarray(grade(np.frombuffer(im.raw_data, np.uint8).reshape(H, W, 4)[:, :, :3], vig)).tobytes())
            if not FAST:
              im = qf.get(timeout=60)
              while im.frame < fid:
                im = qf.get(timeout=60)
              fh_, fw_ = (FH, FW) if FULL_FRONT else (720, 960)
              ff2.stdin.write(np.ascontiguousarray(np.frombuffer(im.raw_data, np.uint8).reshape(fh_, fw_, 4)[:, :, :3]).tobytes())
            if take_map:
                tf = ego.get_transform()
                X, Y, Hd = tf.location.x, -tf.location.y, -math.radians(tf.rotation.yaw)
                rec["ts"].append(k / FPS)
                rec["pose"].append((k / FPS, X - OFF * math.cos(Hd), Y - OFF * math.sin(Hd), Hd))
                b, inj, ahead = nav_layout(m, tf)
                rec["nav"].append(np.r_[b, np.full(26 - len(b), np.nan)][:26]); rec["junc"].append(inj); rec["junc_ahead"].append(ahead)
                ty = np.full((16, 3), np.nan); ty[:min(16, len(nav_layout.typed))] = nav_layout.typed[:16]; rec["lanes"].append(ty)
                vt = np.full((80, 5), np.nan)                       # the true moving cars round me, in my car's frame
                vv = np.zeros(80)                                   # ... and how many front pixels of each are VISIBLE
                n_ = 0
                for a_ in others:
                    t_ = a_.get_transform(); dx, dy = t_.location.x - tf.location.x, -(t_.location.y - tf.location.y)
                    xa, ya = dx * math.cos(Hd) + dy * math.sin(Hd), -dx * math.sin(Hd) + dy * math.cos(Hd)
                    if -25 < xa < 140 and abs(ya) < 20 and n_ < 80:   # far cars too (26 Nov; 140 m since 7 Dec)
                        v_ = a_.get_velocity()
                        vt[n_] = (xa, ya, -math.radians(t_.rotation.yaw) - Hd, 2 * a_.bounding_box.extent.x, math.hypot(v_.x, v_.y))
                        vv[n_] = vis_n.get(a_.id & 0xFFFF, 0)
                        n_ += 1
                rec["veh"].append(vt); rec["veh_vis"].append(vv)
                pv = np.zeros(120)
                pt = np.full((120, 5), np.nan)                      # the true pedestrians: x ahead, y left (my car
                n_ = 0                                              # centre), speed, height, bbox half-width
                for a_ in walkers:
                    t_ = a_.get_transform(); dx, dy = t_.location.x - tf.location.x, -(t_.location.y - tf.location.y)
                    xa, ya = dx * math.cos(Hd) + dy * math.sin(Hd), -dx * math.sin(Hd) + dy * math.cos(Hd)
                    if -25 < xa < 140 and abs(ya) < 25 and n_ < 120:
                        v_ = a_.get_velocity(); e_ = a_.bounding_box.extent
                        pt[n_] = (xa, ya, math.hypot(v_.x, v_.y), 2 * e_.z, max(e_.x, e_.y))
                        pv[n_] = vis_n.get(a_.id & 0xFFFF, 0)
                        n_ += 1
                rec["ped"].append(pt); rec["ped_vis"].append(pv)
            if k % 150 == 0:
                print(f"  frame {k}/{n}", flush=True)
        if not FAST:
            ff.stdin.close(); ff.wait(); ff2.stdin.close(); ff2.wait()
        out = os.path.join(OUT, f"{name}.npz")
        np.savez_compressed(out, ts=np.array(rec["ts"]), pose=np.array(rec["pose"]), t0=0.0, t_rev=secs, t_parked=secs,
                            nav_bounds=np.array(rec["nav"]), nav_lanes=np.array(rec["lanes"]),
                            **({} if FAST else dict(topdown=np.array(rec["td"], np.uint8), td_raw=1)), td_mpp=2 * TD_H * math.tan(math.radians(TD_FOV / 2)) / (TD_PX // 2), nav_junction=np.array(rec["junc"]), nav_junction_ahead=np.array(rec["junc_ahead"]),
                            veh_truth=np.array(rec["veh"]), ped_truth=np.array(rec["ped"]) if WALKERS else np.zeros((0, 0, 5)),
                            veh_vis=np.array(rec["veh_vis"]), ped_vis=np.array(rec["ped_vis"]) if WALKERS else np.zeros((0, 0)),
                            **{c: np.array(rec[c], np.uint8) for c in T.CAMS})
        print(f"{mode} {name} ({town}): {secs:.0f} s at {V * 3.6:.0f} km/h, {len(rec['ts'])} map frames -> {out}; chase video {vid}", flush=True)
    finally:
        srv.kill()
        print("[carla] CARLA shut down (freeway drive finished)", flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0] if a else "freeway1", float(a[1]) if len(a) > 1 else 22.0, a[2] if len(a) > 2 else "freeway",
         int(a[3]) if len(a) > 3 else 0)
