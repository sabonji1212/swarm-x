"""
SWARM-X Air-Ground Micro-Drone Squadron, Quadruped Locomotion & Firefighting (bridge/air_ground_drones.py).

Powers:
  - #1 Autonomous Micro-Drones (2 UAVs: UAV-0, UAV-1):
      * Fly freely over walls, rubble, and through stairwells across Floors 1..N at 2x rover speed.
      * Downward thermal/LiDAR cone discovers survivors & hazards from above.
      * Realistic short flight battery: when battery < 25%, automatically flies to land on the
        nearest active Ground Rover's roof (mobile charging pad!) and fast-recharges to 100%.
  - #12 Quadruped Robot Dogs vs Heavy Tracked Rovers:
      * Scouts ("quadruped_dog"): agile, leap rubble, 1.8x faster stair climbing, light slab load.
      * Medics & Techs ("tracked_heavy"): heavy stretchers/cutters, 2.2x slab load.
      * Mappers ("wheeled_lidar"): long-range 48-ray mapping platform.
  - #10 Active Firefighting Foam:
      * Tech rovers carry suppression foam (0..100%) and automatically spray fire hazards within
        3.8m, visibly shrinking & extinguishing flames so Medics can pass safely.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple


LOCOMOTION_BY_CLASS: Dict[str, Dict[str, Any]] = {
    "scout": {
        "locomotion": "quadruped_dog",
        "label": "Quadruped Dog",
        "stair_speed_mult": 1.85,
        "rubble_clearance": True,
        "slab_weight": 0.85,
    },
    "mapper": {
        "locomotion": "wheeled_lidar",
        "label": "LiDAR Rover",
        "stair_speed_mult": 1.10,
        "rubble_clearance": False,
        "slab_weight": 1.10,
    },
    "medic": {
        "locomotion": "tracked_heavy",
        "label": "Tracked Medic",
        "stair_speed_mult": 0.90,
        "rubble_clearance": False,
        "slab_weight": 2.20,
    },
    "tech": {
        "locomotion": "tracked_heavy",
        "label": "Tracked Hazmat/Tech",
        "stair_speed_mult": 0.95,
        "rubble_clearance": False,
        "slab_weight": 2.20,
    },
}


def get_locomotion_profile(unit_class: str) -> Dict[str, Any]:
    return LOCOMOTION_BY_CLASS.get(str(unit_class or "scout").lower(), LOCOMOTION_BY_CLASS["scout"])


class MicroDroneSquadron:
    """2 autonomous aerial micro-drones cooperating with the ground rover swarm."""

    def __init__(self, count: int = 2) -> None:
        self.count = max(0, min(6, int(count)))
        self.enabled: bool = self.count > 0
        self.drones: List[Dict[str, Any]] = []

    def set_count(self, count: int, anchor_xy: Tuple[float, float], num_floors: int) -> int:
        self.count = max(0, min(6, int(count)))
        self.enabled = self.count > 0
        self.reset(anchor_xy, num_floors)
        return self.count

    def reset(self, anchor_xy: Tuple[float, float], num_floors: int) -> None:
        ax, ay = float(anchor_xy[0]), float(anchor_xy[1])
        self.drones = []
        for i in range(self.count):
            # Strict Blind Discovery + Single Entrance: ALL drones spawn at Floor 1 Command Bay
            # and must fly IN through the single open entrance doorway (never spawning on F2!)
            self.drones.append({
                "id": i,
                "name": f"UAV-{i}",
                "x": round(ax, 2),
                "y": round(ay + (0.35 if i % 2 == 0 else -0.35), 2),
                "yaw": 0.0,
                "floor": 1,
                "z_level": 1.38,
                "entered_building": False,
                "battery_pct": 100.0,
                "state": "entering_bay",  # entering_bay | scouting | rtb_pad | charging
                "docked_rover_id": None,
                "target": [round(ax, 2), round(ay, 2)],
                "angle_phase": i * (2.0 * math.pi / max(1, self.count)),
                "thermal_tags": 0,
            })

    def step(
        self,
        step_count: int,
        dt: float,
        arena_half: float,
        num_floors: int,
        ground_robots: List[Dict[str, Any]],
        survivors_all: List[Dict[str, Any]],
        hazards: List[Dict[str, Any]],
        max_discovered_floor: int = 1,
        wall_blocked_fn: Optional[Any] = None,
        stairs: Optional[List[Dict[str, Any]]] = None,
        entry_portal_xy: Optional[Tuple[float, float]] = None,
    ) -> List[Dict[str, Any]]:
        """Advance all micro-drones: enter ONLY via Floor 1 entrance doorway, respect walls, climb ONLY via open stairwells."""
        discoveries: List[Dict[str, Any]] = []
        if not self.enabled or not self.drones:
            return discoveries

        allowed_floors = max(1, min(int(num_floors), int(max_discovered_floor)))
        active_ground = [r for r in ground_robots if r.get("active", True)]
        max_r = max(3.5, arena_half * 0.78)
        disc_stairs = [s for s in (stairs or []) if s.get("discovered")]

        def _try_move_drone(fl_i: int, x0: float, y0: float, ang_rad: float, step_m: float) -> Tuple[float, float, float]:
            lim = arena_half - 0.55
            for off in (0.0, 0.55, -0.55, 1.15, -1.15, 1.85, -1.85, math.pi):
                a_try = ang_rad + off
                cx = max(-lim, min(lim, x0 + math.cos(a_try) * step_m))
                cy = max(-lim, min(lim, y0 + math.sin(a_try) * step_m))
                if wall_blocked_fn is None or not wall_blocked_fn(fl_i, x0, y0, cx, cy):
                    return round(cx, 2), round(cy, 2), round((a_try + math.pi) % (2.0 * math.pi) - math.pi, 3)
            return round(x0, 2), round(y0, 2), round((ang_rad + 1.4 + math.pi) % (2.0 * math.pi) - math.pi, 3)

        for d in self.drones:
            dx, dy = float(d["x"]), float(d["y"])
            bat = float(d["battery_pct"])
            st = str(d["state"])

            # 0) Single-Entrance Gate: if still in exterior Command Bay, fly cleanly IN through the open doorway!
            if not d.get("entered_building", False):
                ex, ey = entry_portal_xy if entry_portal_xy is not None else (-arena_half + 1.4, 0.0)
                d["floor"] = 1
                d["state"] = "entering_bay"
                d["target"] = [round(ex, 2), round(ey, 2)]
                dist_e = math.hypot(ex - dx, ey - dy)
                if dist_e <= 0.65:
                    d["x"], d["y"] = round(ex, 2), round(ey, 2)
                    d["entered_building"] = True
                    d["state"] = "scouting"
                else:
                    ang_e = math.atan2(ey - dy, ex - dx)
                    spd_e = min(3.0, max(1.8, arena_half * 0.14))
                    step_e = min(dist_e, spd_e * dt)
                    d["x"] = round(dx + math.cos(ang_e) * step_e, 2)
                    d["y"] = round(dy + math.sin(ang_e) * step_e, 2)
                    d["yaw"] = round(ang_e, 3)
                d["z_level"] = 1.38
                continue

            # 1) Charging on a ground rover's roof pad
            if st == "charging":
                pad_bot = next((r for r in active_ground if int(r["id"]) == d.get("docked_rover_id")), None)
                if pad_bot is None:
                    d["state"] = "scouting"
                    d["docked_rover_id"] = None
                else:
                    d["x"] = round(float(pad_bot["x"]), 2)
                    d["y"] = round(float(pad_bot["y"]), 2)
                    d["floor"] = int(pad_bot.get("floor", 1))
                    d["z_level"] = float(pad_bot.get("z_level", float(d["floor"]))) + 0.16
                    bat = min(100.0, bat + 3.2)
                    d["battery_pct"] = round(bat, 1)
                    if bat >= 98.0:
                        d["state"] = "scouting"
                        d["docked_rover_id"] = None
                        # Alternate only among DISCOVERED floors on takeoff (strict blind discovery!)
                        if allowed_floors >= 2:
                            d["floor"] = ((int(d["floor"]) % allowed_floors) + 1)
                        else:
                            d["floor"] = 1
                    continue

            # 2) Low battery -> return to nearest active ground rover roof pad
            if bat <= 24.0 and active_ground:
                d["state"] = "rtb_pad"
                nearest = min(active_ground, key=lambda r: math.hypot(float(r["x"]) - dx, float(r["y"]) - dy))
                tx, ty = float(nearest["x"]), float(nearest["y"])
                d["docked_rover_id"] = int(nearest["id"])
                d["target"] = [round(tx, 2), round(ty, 2)]
                t_z = float(nearest.get("z_level", float(nearest.get("floor", 1)))) + 0.25
                dist = math.hypot(tx - dx, ty - dy)
                if dist <= 0.65:
                    d["state"] = "charging"
                    d["floor"] = int(nearest.get("floor", 1))
                    d["z_level"] = t_z
                    continue
                spd = min(3.2, max(1.8, arena_half * 0.14))
                ang = math.atan2(ty - dy, tx - dx)
                nx, ny, nyaw = _try_move_drone(int(d["floor"]), dx, dy, ang, spd * dt)
                d["x"], d["y"], d["yaw"] = nx, ny, nyaw
                d["z_level"] = round(float(d["z_level"]) + (t_z - float(d["z_level"])) * 0.18, 3)
                d["battery_pct"] = round(max(4.0, bat - 0.35), 1)
                continue

            # 3) Fast aerial sweep respecting solid walls; only changes floors when inside a discovered stairwell!
            d["state"] = "scouting"
            cur_fl_d = int(d["floor"])
            if cur_fl_d > allowed_floors:
                cur_fl_d = allowed_floors
                d["floor"] = cur_fl_d

            # Check if near an open discovered stairwell shaft to ascend/descend cleanly
            if allowed_floors >= 2 and disc_stairs and (step_count + d["id"] * 37) % 70 == 0:
                for st_s in disc_stairs:
                    if int(st_s.get("from_floor", 0)) == cur_fl_d and int(st_s.get("to_floor", 0)) <= allowed_floors:
                        bx_s, by_s = float(st_s["bot_xy"][0]), float(st_s["bot_xy"][1])
                        if math.hypot(dx - bx_s, dy - by_s) <= 3.2:
                            d["floor"] = int(st_s["to_floor"])
                            d["x"], d["y"] = round(float(st_s["top_xy"][0]), 2), round(float(st_s["top_xy"][1]), 2)
                            break
                    elif int(st_s.get("to_floor", 0)) == cur_fl_d:
                        tx_s, ty_s = float(st_s["top_xy"][0]), float(st_s["top_xy"][1])
                        if math.hypot(dx - tx_s, dy - ty_s) <= 3.2:
                            d["floor"] = int(st_s["from_floor"])
                            d["x"], d["y"] = round(float(st_s["bot_xy"][0]), 2), round(float(st_s["bot_xy"][1]), 2)
                            break

            phase = float(d["angle_phase"]) + 0.045 * (1.0 if d["id"] % 2 == 0 else -1.12)
            d["angle_phase"] = phase
            tx = math.cos(phase) * max_r
            ty = math.sin(phase * 1.45 + d["id"]) * max_r * 0.85
            d["target"] = [round(tx, 2), round(ty, 2)]

            ang = math.atan2(ty - dy, tx - dx)
            spd = min(3.4, max(2.0, arena_half * 0.15))
            nx, ny, nyaw = _try_move_drone(int(d["floor"]), dx, dy, ang, spd * dt)
            d["x"], d["y"], d["yaw"] = nx, ny, nyaw
            target_z = float(d["floor"]) + 0.52
            d["z_level"] = round(float(d["z_level"]) + (target_z - float(d["z_level"])) * 0.14, 3)
            d["battery_pct"] = round(max(5.0, bat - 0.42), 1)

            # 4) Aerial downward thermal cone discovery (radius 4.6m)
            cur_fl = int(d["floor"])
            for sv in survivors_all:
                if sv.get("discovered"):
                    continue
                sv_fl = int(sv.get("floor", 1))
                if sv_fl != cur_fl:
                    continue
                if math.hypot(float(sv["x"]) - nx, float(sv["y"]) - ny) <= 4.6:
                    sv["discovered"] = True
                    if sv.get("status") in (None, "", "hidden"):
                        sv["status"] = "discovered"
                    sv["discovered_step"] = step_count
                    sv["discovered_by"] = d["name"]
                    d["thermal_tags"] = int(d.get("thermal_tags", 0)) + 1
                    discoveries.append({"kind": "survivor", "id": sv["id"], "by": d["name"], "floor": cur_fl})

            for hz in hazards:
                if hz.get("discovered") or hz.get("extinguished"):
                    continue
                if cur_fl == 1 and math.hypot(float(hz["x"]) - nx, float(hz["y"]) - ny) <= 5.0:
                    hz["discovered"] = True
                    discoveries.append({"kind": "hazard", "id": hz.get("id", "HAZ-1"), "by": d["name"], "floor": 1})

        return discoveries

    def snapshot(self) -> List[Dict[str, Any]]:
        return [dict(d) for d in self.drones] if self.enabled else []
