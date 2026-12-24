"""
SWARM-X Rover Veteran Memory (#3), Dynamic Panic Crowd (#6) & Supply Logistics (#7).

- RoverMemoryManager (#3):
    Tracks per-rover career stats across missions (rescues, near_misses, flood_exposure,
    missions_completed), derives human-readable personality traits ("Veteran Medic",
    "Flood-Cautious", "Bold Scout", "Iron Tech"), and persists them in SQLite.
- PanicCrowdEngine (#6):
    Simulates 8-12 panicked civilians fleeing toward the Command Bay exit / stairwells,
    creating realistic corridor bottlenecks. Nearby rovers calm & guide civilians out!
- SupplyLogisticsManager (#7):
    Tracks O2 canisters, suppression foam, and stretcher kits per rover. When a front-line
    unit runs low, assigns a supply shuttle to ferry fresh kits from Command Bay.
"""

from __future__ import annotations

import math
import random
from typing import Any, Dict, List, Optional, Tuple


class RoverMemoryManager:
    """Persistent career stats & behavioral traits for each rover."""

    def __init__(self, num_robots: int = 10) -> None:
        self.num_robots = num_robots
        self.profiles: Dict[int, Dict[str, Any]] = {}
        self._init_defaults(num_robots)

    def _init_defaults(self, num_robots: int) -> None:
        for i in range(max(num_robots, 16)):
            self.profiles.setdefault(i, {
                "robot_id": i,
                "missions": 1,
                "rescues": 0,
                "near_misses": 0,
                "flood_hits": 0,
                "rubble_cleared": 0,
                "trait": "Rookie Unit",
                "flood_caution": 1.0,
                "medic_priority_bonus": 0.0,
            })

    def load_from_db(self, db: Any) -> None:
        if not hasattr(db, "list_rover_memory"):
            return
        try:
            for row in db.list_rover_memory():
                rid = int(row["robot_id"])
                self.profiles[rid] = dict(row)
                self._refresh_trait(rid)
        except Exception:
            pass

    def _refresh_trait(self, rid: int) -> None:
        p = self.profiles[rid]
        if p["rescues"] >= 2:
            p["trait"] = "Veteran Rescuer"
            p["medic_priority_bonus"] = 18.0
        elif p["flood_hits"] >= 3:
            p["trait"] = "Flood-Cautious"
            p["flood_caution"] = 1.45
        elif p["rubble_cleared"] >= 1:
            p["trait"] = "Iron Breacher"
        elif p["near_misses"] >= 4:
            p["trait"] = "Cautious Navigator"
        elif p["missions"] >= 3:
            p["trait"] = "Field Veteran"
        else:
            p["trait"] = "Active Squad"

    def record_event(self, rid: int, kind: str, db: Optional[Any] = None) -> None:
        if rid not in self.profiles:
            self._init_defaults(rid + 1)
        p = self.profiles[rid]
        if kind == "rescue":
            p["rescues"] += 1
        elif kind == "near_miss":
            p["near_misses"] += 1
        elif kind == "flood":
            p["flood_hits"] += 1
        elif kind == "rubble":
            p["rubble_cleared"] += 1
        elif kind == "mission":
            p["missions"] += 1
        self._refresh_trait(rid)
        if db is not None and hasattr(db, "upsert_rover_memory"):
            try:
                db.upsert_rover_memory(p)
            except Exception:
                pass

    def get(self, rid: int) -> Dict[str, Any]:
        if rid not in self.profiles:
            self._init_defaults(rid + 1)
        return dict(self.profiles[rid])


class PanicCrowdEngine:
    """Dynamic civilian crowd fleeing toward exits; rovers calm & guide them past choke points."""

    def __init__(self, count: int = 10) -> None:
        self.count = count
        self.enabled: bool = True
        self.civilians: List[Dict[str, Any]] = []
        self.evacuated_count: int = 0
        self._rng = random.Random(707)

    def reset(self, arena_half: float, anchor_xy: Tuple[float, float]) -> None:
        self.civilians = []
        self.evacuated_count = 0
        span = max(3.5, arena_half * 0.62)
        for i in range(self.count):
            cx = round(self._rng.uniform(-span, span), 2)
            cy = round(self._rng.uniform(-span, span), 2)
            # Keep civilians away from immediate exit so they actually evacuate across the map
            if math.hypot(cx - anchor_xy[0], cy - anchor_xy[1]) < 4.5:
                cx = -cx if abs(cx) > 2.0 else span * 0.65
            self.civilians.append({
                "id": f"CIV-{i + 1}",
                "x": round(cx, 2),
                "y": round(cy, 2),
                "floor": 1,
                "panic": round(self._rng.uniform(0.55, 0.95), 2),
                "guided_by": None,
                "evacuated": False,
                "discovered": False,
            })

    def step(
        self,
        dt: float,
        arena_half: float,
        anchor_xy: Tuple[float, float],
        robots: List[Dict[str, Any]],
        hazards: List[Dict[str, Any]],
        wall_blocked_fn: Optional[Any] = None,
    ) -> int:
        """Advance civilian panic & rover-guided evacuation. Returns newly evacuated count."""
        if not self.enabled:
            return 0
        newly_evac = 0
        ax, ay = float(anchor_xy[0]), float(anchor_xy[1])
        lim = arena_half - 0.55

        for c in self.civilians:
            if c["evacuated"]:
                continue
            cx, cy = float(c["x"]), float(c["y"])

            # Check if any active rover discovers & calms/guides this civilian
            guide_bot = None
            best_d = 4.6
            for r in robots:
                if not r.get("active", True) or int(r.get("floor", 1)) != 1:
                    continue
                d = math.hypot(float(r["x"]) - cx, float(r["y"]) - cy)
                if d < best_d:
                    best_d = d
                    guide_bot = r
                    c["discovered"] = True

            if guide_bot is not None:
                c["guided_by"] = int(guide_bot["id"])
                c["panic"] = round(max(0.15, float(c["panic"]) - 0.04), 2)
            else:
                c["guided_by"] = None
                c["panic"] = round(min(0.98, float(c["panic"]) + 0.004), 2)

            # Move toward exit (calm guided civilians walk straight & fast; panicked ones jitter & bottleneck)
            dx, dy = ax - cx, ay - cy
            dist_exit = math.hypot(dx, dy)
            if dist_exit <= 2.1:
                c["evacuated"] = True
                c["guided_by"] = None
                self.evacuated_count += 1
                newly_evac += 1
                continue

            ux, uy = dx / max(1e-4, dist_exit), dy / max(1e-4, dist_exit)
            # Repel away from active fire/hazards
            for hz in hazards:
                if not hz.get("extinguished"):
                    hx, hy = float(hz["x"]), float(hz["y"])
                    dh = math.hypot(cx - hx, cy - hy)
                    if 1e-3 < dh < float(hz.get("radius_m", 1.2)) + 2.5:
                        ux += ((cx - hx) / dh) * 1.4
                        uy += ((cy - hy) / dh) * 1.4

            # Panicked civilians jitter & slow each other down in crowds
            if c["guided_by"] is None:
                ux += self._rng.uniform(-0.45, 0.45) * float(c["panic"])
                uy += self._rng.uniform(-0.45, 0.45) * float(c["panic"])
                spd = 0.55
            else:
                spd = 1.25  # Guided by rover light/audio cues!

            norm = max(1e-4, math.hypot(ux, uy))
            nx = max(-lim, min(lim, cx + (ux / norm) * spd * dt))
            ny = max(-lim, min(lim, cy + (uy / norm) * spd * dt))
            if wall_blocked_fn is None or not wall_blocked_fn(cx, cy, nx, ny):
                c["x"] = round(nx, 2)
                c["y"] = round(ny, 2)
            elif not wall_blocked_fn(cx, cy, nx, cy):
                c["x"] = round(nx, 2)
            elif not wall_blocked_fn(cx, cy, cx, ny):
                c["y"] = round(ny, 2)

        return newly_evac

    def snapshot(self, blind: bool = True) -> Dict[str, Any]:
        vis = [dict(c) for c in self.civilians if (not c["evacuated"]) and (not blind or c["discovered"])]
        known_total = (len(vis) + self.evacuated_count) if blind else len(self.civilians)
        return {
            "enabled": self.enabled,
            "total": known_total,
            "evacuated": self.evacuated_count,
            "active_visible": len(vis),
            "civilians": vis,
        }


class SupplyLogisticsManager:
    """Tracks real O2 canisters, stretchers & Command Bay resupply shuttles (#7)."""

    def __init__(self, num_robots: int = 10) -> None:
        self.num_robots = num_robots
        self.o2_canisters: List[int] = [2 for _ in range(num_robots)]
        self.stretchers: List[int] = [1 for _ in range(num_robots)]
        self.resupplies_delivered: int = 0
        self.shuttle_robot_id: Optional[int] = None

    def reset(self, num_robots: int, unit_classes: List[str]) -> None:
        self.num_robots = num_robots
        self.o2_canisters = [3 if (i < len(unit_classes) and unit_classes[i] in ("scout", "medic")) else 1 for i in range(num_robots)]
        self.stretchers = [2 if (i < len(unit_classes) and unit_classes[i] == "medic") else 0 for i in range(num_robots)]
        self.resupplies_delivered = 0
        self.shuttle_robot_id = None

    def consume_o2(self, rid: int) -> bool:
        if 0 <= rid < len(self.o2_canisters) and self.o2_canisters[rid] > 0:
            self.o2_canisters[rid] -= 1
            return True
        return False

    def step(self, robots: List[Dict[str, Any]], anchor_xy: Tuple[float, float], foam_arr: Any) -> Optional[str]:
        """Auto-restock any rover near Command Bay and transfer supplies when a Tech/Mapper passes a low-supply ally."""
        ax, ay = float(anchor_xy[0]), float(anchor_xy[1])
        note = None
        for r in robots:
            rid = int(r["id"])
            if not r.get("active", True) or rid >= len(self.o2_canisters):
                continue
            d_bay = math.hypot(float(r["x"]) - ax, float(r["y"]) - ay)
            if d_bay <= 2.8 and int(r.get("floor", 1)) == 1:
                if self.o2_canisters[rid] < 2 or (rid < len(foam_arr) and float(foam_arr[rid]) < 60.0):
                    self.o2_canisters[rid] = 3
                    if rid < len(foam_arr):
                        foam_arr[rid] = 100.0
                    self.resupplies_delivered += 1
                    note = f"LOGISTICS: R{rid} restocked O2 & Foam at Command Bay!"

        # Peer-to-peer field resupply if a well-stocked unit passes a depleted teammate
        for a in robots:
            ra = int(a["id"])
            if not a.get("active", True) or ra >= len(self.o2_canisters) or self.o2_canisters[ra] < 2:
                continue
            for b in robots:
                rb = int(b["id"])
                if rb == ra or not b.get("active", True) or rb >= len(self.o2_canisters):
                    continue
                if self.o2_canisters[rb] == 0 and int(a.get("floor", 1)) == int(b.get("floor", 1)):
                    if math.hypot(float(a["x"]) - float(b["x"]), float(a["y"]) - float(b["y"])) <= 2.4:
                        self.o2_canisters[ra] -= 1
                        self.o2_canisters[rb] += 1
                        self.resupplies_delivered += 1
                        note = f"FIELD RESUPPLY: R{ra} transferred O2 canister to R{rb}!"
        return note

    def snapshot(self) -> Dict[str, Any]:
        return {
            "total_o2_remaining": int(sum(self.o2_canisters)),
            "resupplies_delivered": int(self.resupplies_delivered),
            "shuttle_robot_id": self.shuttle_robot_id,
        }
