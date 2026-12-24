"""
SWARM-X Living Disaster Physics Engine (bridge/disaster_engine.py).

Powers:
  - #16 Iconic Real-World Disaster Modes:
      * earthquake_tower      (timed aftershocks, weak upper slabs, pinned victims)
      * hospital_blackout_fire (spreading fire/smoke, power blackout thermal-only phases, O2-critical victims)
      * flooded_subway        (rising water on Floor 1 that slows/shorts ground rovers, forces upward evacuation)
      * hazmat_wind_leak      (wind-driven invisible chemical plume detected by Scout sniffers)
  - #6 Live AI Disaster Director:
      * Autonomous or manual Aftershock, Power Blackout, and Radio Jamming Zone events
  - #13 Weak Floor Slabs & Weight-Limit Collapse Physics:
      * Upper-floor damaged slabs accumulate stress when heavy tracked rovers crowd them;
        at 100% stress the slab collapses and drops rovers down to the floor below.
"""

from __future__ import annotations

import math
import random
from typing import Any, Dict, List, Optional, Tuple

DISASTER_MODES: Dict[str, Dict[str, Any]] = {
    "earthquake_tower": {
        "id": "earthquake_tower",
        "label": "Earthquake Aftershock Tower",
        "short": "Earthquake",
        "description": "Weak upper-floor slabs, pinned rubble victims, and periodic structural aftershocks.",
        "wind_xy": [0.0, 0.0],
        "flood_enabled": False,
        "blackout_auto": False,
        "aftershock_interval": 110,
    },
    "hospital_blackout_fire": {
        "id": "hospital_blackout_fire",
        "label": "Blackout Hospital Fire",
        "short": "Blackout Fire",
        "description": "Power failure forces Thermal-IR navigation while smoke & fire threaten ICU victims.",
        "wind_xy": [0.08, 0.04],
        "flood_enabled": False,
        "blackout_auto": True,
        "aftershock_interval": 0,
    },
    "flooded_subway": {
        "id": "flooded_subway",
        "label": "Flooded Subway Concourse",
        "short": "Flooded Subway",
        "description": "Rising floodwater on Floor 1 slows & shorts ground rovers — evacuate upward to Floor 2!",
        "wind_xy": [0.0, 0.0],
        "flood_enabled": True,
        "blackout_auto": False,
        "aftershock_interval": 0,
    },
    "hazmat_wind_leak": {
        "id": "hazmat_wind_leak",
        "label": "Wind-Driven Chemical Leak",
        "short": "Hazmat Wind",
        "description": "Ventilation wind pushes an invisible toxic plume down corridors — Scouts map it with sniffers.",
        "wind_xy": [0.22, -0.10],
        "flood_enabled": False,
        "blackout_auto": False,
        "aftershock_interval": 0,
    },
}


class LivingDisasterEngine:
    """Self-contained dynamic disaster state machine attached to SwarmRuntime."""

    def __init__(self) -> None:
        self.mode: str = "earthquake_tower"
        self.director_auto: bool = False
        self.blackout_active: bool = False
        self.blackout_timer: int = 0
        self.aftershock_shake_steps: int = 0
        self.aftershock_count: int = 0
        self.flood_level_m: float = 0.0  # 0.0 .. 1.2m on Floor 1
        self.wind_xy: List[float] = [0.0, 0.0]
        self.jamming_zones: List[Dict[str, Any]] = []
        self.weak_slabs: List[Dict[str, Any]] = []
        self.foam_sprays: List[Dict[str, Any]] = []  # ephemeral visual spray cones
        self.whiteboard_arrows: List[Dict[str, Any]] = []
        self.moving_hazards: List[Dict[str, Any]] = []  # rolling boulders, fireballs, debris waves
        self.director_ticker: str = "SWARM-X Live Operations nominal — Disaster Director standing by."
        self._rng = random.Random(2026)

    def reset(self, arena_half: float, num_floors: int, mode: Optional[str] = None) -> None:
        if mode and mode in DISASTER_MODES:
            self.mode = mode
        cfg = DISASTER_MODES.get(self.mode, DISASTER_MODES["earthquake_tower"])
        self.blackout_active = bool(cfg.get("blackout_auto", False))
        self.blackout_timer = 140 if self.blackout_active else 0
        self.aftershock_shake_steps = 0
        self.aftershock_count = 0
        self.flood_level_m = 0.08 if cfg.get("flood_enabled") else 0.0
        self.wind_xy = list(cfg.get("wind_xy", [0.0, 0.0]))
        self.jamming_zones = []
        self.foam_sprays = []
        self.whiteboard_arrows = []
        self.moving_hazards = []
        # Spawn 3 dynamic moving environmental hazards (rolling rockfalls / drifting embers / flood debris)
        span_m = max(6.0, arena_half * 0.58)
        labels = (
            ["FLOOD WAVE", "DEBRIS LOG", "SURGE"] if self.mode == "flooded_subway"
            else (["EMBER GUST", "SMOKE VORTEX", "SPARKS"] if self.mode == "hospital_blackout_fire"
                  else ["ROCKFALL", "TREMOR DEBRIS", "BOULDER"])
        )
        for k in range(3):
            ang = k * 2.1 + 0.4
            self.moving_hazards.append({
                "id": f"MH-{k + 1}",
                "label": labels[k],
                "x": round(math.cos(ang) * span_m * 0.65, 2),
                "y": round(math.sin(ang) * span_m * 0.65, 2),
                "vx": round(math.cos(ang + 1.3) * max(1.1, arena_half * 0.045), 2),
                "vy": round(math.sin(ang + 1.3) * max(1.1, arena_half * 0.045), 2),
                "radius_m": round(max(1.2, arena_half * 0.032), 2),
                "floor": 1,
            })
        self.director_ticker = f"MODE: {cfg['label']} — {cfg['description']}"
        self._spawn_weak_slabs(arena_half, num_floors)

    def _spawn_weak_slabs(self, arena_half: float, num_floors: int) -> None:
        self.weak_slabs = []
        if num_floors < 2:
            return
        span = max(4.0, arena_half * 0.45)
        for fl in range(2, num_floors + 1):
            # Place 2 realistic structural stress zones per upper floor
            for k in range(2):
                sx = round(self._rng.uniform(-span, span), 2)
                sy = round(self._rng.uniform(-span, span), 2)
                self.weak_slabs.append({
                    "id": f"SLAB-F{fl}-{k + 1}",
                    "floor": fl,
                    "x": sx,
                    "y": sy,
                    "radius_m": round(max(1.8, min(3.2, arena_half * 0.14)), 2),
                    "stress_pct": 18.0 if self.mode == "earthquake_tower" else 10.0,
                    "collapsed": False,
                    "discovered": False,
                })

    def set_mode(self, mode: str, arena_half: float, num_floors: int) -> Dict[str, Any]:
        if mode not in DISASTER_MODES:
            mode = "earthquake_tower"
        self.reset(arena_half=arena_half, num_floors=num_floors, mode=mode)
        return DISASTER_MODES[mode]

    def trigger_blackout(self, active: Optional[bool] = None, duration_steps: int = 160) -> Dict[str, Any]:
        self.blackout_active = (not self.blackout_active) if active is None else bool(active)
        self.blackout_timer = duration_steps if self.blackout_active else 0
        self.director_ticker = (
            "POWER BLACKOUT: Building lights failed — rovers switched to Thermal IR sensors!"
            if self.blackout_active
            else "POWER RESTORED: Emergency generator online — optical RGB vision restored."
        )
        return {"blackout_active": self.blackout_active, "ticker": self.director_ticker}

    def trigger_jamming_zone(self, x: float, y: float, radius_m: float = 4.2, floor: int = 1) -> Dict[str, Any]:
        jz = {
            "id": f"JAM-{len(self.jamming_zones) + 1}",
            "x": round(float(x), 2),
            "y": round(float(y), 2),
            "radius_m": round(float(radius_m), 2),
            "floor": int(floor),
            "ttl": 240,
        }
        self.jamming_zones.append(jz)
        if len(self.jamming_zones) > 4:
            self.jamming_zones.pop(0)
        self.director_ticker = f"RADIO JAMMING: Dead-zone active at ({jz['x']:.1f}, {jz['y']:.1f}) — relay chain required!"
        return jz

    def is_point_jammed(self, x: float, y: float, floor: int = 1) -> bool:
        for jz in self.jamming_zones:
            if int(jz.get("floor", 1)) == int(floor):
                if math.hypot(x - float(jz["x"]), y - float(jz["y"])) <= float(jz["radius_m"]):
                    return True
        return False

    def trigger_aftershock(self, arena_half: float) -> Dict[str, Any]:
        self.aftershock_shake_steps = 18
        self.aftershock_count += 1
        # Spike stress on all intact weak slabs
        for sl in self.weak_slabs:
            if not sl["collapsed"]:
                sl["stress_pct"] = min(96.0, float(sl["stress_pct"]) + 24.0)
        # Generate a realistic collapsed rubble segment
        rx = round(self._rng.uniform(-arena_half * 0.55, arena_half * 0.55), 2)
        ry = round(self._rng.uniform(-arena_half * 0.55, arena_half * 0.55), 2)
        ang = self._rng.uniform(0.0, math.pi)
        half_l = 1.25
        seg = {
            "x1": round(rx - math.cos(ang) * half_l, 2),
            "y1": round(ry - math.sin(ang) * half_l, 2),
            "x2": round(rx + math.cos(ang) * half_l, 2),
            "y2": round(ry + math.sin(ang) * half_l, 2),
            "thickness": 0.42,
            "kind": "obstacle",
            "discovered": True,
            "aftershock_rubble": True,
        }
        self.director_ticker = f"AFTERSHOCK #{self.aftershock_count}: Ceiling debris collapsed at ({rx:.1f}, {ry:.1f}) — slab stress spiked!"
        return {"rubble_segment": seg, "aftershock_count": self.aftershock_count, "ticker": self.director_ticker}

    def record_foam_spray(self, robot_id: int, x: float, y: float, tx: float, ty: float, floor: int = 1) -> None:
        self.foam_sprays.append({
            "robot_id": int(robot_id),
            "x": round(float(x), 2),
            "y": round(float(y), 2),
            "tx": round(float(tx), 2),
            "ty": round(float(ty), 2),
            "floor": int(floor),
            "ttl": 6,
        })
        if len(self.foam_sprays) > 12:
            self.foam_sprays.pop(0)

    def step(
        self,
        step_count: int,
        arena_half: float,
        robots_state: List[Dict[str, Any]],
        hazards: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Advance dynamic disaster physics by 1 tick; return events (e.g. collapsed slabs, auto-aftershock)."""
        events: Dict[str, Any] = {
            "collapsed_slabs": [],
            "dropped_robot_ids": [],
            "flood_slow_factor": 1.0,
            "auto_aftershock": False,
        }
        cfg = DISASTER_MODES.get(self.mode, DISASTER_MODES["earthquake_tower"])

        if self.aftershock_shake_steps > 0:
            self.aftershock_shake_steps -= 1

        # Decay ephemeral foam sprays & jamming zones
        self.foam_sprays = [f for f in self.foam_sprays if (f.__setitem__("ttl", f["ttl"] - 1) or True) and f["ttl"] > 0]
        self.jamming_zones = [j for j in self.jamming_zones if (j.__setitem__("ttl", j["ttl"] - 1) or True) and j["ttl"] > 0]

        # Advance dynamic moving environmental hazards (bouncing organically inside terrain)
        lim_mh = max(4.0, arena_half - 2.5)
        for mh in self.moving_hazards:
            nx = float(mh["x"]) + float(mh["vx"]) * 0.16
            ny = float(mh["y"]) + float(mh["vy"]) * 0.16
            if abs(nx) > lim_mh:
                mh["vx"] = -float(mh["vx"])
                nx = max(-lim_mh, min(lim_mh, nx))
            if abs(ny) > lim_mh:
                mh["vy"] = -float(mh["vy"])
                ny = max(-lim_mh, min(lim_mh, ny))
            mh["x"] = round(nx, 2)
            mh["y"] = round(ny, 2)

        # Blackout auto-cycling
        if self.blackout_timer > 0:
            self.blackout_timer -= 1
            if self.blackout_timer == 0 and self.blackout_active and not cfg.get("blackout_auto"):
                self.blackout_active = False

        # Flooded Subway rising water physics on Floor 1
        if cfg.get("flood_enabled"):
            self.flood_level_m = min(1.05, round(self.flood_level_m + 0.0028, 4))
            events["flood_slow_factor"] = max(0.45, 1.0 - self.flood_level_m * 0.48)
            if step_count % 55 == 0 and self.flood_level_m > 0.35:
                self.director_ticker = f"FLOOD WARNING: Floor 1 water at {self.flood_level_m:.2f}m — rovers slowing, evacuate upward!"

        # Wind-advected chemical plume drift
        wx, wy = self.wind_xy
        if abs(wx) > 1e-4 or abs(wy) > 1e-4:
            for hz in hazards:
                if hz.get("discovered") and not hz.get("extinguished"):
                    hz["x"] = round(max(-arena_half + 1.5, min(arena_half - 1.5, float(hz["x"]) + wx * 0.06)), 2)
                    hz["y"] = round(max(-arena_half + 1.5, min(arena_half - 1.5, float(hz["y"]) + wy * 0.06)), 2)

        # Autonomous AI Disaster Director events
        if self.director_auto and step_count > 35:
            interval = int(cfg.get("aftershock_interval") or 130)
            if interval > 0 and step_count % interval == 0:
                events["auto_aftershock"] = True
            elif step_count % 175 == 85:
                self.trigger_blackout(active=True, duration_steps=95)
            elif step_count % 190 == 120 and len(self.jamming_zones) < 2:
                jx = self._rng.uniform(-arena_half * 0.45, arena_half * 0.45)
                jy = self._rng.uniform(-arena_half * 0.45, arena_half * 0.45)
                self.trigger_jamming_zone(jx, jy, radius_m=4.0, floor=1)

        # Weak Floor Slabs & Weight-Limit Collapse Physics (#13)
        for sl in self.weak_slabs:
            if sl["collapsed"]:
                continue
            fl = int(sl["floor"])
            sx, sy, sr = float(sl["x"]), float(sl["y"]), float(sl["radius_m"])
            load_weight = 0.0
            on_slab_ids: List[int] = []
            for rb in robots_state:
                if not rb.get("active", True) or int(rb.get("floor", 1)) != fl:
                    continue
                d = math.hypot(float(rb["x"]) - sx, float(rb["y"]) - sy)
                if d <= sr + 3.2:
                    sl["discovered"] = True
                if d <= sr:
                    on_slab_ids.append(int(rb["id"]))
                    # Heavy tracked Medics/Techs weigh 2.2x more than agile Quadruped Dog Scouts!
                    u_cls = str(rb.get("unit_class", "scout"))
                    load_weight += 2.2 if u_cls in ("medic", "tech") else 0.85
            if load_weight >= 2.8:
                sl["stress_pct"] = min(100.0, float(sl["stress_pct"]) + load_weight * 1.35)
            elif load_weight > 0.0:
                sl["stress_pct"] = min(100.0, float(sl["stress_pct"]) + 0.18)
            else:
                sl["stress_pct"] = max(12.0, float(sl["stress_pct"]) - 0.12)

            if sl["stress_pct"] >= 100.0:
                sl["collapsed"] = True
                events["collapsed_slabs"].append(sl["id"])
                events["dropped_robot_ids"].extend(on_slab_ids)
                self.director_ticker = (
                    f"SLAB COLLAPSE ({sl['id']}): Too many heavy units on Level {fl} — "
                    f"{len(on_slab_ids)} rover(s) dropped to Level {fl - 1}!"
                )

        return events

    def snapshot(self) -> Dict[str, Any]:
        return {
            "mode": self.mode,
            "mode_info": DISASTER_MODES.get(self.mode, DISASTER_MODES["earthquake_tower"]),
            "available_modes": list(DISASTER_MODES.values()),
            "director_auto": self.director_auto,
            "blackout_active": self.blackout_active,
            "aftershock_shake_steps": self.aftershock_shake_steps,
            "aftershock_count": self.aftershock_count,
            "flood_level_m": round(self.flood_level_m, 2),
            "wind_xy": list(self.wind_xy),
            "jamming_zones": [dict(j) for j in self.jamming_zones],
            "weak_slabs": [dict(s) for s in self.weak_slabs if s.get("discovered") or s.get("collapsed")],
            "foam_sprays": [dict(f) for f in self.foam_sprays],
            "whiteboard_arrows": list(self.whiteboard_arrows[-6:]),
            "moving_hazards": [dict(m) for m in self.moving_hazards],
            "director_ticker": self.director_ticker,
        }
