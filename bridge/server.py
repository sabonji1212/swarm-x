import asyncio
import base64
import heapq
import html
import io
import json
import math
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple

from fastapi import FastAPI, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
try:
    from google import genai
    from google.genai import types
except ImportError:
    genai = None  # type: ignore
    types = None  # type: ignore
import numpy as np
from pydantic import BaseModel, Field

from ai.auction_bidding import run_contract_net_auction
from ai.frontier_swarm import FrontierRepulsionSwarm, SwarmPlannerConfig
from ai.local_llm import (
    edge_explain_rover,
    edge_mission_debrief,
    edge_prompt_to_room_program,
    edge_radio_narrate,
    edge_vision_triage,
    get_edge_ai_status,
    set_ollama_enabled,
)
from ai.nl_commander import interpret_nl_command
from ai.rl_policy import RLFrontierPolicy
from ai.safety_shield import CBFSafetyShield
from bridge.db import swarmx_db
from bridge.disaster_engine import LivingDisasterEngine
from bridge.air_ground_drones import MicroDroneSquadron, get_locomotion_profile
from bridge.survivor_care import initialize_survivor_medical_profiles, step_survivor_care, can_medic_extract
from bridge.swarm_memory_logistics import RoverMemoryManager, PanicCrowdEngine, SupplyLogisticsManager
from bridge.routers.studio_db_routes import create_studio_db_router
from mapping.fast_kernels import fast_raycast_segments, get_kernel_status
from mapping.architectural_gen import (
    _build_distinct_upper_floor_geometry,
    _clear_zone_walls,
    build_flagship_spec,
    generate_architectural_from_prompt,
    generate_multi_floor_building,
    list_flagship_metadata,
    validate_building_plan,
)
from mapping.campaign import CAMPAIGN_MISSIONS, load_campaign_progress, record_campaign_score
from mapping.comms_manager import PeerCommsMapManager
from mapping.dataset_exporter import export_yolo_coco_dataset
from mapping.mesh_exporter import export_discovered_mesh_3d
from mapping.osm_and_blueprint import import_osm_building, vectorize_blueprint_image
from plugins import discover_plugins, run_plugin_policy
import mapping.occupancy_grid_2d as occ_mod
from mapping.occupancy_grid_2d import (
    DiscoveredOccupancyGrid2D,
    FREE,
    GridConfig,
    OCCUPIED,
    SEMANTIC_DYNAMIC_OBSTACLE,
    SEMANTIC_ROBOT,
    SEMANTIC_STATIC_OBSTACLE,
    SEMANTIC_UNKNOWN,
    SEMANTIC_WALL,
    UNEXPLORED,
)

SEMANTIC_SURVIVOR: int = getattr(occ_mod, "SEMANTIC_SURVIVOR", 5)
SEMANTIC_HAZARD: int = getattr(occ_mod, "SEMANTIC_HAZARD", 6)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DASHBOARD_DIR = os.path.join(BASE_DIR, "dashboard")
EXPORTS_DIR = os.path.join(BASE_DIR, "exports")
ISAAC_ROOT = os.environ.get("SWARMX_ISAAC_ROOT", r"C:\isaacsim")

UNIT_CLASS_SPECS: Dict[str, Dict[str, Any]] = {
    "scout": {
        "label": "SCOUT",
        "speed_mult": 1.35,
        "sensor_mult": 0.78,
        "num_rays": 32,
        "drain_mult": 1.15,
        "color": "#38bdf8",
    },
    "mapper": {
        "label": "MAPPER",
        "speed_mult": 0.88,
        "sensor_mult": 1.28,
        "num_rays": 48,
        "drain_mult": 0.90,
        "color": "#a78bfa",
    },
    "medic": {
        "label": "MEDIC",
        "speed_mult": 1.08,
        "sensor_mult": 1.00,
        "num_rays": 36,
        "drain_mult": 1.00,
        "color": "#34d399",
    },
    "tech": {
        "label": "TECH",
        "speed_mult": 1.18,
        "sensor_mult": 0.92,
        "num_rays": 36,
        "drain_mult": 0.95,
        "color": "#f59e0b",
    },
    "standard": {
        "label": "ROVER",
        "speed_mult": 1.00,
        "sensor_mult": 1.00,
        "num_rays": 36,
        "drain_mult": 1.00,
        "color": "#38bdf8",
    },
}


def _resolve_isaac_launch_paths(script_override: Optional[str] = None) -> Tuple[str, str]:
    custom_py = os.environ.get("SWARMX_ISAAC_PYTHON", "").strip()
    py_candidates = [
        custom_py,
        os.path.join(ISAAC_ROOT, "python.bat"),
        os.path.join(ISAAC_ROOT, "isaac-sim.bat"),
        sys.executable,
    ]
    isaac_py = next((p for p in py_candidates if p and os.path.exists(p)), sys.executable)

    if script_override:
        return isaac_py, script_override

    custom_script = os.environ.get("SWARMX_ISAAC_SCRIPT", "").strip()
    script_candidates = [
        custom_script,
        os.path.join(BASE_DIR, "run_isaac_3d.py"),
        os.path.join(BASE_DIR, "isaac", "run_isaac_3d.py"),
        os.path.join(BASE_DIR, "step2_swarm_10robots_2.py"),
        os.path.join(BASE_DIR, "step2_swarm_10robots.py"),
        os.path.join(BASE_DIR, "sim", "step2_swarm_10robots.py"),
    ]
    isaac_script = next(
        (s for s in script_candidates if s and os.path.exists(s)),
        os.path.join(BASE_DIR, "run_isaac_3d.py"),
    )
    return isaac_py, isaac_script


class WallSegmentSpec(BaseModel):
    x1: float = Field(description="Start X in meters")
    y1: float = Field(description="Start Y in meters")
    x2: float = Field(description="End X in meters")
    y2: float = Field(description="End Y in meters")
    thickness: float = Field(default=0.24, description="Wall/blast-barrier thickness in meters (0.16 to 0.45)")
    kind: str = Field(default="wall", description="wall or obstacle")


class GeneratedArenaSpec(BaseModel):
    title: str = Field(description="Descriptive architectural/tactical name for the arena")
    rationale: str = Field(description="Architectural & tactical breakdown of zones, blast barriers, choke points, and rubble")
    dynamic_obstacle_xy: List[float] = Field(default_factory=lambda: [0.0, 0.0], description="[x, y] initial open position for dynamic obstacle")
    environment_type: str = Field(default="building", description="building | outdoor_terrain | organic_cave")
    terrain_id: Optional[str] = Field(default=None)
    terrain_props: List[Dict[str, Any]] = Field(default_factory=list)
    walls: List[WallSegmentSpec] = Field(description="Rich architectural walls, bunkers, bays, and debris clusters with >= 1.5m passages")
    custom_survivors: Optional[List[Dict[str, Any]]] = Field(default=None, description="Optional custom SURV markers from Map Studio")
    custom_hazards: Optional[List[Dict[str, Any]]] = Field(default=None, description="Optional custom HAZ markers from Map Studio")
    rooms: List[Dict[str, Any]] = Field(default_factory=list, description="Architectural room layout metadata")
    scorecard: Optional[Dict[str, Any]] = Field(default=None, description="Building-code validation scorecard")
    damage_mode: str = Field(default="earthquake")
    time_of_day: str = Field(default="day")
    building_type: str = Field(default="compound")
    intact_walls: Optional[List[WallSegmentSpec]] = Field(default=None, description="Pre-disaster intact architectural walls")
    num_floors: int = Field(default=2, ge=1, le=4, description="Number of building floors (1..4)")
    floor1_title: str = Field(default="Level 1 · Ground")
    stairs: List[Dict[str, Any]] = Field(default_factory=list, description="Physical sloped staircases connecting floors")
    upper_floors: List[Dict[str, Any]] = Field(default_factory=list, description="Distinct architectural specs for Floor 2..N")


class EntranceConfig(BaseModel):
    edge: str = Field(default="west", description="north, south, east, or west")
    offset_m: float = Field(default=0.0, description="Position along the chosen edge in meters")
    bay_depth_m: float = Field(default=1.40, ge=0.9, le=4.5)
    bay_width_m: float = Field(default=2.80, ge=2.0, le=8.5)
    door_width_m: float = Field(default=2.20, ge=1.5, le=6.5)


class GenerateMapRequest(BaseModel):
    prompt: str = Field(default="Procedural architectural compound", min_length=1, max_length=1500)
    half_size_m: float = Field(default=15.0, ge=2.5, le=65.0)
    entrance_edge: str = Field(default="west")
    entrance_offset_m: float = Field(default=0.0)
    seed: Optional[int] = Field(default=None, ge=0, le=999999999)
    num_survivors: int = Field(default=3, ge=0, le=6)
    num_hazards: int = Field(default=1, ge=0, le=4)
    enable_dynamic: bool = Field(default=True)
    damage_mode: str = Field(default="earthquake")
    time_of_day: str = Field(default="day")
    flagship_id: Optional[str] = Field(default=None)
    num_floors: int = Field(default=2, ge=1, le=4)


class FloorplanImageRequest(BaseModel):
    image_data_url: str = Field(..., min_length=20, max_length=5_000_000)
    half_size_m: float = Field(default=15.0, ge=2.5, le=65.0)
    entrance_edge: str = Field(default="west")
    entrance_offset_m: float = Field(default=0.0)
    title: str = Field(default="Imported Floorplan Arena")


class ApplyMapRequest(BaseModel):
    spec: GeneratedArenaSpec
    half_size_m: float = Field(default=15.0, ge=2.5, le=2500.0)
    entrance: EntranceConfig = Field(default_factory=EntranceConfig)
    target_coverage_pct: float = Field(default=95.0, ge=50.0, le=100.0)
    fault_mode: str = Field(default="baseline")
    fault_robot_ids: List[int] = Field(default_factory=list)
    num_robots: int = Field(default=10, ge=1, le=16)
    num_survivors: Optional[int] = Field(default=None, ge=0, le=6)
    num_hazards: Optional[int] = Field(default=None, ge=0, le=4)
    enable_dynamic: bool = Field(default=True)
    num_floors: Optional[int] = Field(default=None, ge=1, le=4)
    heterogeneous_fleet: Optional[bool] = Field(default=None)


class BenchmarkRunRequest(BaseModel):
    steps_per_trial: int = Field(default=220, ge=60, le=500)


class CommanderRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=600)


class PolicyConfigRequest(BaseModel):
    policy_mode: Optional[str] = Field(default=None)
    heterogeneous_fleet: Optional[bool] = Field(default=None)


class RLTrainRequest(BaseModel):
    episodes: int = Field(default=6, ge=1, le=25)
    steps_per_episode: int = Field(default=75, ge=30, le=200)


class TeleopRequest(BaseModel):
    robot_id: int = Field(..., ge=0, le=9)
    v_lin: float = Field(default=0.0, ge=-2.5, le=2.5)
    w_ang: float = Field(default=0.0, ge=-3.2, le=3.2)
    duration_s: float = Field(default=0.65, ge=0.1, le=5.0)
    release: bool = Field(default=False)


class WaypointRequest(BaseModel):
    x: float
    y: float
    label: str = Field(default="Priority Waypoint")


class NoGoZoneRequest(BaseModel):
    x: float
    y: float
    radius_m: float = Field(default=2.2, ge=0.6, le=8.0)
    label: str = Field(default="No-Go Zone")


class ClearTacticalRequest(BaseModel):
    kind: str = Field(default="all")


class CompetitiveConfigRequest(BaseModel):
    enabled: bool = Field(default=True)
    alpha_policy: str = Field(default="voronoi_astar")
    beta_policy: str = Field(default="rl_policy")
    reset_run: bool = Field(default=True)


class ReplayLoadRequest(BaseModel):
    filename: str = Field(..., min_length=3, max_length=160)


class ReplayVideoRequest(BaseModel):
    filename: Optional[str] = Field(default=None)
    fps: int = Field(default=12, ge=4, le=30)


class IsaacCinematicRequest(BaseModel):
    filename: Optional[str] = Field(default=None)
    record_mp4: bool = Field(default=True)
    render_mode: Literal["pathtracing", "realtime"] = Field(default="pathtracing")
    camera_style: Literal["director_review", "orbit_showcase", "bodycam_chase"] = Field(default="director_review")
    spp: int = Field(default=128, ge=16, le=256)


class IsaacLaunchRequest(BaseModel):
    quality_mode: Literal["simple", "ultra", "physx"] = Field(default="ultra")


class IsaacSettingsRequest(BaseModel):
    quality_mode: Optional[Literal["simple", "ultra", "physx"]] = Field(default=None)
    camera_mode: Optional[Literal["orbit", "overview", "top", "chase", "director", "fpv"]] = Field(default=None)


def _snap(val: float, step: float = 0.10) -> float:
    return round(round(float(val) / step) * step, 2)


def _effective_entrance_dims(half_size_m: float, entrance: EntranceConfig) -> Tuple[float, float, float]:
    res = _grid_resolution_for_size(half_size_m)
    min_door = max(2.2, res * 6.5)
    span_w = float(np.clip(max(entrance.door_width_m, min_door), 1.6, min(6.0, half_size_m * 0.45)))
    bay_w = float(np.clip(max(entrance.bay_width_m, span_w + 1.2), 2.4, min(7.6, half_size_m * 0.55)))
    bay_d = float(np.clip(max(entrance.bay_depth_m, min(3.6, half_size_m * 0.075)), 1.2, 3.8))
    return round(span_w, 2), round(bay_w, 2), round(bay_d, 2)


def _doorway_entry_zone(half_size_m: float, entrance: EntranceConfig) -> Tuple[float, float, float]:
    edge = entrance.edge.strip().lower()
    _span_w, bay_w, _bay_d = _effective_entrance_dims(half_size_m, entrance)
    max_off = max(0.0, half_size_m - bay_w * 0.5 - 0.25)
    off = float(np.clip(_snap(entrance.offset_m), -max_off, max_off))
    clear_inset = min(3.8, max(1.0, half_size_m * 0.08))
    safe_r = min(4.2, max(1.4, half_size_m * 0.085))

    if edge == "west":
        return (-half_size_m + clear_inset, off, safe_r)
    if edge == "east":
        return (half_size_m - clear_inset, off, safe_r)
    if edge == "south":
        return (off, -half_size_m + clear_inset, safe_r)
    return (off, half_size_m - clear_inset, safe_r)


def _command_bay_anchor(half_size_m: float, entrance: EntranceConfig) -> Tuple[float, float]:
    edge = entrance.edge.strip().lower()
    _span_w, bay_w, bay_d = _effective_entrance_dims(half_size_m, entrance)
    max_off = max(0.0, half_size_m - bay_w * 0.5 - 0.25)
    off = float(np.clip(_snap(entrance.offset_m), -max_off, max_off))

    if edge == "west":
        return (round(-half_size_m - bay_d * 0.5, 2), round(off, 2))
    if edge == "east":
        return (round(half_size_m + bay_d * 0.5, 2), round(off, 2))
    if edge == "south":
        return (round(off, 2), round(-half_size_m - bay_d * 0.5, 2))
    return (round(off, 2), round(half_size_m + bay_d * 0.5, 2))


def _sector_to_xy(sector: str, half_size_m: float) -> Tuple[float, float]:
    s = (sector or "center").strip().lower()
    lim = round(half_size_m * 0.68, 2)
    mapping = {
        "north_east": (lim, lim),
        "north_west": (-lim, lim),
        "south_east": (lim, -lim),
        "south_west": (-lim, -lim),
        "north": (0.0, lim),
        "south": (0.0, -lim),
        "east": (lim, 0.0),
        "west": (-lim, 0.0),
        "center": (0.0, 0.0),
    }
    return mapping.get(s, (0.0, 0.0))


def _segment_distance_to_point(seg: Dict[str, Any], px: float, py: float) -> float:
    x1, y1 = float(seg["x1"]), float(seg["y1"])
    x2, y2 = float(seg["x2"]), float(seg["y2"])
    dx, dy = x2 - x1, y2 - y1
    l2 = dx * dx + dy * dy
    if l2 < 1e-8:
        return math.hypot(px - x1, py - y1)
    t = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / l2))
    return math.hypot(px - (x1 + t * dx), py - (y1 + t * dy))


def _normalize_segment(
    seg: WallSegmentSpec,
    half_size_m: float,
    entrance: Optional[EntranceConfig] = None,
) -> Optional[Dict[str, Any]]:
    margin = max(0.30, half_size_m * 0.04)
    lim = max(0.8, half_size_m - margin)
    x1 = float(np.clip(_snap(seg.x1, 0.05), -lim, lim))
    y1 = float(np.clip(_snap(seg.y1, 0.05), -lim, lim))
    x2 = float(np.clip(_snap(seg.x2, 0.05), -lim, lim))
    y2 = float(np.clip(_snap(seg.y2, 0.05), -lim, lim))

    if abs(x2 - x1) < 0.15 and abs(y2 - y1) >= 0.20:
        x2 = x1
    elif abs(y2 - y1) < 0.15 and abs(x2 - x1) >= 0.20:
        y2 = y1

    if math.hypot(x2 - x1, y2 - y1) < 0.20:
        return None

    max_thick = max(0.45, round(half_size_m * 0.012, 2))
    thick = float(np.clip(_snap(seg.thickness, 0.02), 0.16, max_thick))
    kind = seg.kind if seg.kind in {"wall", "obstacle"} else "wall"
    sem = int(SEMANTIC_WALL if kind == "wall" else SEMANTIC_STATIC_OBSTACLE)
    norm = {
        "x1": x1,
        "y1": y1,
        "x2": x2,
        "y2": y2,
        "thickness": thick,
        "kind": kind,
        "semantic": sem,
    }

    if entrance is not None:
        ex, ey, safe_r = _doorway_entry_zone(half_size_m, entrance)
        if _segment_distance_to_point(norm, ex, ey) < safe_r:
            return None

    return norm


def _point_near_segment(px: float, py: float, seg: Dict[str, Any], pad: float = 0.0) -> bool:
    x1, y1 = float(seg["x1"]), float(seg["y1"])
    x2, y2 = float(seg["x2"]), float(seg["y2"])
    hw = float(seg["thickness"]) * 0.5 + pad

    dx, dy = x2 - x1, y2 - y1
    l2 = dx * dx + dy * dy
    if l2 < 1e-8:
        return abs(px - x1) <= hw and abs(py - y1) <= hw
    t = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / l2))
    proj_x = x1 + t * dx
    proj_y = y1 + t * dy
    return abs(px - proj_x) <= hw and abs(py - proj_y) <= hw


def build_entrance_room_geometry(
    half_size_m: float,
    entrance: EntranceConfig,
    num_robots: int = 10,
) -> Tuple[List[Dict[str, Any]], List[Tuple[float, float]], List[List[float]], float]:
    edge = entrance.edge.strip().lower()
    if edge not in {"north", "south", "east", "west"}:
        edge = "west"

    span_w, bay_w, bay_d = _effective_entrance_dims(half_size_m, entrance)

    max_off = max(0.0, half_size_m - bay_w * 0.5 - 0.25)
    off = float(np.clip(_snap(entrance.offset_m), -max_off, max_off))

    half_bw = bay_w * 0.5
    half_sw = span_w * 0.5
    t = 0.24
    sem = int(SEMANTIC_WALL)

    outer_walls: List[Dict[str, Any]] = []
    if edge != "north":
        outer_walls.append({"x1": -half_size_m, "y1": half_size_m, "x2": half_size_m, "y2": half_size_m, "thickness": t, "kind": "wall", "semantic": sem})
    if edge != "south":
        outer_walls.append({"x1": -half_size_m, "y1": -half_size_m, "x2": half_size_m, "y2": -half_size_m, "thickness": t, "kind": "wall", "semantic": sem})
    if edge != "east":
        outer_walls.append({"x1": half_size_m, "y1": -half_size_m, "x2": half_size_m, "y2": half_size_m, "thickness": t, "kind": "wall", "semantic": sem})
    if edge != "west":
        outer_walls.append({"x1": -half_size_m, "y1": -half_size_m, "x2": -half_size_m, "y2": half_size_m, "thickness": t, "kind": "wall", "semantic": sem})

    bay_walls: List[Dict[str, Any]] = []
    portal_segs: List[Tuple[float, float]] = []
    rover_poses: List[List[float]] = []

    fan_offsets = [-0.40, -0.20, 0.0, 0.20, 0.40]
    cols = 3 if (bay_d >= 2.6 and num_robots > 8) else 2
    rows = int(math.ceil(num_robots / float(cols)))
    lateral_span = max(0.4, span_w * 0.64)

    if edge == "west":
        wx = -half_size_m
        bx = -half_size_m - bay_d
        bay_walls.extend([
            {"x1": wx, "y1": -half_size_m, "x2": wx, "y2": off - half_sw, "thickness": t, "kind": "wall", "semantic": sem},
            {"x1": wx, "y1": off + half_sw, "x2": wx, "y2": half_size_m, "thickness": t, "kind": "wall", "semantic": sem},
            {"x1": bx, "y1": off - half_bw, "x2": wx, "y2": off - half_bw, "thickness": t, "kind": "wall", "semantic": sem},
            {"x1": bx, "y1": off + half_bw, "x2": wx, "y2": off + half_bw, "thickness": t, "kind": "wall", "semantic": sem},
            {"x1": bx, "y1": off - half_bw, "x2": bx, "y2": off + half_bw, "thickness": t, "kind": "wall", "semantic": sem},
        ])
        portal_segs = [(wx, off - half_sw), (wx, off + half_sw)]
        for idx in range(num_robots):
            r_i, c_i = divmod(idx, cols)
            rx = bx + 0.45 + c_i * max(0.42, (bay_d - 0.72) / max(1, cols - 1))
            ry = (off - lateral_span * 0.5) + r_i * (lateral_span / max(1, rows - 1))
            yaw = fan_offsets[r_i % len(fan_offsets)] + (0.10 if c_i % 2 == 1 else -0.10)
            rover_poses.append([round(rx, 3), round(ry, 3), round(yaw, 3)])

    elif edge == "east":
        wx = half_size_m
        bx = half_size_m + bay_d
        bay_walls.extend([
            {"x1": wx, "y1": -half_size_m, "x2": wx, "y2": off - half_sw, "thickness": t, "kind": "wall", "semantic": sem},
            {"x1": wx, "y1": off + half_sw, "x2": wx, "y2": half_size_m, "thickness": t, "kind": "wall", "semantic": sem},
            {"x1": wx, "y1": off - half_bw, "x2": bx, "y2": off - half_bw, "thickness": t, "kind": "wall", "semantic": sem},
            {"x1": wx, "y1": off + half_bw, "x2": bx, "y2": off + half_bw, "thickness": t, "kind": "wall", "semantic": sem},
            {"x1": bx, "y1": off - half_bw, "x2": bx, "y2": off + half_bw, "thickness": t, "kind": "wall", "semantic": sem},
        ])
        portal_segs = [(wx, off - half_sw), (wx, off + half_sw)]
        for idx in range(num_robots):
            r_i, c_i = divmod(idx, cols)
            rx = bx - 0.45 - c_i * max(0.42, (bay_d - 0.72) / max(1, cols - 1))
            ry = (off - lateral_span * 0.5) + r_i * (lateral_span / max(1, rows - 1))
            yaw = math.pi + fan_offsets[r_i % len(fan_offsets)] + (0.10 if c_i % 2 == 1 else -0.10)
            rover_poses.append([round(rx, 3), round(ry, 3), round(yaw, 3)])

    elif edge == "south":
        wy = -half_size_m
        by = -half_size_m - bay_d
        bay_walls.extend([
            {"x1": -half_size_m, "y1": wy, "x2": off - half_sw, "y2": wy, "thickness": t, "kind": "wall", "semantic": sem},
            {"x1": off + half_sw, "y1": wy, "x2": half_size_m, "y2": wy, "thickness": t, "kind": "wall", "semantic": sem},
            {"x1": off - half_bw, "y1": by, "x2": off - half_bw, "y2": wy, "thickness": t, "kind": "wall", "semantic": sem},
            {"x1": off + half_bw, "y1": by, "x2": off + half_bw, "y2": wy, "thickness": t, "kind": "wall", "semantic": sem},
            {"x1": off - half_bw, "y1": by, "x2": off + half_bw, "y2": by, "thickness": t, "kind": "wall", "semantic": sem},
        ])
        portal_segs = [(off - half_sw, wy), (off + half_sw, wy)]
        for idx in range(num_robots):
            r_i, c_i = divmod(idx, cols)
            rx = (off - lateral_span * 0.5) + r_i * (lateral_span / max(1, rows - 1))
            ry = by + 0.45 + c_i * max(0.42, (bay_d - 0.72) / max(1, cols - 1))
            yaw = math.pi * 0.5 + fan_offsets[r_i % len(fan_offsets)] + (0.10 if c_i % 2 == 1 else -0.10)
            rover_poses.append([round(rx, 3), round(ry, 3), round(yaw, 3)])

    else:
        wy = half_size_m
        by = half_size_m + bay_d
        bay_walls.extend([
            {"x1": -half_size_m, "y1": wy, "x2": off - half_sw, "y2": wy, "thickness": t, "kind": "wall", "semantic": sem},
            {"x1": off + half_sw, "y1": wy, "x2": half_size_m, "y2": wy, "thickness": t, "kind": "wall", "semantic": sem},
            {"x1": off - half_bw, "y1": wy, "x2": off - half_bw, "y2": by, "thickness": t, "kind": "wall", "semantic": sem},
            {"x1": off + half_bw, "y1": wy, "x2": off + half_bw, "y2": by, "thickness": t, "kind": "wall", "semantic": sem},
            {"x1": off - half_bw, "y1": by, "x2": off + half_bw, "y2": by, "thickness": t, "kind": "wall", "semantic": sem},
        ])
        portal_segs = [(off - half_sw, wy), (off + half_sw, wy)]
        for idx in range(num_robots):
            r_i, c_i = divmod(idx, cols)
            rx = (off - lateral_span * 0.5) + r_i * (lateral_span / max(1, rows - 1))
            ry = by - 0.45 - c_i * max(0.42, (bay_d - 0.72) / max(1, cols - 1))
            yaw = -math.pi * 0.5 + fan_offsets[r_i % len(fan_offsets)] + (0.10 if c_i % 2 == 1 else -0.10)
            rover_poses.append([round(rx, 3), round(ry, 3), round(yaw, 3)])

    world_half = round(half_size_m + bay_d + 0.40, 2)
    return outer_walls + bay_walls, portal_segs, rover_poses, world_half


def _grid_resolution_for_size(half_size_m: float) -> float:
    if half_size_m > 65.0:
        return round((half_size_m * 2.0) / 140.0, 2)
    if half_size_m > 48.0:
        return 0.65
    if half_size_m > 34.0:
        return 0.50
    if half_size_m > 22.0:
        return 0.35
    if half_size_m > 14.0:
        return 0.25
    if half_size_m > 8.5:
        return 0.18
    if half_size_m > 5.0:
        return 0.14
    return 0.10


def _ray_range_for_size(half_size_m: float) -> float:
    if half_size_m > 65.0:
        return round(float(half_size_m) * 0.24, 1)
    return float(np.clip(half_size_m * 0.45, 6.0, 22.0))


def _build_triage_entities(
    half_size_m: float,
    entrance: EntranceConfig,
    dynamic_xy: List[float],
    custom_survivors: Optional[List[Dict[str, Any]]] = None,
    custom_hazards: Optional[List[Dict[str, Any]]] = None,
    interior_walls: Optional[List[Dict[str, Any]]] = None,
    closed_boxes: Optional[List[Tuple[float, float, float, float]]] = None,
    num_survivors: Optional[int] = None,
    num_hazards: Optional[int] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    ex, ey, safe_r = _doorway_entry_zone(half_size_m, entrance)
    lim = max(1.2, half_size_m - 1.2)
    walls_chk = interior_walls or []
    boxes_chk = closed_boxes or []

    def _point_accessible(px: float, py: float, wall_clear: float = 0.60) -> bool:
        if abs(px) > lim or abs(py) > lim:
            return False
        for x_l, x_r, y_lo, y_hi in boxes_chk:
            if (x_l - 0.55) <= px <= (x_r + 0.55) and (y_lo - 0.55) <= py <= (y_hi + 0.55):
                return False
        for w in walls_chk:
            hw = float(w.get("thickness", 0.24)) * 0.5
            if _segment_distance_to_point(w, px, py) < hw + wall_clear:
                return False
        return True

    def _nudge_accessible(px: float, py: float, avoid_door: bool = True) -> Tuple[float, float]:
        if _point_accessible(px, py) and (not avoid_door or math.hypot(px - ex, py - ey) >= safe_r + 0.6):
            return round(px, 2), round(py, 2)
        for rad in (0.8, 1.4, 2.0, 2.8, 3.6, 4.5):
            for k in range(12):
                ang = (2.0 * math.pi * k) / 12.0
                nx = float(np.clip(px + rad * math.cos(ang), -lim, lim))
                ny = float(np.clip(py + rad * math.sin(ang), -lim, lim))
                if _point_accessible(nx, ny) and (not avoid_door or math.hypot(nx - ex, ny - ey) >= safe_r + 0.6):
                    return round(nx, 2), round(ny, 2)
        return round(px, 2), round(py, 2)

    survivors: List[Dict[str, Any]] = []
    triage_defaults = [
        ("critical", 84.0, 0.055),
        ("urgent", 92.0, 0.036),
        ("stable", 98.0, 0.020),
    ]
    if custom_survivors:
        for idx, item in enumerate(custom_survivors[:6]):
            raw_x = float(np.clip(float(item.get("x", 0.0)), -lim, lim))
            raw_y = float(np.clip(float(item.get("y", 0.0)), -lim, lim))
            sx, sy = _nudge_accessible(raw_x, raw_y, avoid_door=False)
            t_lvl, t_hp, t_drain = triage_defaults[idx % len(triage_defaults)]
            survivors.append({
                "id": str(item.get("id") or f"SURV-{idx + 1}"),
                "x": sx,
                "y": sy,
                "home_x": sx,
                "home_y": sy,
                "signature": str(item.get("signature") or "Thermal / Acoustic Signature"),
                "discovered": False,
                "discovered_step": None,
                "status": "hidden",
                "triage_level": str(item.get("triage_level") or t_lvl),
                "health_pct": float(item.get("health_pct", t_hp)),
                "drain_per_step": float(item.get("drain_per_step", t_drain)),
                "assigned_robot_id": None,
                "carrier_robot_id": None,
                "rescued_step": None,
                "discovered_by_team": None,
                "rescued_by_team": None,
            })
    else:
        candidate_survivors = [
            ("SURV-1", round(lim * 0.72, 2), round(lim * 0.62, 2), "Thermal / Acoustic Signature"),
            ("SURV-2", round(lim * 0.64, 2), round(-lim * 0.68, 2), "Thermal Signature"),
            ("SURV-3", round(-lim * 0.18, 2), round(lim * 0.75, 2), "Acoustic Signature"),
            ("SURV-4", round(-lim * 0.62, 2), round(-lim * 0.62, 2), "Thermal Signature"),
            ("SURV-5", round(lim * 0.16, 2), round(-lim * 0.78, 2), "Acoustic Signature"),
            ("SURV-6", round(-lim * 0.68, 2), round(lim * 0.58, 2), "Thermal / Acoustic Signature"),
        ]
        target_s = 3 if num_survivors is None else int(np.clip(num_survivors, 0, 6))
        for idx, (sid, raw_x, raw_y, sig) in enumerate(candidate_survivors[:target_s]):
            sx, sy = _nudge_accessible(raw_x, raw_y, avoid_door=True)
            t_lvl, t_hp, t_drain = triage_defaults[idx % len(triage_defaults)]
            if math.hypot(sx - ex, sy - ey) >= safe_r + 0.5:
                survivors.append({
                    "id": sid,
                    "x": sx,
                    "y": sy,
                    "home_x": sx,
                    "home_y": sy,
                    "signature": sig,
                    "discovered": False,
                    "discovered_step": None,
                    "status": "hidden",
                    "triage_level": t_lvl,
                    "health_pct": t_hp,
                    "drain_per_step": t_drain,
                    "assigned_robot_id": None,
                    "carrier_robot_id": None,
                    "rescued_step": None,
                    "discovered_by_team": None,
                    "rescued_by_team": None,
                })
    if num_survivors is not None and custom_survivors is not None:
        target_s = int(np.clip(num_survivors, 0, 6))
        survivors = survivors[:target_s]
        extra_pts = [
            (round(lim * 0.72, 2), round(lim * 0.62, 2)),
            (round(lim * 0.64, 2), round(-lim * 0.68, 2)),
            (round(-lim * 0.18, 2), round(lim * 0.75, 2)),
            (round(-lim * 0.62, 2), round(-lim * 0.62, 2)),
            (round(lim * 0.16, 2), round(-lim * 0.78, 2)),
            (round(-lim * 0.68, 2), round(lim * 0.58, 2)),
        ]
        while len(survivors) < target_s:
            k = len(survivors)
            ex_x, ex_y = _nudge_accessible(extra_pts[k % len(extra_pts)][0], extra_pts[k % len(extra_pts)][1], avoid_door=True)
            t_lvl, t_hp, t_drain = triage_defaults[k % len(triage_defaults)]
            survivors.append({
                "id": f"SURV-{k + 1}",
                "x": ex_x, "y": ex_y, "home_x": ex_x, "home_y": ex_y,
                "signature": "Thermal / Acoustic Signature",
                "discovered": False, "discovered_step": None, "status": "hidden",
                "triage_level": t_lvl, "health_pct": t_hp, "drain_per_step": t_drain,
                "assigned_robot_id": None, "carrier_robot_id": None, "rescued_step": None,
                "discovered_by_team": None, "rescued_by_team": None,
            })

    hazards: List[Dict[str, Any]] = []
    target_h = None if num_hazards is None else int(np.clip(num_hazards, 0, 4))
    if custom_hazards:
        for idx, item in enumerate(custom_hazards[: (target_h if target_h is not None else 4)]):
            hx = float(np.clip(float(item.get("x", 0.0)), -lim, lim))
            hy = float(np.clip(float(item.get("y", 0.0)), -lim, lim))
            max_haz_r = max(1.50, round(half_size_m * 0.045, 2))
            raw_r = float(item.get("base_radius_m", item.get("radius_m", 0.45)))
            base_r = float(np.clip(raw_r, 0.30, max_haz_r))
            hazards.append({
                "id": str(item.get("id") or f"HAZ-{idx + 1}"),
                "x": round(hx, 2),
                "y": round(hy, 2),
                "kind": "fire" if item.get("is_fire") else "gas_plume",
                "is_fire": bool(item.get("is_fire", False)),
                "base_radius_m": round(base_r, 2),
                "radius_m": round(base_r, 2),
                "max_radius_m": round(max(base_r * 1.45, base_r + 0.35), 2),
                "discovered": False,
            })
    haz_defaults = [
        (round(-lim * 0.42, 2), round(-lim * 0.28, 2)),
        (round(lim * 0.32, 2), round(lim * 0.26, 2)),
        (round(-lim * 0.25, 2), round(lim * 0.35, 2)),
        (round(lim * 0.24, 2), round(-lim * 0.36, 2)),
    ]
    want_h = 1 if target_h is None else target_h
    if not custom_hazards or len(hazards) < want_h:
        while len(hazards) < want_h:
            k = len(hazards)
            hx, hy = haz_defaults[k % len(haz_defaults)]
            if math.hypot(hx - ex, hy - ey) < safe_r + 0.8 or (dynamic_xy and math.hypot(hx - dynamic_xy[0], hy - dynamic_xy[1]) < 2.5):
                hx = round(-lim * 0.05 + k * 1.4, 2)
                hy = round(lim * 0.25 - k * 1.1, 2)
            hx, hy = _nudge_accessible(hx, hy, avoid_door=True)
            hazards.append({
                "id": f"HAZ-{k + 1}",
                "x": hx,
                "y": hy,
                "kind": "gas_plume",
                "base_radius_m": 0.45,
                "radius_m": 0.45,
                "max_radius_m": 0.90,
                "discovered": False,
            })

    return survivors, hazards


def _path_distance_m(waypoints: List[List[float]]) -> float:
    if len(waypoints) < 2:
        return 0.0
    total = 0.0
    for k in range(1, len(waypoints)):
        total += math.hypot(
            float(waypoints[k][0]) - float(waypoints[k - 1][0]),
            float(waypoints[k][1]) - float(waypoints[k - 1][1]),
        )
    return round(total, 1)


def _compute_astar_rescue_path(
    masked_grid: np.ndarray,
    masked_sem: np.ndarray,
    world_half: float,
    resolution: float,
    start_xy: Tuple[float, float],
    goal_xy: Tuple[float, float],
    no_go_zones: Optional[List[Dict[str, Any]]] = None,
    max_expansions: int = 12000,
    heuristic_weight: float = 1.40,
) -> List[List[float]]:
    n = masked_grid.shape[0]
    if n < 3 or resolution <= 0.0:
        return []

    def to_idx(x: float, y: float) -> Tuple[int, int]:
        c = int(np.clip(math.floor((x + world_half) / resolution), 0, n - 1))
        r = int(np.clip(math.floor((y + world_half) / resolution), 0, n - 1))
        return r, c

    def to_xy(r: int, c: int) -> List[float]:
        x = -world_half + (c + 0.5) * resolution
        y = -world_half + (r + 0.5) * resolution
        return [round(float(x), 2), round(float(y), 2)]

    blocked = (
        (masked_grid >= int(OCCUPIED))
        | (masked_sem == int(SEMANTIC_WALL))
        | (masked_sem == int(SEMANTIC_STATIC_OBSTACLE))
        | (masked_sem == int(SEMANTIC_DYNAMIC_OBSTACLE))
    )

    cost_arr = np.where(masked_grid == int(FREE), 1.0, 1.55).astype(np.float32)

    # 1-cell soft wall-clearance halo keeps rescue routes centered down corridors without sealing doorways
    if np.any(blocked):
        padded = np.pad(blocked, 1, mode="constant", constant_values=False)
        near_wall = (
            padded[:-2, :-2] | padded[:-2, 1:-1] | padded[:-2, 2:]
            | padded[1:-1, :-2] | padded[1:-1, 1:-1] | padded[1:-1, 2:]
            | padded[2:, :-2] | padded[2:, 1:-1] | padded[2:, 2:]
        )
        cost_arr[near_wall & ~blocked] += 5.5

    cost_arr[masked_sem == int(SEMANTIC_HAZARD)] = np.maximum(
        cost_arr[masked_sem == int(SEMANTIC_HAZARD)], 14.0
    )

    if no_go_zones:
        xs = -world_half + (np.arange(n, dtype=np.float32) + 0.5) * resolution
        ys = -world_half + (np.arange(n, dtype=np.float32) + 0.5) * resolution
        xx, yy = np.meshgrid(xs, ys)
        for ng in no_go_zones:
            ngx, ngy = float(ng["x"]), float(ng["y"])
            ngr = float(ng.get("radius_m", 1.8))
            cost_arr[np.hypot(xx - ngx, yy - ngy) <= ngr] += 24.0

    cost_arr[blocked] = np.inf

    def snap_walkable(r0: int, c0: int, max_rad: int = 8) -> Tuple[int, int]:
        if not blocked[r0, c0]:
            return r0, c0
        best: Optional[Tuple[int, int]] = None
        best_d2 = 10**9
        for rad in range(1, max_rad + 1):
            for r in range(max(0, r0 - rad), min(n, r0 + rad + 1)):
                for c in range(max(0, c0 - rad), min(n, c0 + rad + 1)):
                    if not blocked[r, c]:
                        d2 = (r - r0) ** 2 + (c - c0) ** 2
                        if d2 < best_d2:
                            best_d2 = d2
                            best = (r, c)
            if best is not None:
                return best
        return r0, c0

    sr, sc = snap_walkable(*to_idx(start_xy[0], start_xy[1]))
    gr, gc = snap_walkable(*to_idx(goal_xy[0], goal_xy[1]))

    if (sr, sc) == (gr, gc):
        return [
            [round(float(start_xy[0]), 2), round(float(start_xy[1]), 2)],
            [round(float(goal_xy[0]), 2), round(float(goal_xy[1]), 2)],
        ]

    cost_arr[sr, sc] = 1.0
    cost_arr[gr, gc] = 1.0
    cost_flat = cost_arr.ravel().tolist()
    inf = float("inf")

    start_k = sr * n + sc
    goal_k = gr * n + gc
    open_heap: List[Tuple[float, float, int]] = [(math.hypot(gr - sr, gc - sc) * heuristic_weight, 0.0, start_k)]
    came_from: Dict[int, int] = {}
    g_score: Dict[int, float] = {start_k: 0.0}
    closed: set = set()

    neighbors = (
        (-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
        (-1, -1, 1.4142), (-1, 1, 1.4142), (1, -1, 1.4142), (1, 1, 1.4142),
    )

    expansions = 0
    best_node = start_k
    best_h = math.hypot(gr - sr, gc - sc)

    while open_heap and expansions < max_expansions:
        _, cur_g, current = heapq.heappop(open_heap)
        if current in closed:
            continue
        closed.add(current)
        expansions += 1

        cr, cc = divmod(current, n)
        cur_h = math.hypot(gr - cr, gc - cc)
        if cur_h < best_h:
            best_h = cur_h
            best_node = current

        if current == goal_k:
            path_rc = [(cr, cc)]
            cur = current
            while cur in came_from:
                cur = came_from[cur]
                path_rc.append((cur // n, cur % n))
            path_rc.reverse()
            sampled = [to_xy(r, c) for idx, (r, c) in enumerate(path_rc) if idx % 2 == 0 or idx == len(path_rc) - 1]
            if sampled:
                sampled[0] = [round(float(start_xy[0]), 2), round(float(start_xy[1]), 2)]
                sampled[-1] = [round(float(goal_xy[0]), 2), round(float(goal_xy[1]), 2)]
            return sampled

        for dr, dc, step_d in neighbors:
            nr, nc = cr + dr, cc + dc
            if nr < 0 or nr >= n or nc < 0 or nc >= n:
                continue
            nxt = nr * n + nc
            if nxt in closed:
                continue
            c_cost = cost_flat[nxt]
            if c_cost == inf:
                continue
            if dr != 0 and dc != 0:
                if cost_flat[cr * n + nc] == inf or cost_flat[nr * n + cc] == inf:
                    continue
            tentative = cur_g + step_d * c_cost
            prev_g = g_score.get(nxt)
            if prev_g is None or tentative < prev_g:
                came_from[nxt] = current
                g_score[nxt] = tentative
                h = math.hypot(gr - nr, gc - nc) * heuristic_weight
                heapq.heappush(open_heap, (tentative + h, tentative, nxt))

    # Partial-path fallback: route toward the closest reachable node instead of returning []
    if best_node != start_k and best_node in came_from:
        path_rc = [(best_node // n, best_node % n)]
        cur = best_node
        while cur in came_from:
            cur = came_from[cur]
            path_rc.append((cur // n, cur % n))
        if len(path_rc) >= 3:
            path_rc.reverse()
            sampled = [to_xy(r, c) for idx, (r, c) in enumerate(path_rc) if idx % 2 == 0 or idx == len(path_rc) - 1]
            if sampled:
                sampled[0] = [round(float(start_xy[0]), 2), round(float(start_xy[1]), 2)]
            return sampled

    return []


def simulate_2d_rays(
    robot_xy: np.ndarray,
    yaw_rad: float,
    wall_segments: List[Dict[str, Any]],
    dynamic_xy: Optional[List[float]] = None,
    hazards: Optional[List[Dict[str, Any]]] = None,
    dynamic_half_w: float = 0.25,
    max_range_m: float = 6.0,
    num_rays: int = 36,
):
    return fast_raycast_segments(
        origin_xy=robot_xy,
        yaw_rad=yaw_rad,
        wall_segments=wall_segments,
        max_range_m=max_range_m,
        num_rays=num_rays,
        dynamic_xy=dynamic_xy,
        hazards=hazards,
        sem_wall=int(SEMANTIC_WALL),
        sem_static_obs=int(SEMANTIC_STATIC_OBSTACLE),
        sem_dyn=int(SEMANTIC_DYNAMIC_OBSTACLE),
        sem_hazard=int(SEMANTIC_HAZARD),
    )




def _closed_bunker_segs(
    cx: float,
    cy: float,
    w: float,
    d: float,
    kind: str = "wall",
    thick: float = 0.22,
) -> List[WallSegmentSpec]:
    hw, hd = w * 0.5, d * 0.5
    return [
        WallSegmentSpec(x1=_snap(cx - hw), y1=_snap(cy + hd), x2=_snap(cx + hw), y2=_snap(cy + hd), thickness=thick, kind=kind),
        WallSegmentSpec(x1=_snap(cx - hw), y1=_snap(cy - hd), x2=_snap(cx + hw), y2=_snap(cy - hd), thickness=thick, kind=kind),
        WallSegmentSpec(x1=_snap(cx - hw), y1=_snap(cy - hd), x2=_snap(cx - hw), y2=_snap(cy + hd), thickness=thick, kind=kind),
        WallSegmentSpec(x1=_snap(cx + hw), y1=_snap(cy - hd), x2=_snap(cx + hw), y2=_snap(cy + hd), thickness=thick, kind=kind),
    ]


def _room_with_door(
    cx: float,
    cy: float,
    w: float,
    d: float,
    door_side: str = "south",
    door_w: float = 2.2,
    thick: float = 0.24,
) -> List[WallSegmentSpec]:
    """Build a 4-walled architectural room with a guaranteed navigable doorway on door_side."""
    hw, hd = w * 0.5, d * 0.5
    x0, x1 = round(cx - hw, 2), round(cx + hw, 2)
    y0, y1 = round(cy - hd, 2), round(cy + hd, 2)
    dw = min(door_w, max(1.4, (w if door_side in ("north", "south") else d) * 0.52))
    hdw = dw * 0.5
    segs: List[WallSegmentSpec] = []

    def add_h(y: float, has_door: bool) -> None:
        if not has_door:
            segs.append(WallSegmentSpec(x1=x0, y1=y, x2=x1, y2=y, thickness=thick, kind="wall"))
        else:
            if cx - hdw - x0 >= 0.4:
                segs.append(WallSegmentSpec(x1=x0, y1=y, x2=round(cx - hdw, 2), y2=y, thickness=thick, kind="wall"))
            if x1 - (cx + hdw) >= 0.4:
                segs.append(WallSegmentSpec(x1=round(cx + hdw, 2), y1=y, x2=x1, y2=y, thickness=thick, kind="wall"))

    def add_v(x: float, has_door: bool) -> None:
        if not has_door:
            segs.append(WallSegmentSpec(x1=x, y1=y0, x2=x, y2=y1, thickness=thick, kind="wall"))
        else:
            if cy - hdw - y0 >= 0.4:
                segs.append(WallSegmentSpec(x1=x, y1=y0, x2=x, y2=round(cy - hdw, 2), thickness=thick, kind="wall"))
            if y1 - (cy + hdw) >= 0.4:
                segs.append(WallSegmentSpec(x1=x, y1=round(cy + hdw, 2), x2=x, y2=y1, thickness=thick, kind="wall"))

    add_h(y1, door_side == "north")
    add_h(y0, door_side == "south")
    add_v(x0, door_side == "west")
    add_v(x1, door_side == "east")
    return segs


def _procedural_fallback_spec(
    prompt: str,
    half_size_m: float,
    entrance_edge: str,
    entrance_offset_m: float,
) -> GeneratedArenaSpec:
    """Generate coherent, navigable architectural floorplans tailored to the user's prompt."""
    h = float(half_size_m)
    lim = round(h * 0.88, 2)
    r = lambda v: round(float(v), 2)
    p = (prompt or "").strip().lower()
    door_w = max(2.0, round(h * 0.17, 2))
    walls: List[WallSegmentSpec] = []

    # 1) HOSPITAL / MEDICAL TRIAGE WING
    if any(k in p for k in ("hospital", "medical", "clinic", "ward", "triage", "icu")):
        rw = round(lim * 0.54, 2)
        rd = round(lim * 0.46, 2)
        y_n = round(lim * 0.62, 2)
        y_s = round(-lim * 0.62, 2)
        xs = [round(-lim * 0.58, 2), 0.0, round(lim * 0.58, 2)]
        # 3 North ICU wards + 3 South trauma wards opening onto the central spine corridor
        for cx in xs:
            walls.extend(_room_with_door(cx, y_n, rw, rd, door_side="south", door_w=door_w))
            walls.extend(_room_with_door(cx, y_s, rw, rd, door_side="north", door_w=door_w))
        # Central nurses' triage island & stretcher obstacles
        walls.extend([
            WallSegmentSpec(x1=r(-lim * 0.14), y1=r(lim * 0.08), x2=r(lim * 0.14), y2=r(lim * 0.08), thickness=0.28, kind="obstacle"),
            WallSegmentSpec(x1=r(-lim * 0.14), y1=r(-lim * 0.08), x2=r(lim * 0.14), y2=r(-lim * 0.08), thickness=0.28, kind="obstacle"),
        ])
        # Sealed bio-quarantine vault on far east
        walls.extend(_closed_bunker_segs(r(lim * 0.78), 0.0, r(max(1.8, lim * 0.18)), r(max(1.8, lim * 0.22)), kind="wall", thick=0.22))
        return GeneratedArenaSpec(
            title="St. Jude Medical & Triage Wing",
            rationale=f"6-ward hospital floorplan ({h*2:.0f}m×{h*2:.0f}m) with wide central spine corridor, nurses' station island, sealed bio-vault, and survivors inside deep ICU/trauma wards.",
            dynamic_obstacle_xy=[r(lim * 0.34), 0.0],
            walls=walls,
            custom_survivors=[
                {"id": "SURV-1", "x": xs[2], "y": y_n, "signature": "ICU Ward A Thermal"},
                {"id": "SURV-2", "x": xs[2], "y": y_s, "signature": "Trauma Ward B Acoustic"},
                {"id": "SURV-3", "x": xs[0], "y": y_n, "signature": "Triage Bay Thermal"},
            ],
            custom_hazards=[
                {"id": "HAZ-1", "x": r(-lim * 0.24), "y": r(-lim * 0.12), "base_radius_m": 0.50},
            ],
        )

    # 2) LOGISTICS WAREHOUSE & RACKING FACILITY
    if any(k in p for k in ("warehouse", "factory", "storage", "industrial", "depot", "logistics", "rack")):
        # 4 long parallel pallet racking rows with central cross-aisle
        rack_ys = [r(lim * 0.64), r(lim * 0.24), r(-lim * 0.24), r(-lim * 0.64)]
        for ry in rack_ys:
            walls.append(WallSegmentSpec(x1=r(-lim * 0.68), y1=ry, x2=r(-lim * 0.14), y2=ry, thickness=0.30, kind="obstacle"))
            walls.append(WallSegmentSpec(x1=r(lim * 0.14), y1=ry, x2=r(lim * 0.68), y2=ry, thickness=0.30, kind="obstacle"))
        # Supervisor office (NE) + receiving office (SW) with doorways
        walls.extend(_room_with_door(r(lim * 0.68), r(lim * 0.68), r(lim * 0.38), r(lim * 0.34), door_side="west", door_w=door_w))
        walls.extend(_room_with_door(r(-lim * 0.68), r(-lim * 0.68), r(lim * 0.38), r(lim * 0.34), door_side="east", door_w=door_w))
        # Sealed cold-storage chamber (SE)
        walls.extend(_closed_bunker_segs(r(lim * 0.68), r(-lim * 0.68), r(max(2.0, lim * 0.26)), r(max(1.8, lim * 0.22)), kind="wall", thick=0.24))
        return GeneratedArenaSpec(
            title="Automated Logistics Warehouse & Racking Hub",
            rationale=f"Industrial warehouse ({h*2:.0f}m×{h*2:.0f}m) with 4 parallel pallet-racking aisles, wide central cross-aisle, supervisor offices, sealed cold-storage vault, and patrolling forklift.",
            dynamic_obstacle_xy=[0.0, r(-lim * 0.05)],
            walls=walls,
            custom_survivors=[
                {"id": "SURV-1", "x": r(lim * 0.68), "y": r(lim * 0.68), "signature": "Supervisor Office Beacon"},
                {"id": "SURV-2", "x": r(lim * 0.42), "y": r(-lim * 0.44), "signature": "Aisle 4 Thermal"},
                {"id": "SURV-3", "x": r(-lim * 0.42), "y": r(lim * 0.44), "signature": "Aisle 1 Acoustic"},
            ],
            custom_hazards=[
                {"id": "HAZ-1", "x": r(-lim * 0.10), "y": r(lim * 0.42), "base_radius_m": 0.55},
            ],
        )

    # 3) COLLAPSED URBAN BLOCK / EARTHQUAKE DISASTER ZONE
    if any(k in p for k in ("disaster", "collapse", "earthquake", "urban", "city", "street", "ruins")):
        # 4 corner city buildings around a wide central cross-avenue intersection
        bw, bd = r(lim * 0.62), r(lim * 0.62)
        off = r(lim * 0.52)
        walls.extend(_room_with_door(-off, off, bw, bd, door_side="east", door_w=door_w + 0.3))
        walls.extend(_room_with_door(off, off, bw, bd, door_side="south", door_w=door_w + 0.3))
        walls.extend(_room_with_door(-off, -off, bw, bd, door_side="north", door_w=door_w + 0.3))
        walls.extend(_room_with_door(off, -off, bw, bd, door_side="west", door_w=door_w + 0.3))
        # Collapsed stairwell shafts (sealed) inside NW and SE blocks
        walls.extend(_closed_bunker_segs(r(-off - lim * 0.12), r(off + lim * 0.12), r(max(1.6, lim * 0.16)), r(max(1.6, lim * 0.16)), kind="wall", thick=0.22))
        walls.extend(_closed_bunker_segs(r(off + lim * 0.12), r(-off - lim * 0.12), r(max(1.6, lim * 0.16)), r(max(1.6, lim * 0.16)), kind="wall", thick=0.22))
        # Scattered street rubble barricades
        walls.extend([
            WallSegmentSpec(x1=r(-lim * 0.12), y1=r(lim * 0.36), x2=r(lim * 0.08), y2=r(lim * 0.36), thickness=0.30, kind="obstacle"),
            WallSegmentSpec(x1=r(lim * 0.28), y1=r(-lim * 0.08), x2=r(lim * 0.28), y2=r(lim * 0.12), thickness=0.30, kind="obstacle"),
            WallSegmentSpec(x1=r(-lim * 0.08), y1=r(-lim * 0.42), x2=r(lim * 0.12), y2=r(-lim * 0.42), thickness=0.30, kind="obstacle"),
        ])
        return GeneratedArenaSpec(
            title="Seismic Urban Collapse & Cross-Avenue Block",
            rationale=f"4-building urban disaster block ({h*2:.0f}m×{h*2:.0f}m) with breached street entrances, collapsed sealed stairwell shafts, rubble barricades, and ruptured gas main.",
            dynamic_obstacle_xy=[0.0, r(lim * 0.04)],
            walls=walls,
            custom_survivors=[
                {"id": "SURV-1", "x": off, "y": off, "signature": "NE Apartment Thermal"},
                {"id": "SURV-2", "x": off, "y": -off, "signature": "SE Storefront Acoustic"},
                {"id": "SURV-3", "x": -off, "y": -off, "signature": "SW Lobby Thermal"},
            ],
            custom_hazards=[
                {"id": "HAZ-1", "x": r(-lim * 0.12), "y": r(-lim * 0.14), "base_radius_m": 0.55},
            ],
        )

    # 4) UNDERGROUND METRO / SUBWAY CONCOURSE
    if any(k in p for k in ("subway", "metro", "station", "tunnel", "underground")):
        # Twin horizontal concourse dividers with wide platform transfer gates
        for y_div in (r(lim * 0.40), r(-lim * 0.40)):
            walls.extend([
                WallSegmentSpec(x1=r(-lim * 0.88), y1=y_div, x2=r(-lim * 0.36), y2=y_div, thickness=0.24, kind="wall"),
                WallSegmentSpec(x1=r(-lim * 0.14), y1=y_div, x2=r(lim * 0.24), y2=y_div, thickness=0.24, kind="wall"),
                WallSegmentSpec(x1=r(lim * 0.46), y1=y_div, x2=r(lim * 0.88), y2=y_div, thickness=0.24, kind="wall"),
            ])
        # Structural concourse pillars down the central track/mezzanine
        for px in (r(-lim * 0.48), r(-lim * 0.08), r(lim * 0.32), r(lim * 0.68)):
            walls.append(WallSegmentSpec(x1=px, y1=r(-lim * 0.07), x2=px, y2=r(lim * 0.07), thickness=0.34, kind="obstacle"))
        # Ticket booth & sealed electrical substation
        walls.extend(_room_with_door(r(-lim * 0.64), r(lim * 0.68), r(lim * 0.34), r(lim * 0.30), door_side="east", door_w=door_w))
        walls.extend(_closed_bunker_segs(r(lim * 0.66), r(-lim * 0.68), r(max(1.8, lim * 0.22)), r(max(1.6, lim * 0.20)), kind="wall", thick=0.22))
        return GeneratedArenaSpec(
            title="Underground Metro Concourse & Twin Platforms",
            rationale=f"Subway station layout ({h*2:.0f}m×{h*2:.0f}m) with north/south platforms, wide transfer gates, structural pillars, ticket office, sealed substation, and rail maintenance cart.",
            dynamic_obstacle_xy=[r(lim * 0.12), 0.0],
            walls=walls,
            custom_survivors=[
                {"id": "SURV-1", "x": r(lim * 0.68), "y": r(lim * 0.68), "signature": "North Platform Thermal"},
                {"id": "SURV-2", "x": r(-lim * 0.62), "y": r(-lim * 0.68), "signature": "South Platform Acoustic"},
                {"id": "SURV-3", "x": r(lim * 0.08), "y": r(lim * 0.68), "signature": "Mezzanine Thermal"},
            ],
            custom_hazards=[
                {"id": "HAZ-1", "x": r(lim * 0.16), "y": r(-lim * 0.66), "base_radius_m": 0.50},
            ],
        )

    # 5) CORPORATE OFFICE & SERVER CAMPUS
    if any(k in p for k in ("office", "campus", "lab", "research", "school", "building", "floorplan")):
        # Ring corridor around a central glass atrium + 4 perimeter suites + locked server vault
        sw, sd = r(lim * 0.44), r(lim * 0.36)
        walls.extend(_room_with_door(r(-lim * 0.58), r(lim * 0.66), sw, sd, door_side="south", door_w=door_w))
        walls.extend(_room_with_door(r(lim * 0.58), r(lim * 0.66), sw, sd, door_side="south", door_w=door_w))
        walls.extend(_room_with_door(r(-lim * 0.58), r(-lim * 0.66), sw, sd, door_side="north", door_w=door_w))
        walls.extend(_room_with_door(r(lim * 0.58), r(-lim * 0.66), sw, sd, door_side="north", door_w=door_w))
        # Central open atrium with east/west doors
        walls.extend(_room_with_door(0.0, 0.0, r(lim * 0.48), r(lim * 0.44), door_side="west", door_w=door_w + 0.4))
        # Locked server vault (far east)
        walls.extend(_closed_bunker_segs(r(lim * 0.68), 0.0, r(max(1.8, lim * 0.22)), r(max(1.8, lim * 0.24)), kind="wall", thick=0.22))
        return GeneratedArenaSpec(
            title="Research Lab & Ring-Corridor Office Campus",
            rationale=f"Architectural office campus ({h*2:.0f}m×{h*2:.0f}m) with ring corridor, 4 corner suites, central atrium, and sealed server vault.",
            dynamic_obstacle_xy=[r(lim * 0.36), r(-lim * 0.26)],
            walls=walls,
            custom_survivors=[
                {"id": "SURV-1", "x": r(lim * 0.58), "y": r(lim * 0.66), "signature": "NE Lab Thermal"},
                {"id": "SURV-2", "x": r(lim * 0.58), "y": r(-lim * 0.66), "signature": "SE Conference Acoustic"},
                {"id": "SURV-3", "x": 0.0, "y": 0.0, "signature": "Central Atrium Thermal"},
            ],
            custom_hazards=[
                {"id": "HAZ-1", "x": r(-lim * 0.26), "y": r(-lim * 0.34), "base_radius_m": 0.45},
            ],
        )

    # 6) DEFAULT: FORTIFIED BATTLEFIELD & BUNKER COMPLEX
    b_w = round(max(2.2, lim * 0.24), 2)
    b_d = round(max(2.0, lim * 0.21), 2)
    c1 = round(-lim * 0.56, 2)
    c2 = round(-lim * 0.14, 2)
    c3 = round(lim * 0.28, 2)
    c4 = round(lim * 0.68, 2)
    r_hi = round(lim * 0.56, 2)
    r_lo = round(-lim * 0.56, 2)

    walls.extend([
        WallSegmentSpec(x1=c1, y1=-lim, x2=c1, y2=round(-lim * 0.34, 2), thickness=0.24, kind="wall"),
        WallSegmentSpec(x1=c1, y1=round(-lim * 0.12, 2), x2=c1, y2=round(lim * 0.12, 2), thickness=0.24, kind="wall"),
        WallSegmentSpec(x1=c1, y1=round(lim * 0.34, 2), x2=c1, y2=lim, thickness=0.24, kind="wall"),
        WallSegmentSpec(x1=-lim, y1=r_hi, x2=round(c1 - lim * 0.14, 2), y2=r_hi, thickness=0.24, kind="wall"),
        WallSegmentSpec(x1=-lim, y1=r_lo, x2=round(c1 - lim * 0.14, 2), y2=r_lo, thickness=0.24, kind="wall"),
        WallSegmentSpec(x1=c2, y1=round(-lim * 0.82, 2), x2=c2, y2=round(-lim * 0.22, 2), thickness=0.24, kind="wall"),
        WallSegmentSpec(x1=c2, y1=round(lim * 0.22, 2), x2=c2, y2=round(lim * 0.82, 2), thickness=0.24, kind="wall"),
        WallSegmentSpec(x1=round(c1 + lim * 0.14, 2), y1=r_hi, x2=round(c2 - lim * 0.12, 2), y2=r_hi, thickness=0.24, kind="wall"),
        WallSegmentSpec(x1=round(c1 + lim * 0.14, 2), y1=r_lo, x2=round(c2 - lim * 0.12, 2), y2=r_lo, thickness=0.24, kind="wall"),
    ])

    walls.extend(_closed_bunker_segs(round(lim * 0.07, 2), round(lim * 0.42, 2), b_w, b_d, kind="wall", thick=0.22))
    walls.extend(_closed_bunker_segs(round(lim * 0.07, 2), round(-lim * 0.42, 2), b_w, b_d, kind="wall", thick=0.22))
    walls.extend(_closed_bunker_segs(round(lim * 0.48, 2), round(lim * 0.44, 2), b_w, b_d, kind="wall", thick=0.22))
    walls.extend(_closed_bunker_segs(round(lim * 0.48, 2), round(-lim * 0.44, 2), b_w * 0.9, b_d * 0.9, kind="wall", thick=0.22))

    walls.extend([
        WallSegmentSpec(x1=c3, y1=round(-lim * 0.78, 2), x2=c3, y2=round(-lim * 0.22, 2), thickness=0.24, kind="wall"),
        WallSegmentSpec(x1=c3, y1=round(lim * 0.22, 2), x2=c3, y2=round(lim * 0.78, 2), thickness=0.24, kind="wall"),
        WallSegmentSpec(x1=round(c2 + lim * 0.12, 2), y1=0.0, x2=round(c3 - lim * 0.14, 2), y2=0.0, thickness=0.24, kind="wall"),
        WallSegmentSpec(x1=round(c4 - lim * 0.10, 2), y1=round(-lim * 0.16, 2), x2=round(c4 + lim * 0.10, 2), y2=round(-lim * 0.16, 2), thickness=0.28, kind="obstacle"),
        WallSegmentSpec(x1=round(c4 - lim * 0.10, 2), y1=round(lim * 0.16, 2), x2=round(c4 + lim * 0.10, 2), y2=round(lim * 0.16, 2), thickness=0.28, kind="obstacle"),
        WallSegmentSpec(x1=round(c4 - lim * 0.08, 2), y1=round(-lim * 0.62, 2), x2=round(c4 + lim * 0.08, 2), y2=round(-lim * 0.62, 2), thickness=0.28, kind="obstacle"),
        WallSegmentSpec(x1=round(c4 - lim * 0.08, 2), y1=round(lim * 0.62, 2), x2=round(c4 + lim * 0.08, 2), y2=round(lim * 0.62, 2), thickness=0.28, kind="obstacle"),
    ])

    return GeneratedArenaSpec(
        title="Fortified Battlefield & Bunker Complex",
        rationale=f"Multi-sector architectural compound ({h*2:.1f}m × {h*2:.1f}m) with {len(walls)} wall/bunker/rubble segments, sealed 4-wall enclosures reported as inaccessible, and {entrance_edge.upper()} entry.",
        dynamic_obstacle_xy=[round(lim * 0.38, 2), round(-lim * 0.08, 2)],
        walls=walls,
    )






def _render_history_svg(history: List[Dict[str, Any]], target_cov: float = 95.0) -> str:
    w, h = 680, 200
    pad_l, pad_r, pad_t, pad_b = 44, 18, 16, 28
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b
    gy = pad_t + ph * (1.0 - max(0.0, min(100.0, target_cov)) / 100.0)

    if len(history) < 2:
        return (
            f'<svg viewBox="0 0 {w} {h}" width="100%" height="200" xmlns="http://www.w3.org/2000/svg">'
            f'<rect width="{w}" height="{h}" rx="10" fill="#050811" stroke="#1e293b"/>'
            f'<text x="60" y="104" fill="#94a3b8" font-family="Segoe UI, sans-serif" font-size="13">Insufficient frames recorded for curve plot</text>'
            f'</svg>'
        )

    def poly(key: str) -> str:
        pts = []
        for idx, item in enumerate(history):
            x = pad_l + (idx / max(1, len(history) - 1)) * pw
            val = max(0.0, min(100.0, float(item.get(key, 0.0))))
            y = pad_t + ph * (1.0 - val / 100.0)
            pts.append(f"{x:.1f},{y:.1f}")
        return " ".join(pts)

    cov_pts = poly("coverage")
    reach_pts = poly("reachable_cov")
    solo_pts = poly("mean_rover_cov")
    s0 = history[0].get("step", 0)
    s1 = history[-1].get("step", len(history))

    return (
        f'<svg viewBox="0 0 {w} {h}" width="100%" height="200" xmlns="http://www.w3.org/2000/svg">'
        f'<rect width="{w}" height="{h}" rx="10" fill="#050811" stroke="#1e293b"/>'
        f'<line x1="{pad_l}" y1="{pad_t}" x2="{w - pad_r}" y2="{pad_t}" stroke="#1e293b" stroke-width="1"/>'
        f'<line x1="{pad_l}" y1="{pad_t + ph * 0.5:.1f}" x2="{w - pad_r}" y2="{pad_t + ph * 0.5:.1f}" stroke="#1e293b" stroke-width="1"/>'
        f'<line x1="{pad_l}" y1="{pad_t + ph}" x2="{w - pad_r}" y2="{pad_t + ph}" stroke="#1e293b" stroke-width="1"/>'
        f'<line x1="{pad_l}" y1="{gy:.1f}" x2="{w - pad_r}" y2="{gy:.1f}" stroke="#fbbf24" stroke-dasharray="4 4" stroke-width="1.2"/>'
        f'<polyline fill="none" stroke="#a78bfa" stroke-width="2" points="{solo_pts}"/>'
        f'<polyline fill="none" stroke="#34d399" stroke-width="2" stroke-dasharray="4 3" points="{reach_pts}"/>'
        f'<polyline fill="none" stroke="#38bdf8" stroke-width="2.4" points="{cov_pts}"/>'
        f'<text x="8" y="{pad_t + 4}" fill="#94a3b8" font-family="Segoe UI, sans-serif" font-size="10">100%</text>'
        f'<text x="12" y="{pad_t + ph * 0.5 + 4:.1f}" fill="#94a3b8" font-family="Segoe UI, sans-serif" font-size="10">50%</text>'
        f'<text x="16" y="{pad_t + ph + 4}" fill="#94a3b8" font-family="Segoe UI, sans-serif" font-size="10">0%</text>'
        f'<text x="{pad_l}" y="{h - 8}" fill="#94a3b8" font-family="Segoe UI, sans-serif" font-size="10">Step {s0}</text>'
        f'<text x="{w - pad_r - 55}" y="{h - 8}" fill="#94a3b8" font-family="Segoe UI, sans-serif" font-size="10">Step {s1}</text>'
        f'</svg>'
    )


def _render_recording_to_mp4(recording: Dict[str, Any], out_path: str, fps: int = 12) -> int:
    """Render a SWARM-X mission recording dict to a crisp 760x800 HUD-annotated MP4 via OpenCV."""
    import cv2

    frames = recording.get("frames") or []
    if not frames:
        raise ValueError("Recording contains no frames to export.")

    size = 760
    hud_h = 56
    canvas_h = size + hud_h
    pad = 24
    wh = float(recording.get("half_size_m", 16.75))
    arena_h = float(recording.get("arena_half_size_m", 15.0))
    span = wh * 2.0
    scale = (size - 2 * pad) / max(1e-6, span)
    ent = recording.get("entrance") or {"edge": "west", "offset_m": 0.0, "bay_depth_m": 1.4, "bay_width_m": 2.8, "door_width_m": 2.2}
    walls = recording.get("ground_truth_walls") or []
    nogo_zones = recording.get("no_go_zones") or []
    scenario = str(recording.get("scenario", "SWARM-X Mission"))[:42]

    def to_px(wx: float, wy: float) -> Tuple[int, int]:
        px = int(round(pad + (wx + wh) * scale))
        py = int(round(hud_h + pad + (wh - wy) * scale))
        return px, py

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(out_path, fourcc, float(fps), (size, canvas_h))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open OpenCV VideoWriter for {out_path}")

    try:
        for fr in frames:
            img = np.zeros((canvas_h, size, 3), dtype=np.uint8)
            img[:, :] = (17, 10, 7)  # Deep dark slate (BGR)
            cv2.rectangle(img, (0, 0), (size, hud_h), (28, 17, 11), -1)
            cv2.line(img, (0, hud_h - 1), (size, hud_h - 1), (59, 41, 30), 1)

            # Explored grid cells (supports compact base64 or legacy nested list)
            g_arr = None
            g_b64 = fr.get("grid_b64")
            if isinstance(g_b64, str) and g_b64:
                n_g = int(fr.get("num_cells") or recording.get("num_cells") or 0)
                if n_g > 0:
                    raw = np.frombuffer(base64.b64decode(g_b64), dtype=np.uint8)
                    if raw.size == n_g * n_g:
                        g_arr = raw.reshape((n_g, n_g)).astype(np.int16) - 1
            elif fr.get("grid"):
                g_arr = np.asarray(fr.get("grid"), dtype=np.int16)

            if g_arr is not None and g_arr.ndim == 2 and g_arr.shape[0] > 0:
                n_g = g_arr.shape[0]
                cell_img = np.zeros((n_g, n_g, 3), dtype=np.uint8)
                cell_img[:, :] = (17, 10, 7)
                free_m = g_arr == 0
                occ_m = g_arr >= 1
                cell_img[free_m] = (54, 41, 24)
                cell_img[occ_m] = (180, 120, 48)
                # Flip vertically because row=0 is south (-Y)
                cell_img = np.flipud(cell_img)
                grid_px = size - 2 * pad
                resized = cv2.resize(cell_img, (grid_px, grid_px), interpolation=cv2.INTER_NEAREST)
                img[hud_h + pad : hud_h + pad + grid_px, pad : pad + grid_px] = resized

            # Arena perimeter
            p_tl = to_px(-arena_h, arena_h)
            p_br = to_px(arena_h, -arena_h)
            cv2.rectangle(img, p_tl, p_br, (11, 158, 245), 2)

            # Command bay
            bay_d = float(ent.get("bay_depth_m", 1.4))
            bay_w = float(ent.get("bay_width_m", 2.8))
            off = float(ent.get("offset_m", 0.0))
            edge = str(ent.get("edge", "west")).lower()
            if edge == "west":
                b1, b2 = to_px(-arena_h - bay_d, off + bay_w * 0.5), to_px(-arena_h, off - bay_w * 0.5)
            elif edge == "east":
                b1, b2 = to_px(arena_h, off + bay_w * 0.5), to_px(arena_h + bay_d, off - bay_w * 0.5)
            elif edge == "south":
                b1, b2 = to_px(off - bay_w * 0.5, -arena_h), to_px(off + bay_w * 0.5, -arena_h - bay_d)
            else:
                b1, b2 = to_px(off - bay_w * 0.5, arena_h + bay_d), to_px(off + bay_w * 0.5, arena_h)
            cv2.rectangle(img, b1, b2, (248, 189, 56), 2)

            # Subtle walls blueprint + bright discovered walls
            for w in walls:
                pt1 = to_px(float(w["x1"]), float(w["y1"]))
                pt2 = to_px(float(w["x2"]), float(w["y2"]))
                col = (60, 146, 251) if w.get("kind") == "obstacle" else (248, 189, 56)
                cv2.line(img, pt1, pt2, col, max(2, int(round(float(w.get("thickness", 0.24)) * scale))))

            # No-go zones
            for ng in nogo_zones:
                nc = to_px(float(ng["x"]), float(ng["y"]))
                nr = max(8, int(round(float(ng.get("radius_m", 2.0)) * scale)))
                cv2.circle(img, nc, nr, (113, 113, 248), 2)

            # Comms links
            bots = fr.get("robots") or []
            for pair in (fr.get("comms_pairs") or []):
                if len(pair) == 2 and pair[0] < len(bots) and pair[1] < len(bots):
                    a, b = bots[pair[0]], bots[pair[1]]
                    cv2.line(img, to_px(a["x"], a["y"]), to_px(b["x"], b["y"]), (196, 150, 34), 1)

            # A* rescue paths
            for rp in (fr.get("rescue_paths") or []):
                wps = rp.get("waypoints") or []
                for k in range(1, len(wps)):
                    cv2.line(img, to_px(wps[k - 1][0], wps[k - 1][1]), to_px(wps[k][0], wps[k][1]), (153, 211, 52), 2)

            # Hazards
            for hz in (fr.get("hazards") or []):
                if hz.get("discovered") and hz.get("x") is not None:
                    hc = to_px(float(hz["x"]), float(hz["y"]))
                    hr = max(8, int(round(float(hz.get("radius_m", 0.5)) * scale)))
                    cv2.circle(img, hc, hr, (36, 191, 251), 2)

            # Survivors
            for sv in (fr.get("survivors") or []):
                if sv.get("discovered") and sv.get("x") is not None:
                    sc = to_px(float(sv["x"]), float(sv["y"]))
                    s_col = (36, 211, 251) if sv.get("status") == "rescued" else (153, 211, 52)
                    cv2.circle(img, sc, 7, s_col, -1)
                    cv2.circle(img, sc, 11, s_col, 1)
                    cv2.putText(img, str(sv.get("id", "SURV")), (sc[0] + 10, sc[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, s_col, 1, cv2.LINE_AA)

            # Dynamic obstacle
            dyn = fr.get("dynamic_xy")
            if dyn and len(dyn) >= 2:
                dc = to_px(float(dyn[0]), float(dyn[1]))
                cv2.circle(img, dc, 9, (133, 113, 251), -1)

            # Robots
            for b in bots:
                rc = to_px(float(b["x"]), float(b["y"]))
                if not b.get("active"):
                    r_col = (113, 113, 248)
                elif b.get("team") == "alpha":
                    r_col = (248, 189, 56)
                elif b.get("team") == "beta":
                    r_col = (60, 146, 251)
                elif b.get("role") == "relay":
                    r_col = (36, 191, 251)
                elif b.get("unit_class") == "medic":
                    r_col = (153, 211, 52)
                elif b.get("unit_class") == "mapper":
                    r_col = (250, 139, 167)
                else:
                    r_col = (248, 189, 56)

                cv2.circle(img, rc, 7, r_col, -1)
                yaw = float(b.get("yaw", 0.0))
                hx = int(round(rc[0] + 12 * math.cos(yaw)))
                hy = int(round(rc[1] - 12 * math.sin(yaw)))
                cv2.line(img, rc, (hx, hy), (255, 255, 255), 2)
                cv2.putText(img, f"R{b['id']}", (rc[0] + 8, rc[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (235, 240, 248), 1, cv2.LINE_AA)

            # HUD text
            st = int(fr.get("step", 0))
            cov = float(fr.get("coverage", 0.0))
            rcov = float(fr.get("reachable_cov", cov))
            rescued_n = sum(1 for s in (fr.get("survivors") or []) if s.get("status") == "rescued")
            found_n = sum(1 for s in (fr.get("survivors") or []) if s.get("discovered"))
            hud_line1 = f"SWARM-X REPLAY  |  {scenario}"
            hud_line2 = f"Step {st}  |  Cov {cov:.1f}% (Reach {rcov:.1f}%)  |  Survivors: {found_n} Found / {rescued_n} Rescued"
            cv2.putText(img, hud_line1, (16, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (248, 189, 56), 1, cv2.LINE_AA)
            cv2.putText(img, hud_line2, (16, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (215, 224, 236), 1, cv2.LINE_AA)

            writer.write(img)
    finally:
        writer.release()

    return len(frames)


class SwarmRuntime:
    def __init__(
        self,
        num_robots: int = 10,
        half_size_m: float = 15.0,
        comms_radius_m: float = 5.5,
        record_replays: bool = True,
        shared_rl_policy: Optional[RLFrontierPolicy] = None,
    ) -> None:
        self.num_robots = num_robots
        self.arena_half_size_m = half_size_m
        self.world_half_size_m = half_size_m + 1.75
        self.dt = 0.085
        self.record_replays = bool(record_replays)
        self.lock = threading.Lock()
        self.saved_maps: List[Dict[str, Any]] = []
        self._isaac_proc: Optional[subprocess.Popen] = None
        self._isaac_replay_proc: Optional[subprocess.Popen] = None
        self.isaac_quality_mode: str = "ultra"  # simple | ultra
        self.isaac_camera_mode: str = "orbit"  # orbit | overview | top | chase | director | fpv
        self._isaac_fpv_jpeg: Optional[bytes] = None
        self._isaac_fpv_ts: float = 0.0
        self._isaac_fpv_robot_id: int = 0
        self._isaac_fpv_mode: str = "rgb"
        self.map_version: int = 0
        self.focused_robot_id: Optional[int] = None
        self.started_at: float = time.time()

        # New 7-feature states
        self.policy_mode: str = "voronoi_astar"  # voronoi_astar | rl_policy | greedy
        self.heterogeneous_fleet: bool = True
        self.auto_recharge_enabled: bool = True
        self.competitive_mode: bool = False
        self.team_alpha_policy: str = "voronoi_astar"
        self.team_beta_policy: str = "rl_policy"
        self.rl_policy: RLFrontierPolicy = shared_rl_policy or RLFrontierPolicy()
        self.unit_classes: List[str] = self._compute_unit_classes()
        self.robot_mission_state: List[str] = ["exploring" for _ in range(num_robots)]
        self.carrying_survivor: List[Optional[str]] = [None for _ in range(num_robots)]
        self.rescue_phase: str = "explore"
        self.commander_log: List[Dict[str, Any]] = []
        self.sector_biases: Dict[int, Tuple[float, float]] = {}
        self.priority_waypoints: List[Dict[str, Any]] = []
        self.no_go_zones: List[Dict[str, Any]] = []
        self.teleop_overrides: Dict[int, Dict[str, Any]] = {}
        self._nav_path_cache: Dict[int, Tuple[int, List[List[float]]]] = {}
        self._mark_seq: int = 0
        self._rl_training_in_progress: bool = False

        self.scenario_name = "blind_triage_arena"
        self.map_title = "Fortified Battlefield & Bunker Complex"
        self.map_rationale = "Architectural compound with blast walls, closed bunkers, rubble clusters, and A* rescue routing"
        self.building_type: str = "compound"
        self.environment_type: str = "building"  # building | outdoor_terrain | organic_cave
        self.terrain_id: Optional[str] = None
        self.terrain_props: List[Dict[str, Any]] = []
        self.damage_mode: str = "earthquake"
        self.time_of_day: str = "day"
        self.rooms: List[Dict[str, Any]] = []
        self.scorecard: Optional[Dict[str, Any]] = None
        self.target_coverage_pct = 95.0
        self.fault_mode = "baseline"
        self.initial_fault_ids: List[int] = []
        self._scheduled_recover_ids: List[int] = []
        self._custom_survivor_specs: Optional[List[Dict[str, Any]]] = None
        self._custom_hazard_specs: Optional[List[Dict[str, Any]]] = None
        self._desired_num_survivors: Optional[int] = None
        self._desired_num_hazards: Optional[int] = None
        self.dynamic_enabled: bool = True
        self.blind_mode = True
        self.entrance = EntranceConfig(edge="west", offset_m=0.0)
        self.interior_walls: List[Dict[str, Any]] = [
            {
                "x1": w.x1,
                "y1": w.y1,
                "x2": w.x2,
                "y2": w.y2,
                "thickness": w.thickness,
                "kind": w.kind,
                "semantic": int(SEMANTIC_WALL if w.kind == "wall" else SEMANTIC_STATIC_OBSTACLE),
            }
            for w in _procedural_fallback_spec("battlefield bunker", half_size_m, "west", 0.0).walls
        ]
        self.all_walls: List[Dict[str, Any]] = []
        self.closed_boxes: List[Tuple[float, float, float, float]] = []
        self.closed_enclosure_details: List[Dict[str, Any]] = []
        self.inaccessible_area_pct: float = 0.0
        self.reachable_coverage_pct: float = 0.0
        self.stop_reason: str = "active_exploration"
        self.auto_stopped: bool = False
        self.door_portal: List[Tuple[float, float]] = []
        self.initial_poses: List[List[float]] = []
        self.dynamic_xy = [6.0, -1.5]
        self.current_dynamic_xy = [6.0, -1.5]
        self.survivors: List[Dict[str, Any]] = []
        self.hazards: List[Dict[str, Any]] = []
        self.rescue_paths: List[Dict[str, Any]] = []

        res = _grid_resolution_for_size(self.arena_half_size_m)
        ray_r = _ray_range_for_size(self.arena_half_size_m)
        self.grid = DiscoveredOccupancyGrid2D(
            GridConfig(half_size_m=self.world_half_size_m, resolution_m=res, max_range_m=ray_r),
            use_gpu="auto",
        )
        self.team_owner_grid = np.zeros(
            (self.grid.config.num_cells, self.grid.config.num_cells), dtype=np.uint8
        )
        self.comms = PeerCommsMapManager(num_robots=num_robots, comms_radius_m=comms_radius_m)
        self.planner = FrontierRepulsionSwarm(
            SwarmPlannerConfig(
                num_robots=num_robots,
                arena_half_size_m=self.world_half_size_m,
                min_target_separation_m=max(2.4, self.arena_half_size_m * 0.22),
                max_target_distance_m=min(95.0, self.world_half_size_m * 1.15),
                max_linear_speed=min(3.4, max(1.75, self.arena_half_size_m * 0.065)),
                max_angular_speed=2.65,
            ),
            rl_policy=self.rl_policy,
        )

        self.running = True
        self.source_mode = "internal"
        self.last_external_push = 0.0
        self.step_count = 0
        self.poses = np.zeros((num_robots, 3), dtype=np.float32)
        self.odometer_m = np.zeros(num_robots, dtype=np.float32)
        self.cbf_shield = CBFSafetyShield(enabled=True)
        self.cbf_interventions_total: int = 0
        self.cbf_interventions_per_robot = np.zeros(num_robots, dtype=np.int32)
        self.cbf_last_reason: str = ""
        self.chaos_events: List[Dict[str, Any]] = []
        self.last_vision_triage: Optional[Dict[str, Any]] = None
        self.showcase_active: bool = False
        self.active_campaign_id: Optional[str] = None
        self.auction_bids: List[Dict[str, Any]] = []
        self.repair_progress: Dict[int, int] = {}
        self.repair_events: List[Dict[str, Any]] = []
        self.timeline_events: List[Dict[str, Any]] = []
        self.current_floor: int = 0  # 0=All Floors, 1..4=Single Floor Focus
        self.view_floor: int = 0
        self.num_floors: int = 2
        self.floor1_title: str = "Level 1 · Ground"
        self.stairs: List[Dict[str, Any]] = []
        self.upper_floors: Dict[int, Dict[str, Any]] = {}
        self._pending_upper_specs: Optional[List[Dict[str, Any]]] = None
        self._pending_stairs_specs: Optional[List[Dict[str, Any]]] = None
        self.stairwell_xy: List[float] = [0.0, 0.0]
        self._floor_specs: Dict[int, Dict[str, Any]] = {}
        self.robot_floor: List[int] = [1 for _ in range(num_robots)]
        self.robot_z_level: List[float] = [1.0 for _ in range(num_robots)]
        self.robot_stair_transit: Dict[int, Dict[str, Any]] = {}
        self._last_step_ms: float = 0.0
        self.decentralized_gossip_mode: bool = True
        self.fire_cells: List[List[float]] = []
        self.disaster = LivingDisasterEngine()
        self.drones = MicroDroneSquadron(count=2)
        self.rover_memory = RoverMemoryManager(num_robots=num_robots)
        self.rover_memory.load_from_db(swarmx_db)
        self.crowd = PanicCrowdEngine(count=10)
        self.logistics = SupplyLogisticsManager(num_robots=num_robots)
        self.blackbox_incidents: List[Dict[str, Any]] = []
        self.foam_pct = np.full(num_robots, 100.0, dtype=np.float32)
        self.action_director_on: bool = False
        self.relay_hops: List[Dict[str, Any]] = []
        self.cell_last_seen = np.full(
            (self.grid.config.num_cells, self.grid.config.num_cells), -1, dtype=np.int32
        )
        self.stall_steps = np.zeros(num_robots, dtype=np.int32)
        self._progress_anchors = np.zeros((num_robots, 2), dtype=np.float32)
        self._progress_anchor_step: int = 0
        self.active_mask = np.ones(num_robots, dtype=bool)
        self._prev_active_mask = np.ones(num_robots, dtype=bool)
        self.roles: List[str] = ["explorer" for _ in range(num_robots)]
        self.battery_pct = np.full(num_robots, 100.0, dtype=np.float32)
        self.targets: List[Optional[List[float]]] = [None for _ in range(num_robots)]
        self.last_commands = np.zeros((num_robots, 2), dtype=np.float32)
        self._external_payload: Optional[Dict[str, Any]] = None
        self.history: List[Dict[str, Any]] = []
        self.replay_frames: List[Dict[str, Any]] = []
        self.trails: List[List[List[float]]] = [[] for _ in range(num_robots)]
        self.comms_links = 0
        self.comms_pairs: List[List[int]] = []
        self.shared_coverage_pct = 0.0
        self.mean_rover_coverage_pct = 0.0
        self._cached_grid_step: int = -1
        self._cached_grid_list: Optional[List[List[int]]] = None
        self._cached_sem_list: Optional[List[List[int]]] = None
        self._cached_b64_step: int = -1
        self._cached_grid_b64: Optional[str] = None
        self._cached_sem_b64: Optional[str] = None
        self._cached_hit_step: int = -1
        self._cached_hit_list: Optional[List[List[int]]] = None
        self._cached_hit_b64: Optional[str] = None
        self._cached_geom_step: int = -1
        self._cached_disc_geom: Optional[Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Optional[List[float]]]] = None
        self._discovered_wall_indices: set = set()
        self._discovered_enc_indices: set = set()
        self._enc_cache_key: Optional[Tuple[int, float, int, str, float]] = None
        self._enc_box_masks: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        self._enc_union_mask: Optional[np.ndarray] = None
        self._arena_valid_mask: Optional[np.ndarray] = None
        self._enc_details_static: List[Dict[str, Any]] = []
        self._enc_inaccessible_pct: float = 0.0

        self._rebuild_geometry_unlocked()
        self.reset()

    def _compute_unit_classes(self) -> List[str]:
        if not self.heterogeneous_fleet:
            return ["standard" for _ in range(self.num_robots)]
        if self.competitive_mode and self.num_robots == 10:
            # Fair 5v5: each team has 2 Scouts, 2 Mappers, 1 Medic
            return [
                "scout", "scout", "mapper", "mapper", "medic",
                "scout", "scout", "mapper", "mapper", "medic",
            ]
        classes: List[str] = []
        for i in range(self.num_robots):
            if i < 4:
                classes.append("scout")
            elif i < 7:
                classes.append("mapper")
            elif i == self.num_robots - 1 and self.num_robots >= 6:
                classes.append("tech")
            else:
                classes.append("medic")
        return classes

    def _team_of(self, robot_idx: int) -> str:
        if not self.competitive_mode:
            return "unified"
        return "alpha" if robot_idx < (self.num_robots // 2) else "beta"

    def _policy_for_robot(self, robot_idx: int) -> str:
        if self.competitive_mode:
            return self.team_alpha_policy if robot_idx < (self.num_robots // 2) else self.team_beta_policy
        return self.policy_mode

    def _per_robot_policies(self) -> List[str]:
        return [self._policy_for_robot(i) for i in range(self.num_robots)]

    def _unit_spec(self, robot_idx: int) -> Dict[str, Any]:
        u_cls = self.unit_classes[robot_idx] if robot_idx < len(self.unit_classes) else "standard"
        return UNIT_CLASS_SPECS.get(u_cls, UNIT_CLASS_SPECS["standard"])

    def launch_isaac_sim_3d(self, quality_mode: Optional[str] = None) -> Dict[str, Any]:
        with self.lock:
            if quality_mode in ("simple", "ultra", "physx"):
                self.isaac_quality_mode = quality_mode
            mode_label = (
                "Ultra PhysX + LiDAR (5060 Ti)"
                if self.isaac_quality_mode == "physx"
                else ("Ultra RTX 5060 Ti" if self.isaac_quality_mode == "ultra" else "Simple (Potato PC)")
            )
            if self._isaac_proc is not None and self._isaac_proc.poll() is None:
                return {
                    "status": "already_running",
                    "pid": self._isaac_proc.pid,
                    "quality_mode": self.isaac_quality_mode,
                    "message": f"Isaac Sim 3D already running — active mode: {mode_label}.",
                }

            script_override = (
                os.path.join(BASE_DIR, "run_isaac_physx.py")
                if self.isaac_quality_mode == "physx"
                else None
            )
            isaac_py, isaac_script = _resolve_isaac_launch_paths(script_override=script_override)
            if not os.path.exists(isaac_script):
                raise FileNotFoundError(
                    f"Isaac Sim 3D script not found at {isaac_script}. "
                    f"Set SWARMX_ISAAC_SCRIPT to your 3D launcher script path."
                )

            env = os.environ.copy()
            env["SWARMX_BRIDGE_URL"] = "http://127.0.0.1:8000"
            env["SWARMX_3D_MODE"] = self.isaac_quality_mode

            if os.name == "nt":
                creation_flags = getattr(subprocess, "CREATE_NEW_CONSOLE", 0)
                if isaac_py.lower().endswith((".bat", ".cmd")):
                    cmd = ["cmd.exe", "/c", isaac_py, isaac_script]
                else:
                    cmd = [isaac_py, isaac_script]
            else:
                creation_flags = 0
                cmd = [isaac_py, isaac_script]

            self._isaac_proc = subprocess.Popen(
                cmd,
                cwd=BASE_DIR,
                env=env,
                creationflags=creation_flags,
            )
            return {
                "status": "launched",
                "pid": self._isaac_proc.pid,
                "quality_mode": self.isaac_quality_mode,
                "executable": isaac_py,
                "script": isaac_script,
                "message": f"Launched Isaac Sim 3D [{mode_label}] (PID {self._isaac_proc.pid})",
            }

    def launch_isaac_cinematic_replay(
        self,
        filename: Optional[str] = None,
        record_mp4: bool = True,
        render_mode: str = "pathtracing",
        camera_style: str = "director_review",
        spp: int = 32,
    ) -> Dict[str, Any]:
        with self.lock:
            if self._isaac_replay_proc is not None and self._isaac_replay_proc.poll() is None:
                return {
                    "status": "already_running",
                    "pid": self._isaac_replay_proc.pid,
                    "message": f"Path-Traced Cinema Renderer is already running (PID {self._isaac_replay_proc.pid}).",
                }
        if filename:
            safe_name = os.path.basename(filename)
            rec_path = os.path.join(EXPORTS_DIR, safe_name)
            if not os.path.exists(rec_path):
                raise FileNotFoundError(f"Replay recording not found: {safe_name}")
        else:
            exp = self.export_mission_recording()
            rec_path = exp["path"]
            safe_name = exp["filename"]

        replay_script = os.path.join(BASE_DIR, "replay_isaac_3d.py")
        if not os.path.exists(replay_script):
            raise FileNotFoundError(f"Cinematic 3D replay script not found at {replay_script}")

        isaac_py, _ = _resolve_isaac_launch_paths(script_override=replay_script)
        # Synthesize 1024x1024 tileable PBR textures + Golden-Hour Sky Dome for the recorded biome
        tex_dir = os.path.join(EXPORTS_DIR, "cinema_textures")
        try:
            with open(rec_path, "r", encoding="utf-8") as rf:
                rec_meta = json.load(rf)
            tid_rec = str(rec_meta.get("terrain_id") or "building")
            from tools.cinema_pbr_assets import generate_biome_pbr_pack
            generate_biome_pbr_pack(tex_dir, tid_rec, size=1024)
        except Exception:
            pass

        out_mp4_name = f"swarmx_cinema_{int(time.time()) % 100000}.mp4"
        env = os.environ.copy()
        env["SWARMX_REPLAY_FILE"] = rec_path
        env["SWARMX_RECORD_MP4"] = "1" if record_mp4 else "0"
        env["SWARMX_RENDER_MODE"] = render_mode
        env["SWARMX_CAMERA_STYLE"] = camera_style
        env["SWARMX_PT_SPP"] = str(int(spp))
        env["SWARMX_OUT_MP4"] = out_mp4_name
        env["SWARMX_HOST_PYTHON"] = sys.executable
        env["SWARMX_TEX_DIR"] = tex_dir

        if os.name == "nt":
            creation_flags = getattr(subprocess, "CREATE_NEW_CONSOLE", 0)
            if isaac_py.lower().endswith((".bat", ".cmd")):
                cmd = ["cmd.exe", "/c", isaac_py, replay_script, rec_path]
            else:
                cmd = [isaac_py, replay_script, rec_path]
        else:
            creation_flags = 0
            cmd = [isaac_py, replay_script, rec_path]

        with self.lock:
            self._isaac_replay_proc = subprocess.Popen(
                cmd,
                cwd=BASE_DIR,
                env=env,
                creationflags=creation_flags,
            )
            pid = self._isaac_replay_proc.pid

        return {
            "status": "launched",
            "pid": pid,
            "recording": safe_name,
            "script": replay_script,
            "message": f"Launched Isaac Sim 3D Cinematic Replay (PID {pid}) on {safe_name}",
        }

    def isaac_sim_status(self) -> Dict[str, Any]:
        with self.lock:
            proc_alive = self._isaac_proc is not None and self._isaac_proc.poll() is None
            connected = self.source_mode == "isaac_sim" and (time.time() - self.last_external_push) < 3.0
            return {
                "process_running": proc_alive,
                "pid": self._isaac_proc.pid if proc_alive and self._isaac_proc else None,
                "telemetry_connected": connected,
            }

    def record_generated_map(self, half_size_m: float, entrance: EntranceConfig, spec: GeneratedArenaSpec) -> None:
        with self.lock:
            entry = {
                "timestamp": int(time.time()),
                "half_size_m": float(half_size_m),
                "entrance": entrance.model_dump(),
                "spec": spec.model_dump(),
            }
            self.saved_maps = [m for m in self.saved_maps if m["spec"].get("title") != spec.title]
            self.saved_maps.insert(0, entry)
            self.saved_maps = self.saved_maps[:6]

    def _detect_closed_boxes_unlocked(self) -> List[Tuple[float, float, float, float]]:
        h_segs: List[Tuple[float, float, float]] = []
        v_segs: List[Tuple[float, float, float]] = []
        for w in self.interior_walls:
            if w.get("kind") != "wall":
                continue
            x1, y1, x2, y2 = float(w["x1"]), float(w["y1"]), float(w["x2"]), float(w["y2"])
            if abs(y1 - y2) < 1e-4 and abs(x2 - x1) >= 0.6:
                h_segs.append((y1, min(x1, x2), max(x1, x2)))
            elif abs(x1 - x2) < 1e-4 and abs(y2 - y1) >= 0.6:
                v_segs.append((x1, min(y1, y2), max(y1, y2)))

        boxes: List[Tuple[float, float, float, float]] = []
        tol = 0.25
        for i in range(len(h_segs)):
            y_b, xb1, xb2 = h_segs[i]
            for j in range(i + 1, len(h_segs)):
                y_t, xt1, xt2 = h_segs[j]
                if abs(xb1 - xt1) <= tol and abs(xb2 - xt2) <= tol and abs(y_t - y_b) >= 0.6:
                    x_l, x_r = min(xb1, xt1), max(xb2, xt2)
                    y_lo, y_hi = min(y_b, y_t), max(y_b, y_t)
                    has_left = any(
                        abs(vx - x_l) <= tol and vy_lo <= y_lo + tol and vy_hi >= y_hi - tol
                        for vx, vy_lo, vy_hi in v_segs
                    )
                    has_right = any(
                        abs(vx - x_r) <= tol and vy_lo <= y_lo + tol and vy_hi >= y_hi - tol
                        for vx, vy_lo, vy_hi in v_segs
                    )
                    if has_left and has_right:
                        boxes.append((x_l, x_r, y_lo, y_hi))
        return boxes

    def _bay_bounds_unlocked(self) -> Tuple[float, float, float, float]:
        edge = self.entrance.edge.strip().lower()
        ah = float(self.arena_half_size_m)
        _span_w, bay_w, bay_d = _effective_entrance_dims(ah, self.entrance)
        max_off = max(0.0, ah - bay_w * 0.5 - 0.25)
        off = float(np.clip(_snap(self.entrance.offset_m), -max_off, max_off))
        hbw = bay_w * 0.5
        if edge == "west":
            return (-ah - bay_d, -ah, off - hbw, off + hbw)
        if edge == "east":
            return (ah, ah + bay_d, off - hbw, off + hbw)
        if edge == "south":
            return (off - hbw, off + hbw, -ah - bay_d, -ah)
        return (off - hbw, off + hbw, ah, ah + bay_d)

    def _inside_playable_bounds_unlocked(self, px: float, py: float, margin: float = 0.14) -> bool:
        ah = float(self.arena_half_size_m)
        if abs(px) <= ah - margin and abs(py) <= ah - margin:
            return True
        bx0, bx1, by0, by1 = self._bay_bounds_unlocked()
        if (bx0 + margin) <= px <= (bx1 - margin) and (by0 + margin) <= py <= (by1 - margin):
            return True
        # Allow crossing the doorway threshold itself
        edge = self.entrance.edge.strip().lower()
        span_w, bay_w, _bay_d = _effective_entrance_dims(ah, self.entrance)
        max_off = max(0.0, ah - bay_w * 0.5 - 0.25)
        off = float(np.clip(_snap(self.entrance.offset_m), -max_off, max_off))
        hsw = span_w * 0.5 - margin
        if edge == "west" and (-ah - 0.30) <= px <= (-ah + 0.30) and abs(py - off) <= hsw:
            return True
        if edge == "east" and (ah - 0.30) <= px <= (ah + 0.30) and abs(py - off) <= hsw:
            return True
        if edge == "south" and (-ah - 0.30) <= py <= (-ah + 0.30) and abs(px - off) <= hsw:
            return True
        if edge == "north" and (ah - 0.30) <= py <= (ah + 0.30) and abs(px - off) <= hsw:
            return True
        return False

    def _in_command_bay_unlocked(self, px: float, py: float) -> bool:
        ah = float(self.arena_half_size_m)
        edge = self.entrance.edge.strip().lower()
        if edge == "west":
            return px < -ah + 0.20
        if edge == "east":
            return px > ah - 0.20
        if edge == "south":
            return py < -ah + 0.20
        return py > ah - 0.20

    def _ensure_enclosure_masks_unlocked(self) -> None:
        n = int(getattr(self.grid.config, "num_cells", 0))
        res = float(getattr(self.grid.config, "resolution_m", 0.0))
        key = (n, res, len(self.closed_boxes), str(self.entrance.edge), float(self.entrance.offset_m))
        if self._enc_cache_key == key:
            return
        self._enc_cache_key = key
        self._enc_box_masks = []
        self._enc_details_static = []
        self._enc_union_mask = None
        self._arena_valid_mask = None
        self._enc_inaccessible_pct = 0.0

        if n < 3 or res <= 0.0:
            return

        wh = float(self.world_half_size_m)
        ah = float(self.arena_half_size_m)
        xs = -wh + (np.arange(n, dtype=np.float32) + 0.5) * res
        ys = -wh + (np.arange(n, dtype=np.float32) + 0.5) * res
        xx, yy = np.meshgrid(xs, ys)

        bx0, bx1, by0, by1 = self._bay_bounds_unlocked()
        in_arena = (np.abs(xx) <= ah) & (np.abs(yy) <= ah)
        in_bay = (xx >= bx0) & (xx <= bx1) & (yy >= by0) & (yy <= by1)
        valid_mask = in_arena | in_bay
        self._arena_valid_mask = valid_mask

        if not self.closed_boxes:
            return

        total_playable_area = max(1e-6, float(np.sum(valid_mask)) * (res * res))
        enclosed_union = np.zeros((n, n), dtype=bool)
        for idx, (x_l, x_r, y_lo, y_hi) in enumerate(self.closed_boxes):
            w_m = max(0.0, x_r - x_l)
            d_m = max(0.0, y_hi - y_lo)
            area_m2 = round(w_m * d_m, 2)
            area_pct = round((area_m2 / total_playable_area) * 100.0, 2)
            inner_m = (
                (xx > x_l + 0.14)
                & (xx < x_r - 0.14)
                & (yy > y_lo + 0.14)
                & (yy < y_hi - 0.14)
            )
            enclosed_union |= inner_m
            left_m = (np.abs(xx - x_l) <= res * 1.1) & (yy >= y_lo) & (yy <= y_hi)
            right_m = (np.abs(xx - x_r) <= res * 1.1) & (yy >= y_lo) & (yy <= y_hi)
            bot_m = (np.abs(yy - y_lo) <= res * 1.1) & (xx >= x_l) & (xx <= x_r)
            top_m = (np.abs(yy - y_hi) <= res * 1.1) & (xx >= x_l) & (xx <= x_r)
            self._enc_box_masks.append((left_m, right_m, bot_m, top_m, inner_m))
            self._enc_details_static.append({
                "id": f"ENC-{idx + 1}",
                "center": [round((x_l + x_r) * 0.5, 2), round((y_lo + y_hi) * 0.5, 2)],
                "width_m": round(w_m, 2),
                "depth_m": round(d_m, 2),
                "area_m2": area_m2,
                "area_pct": area_pct,
                "accessible": False,
                "reason": "Enclosed by 4 solid walls with no entry doorway",
            })

        self._enc_union_mask = enclosed_union
        if np.any(valid_mask):
            self._enc_inaccessible_pct = round(float(np.mean(enclosed_union[valid_mask])) * 100.0, 2)
        else:
            self._enc_inaccessible_pct = round(float(np.mean(enclosed_union)) * 100.0, 2)

    def _arena_coverage_pct_unlocked(self) -> float:
        """Discovered percentage over the playable interior arena + Command Bay (excluding outer void)."""
        self.grid._sync_from_gpu_if_needed()
        self._ensure_enclosure_masks_unlocked()
        disc = self.grid.discovered_mask
        if self._arena_valid_mask is not None and disc is not None and np.any(self._arena_valid_mask):
            return round(float(np.mean(disc[self._arena_valid_mask])) * 100.0, 2)
        return round(float(self.grid.coverage_ratio()) * 100.0, 2)

    def _compute_enclosure_metrics_unlocked(self) -> Tuple[List[Dict[str, Any]], float, float, Optional[np.ndarray]]:
        self.grid._sync_from_gpu_if_needed()
        self._ensure_enclosure_masks_unlocked()
        disc = self.grid.discovered_mask
        valid_mask = self._arena_valid_mask
        if self._enc_union_mask is None or not self._enc_details_static:
            return [], 0.0, self._arena_coverage_pct_unlocked(), None

        reachable_mask = (valid_mask & (~self._enc_union_mask)) if valid_mask is not None else (~self._enc_union_mask)
        if disc is not None and np.any(reachable_mask):
            reach_cov = round(float(np.mean(disc[reachable_mask])) * 100.0, 2)
        else:
            reach_cov = self._arena_coverage_pct_unlocked()

        return list(self._enc_details_static), self._enc_inaccessible_pct, reach_cov, self._enc_union_mask

    def _infer_closed_enclosures_unlocked(self) -> None:
        """
        Keep sealed 4-wall enclosure interiors physically unexplored (UNEXPLORED) rather than
        artificially marking them FREE, so Total Coverage + Inaccessible % == 100% when
        Reachable Coverage == 100%, and A* never treats sealed vaults as walkable space.
        """
        return

    def _evaluate_stop_condition_unlocked(self, coverage_pct: float) -> None:
        details, inac_pct, reach_cov, _ = self._compute_enclosure_metrics_unlocked()
        self.closed_enclosure_details = details
        self.inaccessible_area_pct = inac_pct
        self.reachable_coverage_pct = reach_cov

        if self.step_count < 30:
            self.stop_reason = "active_exploration"
            return

        # True IRL Blind Stop Condition: the swarm NEVER knows how many total survivors exist.
        # It only tracks discovered victims and keeps sweeping until all discovered victims
        # are extracted AND either reachable target coverage is achieved or progress plateaus.
        any_discovered_unrescued = any(
            s.get("discovered") and s.get("status") != "rescued"
            for s in self.survivors
        )
        if any_discovered_unrescued:
            self.stop_reason = "active_extraction"
            return

        target_goal = float(self.target_coverage_pct)
        if reach_cov >= target_goal:
            self.stop_reason = "target_coverage_reached"
            self.auto_stopped = True
            self.running = False
            return

        # Stop only when exploration genuinely stops making progress (no more reachable gain)
        window = 90
        if len(self.history) >= window:
            prev_rcov = float(self.history[-window].get("reachable_cov", reach_cov))
            gain = float(reach_cov) - prev_rcov
            if gain < 0.12 and reach_cov >= 85.0 and len(self.closed_boxes) > 0:
                self.stop_reason = "plateau_inaccessible_enclosures"
                self.auto_stopped = True
                self.running = False
                return
            if gain < 0.10 and reach_cov >= 85.0:
                self.stop_reason = "coverage_plateau"
                self.auto_stopped = True
                self.running = False
                return

        self.stop_reason = "active_exploration"

    def _rebuild_geometry_unlocked(self) -> None:
        shell_walls, portal_segs, rover_poses, world_half = build_entrance_room_geometry(
            half_size_m=self.arena_half_size_m,
            entrance=self.entrance,
            num_robots=self.num_robots,
        )
        self.world_half_size_m = world_half
        self.door_portal = portal_segs
        self.initial_poses = rover_poses
        ex, ey, safe_r = _doorway_entry_zone(self.arena_half_size_m, self.entrance)
        filtered_interior = [
            w for w in self.interior_walls if _segment_distance_to_point(w, ex, ey) >= safe_r
        ]
        self.interior_walls = filtered_interior
        self.all_walls = shell_walls + filtered_interior
        self._pack_wall_arrays_unlocked()
        self.closed_boxes = self._detect_closed_boxes_unlocked()
        self._enc_cache_key = None
        details, inac_pct, reach_cov, _ = self._compute_enclosure_metrics_unlocked()
        self.closed_enclosure_details = details
        self.inaccessible_area_pct = inac_pct
        self.reachable_coverage_pct = reach_cov
        self.survivors, self.hazards = _build_triage_entities(
            self.arena_half_size_m,
            self.entrance,
            self.dynamic_xy if self.dynamic_enabled else [],
            custom_survivors=self._custom_survivor_specs,
            custom_hazards=self._custom_hazard_specs,
            interior_walls=self.interior_walls,
            closed_boxes=self.closed_boxes,
            num_survivors=self._desired_num_survivors,
            num_hazards=self._desired_num_hazards,
        )
        self.rescue_paths = []
        self.rescue_phase = "explore"
        self._init_multi_floor_unlocked(shell_walls)

    def _init_multi_floor_unlocked(self, shell_walls: List[Dict[str, Any]]) -> None:
        """Build distinct architectural upper floors (1..4 levels) connected by sloped physical staircases."""
        ah = float(self.arena_half_size_m)
        nf = max(1, min(4, int(self.num_floors)))
        self.num_floors = nf

        if self._pending_upper_specs is not None and self._pending_stairs_specs is not None:
            stairs_raw = [dict(s) for s in self._pending_stairs_specs]
            for st in stairs_raw:
                st["discovered"] = False
            upper_list = [dict(uf) for uf in self._pending_upper_specs]
        else:
            mf = generate_multi_floor_building(
                floor1_walls=self.interior_walls,
                half_size_m=ah,
                building_type=self.building_type,
                num_floors=nf,
                damage_mode=self.damage_mode,
                num_survivors_upper=2,
                seed=2026 + int(ah * 17),
            )
            self.floor1_title = str(mf.get("floor1_title", "Level 1 · Ground"))
            # Ensure Floor 1 walls leave a clear approach around Stair 1->2 bottom landing
            self.interior_walls = [
                {
                    **dict(w),
                    "semantic": int(SEMANTIC_WALL if w.get("kind", "wall") == "wall" else SEMANTIC_STATIC_OBSTACLE),
                }
                for w in mf.get("floor1_walls", self.interior_walls)
            ]
            self.all_walls = shell_walls + self.interior_walls
            self._pack_wall_arrays_unlocked()
            stairs_raw = mf.get("stairs", [])
            upper_list = mf.get("upper_floors", [])

        self.stairs = stairs_raw
        self.stairwell_xy = list(stairs_raw[0]["bot_xy"]) if stairs_raw else [0.0, 0.0]

        res = _grid_resolution_for_size(ah)
        ray_r = _ray_range_for_size(ah)
        perim_closed = [
            {"x1": -ah, "y1": -ah, "x2": ah, "y2": -ah, "thickness": 0.30, "kind": "wall", "semantic": int(SEMANTIC_WALL)},
            {"x1": -ah, "y1": ah, "x2": ah, "y2": ah, "thickness": 0.30, "kind": "wall", "semantic": int(SEMANTIC_WALL)},
            {"x1": -ah, "y1": -ah, "x2": -ah, "y2": ah, "thickness": 0.30, "kind": "wall", "semantic": int(SEMANTIC_WALL)},
            {"x1": ah, "y1": -ah, "x2": ah, "y2": ah, "thickness": 0.30, "kind": "wall", "semantic": int(SEMANTIC_WALL)},
        ]

        self.upper_floors = {}
        for uf_raw in upper_list:
            fl = int(uf_raw.get("floor", 2))
            if fl < 2 or fl > nf:
                continue
            uwalls: List[Dict[str, Any]] = []
            for w in uf_raw.get("walls", []):
                wd = dict(w) if isinstance(w, dict) else w.model_dump()
                wd["semantic"] = int(SEMANTIC_WALL if wd.get("kind", "wall") == "wall" else SEMANTIC_STATIC_OBSTACLE)
                uwalls.append(wd)
            u_all = perim_closed + uwalls
            x1 = np.array([float(w["x1"]) for w in u_all], dtype=np.float32)
            y1 = np.array([float(w["y1"]) for w in u_all], dtype=np.float32)
            x2 = np.array([float(w["x2"]) for w in u_all], dtype=np.float32)
            y2 = np.array([float(w["y2"]) for w in u_all], dtype=np.float32)
            vx, vy = x2 - x1, y2 - y1
            ugrid = DiscoveredOccupancyGrid2D(
                GridConfig(half_size_m=self.world_half_size_m, resolution_m=res, max_range_m=ray_r),
                use_gpu="auto",
            )
            usurvs = []
            for sv in uf_raw.get("survivors", []):
                sd = dict(sv)
                sd["floor"] = fl
                sd["discovered"] = False
                sd["status"] = "hidden"
                sd["assigned_robot_id"] = None
                sd["carrier_robot_id"] = None
                usurvs.append(sd)

            self.upper_floors[fl] = {
                "floor": fl,
                "title": str(uf_raw.get("title", f"Level {fl} · Upper Wing")),
                "walls": uwalls,
                "all_walls": u_all,
                "rooms": [dict(r) for r in uf_raw.get("rooms", [])],
                "survivors": usurvs,
                "discovered_wall_indices": set(),
                "grid": ugrid,
                "_w_x1": x1,
                "_w_y1": y1,
                "_w_vx": vx,
                "_w_vy": vy,
                "_w_l2": vx * vx + vy * vy,
                "_w_hw": np.array([float(w.get("thickness", 0.28)) * 0.5 for w in u_all], dtype=np.float32),
            }

        self.robot_floor = [1 for _ in range(self.num_robots)]
        self.robot_z_level = [1.0 for _ in range(self.num_robots)]
        self.robot_stair_transit = {}

    def _hits_upper_wall_seg(self, fl: int, x1: float, y1: float, x2: float, y2: float, pad: float) -> bool:
        """Sample segment (start->mid->end) so upper-floor rovers & drones never tunnel through thin walls."""
        for frac in (0.35, 0.70, 1.0):
            px = x1 + (x2 - x1) * frac
            py = y1 + (y2 - y1) * frac
            if self._hits_upper_wall_vec(fl, px, py, pad):
                return True
        return False

    def _drone_wall_blocked(self, fl: int, x1: float, y1: float, x2: float, y2: float) -> bool:
        """Drones fly over low rubble ('obstacle') but CANNOT pass through solid structural walls ('wall')."""
        if fl <= 1:
            return self._segment_hits_wall_unlocked(x1, y1, x2, y2, pad=0.18)
        return self._hits_upper_wall_seg(fl, x1, y1, x2, y2, pad=0.18)

    def _hits_upper_wall_vec(self, fl: int, px: float, py: float, pad: float) -> bool:
        uf = self.upper_floors.get(fl)
        if not uf or uf["_w_x1"].size == 0:
            return False
        dx = px - uf["_w_x1"]
        dy = py - uf["_w_y1"]
        l2 = uf["_w_l2"]
        safe_l2 = np.where(l2 > 1e-8, l2, 1.0)
        t = np.where(l2 > 1e-8, np.clip((dx * uf["_w_vx"] + dy * uf["_w_vy"]) / safe_l2, 0.0, 1.0), 0.0)
        proj_x = uf["_w_x1"] + t * uf["_w_vx"]
        proj_y = uf["_w_y1"] + t * uf["_w_vy"]
        lim = uf["_w_hw"] + pad
        return bool(np.any((np.abs(px - proj_x) <= lim) & (np.abs(py - proj_y) <= lim)))

    def _upper_floor_coverage_pct_unlocked(self, fl: int) -> float:
        uf = self.upper_floors.get(fl)
        if not uf:
            return 0.0
        g: DiscoveredOccupancyGrid2D = uf["grid"]
        g._sync_from_gpu_if_needed()
        vm = self._arena_valid_mask
        if vm is not None and vm.shape == g.discovered_mask.shape and np.any(vm):
            return round(float(np.mean(g.discovered_mask[vm])) * 100.0, 1)
        return round(float(g.coverage_ratio()) * 100.0, 1)

    def _stair_between_unlocked(self, low_fl: int, high_fl: int) -> Optional[Dict[str, Any]]:
        for st in self.stairs:
            if int(st["from_floor"]) == low_fl and int(st["to_floor"]) == high_fl:
                return st
        return None

    def _dispatch_rovers_upstairs_unlocked(self, from_fl: int = 1, count: int = 3, force_discover: bool = False) -> List[int]:
        """Dispatch active rovers on `from_fl` to climb the physical sloped staircase to `from_fl + 1`."""
        to_fl = from_fl + 1
        st = self._stair_between_unlocked(from_fl, to_fl)
        if st is None:
            return []
        if force_discover:
            st["discovered"] = True
        if not st.get("discovered"):
            return []
        already_above = sum(
            1 for i in range(self.num_robots)
            if self.active_mask[i] and (
                self.robot_floor[i] >= to_fl
                or self.robot_mission_state[i] == f"climb_up_{to_fl}"
                or (i in self.robot_stair_transit and self.robot_stair_transit[i]["to_floor"] >= to_fl)
            )
        )
        need = max(0, int(count) - already_above)
        if need <= 0:
            return []
        bx, by = float(st["bot_xy"][0]), float(st["bot_xy"][1])
        cands: List[Tuple[float, int]] = []
        for i in range(self.num_robots):
            if not self.active_mask[i] or self.robot_floor[i] != from_fl or i in self.robot_stair_transit:
                continue
            if self.carrying_survivor[i] is not None:
                continue
            ms = self.robot_mission_state[i]
            if ms not in {"exploring", f"f{from_fl}_exploring"}:
                continue
            d = math.hypot(float(self.poses[i, 0]) - bx, float(self.poses[i, 1]) - by)
            bonus = -2.5 if self.unit_classes[i] in {"scout", "mapper"} else 0.0
            cands.append((d + bonus, i))
        cands.sort(key=lambda t: t[0])
        chosen: List[int] = []
        for _, rid in cands[:need]:
            self.robot_mission_state[rid] = f"climb_up_{to_fl}"
            if from_fl == 1:
                self.planner.release_robot_target(rid)
            self._nav_path_cache.pop(rid, None)
            chosen.append(rid)
        if chosen:
            self._record_timeline_event_unlocked(
                "floor_dispatch",
                f"Rovers {', '.join('R'+str(r) for r in chosen)} → Stairs F{from_fl}→F{to_fl}",
                "#a78bfa",
            )
        return chosen

    def dispatch_rovers_to_floor2(self, count: int = 3) -> Dict[str, Any]:
        with self.lock:
            chosen = self._dispatch_rovers_upstairs_unlocked(from_fl=1, count=count, force_discover=True)
            if not chosen and self.num_floors >= 3:
                chosen = self._dispatch_rovers_upstairs_unlocked(from_fl=2, count=max(1, count - 1), force_discover=True)
            self.running = True
            f2_n = sum(1 for i in range(self.num_robots) if self.robot_floor[i] >= 2)
            climb_n = sum(
                1 for i in range(self.num_robots)
                if self.robot_mission_state[i].startswith("climb_up_") or i in self.robot_stair_transit
            )
            return {
                "status": "ok",
                "dispatched_ids": chosen,
                "on_floor2": f2_n,
                "climbing": climb_n,
                "stairwell_xy": list(self.stairwell_xy),
            }

    def _pack_wall_arrays_unlocked(self) -> None:
        if not self.all_walls:
            self._w_x1 = np.zeros((0,), dtype=np.float32)
            self._w_y1 = np.zeros((0,), dtype=np.float32)
            self._w_vx = np.zeros((0,), dtype=np.float32)
            self._w_vy = np.zeros((0,), dtype=np.float32)
            self._w_l2 = np.zeros((0,), dtype=np.float32)
            self._w_hw = np.zeros((0,), dtype=np.float32)
            return
        x1 = np.array([float(w["x1"]) for w in self.all_walls], dtype=np.float32)
        y1 = np.array([float(w["y1"]) for w in self.all_walls], dtype=np.float32)
        x2 = np.array([float(w["x2"]) for w in self.all_walls], dtype=np.float32)
        y2 = np.array([float(w["y2"]) for w in self.all_walls], dtype=np.float32)
        vx = x2 - x1
        vy = y2 - y1
        self._w_x1 = x1
        self._w_y1 = y1
        self._w_vx = vx
        self._w_vy = vy
        self._w_l2 = vx * vx + vy * vy
        self._w_hw = np.array([float(w["thickness"]) * 0.5 for w in self.all_walls], dtype=np.float32)

    def _hits_any_wall_vec(self, px: float, py: float, pad: float) -> bool:
        if self._w_x1.size == 0:
            return False
        dx = px - self._w_x1
        dy = py - self._w_y1
        safe_l2 = np.where(self._w_l2 > 1e-8, self._w_l2, 1.0)
        t = np.where(self._w_l2 > 1e-8, np.clip((dx * self._w_vx + dy * self._w_vy) / safe_l2, 0.0, 1.0), 0.0)
        proj_x = self._w_x1 + t * self._w_vx
        proj_y = self._w_y1 + t * self._w_vy
        lim = self._w_hw + pad
        return bool(np.any((np.abs(px - proj_x) <= lim) & (np.abs(py - proj_y) <= lim)))

    def _segment_hits_wall_unlocked(self, x0: float, y0: float, x1: float, y1: float, pad: float = 0.04) -> bool:
        dist = math.hypot(x1 - x0, y1 - y0)
        steps = max(2, int(math.ceil(dist / 0.14)))
        for k in range(1, steps + 1):
            frac = k / float(steps)
            if self._hits_any_wall_vec(x0 + (x1 - x0) * frac, y0 + (y1 - y0) * frac, pad):
                return True
        return False

    def _nearest_unexplored_world_unlocked(self, rx: float, ry: float, avoid_pts: List[Tuple[float, float]]) -> Optional[Tuple[float, float]]:
        """Find a reachable undiscovered cell inside the arena so late-stage sweep never leaves pockets."""
        self.grid._sync_from_gpu_if_needed()
        self._ensure_enclosure_masks_unlocked()
        disc = self.grid.discovered_mask
        valid = self._arena_valid_mask
        if disc is None or valid is None:
            return None
        target_mask = valid & (~disc)
        if self._enc_union_mask is not None:
            target_mask = target_mask & (~self._enc_union_mask)
        rows, cols = np.where(target_mask)
        if rows.size == 0:
            return None
        if rows.size > 300:
            stride = max(1, rows.size // 300)
            rows = rows[::stride]
            cols = cols[::stride]
        pts = self.grid.grid_to_world(rows, cols).astype(np.float32)
        # Keep inside arena wall margin
        ah = float(self.arena_half_size_m) - 0.55
        in_m = (np.abs(pts[:, 0]) <= ah) & (np.abs(pts[:, 1]) <= ah)
        if np.any(in_m):
            pts = pts[in_m]
        dists = np.hypot(pts[:, 0] - rx, pts[:, 1] - ry)
        if avoid_pts:
            for ax, ay in avoid_pts:
                d_a = np.hypot(pts[:, 0] - ax, pts[:, 1] - ay)
                dists = np.where(d_a < 2.2, dists + 8.0, dists)
        best_i = int(np.argmin(dists))
        return float(pts[best_i, 0]), float(pts[best_i, 1])

    def _sync_roles_unlocked(self) -> None:
        now = time.time()
        for i in range(self.num_robots):
            if not self.active_mask[i]:
                self.roles[i] = "faulted"
                self.robot_mission_state[i] = "faulted"
            elif self.robot_mission_state[i] in {"rtb_charge", "dock_charging"}:
                self.roles[i] = "charging"
            elif 0.0 < float(self.battery_pct[i]) < 24.0 and self.auto_recharge_enabled and not self.carrying_survivor[i]:
                self.roles[i] = "charging"
                self.robot_mission_state[i] = "rtb_charge"
            elif 0.0 < float(self.battery_pct[i]) < 20.0 and not self.auto_recharge_enabled:
                self.roles[i] = "relay"
                self.robot_mission_state[i] = "relay"
            else:
                self.roles[i] = "explorer"
                ov = self.teleop_overrides.get(i)
                if ov and float(ov.get("expires_at", 0.0)) > now:
                    self.robot_mission_state[i] = "teleop"
                elif self.robot_mission_state[i] in {"faulted", "relay", "teleop", "rtb_charge", "dock_charging"}:
                    if self.carrying_survivor[i]:
                        self.robot_mission_state[i] = "rescue_extract"
                    else:
                        self.robot_mission_state[i] = "exploring"

    def _release_rescue_for_robot_unlocked(self, robot_idx: int) -> None:
        for s in self.survivors:
            if s.get("carrier_robot_id") == robot_idx and s.get("status") == "carried":
                s["status"] = "discovered"
                s["carrier_robot_id"] = None
                s["assigned_robot_id"] = None
                s["x"] = round(float(self.poses[robot_idx, 0]), 2)
                s["y"] = round(float(self.poses[robot_idx, 1]), 2)
            elif s.get("assigned_robot_id") == robot_idx and s.get("status") == "assigned":
                s["status"] = "discovered"
                s["assigned_robot_id"] = None
        self.carrying_survivor[robot_idx] = None

    def _handle_active_transitions_unlocked(self) -> bool:
        dropped_mask = self._prev_active_mask & (~self.active_mask)
        had_dropout = bool(np.any(dropped_mask))
        if had_dropout:
            for d_idx in np.where(dropped_mask)[0]:
                idx = int(d_idx)
                self.comms.broadcast_dropout_handoff(
                    idx,
                    self.poses[:, :2],
                    self.active_mask,
                    wall_segments=self.all_walls,
                )
                self._release_rescue_for_robot_unlocked(idx)
                self.teleop_overrides.pop(idx, None)
                self.targets[idx] = None
                self.last_commands[idx] = 0.0
                self.planner.release_robot_target(idx)
        self._prev_active_mask = self.active_mask.copy()
        self._sync_roles_unlocked()
        return had_dropout

    def _apply_fault_schedule_unlocked(self) -> None:
        mode = self.fault_mode.strip().lower()
        st = int(self.step_count)
        if mode == "baseline":
            return

        if mode == "permanent_fault":
            if st == 60:
                candidates = [2, 7, 4, 9, 1, 6, 3, 8, 5, 0]
                faulted_now = 0
                for cid in candidates:
                    if 0 <= cid < self.num_robots and self.active_mask[cid] and int(np.sum(self.active_mask)) > 2:
                        self.active_mask[cid] = False
                        faulted_now += 1
                        if faulted_now >= 2:
                            break

        elif mode in {"fault_recover", "fault_and_recover"}:
            if st == 50:
                self._scheduled_recover_ids = []
                for cid in [3, 8, 2, 7, 1, 6]:
                    if 0 <= cid < self.num_robots and self.active_mask[cid]:
                        self.active_mask[cid] = False
                        self._scheduled_recover_ids.append(cid)
                        if len(self._scheduled_recover_ids) >= 2:
                            break
            elif st == 130 and self._scheduled_recover_ids:
                for cid in self._scheduled_recover_ids:
                    if 0 <= cid < self.num_robots:
                        self.active_mask[cid] = True
                        if self.battery_pct[cid] <= 1.0:
                            self.battery_pct[cid] = 100.0
                self._scheduled_recover_ids = []

        elif mode == "cascading_fault":
            if st in {45, 90, 135, 180} and int(np.sum(self.active_mask)) > 3:
                for cid in [1, 6, 4, 9, 2, 7, 3, 8, 5, 0]:
                    if 0 <= cid < self.num_robots and self.active_mask[cid]:
                        self.active_mask[cid] = False
                        break

    def _dispatch_rescue_units_unlocked(self, target_survivor_id: Optional[str] = None) -> int:
        dispatched = 0
        busy_robots = {
            int(s["assigned_robot_id"])
            for s in self.survivors
            if s.get("assigned_robot_id") is not None and s.get("status") in {"assigned", "carried"}
        }
        busy_robots |= {
            int(s["carrier_robot_id"])
            for s in self.survivors
            if s.get("carrier_robot_id") is not None and s.get("status") == "carried"
        }

        # Prioritize critical survivors first, then urgent, then lowest health_pct
        triage_rank = {"critical": 0, "urgent": 1, "stable": 2}
        ordered_survs = sorted(
            self.survivors,
            key=lambda s: (
                triage_rank.get(str(s.get("triage_level", "stable")), 2),
                float(s.get("health_pct", 100.0)),
            ),
        )
        for surv in ordered_survs:
            if target_survivor_id and surv["id"].upper() != target_survivor_id.upper():
                continue
            if not surv.get("discovered") or surv.get("status") == "rescued":
                continue
            if surv.get("status") == "carried":
                continue
            if surv.get("status") == "assigned":
                aid = surv.get("assigned_robot_id")
                if (
                    aid is not None
                    and 0 <= int(aid) < self.num_robots
                    and self.active_mask[int(aid)]
                    and self.roles[int(aid)] == "explorer"
                    and self.robot_mission_state[int(aid)] != "teleop"
                ):
                    continue
                surv["status"] = "discovered"
                surv["assigned_robot_id"] = None

            sx, sy = float(surv["x"]), float(surv["y"])
            # Contract-Net Auction Bid scoring: highest-bid active unit wins the rescue task
            scored_pool: List[Tuple[float, int]] = []
            for i in range(self.num_robots):
                if not self.active_mask[i] or self.roles[i] != "explorer":
                    continue
                if self.robot_floor[i] != 1 or i in self.robot_stair_transit:
                    continue
                if i in busy_robots or self.robot_mission_state[i] in {"teleop", "hold"} or self.robot_mission_state[i].startswith("climb_"):
                    continue
                d = math.hypot(float(self.poses[i, 0]) - sx, float(self.poses[i, 1]) - sy)
                bat = float(self.battery_pct[i])
                ucls = self.unit_classes[i]
                # Scout->Medic Triage Hand-off: strongly prefer Medic units for extraction while Scouts keep exploring!
                cls_bonus = 46.0 if ucls == "medic" else (-10.0 if (ucls == "scout" and surv.get("stabilized_by_scout")) else 4.0)
                bid_score = 100.0 - d * 1.4 + bat * 0.22 + cls_bonus
                scored_pool.append((bid_score, i))

            if not scored_pool:
                continue
            scored_pool.sort(key=lambda t: t[0], reverse=True)
            chosen_id = scored_pool[0][1]
            surv["status"] = "assigned"
            surv["assigned_robot_id"] = chosen_id
            self.robot_mission_state[chosen_id] = "rescue_pickup"
            self.planner.release_robot_target(chosen_id)
            busy_robots.add(chosen_id)
            dispatched += 1

        return dispatched

    def _update_triage_and_rescue_unlocked(self, cur_dyn: List[float]) -> None:
        fire_pts: List[List[float]] = []
        for haz in self.hazards:
            base_r = float(haz.get("base_radius_m", 0.45))
            is_fire = self.damage_mode == "fire" or str(haz.get("kind", "")).lower() in {"fire", "fire_spread"}
            max_r = float(haz.get("max_radius_m", 2.2 if is_fire else 0.95))
            rate = 0.0055 if is_fire else 0.0022
            growth = min(max_r - base_r, self.step_count * rate)
            haz["radius_m"] = round(base_r + growth, 2)
            haz["is_fire"] = is_fire
            if self.step_count % 14 == 0 or "plume_cells" not in haz:
                haz["plume_cells"] = self._compute_wall_respecting_plume_unlocked(
                    float(haz["x"]), float(haz["y"]), float(haz["radius_m"])
                )
            if is_fire and haz.get("discovered"):
                fire_pts.extend(haz.get("plume_cells", [])[:45])
        self.fire_cells = fire_pts

        for surv in self.survivors:
            # Drain victim vital signs while unrescued (slower when carried OR stabilized by a Scout!)
            if surv.get("status") == "rescued":
                surv["health_pct"] = round(max(float(surv.get("health_pct", 95.0)), 95.0), 1)
                surv["triage_level"] = "stabilized"
            else:
                base_drain = float(surv.get("drain_per_step", 0.035))
                if surv.get("status") == "carried":
                    mult = 0.35
                elif surv.get("stabilized_by_scout"):
                    mult = 0.42
                else:
                    mult = 1.0
                hp_new = max(5.0, float(surv.get("health_pct", 90.0)) - base_drain * mult)
                surv["health_pct"] = round(hp_new, 1)
                if hp_new < 50.0:
                    surv["triage_level"] = "critical"
                elif hp_new < 78.0:
                    surv["triage_level"] = "urgent"
                else:
                    surv["triage_level"] = "stable"

        triage_changed = False
        # Prioritize critical survivors first, then urgent, then lowest health_pct
        triage_rank = {"critical": 0, "urgent": 1, "stable": 2}
        ordered_survs = sorted(
            self.survivors,
            key=lambda s: (
                triage_rank.get(str(s.get("triage_level", "stable")), 2),
                float(s.get("health_pct", 100.0)),
            ),
        )
        surv_detect_r = max(4.20, _ray_range_for_size(self.arena_half_size_m) * 0.72)
        for surv in ordered_survs:
            if surv.get("discovered"):
                continue
            for i in np.where(self.active_mask)[0]:
                idx = int(i)
                if self.robot_floor[idx] != 1 or idx in self.robot_stair_transit:
                    continue
                rx_i, ry_i = float(self.poses[idx, 0]), float(self.poses[idx, 1])
                sx_s, sy_s = float(surv["x"]), float(surv["y"])
                d = math.hypot(rx_i - sx_s, ry_i - sy_s)
                if d <= surv_detect_r and (d <= 0.90 or not self._segment_hits_wall_unlocked(rx_i, ry_i, sx_s, sy_s, pad=0.02)):
                    surv["discovered"] = True
                    surv["discovered_step"] = int(self.step_count)
                    surv["status"] = "discovered"
                    surv["discovered_by_team"] = self._team_of(idx)
                    if self.unit_classes[idx] == "scout":
                        surv["stabilized_by_scout"] = f"R{idx}"
                        self._record_timeline_event_unlocked("scout_handoff", f"Scout R{idx} Stabilized {surv['id']} → Medic Called", "#38bdf8")
                    else:
                        self._record_timeline_event_unlocked("survivor_found", f"{surv['id']} Found", "#34d399")
                    triage_changed = True
                    break

        haz_detect_pad = max(2.2, _ray_range_for_size(self.arena_half_size_m) * 0.55)
        for haz in self.hazards:
            if haz.get("discovered"):
                continue
            for i in np.where(self.active_mask)[0]:
                if self.robot_floor[int(i)] != 1:
                    continue
                d = math.hypot(float(self.poses[i, 0]) - float(haz["x"]), float(self.poses[i, 1]) - float(haz["y"]))
                if d <= float(haz.get("radius_m", 0.45)) + haz_detect_pad:
                    haz["discovered"] = True
                    break

        # Auto-dispatch medics (or nearest active unit) to any discovered survivor
        if self._dispatch_rescue_units_unlocked() > 0:
            triage_changed = True

        # Check pickup & extraction milestones
        anchor_x, anchor_y = _command_bay_anchor(self.arena_half_size_m, self.entrance)
        # Prioritize critical survivors first, then urgent, then lowest health_pct
        triage_rank = {"critical": 0, "urgent": 1, "stable": 2}
        ordered_survs = sorted(
            self.survivors,
            key=lambda s: (
                triage_rank.get(str(s.get("triage_level", "stable")), 2),
                float(s.get("health_pct", 100.0)),
            ),
        )
        pickup_r = max(1.25, self.arena_half_size_m * 0.065)
        bay_drop_r = max(1.85, self.arena_half_size_m * 0.090)
        for surv in ordered_survs:
            st = surv.get("status")
            if st == "assigned" and surv.get("assigned_robot_id") is not None:
                rid = int(surv["assigned_robot_id"])
                if self.active_mask[rid]:
                    rx_r, ry_r = float(self.poses[rid, 0]), float(self.poses[rid, 1])
                    sx_s, sy_s = float(surv["x"]), float(surv["y"])
                    d_pick = math.hypot(rx_r - sx_s, ry_r - sy_s)
                    los_ok = d_pick <= 0.85 or not self._segment_hits_wall_unlocked(rx_r, ry_r, sx_s, sy_s, pad=0.02)
                    if d_pick <= pickup_r and los_ok and can_medic_extract(surv):
                        surv["status"] = "carried"
                        surv["carrier_robot_id"] = rid
                        self.carrying_survivor[rid] = surv["id"]
                        self.robot_mission_state[rid] = "rescue_extract"
                        self._nav_path_cache.pop(rid, None)
                        triage_changed = True
            elif st == "carried" and surv.get("carrier_robot_id") is not None:
                rid = int(surv["carrier_robot_id"])
                if not self.active_mask[rid]:
                    self._release_rescue_for_robot_unlocked(rid)
                    triage_changed = True
                else:
                    surv["x"] = round(float(self.poses[rid, 0]), 2)
                    surv["y"] = round(float(self.poses[rid, 1]), 2)
                    d_bay = math.hypot(float(self.poses[rid, 0]) - anchor_x, float(self.poses[rid, 1]) - anchor_y)
                    if d_bay <= bay_drop_r:
                        surv["status"] = "rescued"
                        surv["rescued_step"] = int(self.step_count)
                        surv["carrier_robot_id"] = None
                        surv["assigned_robot_id"] = None
                        surv["x"] = anchor_x
                        surv["y"] = anchor_y
                        surv["rescued_by_team"] = self._team_of(rid)
                        self._record_timeline_event_unlocked("survivor_rescued", f"{surv['id']} Rescued", "#fde047")
                        self.carrying_survivor[rid] = None
                        self.robot_mission_state[rid] = "exploring"
                        self._nav_path_cache.pop(rid, None)
                        triage_changed = True

        if self.survivors and all(s.get("status") == "rescued" for s in self.survivors):
            self.rescue_phase = "complete"
        elif any(s.get("status") in {"assigned", "carried"} for s in self.survivors):
            self.rescue_phase = "extract"
        else:
            self.rescue_phase = "explore"

        has_disc = any(s.get("discovered") for s in self.survivors)
        if self.record_replays and has_disc and (triage_changed or self.step_count % 4 == 0 or not self.rescue_paths):
            masked_grid, masked_sem = self.grid.get_discovered_view()
            prev_by_id = {p.get("survivor_id"): p for p in self.rescue_paths}
            paths: List[Dict[str, Any]] = []
            for surv in self.survivors:
                if not surv.get("discovered"):
                    continue
                st_key = str(surv.get("status", "discovered"))
                if st_key == "rescued":
                    # Preserve completed optimal rescue route from original site to Command Bay
                    prev_p = prev_by_id.get(surv["id"])
                    if prev_p and prev_p.get("status") == "rescued" and prev_p.get("waypoints"):
                        paths.append(prev_p)
                        continue
                    hx = float(surv.get("home_x", surv["x"]))
                    hy = float(surv.get("home_y", surv["y"]))
                    wps = _compute_astar_rescue_path(
                        masked_grid=masked_grid,
                        masked_sem=masked_sem,
                        world_half=self.world_half_size_m,
                        resolution=self.grid.config.resolution_m,
                        start_xy=(anchor_x, anchor_y),
                        goal_xy=(hx, hy),
                        no_go_zones=self.no_go_zones,
                    )
                    paths.append({
                        "survivor_id": surv["id"],
                        "status": "rescued",
                        "command_bay": [anchor_x, anchor_y],
                        "target": [hx, hy],
                        "waypoints": wps,
                        "distance_m": _path_distance_m(wps),
                        "medic_id": None,
                        "medic_waypoints": [],
                        "reachable": len(wps) > 1,
                    })
                    continue

                start_pt = (anchor_x, anchor_y)
                goal_pt = (float(surv["x"]), float(surv["y"]))
                if st_key == "carried":
                    start_pt = (float(surv["x"]), float(surv["y"]))
                    goal_pt = (anchor_x, anchor_y)

                wps = _compute_astar_rescue_path(
                    masked_grid=masked_grid,
                    masked_sem=masked_sem,
                    world_half=self.world_half_size_m,
                    resolution=self.grid.config.resolution_m,
                    start_xy=start_pt,
                    goal_xy=goal_pt,
                    no_go_zones=self.no_go_zones,
                )

                medic_id = surv.get("assigned_robot_id") if st_key == "assigned" else None
                medic_wps: List[List[float]] = []
                if medic_id is not None and 0 <= int(medic_id) < self.num_robots and self.active_mask[int(medic_id)]:
                    m_pos = (float(self.poses[int(medic_id), 0]), float(self.poses[int(medic_id), 1]))
                    medic_wps = _compute_astar_rescue_path(
                        masked_grid=masked_grid,
                        masked_sem=masked_sem,
                        world_half=self.world_half_size_m,
                        resolution=self.grid.config.resolution_m,
                        start_xy=m_pos,
                        goal_xy=(float(surv["x"]), float(surv["y"])),
                        no_go_zones=self.no_go_zones,
                        max_expansions=12000,
                    )

                paths.append({
                    "survivor_id": surv["id"],
                    "status": st_key,
                    "command_bay": [anchor_x, anchor_y],
                    "target": [float(surv["x"]), float(surv["y"])],
                    "waypoints": wps,
                    "distance_m": _path_distance_m(wps),
                    "medic_id": int(medic_id) if medic_id is not None else None,
                    "medic_waypoints": medic_wps,
                    "medic_distance_m": _path_distance_m(medic_wps),
                    "reachable": len(wps) > 1,
                })
            self.rescue_paths = paths

    def _update_team_ownership_unlocked(self, prev_disc: np.ndarray) -> None:
        if not self.competitive_mode:
            return
        self.grid._sync_from_gpu_if_needed()
        n = int(self.grid.config.num_cells)
        if self.team_owner_grid.shape != (n, n):
            self.team_owner_grid = np.zeros((n, n), dtype=np.uint8)
        newly_disc = self.grid.discovered_mask & (~prev_disc) & (self.team_owner_grid == 0)
        rows, cols = np.where(newly_disc)
        if len(rows) == 0:
            return
        active_idx = np.where(self.active_mask)[0]
        if len(active_idx) == 0:
            return
        res = float(self.grid.config.resolution_m)
        wh = float(self.world_half_size_m)
        cell_x = -wh + (cols.astype(np.float32) + 0.5) * res
        cell_y = -wh + (rows.astype(np.float32) + 0.5) * res
        rob_xy = self.poses[active_idx, :2]
        dx = cell_x[:, None] - rob_xy[None, :, 0]
        dy = cell_y[:, None] - rob_xy[None, :, 1]
        nearest_local = np.argmin(dx * dx + dy * dy, axis=1)
        nearest_rob = active_idx[nearest_local]
        owners = np.where(nearest_rob < (self.num_robots // 2), 1, 2).astype(np.uint8)
        self.team_owner_grid[rows, cols] = owners

    def _competitive_stats_unlocked(self) -> Dict[str, Any]:
        n = int(self.grid.config.num_cells)
        total_cells = max(1, n * n)
        if self.competitive_mode and self.team_owner_grid.shape == (n, n):
            alpha_cells = int(np.sum(self.team_owner_grid == 1))
            beta_cells = int(np.sum(self.team_owner_grid == 2))
        else:
            alpha_cells = 0
            beta_cells = 0
        alpha_cov = round((alpha_cells / float(total_cells)) * 100.0, 2)
        beta_cov = round((beta_cells / float(total_cells)) * 100.0, 2)

        half = self.num_robots // 2
        alpha_dist = round(float(np.sum(self.odometer_m[:half])), 2)
        beta_dist = round(float(np.sum(self.odometer_m[half:])), 2)
        alpha_active = int(np.sum(self.active_mask[:half]))
        beta_active = int(np.sum(self.active_mask[half:]))

        alpha_found = sum(1 for s in self.survivors if s.get("discovered_by_team") == "alpha")
        beta_found = sum(1 for s in self.survivors if s.get("discovered_by_team") == "beta")
        alpha_rescued = sum(1 for s in self.survivors if s.get("rescued_by_team") == "alpha")
        beta_rescued = sum(1 for s in self.survivors if s.get("rescued_by_team") == "beta")

        alpha_score = round(alpha_cov * 1.0 + alpha_found * 8.0 + alpha_rescued * 15.0, 1)
        beta_score = round(beta_cov * 1.0 + beta_found * 8.0 + beta_rescued * 15.0, 1)
        if alpha_score > beta_score + 0.1:
            leader = "Team Alpha"
        elif beta_score > alpha_score + 0.1:
            leader = "Team Beta"
        else:
            leader = "Tied"

        return {
            "enabled": bool(self.competitive_mode),
            "leader": leader,
            "alpha": {
                "name": "Team Alpha",
                "policy": self.team_alpha_policy,
                "color": "#38bdf8",
                "cells_claimed": alpha_cells,
                "coverage_pct": alpha_cov,
                "survivors_found": alpha_found,
                "survivors_rescued": alpha_rescued,
                "distance_m": alpha_dist,
                "active_rovers": alpha_active,
                "score": alpha_score,
            },
            "beta": {
                "name": "Team Beta",
                "policy": self.team_beta_policy,
                "color": "#fb923c",
                "cells_claimed": beta_cells,
                "coverage_pct": beta_cov,
                "survivors_found": beta_found,
                "survivors_rescued": beta_rescued,
                "distance_m": beta_dist,
                "active_rovers": beta_active,
                "score": beta_score,
            },
        }

    def _blind_triage_entities_unlocked(self) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        if not self.blind_mode:
            return [dict(s) for s in self.survivors], [dict(h) for h in self.hazards]

        # True IRL Blind Discovery: NEVER emit undiscovered survivors or hazards (total count is unknown!)
        blind_survs: List[Dict[str, Any]] = []
        for s in self.survivors:
            if not bool(s.get("discovered")):
                continue
            blind_survs.append({
                "id": s["id"],
                "x": s["x"],
                "y": s["y"],
                "signature": s.get("signature", ""),
                "discovered": True,
                "discovered_step": s.get("discovered_step"),
                "status": s.get("status", "discovered"),
                "triage_level": s.get("triage_level", "stable"),
                "health_pct": round(float(s.get("health_pct", 100.0)), 1),
                "assigned_robot_id": s.get("assigned_robot_id"),
                "carrier_robot_id": s.get("carrier_robot_id"),
                "rescued_step": s.get("rescued_step"),
                "discovered_by_team": s.get("discovered_by_team"),
                "rescued_by_team": s.get("rescued_by_team"),
            })

        blind_hazs: List[Dict[str, Any]] = []
        for h in self.hazards:
            if not bool(h.get("discovered")):
                continue
            blind_hazs.append({
                "id": h["id"],
                "x": h["x"],
                "y": h["y"],
                "kind": h.get("kind", "gas_plume"),
                "base_radius_m": h.get("base_radius_m", 0.45),
                "radius_m": h.get("radius_m", 0.45),
                "max_radius_m": h.get("max_radius_m", 0.90),
                "plume_cells": list(h.get("plume_cells") or []),
                "discovered": True,
            })

        return blind_survs, blind_hazs

    def _record_timeline_event_unlocked(self, ev_type: str, label: str, color: str = "#38bdf8") -> None:
        self.timeline_events.append({
            "step": int(self.step_count),
            "type": ev_type,
            "label": label,
            "color": color,
        })
        self.timeline_events = self.timeline_events[-24:]

    def _compute_wall_respecting_plume_unlocked(
        self, hx: float, hy: float, radius_m: float
    ) -> List[List[float]]:
        """BFS gas/smoke expansion that stops at solid walls and flows only through open doorways."""
        step_m = max(0.65, min(1.8, radius_m * 0.34))
        max_steps = max(2, min(7, int(math.ceil(radius_m / step_m))))
        lim = self.arena_half_size_m - 0.35
        visited = {(0, 0): 0}
        q = [(0, 0, 0)]
        cells: List[List[float]] = []
        while q and len(cells) < 72:
            gx, gy, d = q.pop(0)
            wx = hx + gx * step_m
            wy = hy + gy * step_m
            intensity = round(max(0.18, 1.0 - (d / float(max_steps + 1))), 2)
            cells.append([round(wx, 2), round(wy, 2), intensity, round(step_m, 2)])
            if d >= max_steps:
                continue
            for nx, ny in ((gx + 1, gy), (gx - 1, gy), (gx, gy + 1), (gx, gy - 1)):
                if (nx, ny) in visited:
                    continue
                nwx = hx + nx * step_m
                nwy = hy + ny * step_m
                if abs(nwx) > lim or abs(nwy) > lim:
                    continue
                if math.hypot(nwx - hx, nwy - hy) > radius_m * 1.15:
                    continue
                if self._segment_hits_wall_unlocked(wx, wy, nwx, nwy, pad=0.05):
                    continue
                visited[(nx, ny)] = d + 1
                q.append((nx, ny, d + 1))
        return cells

    def _filter_discovered_geometry_unlocked(
        self,
        masked_grid: np.ndarray,
        masked_sem: np.ndarray,
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Optional[List[float]]]:
        if not self.blind_mode:
            return (
                [dict(w) for w in self.interior_walls],
                [dict(e) for e in self.closed_enclosure_details],
                list(self.current_dynamic_xy) if (self.dynamic_enabled and len(self.current_dynamic_xy) >= 2) else None,
            )

        n = int(masked_grid.shape[0])
        res = float(self.grid.config.resolution_m)
        wh = float(self.world_half_size_m)
        base_sensor_r = _ray_range_for_size(self.arena_half_size_m)
        active_indices = np.where(self.active_mask)[0]
        if len(active_indices) > 0:
            active_xy = self.poses[active_indices, :2]
            active_ranges = np.array(
                [base_sensor_r * float(self._unit_spec(int(idx))["sensor_mult"]) for idx in active_indices],
                dtype=np.float32,
            )
        else:
            active_xy = np.zeros((0, 2), dtype=np.float32)
            active_ranges = np.zeros((0,), dtype=np.float32)

        def _is_point_discovered(px: float, py: float, extra_r: float = 0.0) -> bool:
            if active_xy.shape[0] > 0:
                d = np.hypot(active_xy[:, 0] - px, active_xy[:, 1] - py)
                if bool(np.any(d <= (active_ranges + extra_r))):
                    return True
            if n < 3 or res <= 0.0:
                return False
            c = int(np.clip(math.floor((px + wh) / res), 0, n - 1))
            r = int(np.clip(math.floor((py + wh) / res), 0, n - 1))
            r0, r1 = max(0, r - 1), min(n, r + 2)
            c0, c1 = max(0, c - 1), min(n, c + 2)
            patch_s = masked_sem[r0:r1, c0:c1]
            return bool(np.any(patch_s != SEMANTIC_UNKNOWN))

        def _is_segment_discovered(seg: Dict[str, Any]) -> bool:
            x1, y1 = float(seg["x1"]), float(seg["y1"])
            x2, y2 = float(seg["x2"]), float(seg["y2"])
            length = math.hypot(x2 - x1, y2 - y1)
            steps = max(4, min(48, int(math.ceil(length / max(0.25, res * 0.75)))))
            for k in range(steps + 1):
                t = k / float(steps)
                if _is_point_discovered(x1 + (x2 - x1) * t, y1 + (y2 - y1) * t, extra_r=0.25):
                    return True
            return False

        disc_walls: List[Dict[str, Any]] = []
        for idx_w, w in enumerate(self.interior_walls):
            if idx_w in self._discovered_wall_indices or _is_segment_discovered(w):
                self._discovered_wall_indices.add(idx_w)
                w_copy = dict(w)
                w_copy["discovered"] = True
                disc_walls.append(w_copy)

        disc_enclosures: List[Dict[str, Any]] = []
        for idx_e, enc in enumerate(self.closed_enclosure_details):
            if idx_e in self._discovered_enc_indices:
                enc_copy = dict(enc)
                enc_copy["discovered"] = True
                disc_enclosures.append(enc_copy)
                continue
            cx, cy = float(enc["center"][0]), float(enc["center"][1])
            half_diag = 0.5 * math.hypot(float(enc["width_m"]), float(enc["depth_m"]))
            if _is_point_discovered(cx, cy, extra_r=half_diag):
                self._discovered_enc_indices.add(idx_e)
                enc_copy = dict(enc)
                enc_copy["discovered"] = True
                disc_enclosures.append(enc_copy)

        disc_dyn: Optional[List[float]] = None
        if self.dynamic_enabled and len(self.current_dynamic_xy) >= 2:
            dx, dy = float(self.current_dynamic_xy[0]), float(self.current_dynamic_xy[1])
            if _is_point_discovered(dx, dy, extra_r=0.35):
                disc_dyn = list(self.current_dynamic_xy)

        return disc_walls, disc_enclosures, disc_dyn

    def _blind_rooms_unlocked(self, masked_grid: np.ndarray) -> List[Dict[str, Any]]:
        """Strict Fog-of-War: only expose rooms whose interior has been touched by discovered grid cells."""
        if not self.rooms:
            return []
        if not self.blind_mode:
            return [dict(r) for r in self.rooms]
        n = int(masked_grid.shape[0])
        res = float(self.grid.config.resolution_m)
        wh = float(self.world_half_size_m)
        visible: List[Dict[str, Any]] = []
        for rm in self.rooms:
            x1, y1 = float(rm.get("x1", 0.0)), float(rm.get("y1", 0.0))
            x2, y2 = float(rm.get("x2", 0.0)), float(rm.get("y2", 0.0))
            c0 = int(np.clip(math.floor((min(x1, x2) + wh) / res), 0, n - 1))
            c1 = int(np.clip(math.floor((max(x1, x2) + wh) / res), 0, n - 1))
            r0 = int(np.clip(math.floor((min(y1, y2) + wh) / res), 0, n - 1))
            r1 = int(np.clip(math.floor((max(y1, y2) + wh) / res), 0, n - 1))
            patch = masked_grid[r0 : r1 + 1, c0 : c1 + 1]
            if patch.size > 0 and bool(np.any(patch != UNEXPLORED)):
                visible.append(dict(rm))
        return visible

    def _build_robot_list_unlocked(self) -> List[Dict[str, Any]]:
        self._sync_roles_unlocked()
        peers_by_id: Dict[int, List[int]] = {i: [] for i in range(self.num_robots)}
        for a, b in self.comms_pairs:
            if 0 <= a < self.num_robots and 0 <= b < self.num_robots:
                peers_by_id[a].append(int(b))
                peers_by_id[b].append(int(a))

        surv_by_id = {s["id"]: s for s in self.survivors}
        surv_by_assigned = {
            int(s["assigned_robot_id"]): s
            for s in self.survivors
            if s.get("status") == "assigned" and s.get("assigned_robot_id") is not None
        }

        out: List[Dict[str, Any]] = []
        for i in range(self.num_robots):
            spec = self._unit_spec(i)
            ms = self.robot_mission_state[i]
            bat = round(float(self.battery_pct[i]), 1)
            tgt = self.targets[i] if (self.active_mask[i] and self.roles[i] in {"explorer", "charging"}) else None
            path_wps = self.planner.current_paths[i] if i < len(self.planner.current_paths) else []
            nav_cached = self._nav_path_cache.get(i)
            wp_left = len(nav_cached[1]) if (ms in {"rescue_pickup", "rescue_extract", "rtb_charge", "recall"} and nav_cached) else len(path_wps)
            p_dist = round(math.hypot(float(tgt[0]) - float(self.poses[i, 0]), float(tgt[1]) - float(self.poses[i, 1])), 1) if tgt else 0.0
            pol = self._policy_for_robot(i)

            if not self.active_mask[i]:
                reason = "Unit faulted / offline — awaiting operator recovery"
            elif ms == "dock_charging":
                reason = f"Fast-charging at Command Bay Dock ({bat:.0f}% → 100%)"
            elif ms == "rtb_charge":
                reason = f"Low battery ({bat:.0f}%) — returning via A* to Command Bay Charging Dock ({p_dist:.1f}m)"
            elif ms == "relay":
                reason = f"Stationary comms relay preserving mesh links ({len(peers_by_id[i])} peers)"
            elif ms == "rescue_extract":
                cid = self.carrying_survivor[i]
                sv = surv_by_id.get(cid) if cid else None
                hp_s = f" · {sv['health_pct']:.0f}% {sv.get('triage_level','').upper()}" if sv else ""
                reason = f"Extracting {cid or 'survivor'}{hp_s} to Command Bay via A* ({p_dist:.1f}m)"
            elif ms == "rescue_pickup":
                sv = surv_by_assigned.get(i)
                s_id = sv["id"] if sv else "survivor"
                hp_s = f" ({sv.get('triage_level','').upper()} {sv['health_pct']:.0f}%)" if sv else ""
                reason = f"Priority triage dispatch to {s_id}{hp_s} via A* ({p_dist:.1f}m)"
            elif i in self.robot_stair_transit:
                tr = self.robot_stair_transit[i]
                reason = f"Climbing physical stairs F{tr['from_floor']}→F{tr['to_floor']} ({int(tr['progress']*100)}%)"
            elif ms.startswith("climb_up_"):
                reason = f"Navigating via A* to Staircase Landing ({p_dist:.1f}m)"
            elif ms.startswith("f") and "_exploring" in ms:
                fl_cur = int(self.robot_floor[i])
                reason = f"Level {fl_cur} blind LiDAR sweep ({self._upper_floor_coverage_pct_unlocked(fl_cur):.0f}% L{fl_cur} mapped)"
            elif ms.startswith("f") and "_pickup" in ms:
                reason = f"Level {self.robot_floor[i]} — responding to discovered survivor"
            elif ms.startswith("f") and "_extract" in ms:
                reason = f"Level {self.robot_floor[i]} — carrying survivor down Staircase to Command Bay"
            elif ms == "teleop":
                reason = "Direct operator WASD teleoperation override"
            elif ms == "hold":
                reason = "Holding tactical position per commander order"
            elif ms == "recall":
                reason = f"Recalling to Command Bay ({p_dist:.1f}m)"
            elif i in self.sector_biases:
                bx, by = self.sector_biases[i]
                reason = f"Commander sector bias ({bx:.1f}, {by:.1f}) · {pol} ({wp_left} A* wps)"
            else:
                reason = f"{pol.replace('_', '+').upper()} frontier sweep · {p_dist:.1f}m to frontier ({wp_left} A* wps)"

            drain_est = max(0.04, 0.14 * float(spec["drain_mult"]))
            bat_eta = int(max(0.0, (bat - 24.0) / drain_est)) if bat > 24.0 else 0

            out.append({
                "id": i,
                "name": f"Robot_{i}",
                "x": float(self.poses[i, 0]),
                "y": float(self.poses[i, 1]),
                "z_level": round(float(self.robot_z_level[i]), 3) if i < len(self.robot_z_level) else 1.0,
                "z": round((float(self.robot_z_level[i]) - 1.0) * 4.2, 2) if i < len(self.robot_z_level) else 0.0,
                "floor": int(self.robot_floor[i]) if i < len(self.robot_floor) else 1,
                "on_stairs": bool(i in self.robot_stair_transit),
                "yaw": float(self.poses[i, 2]),
                "active": bool(self.active_mask[i]),
                "role": self.roles[i],
                "unit_class": self.unit_classes[i],
                "locomotion": get_locomotion_profile(self.unit_classes[i])["locomotion"],
                "locomotion_label": get_locomotion_profile(self.unit_classes[i])["label"],
                "foam_pct": round(float(self.foam_pct[i]), 1) if i < len(self.foam_pct) else 100.0,
                "o2_canisters": int(self.logistics.o2_canisters[i]) if i < len(self.logistics.o2_canisters) else 1,
                "veteran_trait": str(self.rover_memory.get(i).get("trait", "Active Squad")),
                "career_rescues": int(self.rover_memory.get(i).get("rescues", 0)),
                "speed_mult": float(spec["speed_mult"]),
                "sensor_mult": float(spec["sensor_mult"]),
                "team": self._team_of(i),
                "policy": pol,
                "mission_state": ms,
                "carrying_survivor_id": self.carrying_survivor[i],
                "battery_pct": bat,
                "distance_m": round(float(self.odometer_m[i]), 2),
                "local_cov_pct": self.comms.rover_coverage_pct(i, valid_mask=self._arena_valid_mask),
                "cells_discovered_count": self.comms.rover_discovered_cells(i),
                "v_lin": round(float(self.last_commands[i, 0]), 2) if self.active_mask[i] else 0.0,
                "w_ang": round(float(self.last_commands[i, 1]), 2) if self.active_mask[i] else 0.0,
                "cbf_interventions": int(self.cbf_interventions_per_robot[i]) if i < len(self.cbf_interventions_per_robot) else 0,
                "target": tgt,
                "explain": {
                    "reason": reason,
                    "waypoints_left": wp_left,
                    "path_dist_m": p_dist,
                    "comms_peers": peers_by_id[i],
                    "battery_eta_steps": bat_eta,
                },
            })
        return out

    def _ensure_cached_grids_unlocked(self, masked_grid: np.ndarray, masked_sem: np.ndarray) -> None:
        if (
            self._cached_grid_step != self.step_count
            or self._cached_grid_list is None
            or self._cached_sem_list is None
        ):
            self._cached_grid_list = masked_grid.tolist()
            self._cached_sem_list = masked_sem.tolist()
            self._cached_grid_step = self.step_count

    def _ensure_cached_b64_unlocked(self, masked_grid: np.ndarray, masked_sem: np.ndarray) -> Tuple[str, str]:
        if (
            self._cached_b64_step != self.step_count
            or self._cached_grid_b64 is None
            or self._cached_sem_b64 is None
        ):
            g_u8 = np.clip(masked_grid + 1, 0, 2).astype(np.uint8)
            s_u8 = np.clip(masked_sem, 0, 15).astype(np.uint8)
            self._cached_grid_b64 = base64.b64encode(g_u8.tobytes()).decode("ascii")
            self._cached_sem_b64 = base64.b64encode(s_u8.tobytes()).decode("ascii")
            self._cached_b64_step = self.step_count
        return self._cached_grid_b64, self._cached_sem_b64

    def _ensure_cached_hits_unlocked(self, as_b64: bool = False):
        if self._cached_hit_step != self.step_count or (as_b64 and self._cached_hit_b64 is None) or (not as_b64 and self._cached_hit_list is None):
            self.grid._sync_from_gpu_if_needed()
            clipped = np.where(
                self.grid.discovered_mask,
                np.clip(self.grid.hit_counts, 1, 15),
                0,
            ).astype(np.uint8)
            self._cached_hit_b64 = base64.b64encode(clipped.tobytes()).decode("ascii")
            if not as_b64:
                self._cached_hit_list = clipped.tolist()
            else:
                self._cached_hit_list = None
            self._cached_hit_step = self.step_count
        return self._cached_hit_b64 if as_b64 else self._cached_hit_list

    def _cached_discovered_geometry_unlocked(
        self,
        masked_grid: np.ndarray,
        masked_sem: np.ndarray,
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Optional[List[float]]]:
        if self._cached_geom_step == self.step_count and self._cached_disc_geom is not None:
            return self._cached_disc_geom
        res = self._filter_discovered_geometry_unlocked(masked_grid, masked_sem)
        self._cached_disc_geom = res
        self._cached_geom_step = self.step_count
        return res

    def _build_floors_summary_unlocked(self, blind: bool = True, include_grid_b64: bool = True) -> List[Dict[str, Any]]:
        """Build uniform per-floor summary list (Floors 1..N) for Live 3D, Arena Studio, and Replay."""
        masked_grid, masked_sem = self.grid.get_discovered_view()
        disc_walls_f1, _, _ = self._cached_discovered_geometry_unlocked(masked_grid, masked_sem)
        blind_survs_f1, _ = self._blind_triage_entities_unlocked()
        g1_b64, _ = self._ensure_cached_b64_unlocked(masked_grid, masked_sem) if include_grid_b64 else (None, None)

        out: List[Dict[str, Any]] = [
            {
                "floor": 1,
                "title": self.floor1_title,
                "discovered": True,
                "coverage_pct": round(float(self.reachable_coverage_pct), 1),
                "robots_count": sum(1 for i in range(self.num_robots) if self.robot_floor[i] == 1),
                "walls": disc_walls_f1 if blind else [dict(w) for w in self.interior_walls],
                "rooms": self._blind_rooms_unlocked(masked_grid) if blind else [dict(r) for r in self.rooms],
                "survivors": blind_survs_f1 if blind else [dict(s) for s in self.survivors],
                "grid_b64": g1_b64,
                "num_cells": int(self.grid.config.num_cells),
            }
        ]
        for fl in range(2, self.num_floors + 1):
            uf = self.upper_floors.get(fl)
            if not uf:
                continue
            ugrid: DiscoveredOccupancyGrid2D = uf["grid"]
            ug_view, us_view = ugrid.get_discovered_view()
            ug_u8 = np.clip(ug_view + 1, 0, 2).astype(np.uint8)
            us_u8 = np.clip(us_view, 0, 15).astype(np.uint8)
            ug_b64 = base64.b64encode(ug_u8.tobytes()).decode("ascii") if include_grid_b64 else None
            us_b64 = base64.b64encode(us_u8.tobytes()).decode("ascii") if include_grid_b64 else None
            st_below = self._stair_between_unlocked(fl - 1, fl)
            cov_u = self._upper_floor_coverage_pct_unlocked(fl)
            r_cnt = sum(1 for i in range(self.num_robots) if self.robot_floor[i] == fl)
            fl_disc = (not blind) or cov_u > 0.0 or r_cnt > 0 or bool(st_below and st_below.get("discovered"))
            if blind:
                w_list = [
                    {**dict(uf["walls"][wi]), "discovered": True}
                    for wi in sorted(uf["discovered_wall_indices"])
                    if 0 <= wi < len(uf["walls"])
                ]
                s_list = [dict(s) for s in uf["survivors"] if s.get("discovered")]
                # Reveal room labels on upper floors as their centers are scanned
                r_list = []
                n_u = int(ugrid.config.num_cells)
                res_u = float(ugrid.config.resolution_m)
                half_u = float(ugrid.config.half_size_m)
                for rm in uf.get("rooms", []):
                    c_i = int((float(rm.get("cx", 0.0)) + half_u) / max(1e-6, res_u))
                    r_i = int((float(rm.get("cy", 0.0)) + half_u) / max(1e-6, res_u))
                    if 0 <= r_i < n_u and 0 <= c_i < n_u and int(ug_view[r_i, c_i]) >= 0:
                        r_list.append(dict(rm))
            else:
                w_list = [{**dict(w), "discovered": True} for w in uf["walls"]]
                s_list = [dict(s) for s in uf["survivors"]]
                r_list = [dict(r) for r in uf.get("rooms", [])]
            out.append({
                "floor": fl,
                "title": uf["title"],
                "discovered": fl_disc,
                "coverage_pct": cov_u,
                "robots_count": r_cnt,
                "walls": w_list,
                "rooms": r_list,
                "survivors": s_list,
                "grid_b64": ug_b64,
                "sem_b64": us_b64,
                "num_cells": int(ugrid.config.num_cells),
            })
        return out

    def _record_history_unlocked(self, coverage_pct: float) -> None:
        active_cnt = int(np.sum(self.active_mask))
        point = {
            "step": int(self.step_count),
            "coverage": round(float(coverage_pct), 2),
            "reachable_cov": round(float(self.reachable_coverage_pct), 2),
            "mean_rover_cov": round(float(self.mean_rover_coverage_pct), 2),
            "active": active_cnt,
            "comms_links": int(self.comms_links),
        }
        if not self.history:
            self.history.append(point)
        elif self.history[-1]["step"] != point["step"]:
            self.history.append(point)
        else:
            self.history[-1] = point
        if len(self.history) > 300:
            self.history = self.history[-300:]

        # Lightweight breadcrumb trails per rover (for fast Analytics trail rendering)
        for i in range(self.num_robots):
            rx = round(float(self.poses[i, 0]), 2)
            ry = round(float(self.poses[i, 1]), 2)
            tr = self.trails[i]
            if not tr or math.hypot(rx - tr[-1][0], ry - tr[-1][1]) >= 0.35:
                tr.append([rx, ry])
                if len(tr) > 55:
                    del tr[0]

        if not self.record_replays:
            return

        masked_grid, masked_sem = self.grid.get_discovered_view()
        g_b64, s_b64 = self._ensure_cached_b64_unlocked(masked_grid, masked_sem)
        replay_walls, replay_encs, replay_dyn = self._cached_discovered_geometry_unlocked(masked_grid, masked_sem)
        blind_survs, blind_hazs = self._blind_triage_entities_unlocked()
        robots_snap = self._build_robot_list_unlocked()
        frame = {
            "step": int(self.step_count),
            "num_cells": int(self.grid.config.num_cells),
            "coverage": round(float(coverage_pct), 2),
            "reachable_cov": round(float(self.reachable_coverage_pct), 2),
            "mean_rover_cov": round(float(self.mean_rover_coverage_pct), 2),
            "active": active_cnt,
            "comms_links": int(self.comms_links),
            "comms_pairs": list(self.comms_pairs),
            "walls": replay_walls,
            "closed_enclosures": replay_encs,
            "dynamic_xy": replay_dyn,
            "grid_b64": g_b64,
            "sem_b64": s_b64,
            "robots": robots_snap,
            "survivors": blind_survs,
            "hazards": blind_hazs,
            "rescue_paths": [dict(p) for p in self.rescue_paths],
            "rescue_phase": self.rescue_phase,
            "num_floors": int(self.num_floors),
            "stairs": [dict(st) for st in self.stairs if st.get("discovered")],
            "floors": self._build_floors_summary_unlocked(blind=True, include_grid_b64=True),
            "competitive_stats": self._competitive_stats_unlocked() if self.competitive_mode else None,
        }
        if not self.replay_frames:
            self.replay_frames.append(frame)
        elif self.replay_frames[-1]["step"] != frame["step"]:
            self.replay_frames.append(frame)
        else:
            self.replay_frames[-1] = frame
        if len(self.replay_frames) > 220:
            self.replay_frames = self.replay_frames[-220:]

    def _update_comms_unlocked(self, pos_xy: np.ndarray) -> None:
        self._ensure_enclosure_masks_unlocked()
        comms_mask = self.active_mask.copy()
        if self.disaster.jamming_zones:
            for i in range(self.num_robots):
                if comms_mask[i] and self.disaster.is_point_jammed(
                    float(pos_xy[i, 0]), float(pos_xy[i, 1]), int(self.robot_floor[i])
                ):
                    comms_mask[i] = False
        shared_mask, links = self.comms.sync_and_exchange(
            self.grid,
            pos_xy,
            comms_mask,
            wall_segments=self.all_walls,
        )
        self.comms_links = int(links)
        self.comms_pairs = [list(p) for p in self.comms.last_active_pairs]
        vm = self._arena_valid_mask
        total_cov = self._arena_coverage_pct_unlocked()
        if vm is not None and vm.shape == shared_mask.shape and np.any(vm):
            raw_shared = round(float(np.mean(shared_mask[vm])) * 100.0, 2)
        else:
            raw_shared = round(float(np.mean(shared_mask)) * 100.0, 2)
        self.shared_coverage_pct = min(total_cov, raw_shared)
        raw_solo = self.comms.mean_rover_coverage_pct(self.active_mask, valid_mask=vm)
        self.mean_rover_coverage_pct = min(self.shared_coverage_pct, raw_solo)

    def apply_map_and_entrance(self, req: ApplyMapRequest) -> Dict[str, Any]:
        with self.lock:
            self.map_version += 1
            self.focused_robot_id = None
            self.num_robots = max(1, min(16, int(req.num_robots)))
            self.roles = ["explorer" for _ in range(self.num_robots)]
            self.arena_half_size_m = float(np.clip(req.half_size_m, 2.5, 2500.0))
            span_w, bay_w, bay_d = _effective_entrance_dims(self.arena_half_size_m, req.entrance)
            self.entrance = EntranceConfig(
                edge=req.entrance.edge,
                offset_m=req.entrance.offset_m,
                bay_depth_m=bay_d,
                bay_width_m=bay_w,
                door_width_m=span_w,
            )
            self.target_coverage_pct = float(req.target_coverage_pct)
            self.fault_mode = str(req.fault_mode)
            self.initial_fault_ids = [
                int(rid) for rid in (req.fault_robot_ids or []) if 0 <= int(rid) < self.num_robots
            ]
            self._scheduled_recover_ids = []
            self._custom_survivor_specs = req.spec.custom_survivors
            self._custom_hazard_specs = req.spec.custom_hazards
            self._desired_num_survivors = req.num_survivors
            self._desired_num_hazards = req.num_hazards
            self.dynamic_enabled = bool(req.enable_dynamic)
            self.map_title = req.spec.title
            self.map_rationale = req.spec.rationale
            self.building_type = str(getattr(req.spec, "building_type", "compound") or "compound")
            self.environment_type = str(getattr(req.spec, "environment_type", None) or (req.spec.model_extra or {}).get("environment_type") or "building")
            self.terrain_id = getattr(req.spec, "terrain_id", None) or (req.spec.model_extra or {}).get("terrain_id")
            self.terrain_props = list(getattr(req.spec, "terrain_props", None) or (req.spec.model_extra or {}).get("terrain_props") or [])
            self.damage_mode = str(getattr(req.spec, "damage_mode", "earthquake") or "earthquake")
            self.time_of_day = str(getattr(req.spec, "time_of_day", "day") or "day")
            self.rooms = [dict(r) for r in (getattr(req.spec, "rooms", None) or [])]
            spec_nf = int(getattr(req.spec, "num_floors", 2) or 2)
            self.num_floors = max(1, min(4, int(req.num_floors if req.num_floors is not None else spec_nf)))
            self.floor1_title = str(getattr(req.spec, "floor1_title", "Level 1 · Ground") or "Level 1 · Ground")
            up_in = getattr(req.spec, "upper_floors", None)
            st_in = getattr(req.spec, "stairs", None)
            if up_in and st_in and len(up_in) == (self.num_floors - 1):
                self._pending_upper_specs = [dict(u) for u in up_in]
                self._pending_stairs_specs = [dict(s) for s in st_in]
            else:
                self._pending_upper_specs = None
                self._pending_stairs_specs = None

            d_lim = max(0.8, self.arena_half_size_m * 0.85)
            ex, ey, safe_r = _doorway_entry_zone(self.arena_half_size_m, self.entrance)
            dx = float(np.clip(req.spec.dynamic_obstacle_xy[0] if len(req.spec.dynamic_obstacle_xy) >= 2 else d_lim * 0.4, -d_lim, d_lim))
            dy = float(np.clip(req.spec.dynamic_obstacle_xy[1] if len(req.spec.dynamic_obstacle_xy) >= 2 else -d_lim * 0.1, -d_lim, d_lim))
            if math.hypot(dx - ex, dy - ey) < safe_r + 0.6:
                dx = float(np.clip(-ex * 0.45, -d_lim, d_lim))
                dy = float(np.clip(0.5, -d_lim, d_lim))
            self.dynamic_xy = [round(dx, 2), round(dy, 2)]
            self.current_dynamic_xy = list(self.dynamic_xy) if self.dynamic_enabled else []

            raw_norm = [_normalize_segment(w, self.arena_half_size_m, self.entrance) for w in req.spec.walls[:420]]
            self.interior_walls = [w for w in raw_norm if w is not None]
            self.scorecard = validate_building_plan(
                self.interior_walls, self.rooms, self.arena_half_size_m, self.entrance.edge, self.entrance.offset_m
            )
            self._rebuild_geometry_unlocked()

            res = _grid_resolution_for_size(self.arena_half_size_m)
            ray_r = _ray_range_for_size(self.arena_half_size_m)
            self.grid = DiscoveredOccupancyGrid2D(
                GridConfig(half_size_m=self.world_half_size_m, resolution_m=res, max_range_m=ray_r),
                use_gpu="auto",
            )
            self.team_owner_grid = np.zeros(
                (self.grid.config.num_cells, self.grid.config.num_cells), dtype=np.uint8
            )
            self.comms = PeerCommsMapManager(
                num_robots=self.num_robots,
                comms_radius_m=max(4.5, self.arena_half_size_m * 0.38),
            )
            self.planner = FrontierRepulsionSwarm(
                SwarmPlannerConfig(
                    num_robots=self.num_robots,
                    arena_half_size_m=self.world_half_size_m,
                    min_target_separation_m=max(2.4, self.arena_half_size_m * 0.22),
                    max_target_distance_m=min(95.0, self.world_half_size_m * 1.15),
                    max_linear_speed=min(3.4, max(1.75, self.arena_half_size_m * 0.065)),
                    max_angular_speed=2.65,
                ),
                rl_policy=self.rl_policy,
            )
            self.planner.policy_mode = (
                "voronoi_astar" if str(self.policy_mode).startswith("plugin:") else self.policy_mode
            )

            self.source_mode = "internal"
            self._external_payload = None
            self.step_count = 0
            self.history = []
            self.replay_frames = []
            self.trails = [[] for _ in range(self.num_robots)]
            self.stop_reason = "active_exploration"
            self.auto_stopped = False
            self.unit_classes = self._compute_unit_classes()
            self.robot_mission_state = ["exploring" for _ in range(self.num_robots)]
            self.carrying_survivor = [None for _ in range(self.num_robots)]
            self.sector_biases = {}
            self.priority_waypoints = []
            self.no_go_zones = []
            self.teleop_overrides = {}
            self._nav_path_cache = {}
            self.odometer_m = np.zeros(self.num_robots, dtype=np.float32)
            self.cbf_interventions_total = 0
            self.cbf_interventions_per_robot = np.zeros(self.num_robots, dtype=np.int32)
            self.cbf_last_reason = ""
            self.chaos_events = []
            self.auction_bids = []
            self.repair_progress = {}
            self.repair_events = []
            self.timeline_events = []
            self.relay_hops = []
            self.stairwell_xy = [round(self.arena_half_size_m * 0.25, 2), round(self.arena_half_size_m * 0.25, 2)]
            self.cell_last_seen = np.full(
                (self.grid.config.num_cells, self.grid.config.num_cells), -1, dtype=np.int32
            )
            self.stall_steps = np.zeros(self.num_robots, dtype=np.int32)
            self.battery_pct = np.full(self.num_robots, 100.0, dtype=np.float32)
            self._progress_anchor_step = 0
            self._cached_grid_step = -1
            self._cached_b64_step = -1
            self._cached_hit_step = -1
            self._cached_geom_step = -1
            self._discovered_wall_indices = set()
            self._discovered_enc_indices = set()
            self._enc_cache_key = None

            mask = np.ones(self.num_robots, dtype=bool)
            for rid in self.initial_fault_ids:
                mask[rid] = False
            self.active_mask = mask
            self._prev_active_mask = mask.copy()
            self._sync_roles_unlocked()

            self.poses = np.array(self.initial_poses, dtype=np.float32)
            self._progress_anchors = self.poses[:, :2].copy()
            self.targets = [None for _ in range(self.num_robots)]
            self.last_commands = np.zeros((self.num_robots, 2), dtype=np.float32)
            self.running = True

            self._step_unlocked()
            return {
                "map_version": self.map_version,
                "title": self.map_title,
                "rationale": self.map_rationale,
                "arena_half_size_m": self.arena_half_size_m,
                "entrance_edge": self.entrance.edge,
                "entrance_offset_m": self.entrance.offset_m,
                "door_width_m": self.entrance.door_width_m,
                "walls_count": len(self.interior_walls),
                "closed_enclosures_count": len(self.closed_enclosure_details),
                "inaccessible_area_pct": self.inaccessible_area_pct,
                "survivors_total": len(self.survivors),
                "active_robots": int(np.sum(self.active_mask)),
                "fault_mode": self.fault_mode,
            }

    def reset(self) -> None:
        with self.lock:
            self.map_version += 1
            self._rebuild_geometry_unlocked()
            self.grid.reset()
            self.team_owner_grid = np.zeros(
                (self.grid.config.num_cells, self.grid.config.num_cells), dtype=np.uint8
            )
            self.comms.reset(self.grid.config.num_cells)
            self.planner.reset_targets()
            self.planner.policy_mode = (
                "voronoi_astar" if str(self.policy_mode).startswith("plugin:") else self.policy_mode
            )
            self.unit_classes = self._compute_unit_classes()
            self.robot_mission_state = ["exploring" for _ in range(self.num_robots)]
            self.carrying_survivor = [None for _ in range(self.num_robots)]
            self.sector_biases = {}
            self.priority_waypoints = []
            self.no_go_zones = []
            self.teleop_overrides = {}
            self._nav_path_cache = {}
            self.step_count = 0
            self.stop_reason = "active_exploration"
            self.auto_stopped = False
            self._scheduled_recover_ids = []
            self.odometer_m = np.zeros(self.num_robots, dtype=np.float32)
            self.cbf_interventions_total = 0
            self.cbf_interventions_per_robot = np.zeros(self.num_robots, dtype=np.int32)
            self.cbf_last_reason = ""
            self.chaos_events = []
            self.auction_bids = []
            self.repair_progress = {}
            self.repair_events = []
            self.timeline_events = []
            self.cell_last_seen = np.full(
                (self.grid.config.num_cells, self.grid.config.num_cells), -1, dtype=np.int32
            )
            self.stall_steps = np.zeros(self.num_robots, dtype=np.int32)
            self._progress_anchor_step = 0
            mask = np.ones(self.num_robots, dtype=bool)
            for rid in self.initial_fault_ids:
                if 0 <= rid < self.num_robots:
                    mask[rid] = False
            self.active_mask = mask
            self._prev_active_mask = mask.copy()
            self.battery_pct = np.full(self.num_robots, 100.0, dtype=np.float32)
            self.foam_pct = np.full(self.num_robots, 100.0, dtype=np.float32)
            self._sync_roles_unlocked()
            # Initialize Living Disaster Engine, Air-Ground Micro-Drones & Survivor Medical Profiles
            anchor_init = _command_bay_anchor(self.arena_half_size_m, self.entrance)
            self.disaster.reset(self.arena_half_size_m, self.num_floors)
            self.drones.reset(anchor_init, self.num_floors)
            self.crowd.reset(self.arena_half_size_m, anchor_init)
            self.logistics.reset(self.num_robots, self.unit_classes)
            self.blackbox_incidents = []
            initialize_survivor_medical_profiles(self.survivors)
            for uf in self.upper_floors.values():
                initialize_survivor_medical_profiles(uf.get("survivors", []))
            self._external_payload = None
            self.history = []
            self.replay_frames = []
            self.trails = [[] for _ in range(self.num_robots)]
            self.comms_links = 0
            self.comms_pairs = []
            self.shared_coverage_pct = 0.0
            self.mean_rover_coverage_pct = 0.0
            self._cached_grid_step = -1
            self._cached_b64_step = -1
            self._cached_hit_step = -1
            self._cached_geom_step = -1
            self._discovered_wall_indices = set()
            self._discovered_enc_indices = set()
            self._enc_cache_key = None
            self.current_dynamic_xy = list(self.dynamic_xy) if self.dynamic_enabled else []
            self.poses = np.array(self.initial_poses, dtype=np.float32)
            self._progress_anchors = self.poses[:, :2].copy()
            self.targets = [None for _ in range(self.num_robots)]
            self.last_commands = np.zeros((self.num_robots, 2), dtype=np.float32)
            if self.source_mode == "internal":
                self._step_unlocked()
            else:
                self._update_comms_unlocked(self.poses[:, :2])
                self._record_history_unlocked(0.0)

    def ingest_external_telemetry(self, data: Dict[str, Any]) -> Dict[str, Any]:
        with self.lock:
            self.source_mode = "isaac_sim"
            self.last_external_push = time.time()
            self.step_count = int(data.get("step", self.step_count))
            cleaned = dict(data)
            cov_val = float(cleaned.get("coverage", round(self.grid.coverage_ratio() * 100.0, 2)))
            cleaned["coverage"] = cov_val
            robots_in = cleaned.get("robots")
            if isinstance(robots_in, list) and len(robots_in) > 0:
                ext_xy = np.zeros((self.num_robots, 2), dtype=np.float32)
                for idx, bot in enumerate(robots_in[: self.num_robots]):
                    prev_x = float(self.poses[idx, 0])
                    prev_y = float(self.poses[idx, 1])
                    rx = float(bot.get("x", prev_x))
                    ry = float(bot.get("y", prev_y))
                    ryaw = float(bot.get("yaw", self.poses[idx, 2]))
                    step_dist = math.hypot(rx - prev_x, ry - prev_y)
                    if step_dist < 5.0:
                        self.odometer_m[idx] += step_dist
                    ext_xy[idx, 0] = rx
                    ext_xy[idx, 1] = ry
                    self.poses[idx, 0] = rx
                    self.poses[idx, 1] = ry
                    self.poses[idx, 2] = ryaw
                self._update_comms_unlocked(ext_xy)
            else:
                self._update_comms_unlocked(self.poses[:, :2])
            self._external_payload = cleaned
            self._evaluate_stop_condition_unlocked(cov_val)
            self._record_history_unlocked(cov_val)
            return {
                "status": "ok",
                "running": self.running,
                "stop_reason": self.stop_reason,
                "active_mask": self.active_mask.tolist(),
                "map_version": self.map_version,
                "focused_robot_id": self.focused_robot_id,
                "isaac_camera_mode": self.isaac_camera_mode,
            }

    def _sector_waypoint(self, robot_idx: int) -> Tuple[float, float]:
        if robot_idx in self.sector_biases:
            return self.sector_biases[robot_idx]
        lim = max(1.5, self.arena_half_size_m * 0.84)
        waypoints = [
            (-lim * 0.78, lim * 0.78),
            (-lim * 0.78, -lim * 0.78),
            (-lim * 0.35, lim * 0.38),
            (-lim * 0.35, -lim * 0.38),
            (lim * 0.07, lim * 0.78),
            (lim * 0.07, -lim * 0.78),
            (lim * 0.48, lim * 0.78),
            (lim * 0.48, -lim * 0.78),
            (lim * 0.80, lim * 0.80),
            (lim * 0.80, -lim * 0.80),
            (lim * 0.80, 0.0),
            (-lim * 0.25, 0.0),
        ]
        phase = (self.step_count // 28 + robot_idx) % len(waypoints)
        return waypoints[phase]

    def _step_unlocked(
        self,
        rl_stochastic: bool = False,
        rl_trace: Optional[List[Tuple[np.ndarray, int]]] = None,
    ) -> None:
        self._apply_fault_schedule_unlocked()
        had_dropout = self._handle_active_transitions_unlocked()

        self.grid._sync_from_gpu_if_needed()
        prev_disc = self.grid.discovered_mask.copy() if self.competitive_mode else None

        self.grid.clear_dynamic_obstacles()
        d_lim = max(0.8, self.arena_half_size_m * 0.85)
        ex, ey, safe_r = _doorway_entry_zone(self.arena_half_size_m, self.entrance)
        if self.dynamic_enabled:
            amp = max(0.45, self.arena_half_size_m * 0.06)
            dx = float(np.clip(self.dynamic_xy[0] + amp * math.sin(0.07 * self.step_count), -d_lim, d_lim))
            dy = float(np.clip(self.dynamic_xy[1] + amp * math.cos(0.06 * self.step_count), -d_lim, d_lim))
            if math.hypot(dx - ex, dy - ey) < safe_r + 0.5:
                dx = float(np.clip(-ex * 0.45, -d_lim, d_lim))
            cur_dyn = [round(dx, 2), round(dy, 2)]
            self.current_dynamic_xy = cur_dyn
            self.planner.update_dynamic_obstacle_estimate((dx, dy), dt=self.dt)
            pred_dyn_pts = self.planner.predicted_obstacle_points(dt=self.dt)
        else:
            dx, dy = 9999.0, 9999.0
            cur_dyn = None
            self.current_dynamic_xy = []
            pred_dyn_pts = []

        base_ray_r = _ray_range_for_size(self.arena_half_size_m)
        scans = []
        upper_scans: Dict[int, List[Any]] = {fl: [] for fl in self.upper_floors}
        range_factors: List[float] = []
        for i in range(self.num_robots):
            spec = self._unit_spec(i)
            range_factors.append(float(spec["sensor_mult"]))
            if not self.active_mask[i] or i in self.robot_stair_transit:
                continue
            r_range = float(np.clip(base_ray_r * float(spec["sensor_mult"]), 3.5, max(16.0, base_ray_r * 1.4)))
            # Smoke visibility degradation near active discovered fire/gas plumes (-38% LiDAR range in dense smoke)
            if self.robot_floor[i] == 1 and self.hazards:
                for hz_sm in self.hazards:
                    if hz_sm.get("discovered") and math.hypot(float(self.poses[i, 0]) - float(hz_sm["x"]), float(self.poses[i, 1]) - float(hz_sm["y"])) < float(hz_sm.get("radius_m", 0.6)) + 3.0:
                        r_range = max(2.6, r_range * 0.62)
                        break
            n_rays = int(spec["num_rays"])
            r_fl = int(self.robot_floor[i])
            if r_fl == 1:
                rel_ang, dists, sems = simulate_2d_rays(
                    self.poses[i, :2],
                    float(self.poses[i, 2]),
                    wall_segments=self.all_walls,
                    dynamic_xy=cur_dyn,
                    hazards=self.hazards,
                    max_range_m=r_range,
                    num_rays=n_rays,
                )
                scans.append(
                    (
                        (float(self.poses[i, 0]), float(self.poses[i, 1])),
                        float(self.poses[i, 2]),
                        rel_ang,
                        dists,
                        sems,
                    )
                )
            elif r_fl in self.upper_floors:
                uf = self.upper_floors[r_fl]
                rel_ang, dists, sems = simulate_2d_rays(
                    self.poses[i, :2],
                    float(self.poses[i, 2]),
                    wall_segments=uf["all_walls"],
                    dynamic_xy=None,
                    hazards=[],
                    max_range_m=r_range,
                    num_rays=n_rays,
                )
                upper_scans[r_fl].append(
                    (
                        (float(self.poses[i, 0]), float(self.poses[i, 1])),
                        float(self.poses[i, 2]),
                        rel_ang,
                        dists,
                        sems,
                    )
                )
        if scans:
            self.grid.update_from_rays_batch(scans)
        for fl_u, sc_u in upper_scans.items():
            if sc_u:
                self.upper_floors[fl_u]["grid"].update_from_rays_batch(sc_u)

        # IRL Blind Staircase Discovery & Automatic Multi-Floor Swarm Balancing
        stair_det_r = max(4.2, base_ray_r * 0.78)
        active_total = int(np.sum(self.active_mask))
        for st_obj in self.stairs:
            f_low = int(st_obj["from_floor"])
            f_high = int(st_obj["to_floor"])
            bx, by = float(st_obj["bot_xy"][0]), float(st_obj["bot_xy"][1])
            if not st_obj.get("discovered"):
                for i in np.where(self.active_mask)[0]:
                    idx_s = int(i)
                    if self.robot_floor[idx_s] == f_low and idx_s not in self.robot_stair_transit:
                        if math.hypot(float(self.poses[idx_s, 0]) - bx, float(self.poses[idx_s, 1]) - by) <= stair_det_r:
                            st_obj["discovered"] = True
                            self._record_timeline_event_unlocked(
                                "stair_found",
                                f"Staircase F{f_low}→F{f_high} Discovered (R{idx_s})",
                                "#a78bfa",
                            )
                            break
            # Once discovered, automatically allocate rovers to climb upstairs (like real multi-floor SAR!)
            if st_obj.get("discovered") and active_total >= 4:
                cov_low = self.reachable_coverage_pct if f_low == 1 else self._upper_floor_coverage_pct_unlocked(f_low)
                if cov_low >= 18.0:
                    floors_above = max(1, self.num_floors - f_low)
                    target_above = max(2, min(active_total - 2, round(active_total * (floors_above / float(self.num_floors)) * 0.85)))
                    self._dispatch_rovers_upstairs_unlocked(from_fl=f_low, count=target_above)

        if prev_disc is not None:
            self._update_team_ownership_unlocked(prev_disc)

        self._infer_closed_enclosures_unlocked()
        self._update_triage_and_rescue_unlocked(cur_dyn)

        # Clear reached priority waypoints
        if self.priority_waypoints:
            remaining_wps: List[Dict[str, Any]] = []
            for wp in self.priority_waypoints:
                wpx, wpy = float(wp["x"]), float(wp["y"])
                reached = False
                for i in np.where(self.active_mask)[0]:
                    if math.hypot(float(self.poses[i, 0]) - wpx, float(self.poses[i, 1]) - wpy) <= 1.15:
                        reached = True
                        break
                if not reached:
                    remaining_wps.append(wp)
            self.priority_waypoints = remaining_wps

        # Assign priority waypoints to closest free explorer
        wp_assign: Dict[int, Tuple[float, float]] = {}
        if self.priority_waypoints:
            taken_bots = set()
            for wp in self.priority_waypoints:
                wpx, wpy = float(wp["x"]), float(wp["y"])
                best_id, best_d = None, 1e9
                for i in range(self.num_robots):
                    if (
                        not self.active_mask[i]
                        or i in taken_bots
                        or self.roles[i] != "explorer"
                        or self.robot_mission_state[i] != "exploring"
                    ):
                        continue
                    d = math.hypot(float(self.poses[i, 0]) - wpx, float(self.poses[i, 1]) - wpy)
                    if d < best_d:
                        best_d = d
                        best_id = i
                if best_id is not None:
                    wp_assign[best_id] = (wpx, wpy)
                    taken_bots.add(best_id)

        # Only normal exploring Floor-1 robots participate in Floor-1 frontier planning
        explorer_mask = np.zeros(self.num_robots, dtype=bool)
        for i in range(self.num_robots):
            if (
                self.active_mask[i]
                and self.robot_floor[i] == 1
                and i not in self.robot_stair_transit
                and float(self.battery_pct[i]) >= 20.0
                and self.robot_mission_state[i] == "exploring"
                and i not in wp_assign
            ):
                explorer_mask[i] = True

        self.planner.policy_mode = self.policy_mode
        commands, info = self.planner.compute_commands(
            self.grid,
            self.poses,
            active_mask=explorer_mask,
            dyn_obstacle_xy=(dx, dy),
            dt=self.dt,
            force_replan=had_dropout,
            per_robot_policies=self._per_robot_policies(),
            no_go_zones=self.no_go_zones,
            sector_biases=self.sector_biases,
            robot_range_factors=range_factors,
            rl_stochastic=rl_stochastic,
            rl_trace=rl_trace,
            arena_half_limit_m=max(1.0, self.arena_half_size_m - 0.45),
            effective_coverage_ratio=float(self.reachable_coverage_pct) / 100.0,
        )

        # Map survivor assignments for fast lookup
        surv_by_assigned: Dict[int, Dict[str, Any]] = {}
        surv_by_carrier: Dict[int, Dict[str, Any]] = {}
        for s in self.survivors:
            if s.get("status") == "assigned" and s.get("assigned_robot_id") is not None:
                surv_by_assigned[int(s["assigned_robot_id"])] = s
            elif s.get("status") == "carried" and s.get("carrier_robot_id") is not None:
                surv_by_carrier[int(s["carrier_robot_id"])] = s

        anchor_x, anchor_y = _command_bay_anchor(self.arena_half_size_m, self.entrance)
        masked_grid_nav, masked_sem_nav = self.grid.get_discovered_view()

        # Rolling 14-step net displacement check to catch slow wall-hugging stalls
        check_progress = (self.step_count - self._progress_anchor_step) >= 14
        fallback_dark_targets: List[Tuple[float, float]] = []

        limit = self.world_half_size_m - 0.25
        pad = 0.08
        min_sep = 0.36
        dyn_avoid_r = 1.45
        dyn_clearance_r = 0.52
        speed_scale = float(np.clip(self.arena_half_size_m / 7.5, 1.1, 140.0))
        active_indices = np.where(self.active_mask)[0]
        updated_targets: List[Optional[List[float]]] = [None for _ in range(self.num_robots)]
        steer_wps = list(info.get("steer_waypoints") or info.get("targets") or [])
        frontier_tgts = list(info.get("targets") or [])
        if self.policy_mode.startswith("plugin:") and (self.step_count % 4 == 0):
            try:
                f_cells = self.grid.find_frontier_cells()
                f_world = [
                    self.grid.grid_to_world(int(r), int(c))
                    for r, c in f_cells[:: max(1, len(f_cells) // 60)]
                ]
                plugin_ctx = {
                    "robots": [
                        {
                            "id": int(k),
                            "x": float(self.poses[k, 0]),
                            "y": float(self.poses[k, 1]),
                            "yaw": float(self.poses[k, 2]),
                            "active": bool(self.active_mask[k]),
                            "role": self.roles[k],
                        }
                        for k in range(self.num_robots)
                    ],
                    "frontiers": f_world,
                    "arena_half_size_m": self.arena_half_size_m,
                    "step": int(self.step_count),
                }
                p_targets = run_plugin_policy(self.policy_mode, plugin_ctx)
                if p_targets:
                    for rid_p, pt_p in p_targets.items():
                        if 0 <= rid_p < len(frontier_tgts):
                            frontier_tgts[rid_p] = pt_p
                            steer_wps[rid_p] = pt_p
            except Exception:
                pass
        now_t = time.time()

        def _pose_clear(px_c: float, py_c: float, w_pad: float, ignore_nogo: bool = False, keep_inside: bool = False) -> bool:
            if not self._inside_playable_bounds_unlocked(px_c, py_c, margin=0.10):
                return False
            if keep_inside and (abs(px_c) > self.arena_half_size_m - 0.14 or abs(py_c) > self.arena_half_size_m - 0.14):
                return False
            if math.hypot(px_c - dx, py_c - dy) < dyn_clearance_r:
                return False
            if not ignore_nogo and self.no_go_zones:
                for ng in self.no_go_zones:
                    if math.hypot(px_c - float(ng["x"]), py_c - float(ng["y"])) < float(ng.get("radius_m", 2.0)) * 0.82:
                        return False
            return not self._hits_any_wall_vec(px_c, py_c, w_pad)

        def _move_clear(x0: float, y0: float, x1: float, y1: float, w_pad: float, ignore_nogo: bool = False, keep_inside: bool = False) -> bool:
            step_len = math.hypot(x1 - x0, y1 - y0)
            sub_stride = max(0.09, step_len / 20.0)
            n_sub = max(1, min(32, int(math.ceil(step_len / sub_stride))))
            for k in range(1, n_sub + 1):
                frac = k / float(n_sub)
                if not _pose_clear(x0 + (x1 - x0) * frac, y0 + (y1 - y0) * frac, w_pad, ignore_nogo=ignore_nogo, keep_inside=keep_inside):
                    return False
            return True

        for i in active_indices:
            idx = int(i)
            spec = self._unit_spec(idx)
            cls_speed = float(spec["speed_mult"])
            if self.robot_mission_state[idx] in {"rescue_pickup", "rescue_extract"}:
                cls_speed *= 1.42
            cls_drain = float(spec["drain_mult"])

            if not self.auto_recharge_enabled and (self.roles[idx] == "relay" or float(self.battery_pct[idx]) < 20.0):
                self.roles[idx] = "relay"
                self.robot_mission_state[idx] = "relay"
                self.last_commands[idx, 0] = 0.0
                self.last_commands[idx, 1] = 0.0
                self.planner.release_robot_target(idx)
                updated_targets[idx] = None
                relay_drain = 0.0022 * self.dt * 4.0
                self.battery_pct[idx] = max(0.0, float(self.battery_pct[idx]) - relay_drain)
                if self.battery_pct[idx] <= 0.0:
                    self.active_mask[idx] = False
                continue

            cur_x, cur_y = float(self.poses[idx, 0]), float(self.poses[idx, 1])
            yaw = float(self.poses[idx, 2])
            m_state = self.robot_mission_state[idx]

            # ── A) SMOOTH STEP-BY-STEP PHYSICAL 3D STAIRCASE CLIMBING / DESCENDING ──
            if idx in self.robot_stair_transit:
                tr = self.robot_stair_transit[idx]
                tr["progress"] = min(1.0, float(tr["progress"]) + 0.085)
                p_st = float(tr["progress"])
                sx0, sy0 = float(tr["start_xy"][0]), float(tr["start_xy"][1])
                sx1, sy1 = float(tr["end_xy"][0]), float(tr["end_xy"][1])
                nx_st = sx0 + (sx1 - sx0) * p_st
                ny_st = sy0 + (sy1 - sy0) * p_st
                self.poses[idx, 0], self.poses[idx, 1] = nx_st, ny_st
                self.poses[idx, 2] = math.atan2(sy1 - sy0, sx1 - sx0)
                f_a, f_b = int(tr["from_floor"]), int(tr["to_floor"])
                self.robot_z_level[idx] = f_a + (f_b - f_a) * p_st
                self.odometer_m[idx] += math.hypot(nx_st - cur_x, ny_st - cur_y)
                self.last_commands[idx, 0] = 1.15
                self.last_commands[idx, 1] = 0.0
                updated_targets[idx] = [round(sx1, 2), round(sy1, 2)]
                for uf_c in self.upper_floors.values():
                    for sv_c in uf_c["survivors"]:
                        if sv_c.get("carrier_robot_id") == idx and sv_c.get("status") == "carried":
                            sv_c["x"], sv_c["y"] = round(nx_st, 2), round(ny_st, 2)
                if p_st >= 1.0:
                    self.robot_floor[idx] = f_b
                    self.robot_z_level[idx] = float(f_b)
                    self.robot_stair_transit.pop(idx, None)
                    self._nav_path_cache.pop(idx, None)
                    self.stall_steps[idx] = 0
                    carrying_up = any(
                        sv_c.get("carrier_robot_id") == idx and sv_c.get("status") == "carried"
                        for uf_c in self.upper_floors.values() for sv_c in uf_c["survivors"]
                    )
                    if carrying_up:
                        self.robot_mission_state[idx] = "f1_upper_extract" if f_b == 1 else f"f{f_b}_extract"
                    else:
                        self.robot_mission_state[idx] = "exploring" if f_b == 1 else f"f{f_b}_exploring"
                        if f_b > f_a:
                            self._record_timeline_event_unlocked("floor_climb", f"R{idx} Reached Level {f_b}", "#a78bfa")
                continue

            if self.robot_floor[idx] == 1 and m_state == "f1_upper_extract":
                carried_sv = None
                for uf_c in self.upper_floors.values():
                    for sv_c in uf_c["survivors"]:
                        if sv_c.get("carrier_robot_id") == idx and sv_c.get("status") == "carried":
                            carried_sv = sv_c
                            sv_c["x"], sv_c["y"] = round(cur_x, 2), round(cur_y, 2)
                            break
                if carried_sv is not None and math.hypot(cur_x - anchor_x, cur_y - anchor_y) <= max(2.0, self.arena_half_size_m * 0.095):
                    carried_sv["status"] = "rescued"
                    carried_sv["carrier_robot_id"] = None
                    carried_sv["health_pct"] = 98.0
                    carried_sv["triage_level"] = "stabilized"
                    self.carrying_survivor[idx] = None
                    self.robot_mission_state[idx] = "exploring"
                    self._record_timeline_event_unlocked("rescued", f"{carried_sv['id']} Extracted to Command Bay!", "#10b981")

            # ── B) SIMULTANEOUS UPPER-FLOOR (LEVELS 2..4) REAL LIDAR + A* AUTONOMY ──
            if self.robot_floor[idx] >= 2:
                fl_cur = int(self.robot_floor[idx])
                self.robot_z_level[idx] = float(fl_cur)
                uf = self.upper_floors.get(fl_cur)
                if uf is None:
                    self.robot_floor[idx] = 1
                    self.robot_z_level[idx] = 1.0
                    continue
                ah_u = float(self.arena_half_size_m)
                r_u = float(np.clip(base_ray_r * float(spec["sensor_mult"]), 4.0, 16.0))
                for wi_u, w_u in enumerate(uf["walls"]):
                    if wi_u not in uf["discovered_wall_indices"]:
                        if _segment_distance_to_point(w_u, cur_x, cur_y) <= r_u:
                            uf["discovered_wall_indices"].add(wi_u)

                s_det_r = max(3.8, ah_u * 0.22)
                pick_r = max(1.65, ah_u * 0.075)
                stair_down = self._stair_between_unlocked(fl_cur - 1, fl_cur)
                stair_up = self._stair_between_unlocked(fl_cur, fl_cur + 1)
                carrying_u = None
                for uf_any in self.upper_floors.values():
                    for sv_any in uf_any["survivors"]:
                        if sv_any.get("carrier_robot_id") == idx and sv_any.get("status") == "carried":
                            carrying_u = sv_any
                            sv_any["x"], sv_any["y"] = round(cur_x, 2), round(cur_y, 2)
                for sv_u in uf["survivors"]:
                    if not sv_u["discovered"] and math.hypot(cur_x - sv_u["x"], cur_y - sv_u["y"]) <= s_det_r:
                        sv_u["discovered"] = True
                        sv_u["status"] = "discovered"
                        self._record_timeline_event_unlocked("survivor_found", f"{sv_u['id']} Found on Level {fl_cur}", "#34d399")

                ugrid: DiscoveredOccupancyGrid2D = uf["grid"]
                ug_mask, us_mask = ugrid.get_discovered_view()

                def _upper_astar_next(gx_t: float, gy_t: float) -> Tuple[float, float]:
                    cached = self._nav_path_cache.get(idx)
                    wps_u: List[List[float]] = []
                    if cached is not None and self.stall_steps[idx] < 2 and (self.step_count - cached[0]) < 10 and cached[1]:
                        wps_u = cached[1]
                        while len(wps_u) > 1 and math.hypot(cur_x - float(wps_u[0][0]), cur_y - float(wps_u[0][1])) < 0.85:
                            wps_u.pop(0)
                    if len(wps_u) < 2:
                        wps_u = _compute_astar_rescue_path(
                            ug_mask, us_mask, self.world_half_size_m,
                            ugrid.config.resolution_m, (cur_x, cur_y), (gx_t, gy_t),
                            max_expansions=5000,
                        )
                        self._nav_path_cache[idx] = (self.step_count, list(wps_u))
                    if len(wps_u) >= 2:
                        for pt in wps_u[1:]:
                            if math.hypot(float(pt[0]) - cur_x, float(pt[1]) - cur_y) >= 1.05:
                                return float(pt[0]), float(pt[1])
                        return float(wps_u[-1][0]), float(wps_u[-1][1])
                    return gx_t, gy_t

                u_goal_x, u_goal_y = cur_x, cur_y
                if carrying_u is not None and stair_down is not None:
                    self.robot_mission_state[idx] = f"f{fl_cur}_extract"
                    tx_d, ty_d = float(stair_down["top_xy"][0]), float(stair_down["top_xy"][1])
                    if math.hypot(cur_x - tx_d, cur_y - ty_d) <= max(1.9, ah_u * 0.08):
                        self.robot_stair_transit[idx] = {
                            "from_floor": fl_cur,
                            "to_floor": fl_cur - 1,
                            "start_xy": [tx_d, ty_d],
                            "end_xy": list(stair_down["bot_xy"]),
                            "progress": 0.0,
                        }
                        continue
                    u_goal_x, u_goal_y = _upper_astar_next(tx_d, ty_d)
                    updated_targets[idx] = [round(tx_d, 2), round(ty_d, 2)]
                elif m_state == f"climb_up_{fl_cur + 1}" and stair_up is not None:
                    bx_u, by_u = float(stair_up["bot_xy"][0]), float(stair_up["bot_xy"][1])
                    if math.hypot(cur_x - bx_u, cur_y - by_u) <= max(1.9, ah_u * 0.08):
                        self.robot_stair_transit[idx] = {
                            "from_floor": fl_cur,
                            "to_floor": fl_cur + 1,
                            "start_xy": [bx_u, by_u],
                            "end_xy": list(stair_up["top_xy"]),
                            "progress": 0.0,
                        }
                        continue
                    u_goal_x, u_goal_y = _upper_astar_next(bx_u, by_u)
                    updated_targets[idx] = [round(bx_u, 2), round(by_u, 2)]
                else:
                    target_sv = None
                    for sv_u in uf["survivors"]:
                        if sv_u["discovered"] and sv_u["status"] in {"discovered", "assigned"}:
                            aid = sv_u.get("assigned_robot_id")
                            if aid in (None, idx) or (aid is not None and (not self.active_mask[int(aid)] or self.robot_floor[int(aid)] != fl_cur)):
                                sv_u["assigned_robot_id"] = idx
                                sv_u["status"] = "assigned"
                                target_sv = sv_u
                                break
                    if target_sv is not None:
                        self.robot_mission_state[idx] = f"f{fl_cur}_pickup"
                        sx_t, sy_t = float(target_sv["x"]), float(target_sv["y"])
                        if math.hypot(cur_x - sx_t, cur_y - sy_t) <= pick_r and can_medic_extract(target_sv):
                            target_sv["status"] = "carried"
                            target_sv["carrier_robot_id"] = idx
                            self.carrying_survivor[idx] = target_sv["id"]
                            self.robot_mission_state[idx] = f"f{fl_cur}_extract"
                            self._nav_path_cache.pop(idx, None)
                        u_goal_x, u_goal_y = _upper_astar_next(sx_t, sy_t)
                        updated_targets[idx] = [round(sx_t, 2), round(sy_t, 2)]
                    else:
                        self.robot_mission_state[idx] = f"f{fl_cur}_exploring"
                        f_xy_u, _ = ugrid.find_frontier_cells(max_candidates=64, robot_xy=(cur_x, cur_y))
                        best_f = None
                        best_fsc = 1e9
                        ang_b = (idx * 2.2 + (self.step_count * 0.45 if self.stall_steps[idx] >= 3 else 0.0)) % 6.283
                        sec_x, sec_y = math.cos(ang_b) * ah_u * 0.52, math.sin(ang_b) * ah_u * 0.52
                        if len(f_xy_u) > 0:
                            for k_f in range(len(f_xy_u)):
                                wx_f, wy_f = float(f_xy_u[k_f, 0]), float(f_xy_u[k_f, 1])
                                if abs(wx_f) > ah_u - 0.5 or abs(wy_f) > ah_u - 0.5:
                                    continue
                                if self._hits_upper_wall_vec(fl_cur, wx_f, wy_f, 0.25):
                                    continue
                                d_f = math.hypot(wx_f - cur_x, wy_f - cur_y)
                                if d_f < 0.8:
                                    continue
                                sc_f = d_f + 0.35 * math.hypot(wx_f - sec_x, wy_c - sec_y if False else wy_f - sec_y)
                                if sc_f < best_fsc:
                                    best_fsc = sc_f
                                    best_f = (wx_f, wy_f)
                        if best_f is None:
                            ang_p = self.step_count * 0.04 + idx * 2.1
                            best_f = (math.cos(ang_p) * ah_u * 0.58, math.sin(ang_p) * ah_u * 0.58)
                        u_goal_x, u_goal_y = _upper_astar_next(best_f[0], best_f[1])
                        updated_targets[idx] = [round(best_f[0], 2), round(best_f[1], 2)]

                rep_ux, rep_uy = 0.0, 0.0
                for j_o in active_indices:
                    jo = int(j_o)
                    if jo == idx or self.robot_floor[jo] != fl_cur or jo in self.robot_stair_transit:
                        continue
                    dx_p = cur_x - float(self.poses[jo, 0])
                    dy_p = cur_y - float(self.poses[jo, 1])
                    dp = math.hypot(dx_p, dy_p)
                    if 1e-4 < dp < 0.55:
                        rep_ux += (dx_p / dp) * 0.14
                        rep_uy += (dy_p / dp) * 0.14

                gdx2, gdy2 = u_goal_x - cur_x, u_goal_y - cur_y
                des_yaw2 = math.atan2(gdy2, gdx2) if math.hypot(gdx2, gdy2) > 1e-3 else yaw
                yerr2 = (des_yaw2 - yaw + math.pi) % (2.0 * math.pi) - math.pi
                v2 = (1.42 if abs(yerr2) < 0.65 else 0.45) * speed_scale * cls_speed
                w2 = float(np.clip(5.2 * yerr2, -5.6, 5.6))
                ny2 = (yaw + w2 * self.dt + math.pi) % (2.0 * math.pi) - math.pi
                lim2 = ah_u - 0.32
                cx2 = float(np.clip(cur_x + v2 * math.cos(ny2) * self.dt + rep_ux, -lim2, lim2))
                cy2 = float(np.clip(cur_y + v2 * math.sin(ny2) * self.dt + rep_uy, -lim2, lim2))
                moved2 = False
                if not self._hits_upper_wall_seg(fl_cur, cur_x, cur_y, cx2, cy2, 0.14):
                    self.poses[idx, 0], self.poses[idx, 1] = cx2, cy2
                    moved2 = True
                elif not self._hits_upper_wall_seg(fl_cur, cur_x, cur_y, cx2, cur_y, 0.14):
                    self.poses[idx, 0] = cx2
                    moved2 = True
                elif not self._hits_upper_wall_seg(fl_cur, cur_x, cur_y, cur_x, cy2, 0.14):
                    self.poses[idx, 1] = cy2
                    moved2 = True
                else:
                    for a_off in (0.7, -0.7, 1.4, -1.4, 2.2, -2.2, math.pi):
                        sd2 = min(0.28, 0.18 * speed_scale * cls_speed)
                        tx2 = float(np.clip(cur_x + sd2 * math.cos(ny2 + a_off), -lim2, lim2))
                        ty2 = float(np.clip(cur_y + sd2 * math.sin(ny2 + a_off), -lim2, lim2))
                        if not self._hits_upper_wall_vec(fl_cur, tx2, ty2, 0.08):
                            self.poses[idx, 0], self.poses[idx, 1] = tx2, ty2
                            ny2 = (ny2 + a_off + math.pi) % (2.0 * math.pi) - math.pi
                            moved2 = True
                            break
                self.poses[idx, 2] = ny2
                step_d2 = math.hypot(float(self.poses[idx, 0]) - cur_x, float(self.poses[idx, 1]) - cur_y)
                if moved2 and step_d2 >= 0.04:
                    self.odometer_m[idx] += step_d2
                    self.stall_steps[idx] = max(0, int(self.stall_steps[idx]) - 1)
                else:
                    self.stall_steps[idx] += 1
                    self._nav_path_cache.pop(idx, None)
                    # 12-ray open-corridor escape when stuck against an upper-floor wall/corner
                    if self.stall_steps[idx] >= 4:
                        best_ang2 = None
                        best_sc2 = -1e9
                        g_ang2 = math.atan2(u_goal_y - cur_y, u_goal_x - cur_x)
                        for k_ray in range(12):
                            a_try = (k_ray * (2.0 * math.pi / 12.0)) - math.pi
                            clear_d = 0.0
                            for probe_d in (0.35, 0.70, 1.15):
                                px_t = float(np.clip(cur_x + probe_d * math.cos(a_try), -lim2, lim2))
                                py_t = float(np.clip(cur_y + probe_d * math.sin(a_try), -lim2, lim2))
                                if not self._hits_upper_wall_vec(fl_cur, px_t, py_t, 0.14):
                                    clear_d = probe_d
                                else:
                                    break
                            if clear_d >= 0.35:
                                align = math.cos(a_try - g_ang2)
                                sc_try = clear_d * 2.2 + 0.55 * align
                                if sc_try > best_sc2:
                                    best_sc2 = sc_try
                                    best_ang2 = a_try
                        if best_ang2 is not None:
                            esc_d = min(0.34, 0.24 * speed_scale * cls_speed)
                            ex2 = float(np.clip(cur_x + esc_d * math.cos(best_ang2), -lim2, lim2))
                            ey2 = float(np.clip(cur_y + esc_d * math.sin(best_ang2), -lim2, lim2))
                            if not self._hits_upper_wall_vec(fl_cur, ex2, ey2, 0.08):
                                self.poses[idx, 0], self.poses[idx, 1] = ex2, ey2
                                self.poses[idx, 2] = best_ang2
                                self.stall_steps[idx] = 0
                                moved2 = True
                self.last_commands[idx, 0] = round(v2 if moved2 else 0.25, 2)
                self.last_commands[idx, 1] = round(w2, 2)
                drain2 = (0.015 * abs(v2) + 0.003 * abs(w2)) * self.dt * 3.5 * cls_drain
                self.battery_pct[idx] = max(25.0, float(self.battery_pct[idx]) - drain2)
                continue

            self.robot_z_level[idx] = 1.0

            # Autonomous Charging Dock: trigger RTB when battery < 24% (unless actively carrying survivor)
            if (
                self.auto_recharge_enabled
                and float(self.battery_pct[idx]) < 24.0
                and m_state not in {"rtb_charge", "dock_charging", "rescue_extract", "teleop"}
            ):
                self.roles[idx] = "charging"
                self.robot_mission_state[idx] = "rtb_charge"
                m_state = "rtb_charge"
                self.planner.release_robot_target(idx)
                self._nav_path_cache.pop(idx, None)

            # Fast-charging at Command Bay Dock
            if m_state == "dock_charging":
                self.last_commands[idx, 0] = 0.0
                self.last_commands[idx, 1] = 0.0
                updated_targets[idx] = [round(anchor_x, 2), round(anchor_y, 2)]
                self.battery_pct[idx] = min(100.0, float(self.battery_pct[idx]) + 8.5)
                if self.battery_pct[idx] >= 98.0:
                    self.battery_pct[idx] = 100.0
                    self.roles[idx] = "explorer"
                    self.robot_mission_state[idx] = "exploring"
                continue

            if m_state == "rtb_charge" and math.hypot(cur_x - anchor_x, cur_y - anchor_y) <= 2.10:
                self.robot_mission_state[idx] = "dock_charging"
                self.roles[idx] = "charging"
                self.last_commands[idx, 0] = 0.0
                self.last_commands[idx, 1] = 0.0
                updated_targets[idx] = [round(anchor_x, 2), round(anchor_y, 2)]
                continue

            # Hold position command
            if m_state == "hold":
                self.last_commands[idx, 0] = 0.0
                self.last_commands[idx, 1] = 0.0
                updated_targets[idx] = None
                continue

            # Human-in-the-Loop WASD Teleop override
            ov = self.teleop_overrides.get(idx)
            if ov and float(ov.get("expires_at", 0.0)) > now_t:
                self.robot_mission_state[idx] = "teleop"
                v_lin = float(ov["v_lin"]) * speed_scale * cls_speed
                w_ang = float(ov["w_ang"])
                next_yaw = (yaw + w_ang * self.dt + math.pi) % (2.0 * math.pi) - math.pi
                cand_x = float(np.clip(cur_x + v_lin * math.cos(next_yaw) * self.dt, -limit, limit))
                cand_y = float(np.clip(cur_y + v_lin * math.sin(next_yaw) * self.dt, -limit, limit))
                if _move_clear(cur_x, cur_y, cand_x, cand_y, pad, ignore_nogo=True):
                    self.poses[idx, 0] = cand_x
                    self.poses[idx, 1] = cand_y
                elif _move_clear(cur_x, cur_y, cand_x, cur_y, pad, ignore_nogo=True):
                    self.poses[idx, 0] = cand_x
                elif _move_clear(cur_x, cur_y, cur_x, cand_y, pad, ignore_nogo=True):
                    self.poses[idx, 1] = cand_y
                self.poses[idx, 2] = next_yaw
                self.odometer_m[idx] += math.hypot(float(self.poses[idx, 0]) - cur_x, float(self.poses[idx, 1]) - cur_y)
                self.last_commands[idx, 0] = round(v_lin, 2)
                self.last_commands[idx, 1] = round(w_ang, 2)
                updated_targets[idx] = None
                drain = (0.018 * abs(v_lin) + 0.004 * abs(w_ang)) * self.dt * 4.0 * cls_drain
                self.battery_pct[idx] = max(0.0, float(self.battery_pct[idx]) - drain)
                continue
            elif ov:
                self.teleop_overrides.pop(idx, None)
                self.robot_mission_state[idx] = "rescue_extract" if self.carrying_survivor[idx] else "exploring"
                m_state = self.robot_mission_state[idx]

            # Detect slow/wall-hugging stall over rolling window
            if check_progress:
                net_d = math.hypot(cur_x - float(self._progress_anchors[idx, 0]), cur_y - float(self._progress_anchors[idx, 1]))
                if net_d < 0.70:
                    self.stall_steps[idx] = max(int(self.stall_steps[idx]) + 2, 3)
                    self._nav_path_cache.pop(idx, None)
                    if m_state == "exploring":
                        self.planner.release_robot_target(idx, blacklist_current=True)

            # Determine tactical navigation goal
            goal_x, goal_y = cur_x, cur_y
            direct_nav = False

            def _cached_nav_next(r_id: int, gx_t: float, gy_t: float, max_exp: int = 12000) -> Tuple[float, float]:
                cached = self._nav_path_cache.get(r_id)
                wps: List[List[float]] = []
                if (
                    cached is not None
                    and self.stall_steps[r_id] < 2
                    and (self.step_count - cached[0]) < 12
                    and cached[1]
                ):
                    wps = cached[1]
                    while len(wps) > 1 and math.hypot(cur_x - float(wps[0][0]), cur_y - float(wps[0][1])) < 0.80:
                        wps.pop(0)
                if len(wps) < 2:
                    wps = _compute_astar_rescue_path(
                        masked_grid_nav, masked_sem_nav, self.world_half_size_m,
                        self.grid.config.resolution_m, (cur_x, cur_y), (gx_t, gy_t),
                        no_go_zones=self.no_go_zones,
                        max_expansions=max_exp if self.record_replays else min(max_exp, 5000),
                    )
                    self._nav_path_cache[r_id] = (self.step_count, list(wps))
                if len(wps) >= 2:
                    for pt in wps[1:]:
                        if math.hypot(float(pt[0]) - cur_x, float(pt[1]) - cur_y) >= 1.05:
                            return float(pt[0]), float(pt[1])
                    return float(wps[-1][0]), float(wps[-1][1])
                return gx_t, gy_t

            in_bay = self._in_command_bay_unlocked(cur_x, cur_y)
            if m_state == "rescue_pickup" and idx in surv_by_assigned:
                sv = surv_by_assigned[idx]
                tx, ty = float(sv["x"]), float(sv["y"])
                goal_x, goal_y = _cached_nav_next(idx, tx, ty, max_exp=12000)
                updated_targets[idx] = [round(tx, 2), round(ty, 2)]
                direct_nav = True

            elif m_state == "rescue_extract" and idx in surv_by_carrier:
                goal_x, goal_y = _cached_nav_next(idx, anchor_x, anchor_y, max_exp=12000)
                updated_targets[idx] = [round(anchor_x, 2), round(anchor_y, 2)]
                direct_nav = True

            elif m_state == "rtb_charge":
                goal_x, goal_y = _cached_nav_next(idx, anchor_x, anchor_y, max_exp=12000)
                updated_targets[idx] = [round(anchor_x, 2), round(anchor_y, 2)]
                direct_nav = True

            elif (
                self.unit_classes[idx] == "tech"
                and any(not self.active_mask[k] and self.robot_floor[k] == 1 for k in range(self.num_robots))
                and self.fault_mode not in {"permanent_fault", "cascading_fault"}
            ):
                # Self-Healing Field-Repair Tech Rover: drive smoothly to nearest faulted Floor-1 rover and reboot it
                faulted_ids = [int(k) for k in range(self.num_robots) if not self.active_mask[k] and self.robot_floor[k] == 1]
                nearest_f = min(
                    faulted_ids,
                    key=lambda fid: math.hypot(float(self.poses[fid, 0]) - cur_x, float(self.poses[fid, 1]) - cur_y),
                )
                fx, fy = float(self.poses[nearest_f, 0]), float(self.poses[nearest_f, 1])
                d_rep = math.hypot(fx - cur_x, fy - cur_y)
                self.robot_mission_state[idx] = f"repair_R{nearest_f}"
                rep_dock_r = max(2.8, self.arena_half_size_m * 0.08)
                if d_rep <= rep_dock_r:
                    prog = self.repair_progress.get(nearest_f, 0) + 1
                    self.repair_progress[nearest_f] = prog
                    self.last_commands[idx, 0] = 0.0
                    self.last_commands[idx, 1] = 0.0
                    self.stall_steps[idx] = 0
                    updated_targets[idx] = [round(fx, 2), round(fy, 2)]
                    if prog >= 6:
                        self.active_mask[nearest_f] = True
                        self.battery_pct[nearest_f] = max(float(self.battery_pct[nearest_f]), 75.0)
                        self.repair_progress.pop(nearest_f, None)
                        self.robot_mission_state[idx] = "exploring"
                        self._nav_path_cache.pop(idx, None)
                        self._handle_active_transitions_unlocked()
                        self.repair_events.append({
                            "step": int(self.step_count),
                            "tech_id": idx,
                            "repaired_id": nearest_f,
                            "message": f"TECH R{idx} field-repaired & rebooted R{nearest_f}!",
                        })
                        self._record_timeline_event_unlocked("tech_repair", f"R{idx} Repaired R{nearest_f}", "#f59e0b")
                        self.repair_events = self.repair_events[-8:]
                    continue
                if self.stall_steps[idx] >= 2:
                    self._nav_path_cache.pop(idx, None)
                    goal_x, goal_y = fx, fy
                else:
                    goal_x, goal_y = _cached_nav_next(idx, fx, fy, max_exp=10000)
                updated_targets[idx] = [round(fx, 2), round(fy, 2)]
                direct_nav = True

            elif m_state == "f1_upper_extract":
                goal_x, goal_y = _cached_nav_next(idx, anchor_x, anchor_y, max_exp=12000)
                updated_targets[idx] = [round(anchor_x, 2), round(anchor_y, 2)]
                direct_nav = True

            elif m_state == "climb_up_2":
                st12 = self._stair_between_unlocked(1, 2)
                if st12 is None:
                    self.robot_mission_state[idx] = "exploring"
                else:
                    sw_x, sw_y = float(st12["bot_xy"][0]), float(st12["bot_xy"][1])
                    d_sw = math.hypot(cur_x - sw_x, cur_y - sw_y)
                    climb_r = max(2.0, self.arena_half_size_m * 0.085)
                    if d_sw <= climb_r:
                        self.robot_stair_transit[idx] = {
                            "from_floor": 1,
                            "to_floor": 2,
                            "start_xy": [sw_x, sw_y],
                            "end_xy": list(st12["top_xy"]),
                            "progress": 0.0,
                        }
                        self._nav_path_cache.pop(idx, None)
                        self.planner.release_robot_target(idx)
                        self.stall_steps[idx] = 0
                        updated_targets[idx] = [round(float(st12["top_xy"][0]), 2), round(float(st12["top_xy"][1]), 2)]
                        continue
                    goal_x, goal_y = _cached_nav_next(idx, sw_x, sw_y, max_exp=12000)
                    updated_targets[idx] = [round(sw_x, 2), round(sw_y, 2)]
                    direct_nav = True

            elif m_state == "recall":
                if math.hypot(cur_x - anchor_x, cur_y - anchor_y) <= 1.35:
                    self.last_commands[idx, 0] = 0.0
                    self.last_commands[idx, 1] = 0.0
                    updated_targets[idx] = [round(anchor_x, 2), round(anchor_y, 2)]
                    continue
                goal_x, goal_y = _cached_nav_next(idx, anchor_x, anchor_y, max_exp=10000)
                updated_targets[idx] = [round(anchor_x, 2), round(anchor_y, 2)]
                direct_nav = True

            elif idx in wp_assign:
                wpx, wpy = wp_assign[idx]
                goal_x, goal_y = _cached_nav_next(idx, wpx, wpy, max_exp=10000)
                updated_targets[idx] = [round(wpx, 2), round(wpy, 2)]
                direct_nav = True

            elif in_bay:
                # Guide freshly spawned rovers cleanly through the center of the portal without clipping jambs
                e_edge = self.entrance.edge.strip().lower()
                if e_edge == "west":
                    off_p = abs(cur_y - ey)
                    gx_p, gy_p = (-self.arena_half_size_m + 0.5, ey) if (cur_x < -self.arena_half_size_m and off_p > 0.75) else (ex, ey)
                elif e_edge == "east":
                    off_p = abs(cur_y - ey)
                    gx_p, gy_p = (self.arena_half_size_m - 0.5, ey) if (cur_x > self.arena_half_size_m and off_p > 0.75) else (ex, ey)
                elif e_edge == "south":
                    off_p = abs(cur_x - ex)
                    gx_p, gy_p = (ex, -self.arena_half_size_m + 0.5) if (cur_y < -self.arena_half_size_m and off_p > 0.75) else (ex, ey)
                else:
                    off_p = abs(cur_x - ex)
                    gx_p, gy_p = (ex, self.arena_half_size_m - 0.5) if (cur_y > self.arena_half_size_m and off_p > 0.75) else (ex, ey)
                goal_x, goal_y = gx_p, gy_p
                updated_targets[idx] = [round(ex, 2), round(ey, 2)]
                direct_nav = True

            else:
                planner_steer = steer_wps[idx] if idx < len(steer_wps) else None
                planner_goal = frontier_tgts[idx] if idx < len(frontier_tgts) else None
                if planner_steer is not None:
                    goal_x, goal_y = float(planner_steer[0]), float(planner_steer[1])
                    if planner_goal is not None:
                        updated_targets[idx] = [round(float(planner_goal[0]), 2), round(float(planner_goal[1]), 2)]
                    else:
                        updated_targets[idx] = [round(goal_x, 2), round(goal_y, 2)]
                else:
                    # Late-stage thorough sweep: A*-route directly to nearest remaining dark cell
                    dark_pt = self._nearest_unexplored_world_unlocked(cur_x, cur_y, fallback_dark_targets)
                    if dark_pt is not None:
                        dx_t, dy_t = dark_pt
                        fallback_dark_targets.append(dark_pt)
                        goal_x, goal_y = _cached_nav_next(idx, dx_t, dy_t, max_exp=8000)
                        updated_targets[idx] = [round(dx_t, 2), round(dy_t, 2)]
                        direct_nav = True
                    else:
                        # Persistent Entropy Patrol: revisit the stalest discovered free cell
                        sx, sy = self._sector_waypoint(idx)
                        if (
                            self.cell_last_seen.shape == masked_grid_nav.shape
                            and self.step_count > 75
                        ):
                            valid_stale = (self.cell_last_seen >= 0) & (masked_grid_nav == FREE)
                            if np.any(valid_stale):
                                age_arr = np.where(valid_stale, self.step_count - self.cell_last_seen, -1)
                                # Stride sample for fast O(1ms) stalest-cell lookup
                                sub = age_arr[::4, ::4]
                                flat_i = int(np.argmax(sub))
                                if sub.flat[flat_i] > 70:
                                    sr, sc = divmod(flat_i, sub.shape[1])
                                    res_m = float(self.grid.config.resolution_m)
                                    sx = float(-self.world_half_size_m + (sc * 4 + 0.5) * res_m)
                                    sy = float(-self.world_half_size_m + (sr * 4 + 0.5) * res_m)
                        goal_x, goal_y = _cached_nav_next(idx, sx, sy, max_exp=6000)
                        updated_targets[idx] = [round(sx, 2), round(sy, 2)]

            rep_x, rep_y = 0.0, 0.0
            rep_scale = 0.25 if in_bay else 1.0
            for j in active_indices:
                if idx == int(j):
                    continue
                ox = cur_x - float(self.poses[int(j), 0])
                oy = cur_y - float(self.poses[int(j), 1])
                dist = math.hypot(ox, oy)
                if 1e-4 < dist < min_sep:
                    push = (min_sep - dist) / min_sep * 0.14 * rep_scale
                    rep_x += (ox / dist) * push
                    rep_y += (oy / dist) * push

            g_dx, g_dy = goal_x - cur_x, goal_y - cur_y
            g_norm = max(1e-4, math.hypot(g_dx, g_dy))
            goal_ux, goal_uy = g_dx / g_norm, g_dy / g_norm

            avoid_vec_x, avoid_vec_y = 0.0, 0.0
            dyn_samples = [(dx, dy, 3.6)] + list(pred_dyn_pts)
            for ox_pt, oy_pt, weight in dyn_samples:
                rx_d = cur_x - float(ox_pt)
                ry_d = cur_y - float(oy_pt)
                d_obs = math.hypot(rx_d, ry_d)
                if 1e-4 < d_obs < dyn_avoid_r:
                    rad_ux, rad_uy = rx_d / d_obs, ry_d / d_obs
                    t1x, t1y = -rad_uy, rad_ux
                    t2x, t2y = rad_uy, -rad_ux
                    if (t1x * goal_ux + t1y * goal_uy) >= (t2x * goal_ux + t2y * goal_uy):
                        tx_u, ty_u = t1x, t1y
                    else:
                        tx_u, ty_u = t2x, t2y
                    gain = ((dyn_avoid_r - d_obs) / dyn_avoid_r) * (float(weight) / 3.6)
                    avoid_vec_x += (0.55 * rad_ux + 0.85 * tx_u) * gain * 0.95
                    avoid_vec_y += (0.55 * rad_uy + 0.85 * ty_u) * gain * 0.95

            # No-Go Zone radial + tangential repulsion
            for ng in self.no_go_zones:
                ngx, ngy = float(ng["x"]), float(ng["y"])
                ngr = float(ng.get("radius_m", 2.0)) + 0.85
                rx_n, ry_n = cur_x - ngx, cur_y - ngy
                d_n = math.hypot(rx_n, ry_n)
                if 1e-4 < d_n < ngr:
                    rad_ux, rad_uy = rx_n / d_n, ry_n / d_n
                    t1x, t1y = -rad_uy, rad_ux
                    t2x, t2y = rad_uy, -rad_ux
                    tx_u, ty_u = (t1x, t1y) if (t1x * goal_ux + t1y * goal_uy) >= (t2x * goal_ux + t2y * goal_uy) else (t2x, t2y)
                    gain = ((ngr - d_n) / ngr) * 2.2
                    avoid_vec_x += (0.85 * rad_ux + 0.65 * tx_u) * gain
                    avoid_vec_y += (0.85 * rad_uy + 0.65 * ty_u) * gain

            steer_ux = goal_ux + avoid_vec_x
            steer_uy = goal_uy + avoid_vec_y
            desired_yaw = math.atan2(steer_uy, steer_ux) if math.hypot(steer_ux, steer_uy) > 1e-4 else math.atan2(g_dy, g_dx)
            yaw_err = (desired_yaw - yaw + math.pi) % (2.0 * math.pi) - math.pi

            base_cmd = 1.55 if direct_nav else float(np.clip(commands[idx, 0], 0.70, 1.60))
            flood_mult = 1.0
            if self.disaster.flood_level_m > 0.10:
                # Rising floodwater slows Floor 1 ground rovers (Quadruped Dogs cope better than heavy tracked units)
                drag_k = 0.28 if self.unit_classes[idx] == "scout" else 0.50
                flood_mult = max(0.45, 1.0 - self.disaster.flood_level_m * drag_k)
            base_v = base_cmd * speed_scale * cls_speed * flood_mult
            abs_ye = abs(yaw_err)
            if abs_ye > 1.15:
                v_lin = 0.22 * speed_scale * cls_speed
            elif abs_ye > 0.55:
                v_lin = 0.45 * speed_scale * cls_speed
            else:
                v_lin = max(0.75 * speed_scale * cls_speed, base_v * max(0.65, math.cos(yaw_err * 0.55)))
            w_ang = float(np.clip(5.2 * yaw_err, -5.8, 5.8))

            # Formal Safety Shield (Control Barrier Function) layer
            # Skip CBF velocity-zeroing during active stuck-recovery so rovers never deadlock nose-first on a wall
            if self.cbf_shield.enabled and not in_bay and self.stall_steps[idx] < 3:
                peer_list = [
                    (int(j), float(self.poses[int(j), 0]), float(self.poses[int(j), 1]))
                    for j in active_indices
                    if int(j) != idx
                ]
                disc_haz = [h for h in self.hazards if h.get("discovered")]
                v_lin, w_ang, cbf_hit, cbf_why = self.cbf_shield.filter_command(
                    robot_id=idx,
                    x=cur_x,
                    y=cur_y,
                    yaw=yaw,
                    v_lin=v_lin,
                    w_ang=w_ang,
                    dt=self.dt,
                    walls=self.interior_walls,
                    peer_poses=peer_list,
                    discovered_hazards=disc_haz,
                    dyn_xy=(dx, dy) if self.dynamic_enabled else None,
                    scale_factor=speed_scale,
                )
                if cbf_hit:
                    self.cbf_interventions_total += 1
                    if idx < len(self.cbf_interventions_per_robot):
                        self.cbf_interventions_per_robot[idx] += 1
                    self.cbf_last_reason = f"R{idx}:{cbf_why}"

            next_yaw = (yaw + w_ang * self.dt + math.pi) % (2.0 * math.pi) - math.pi
            cand_x = float(np.clip(cur_x + v_lin * math.cos(next_yaw) * self.dt + rep_x, -limit, limit))
            cand_y = float(np.clip(cur_y + v_lin * math.sin(next_yaw) * self.dt + rep_y, -limit, limit))

            keep_in = (m_state == "exploring") and (abs(cur_x) <= self.arena_half_size_m - 0.35 and abs(cur_y) <= self.arena_half_size_m - 0.35)
            moved = False
            if _move_clear(cur_x, cur_y, cand_x, cand_y, pad, keep_inside=keep_in):
                self.poses[idx, 0] = cand_x
                self.poses[idx, 1] = cand_y
                moved = True
            elif _move_clear(cur_x, cur_y, cand_x, cur_y, pad, keep_inside=keep_in):
                self.poses[idx, 0] = cand_x
                moved = True
            elif _move_clear(cur_x, cur_y, cur_x, cand_y, pad, keep_inside=keep_in):
                self.poses[idx, 1] = cand_y
                moved = True
            else:
                for ang_off in (0.65, -0.65, 1.35, -1.35, 2.1, -2.1, math.pi):
                    step_d = min(0.24, 0.16 * speed_scale * cls_speed)
                    tx = float(np.clip(cur_x + step_d * math.cos(next_yaw + ang_off), -limit, limit))
                    ty = float(np.clip(cur_y + step_d * math.sin(next_yaw + ang_off), -limit, limit))
                    if _move_clear(cur_x, cur_y, tx, ty, 0.05, keep_inside=keep_in):
                        self.poses[idx, 0] = tx
                        self.poses[idx, 1] = ty
                        next_yaw = (next_yaw + ang_off + math.pi) % (2.0 * math.pi) - math.pi
                        moved = True
                        break

            step_disp = math.hypot(float(self.poses[idx, 0]) - cur_x, float(self.poses[idx, 1]) - cur_y)
            if moved and step_disp >= 0.04:
                self.odometer_m[idx] += step_disp
                self.stall_steps[idx] = max(0, int(self.stall_steps[idx]) - 1)
                self.last_commands[idx, 0] = round(v_lin, 2)
                self.last_commands[idx, 1] = round(w_ang, 2)
            else:
                self.stall_steps[idx] += 1
                self.last_commands[idx, 0] = round(0.30 * speed_scale, 2)
                self.last_commands[idx, 1] = 2.0
                next_yaw = (next_yaw + 0.85 + math.pi) % (2.0 * math.pi) - math.pi
                if self.stall_steps[idx] >= 2:
                    self._nav_path_cache.pop(idx, None)
                    if m_state == "exploring":
                        self.planner.release_robot_target(idx, blacklist_current=True)
                # 12-ray open-corridor escape maneuver when stuck for 4+ ticks (wall corner / CBF trap)
                if self.stall_steps[idx] >= 4:
                    best_ang1 = None
                    best_sc1 = -1e9
                    g_ang1 = math.atan2(goal_y - cur_y, goal_x - cur_x)
                    for k_ray in range(12):
                        a_try = (k_ray * (2.0 * math.pi / 12.0)) - math.pi
                        clear_d = 0.0
                        for probe_d in (0.35, 0.70, 1.15):
                            px_t = float(np.clip(cur_x + probe_d * math.cos(a_try), -limit, limit))
                            py_t = float(np.clip(cur_y + probe_d * math.sin(a_try), -limit, limit))
                            if _move_clear(cur_x, cur_y, px_t, py_t, 0.12, keep_inside=keep_in):
                                clear_d = probe_d
                            else:
                                break
                        if clear_d >= 0.35:
                            align = math.cos(a_try - g_ang1)
                            sc_try = clear_d * 2.2 + 0.55 * align
                            if sc_try > best_sc1:
                                best_sc1 = sc_try
                                best_ang1 = a_try
                    if best_ang1 is not None:
                        esc_d = min(0.36, 0.26 * speed_scale * cls_speed)
                        ex1 = float(np.clip(cur_x + esc_d * math.cos(best_ang1), -limit, limit))
                        ey1 = float(np.clip(cur_y + esc_d * math.sin(best_ang1), -limit, limit))
                        if _move_clear(cur_x, cur_y, ex1, ey1, 0.06, keep_inside=keep_in):
                            self.poses[idx, 0] = ex1
                            self.poses[idx, 1] = ey1
                            next_yaw = best_ang1
                            self.stall_steps[idx] = 0

            self.poses[idx, 2] = next_yaw

            drain = (0.016 * abs(v_lin) + 0.004 * abs(w_ang)) * self.dt * 4.0 * cls_drain
            if m_state == "rtb_charge":
                drain *= 0.25  # Eco-cruise back to charging dock so rover always reaches bay
            self.battery_pct[idx] = max(2.0 if m_state == "rtb_charge" else 0.0, float(self.battery_pct[idx]) - drain)
            if self.battery_pct[idx] <= 0.0:
                self.active_mask[idx] = False

        if check_progress:
            self._progress_anchors = self.poses[:, :2].copy()
            self._progress_anchor_step = self.step_count

        self.targets = updated_targets
        self._handle_active_transitions_unlocked()
        self.step_count += 1

        # ── LIVING DISASTER ENGINE, MICRO-DRONES, ACTIVE FIREFIGHTING & SURVIVOR CARE ──
        robots_brief = [
            {
                "id": i,
                "x": float(self.poses[i, 0]),
                "y": float(self.poses[i, 1]),
                "floor": int(self.robot_floor[i]),
                "z_level": float(self.robot_z_level[i]),
                "active": bool(self.active_mask[i]),
                "unit_class": self.unit_classes[i],
            }
            for i in range(self.num_robots)
        ]
        all_survs_ref: List[Dict[str, Any]] = list(self.survivors)
        for uf in self.upper_floors.values():
            all_survs_ref.extend(uf.get("survivors", []))

        # #1 Air-Ground Micro-Drones (strictly blind: only enter floors whose staircase has been discovered!)
        max_disc_fl = 1
        for st_d in self.stairs:
            if st_d.get("discovered"):
                max_disc_fl = max(max_disc_fl, int(st_d.get("to_floor", 1)))
        e_edge_d = str(self.entrance.edge).strip().lower()
        e_off_d = float(self.entrance.offset_m)
        if e_edge_d == "west":
            entry_inside = (-self.arena_half_size_m + 1.35, e_off_d)
        elif e_edge_d == "east":
            entry_inside = (self.arena_half_size_m - 1.35, e_off_d)
        elif e_edge_d == "south":
            entry_inside = (e_off_d, -self.arena_half_size_m + 1.35)
        else:
            entry_inside = (e_off_d, self.arena_half_size_m - 1.35)
        uav_hits = self.drones.step(
            step_count=self.step_count,
            dt=self.dt,
            arena_half=self.arena_half_size_m,
            num_floors=self.num_floors,
            ground_robots=robots_brief,
            survivors_all=all_survs_ref,
            hazards=self.hazards,
            max_discovered_floor=max_disc_fl,
            wall_blocked_fn=self._drone_wall_blocked,
            stairs=self.stairs,
            entry_portal_xy=entry_inside,
        )
        for uh in uav_hits:
            self.disaster.director_ticker = f"{uh['by']} THERMAL TAG: {uh['id']} spotted on Floor {uh['floor']} from above!"
            self._record_timeline_event_unlocked("uav_tag", self.disaster.director_ticker)

        # #2 Deep Survivor Medical Care (Tech rubble-cut, Scout O2 mask, Medic stabilization)
        care_notes = step_survivor_care(all_survs_ref, robots_brief, self.hazards, self.step_count)
        for cn in care_notes[:2]:
            self.disaster.director_ticker = cn
            self._record_timeline_event_unlocked("triage_care", cn)

        # #10 Active Firefighting Foam (Tech rovers suppress flames within 4.0m)
        for i in range(self.num_robots):
            if not self.active_mask[i] or self.unit_classes[i] != "tech" or self.foam_pct[i] <= 1.0:
                continue
            if int(self.robot_floor[i]) != 1:
                continue
            rx_f, ry_f = float(self.poses[i, 0]), float(self.poses[i, 1])
            for hz in self.hazards:
                if not hz.get("discovered") or hz.get("extinguished"):
                    continue
                hx_f, hy_f = float(hz["x"]), float(hz["y"])
                if math.hypot(hx_f - rx_f, hy_f - ry_f) <= max(4.2, float(hz.get("radius_m", 1.2)) + 2.4):
                    self.foam_pct[i] = max(0.0, float(self.foam_pct[i]) - 1.8)
                    hz["radius_m"] = round(max(0.0, float(hz.get("radius_m", 1.0)) - 0.08), 2)
                    self.disaster.record_foam_spray(i, rx_f, ry_f, hx_f, hy_f, floor=1)
                    if hz["radius_m"] <= 0.25:
                        hz["extinguished"] = True
                        hz["plume_cells"] = []
                        msg_ex = f"FIRE EXTINGUISHED: Tech R{i} suppressed {hz.get('id', 'HAZ-1')} with foam!"
                        self.disaster.director_ticker = msg_ex
                        self._record_timeline_event_unlocked("fire_suppressed", msg_ex)
                    break

        # #6 & #13 & #16 Living Disaster Physics (Flood, Wind, Weak Slabs, Auto-Aftershock)
        d_ev = self.disaster.step(self.step_count, self.arena_half_size_m, robots_brief, self.hazards)
        if d_ev.get("auto_aftershock"):
            af = self.disaster.trigger_aftershock(self.arena_half_size_m)
            self.interior_walls.append(af["rubble_segment"])
            self._pack_wall_arrays_unlocked()
            self._record_timeline_event_unlocked("aftershock", af["ticker"])
        for drop_rid in d_ev.get("dropped_robot_ids", []):
            if 0 <= drop_rid < self.num_robots and self.robot_floor[drop_rid] > 1:
                self.robot_floor[drop_rid] = max(1, self.robot_floor[drop_rid] - 1)
                self.robot_z_level[drop_rid] = float(self.robot_floor[drop_rid])
                self.robot_stair_transit.pop(drop_rid, None)
                self.robot_mission_state[drop_rid] = "exploring"
                self._nav_path_cache.pop(drop_rid, None)
                self.rover_memory.record_event(drop_rid, "near_miss", db=swarmx_db)
                self.blackbox_incidents.append({
                    "step": int(self.step_count),
                    "kind": "slab_collapse",
                    "robot_id": int(drop_rid),
                    "summary": f"R{drop_rid} dropped from upper floor due to weak slab overload.",
                })

        # #6 Dynamic Panic Crowd & Rover-Guided Evacuation + #7 Supply Logistics
        anchor_live = _command_bay_anchor(self.arena_half_size_m, self.entrance)
        evac_n = self.crowd.step(
            self.dt,
            self.arena_half_size_m,
            anchor_live,
            robots_brief,
            self.hazards,
            wall_blocked_fn=lambda x1, y1, x2, y2: self._segment_hits_wall_unlocked(x1, y1, x2, y2, pad=0.14),
        )
        if evac_n > 0:
            self.disaster.director_ticker = f"CROWD EVAC: {self.crowd.evacuated_count}/{self.crowd.count} civilians safely guided out!"
        log_note = self.logistics.step(robots_brief, anchor_live, self.foam_pct)
        if log_note:
            self.disaster.director_ticker = log_note
            self._record_timeline_event_unlocked("logistics", log_note)

        # #15 Action Director Auto-Cam: auto-focus the most dramatic rover every 32 steps
        if self.action_director_on and self.step_count % 32 == 0:
            best_rid = None
            best_pri = -1
            for i in range(self.num_robots):
                if not self.active_mask[i]:
                    continue
                ms_i = str(self.robot_mission_state[i])
                pri = 1
                if self.carrying_survivor[i]:
                    pri = 10
                elif i in self.robot_stair_transit:
                    pri = 9
                elif "pickup" in ms_i or "extract" in ms_i:
                    pri = 8
                elif self.unit_classes[i] == "tech" and self.foam_pct[i] < 98.0:
                    pri = 7
                elif self.robot_floor[i] >= 2:
                    pri = 5
                if pri > best_pri:
                    best_pri = pri
                    best_rid = i
            if best_rid is not None:
                self.focused_robot_id = int(best_rid)

        # Update cell_last_seen for live Entropy / Staleness map (#B18)
        n_cells = self.grid.config.num_cells
        if self.cell_last_seen.shape != (n_cells, n_cells):
            self.cell_last_seen = np.full((n_cells, n_cells), -1, dtype=np.int32)
        res_m = max(0.05, float(self.grid.config.resolution_m))
        sr_cells = max(3, int(round(_ray_range_for_size(self.arena_half_size_m) * 0.45 / res_m)))
        for a_idx in active_indices:
            cc_c = int((float(self.poses[int(a_idx), 0]) + self.world_half_size_m) / res_m)
            rr_c = int((float(self.poses[int(a_idx), 1]) + self.world_half_size_m) / res_m)
            r0, r1 = max(0, rr_c - sr_cells), min(n_cells, rr_c + sr_cells + 1)
            c0, c1 = max(0, cc_c - sr_cells), min(n_cells, cc_c + sr_cells + 1)
            self.cell_last_seen[r0:r1, c0:c1] = int(self.step_count)

        # Distributed Contract-Net Auction Bidding every 6 steps
        if self.step_count % 6 == 0:
            bots_mini = [
                {
                    "id": k,
                    "x": float(self.poses[k, 0]),
                    "y": float(self.poses[k, 1]),
                    "active": bool(self.active_mask[k]),
                    "role": self.roles[k],
                    "unit_class": self.unit_classes[k],
                    "battery_pct": float(self.battery_pct[k]),
                    "target": self.targets[k],
                }
                for k in range(self.num_robots)
            ]
            faulted_mini = [b for b in bots_mini if not b["active"]]
            self.auction_bids = run_contract_net_auction(bots_mini, self.survivors, faulted_mini, self.step_count)

        self._update_comms_unlocked(self.poses[:, :2])
        self._compute_relay_hops_unlocked()
        cov_now = self._arena_coverage_pct_unlocked()
        self._evaluate_stop_condition_unlocked(cov_now)
        self._record_history_unlocked(cov_now)

    def step_once(self) -> None:
        with self.lock:
            if self.source_mode == "isaac_sim" and (time.time() - self.last_external_push) < 2.0:
                return
            self.source_mode = "internal"
            t0 = time.perf_counter()
            was_stopped = bool(self.auto_stopped)
            self._step_unlocked()
            self._last_step_ms = (time.perf_counter() - t0) * 1000.0
            if self.auto_stopped and not was_stopped and self.step_count >= 15:
                try:
                    swarmx_db.save_mission_run({
                        "scenario": self.map_title,
                        "policy_mode": self.policy_mode,
                        "fault_mode": self.fault_mode,
                        "num_floors": self.num_floors,
                        "num_robots": self.num_robots,
                        "steps": self.step_count,
                        "coverage_pct": self._arena_coverage_pct_unlocked(),
                        "reachable_cov_pct": self.reachable_coverage_pct,
                        "survivors_found": sum(1 for s in self.survivors if s.get("discovered")),
                        "survivors_rescued": sum(1 for s in self.survivors if s.get("status") == "rescued"),
                        "cbf_interventions": self.cbf_interventions_total,
                        "stop_reason": self.stop_reason,
                        "history": self.history[-120:],
                    })
                except Exception:
                    pass

    def set_running(self, flag: bool) -> None:
        with self.lock:
            self.running = bool(flag)
            if self.running:
                self.auto_stopped = False
                self.stop_reason = "active_exploration"

    def set_focused_robot(self, robot_id: Optional[int]) -> None:
        with self.lock:
            if robot_id is not None and 0 <= int(robot_id) < self.num_robots:
                self.focused_robot_id = int(robot_id)
            else:
                self.focused_robot_id = None

    def set_policy_config(
        self,
        policy_mode: Optional[str] = None,
        heterogeneous_fleet: Optional[bool] = None,
    ) -> Dict[str, Any]:
        with self.lock:
            if policy_mode and (
                policy_mode in {"voronoi_astar", "rl_policy", "greedy"}
                or str(policy_mode).startswith("plugin:")
            ):
                self.policy_mode = str(policy_mode)
                self.planner.policy_mode = (
                    "voronoi_astar" if self.policy_mode.startswith("plugin:") else self.policy_mode
                )
                self.planner.reset_targets()
            if heterogeneous_fleet is not None:
                self.heterogeneous_fleet = bool(heterogeneous_fleet)
                self.unit_classes = self._compute_unit_classes()
            return {
                "policy_mode": self.policy_mode,
                "heterogeneous_fleet": self.heterogeneous_fleet,
                "auto_recharge_enabled": self.auto_recharge_enabled,
                "unit_classes": list(self.unit_classes),
                "rl_policy": self.rl_policy.metadata(),
                "plugins": discover_plugins(),
            }

    def configure_competitive(
        self,
        enabled: bool,
        alpha_policy: str = "voronoi_astar",
        beta_policy: str = "rl_policy",
        reset_run: bool = True,
    ) -> Dict[str, Any]:
        with self.lock:
            self.competitive_mode = bool(enabled)
            if alpha_policy in {"voronoi_astar", "rl_policy", "greedy"}:
                self.team_alpha_policy = alpha_policy
            if beta_policy in {"voronoi_astar", "rl_policy", "greedy"}:
                self.team_beta_policy = beta_policy
            self.unit_classes = self._compute_unit_classes()
            self.planner.reset_targets()
        if reset_run:
            self.reset()
            self.set_running(True)
        with self.lock:
            return self._competitive_stats_unlocked()

    def set_teleop(self, req: TeleopRequest) -> Dict[str, Any]:
        with self.lock:
            rid = int(req.robot_id)
            if req.release:
                self.teleop_overrides.pop(rid, None)
                if self.robot_mission_state[rid] == "teleop":
                    self.robot_mission_state[rid] = "rescue_extract" if self.carrying_survivor[rid] else "exploring"
                return {"status": "released", "robot_id": rid}

            self.focused_robot_id = rid
            self.teleop_overrides[rid] = {
                "v_lin": float(req.v_lin),
                "w_ang": float(req.w_ang),
                "expires_at": time.time() + float(req.duration_s),
            }
            self.robot_mission_state[rid] = "teleop"
            self.planner.release_robot_target(rid)
            return {"status": "ok", "robot_id": rid, "v_lin": req.v_lin, "w_ang": req.w_ang}

    def add_priority_waypoint(self, x: float, y: float, label: str = "Priority Waypoint") -> Dict[str, Any]:
        with self.lock:
            lim = self.arena_half_size_m - 0.35
            wx = round(float(np.clip(x, -lim, lim)), 2)
            wy = round(float(np.clip(y, -lim, lim)), 2)
            self._mark_seq += 1
            item = {"id": f"WP-{self._mark_seq}", "x": wx, "y": wy, "label": label, "created_step": self.step_count}
            self.priority_waypoints.append(item)
            self.priority_waypoints = self.priority_waypoints[-8:]
            return item

    def add_no_go_zone(self, x: float, y: float, radius_m: float = 2.2, label: str = "No-Go Zone") -> Dict[str, Any]:
        with self.lock:
            lim = self.arena_half_size_m - 0.35
            nx = round(float(np.clip(x, -lim, lim)), 2)
            ny = round(float(np.clip(y, -lim, lim)), 2)
            nr = round(float(np.clip(radius_m, 0.6, 8.0)), 2)
            self._mark_seq += 1
            item = {"id": f"NG-{self._mark_seq}", "x": nx, "y": ny, "radius_m": nr, "label": label}
            self.no_go_zones.append(item)
            self.no_go_zones = self.no_go_zones[-8:]
            self.planner.reset_targets()
            return item

    def clear_tactical_marks(self, kind: str = "all") -> Dict[str, Any]:
        with self.lock:
            k = kind.strip().lower()
            if k in {"all", "waypoints"}:
                self.priority_waypoints = []
            if k in {"all", "nogo", "no_go"}:
                self.no_go_zones = []
            if k in {"all", "orders"}:
                self.sector_biases = {}
                self.teleop_overrides = {}
                for i in range(self.num_robots):
                    if self.robot_mission_state[i] in {"recall", "hold", "teleop"}:
                        self.robot_mission_state[i] = "exploring"
            self.planner.reset_targets()
            return {
                "status": "cleared",
                "priority_waypoints": len(self.priority_waypoints),
                "no_go_zones": len(self.no_go_zones),
            }

    def execute_nl_command(self, message: str) -> Dict[str, Any]:
        with self.lock:
            context = {
                "step": self.step_count,
                "arena_span_m": round(self.arena_half_size_m * 2.0, 1),
                "policy_mode": self.policy_mode,
                "competitive_mode": self.competitive_mode,
                "active_rovers": int(np.sum(self.active_mask)),
                "survivors": [
                    {"id": s["id"], "discovered": s["discovered"], "status": s["status"]}
                    for s in self.survivors
                ],
                "hazards_discovered": sum(1 for h in self.hazards if h.get("discovered")),
            }

        plan = interpret_nl_command(message, context)
        directives = plan.get("directives") or []
        executed_actions: List[str] = []
        need_reset = False

        with self.lock:
            for d in directives:
                act = str(d.get("action") or "").strip().lower()
                role_f = (d.get("role_filter") or "").strip().lower() or None
                cnt = d.get("count")

                def _matching_robots(exclude_relays: bool = False) -> List[int]:
                    out_ids: List[int] = []
                    for i in range(self.num_robots):
                        if not self.active_mask[i]:
                            continue
                        if exclude_relays and self.roles[i] == "relay":
                            continue
                        if role_f and role_f != "all":
                            if role_f == "relay" and self.roles[i] != "relay":
                                continue
                            if role_f in {"scout", "mapper", "medic"} and self.unit_classes[i] != role_f:
                                continue
                        out_ids.append(i)
                    return out_ids

                if act == "assign_sector":
                    sec = str(d.get("sector") or "center")
                    tx, ty = _sector_to_xy(sec, self.arena_half_size_m)
                    pool = _matching_robots(exclude_relays=True)
                    if cnt is not None:
                        pool = pool[: max(1, min(len(pool), int(cnt)))]
                    for rid in pool:
                        self.sector_biases[rid] = (tx, ty)
                        if self.robot_mission_state[rid] in {"recall", "hold"}:
                            self.robot_mission_state[rid] = "exploring"
                        self.planner.release_robot_target(rid)
                    self._mark_seq += 1
                    self.priority_waypoints.append({
                        "id": f"WP-{self._mark_seq}",
                        "x": tx,
                        "y": ty,
                        "label": f"Sector {sec.replace('_', '-').upper()}",
                        "created_step": self.step_count,
                    })
                    self.priority_waypoints = self.priority_waypoints[-8:]
                    executed_actions.append(f"assign_sector({sec}, {len(pool)} units)")

                elif act == "recall_to_bay":
                    exc_relays = bool(d.get("except_relays", False))
                    pool = _matching_robots(exclude_relays=exc_relays)
                    for rid in pool:
                        self.robot_mission_state[rid] = "recall"
                        self.sector_biases.pop(rid, None)
                        self.planner.release_robot_target(rid)
                    executed_actions.append(f"recall_to_bay({len(pool)} units)")

                elif act == "hold_position":
                    pool = _matching_robots(exclude_relays=False)
                    for rid in pool:
                        self.robot_mission_state[rid] = "hold"
                    executed_actions.append(f"hold_position({len(pool)} units)")

                elif act == "resume_exploration":
                    self.sector_biases = {}
                    self.teleop_overrides = {}
                    for i in range(self.num_robots):
                        if self.active_mask[i] and self.robot_mission_state[i] in {"recall", "hold", "teleop"}:
                            self.robot_mission_state[i] = "exploring"
                    self.planner.reset_targets()
                    self.running = True
                    executed_actions.append("resume_exploration")

                elif act == "dispatch_rescue":
                    sid = d.get("survivor_id")
                    n_disp = self._dispatch_rescue_units_unlocked(target_survivor_id=sid)
                    executed_actions.append(f"dispatch_rescue({sid or 'all'}, assigned={n_disp})")

                elif act == "set_policy":
                    pol = str(d.get("policy") or "voronoi_astar")
                    if pol in {"voronoi_astar", "rl_policy", "greedy"}:
                        self.policy_mode = pol
                        self.planner.policy_mode = pol
                        self.planner.reset_targets()
                        executed_actions.append(f"set_policy({pol})")

                elif act == "set_competitive":
                    en = bool(d.get("competitive_enabled", True))
                    self.competitive_mode = en
                    if d.get("alpha_policy") in {"voronoi_astar", "rl_policy", "greedy"}:
                        self.team_alpha_policy = str(d["alpha_policy"])
                    if d.get("beta_policy") in {"voronoi_astar", "rl_policy", "greedy"}:
                        self.team_beta_policy = str(d["beta_policy"])
                    self.unit_classes = self._compute_unit_classes()
                    need_reset = True
                    executed_actions.append(f"set_competitive({en})")

                elif act == "add_no_go_zone":
                    sec = str(d.get("sector") or "hazard")
                    rad = float(d.get("radius_m") or 2.4)
                    if sec == "hazard" and self.hazards:
                        hz = next((h for h in self.hazards if h.get("discovered")), self.hazards[0])
                        nx, ny = float(hz["x"]), float(hz["y"])
                        lbl = f"Avoid {hz['id']}"
                    else:
                        nx, ny = _sector_to_xy(sec, self.arena_half_size_m)
                        lbl = f"No-Go {sec.replace('_', '-').upper()}"
                    self._mark_seq += 1
                    self.no_go_zones.append({
                        "id": f"NG-{self._mark_seq}",
                        "x": round(nx, 2),
                        "y": round(ny, 2),
                        "radius_m": round(float(np.clip(rad, 0.8, 8.0)), 2),
                        "label": lbl,
                    })
                    self.no_go_zones = self.no_go_zones[-8:]
                    self.planner.reset_targets()
                    executed_actions.append(f"add_no_go_zone({lbl}, r={rad:.1f}m)")

                elif act == "clear_tactical_marks":
                    self.priority_waypoints = []
                    self.no_go_zones = []
                    self.planner.reset_targets()
                    executed_actions.append("clear_tactical_marks")

                elif act == "fleet_control":
                    cmd = str(d.get("command") or "").lower()
                    rid = d.get("robot_id")
                    if cmd == "start":
                        self.running = True
                    elif cmd == "pause":
                        self.running = False
                    elif cmd == "reset":
                        need_reset = True
                    elif cmd == "recover_all":
                        self.active_mask[:] = True
                        self.battery_pct = np.where(self.battery_pct <= 1.0, 100.0, self.battery_pct)
                        self._handle_active_transitions_unlocked()
                    elif cmd == "fault_all":
                        self.active_mask[:] = False
                        self._handle_active_transitions_unlocked()
                    elif cmd == "fault_robot" and rid is not None and 0 <= int(rid) < self.num_robots:
                        self.active_mask[int(rid)] = False
                        self._handle_active_transitions_unlocked()
                    elif cmd == "recover_robot" and rid is not None and 0 <= int(rid) < self.num_robots:
                        self.active_mask[int(rid)] = True
                        if self.battery_pct[int(rid)] <= 1.0:
                            self.battery_pct[int(rid)] = 100.0
                        self._handle_active_transitions_unlocked()
                    executed_actions.append(f"fleet_control({cmd})")

                elif act == "focus_robot" and d.get("robot_id") is not None:
                    rid = int(d["robot_id"])
                    if 0 <= rid < self.num_robots:
                        self.focused_robot_id = rid
                        executed_actions.append(f"focus_robot(R{rid})")

                elif act == "inject_chaos":
                    executed_actions.append("inject_chaos")

                elif act == "explain_rover" and d.get("robot_id") is not None:
                    executed_actions.append(f"explain_rover(R{int(d['robot_id'])})")

            entry = {
                "timestamp": time.strftime("%H:%M:%S"),
                "step": int(self.step_count),
                "command": message.strip(),
                "source": plan.get("source", "local_edge_nlp"),
                "language": plan.get("language", "en"),
                "latency_ms": plan.get("latency_ms", 0.0),
                "cost_usd": 0.0,
                "summary": plan.get("summary", ""),
                "radio_callout": plan.get("radio_callout") or plan.get("summary", ""),
                "executed": executed_actions,
            }
            self.commander_log.insert(0, entry)
            self.commander_log = self.commander_log[:12]

        # Post-lock actions that need full state or own lock
        if "inject_chaos" in executed_actions:
            chaos_res = self.inject_chaos()
            entry["summary"] = chaos_res.get("message", entry["summary"])
            entry["radio_callout"] = entry["summary"][:110]
        for d in directives:
            if str(d.get("action") or "").lower() == "explain_rover" and d.get("robot_id") is not None:
                exp = self.explain_rover(int(d["robot_id"]), str(d.get("question") or message))
                entry["summary"] = exp["answer"]
                entry["radio_callout"] = exp["radio_callout"]
                entry["source"] = exp["provider"]
                entry["latency_ms"] = exp["latency_ms"]
                break

        if need_reset:
            self.reset()
            self.set_running(True)

        return entry

    def inject_chaos(self) -> Dict[str, Any]:
        """1-Click mid-mission resilience shock: fault 2 rovers + drop aftershock rubble + comms burst."""
        with self.lock:
            active_ids = [i for i in range(self.num_robots) if self.active_mask[i]]
            faulted_ids: List[int] = []
            if len(active_ids) > 3:
                pick_n = min(2, len(active_ids) - 3)
                step_pick = max(1, len(active_ids) // max(1, pick_n))
                for k in range(pick_n):
                    rid = active_ids[(k * step_pick + 1) % len(active_ids)]
                    self.active_mask[rid] = False
                    faulted_ids.append(int(rid))
                self._handle_active_transitions_unlocked()

            ah = self.arena_half_size_m
            rubble_added = False
            if len(self.interior_walls) < 255:
                rx = round(float(np.clip(math.sin(self.step_count * 0.7 + 1.1) * ah * 0.45, -ah + 3.0, ah - 3.0)), 2)
                ry = round(float(np.clip(math.cos(self.step_count * 0.5 + 0.4) * ah * 0.45, -ah + 3.0, ah - 3.0)), 2)
                seg_len = max(1.6, min(3.8, ah * 0.08))
                new_rubble = {
                    "x1": round(rx - seg_len * 0.5, 2),
                    "y1": ry,
                    "x2": round(rx + seg_len * 0.5, 2),
                    "y2": round(ry + 0.35, 2),
                    "thickness": 0.65,
                    "kind": "obstacle",
                    "semantic": int(SEMANTIC_STATIC_OBSTACLE),
                }
                self.interior_walls.append(new_rubble)
                self.all_walls.append(new_rubble)
                self.map_version += 1
                self._cached_geom_step = -1
                self.planner.reset_targets()
                rubble_added = True

            old_r = float(self.comms.comms_radius_m)
            new_r = max(6.0, round(old_r * 0.80, 1))
            self.comms.comms_radius_m = new_r

            msg = (
                f"CHAOS INJECTED @ step {self.step_count}: "
                f"Faulted {['R' + str(i) for i in faulted_ids] or 'none'}, "
                f"aftershock rubble {'dropped' if rubble_added else 'skipped'}, "
                f"comms radius {old_r:.1f}m -> {new_r:.1f}m."
            )
            ev = {
                "step": int(self.step_count),
                "timestamp": time.strftime("%H:%M:%S"),
                "faulted": faulted_ids,
                "rubble_added": rubble_added,
                "comms_radius_m": new_r,
                "message": msg,
            }
            self.chaos_events.append(ev)
            self.chaos_events = self.chaos_events[-8:]
            self._record_timeline_event_unlocked("chaos", f"Chaos Shock (-{len(faulted_ids)})", "#fb7185")
            return {"status": "ok", **ev}

    def explain_rover(self, robot_id: int, question: str = "") -> Dict[str, Any]:
        snap = self.snapshot_payload(lite=True)
        return edge_explain_rover(robot_id=robot_id, state_snapshot=snap, question=question)

    def run_vision_triage(self, robot_id: Optional[int] = None) -> Dict[str, Any]:
        snap = self.snapshot_payload(lite=True)
        with self.lock:
            fpv = self._isaac_fpv_jpeg if (self._isaac_fpv_jpeg and (time.time() - self._isaac_fpv_ts) < 10.0) else None
            rid = int(robot_id) if robot_id is not None else int(self._isaac_fpv_robot_id)
        res = edge_vision_triage(image_bytes=fpv, state_snapshot=snap, robot_id=rid)
        with self.lock:
            self.last_vision_triage = res
        return res

    def _compute_relay_hops_unlocked(self) -> None:
        """Compute multi-hop radio chain from Command Bay across active mesh peers."""
        ax, ay = _command_bay_anchor(self.arena_half_size_m, self.entrance)
        rad = float(self.comms.comms_radius_m) * 1.15
        adj: Dict[int, List[int]] = {i: [] for i in range(self.num_robots)}
        for a, b in self.comms_pairs:
            if 0 <= a < self.num_robots and 0 <= b < self.num_robots and self.active_mask[a] and self.active_mask[b]:
                adj[a].append(b)
                adj[b].append(a)

        hops: List[Dict[str, Any]] = []
        visited: Dict[int, int] = {}
        q: List[int] = []
        for i in range(self.num_robots):
            if not self.active_mask[i]:
                continue
            rx, ry = float(self.poses[i, 0]), float(self.poses[i, 1])
            if math.hypot(rx - ax, ry - ay) <= rad:
                visited[i] = 1
                q.append(i)
                hops.append({"x1": round(ax, 2), "y1": round(ay, 2), "x2": round(rx, 2), "y2": round(ry, 2), "hop": 1, "to_id": i})
        while q:
            u = q.pop(0)
            ux, uy = float(self.poses[u, 0]), float(self.poses[u, 1])
            for v in adj.get(u, []):
                if v not in visited:
                    visited[v] = visited[u] + 1
                    q.append(v)
                    vx, vy = float(self.poses[v, 0]), float(self.poses[v, 1])
                    hops.append({"x1": round(ux, 2), "y1": round(uy, 2), "x2": round(vx, 2), "y2": round(vy, 2), "hop": visited[v], "from_id": u, "to_id": v})
        self.relay_hops = hops[:24]

    def inject_live_disaster(self, kind: str, x: float, y: float) -> Dict[str, Any]:
        """Allow operator/professor to click directly on the live map to collapse a wall or trigger a gas leak."""
        with self.lock:
            ah = self.arena_half_size_m
            wx = round(float(np.clip(x, -ah + 1.5, ah - 1.5)), 2)
            wy = round(float(np.clip(y, -ah + 1.5, ah - 1.5)), 2)
            k = str(kind or "rubble").lower()
            if k == "gas":
                hid = f"HAZ-{len(self.hazards) + 1}"
                base_r = max(1.8, ah * 0.06)
                plume = self._compute_wall_respecting_plume_unlocked(wx, wy, base_r)
                self.hazards.append({
                    "id": hid,
                    "x": wx,
                    "y": wy,
                    "kind": "gas_plume",
                    "base_radius_m": round(base_r, 2),
                    "radius_m": round(base_r, 2),
                    "max_radius_m": round(base_r * 2.4, 2),
                    "plume_cells": plume,
                    "discovered": True,
                })
                self._record_timeline_event_unlocked("gas_leak", f"Live {hid} Leak", "#facc15")
                self.planner.reset_targets()
                return {"status": "ok", "kind": "gas", "id": hid, "x": wx, "y": wy}
            else:
                seg_l = max(2.2, min(4.2, ah * 0.08))
                seg = {
                    "x1": round(wx - seg_l * 0.5, 2),
                    "y1": wy,
                    "x2": round(wx + seg_l * 0.5, 2),
                    "y2": round(wy + 0.25, 2),
                    "thickness": 0.42,
                    "kind": "obstacle",
                    "semantic": int(SEMANTIC_STATIC_OBSTACLE),
                }
                self.interior_walls.append(seg)
                self.all_walls.append(seg)
                self.map_version += 1
                self._cached_geom_step = -1
                self.planner.reset_targets()
                self._record_timeline_event_unlocked("rubble", f"Wall Collapse ({wx:.0f},{wy:.0f})", "#fb923c")
                return {"status": "ok", "kind": "rubble", "x": wx, "y": wy}

    def switch_floor(self, target_floor: int) -> Dict[str, Any]:
        """Switch floor view (0=All Floors in 3D, 1..4=Focus single floor) WITHOUT restarting the simulation."""
        fl = int(target_floor)
        if fl < 0 or fl > self.num_floors:
            fl = 0
        with self.lock:
            self.view_floor = fl
            self.current_floor = fl
            counts = {k: sum(1 for i in range(self.num_robots) if self.robot_floor[i] == k) for k in range(1, self.num_floors + 1)}
            climb_n = sum(1 for i in range(self.num_robots) if i in self.robot_stair_transit or self.robot_mission_state[i].startswith("climb_up_"))
            return {
                "status": "ok",
                "floor": self.view_floor,
                "view_floor": self.view_floor,
                "num_floors": self.num_floors,
                "title": self.map_title,
                "floor_counts": counts,
                "f1_robots": counts.get(1, 0),
                "f2_robots": counts.get(2, 0),
                "climbing": climb_n,
                "f2_coverage_pct": self._upper_floor_coverage_pct_unlocked(2) if 2 in self.upper_floors else 0.0,
            }

    def run_mission_debrief(self) -> Dict[str, Any]:
        with self.lock:
            stats = {
                "scenario": self.map_title,
                "floor": self.current_floor,
                "step": int(self.step_count),
                "coverage_pct": round(float(self._arena_coverage_pct_unlocked()), 1),
                "reachable_coverage_pct": round(float(self.reachable_coverage_pct), 1),
                "active_robots": int(np.sum(self.active_mask)),
                "total_robots": int(self.num_robots),
                "comms_links": int(self.comms_links),
                "survivors_found": sum(1 for s in self.survivors if s.get("discovered")),
                "survivors_rescued": sum(1 for s in self.survivors if s.get("status") == "rescued"),
                "cbf_interventions": int(self.cbf_interventions_total),
                "repairs_completed": len(self.repair_events),
                "timeline_events": [f"s{e['step']}:{e['label']}" for e in self.timeline_events[-8:]],
                "policy_mode": self.policy_mode,
            }
        return edge_mission_debrief(stats)

    def run_multi_seed_tournament(self, num_seeds: int = 5, steps_per_trial: int = 110) -> Dict[str, Any]:
        """Run multi-seed statistical policy tournament returning mean ± std dev across 4 policies."""
        n_seeds = max(2, min(10, int(num_seeds)))
        n_steps = max(50, min(200, int(steps_per_trial)))
        with self.lock:
            half_m = min(30.0, self.arena_half_size_m)
            btype = self.building_type
            num_r = self.num_robots

        policies = [
            ("voronoi_astar", "Voronoi + A*"),
            ("rl_policy", "RL Neural MLP"),
            ("greedy", "Greedy Naive"),
            ("plugin:spiral_perimeter", "Perimeter Plugin"),
        ]
        summary = []
        t0 = time.perf_counter()
        for pol_key, pol_label in policies:
            covs: List[float] = []
            effs: List[float] = []
            for s_idx in range(n_seeds):
                raw = generate_architectural_from_prompt(
                    prompt=btype,
                    half_size_m=half_m,
                    entrance_edge="west",
                    seed=4000 + s_idx * 97,
                    damage_mode="earthquake",
                    num_survivors=3,
                    num_hazards=1,
                )
                ent = EntranceConfig(edge="west", offset_m=0.0, door_width_m=3.2)
                spec = GeneratedArenaSpec(
                    title=raw["title"], rationale=raw["rationale"],
                    dynamic_obstacle_xy=raw.get("dynamic_obstacle_xy", []),
                    walls=[WallSegmentSpec(**w) for w in raw.get("walls", [])],
                    intact_walls=[WallSegmentSpec(**w) for w in raw.get("intact_walls", [])],
                    rooms=raw.get("rooms", []), scorecard=raw.get("scorecard"),
                    building_type=btype,
                )
                sim = SwarmRuntime(
                    num_robots=num_r,
                    half_size_m=half_m,
                    comms_radius_m=max(4.5, half_m * 0.38),
                    record_replays=False,
                    shared_rl_policy=self.rl_policy,
                )
                sim.policy_mode = pol_key
                sim.apply_map_and_entrance(ApplyMapRequest(spec=spec, half_size_m=half_m, entrance=ent, num_robots=num_r))
                sim.running = False
                sim.planner.policy_mode = "voronoi_astar" if pol_key.startswith("plugin:") else pol_key
                sim.planner.config.replan_every_n_steps = 10
                for _ in range(n_steps):
                    sim._step_unlocked()
                rc = float(sim.reachable_coverage_pct)
                found = sum(1 for s in sim.survivors if s.get("discovered"))
                eff = round(min(100.0, 0.72 * rc + 28.0 * (found / max(1, len(sim.survivors)))), 1)
                covs.append(rc)
                effs.append(eff)

            summary.append({
                "policy": pol_key,
                "label": pol_label,
                "seeds": n_seeds,
                "cov_mean": round(float(np.mean(covs)), 1),
                "cov_std": round(float(np.std(covs)), 1),
                "eff_mean": round(float(np.mean(effs)), 1),
                "eff_std": round(float(np.std(effs)), 1),
            })

        summary.sort(key=lambda x: x["cov_mean"], reverse=True)
        return {
            "status": "ok",
            "seeds": n_seeds,
            "steps_per_trial": n_steps,
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "results": summary,
        }

    def start_showcase_demo(self) -> Dict[str, Any]:
        """1-Click choreographed Showcase Demo: 60m Hospital Trauma Wing + 10 rovers + CBF active."""
        raw = build_flagship_spec(
            flagship_id="hospital_trauma",
            half_size_m=30.0,
            entrance_edge="west",
            entrance_offset_m=0.0,
            damage_mode="earthquake",
            time_of_day="day",
            num_survivors=3,
            num_hazards=1,
            enable_dynamic=True,
        )
        ent = EntranceConfig(edge="west", offset_m=0.0, door_width_m=3.6)
        showcase_title = f"{raw['title']} (60m)"
        spec_clean = GeneratedArenaSpec(
            title=showcase_title,
            rationale=raw["rationale"],
            dynamic_obstacle_xy=raw.get("dynamic_obstacle_xy", []),
            walls=[WallSegmentSpec(**w) for w in raw.get("walls", [])],
            intact_walls=[WallSegmentSpec(**w) for w in raw.get("intact_walls", [])],
            rooms=raw.get("rooms", []),
            scorecard=raw.get("scorecard"),
            damage_mode="earthquake",
            time_of_day="day",
            building_type="hospital",
            custom_survivors=raw.get("custom_survivors"),
            custom_hazards=raw.get("custom_hazards"),
        )
        self.apply_map_and_entrance(
            ApplyMapRequest(
                half_size_m=30.0,
                entrance=ent,
                spec=spec_clean,
                target_coverage_pct=92.0,
                fault_mode="baseline",
                num_robots=10,
                num_survivors=3,
                num_hazards=1,
                enable_dynamic=True,
            )
        )
        with self.lock:
            self.cbf_shield.enabled = True
            self.showcase_active = True
            self.running = True
        return {
            "status": "showcase_started",
            "title": showcase_title,
            "half_size_m": 30.0,
            "num_robots": 10,
        }

    def set_all_robots(self, make_active: bool) -> None:
        with self.lock:
            self.active_mask[:] = bool(make_active)
            if make_active:
                for i in range(self.num_robots):
                    if self.battery_pct[i] <= 1.0:
                        self.battery_pct[i] = 100.0
            self._handle_active_transitions_unlocked()
            self._update_comms_unlocked(self.poses[:, :2])
            current_cov = (
                float(self._external_payload.get("coverage", 0.0))
                if (self.source_mode == "isaac_sim" and self._external_payload is not None)
                else self._arena_coverage_pct_unlocked()
            )
            self._record_history_unlocked(current_cov)

    def toggle_robot(self, robot_idx: int) -> None:
        with self.lock:
            if 0 <= robot_idx < self.num_robots:
                next_state = not bool(self.active_mask[robot_idx])
                self.active_mask[robot_idx] = next_state
                if next_state and self.battery_pct[robot_idx] <= 1.0:
                    self.battery_pct[robot_idx] = 100.0
                self._handle_active_transitions_unlocked()
                self._update_comms_unlocked(self.poses[:, :2])
                current_cov = (
                    float(self._external_payload.get("coverage", 0.0))
                    if (self.source_mode == "isaac_sim" and self._external_payload is not None)
                    else self._arena_coverage_pct_unlocked()
                )
                self._record_history_unlocked(current_cov)

    def _clone_arena_spec_unlocked(self) -> Tuple[float, EntranceConfig, GeneratedArenaSpec]:
        half_m = float(self.arena_half_size_m)
        ent_copy = EntranceConfig(**self.entrance.model_dump())
        walls_spec = [
            WallSegmentSpec(
                x1=float(w["x1"]),
                y1=float(w["y1"]),
                x2=float(w["x2"]),
                y2=float(w["y2"]),
                thickness=float(w.get("thickness", 0.24)),
                kind=str(w.get("kind", "wall")),
            )
            for w in self.interior_walls
        ]
        spec_copy = GeneratedArenaSpec(
            title=str(self.map_title),
            rationale=str(self.map_rationale),
            dynamic_obstacle_xy=list(self.dynamic_xy),
            walls=walls_spec,
            custom_survivors=list(self._custom_survivor_specs) if self._custom_survivor_specs else None,
            custom_hazards=list(self._custom_hazard_specs) if self._custom_hazard_specs else None,
            rooms=[dict(r) for r in self.rooms],
            scorecard=dict(self.scorecard) if self.scorecard else None,
            damage_mode=self.damage_mode,
            time_of_day=self.time_of_day,
            building_type=self.building_type,
        )
        return half_m, ent_copy, spec_copy

    def _run_headless_eval(
        self,
        half_m: float,
        ent_copy: EntranceConfig,
        spec_copy: GeneratedArenaSpec,
        num_robots: int = 10,
        max_steps: int = 120,
    ) -> Dict[str, Any]:
        """Fast headless simulation rollout for Pre-Incident Entry & Fleet Sizing analysis."""
        sim = SwarmRuntime(
            num_robots=num_robots,
            half_size_m=half_m,
            comms_radius_m=max(4.5, half_m * 0.38),
            record_replays=False,
            shared_rl_policy=self.rl_policy,
        )
        sim.heterogeneous_fleet = bool(self.heterogeneous_fleet)
        sim.policy_mode = "voronoi_astar"
        sim.running = False
        sim.apply_map_and_entrance(
            ApplyMapRequest(
                spec=spec_copy,
                half_size_m=half_m,
                entrance=ent_copy,
                target_coverage_pct=99.0,
                fault_mode="baseline",
                fault_robot_ids=[],
                num_robots=num_robots,
                enable_dynamic=bool(self.dynamic_enabled),
            )
        )
        sim.running = False
        sim.planner.config.use_astar = False
        sim.planner.config.replan_every_n_steps = 6
        sim.planner.config.frontier_subsample = 4

        steps_to_80: Optional[int] = None
        for st_idx in range(1, max_steps + 1):
            sim._step_unlocked()
            if steps_to_80 is None and float(sim.reachable_coverage_pct) >= 80.0:
                steps_to_80 = st_idx
            if sim.auto_stopped:
                break

        reach_pct = round(float(sim.reachable_coverage_pct), 1)
        survs_found = sum(1 for s in sim.survivors if s.get("discovered"))
        speed_bonus = max(0.0, (max_steps - (steps_to_80 or max_steps)) * 0.25)
        score = round(reach_pct + survs_found * 8.0 + speed_bonus, 1)
        return {
            "reachable_cov_pct": reach_pct,
            "steps_to_80": steps_to_80,
            "steps_run": sim.step_count,
            "survivors_found": survs_found,
            "total_survivors": len(sim.survivors),
            "score": score,
        }

    def analyze_entry_points(self) -> Dict[str, Any]:
        """#D10 Entry-Point Optimizer: simulate N/S/E/W entrances and rank fastest sweep."""
        with self.lock:
            half_m, ent_copy, spec_copy = self._clone_arena_spec_unlocked()
            cur_edge = ent_copy.edge
        max_steps = 135 if half_m >= 35.0 else 110
        results: List[Dict[str, Any]] = []
        for edge in ("west", "east", "north", "south"):
            ent_test = EntranceConfig(
                edge=edge,
                offset_m=0.0,
                bay_depth_m=ent_copy.bay_depth_m,
                bay_width_m=ent_copy.bay_width_m,
                door_width_m=ent_copy.door_width_m,
            )
            ev = self._run_headless_eval(half_m, ent_test, spec_copy, num_robots=self.num_robots, max_steps=max_steps)
            results.append({"edge": edge, **ev})
        results.sort(key=lambda r: (r["score"], r["reachable_cov_pct"]), reverse=True)
        rec = results[0]["edge"] if results else cur_edge
        return {
            "recommended_edge": rec,
            "current_edge": cur_edge,
            "results": results,
        }

    def analyze_fleet_sizing(self) -> Dict[str, Any]:
        """#D11 Fleet-Sizing Curve: sweep 2..16 robots and identify diminishing-returns knee."""
        with self.lock:
            half_m, ent_copy, spec_copy = self._clone_arena_spec_unlocked()
        max_steps = 130 if half_m >= 35.0 else 105
        curve: List[Dict[str, Any]] = []
        for n_rob in (2, 4, 6, 8, 10, 12, 16):
            ev = self._run_headless_eval(half_m, ent_copy, spec_copy, num_robots=n_rob, max_steps=max_steps)
            curve.append({
                "num_robots": n_rob,
                "reachable_cov_pct": ev["reachable_cov_pct"],
                "steps_to_80": ev["steps_to_80"],
                "survivors_found": ev["survivors_found"],
                "cov_per_robot": round(ev["reachable_cov_pct"] / float(n_rob), 2),
                "score": ev["score"],
            })

        max_cov = max(c["reachable_cov_pct"] for c in curve) if curve else 0.0
        rec = curve[-1]["num_robots"] if curve else 10
        for item in curve:
            if item["reachable_cov_pct"] >= max(0.0, max_cov - 3.0):
                rec = item["num_robots"]
                break
        summary = f"Optimal knee at {rec} robots ({max_cov:.1f}% peak reachable coverage; diminishing returns above {rec})."
        return {
            "recommended_robots": rec,
            "peak_cov_pct": max_cov,
            "summary": summary,
            "curve": curve,
        }

    def export_ros_map(self) -> Dict[str, Any]:
        """#D13 Standard ROS map_server export (.pgm P5 + .yaml + sector assignments JSON)."""
        with self.lock:
            step_n = int(self.step_count)
            masked_grid, _ = self.grid.get_discovered_view()
            res = float(self.grid.config.resolution_m)
            wh = float(self.world_half_size_m)
            rooms_copy = [dict(r) for r in self.rooms]
            title = str(self.map_title)

        n = int(masked_grid.shape[0])
        pgm = np.full((n, n), 205, dtype=np.uint8)
        pgm[masked_grid == FREE] = 254
        pgm[masked_grid == OCCUPIED] = 0
        pgm_flipped = np.flipud(pgm)

        os.makedirs(EXPORTS_DIR, exist_ok=True)
        pgm_name = f"swarmx_map_step_{step_n}.pgm"
        yaml_name = f"swarmx_map_step_{step_n}.yaml"
        sec_name = f"swarmx_sectors_step_{step_n}.json"
        pgm_path = os.path.join(EXPORTS_DIR, pgm_name)
        yaml_path = os.path.join(EXPORTS_DIR, yaml_name)
        sec_path = os.path.join(EXPORTS_DIR, sec_name)

        with open(pgm_path, "wb") as pf:
            header = f"P5\n# SWARM-X ROS2 map_server export ({title})\n{n} {n}\n255\n".encode("ascii")
            pf.write(header)
            pf.write(pgm_flipped.tobytes())

        yaml_txt = (
            f"image: {pgm_name}\n"
            f"mode: trinary\n"
            f"resolution: {res:.4f}\n"
            f"origin: [{-wh:.4f}, {-wh:.4f}, 0.0]\n"
            f"negate: 0\n"
            f"occupied_thresh: 0.65\n"
            f"free_thresh: 0.196\n"
        )
        with open(yaml_path, "w", encoding="utf-8") as yf:
            yf.write(yaml_txt)

        sectors_payload = {
            "map_title": title,
            "step": step_n,
            "resolution_m": res,
            "origin_xy": [-wh, -wh],
            "num_robots": self.num_robots,
            "sectors": [
                {
                    "sector_id": r.get("id"),
                    "name": r.get("name"),
                    "role": r.get("role"),
                    "center_xy": [r.get("cx"), r.get("cy")],
                    "sealed": bool(r.get("sealed", False)),
                    "assigned_robot": f"Robot_{idx % max(1, self.num_robots)}",
                }
                for idx, r in enumerate(rooms_copy)
            ],
        }
        with open(sec_path, "w", encoding="utf-8") as sf:
            json.dump(sectors_payload, sf, indent=2)

        return {
            "status": "exported",
            "step": step_n,
            "pgm_url": f"/exports/{pgm_name}",
            "yaml_url": f"/exports/{yaml_name}",
            "sectors_url": f"/exports/{sec_name}",
            "resolution_m": res,
            "cells": n,
        }

    def export_search_plan_report(self) -> Dict[str, Any]:
        """#D15 Printable 1-page Pre-Incident Search-Plan PDF/HTML Report."""
        with self.lock:
            step_n = int(self.step_count)
            half_m = float(self.arena_half_size_m)
            title = str(self.map_title)
            rationale = str(self.map_rationale)
            ent = self.entrance.model_dump()
            walls_c = [dict(w) for w in self.interior_walls]
            rooms_c = [dict(r) for r in self.rooms]
            hazs_c = [dict(h) for h in self.hazards]
            score_c = dict(self.scorecard) if self.scorecard else validate_building_plan(
                walls_c, rooms_c, half_m, ent["edge"], ent["offset_m"]
            )
            num_rob = int(self.num_robots)
            dmg = str(self.damage_mode)
            tod = str(self.time_of_day)

        svg_sz = 360
        pad = 16
        sc = (svg_sz - pad * 2) / (half_m * 2.0)

        def s_px(x: float, y: float) -> Tuple[float, float]:
            return round(svg_sz * 0.5 + x * sc, 1), round(svg_sz * 0.5 - y * sc, 1)

        svg_parts = [
            f'<svg width="{svg_sz}" height="{svg_sz}" viewBox="0 0 {svg_sz} {svg_sz}" style="border:1px solid #cbd5e1;background:#f8fafc;border-radius:6px;">'
        ]
        bx0, by0 = s_px(-half_m, half_m)
        bx1, by1 = s_px(half_m, -half_m)
        svg_parts.append(f'<rect x="{bx0}" y="{by0}" width="{round(bx1-bx0,1)}" height="{round(by1-by0,1)}" fill="#ffffff" stroke="#0f172a" stroke-width="2"/>')
        for w in walls_c:
            x1p, y1p = s_px(float(w["x1"]), float(w["y1"]))
            x2p, y2p = s_px(float(w["x2"]), float(w["y2"]))
            col = "#ea580c" if w.get("kind") == "obstacle" else "#0284c7"
            svg_parts.append(f'<line x1="{x1p}" y1="{y1p}" x2="{x2p}" y2="{y2p}" stroke="{col}" stroke-width="2.2" stroke-linecap="round"/>')
        for rm in rooms_c:
            cxp, cyp = s_px(float(rm.get("cx", 0)), float(rm.get("cy", 0)))
            lbl = html.escape(str(rm.get("name", ""))[:18])
            svg_parts.append(f'<text x="{cxp}" y="{cyp}" font-family="Arial,sans-serif" font-size="7" font-weight="bold" fill="#334155" text-anchor="middle">{lbl}</text>')
        for hz in hazs_c:
            hxp, hyp = s_px(float(hz["x"]), float(hz["y"]))
            svg_parts.append(f'<circle cx="{hxp}" cy="{hyp}" r="8" fill="rgba(234,179,8,0.35)" stroke="#ca8a04" stroke-width="1.5"/>')
        svg_parts.append("</svg>")
        svg_map = "".join(svg_parts)

        est_sweep_min = round(max(1.5, (half_m * 2.0 * half_m * 2.0) / max(1, num_rob) / 680.0), 1)
        sector_rows = ""
        for idx, rm in enumerate(rooms_c):
            r_name = html.escape(str(rm.get("name", f"Zone {idx+1}")))
            r_role = html.escape(str(rm.get("role", "sector")).upper())
            st = "SEALED VAULT (Perimeter Only)" if rm.get("sealed") else "Accessible Search Sector"
            unit = f"Robot_{idx % max(1, num_rob)}"
            sector_rows += f"<tr><td><strong>{r_name}</strong></td><td>{r_role}</td><td>{unit}</td><td>{st}</td></tr>"
        if not sector_rows:
            sector_rows = "<tr><td colspan='4'>Custom unstructured arena (full sweep assigned evenly across fleet).</td></tr>"

        html_doc = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>SWARM-X Pre-Incident Search Plan — {html.escape(title)}</title>
  <style>
    body {{ font-family: "Segoe UI", Arial, sans-serif; color: #0f172a; margin: 24px auto; max-width: 900px; padding: 0 18px; }}
    .head {{ display: flex; justify-content: space-between; align-items: flex-start; border-bottom: 2px solid #0f172a; padding-bottom: 10px; margin-bottom: 14px; }}
    h1 {{ margin: 0 0 4px; font-size: 20px; }}
    .sub {{ font-size: 12px; color: #475569; }}
    .btn-print {{ background: #0284c7; color: #fff; border: none; padding: 8px 14px; border-radius: 5px; font-weight: 600; cursor: pointer; }}
    .grid {{ display: grid; grid-template-columns: 370px 1fr; gap: 18px; align-items: start; margin-bottom: 16px; }}
    .kpi-grid {{ display: grid; grid-template-columns: repeat(2, 1fr); gap: 8px; margin-bottom: 10px; }}
    .kpi {{ border: 1px solid #cbd5e1; border-radius: 6px; padding: 8px 10px; background: #f8fafc; }}
    .kpi-lbl {{ font-size: 10px; text-transform: uppercase; color: #64748b; font-weight: 700; }}
    .kpi-val {{ font-size: 16px; font-weight: 700; margin-top: 2px; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 11.5px; margin-top: 6px; }}
    th, td {{ border: 1px solid #cbd5e1; padding: 6px 8px; text-align: left; }}
    th {{ background: #f1f5f9; text-transform: uppercase; font-size: 10px; color: #475569; }}
    @media print {{ .btn-print {{ display: none; }} body {{ margin: 0; }} }}
  </style>
</head>
<body>
  <div class="head">
    <div>
      <h1>SWARM-X Tactical Pre-Incident Search Plan</h1>
      <div class="sub">{html.escape(title)} · Scale: {half_m*2:.0f}m × {half_m*2:.0f}m · Damage: {html.escape(dmg.upper())} · Occupancy: {html.escape(tod.upper())}</div>
    </div>
    <button class="btn-print" onclick="window.print()">Print / Save PDF</button>
  </div>
  <div class="grid">
    <div>{svg_map}</div>
    <div>
      <div class="kpi-grid">
        <div class="kpi"><div class="kpi-lbl">Recommended Entry</div><div class="kpi-val">{html.escape(str(ent['edge']).upper())} Edge (Door {ent['door_width_m']}m)</div></div>
        <div class="kpi"><div class="kpi-lbl">Assigned Fleet Size</div><div class="kpi-val">{num_rob} Autonomous Rovers</div></div>
        <div class="kpi"><div class="kpi-lbl">Building Realism Score</div><div class="kpi-val">{score_c.get('realism_score', 100)} / 100</div></div>
        <div class="kpi"><div class="kpi-lbl">Est. Full Sweep Time</div><div class="kpi-val">~{est_sweep_min} min</div></div>
      </div>
      <p style="font-size:12px;color:#334155;line-height:1.45;"><strong>Architectural Summary:</strong> {html.escape(rationale)}</p>
      <p style="font-size:11.5px;color:#475569;"><strong>Reachability:</strong> {score_c.get('reachable_rooms_pct', 100.0)}% of open rooms accessible ({score_c.get('open_rooms', 0)} open, {score_c.get('sealed_count', 0)} sealed vaults). Active Hazards: {len(hazs_c)}.</p>
    </div>
  </div>
  <h3 style="margin:8px 0 4px;font-size:13px;">Sector &amp; Unit Deployment Assignments</h3>
  <table><thead><tr><th>Room / Zone</th><th>Role</th><th>Assigned Unit</th><th>Access Status</th></tr></thead><tbody>{sector_rows}</tbody></table>
</body>
</html>"""

        os.makedirs(EXPORTS_DIR, exist_ok=True)
        fname = f"search_plan_step_{step_n}.html"
        fpath = os.path.join(EXPORTS_DIR, fname)
        with open(fpath, "w", encoding="utf-8") as f:
            f.write(html_doc)
        return {
            "status": "exported",
            "filename": fname,
            "url": f"/exports/{fname}",
        }

    def train_rl_policy(self, episodes: int = 6, steps_per_episode: int = 75) -> Dict[str, Any]:
        """Train the neural RLFrontierPolicy via episodic REINFORCE on headless arena rollouts."""
        with self.lock:
            self._rl_training_in_progress = True
            half_m, ent_copy, spec_copy = self._clone_arena_spec_unlocked()
            het_flag = bool(self.heterogeneous_fleet)

        t0 = time.perf_counter()
        ep_logs: List[Dict[str, Any]] = []
        n_ep = int(np.clip(episodes, 1, 25))
        n_st = int(np.clip(steps_per_episode, 30, 200))

        try:
            for ep in range(n_ep):
                sim = SwarmRuntime(
                    num_robots=self.num_robots,
                    half_size_m=half_m,
                    comms_radius_m=max(4.5, half_m * 0.38),
                    record_replays=False,
                    shared_rl_policy=self.rl_policy,
                )
                sim.heterogeneous_fleet = het_flag
                sim.policy_mode = "rl_policy"
                sim.running = False
                sim.apply_map_and_entrance(
                    ApplyMapRequest(
                        spec=spec_copy,
                        half_size_m=half_m,
                        entrance=ent_copy,
                        target_coverage_pct=99.9,
                        fault_mode="baseline",
                        fault_robot_ids=[],
                    )
                )
                sim.running = False
                sim.planner.config.use_astar = False
                sim.planner.config.replan_every_n_steps = 5
                sim.planner.config.frontier_subsample = 4

                traj: List[Tuple[np.ndarray, int, float]] = []
                prev_cov = float(sim._arena_coverage_pct_unlocked())
                prev_survs = sum(1 for s in sim.survivors if s.get("discovered"))

                for _ in range(n_st):
                    step_trace: List[Tuple[np.ndarray, int]] = []
                    sim._step_unlocked(rl_stochastic=True, rl_trace=step_trace)
                    cur_cov = float(sim._arena_coverage_pct_unlocked())
                    cur_survs = sum(1 for s in sim.survivors if s.get("discovered"))
                    step_reward = (cur_cov - prev_cov) * 1.45 + (cur_survs - prev_survs) * 10.0 - 0.04
                    prev_cov = cur_cov
                    prev_survs = cur_survs
                    for feat_mat, act_i in step_trace:
                        traj.append((feat_mat, act_i, step_reward))

                total_ret = self.rl_policy.update_from_trajectory(traj, lr=0.015, gamma=0.94)
                final_reach = round(float(sim.reachable_coverage_pct), 2)
                self.rl_policy.trained_episodes += 1
                self.rl_policy.best_coverage_pct = max(self.rl_policy.best_coverage_pct, final_reach)
                self.rl_policy.last_mean_reward = round(total_ret / max(1, len(traj)), 3)
                self.rl_policy.reward_history.append(round(total_ret, 2))
                self.rl_policy.reward_history = self.rl_policy.reward_history[-40:]
                ep_logs.append({
                    "episode": int(self.rl_policy.trained_episodes),
                    "decisions": len(traj),
                    "total_reward": round(total_ret, 2),
                    "reachable_cov_pct": final_reach,
                })

            self.rl_policy.save()
        finally:
            with self.lock:
                self._rl_training_in_progress = False

        return {
            "status": "trained",
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "episodes_run": n_ep,
            "episode_logs": ep_logs,
            "policy": self.rl_policy.metadata(),
        }

    def run_benchmark_suite(self, steps_per_trial: int = 220) -> List[Dict[str, Any]]:
        """Execute 6 standardized headless trials (4 fault scenarios + RL Neural Policy + Greedy Baseline)."""
        with self.lock:
            half_m, ent_copy, spec_copy = self._clone_arena_spec_unlocked()
            title_copy = str(self.map_title)
            het_flag = bool(self.heterogeneous_fleet)

        trial_defs = [
            ("baseline", "voronoi_astar", "Voronoi + A*"),
            ("permanent_fault", "voronoi_astar", "Perm Fault (-2)"),
            ("fault_recover", "voronoi_astar", "Self-Heal Tech"),
            ("cascading_fault", "voronoi_astar", "Cascading (-4)"),
            ("baseline", "rl_policy", "RL Neural MLP"),
            ("baseline", "greedy", "Greedy Naive"),
        ]

        results: List[Dict[str, Any]] = []
        max_steps = int(np.clip(steps_per_trial, 60, 500))

        for mode_key, pol_key, short_label in trial_defs:
            t0 = time.perf_counter()
            sim = SwarmRuntime(
                num_robots=self.num_robots,
                half_size_m=half_m,
                comms_radius_m=max(4.5, half_m * 0.38),
                record_replays=False,
                shared_rl_policy=self.rl_policy,
            )
            sim.heterogeneous_fleet = het_flag
            sim.policy_mode = pol_key
            sim.running = False
            sim.apply_map_and_entrance(
                ApplyMapRequest(
                    spec=spec_copy,
                    half_size_m=half_m,
                    entrance=ent_copy,
                    target_coverage_pct=99.9,
                    fault_mode=mode_key,
                    fault_robot_ids=[],
                )
            )
            sim.running = False
            sim.planner.policy_mode = pol_key
            sim.planner.config.replan_every_n_steps = 8
            sim.planner.config.astar_max_expansions = 4000
            sim.planner.astar.config.max_expansions = 4000
            sim.planner.config.frontier_subsample = 2

            steps_to_85: Optional[int] = None
            steps_to_90: Optional[int] = None
            links_accum: List[int] = []

            while sim.step_count < max_steps:
                sim._step_unlocked()
                links_accum.append(int(sim.comms_links))
                rc = float(sim.reachable_coverage_pct)
                if steps_to_85 is None and rc >= 85.0:
                    steps_to_85 = int(sim.step_count)
                if steps_to_90 is None and rc >= 90.0:
                    steps_to_90 = int(sim.step_count)
                if sim.auto_stopped and rc >= 96.0:
                    break

            final_cov = round(float(sim._arena_coverage_pct_unlocked()), 2)
            reach_cov = round(float(sim.reachable_coverage_pct), 2)
            mean_links = round(float(np.mean(links_accum)) if links_accum else 0.0, 2)
            survs_found = sum(1 for s in sim.survivors if s.get("discovered"))
            survs_rescued = sum(1 for s in sim.survivors if s.get("status") == "rescued")
            survs_total = max(1, len(sim.survivors))
            total_dist = round(float(np.sum(sim.odometer_m)), 2)
            conv_step = steps_to_85 if steps_to_85 is not None else max_steps
            speed_bonus = max(0.0, 1.0 - (float(conv_step) / float(max_steps * 1.25)))
            eff_score = round(
                min(
                    100.0,
                    0.54 * reach_cov
                    + 14.0 * (float(survs_found) / float(survs_total))
                    + 10.0 * (float(survs_rescued) / float(survs_total))
                    + 22.0 * speed_bonus,
                ),
                1,
            )

            results.append({
                "scenario": f"{title_copy} · {short_label}",
                "label": short_label,
                "mode": mode_key,
                "policy": pol_key,
                "arena_size_m": round(half_m * 2.0, 1),
                "final_step": int(sim.step_count),
                "final_coverage_pct": final_cov,
                "reachable_coverage_pct": reach_cov,
                "steps_to_85_pct": steps_to_85,
                "steps_to_90_pct": steps_to_90,
                "mean_comms_links": mean_links,
                "survivors_found": survs_found,
                "survivors_rescued": survs_rescued,
                "survivors_total": len(sim.survivors),
                "active_robots_end": int(np.sum(sim.active_mask)),
                "total_path_m": total_dist,
                "efficiency_score": eff_score,
                "elapsed_s": round(time.perf_counter() - t0, 3),
            })

        os.makedirs(EXPORTS_DIR, exist_ok=True)
        bench_path = os.path.join(EXPORTS_DIR, "fault_tolerance_benchmark.json")
        with open(bench_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        return results

    def export_mission_recording(self) -> Dict[str, Any]:
        """Export a complete, shareable .swarmx.json mission recording for 2D/3D replay."""
        with self.lock:
            step_n = int(self.step_count)
            anchor = _command_bay_anchor(self.arena_half_size_m, self.entrance)
            recording = {
                "format": "swarmx-recording-v1",
                "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "scenario": self.map_title,
                "rationale": self.map_rationale,
                "step": step_n,
                "arena_half_size_m": self.arena_half_size_m,
                "half_size_m": self.world_half_size_m,
                "resolution_m": self.grid.config.resolution_m,
                "num_cells": self.grid.config.num_cells,
                "fault_mode": self.fault_mode,
                "policy_mode": self.policy_mode,
                "heterogeneous_fleet": self.heterogeneous_fleet,
                "auto_recharge_enabled": self.auto_recharge_enabled,
                "entrance": self.entrance.model_dump(),
                "command_bay": {"x": anchor[0], "y": anchor[1], "edge": self.entrance.edge},
                "environment_type": getattr(self, "environment_type", "building"),
                "terrain_id": getattr(self, "terrain_id", None),
                "terrain_props": list(getattr(self, "terrain_props", []) or []),
                "num_floors": int(self.num_floors),
                "floors": [
                    {"floor": int(fl), "walls": list(self.upper_floors.get(fl, {}).get("walls", []))}
                    for fl in range(2, self.num_floors + 1)
                ],
                "ground_truth_walls": [dict(w) for w in self.interior_walls],
                "closed_enclosures": [dict(e) for e in self.closed_enclosure_details],
                "no_go_zones": [dict(z) for z in self.no_go_zones],
                "priority_waypoints": [dict(w) for w in self.priority_waypoints],
                "competitive_stats": self._competitive_stats_unlocked(),
                "timeline_events": list(self.timeline_events[-24:]),
                "frames": list(self.replay_frames),
            }

        os.makedirs(EXPORTS_DIR, exist_ok=True)
        fname = f"mission_replay_step_{step_n}_{int(time.time()) % 10000}.swarmx.json"
        fpath = os.path.join(EXPORTS_DIR, fname)
        with open(fpath, "w", encoding="utf-8") as f:
            json.dump(recording, f)

        return {
            "status": "exported",
            "filename": fname,
            "path": fpath,
            "url": f"/exports/{fname}",
            "frame_count": len(recording["frames"]),
        }

    def export_replay_video(self, filename: Optional[str] = None, fps: int = 12) -> Dict[str, Any]:
        """Render either a saved .swarmx.json or current mission frames to a shareable MP4 video."""
        with self.lock:
            if self._isaac_replay_proc is not None and self._isaac_replay_proc.poll() is None:
                return {
                    "status": "already_running",
                    "pid": self._isaac_replay_proc.pid,
                    "message": f"Path-Traced Cinema Renderer is already running (PID {self._isaac_replay_proc.pid}).",
                }
        if filename:
            safe_name = os.path.basename(filename)
            src_path = os.path.join(EXPORTS_DIR, safe_name)
            if not os.path.exists(src_path):
                raise FileNotFoundError(f"Recording not found: {safe_name}")
            with open(src_path, "r", encoding="utf-8") as f:
                recording = json.load(f)
            base_stem = safe_name.replace(".swarmx.json", "")
        else:
            exp = self.export_mission_recording()
            with open(exp["path"], "r", encoding="utf-8") as f:
                recording = json.load(f)
            base_stem = exp["filename"].replace(".swarmx.json", "")

        mp4_name = f"{base_stem}.mp4"
        mp4_path = os.path.join(EXPORTS_DIR, mp4_name)
        rendered_n = _render_recording_to_mp4(recording, mp4_path, fps=fps)
        return {
            "status": "exported",
            "filename": mp4_name,
            "path": mp4_path,
            "url": f"/exports/{mp4_name}",
            "frames_rendered": rendered_n,
            "fps": fps,
        }

    def list_recordings(self) -> List[Dict[str, Any]]:
        os.makedirs(EXPORTS_DIR, exist_ok=True)
        entries: List[Dict[str, Any]] = []
        for fn in os.listdir(EXPORTS_DIR):
            if fn.endswith(".swarmx.json") or fn.endswith(".mp4"):
                fp = os.path.join(EXPORTS_DIR, fn)
                st = os.stat(fp)
                entries.append({
                    "filename": fn,
                    "kind": "video" if fn.endswith(".mp4") else "recording",
                    "url": f"/exports/{fn}",
                    "size_kb": round(st.st_size / 1024.0, 1),
                    "mtime": int(st.st_mtime),
                })
        entries.sort(key=lambda x: x["mtime"], reverse=True)
        return entries[:24]

    def load_recording(self, filename: str) -> Dict[str, Any]:
        safe_name = os.path.basename(filename)
        fpath = os.path.join(EXPORTS_DIR, safe_name)
        if not safe_name.endswith(".swarmx.json") or not os.path.exists(fpath):
            raise FileNotFoundError(f"Recording not found: {safe_name}")
        with open(fpath, "r", encoding="utf-8") as f:
            return json.load(f)

    def export_mission_report(self) -> Dict[str, Any]:
        """Generate timestamped Markdown & self-contained HTML+SVG mission debrief reports."""
        with self.lock:
            step_n = int(self.step_count)
            title = str(self.map_title)
            rationale = str(self.map_rationale)
            arena_span = round(self.arena_half_size_m * 2.0, 1)
            ent_edge = str(self.entrance.edge).upper()
            f_mode = str(self.fault_mode)
            pol_mode = str(self.policy_mode)
            cov_pct = round(float(self._arena_coverage_pct_unlocked()), 2)
            reach_pct = round(float(self.reachable_coverage_pct), 2)
            inac_pct = round(float(self.inaccessible_area_pct), 2)
            solo_pct = round(float(self.mean_rover_coverage_pct), 2)
            mesh_lift = round(max(0.0, cov_pct - solo_pct), 2)
            stop_rsn = str(self.stop_reason)
            links_now = int(self.comms_links)
            robots = self._build_robot_list_unlocked()
            masked_grid, masked_sem = self.grid.get_discovered_view()
            _, disc_encs, _ = self._filter_discovered_geometry_unlocked(masked_grid, masked_sem)
            survs = [dict(s) for s in self.survivors]
            hazs = [dict(h) for h in self.hazards]
            r_paths = {p["survivor_id"]: p for p in self.rescue_paths}
            hist_copy = list(self.history)
            comp_stats = self._competitive_stats_unlocked()

        ts_str = time.strftime("%Y-%m-%d %H:%M:%S")
        active_cnt = sum(1 for r in robots if r["active"])
        total_dist = round(sum(float(r["distance_m"]) for r in robots), 2)
        found_cnt = sum(1 for s in survs if s.get("discovered"))
        rescued_cnt = sum(1 for s in survs if s.get("status") == "rescued")

        md_lines = [
            f"# SWARM-X Mission Debrief — {title}",
            f"**Generated:** {ts_str} | **Step:** `{step_n}` | **Policy:** `{pol_mode}` | **Stop Condition:** `{stop_rsn}`",
            "",
            "## 1. Executive Mission KPIs",
            f"- **Arena Dimensions:** `{arena_span}m × {arena_span}m` (Entry: `{ent_edge}`)",
            f"- **Fault Schedule Mode:** `{f_mode}` | **Active Fleet:** `{active_cnt} / {len(robots)}`",
            f"- **Discovered Coverage:** `{cov_pct:.2f}%` (**Reachable:** `{reach_pct:.2f}%`, **Inaccessible Sealed Boxes:** `{inac_pct:.2f}%`)",
            f"- **Peer Mesh Attribution:** Solo Mean `{solo_pct:.2f}%` | **Peer Mesh Lift:** `+{mesh_lift:.2f}%` ({links_now} active LoS links)",
            f"- **Fleet Odometer:** `{total_dist:.2f} m` total traveled | **Survivors:** `{found_cnt} Found / {rescued_cnt} Rescued` (of `{len(survs)}`)",
            "",
            f"> **Architectural Rationale:** {rationale}",
            "",
        ]
        if comp_stats["enabled"]:
            a, b = comp_stats["alpha"], comp_stats["beta"]
            md_lines.extend([
                "## 1b. Competitive 5v5 Scoreboard",
                f"- **Leader:** `{comp_stats['leader']}`",
                f"- **Team Alpha ({a['policy']}):** `{a['coverage_pct']:.1f}%` territory | `{a['survivors_rescued']}` rescued | Score `{a['score']}`",
                f"- **Team Beta ({b['policy']}):** `{b['coverage_pct']:.1f}%` territory | `{b['survivors_rescued']}` rescued | Score `{b['score']}`",
                "",
            ])

        md_lines.extend([
            "## 2. Triage & Survivor Extraction Summary",
            "| Entity ID | Status | Discovered Step | Rescued Step | Coordinates | Details |",
            "| :--- | :--- | :--- | :--- | :--- | :--- |",
        ])
        for s in survs:
            disc = bool(s.get("discovered"))
            coord_txt = f"({s['x']:.2f}m, {s['y']:.2f}m)" if disc else "Undiscovered (Blind)"
            rp = r_paths.get(s["id"])
            rp_txt = (
                f"Extracted to Command Bay"
                if s.get("status") == "rescued"
                else (
                    f"A* Route ({len(rp.get('waypoints', []))} waypoints)"
                    if (disc and rp and rp.get("reachable"))
                    else (s.get("signature", "") if not disc else str(s.get("status", "")).upper())
                )
            )
            md_lines.append(
                f"| `{s['id']}` | `{str(s.get('status', 'hidden')).upper()}` | {s.get('discovered_step') if disc else '—'} | {s.get('rescued_step') or '—'} | `{coord_txt}` | {rp_txt} |"
            )
        for h in hazs:
            disc = bool(h.get("discovered"))
            coord_txt = f"({h['x']:.2f}m, {h['y']:.2f}m)" if disc else "Undiscovered (Blind)"
            md_lines.append(
                f"| `{h['id']}` | {'DETECTED' if disc else 'MONITORING'} | — | — | `{coord_txt}` | Gas plume radius `{h.get('radius_m', 0.45):.2f}m` |"
            )

        md_lines.extend([
            "",
            "## 3. Discovered Sealed 4-Wall Enclosures",
        ])
        if not disc_encs:
            md_lines.append("_No sealed inaccessible 4-wall enclosures discovered yet._")
        else:
            md_lines.extend([
                "| Enclosure ID | Center (X, Y) | Dimensions | Area (m²) | Arena Share |",
                "| :--- | :--- | :--- | :--- | :--- |",
            ])
            for e in disc_encs:
                cx, cy = e["center"][0], e["center"][1]
                md_lines.append(
                    f"| `{e['id']}` | `({cx:.2f}m, {cy:.2f}m)` | `{e['width_m']:.1f}m × {e['depth_m']:.1f}m` | `{e['area_m2']:.2f}` | `{e['area_pct']:.2f}%` |"
                )

        md_lines.extend([
            "",
            "## 4. Per-Rover Telemetry Summary",
            "| Rover | Class | Mission State | Position (X, Y) | Odometer (m) | Local Map % | Battery |",
            "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
        ])
        for r in robots:
            cls_lbl = str(r.get("unit_class", "standard")).upper()
            st_lbl = str(r.get("mission_state", r["role"])).upper()
            md_lines.append(
                f"| `{r['name']}` | `{cls_lbl}` | `{st_lbl}` | `({r['x']:.2f}m, {r['y']:.2f}m)` | `{r['distance_m']:.2f} m` | `{r['local_cov_pct']:.1f}%` ({r['cells_discovered_count']} cells) | `{r['battery_pct']:.1f}%` |"
            )

        md_content = "\n".join(md_lines) + "\n"

        svg_chart = _render_history_svg(hist_copy, target_cov=self.target_coverage_pct)
        surv_rows_list = []
        for s in survs:
            s_disc = bool(s.get("discovered"))
            s_coord = f"({s['x']:.2f}m, {s['y']:.2f}m)" if s_disc else "Blind"
            s_step = s.get("discovered_step") if s_disc else "—"
            r_step = s.get("rescued_step") or "—"
            s_st = str(s.get("status", "hidden")).upper()
            s_vitals = (
                f"{str(s.get('triage_level', 'stable')).upper()} · {float(s.get('health_pct', 100.0)):.0f}%"
                if s_disc
                else "Masked"
            )
            surv_rows_list.append(
                f"<tr><td><strong>{html.escape(str(s['id']))}</strong></td>"
                f"<td>{html.escape(s_st)}</td>"
                f"<td>{html.escape(s_vitals)}</td>"
                f"<td>{s_step}</td>"
                f"<td>{r_step}</td>"
                f"<td>{s_coord}</td></tr>"
            )
        surv_rows_html = "".join(surv_rows_list)
        rover_rows_html = "".join(
            f"<tr><td><strong>{html.escape(str(r['name']))}</strong></td>"
            f"<td>{html.escape(str(r.get('unit_class', 'standard')).upper())}</td>"
            f"<td>{html.escape(str(r.get('mission_state', r['role'])).upper())}</td>"
            f"<td>({r['x']:.2f}m, {r['y']:.2f}m)</td>"
            f"<td>{r['distance_m']:.2f} m</td>"
            f"<td>{r['local_cov_pct']:.1f}%</td>"
            f"<td>{r['battery_pct']:.1f}%</td></tr>"
            for r in robots
        )

        html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<title>SWARM-X Mission Debrief — Step {step_n}</title>
<style>
  body {{ background:#090b0f; color:#eef2f6; font-family:Inter,-apple-system,Segoe UI,system-ui,sans-serif; max-width:1020px; margin:28px auto; padding:0 20px; line-height:1.5; }}
  h1 {{ font-size:20px; font-weight:700; letter-spacing:-0.01em; color:#eef2f6; margin-bottom:4px; }}
  h2 {{ font-size:13px; font-weight:700; letter-spacing:0.06em; text-transform:uppercase; color:#8b95a5; margin:22px 0 8px; }}
  .meta {{ color:#8b95a5; font-size:12px; font-family:Consolas,ui-monospace,monospace; margin-bottom:18px; }}
  .kpis {{ display:grid; grid-template-columns:repeat(4,1fr); gap:10px; margin-bottom:20px; }}
  .kpi {{ background:#0f1218; border:1px solid rgba(255,255,255,0.08); border-radius:8px; padding:12px 14px; }}
  .kpi .k {{ font-size:10.5px; letter-spacing:0.06em; text-transform:uppercase; color:#8b95a5; font-weight:600; }}
  .kpi .v {{ font-size:23px; font-weight:700; font-family:Consolas,ui-monospace,monospace; margin:4px 0 2px; color:#eef2f6; }}
  .kpi .meta {{ margin:0; font-size:11.5px; }}
  table {{ width:100%; border-collapse:collapse; margin:8px 0 20px; font-size:12.5px; background:#0f1218; border:1px solid rgba(255,255,255,0.08); border-radius:8px; overflow:hidden; font-variant-numeric:tabular-nums; }}
  th, td {{ padding:8px 12px; border-bottom:1px solid rgba(255,255,255,0.06); text-align:left; }}
  td {{ font-family:Consolas,ui-monospace,monospace; font-size:12px; }}
  th {{ background:#141922; color:#8b95a5; font-size:10.5px; font-family:Inter,system-ui,sans-serif; letter-spacing:0.06em; text-transform:uppercase; }}
</style>
</head>
<body>
  <h1>SWARM-X Mission Debrief — {html.escape(title)}</h1>
  <div class="meta">GENERATED {ts_str} · STEP {step_n} · POLICY {html.escape(pol_mode.upper())} · MODE {html.escape(f_mode.upper())} · STATUS {html.escape(stop_rsn.upper())}</div>
  <div class="kpis">
    <div class="kpi"><div class="k">Total Coverage</div><div class="v">{cov_pct:.1f}%</div><div class="meta">Reachable {reach_pct:.1f}% · Inacc {inac_pct:.1f}%</div></div>
    <div class="kpi"><div class="k">Peer Mesh Lift</div><div class="v">+{mesh_lift:.1f}%</div><div class="meta">{links_now} LoS links</div></div>
    <div class="kpi"><div class="k">Active Fleet</div><div class="v">{active_cnt} / {len(robots)}</div><div class="meta">{total_dist:.1f}m odometer</div></div>
    <div class="kpi"><div class="k">Survivors</div><div class="v">{rescued_cnt} / {len(survs)}</div><div class="meta">{found_cnt} located · {rescued_cnt} extracted</div></div>
  </div>
  <h2>Exploration &amp; Mesh Convergence</h2>
  {svg_chart}
  <h2>Survivor Triage &amp; Extraction Summary</h2>
  <table><thead><tr><th>ID</th><th>Status</th><th>Vitals</th><th>Found Step</th><th>Rescued Step</th><th>Coordinates</th></tr></thead><tbody>{surv_rows_html}</tbody></table>
  <h2>Per-Rover Telemetry</h2>
  <table><thead><tr><th>Rover</th><th>Class</th><th>State</th><th>Position</th><th>Distance</th><th>Local Map</th><th>Battery</th></tr></thead><tbody>{rover_rows_html}</tbody></table>
</body>
</html>
"""

        os.makedirs(EXPORTS_DIR, exist_ok=True)
        md_name = f"mission_report_step_{step_n}.md"
        html_name = f"mission_report_step_{step_n}.html"
        md_path = os.path.join(EXPORTS_DIR, md_name)
        html_path = os.path.join(EXPORTS_DIR, html_name)

        with open(md_path, "w", encoding="utf-8") as mf:
            mf.write(md_content)
        with open(html_path, "w", encoding="utf-8") as hf:
            hf.write(html_content)

        return {
            "status": "exported",
            "step": step_n,
            "markdown": md_path,
            "html": html_path,
            "markdown_url": f"/exports/{md_name}",
            "html_url": f"/exports/{html_name}",
            "markdown_content": md_content,
        }

    def export_snapshot(self) -> dict:
        with self.lock:
            os.makedirs(EXPORTS_DIR, exist_ok=True)
            base = os.path.join(EXPORTS_DIR, f"dashboard_step_{self.step_count}")
            npz_path, json_path = self.grid.export_snapshot(base)
            return {"npz": npz_path, "json": json_path}

    def ground_truth_payload(self) -> dict:
        """Unfiltered physical arena geometry exclusively for 3D USD scene construction & Map Builder."""
        with self.lock:
            anchor = _command_bay_anchor(self.arena_half_size_m, self.entrance)
            robots = self._build_robot_list_unlocked()
            return {
                "map_version": self.map_version,
                "focused_robot_id": self.focused_robot_id,
                "scenario": self.map_title,
                "rationale": self.map_rationale,
                "environment_type": self.environment_type,
                "terrain_id": self.terrain_id,
                "terrain_props": list(self.terrain_props),
                "step": self.step_count,
                "arena_half_size_m": self.arena_half_size_m,
                "half_size_m": self.world_half_size_m,
                "entrance": self.entrance.model_dump(),
                "command_bay": {"x": anchor[0], "y": anchor[1], "edge": self.entrance.edge},
                "walls": [dict(w) for w in self.interior_walls],
                "num_floors": int(self.num_floors),
                "stairs": [dict(st) for st in self.stairs],
                "floors": self._build_floors_summary_unlocked(blind=False, include_grid_b64=False),
                "floor2_walls": [dict(w) for w in self.upper_floors[2]["walls"]] if 2 in self.upper_floors else [],
                "floor2_survivors": [dict(s) for s in self.upper_floors[2]["survivors"]] if 2 in self.upper_floors else [],
                "stairwell_xy": list(self.stairwell_xy),
                "rooms": [dict(r) for r in self.rooms],
                "scorecard": dict(self.scorecard) if self.scorecard else None,
                "closed_enclosures": [dict(e) for e in self.closed_enclosure_details],
                "dynamic_xy": list(self.current_dynamic_xy),
                "survivors": [dict(s) for s in self.survivors],
                "hazards": [dict(h) for h in self.hazards],
                "rescue_paths": [dict(p) for p in self.rescue_paths],
                "rescue_phase": self.rescue_phase,
                "no_go_zones": [dict(z) for z in self.no_go_zones],
                "priority_waypoints": [dict(w) for w in self.priority_waypoints],
                "competitive_mode": self.competitive_mode,
                "comms_radius_m": self.comms.comms_radius_m,
                "comms_pairs": list(self.comms_pairs),
                "robots": robots,
            }

    def get_replay_frame(self, index: int) -> Dict[str, Any]:
        with self.lock:
            if not self.replay_frames:
                raise IndexError("No replay frames recorded yet.")
            idx = max(0, min(len(self.replay_frames) - 1, int(index)))
            return dict(self.replay_frames[idx])

    def snapshot_payload(
        self,
        include_heatmap: bool = False,
        compact: bool = False,
        lite: bool = False,
        include_replay: bool = False,
    ) -> dict:
        with self.lock:
            hist_copy = list(self.history)
            replay_count = len(self.replay_frames)
            replay_steps = [int(f["step"]) for f in self.replay_frames]
            anchor = _command_bay_anchor(self.arena_half_size_m, self.entrance)
            masked_grid, masked_sem = self.grid.get_discovered_view()
            disc_walls, disc_enclosures, disc_dyn = self._cached_discovered_geometry_unlocked(
                masked_grid, masked_sem
            )
            blind_survs, blind_hazs = self._blind_triage_entities_unlocked()
            isaac_alive = self._isaac_proc is not None and self._isaac_proc.poll() is None
            sensor_r = _ray_range_for_size(self.arena_half_size_m)
            now_t = time.time()
            active_teleop_ids = [
                int(rid) for rid, ov in self.teleop_overrides.items()
                if float(ov.get("expires_at", 0.0)) > now_t
            ]
            unified_bounds = {
                "arena_min_x": -self.arena_half_size_m,
                "arena_max_x": self.arena_half_size_m,
                "arena_min_y": -self.arena_half_size_m,
                "arena_max_y": self.arena_half_size_m,
                "world_min_x": -self.world_half_size_m,
                "world_max_x": self.world_half_size_m,
                "world_min_y": -self.world_half_size_m,
                "world_max_y": self.world_half_size_m,
                "aspect_ratio": 1.0,
            }
            unified_style = {
                "wall_color": "#38bdf8",
                "obstacle_color": "#fb923c",
                "arena_border_color": "#f59e0b",
                "portal_color": "#22c55e",
                "dynamic_color": "#fb7185",
                "rover_active_color": "#38bdf8",
                "rover_fault_color": "#f87171",
                "background_color": "#090d16",
            }
            geom_meta = {
                "map_version": self.map_version,
                "focused_robot_id": self.focused_robot_id,
                "sensor_range_m": sensor_r,
                "target_coverage_pct": self.target_coverage_pct,
                "fault_mode": self.fault_mode,
                "policy_mode": self.policy_mode,
                "heterogeneous_fleet": self.heterogeneous_fleet,
                "auto_recharge_enabled": self.auto_recharge_enabled,
                "rl_policy": self.rl_policy.metadata(),
                "rl_training": self._rl_training_in_progress,
                "bounds": unified_bounds,
                "style": unified_style,
                "walls": disc_walls,
                "rooms": self._blind_rooms_unlocked(masked_grid),
                "scorecard": dict(self.scorecard) if self.scorecard else None,
                "building_type": self.building_type,
                "damage_mode": self.damage_mode,
                "dynamic_xy": disc_dyn,
                "dynamic_discovered": disc_dyn is not None,
                "entrance": self.entrance.model_dump(),
                "closed_enclosures": disc_enclosures,
                "inaccessible_area_pct": self.inaccessible_area_pct,
                "reachable_coverage_pct": self.reachable_coverage_pct,
                "stop_reason": self.stop_reason,
                "auto_stopped": self.auto_stopped,
                "isaac_3d_running": isaac_alive,
                "isaac_quality_mode": self.isaac_quality_mode,
                "isaac_camera_mode": self.isaac_camera_mode,
                "isaac_fpv_live": bool(
                    self._isaac_fpv_jpeg is not None and (time.time() - self._isaac_fpv_ts) < 3.0
                ),
                "isaac_fpv_robot_id": int(self._isaac_fpv_robot_id),
                "isaac_fpv_mode": str(self._isaac_fpv_mode),
                "cbf_enabled": bool(self.cbf_shield.enabled),
                "cbf_interventions_total": int(self.cbf_interventions_total),
                "cbf_last_reason": self.cbf_last_reason,
                "chaos_events": list(self.chaos_events[-6:]),
                "repair_events": list(self.repair_events[-6:]),
                "timeline_events": list(self.timeline_events[-24:]),
                "current_floor": int(self.current_floor),
                "view_floor": int(self.view_floor),
                "num_floors": int(self.num_floors),
                "stairwell_xy": list(self.stairwell_xy),
                "stairs": [dict(st) for st in self.stairs if st.get("discovered")],
                "floors": self._build_floors_summary_unlocked(blind=True, include_grid_b64=not lite),
                "floor2": (
                    {
                        "walls": [
                            dict(self.upper_floors[2]["walls"][wi])
                            for wi in sorted(self.upper_floors[2]["discovered_wall_indices"])
                            if 0 <= wi < len(self.upper_floors[2]["walls"])
                        ],
                        "survivors": [
                            dict(s) for s in self.upper_floors[2]["survivors"] if s.get("discovered")
                        ],
                        "coverage_pct": self._upper_floor_coverage_pct_unlocked(2),
                        "robots_count": sum(1 for i in range(self.num_robots) if self.robot_floor[i] == 2),
                        "climbing_count": sum(
                            1 for i in range(self.num_robots)
                            if i in self.robot_stair_transit or self.robot_mission_state[i].startswith("climb_up_")
                        ),
                    }
                    if 2 in self.upper_floors
                    else {"walls": [], "survivors": [], "coverage_pct": 0.0, "robots_count": 0, "climbing_count": 0}
                ),
                "relay_hops": list(self.relay_hops),
                "auction_bids": list(self.auction_bids[:6]),
                "mean_staleness_pct": (
                    round(
                        float(
                            np.mean(
                                np.clip(
                                    (self.step_count - self.cell_last_seen[(self.cell_last_seen >= 0) & (masked_grid == FREE)] - 70) / 350.0,
                                    0.0,
                                    1.0,
                                )
                            )
                            * 100.0
                        ),
                        1,
                    )
                    if (
                        self.cell_last_seen.shape == masked_grid.shape
                        and np.any((self.cell_last_seen >= 0) & (masked_grid == FREE))
                    )
                    else 0.0
                ),
                "active_campaign_id": self.active_campaign_id,
                "edge_ai": get_edge_ai_status(),
                "last_vision_triage": self.last_vision_triage,
                "plugins": discover_plugins(),
                "showcase_active": bool(self.showcase_active),
                "disaster": self.disaster.snapshot(),
                "drones": self.drones.snapshot(),
                "crowd": self.crowd.snapshot(blind=True),
                "logistics": self.logistics.snapshot(),
                "blackbox_incidents": list(self.blackbox_incidents[-10:]),
                "action_director_on": bool(self.action_director_on),
                "priority_waypoints": [dict(w) for w in self.priority_waypoints],
                "no_go_zones": [dict(z) for z in self.no_go_zones],
                "teleop_robot_ids": active_teleop_ids,
                "commander_log": list(self.commander_log),
                "competitive_stats": self._competitive_stats_unlocked(),
                "replay_count": replay_count,
                "replay_steps": replay_steps,
                "trails": [list(t) for t in self.trails],
            }
            triage_meta = {
                "blind_mode": self.blind_mode,
                "rescue_phase": self.rescue_phase,
                "survivors_discovered": sum(1 for s in self.survivors if s.get("discovered")),
                "survivors_rescued": sum(1 for s in self.survivors if s.get("status") == "rescued"),
                "command_bay": {"x": anchor[0], "y": anchor[1], "edge": self.entrance.edge},
                "survivors": blind_survs,
                "hazards": blind_hazs,
                "rescue_paths": [dict(p) for p in self.rescue_paths],
            }
            comms_meta = {
                "comms_radius_m": self.comms.comms_radius_m,
                "comms_links": self.comms_links,
                "comms_pairs": list(self.comms_pairs),
                "shared_coverage_pct": self.shared_coverage_pct,
                "mean_rover_coverage_pct": self.mean_rover_coverage_pct,
            }

            grid_payload: Dict[str, Any] = {}
            if not lite:
                if compact:
                    g_b64, s_b64 = self._ensure_cached_b64_unlocked(masked_grid, masked_sem)
                    grid_payload["grid_b64"] = g_b64
                    grid_payload["sem_b64"] = s_b64
                    if include_heatmap:
                        grid_payload["hit_b64"] = self._ensure_cached_hits_unlocked(as_b64=True)
                        if self.cell_last_seen.shape == masked_grid.shape:
                            # Slow, realistic staleness aging: fresh for first ~70 steps, saturates around ~420 steps
                            raw_age = self.step_count - self.cell_last_seen
                            age = np.where(
                                (self.cell_last_seen >= 0) & (masked_grid == FREE) & (raw_age > 70),
                                np.clip((raw_age - 70) * 0.72, 0, 255),
                                0,
                            ).astype(np.uint8)
                            grid_payload["entropy_b64"] = base64.b64encode(age.tobytes()).decode("ascii")
                    if self.competitive_mode:
                        grid_payload["team_b64"] = base64.b64encode(
                            self.team_owner_grid.astype(np.uint8).tobytes()
                        ).decode("ascii")
                else:
                    self._ensure_cached_grids_unlocked(masked_grid, masked_sem)
                    grid_payload["grid"] = self._cached_grid_list
                    grid_payload["semantic_grid"] = self._cached_sem_list
                    if include_heatmap:
                        grid_payload["hit_counts"] = self._ensure_cached_hits_unlocked(as_b64=False)
                    if self.competitive_mode:
                        grid_payload["team_grid"] = self.team_owner_grid.tolist()

            if include_replay:
                grid_payload["replay_frames"] = list(self.replay_frames)

            if (
                self.source_mode == "isaac_sim"
                and self._external_payload is not None
                and (time.time() - self.last_external_push) < 3.0
            ):
                payload = dict(self._external_payload)
                payload["running"] = self.running
                payload["source_mode"] = "ISAAC SIM"
                payload["history"] = hist_copy
                payload.update(geom_meta)
                payload.update(comms_meta)
                payload.update(triage_meta)
                payload.update(grid_payload)
                return payload

            cov_val = round(float(self._arena_coverage_pct_unlocked()), 2)
            robots = self._build_robot_list_unlocked()
            return {
                "running": self.running,
                "source_mode": "INTERNAL",
                "scenario": self.map_title,
                "environment_type": self.environment_type,
                "terrain_id": self.terrain_id,
                "terrain_props": list(self.terrain_props),
                "step": self.step_count,
                "half_size_m": self.world_half_size_m,
                "arena_half_size_m": self.arena_half_size_m,
                "resolution_m": self.grid.config.resolution_m,
                "num_cells": self.grid.config.num_cells,
                "coverage": cov_val,
                "device": self.grid._device,
                "robots": robots,
                "history": hist_copy,
                **geom_meta,
                **comms_meta,
                **triage_meta,
                **grid_payload,
            }


runtime = SwarmRuntime(num_robots=10, half_size_m=15.0, comms_radius_m=5.5)
app = FastAPI(title="SWARM-X Telemetry Bridge")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in os.environ.get("SWARMX_CORS_ORIGINS", "*").split(",") if o.strip()],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.add_middleware(GZipMiddleware, minimum_size=1024)
app.include_router(create_studio_db_router(lambda: runtime))

os.makedirs(EXPORTS_DIR, exist_ok=True)
if os.path.isdir(DASHBOARD_DIR):
    app.mount("/static", StaticFiles(directory=DASHBOARD_DIR), name="static")
app.mount("/exports", StaticFiles(directory=EXPORTS_DIR), name="exports")


class ControlRequest(BaseModel):
    action: str
    robot_id: Optional[int] = None


def _sim_loop() -> None:
    while True:
        if runtime.running:
            runtime.step_once()
        time.sleep(0.04)


threading.Thread(target=_sim_loop, daemon=True).start()


@app.get("/")
def serve_index():
    index_path = os.path.join(DASHBOARD_DIR, "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path, headers={"Cache-Control": "no-store, no-cache, must-revalidate"})
    return JSONResponse({"status": "ok"})


@app.get("/map-builder")
def serve_map_builder():
    builder_path = os.path.join(DASHBOARD_DIR, "map_builder.html")
    if os.path.exists(builder_path):
        return FileResponse(builder_path, headers={"Cache-Control": "no-store, no-cache, must-revalidate"})
    return JSONResponse({"status": "not_found"}, status_code=404)


@app.get("/analytics")
def serve_analytics():
    analytics_path = os.path.join(DASHBOARD_DIR, "analytics.html")
    if os.path.exists(analytics_path):
        return FileResponse(analytics_path, headers={"Cache-Control": "no-store, no-cache, must-revalidate"})
    return JSONResponse({"status": "not_found"}, status_code=404)


@app.post("/api/isaac/launch")
def api_launch_isaac_3d(req: Optional[IsaacLaunchRequest] = None):
    try:
        q_mode = req.quality_mode if req else None
        res = runtime.launch_isaac_sim_3d(quality_mode=q_mode)
        return JSONResponse(res)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/isaac/settings")
def api_isaac_settings(req: IsaacSettingsRequest):
    with runtime.lock:
        if req.quality_mode in ("simple", "ultra", "physx"):
            runtime.isaac_quality_mode = req.quality_mode
        if req.camera_mode in ("orbit", "overview", "top", "chase", "director", "fpv"):
            runtime.isaac_camera_mode = req.camera_mode
        return JSONResponse({
            "status": "ok",
            "quality_mode": runtime.isaac_quality_mode,
            "camera_mode": runtime.isaac_camera_mode,
        })


@app.post("/api/isaac/fpv-frame")
async def api_push_isaac_fpv(
    request: Request,
    robot_id: int = Query(default=0),
    mode: str = Query(default="rgb"),
):
    body = await request.body()
    if not body or len(body) > 2_000_000:
        raise HTTPException(status_code=400, detail="Invalid FPV JPEG payload")
    with runtime.lock:
        runtime._isaac_fpv_jpeg = bytes(body)
        runtime._isaac_fpv_ts = time.time()
        runtime._isaac_fpv_robot_id = int(robot_id)
        runtime._isaac_fpv_mode = str(mode)
    return JSONResponse({"status": "ok", "bytes": len(body)})


@app.get("/api/isaac/fpv-frame")
def api_get_isaac_fpv():
    with runtime.lock:
        data = runtime._isaac_fpv_jpeg
        ts = runtime._isaac_fpv_ts
    if data is None or (time.time() - ts) > 5.0:
        return Response(status_code=204)
    return Response(
        content=data,
        media_type="image/jpeg",
        headers={"Cache-Control": "no-store"},
    )


@app.post("/api/isaac/cinematic-replay")
def api_launch_isaac_cinematic(req: Optional[IsaacCinematicRequest] = None):
    try:
        fn = req.filename if req else None
        rec_mp4 = req.record_mp4 if req else True
        rmode = req.render_mode if req else "pathtracing"
        cstyle = req.camera_style if req else "director_review"
        spp = req.spp if req else 32
        res = runtime.launch_isaac_cinematic_replay(
            filename=fn, record_mp4=rec_mp4, render_mode=rmode, camera_style=cstyle, spp=spp
        )
        return JSONResponse(res)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/api/isaac/cinematic-status")
def api_isaac_cinematic_status():
    prog_path = os.path.join(EXPORTS_DIR, "cinematic_progress.json")
    if not os.path.exists(prog_path):
        return JSONResponse({"status": "idle", "progress_pct": 0.0})
    try:
        with open(prog_path, "r", encoding="utf-8") as f:
            return JSONResponse(json.load(f))
    except Exception:
        return JSONResponse({"status": "idle", "progress_pct": 0.0})


@app.get("/api/isaac/status")
def api_isaac_status():
    return JSONResponse(runtime.isaac_sim_status())


@app.get("/api/map/ground-truth")
def api_map_ground_truth():
    return JSONResponse(runtime.ground_truth_payload())


@app.get("/api/map/history")
def api_map_history():
    with runtime.lock:
        return JSONResponse({"maps": list(runtime.saved_maps)})


@app.get("/api/map/flagships")
def api_map_flagships():
    return JSONResponse({"flagships": list_flagship_metadata()})


@app.get("/api/map/flagship/{flagship_id}")
def api_map_flagship_detail(
    flagship_id: str,
    half_size_m: Optional[float] = Query(default=None),
    entrance_edge: Optional[str] = Query(default=None),
    entrance_offset_m: float = Query(default=0.0),
    damage_mode: Optional[str] = Query(default=None),
    time_of_day: Optional[str] = Query(default=None),
    num_survivors: int = Query(default=3, ge=0, le=6),
    num_hazards: int = Query(default=1, ge=0, le=4),
    enable_dynamic: bool = Query(default=True),
):
    raw = build_flagship_spec(
        flagship_id=flagship_id,
        half_size_m=half_size_m,
        entrance_edge=entrance_edge,
        entrance_offset_m=entrance_offset_m,
        damage_mode=damage_mode,
        time_of_day=time_of_day,
        num_survivors=num_survivors,
        num_hazards=num_hazards,
        enable_dynamic=enable_dynamic,
    )
    eff_h = float(half_size_m) if half_size_m is not None else float(
        next((m["default_half_size_m"] for m in list_flagship_metadata() if m["id"] == flagship_id), 50.0)
    )
    eff_edge = entrance_edge or next(
        (m["default_edge"] for m in list_flagship_metadata() if m["id"] == flagship_id), "west"
    )
    # Attach real architectural Floor 2+ layouts & staircases so Flagship previews never have an empty F2
    if not raw.get("floors") or len(raw.get("floors", [])) < 2:
        try:
            b_type = "hospital" if "hospital" in flagship_id else ("warehouse" if "warehouse" in flagship_id else ("metro" if "metro" in flagship_id else "office"))
            mf = generate_multi_floor_building(
                floor1_walls=list(raw.get("walls") or []),
                half_size_m=eff_h,
                building_type=b_type,
                num_floors=2,
                damage_mode=str(damage_mode or "earthquake"),
                num_survivors_upper=2,
                seed=abs(hash(flagship_id)) % 999983,
            )
            f1_walls = list(mf.get("floor1_walls") or raw.get("walls") or [])
            raw["walls"] = f1_walls
            f1_obj = {
                "floor": 1,
                "title": str(raw.get("title", "Ground Floor")),
                "walls": f1_walls,
                "rooms": list(raw.get("rooms") or []),
                "survivors": list(raw.get("survivors") or []),
                "hazards": list(raw.get("hazards") or []),
            }
            upper_fls = list(mf.get("upper_floors") or [])
            raw["num_floors"] = 1 + len(upper_fls)
            raw["floors"] = [f1_obj] + upper_fls
            raw["stairs"] = list(mf.get("stairs") or [])
        except Exception:
            pass
    return JSONResponse({
        "status": "ok",
        "flagship_id": flagship_id,
        "half_size_m": eff_h,
        "entrance_edge": eff_edge,
        "spec": raw,
    })


@app.post("/api/analysis/entry-points")
def api_analyze_entry_points():
    try:
        return JSONResponse({"status": "ok", **runtime.analyze_entry_points()})
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/analysis/fleet-sizing")
def api_analyze_fleet_sizing():
    try:
        return JSONResponse({"status": "ok", **runtime.analyze_fleet_sizing()})
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/export/ros-map")
def api_export_ros_map():
    try:
        return JSONResponse(runtime.export_ros_map())
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/report/search-plan")
def api_report_search_plan():
    try:
        return JSONResponse(runtime.export_search_plan_report())
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/map/generate")
def api_generate_map(req: GenerateMapRequest):
    try:
        eff_seed = int(req.seed) if req.seed is not None else int(np.random.default_rng().integers(1000, 999999))
        if req.flagship_id:
            raw = build_flagship_spec(
                flagship_id=req.flagship_id,
                half_size_m=req.half_size_m,
                entrance_edge=req.entrance_edge,
                entrance_offset_m=req.entrance_offset_m,
                damage_mode=req.damage_mode,
                time_of_day=req.time_of_day,
                num_survivors=req.num_survivors,
                num_hazards=req.num_hazards,
                enable_dynamic=req.enable_dynamic,
                seed=eff_seed,
            )
        else:
            rp = edge_prompt_to_room_program(
                prompt=req.prompt,
                half_size_m=req.half_size_m,
                damage_type=req.damage_mode,
                occupancy_mode=req.time_of_day,
            )
            eff_dmg = req.damage_mode or rp.get("damage_type", "earthquake")
            eff_occ = req.time_of_day or rp.get("occupancy_mode", "day")
            raw = generate_architectural_from_prompt(
                prompt=f"{req.prompt} {rp.get('archetype', '')}",
                half_size_m=req.half_size_m,
                entrance_edge=req.entrance_edge,
                entrance_offset_m=req.entrance_offset_m,
                seed=eff_seed,
                damage_mode=eff_dmg,
                time_of_day=eff_occ,
                num_survivors=req.num_survivors,
                num_hazards=req.num_hazards,
                enable_dynamic=req.enable_dynamic,
            )
            if rp.get("room_labels") and raw.get("rooms"):
                for rm, lbl in zip(raw["rooms"], rp["room_labels"]):
                    if lbl:
                        rm["label"] = str(lbl)[:22]
            raw["rationale"] = (
                f"{raw.get('rationale', '')} · Edge AI Room-Program ({rp.get('provider', 'local')}, $0.00)"
            ).strip()
        ent = EntranceConfig(edge=req.entrance_edge, offset_m=req.entrance_offset_m)
        raw_walls = [WallSegmentSpec(**w) for w in raw.get("walls", [])]
        raw_intact = [WallSegmentSpec(**w) for w in raw.get("intact_walls", [])]
        normalized = [
            w for w in (_normalize_segment(seg, req.half_size_m, ent) for seg in raw_walls[:260]) if w is not None
        ]
        norm_intact = [
            w for w in (_normalize_segment(seg, req.half_size_m, ent) for seg in raw_intact[:260]) if w is not None
        ]
        rooms_list = raw.get("rooms", [])
        scorecard = validate_building_plan(
            normalized, rooms_list, req.half_size_m, req.entrance_edge, req.entrance_offset_m
        )
        survs_preview, hazs_preview = _build_triage_entities(
            req.half_size_m,
            ent,
            raw.get("dynamic_obstacle_xy", []) if req.enable_dynamic else [],
            custom_survivors=raw.get("custom_survivors"),
            custom_hazards=raw.get("custom_hazards"),
            interior_walls=normalized,
            num_survivors=req.num_survivors,
            num_hazards=req.num_hazards,
        )
        mf_gen = generate_multi_floor_building(
            floor1_walls=normalized,
            half_size_m=req.half_size_m,
            building_type=str(raw.get("building_type", "compound")),
            num_floors=req.num_floors,
            damage_mode=str(raw.get("damage_mode", req.damage_mode)),
            num_survivors_upper=max(1, req.num_survivors // 2),
            seed=eff_seed,
        )
        normalized = mf_gen["floor1_walls"]
        showcase_title = f"{raw['title']} ({int(req.half_size_m*2)}m · {req.num_floors}F)"
        spec_clean = GeneratedArenaSpec(
            title=showcase_title,
            rationale=raw["rationale"],
            dynamic_obstacle_xy=raw.get("dynamic_obstacle_xy", []) if req.enable_dynamic else [],
            walls=[
                WallSegmentSpec(
                    x1=w["x1"],
                    y1=w["y1"],
                    x2=w["x2"],
                    y2=w["y2"],
                    thickness=w["thickness"],
                    kind=w["kind"],
                )
                for w in normalized
            ],
            intact_walls=[
                WallSegmentSpec(
                    x1=w["x1"],
                    y1=w["y1"],
                    x2=w["x2"],
                    y2=w["y2"],
                    thickness=w["thickness"],
                    kind=w["kind"],
                )
                for w in norm_intact
            ],
            rooms=rooms_list,
            scorecard=scorecard,
            damage_mode=str(raw.get("damage_mode", req.damage_mode)),
            time_of_day=str(raw.get("time_of_day", req.time_of_day)),
            building_type=str(raw.get("building_type", "compound")),
            num_floors=int(mf_gen["num_floors"]),
            floor1_title=str(mf_gen["floor1_title"]),
            stairs=mf_gen["stairs"],
            upper_floors=mf_gen["upper_floors"],
            custom_survivors=[{"id": s["id"], "x": s["x"], "y": s["y"], "signature": s["signature"]} for s in survs_preview],
            custom_hazards=[{"id": h["id"], "x": h["x"], "y": h["y"], "base_radius_m": h["base_radius_m"]} for h in hazs_preview],
        )
        runtime.record_generated_map(req.half_size_m, ent, spec_clean)
        return JSONResponse({"status": "generated", "spec": spec_clean.model_dump()})
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


class GenerateSingleFloorRequest(BaseModel):
    floor_num: int = Field(default=1, ge=1, le=4)
    prompt: str = Field(default="Procedural architectural floor", min_length=1, max_length=1500)
    half_size_m: float = Field(default=15.0, ge=2.5, le=65.0)
    entrance_edge: str = Field(default="west")
    entrance_offset_m: float = Field(default=0.0)
    building_type: str = Field(default="hospital")
    topology: str = Field(default="auto")
    damage_mode: str = Field(default="earthquake")
    time_of_day: str = Field(default="day")
    num_survivors: int = Field(default=2, ge=0, le=6)
    seed: Optional[int] = Field(default=None)
    existing_stairs: List[Dict[str, Any]] = Field(default_factory=list)


@app.post("/api/map/generate-floor")
def api_generate_single_floor(req: GenerateSingleFloorRequest):
    """Generate ONLY one specific floor (F1, F2, F3, or F4) without overwriting other floors."""
    try:
        import random as _rnd
        eff_seed = int(req.seed) if req.seed is not None else int(np.random.default_rng().integers(1000, 999999))
        fl = int(req.floor_num)
        h = float(req.half_size_m)
        clear_r = max(2.6, min(3.6, h * 0.16))

        if fl == 1:
            ent = EntranceConfig(edge=req.entrance_edge, offset_m=req.entrance_offset_m)
            raw = generate_architectural_from_prompt(
                prompt=req.prompt,
                half_size_m=h,
                entrance_edge=req.entrance_edge,
                entrance_offset_m=req.entrance_offset_m,
                seed=eff_seed,
                damage_mode=req.damage_mode,
                time_of_day=req.time_of_day,
                num_survivors=req.num_survivors,
                num_hazards=1,
                enable_dynamic=True,
            )
            raw_walls = [WallSegmentSpec(**w) for w in raw.get("walls", [])]
            normalized = [
                w for w in (_normalize_segment(seg, h, ent) for seg in raw_walls[:260]) if w is not None
            ]
            for st in req.existing_stairs:
                if int(st.get("from_floor", 0)) == 1 and isinstance(st.get("bot_xy"), list):
                    normalized = _clear_zone_walls(normalized, float(st["bot_xy"][0]), float(st["bot_xy"][1]), clear_r)
            survs_p, hazs_p = _build_triage_entities(
                h, ent, raw.get("dynamic_obstacle_xy", []),
                custom_survivors=raw.get("custom_survivors"),
                custom_hazards=raw.get("custom_hazards"),
                interior_walls=normalized,
                num_survivors=req.num_survivors,
                num_hazards=1,
            )
            return JSONResponse({
                "status": "generated_floor",
                "floor": 1,
                "seed": eff_seed,
                "title": f"Level 1 · {raw.get('title', 'Ground Floor')}",
                "walls": normalized,
                "rooms": raw.get("rooms", []),
                "survivors": [{"id": s["id"], "x": s["x"], "y": s["y"], "signature": s["signature"]} for s in survs_p],
                "hazards": [{"id": hz["id"], "x": hz["x"], "y": hz["y"], "base_radius_m": hz["base_radius_m"]} for hz in hazs_p],
            })
        else:
            rng_fl = _rnd.Random(eff_seed + fl * 9973)
            topo = None if (not req.topology or req.topology == "auto") else req.topology
            # Also infer topology hint from prompt if user typed keywords
            p_low = (req.prompt or "").lower()
            if topo is None:
                if any(k in p_low for k in ("atrium", "ring", "mall", "courtyard")):
                    topo = "offset_ring_atrium"
                elif any(k in p_low for k in ("warehouse", "rack", "mezzanine", "factory")):
                    topo = "industrial_mezzanine"
                elif any(k in p_low for k in ("penthouse", "roof", "helipad")):
                    topo = "rooftop_penthouse"
                elif any(k in p_low for k in ("hospital", "ward", "spine", "clinic")):
                    topo = "staggered_ward_spine"
                elif any(k in p_low for k in ("lab", "wing", "gallery", "l-wing")):
                    topo = "asymmetric_l_wing"
                elif any(k in p_low for k in ("bsp", "campus", "office", "maze", "modular")):
                    topo = "bsp_modular_campus"
            uwalls, urooms = _build_distinct_upper_floor_geometry(fl, h, req.building_type, rng_fl, topo_key=topo)
            for st in req.existing_stairs:
                if int(st.get("to_floor", 0)) == fl and isinstance(st.get("top_xy"), list):
                    uwalls = _clear_zone_walls(uwalls, float(st["top_xy"][0]), float(st["top_xy"][1]), clear_r)
                if int(st.get("from_floor", 0)) == fl and isinstance(st.get("bot_xy"), list):
                    uwalls = _clear_zone_walls(uwalls, float(st["bot_xy"][0]), float(st["bot_xy"][1]), clear_r)
            # Place survivors in upper rooms clear of walls
            usurvs: List[Dict[str, Any]] = []
            room_pts = [(float(rm.get("cx", 0.0)), float(rm.get("cy", 0.0)), str(rm.get("name", f"L{fl} Suite"))) for rm in urooms if rm.get("role") != "core"]
            rng_fl.shuffle(room_pts)
            for px, py, rlbl in room_pts[: max(0, int(req.num_survivors))]:
                usurvs.append({
                    "id": f"F{fl}-SURV-{len(usurvs) + 1}",
                    "x": round(px, 2),
                    "y": round(py, 2),
                    "floor": fl,
                    "signature": f"{rlbl} Thermal",
                    "discovered": False,
                    "status": "hidden",
                    "health_pct": 85.0,
                    "triage_level": "urgent",
                })
            return JSONResponse({
                "status": "generated_floor",
                "floor": fl,
                "seed": eff_seed,
                "title": f"Level {fl} · {(topo or 'Architectural').replace('_', ' ').title()}",
                "walls": uwalls,
                "rooms": urooms,
                "survivors": usurvs,
            })
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/map/from-image")
def api_map_from_image(req: FloorplanImageRequest):
    try:
        ent = EntranceConfig(edge=req.entrance_edge, offset_m=req.entrance_offset_m)
        raw = vectorize_blueprint_image(
            image_data_url=req.image_data_url,
            half_size_m=req.half_size_m,
            entrance_edge=req.entrance_edge,
            entrance_offset_m=req.entrance_offset_m,
            title=req.title,
        )
        raw_walls = [WallSegmentSpec(**w) for w in raw.get("walls", [])]
        normalized = [
            w for w in (_normalize_segment(seg, req.half_size_m, ent) for seg in raw_walls[:220]) if w is not None
        ]
        scorecard = validate_building_plan(
            normalized, [], req.half_size_m, req.entrance_edge, req.entrance_offset_m
        )
        showcase_title = f"{raw['title']} (60m)"
        spec_clean = GeneratedArenaSpec(
            title=showcase_title,
            rationale=raw["rationale"],
            dynamic_obstacle_xy=raw.get("dynamic_obstacle_xy", []),
            walls=[WallSegmentSpec(**w) for w in normalized],
            intact_walls=[WallSegmentSpec(**w) for w in normalized],
            rooms=[],
            scorecard=scorecard,
            building_type="blueprint",
        )
        runtime.record_generated_map(req.half_size_m, ent, spec_clean)
        return JSONResponse({"status": "generated", "spec": spec_clean.model_dump()})
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


class OsmImportRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=160)
    half_size_m: float = Field(default=50.0, ge=15.0, le=65.0)
    entrance_edge: Literal["west", "east", "north", "south"] = "west"
    entrance_offset_m: float = 0.0


@app.post("/api/map/from-osm")
def api_map_from_osm(req: OsmImportRequest):
    try:
        ent = EntranceConfig(edge=req.entrance_edge, offset_m=req.entrance_offset_m)
        raw = import_osm_building(
            query=req.query,
            half_size_m=req.half_size_m,
            entrance_edge=req.entrance_edge,
            entrance_offset_m=req.entrance_offset_m,
        )
        raw_walls = [WallSegmentSpec(**w) for w in raw.get("walls", [])]
        normalized = [
            w for w in (_normalize_segment(seg, req.half_size_m, ent) for seg in raw_walls[:240]) if w is not None
        ]
        rooms_list = raw.get("rooms", [])
        scorecard = validate_building_plan(
            normalized, rooms_list, req.half_size_m, req.entrance_edge, req.entrance_offset_m
        )
        survs_preview, hazs_preview = _build_triage_entities(
            req.half_size_m, ent, raw.get("dynamic_obstacle_xy", []), interior_walls=normalized
        )
        showcase_title = f"{raw['title']} (60m)"
        spec_clean = GeneratedArenaSpec(
            title=showcase_title,
            rationale=raw["rationale"],
            dynamic_obstacle_xy=raw.get("dynamic_obstacle_xy", []),
            walls=[WallSegmentSpec(**w) for w in normalized],
            intact_walls=[WallSegmentSpec(**w) for w in normalized],
            rooms=rooms_list,
            scorecard=scorecard,
            building_type=str(raw.get("building_type", "osm_real")),
            custom_survivors=[{"id": s["id"], "x": s["x"], "y": s["y"], "signature": s["signature"]} for s in survs_preview],
            custom_hazards=[{"id": h["id"], "x": h["x"], "y": h["y"], "base_radius_m": h["base_radius_m"]} for h in hazs_preview],
        )
        runtime.record_generated_map(req.half_size_m, ent, spec_clean)
        return JSONResponse({
            "status": "generated",
            "osm_source": raw.get("osm_source", "openstreetmap"),
            "spec": spec_clean.model_dump(),
        })
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


class ExplainRoverRequest(BaseModel):
    robot_id: int = Field(default=0, ge=0, le=15)
    question: str = Field(default="", max_length=240)


class VisionTriageRequest(BaseModel):
    robot_id: Optional[int] = Field(default=None, ge=0, le=15)


class CbfToggleRequest(BaseModel):
    enabled: bool = True


@app.get("/api/ai/status")
def api_ai_status(refresh: bool = Query(default=False)):
    return JSONResponse(get_edge_ai_status(force_refresh=refresh))


class OllamaToggleRequest(BaseModel):
    enabled: bool = True


@app.post("/api/ai/ollama-toggle")
def api_ai_ollama_toggle(req: OllamaToggleRequest):
    return JSONResponse(set_ollama_enabled(req.enabled))


@app.post("/api/ai/debrief")
def api_ai_debrief():
    return JSONResponse(runtime.run_mission_debrief())


class NarrateRequest(BaseModel):
    event_label: str = Field(..., min_length=2, max_length=120)


@app.post("/api/ai/narrate")
def api_ai_narrate(req: NarrateRequest):
    with runtime.lock:
        ctx = {"step": runtime.step_count, "scenario": runtime.map_title, "floor": runtime.current_floor}
    return JSONResponse(edge_radio_narrate(req.event_label, ctx))


class LiveDisasterRequest(BaseModel):
    kind: Literal["rubble", "gas"] = "rubble"
    x: float
    y: float


@app.post("/api/tactical/disaster")
def api_tactical_disaster(req: LiveDisasterRequest):
    return JSONResponse(runtime.inject_live_disaster(req.kind, req.x, req.y))


class FloorSwitchRequest(BaseModel):
    floor: int = Field(default=0, ge=0, le=4)


class FloorDispatchRequest(BaseModel):
    count: int = Field(default=3, ge=1, le=8)


@app.post("/api/floor/switch")
def api_floor_switch(req: FloorSwitchRequest):
    return JSONResponse(runtime.switch_floor(req.floor))


@app.post("/api/floor/dispatch")
def api_floor_dispatch(req: Optional[FloorDispatchRequest] = None):
    cnt = req.count if req else 3
    return JSONResponse(runtime.dispatch_rovers_to_floor2(count=cnt))


class TournamentRequest(BaseModel):
    num_seeds: int = Field(default=4, ge=2, le=10)
    steps_per_trial: int = Field(default=100, ge=50, le=200)


@app.post("/api/benchmark/tournament")
def api_benchmark_tournament(req: Optional[TournamentRequest] = None):
    ns = req.num_seeds if req else 4
    st_n = req.steps_per_trial if req else 100
    return JSONResponse(runtime.run_multi_seed_tournament(num_seeds=ns, steps_per_trial=st_n))


@app.post("/api/ai/explain")
def api_ai_explain(req: ExplainRoverRequest):
    return JSONResponse(runtime.explain_rover(robot_id=req.robot_id, question=req.question))


@app.post("/api/ai/vision-triage")
def api_ai_vision_triage(req: Optional[VisionTriageRequest] = None):
    rid = req.robot_id if req else None
    return JSONResponse(runtime.run_vision_triage(robot_id=rid))


@app.post("/api/safety/cbf")
def api_safety_cbf(req: CbfToggleRequest):
    with runtime.lock:
        runtime.cbf_shield.enabled = bool(req.enabled)
        return JSONResponse({
            "status": "ok",
            "cbf_enabled": bool(runtime.cbf_shield.enabled),
            "cbf_interventions_total": int(runtime.cbf_interventions_total),
        })


@app.post("/api/chaos/inject")
def api_chaos_inject():
    return JSONResponse(runtime.inject_chaos())


@app.get("/api/plugins")
def api_list_plugins(reload: bool = Query(default=False)):
    return JSONResponse({"plugins": discover_plugins(force_reload=reload)})


@app.post("/api/export/dataset")
def api_export_dataset():
    gt = runtime.ground_truth_payload()
    with runtime.lock:
        fpv = runtime._isaac_fpv_jpeg if (runtime._isaac_fpv_jpeg and (time.time() - runtime._isaac_fpv_ts) < 10.0) else None
    res = export_yolo_coco_dataset(Path(EXPORTS_DIR), gt, fpv_jpeg=fpv)
    return JSONResponse(res)


@app.post("/api/showcase/start")
def api_showcase_start():
    return JSONResponse(runtime.start_showcase_demo())


@app.post("/api/export/mesh3d")
def api_export_mesh3d():
    with runtime.lock:
        masked_grid, masked_sem = runtime.grid.get_discovered_view()
        disc_walls, _, _ = runtime._cached_discovered_geometry_unlocked(masked_grid, masked_sem)
        res = export_discovered_mesh_3d(
            Path(EXPORTS_DIR),
            discovered_walls=disc_walls,
            masked_grid=masked_grid,
            world_half_size_m=runtime.world_half_size_m,
            resolution_m=runtime.grid.config.resolution_m,
            step=runtime.step_count,
        )
    return JSONResponse(res)


@app.get("/api/campaign")
def api_get_campaign():
    return JSONResponse(load_campaign_progress(Path(EXPORTS_DIR)))


@app.post("/api/campaign/start/{mission_id}")
def api_start_campaign(mission_id: str):
    m = next((x for x in CAMPAIGN_MISSIONS if x["id"] == mission_id), None)
    if m is None:
        raise HTTPException(status_code=404, detail="Mission not found")
    raw = build_flagship_spec(
        flagship_id=m["flagship_id"],
        half_size_m=float(m["half_size_m"]),
        entrance_edge=m["entrance_edge"],
        entrance_offset_m=0.0,
        damage_mode=m["damage_mode"],
        time_of_day=m["time_of_day"],
        num_survivors=int(m["num_survivors"]),
        num_hazards=int(m["num_hazards"]),
        enable_dynamic=True,
    )
    ent = EntranceConfig(edge=m["entrance_edge"], offset_m=0.0, door_width_m=3.6)
    spec_clean = GeneratedArenaSpec(
        title=m["title"],
        rationale=m["briefing"],
        dynamic_obstacle_xy=raw.get("dynamic_obstacle_xy", []),
        walls=[WallSegmentSpec(**w) for w in raw.get("walls", [])],
        intact_walls=[WallSegmentSpec(**w) for w in raw.get("intact_walls", [])],
        rooms=raw.get("rooms", []),
        scorecard=raw.get("scorecard"),
        damage_mode=m["damage_mode"],
        time_of_day=m["time_of_day"],
        building_type=raw.get("building_type", "hospital"),
        custom_survivors=raw.get("custom_survivors"),
        custom_hazards=raw.get("custom_hazards"),
    )
    runtime.apply_map_and_entrance(
        ApplyMapRequest(
            half_size_m=float(m["half_size_m"]),
            entrance=ent,
            spec=spec_clean,
            target_coverage_pct=float(m["target_cov_pct"]),
            fault_mode=m["fault_mode"],
            num_robots=int(m["num_robots"]),
            num_survivors=int(m["num_survivors"]),
            num_hazards=int(m["num_hazards"]),
            enable_dynamic=True,
        )
    )
    with runtime.lock:
        runtime.active_campaign_id = mission_id
        runtime.cbf_shield.enabled = True
        runtime.running = True
    return JSONResponse({"status": "started", "mission": m})


@app.post("/api/campaign/score")
def api_score_campaign():
    with runtime.lock:
        mid = runtime.active_campaign_id or CAMPAIGN_MISSIONS[0]["id"]
        steps = int(runtime.step_count)
        cov = float(runtime.reachable_coverage_pct or runtime._arena_coverage_pct_unlocked())
        resc = sum(1 for s in runtime.survivors if s.get("status") == "rescued")
        tot = len(runtime.survivors)
        cbf = int(runtime.cbf_interventions_total)
    res = record_campaign_score(Path(EXPORTS_DIR), mid, steps, cov, resc, tot, cbf)
    return JSONResponse(res)


@app.post("/api/map/apply")
def api_apply_map(req: ApplyMapRequest):
    try:
        applied = runtime.apply_map_and_entrance(req)
        return JSONResponse({"status": "applied", "map": applied})
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/api/state")
def get_state(
    heatmap: int = Query(default=0),
    include_heatmap: int = Query(default=0),
    compact: int = Query(default=0),
    lite: int = Query(default=0),
    include_replay: int = Query(default=0),
):
    want_hm = (heatmap == 1) or (include_heatmap == 1)
    return JSONResponse(
        runtime.snapshot_payload(
            include_heatmap=want_hm,
            compact=(compact == 1),
            lite=(lite == 1),
            include_replay=(include_replay == 1),
        )
    )


@app.get("/api/replay/frame/{frame_idx}")
def api_get_replay_frame(frame_idx: int):
    try:
        return JSONResponse(runtime.get_replay_frame(frame_idx))
    except IndexError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.post("/api/commander")
def api_commander(req: CommanderRequest):
    try:
        result = runtime.execute_nl_command(req.message)
        return JSONResponse({"status": "ok", "result": result})
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/policy")
def api_set_policy(req: PolicyConfigRequest):
    res = runtime.set_policy_config(
        policy_mode=req.policy_mode,
        heterogeneous_fleet=req.heterogeneous_fleet,
    )
    return JSONResponse({"status": "ok", **res})


@app.post("/api/rl/train")
def api_rl_train(req: Optional[RLTrainRequest] = None):
    ep = req.episodes if req is not None else 6
    st = req.steps_per_episode if req is not None else 75
    try:
        res = runtime.train_rl_policy(episodes=ep, steps_per_episode=st)
        return JSONResponse(res)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/teleop")
def api_teleop(req: TeleopRequest):
    return JSONResponse(runtime.set_teleop(req))


@app.post("/api/tactical/waypoint")
def api_add_waypoint(req: WaypointRequest):
    wp = runtime.add_priority_waypoint(req.x, req.y, label=req.label)
    return JSONResponse({"status": "ok", "waypoint": wp})


@app.post("/api/tactical/nogo")
def api_add_nogo(req: NoGoZoneRequest):
    ng = runtime.add_no_go_zone(req.x, req.y, radius_m=req.radius_m, label=req.label)
    return JSONResponse({"status": "ok", "no_go_zone": ng})


@app.post("/api/tactical/clear")
def api_clear_tactical(req: Optional[ClearTacticalRequest] = None):
    kind = req.kind if req is not None else "all"
    return JSONResponse(runtime.clear_tactical_marks(kind=kind))


@app.post("/api/competitive/configure")
def api_competitive_configure(req: CompetitiveConfigRequest):
    stats = runtime.configure_competitive(
        enabled=req.enabled,
        alpha_policy=req.alpha_policy,
        beta_policy=req.beta_policy,
        reset_run=req.reset_run,
    )
    return JSONResponse({"status": "ok", "competitive_stats": stats})


@app.post("/api/replay/export")
def api_replay_export():
    try:
        return JSONResponse(runtime.export_mission_recording())
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/api/replay/list")
def api_replay_list():
    return JSONResponse({"recordings": runtime.list_recordings()})


@app.post("/api/replay/load")
def api_replay_load(req: ReplayLoadRequest):
    try:
        data = runtime.load_recording(req.filename)
        return JSONResponse({"status": "ok", "recording": data})
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/replay/export-video")
def api_replay_export_video(req: Optional[ReplayVideoRequest] = None):
    try:
        fn = req.filename if req else None
        fps = req.fps if req else 12
        return JSONResponse(runtime.export_replay_video(filename=fn, fps=fps))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/api/benchmark")
def get_benchmark():
    bench_path = os.path.join(EXPORTS_DIR, "fault_tolerance_benchmark.json")
    if not os.path.exists(bench_path):
        return JSONResponse({"status": "not_found", "results": []}, status_code=404)
    with open(bench_path, "r", encoding="utf-8") as f:
        return JSONResponse({"status": "ok", "results": json.load(f)})


@app.post("/api/benchmark/run")
def run_benchmark(req: Optional[BenchmarkRunRequest] = None):
    steps = req.steps_per_trial if req is not None else 220
    results = runtime.run_benchmark_suite(steps_per_trial=steps)
    return JSONResponse({
        "status": "ok",
        "results": results,
        "path": os.path.join(EXPORTS_DIR, "fault_tolerance_benchmark.json"),
    })


@app.post("/api/report/export")
def api_export_report():
    try:
        report_info = runtime.export_mission_report()
        return JSONResponse(report_info)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/telemetry")
def ingest_telemetry(payload: Dict[str, Any]):
    return JSONResponse(runtime.ingest_external_telemetry(payload))


@app.post("/api/control")
def control(req: ControlRequest):
    act = req.action.lower()
    if act == "start":
        runtime.set_running(True)
    elif act == "pause":
        runtime.set_running(False)
    elif act == "reset":
        runtime.reset()
    elif act == "step":
        runtime.set_running(False)
        runtime.step_once()
    elif act == "toggle_robot" and req.robot_id is not None:
        runtime.toggle_robot(req.robot_id)
    elif act == "fault_all":
        runtime.set_all_robots(False)
    elif act == "recover_all":
        runtime.set_all_robots(True)
    elif act == "focus_robot":
        runtime.set_focused_robot(req.robot_id)
    elif act == "toggle_auto_recharge":
        with runtime.lock:
            runtime.auto_recharge_enabled = not runtime.auto_recharge_enabled
    elif act == "send_to_charge" and req.robot_id is not None:
        with runtime.lock:
            rid = int(req.robot_id)
            if 0 <= rid < runtime.num_robots and runtime.active_mask[rid]:
                runtime.roles[rid] = "charging"
                runtime.robot_mission_state[rid] = "rtb_charge"
                runtime.battery_pct[rid] = min(float(runtime.battery_pct[rid]), 22.0)
                runtime.planner.release_robot_target(rid)
                runtime._nav_path_cache.pop(rid, None)
    elif act == "export":
        paths = runtime.export_snapshot()
        return JSONResponse({"status": "exported", **paths})
    return JSONResponse(runtime.snapshot_payload(compact=True))


@app.get("/api/health")
def api_health():
    with runtime.lock:
        isaac_alive = runtime._isaac_proc is not None and runtime._isaac_proc.poll() is None
        return JSONResponse({
            "status": "ok",
            "uptime_s": round(time.time() - runtime.started_at, 1),
            "running": runtime.running,
            "step": runtime.step_count,
            "map_version": runtime.map_version,
            "scenario": runtime.map_title,
            "policy_mode": runtime.policy_mode,
            "device": str(runtime.grid._device),
            "active_robots": int(np.sum(runtime.active_mask)),
            "total_robots": runtime.num_robots,
            "isaac_3d_running": isaac_alive,
            "replay_frames_buffered": len(runtime.replay_frames),
        })


@app.websocket("/ws/state")
async def ws_state_stream(websocket: WebSocket, heatmap: int = 0):
    """Real-time WebSocket telemetry stream (~15 Hz) with automatic delta-skipping."""
    await websocket.accept()
    last_sig = None
    last_send = 0.0
    try:
        while True:
            sig = (
                runtime.step_count,
                runtime.running,
                runtime.map_version,
                runtime.focused_robot_id,
                runtime.auto_recharge_enabled,
                runtime.policy_mode,
            )
            now = time.time()
            if sig != last_sig or (now - last_send) >= 0.45:
                payload = runtime.snapshot_payload(include_heatmap=bool(heatmap), compact=True)
                await websocket.send_json(payload)
                last_sig = sig
                last_send = now
            await asyncio.sleep(0.065)
    except WebSocketDisconnect:
        return
    except Exception:
        return
