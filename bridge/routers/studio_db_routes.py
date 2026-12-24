"""
SWARM-X Modular Persistence & Diagnostics Router (bridge/routers/studio_db_routes.py).
Provides SQLite mission history, custom multi-floor building preset save/load,
persistent benchmark history, and kernel/hardware status endpoints.
"""

from __future__ import annotations

import json
import os
import time
from typing import Any, Callable, Dict, Optional

import numpy as np
from fastapi import APIRouter, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field

from bridge.db import swarmx_db
from ai.local_llm import edge_after_action_review, edge_vision_triage
from ai.vision_detector import CLASS_NAMES, detect_jpeg_bytes
from ai.blackbox_and_vision import (
    investigate_blackbox_incident,
    analyze_real_photo_triage,
    generate_domain_randomized_batch,
)
from mapping.fast_kernels import get_kernel_status
from mapping.terrain_gen import TERRAIN_CATALOG, generate_outdoor_terrain

try:
    import cv2  # type: ignore
except Exception:
    cv2 = None


class SaveBuildingRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=120)
    spec: Dict[str, Any]
    half_size_m: float = Field(default=15.0, ge=2.5, le=65.0)
    entrance: Dict[str, Any] = Field(default_factory=dict)


class VisionDetectRequest(BaseModel):
    robot_id: int = Field(default=0, ge=0, le=64)
    escalate_vlm: bool = Field(default=False)


class DatasetCaptureRequest(BaseModel):
    robot_id: int = Field(default=0, ge=0, le=64)
    tag: str = Field(default="mission_capture", max_length=64)


class DisasterModeRequest(BaseModel):
    mode: str = Field(..., min_length=2, max_length=64)


class DisasterEventRequest(BaseModel):
    event: str = Field(..., min_length=2, max_length=32)
    x: Optional[float] = None
    y: Optional[float] = None
    floor: int = Field(default=1, ge=1, le=4)


class ToggleFlagRequest(BaseModel):
    enabled: Optional[bool] = None


class DroneCountRequest(BaseModel):
    count: int = Field(..., ge=0, le=6)


class WhiteboardSketchRequest(BaseModel):
    kind: str = Field(default="arrow")  # arrow | containment
    points: list = Field(default_factory=list)
    floor: int = Field(default=1, ge=1, le=4)


class CoopActionRequest(BaseModel):
    robot_id: int = Field(default=0, ge=0, le=64)
    action: str = Field(default="tag_survivor")  # tag_survivor | spray_foam | call_medic


class PhotoTriageRequest(BaseModel):
    image_data_url: str = Field(..., min_length=20, max_length=5_000_000)
    filename: str = Field(default="disaster_photo.jpg", max_length=120)


class CityMapRequest(BaseModel):
    city_id: str = Field(default="downtown_metropolis")
    half_size_m: float = Field(default=2500.0, ge=250.0, le=2500.0)
    seed: Optional[int] = Field(default=None)
    num_survivors: int = Field(default=6, ge=2, le=6)
    num_hazards: int = Field(default=4, ge=1, le=4)


class BatchDatasetRequest(BaseModel):
    count: int = Field(default=24, ge=4, le=200)


class TerrainGenerateRequest(BaseModel):
    terrain_id: str = Field(default="earthquake_village")
    half_size_m: Optional[float] = Field(default=None, ge=18.0, le=65.0)
    entrance_edge: str = Field(default="west")
    num_survivors: int = Field(default=4, ge=0, le=6)
    num_hazards: int = Field(default=2, ge=0, le=4)
    seed: Optional[int] = None


def _synthesize_tactical_fpv_jpeg(snap: Dict[str, Any], robot_id: int) -> Optional[bytes]:
    """Render a clean 640x360 synthetic rover-POV frame when Isaac Sim RTX stream is idle."""
    if cv2 is None:
        return None
    w, h = 640, 360
    img = np.full((h, w, 3), (18, 14, 11), dtype=np.uint8)
    # Horizon / corridor floor
    img[int(h * 0.45):, :] = (28, 24, 20)
    robots = snap.get("robots") or []
    bot = robots[robot_id] if 0 <= robot_id < len(robots) else (robots[0] if robots else None)
    if bot is not None:
        bx, by = float(bot.get("x", 0.0)), float(bot.get("y", 0.0))
        byaw = float(bot.get("yaw", 0.0))
        bfl = int(bot.get("floor", 1))
        # Draw discovered survivors in FOV as bright emerald beacons
        for sv in (snap.get("survivors") or []):
            if not sv.get("discovered") or int(sv.get("floor", 1)) != bfl:
                continue
            dx, dy = float(sv["x"]) - bx, float(sv["y"]) - by
            dist = max(0.4, float(np.hypot(dx, dy)))
            if dist > 14.0:
                continue
            ang = float(np.arctan2(dy, dx)) - byaw
            ang = (ang + np.pi) % (2.0 * np.pi) - np.pi
            if abs(ang) > 1.15:
                continue
            cx = int(w * (0.5 - ang / 2.2))
            sz = int(max(16, min(95, 165.0 / dist)))
            cy = int(h * 0.56)
            cv2.rectangle(img, (cx - sz // 2, cy - sz), (cx + sz // 2, cy + sz // 4), (90, 235, 65), -1)
        # Draw discovered hazards/fire in FOV as bright orange/amber plumes
        for hz in (snap.get("hazards") or []):
            if not hz.get("discovered") or int(hz.get("floor", 1)) != bfl:
                continue
            dx, dy = float(hz["x"]) - bx, float(hz["y"]) - by
            dist = max(0.5, float(np.hypot(dx, dy)))
            if dist > 16.0:
                continue
            ang = float(np.arctan2(dy, dx)) - byaw
            ang = (ang + np.pi) % (2.0 * np.pi) - np.pi
            if abs(ang) > 1.25:
                continue
            cx = int(w * (0.5 - ang / 2.2))
            rad = int(max(18, min(90, 140.0 * float(hz.get("radius_m", 1.5)) / dist)))
            cy = int(h * 0.55)
            cv2.circle(img, (cx, cy), rad, (20, 145, 250), -1)
    ok, enc = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    return bytes(enc.tobytes()) if ok else None


def create_studio_db_router(get_runtime_fn: Callable[[], Any]) -> APIRouter:
    router = APIRouter(tags=["persistence_and_system"])

    @router.get("/api/db/missions")
    def api_db_list_missions(limit: int = 25):
        return JSONResponse({"missions": swarmx_db.list_mission_runs(limit=limit)})

    @router.delete("/api/db/missions/{run_id}")
    def api_db_delete_mission(run_id: int):
        ok = swarmx_db.delete_mission_run(run_id)
        return JSONResponse({"status": "deleted" if ok else "not_found", "id": run_id})

    @router.post("/api/db/missions/save")
    def api_db_save_current_mission():
        rt = get_runtime_fn()
        snap = rt.snapshot_payload(compact=True, lite=True)
        mid = swarmx_db.save_mission_run({
            "scenario": snap.get("scenario", "SWARM-X Arena"),
            "policy_mode": snap.get("policy_mode", "voronoi_astar"),
            "fault_mode": snap.get("fault_mode", "baseline"),
            "num_floors": snap.get("num_floors", 2),
            "num_robots": len(snap.get("robots", [])),
            "steps": snap.get("step", 0),
            "coverage_pct": snap.get("coverage", 0.0),
            "reachable_cov_pct": snap.get("reachable_coverage_pct", 0.0),
            "survivors_found": snap.get("survivors_discovered", 0),
            "survivors_rescued": snap.get("survivors_rescued", 0),
            "cbf_interventions": snap.get("cbf_interventions_total", 0),
            "stop_reason": snap.get("stop_reason", ""),
            "history": snap.get("history", []),
        })
        return JSONResponse({"status": "saved", "id": mid, "counts": swarmx_db.summary_counts()})

    @router.get("/api/db/buildings")
    def api_db_list_buildings(limit: int = 30):
        return JSONResponse({"buildings": swarmx_db.list_building_presets(limit=limit)})

    @router.get("/api/db/buildings/{preset_id}")
    def api_db_get_building(preset_id: int):
        item = swarmx_db.get_building_preset(preset_id)
        if item is None:
            raise HTTPException(status_code=404, detail="Building preset not found")
        return JSONResponse(item)

    @router.post("/api/db/buildings/save")
    def api_db_save_building(req: SaveBuildingRequest):
        bid = swarmx_db.save_building_preset(
            name=req.name,
            spec=req.spec,
            half_size_m=req.half_size_m,
            entrance=req.entrance,
        )
        return JSONResponse({"status": "saved", "id": bid, "name": req.name})

    @router.delete("/api/db/buildings/{preset_id}")
    def api_db_delete_building(preset_id: int):
        ok = swarmx_db.delete_building_preset(preset_id)
        return JSONResponse({"status": "deleted" if ok else "not_found", "id": preset_id})

    @router.get("/api/db/benchmarks")
    def api_db_list_benchmarks(limit: int = 12):
        return JSONResponse({"benchmarks": swarmx_db.list_benchmark_runs(limit=limit)})

    @router.get("/api/system/kernels")
    def api_system_kernels():
        rt = get_runtime_fn()
        return JSONResponse({
            "kernel": get_kernel_status(),
            "database": swarmx_db.summary_counts(),
            "step": int(getattr(rt, "step_count", 0)),
            "num_floors": int(getattr(rt, "num_floors", 2)),
            "last_step_ms": round(float(getattr(rt, "_last_step_ms", 0.0)), 2),
        })

    @router.post("/api/ai/review")
    def api_ai_after_action_review():
        rt = get_runtime_fn()
        snap = rt.snapshot_payload(compact=True, lite=True)
        f2_cov = float((snap.get("floor2") or {}).get("coverage_pct", 0.0))
        res = edge_after_action_review({
            "scenario": snap.get("scenario"),
            "step": snap.get("step", 0),
            "num_floors": snap.get("num_floors", 2),
            "reachable_coverage_pct": snap.get("reachable_coverage_pct", 0.0),
            "f2_coverage_pct": f2_cov,
            "policy_mode": snap.get("policy_mode"),
            "fault_mode": snap.get("fault_mode"),
            "survivors_found": snap.get("survivors_discovered", 0),
            "survivors_rescued": snap.get("survivors_rescued", 0),
            "cbf_interventions": snap.get("cbf_interventions_total", 0),
            "timeline_events": snap.get("timeline_events", []),
        })
        return JSONResponse(res)

    @router.post("/api/vision/detect")
    def api_vision_detect(req: VisionDetectRequest):
        rt = get_runtime_fn()
        snap = rt.snapshot_payload(compact=True, lite=True)
        with rt.lock:
            live_jpeg = rt._isaac_fpv_jpeg if (rt._isaac_fpv_jpeg and (time.time() - rt._isaac_fpv_ts) < 8.0) else None
        source = "isaac_rtx_fpv" if live_jpeg else "synthetic_tactical_fpv"
        jpeg = live_jpeg if live_jpeg is not None else _synthesize_tactical_fpv_jpeg(snap, req.robot_id)
        if not jpeg:
            raise HTTPException(status_code=503, detail="No FPV camera frame available")
        det = detect_jpeg_bytes(jpeg)
        det["source"] = source
        det["robot_id"] = int(req.robot_id)
        if req.escalate_vlm and (det["counts"].get("survivor_beacon", 0) > 0 or det["counts"].get("fire_hazard", 0) > 0):
            det["vlm_triage"] = edge_vision_triage(image_bytes=jpeg, state_snapshot=snap, robot_id=req.robot_id)
        return JSONResponse(det)

    @router.post("/api/dataset/capture")
    def api_dataset_capture(req: DatasetCaptureRequest):
        rt = get_runtime_fn()
        snap = rt.snapshot_payload(compact=True, lite=True)
        with rt.lock:
            live_jpeg = rt._isaac_fpv_jpeg if (rt._isaac_fpv_jpeg and (time.time() - rt._isaac_fpv_ts) < 8.0) else None
        source = "isaac_rtx_fpv" if live_jpeg else "synthetic_tactical_fpv"
        jpeg = live_jpeg if live_jpeg is not None else _synthesize_tactical_fpv_jpeg(snap, req.robot_id)
        if not jpeg:
            raise HTTPException(status_code=503, detail="No FPV frame available to capture")
        det = detect_jpeg_bytes(jpeg)
        out_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "exports", "synthetic_dataset")
        os.makedirs(out_dir, exist_ok=True)
        classes_path = os.path.join(out_dir, "classes.txt")
        if not os.path.exists(classes_path):
            with open(classes_path, "w", encoding="utf-8") as cf:
                cf.write("\n".join(CLASS_NAMES[k] for k in sorted(CLASS_NAMES.keys())) + "\n")
        ts = int(time.time() * 1000)
        stem = f"frame_{ts}_r{req.robot_id}_s{int(snap.get('step', 0))}"
        img_path = os.path.join(out_dir, f"{stem}.jpg")
        lbl_path = os.path.join(out_dir, f"{stem}.txt")
        meta_path = os.path.join(out_dir, f"{stem}.json")
        with open(img_path, "wb") as f:
            f.write(jpeg)
        with open(lbl_path, "w", encoding="utf-8") as f:
            f.write("\n".join(det.get("yolo_lines", [])) + ("\n" if det.get("yolo_lines") else ""))
        meta = {
            "stem": stem,
            "tag": req.tag,
            "source": source,
            "robot_id": int(req.robot_id),
            "step": int(snap.get("step", 0)),
            "scenario": snap.get("scenario"),
            "detections": det.get("detections", []),
            "counts": det.get("counts", {}),
        }
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
        return JSONResponse({
            "status": "captured",
            "source": source,
            "image_file": f"/exports/synthetic_dataset/{stem}.jpg",
            "label_file": f"/exports/synthetic_dataset/{stem}.txt",
            "meta_file": f"/exports/synthetic_dataset/{stem}.json",
            "detections_count": len(det.get("detections", [])),
            "counts": det.get("counts", {}),
        })

    @router.get("/api/dataset/list")
    def api_dataset_list():
        out_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "exports", "synthetic_dataset")
        if not os.path.isdir(out_dir):
            return JSONResponse({"count": 0, "frames": []})
        imgs = sorted([f for f in os.listdir(out_dir) if f.endswith(".jpg")], reverse=True)[:40]
        return JSONResponse({"count": len(imgs), "frames": imgs})

    @router.post("/api/demo/launch")
    def api_demo_launch():
        """1-Click Flagship Demo Showcase: 3-Floor Tactical Rescue + Heterogeneous Fleet + Fire."""
        rt = get_runtime_fn()
        from mapping.architectural_gen import generate_architectural_from_prompt, generate_multi_floor_building
        f1_spec = generate_architectural_from_prompt(
            prompt="3-floor emergency hospital & command rescue complex with fire hazard",
            half_size_m=15.0,
            entrance_edge="west",
            entrance_offset_m=0.0,
            num_survivors=3,
            num_hazards=2,
        )
        mf = generate_multi_floor_building(
            floor1_walls=list(f1_spec.get("walls") or []),
            half_size_m=15.0,
            building_type="hospital",
            num_floors=3,
            damage_mode="earthquake",
            num_survivors_upper=2,
            seed=42077,
        )
        f1_walls = list(mf.get("floor1_walls") or f1_spec.get("walls") or [])
        f1_spec["walls"] = f1_walls
        f1_spec["num_floors"] = 3
        f1_spec["stairs"] = list(mf.get("stairs") or [])
        f1_spec["upper_floors"] = list(mf.get("upper_floors") or [])
        f1_spec["floors"] = [
            {
                "floor": 1,
                "title": str(f1_spec.get("title", "Ground Floor")),
                "walls": f1_walls,
                "rooms": list(f1_spec.get("rooms") or []),
                "survivors": list(f1_spec.get("survivors") or []),
                "hazards": list(f1_spec.get("hazards") or []),
            }
        ] + list(mf.get("upper_floors") or [])
        from bridge.server import ApplyMapRequest
        req_obj = ApplyMapRequest(
            spec=f1_spec,
            half_size_m=15.0,
            entrance=rt.entrance,
            target_coverage_pct=96.0,
            fault_mode="baseline",
            fault_robot_ids=[],
            num_robots=10,
            heterogeneous_fleet=True,
        )
        rt.apply_map_and_entrance(req_obj)
        with rt.lock:
            rt.heterogeneous_fleet = True
            rt.running = True
            rt.view_floor = 0
        return JSONResponse({
            "status": "ok",
            "title": f1_spec.get("title", "3-Floor Rescue Showcase"),
            "num_floors": 3,
            "heterogeneous_fleet": True,
        })

    @router.post("/api/disaster/mode")
    def api_disaster_mode(req: DisasterModeRequest):
        rt = get_runtime_fn()
        with rt.lock:
            info = rt.disaster.set_mode(req.mode, rt.arena_half_size_m, rt.num_floors)
            rt._record_timeline_event_unlocked("disaster_mode", f"Mode switched: {info['label']}")
        return JSONResponse({"status": "ok", "mode": info})

    @router.post("/api/disaster/event")
    def api_disaster_event(req: DisasterEventRequest):
        rt = get_runtime_fn()
        ev = req.event.strip().lower()
        with rt.lock:
            if ev == "aftershock":
                af = rt.disaster.trigger_aftershock(rt.arena_half_size_m)
                rt.interior_walls.append(af["rubble_segment"])
                rt._pack_wall_arrays_unlocked()
                rt._record_timeline_event_unlocked("aftershock", af["ticker"])
                return JSONResponse({"status": "ok", "event": "aftershock", "ticker": af["ticker"]})
            elif ev == "blackout":
                res = rt.disaster.trigger_blackout()
                rt._record_timeline_event_unlocked("blackout", res["ticker"])
                return JSONResponse({"status": "ok", "event": "blackout", **res})
            elif ev == "jamming":
                jx = float(req.x) if req.x is not None else 0.0
                jy = float(req.y) if req.y is not None else 0.0
                jz = rt.disaster.trigger_jamming_zone(jx, jy, radius_m=4.5, floor=req.floor)
                rt._record_timeline_event_unlocked("jamming", rt.disaster.director_ticker)
                return JSONResponse({"status": "ok", "event": "jamming", "zone": jz, "ticker": rt.disaster.director_ticker})
            elif ev == "toggle_auto":
                rt.disaster.director_auto = not rt.disaster.director_auto
                rt.disaster.director_ticker = (
                    "AI DISASTER DIRECTOR: ARMED — autonomous aftershocks, blackouts & jamming active!"
                    if rt.disaster.director_auto
                    else "AI DISASTER DIRECTOR: STANDBY."
                )
                return JSONResponse({"status": "ok", "director_auto": rt.disaster.director_auto, "ticker": rt.disaster.director_ticker})
        raise HTTPException(status_code=400, detail="Unknown disaster event")

    @router.post("/api/drones/toggle")
    def api_drones_toggle(req: ToggleFlagRequest):
        rt = get_runtime_fn()
        with rt.lock:
            rt.drones.enabled = (not rt.drones.enabled) if req.enabled is None else bool(req.enabled)
            if rt.drones.enabled and rt.drones.count == 0:
                from bridge.server import _command_bay_anchor
                rt.drones.set_count(2, _command_bay_anchor(rt.arena_half_size_m, rt.entrance), rt.num_floors)
            rt.disaster.director_ticker = (
                f"MICRO-DRONE SQUADRON: {rt.drones.count} UAV(s) deployed for blind aerial thermal recon!"
                if rt.drones.enabled
                else "MICRO-DRONE SQUADRON: Recalled to Command Bay."
            )
            return JSONResponse({"status": "ok", "enabled": rt.drones.enabled, "count": rt.drones.count})

    @router.post("/api/drones/count")
    def api_drones_count(req: DroneCountRequest):
        rt = get_runtime_fn()
        from bridge.server import _command_bay_anchor
        with rt.lock:
            anchor = _command_bay_anchor(rt.arena_half_size_m, rt.entrance)
            n = rt.drones.set_count(req.count, anchor, rt.num_floors)
            rt.disaster.director_ticker = (
                f"MICRO-DRONE SQUADRON: Set to {n} autonomous UAV(s) at Command Bay."
                if n > 0
                else "MICRO-DRONE SQUADRON: 0 UAVs (Ground Rovers Only)."
            )
            return JSONResponse({"status": "ok", "count": n, "enabled": rt.drones.enabled})

    @router.post("/api/director/toggle")
    def api_director_toggle(req: ToggleFlagRequest):
        rt = get_runtime_fn()
        with rt.lock:
            rt.action_director_on = (not rt.action_director_on) if req.enabled is None else bool(req.enabled)
            return JSONResponse({"status": "ok", "action_director_on": rt.action_director_on})

    @router.post("/api/whiteboard/sketch")
    def api_whiteboard_sketch(req: WhiteboardSketchRequest):
        rt = get_runtime_fn()
        pts = [[round(float(p[0]), 2), round(float(p[1]), 2)] for p in (req.points or []) if isinstance(p, (list, tuple)) and len(p) >= 2]
        if len(pts) < 2:
            raise HTTPException(status_code=400, detail="Need at least 2 sketch points")
        with rt.lock:
            if req.kind == "containment":
                xs = [p[0] for p in pts]
                ys = [p[1] for p in pts]
                cx = round(sum(xs) / len(xs), 2)
                cy = round(sum(ys) / len(ys), 2)
                rad = round(max(1.8, min(6.0, max(float(np.hypot(p[0] - cx, p[1] - cy)) for p in pts))), 2)
                rt.no_go_zones.append({"x": cx, "y": cy, "radius_m": rad, "label": "CONTAIN"})
                rt.disaster.director_ticker = f"WHITEBOARD CONTAINMENT: Red perimeter set at ({cx:.1f}, {cy:.1f}) r={rad:.1f}m"
                return JSONResponse({"status": "ok", "kind": "containment", "center": [cx, cy], "radius_m": rad})
            else:
                tip = pts[-1]
                rt.disaster.whiteboard_arrows.append({"points": pts[:24], "floor": req.floor, "kind": "arrow"})
                if len(rt.disaster.whiteboard_arrows) > 6:
                    rt.disaster.whiteboard_arrows.pop(0)
                # Assign 3 nearest active rovers to sweep along the drawn arrow tip
                cands = []
                for i in range(rt.num_robots):
                    if rt.active_mask[i]:
                        d = float(np.hypot(float(rt.poses[i, 0]) - tip[0], float(rt.poses[i, 1]) - tip[1]))
                        cands.append((d, i))
                cands.sort()
                assigned = [rid for _, rid in cands[:3]]
                for rid in assigned:
                    rt.sector_biases[rid] = (float(tip[0]), float(tip[1]))
                    rt.planner.release_robot_target(rid)
                rt.priority_waypoints.append({"x": tip[0], "y": tip[1], "label": "SWEEP"})
                rt.disaster.director_ticker = f"WHITEBOARD ORDER: Rovers {', '.join('R'+str(r) for r in assigned)} sweeping arrow to ({tip[0]:.1f}, {tip[1]:.1f})"
                return JSONResponse({"status": "ok", "kind": "arrow", "assigned": assigned, "tip": tip})

    @router.post("/api/coop/action")
    def api_coop_action(req: CoopActionRequest):
        rt = get_runtime_fn()
        with rt.lock:
            rid = max(0, min(rt.num_robots - 1, int(req.robot_id)))
            rx, ry = float(rt.poses[rid, 0]), float(rt.poses[rid, 1])
            rfl = int(rt.robot_floor[rid])
            if req.action == "spray_foam":
                if rt.foam_pct[rid] <= 2.0:
                    return JSONResponse({"status": "empty", "msg": f"R{rid} foam tank empty!"})
                rt.foam_pct[rid] = max(0.0, float(rt.foam_pct[rid]) - 10.0)
                yaw = float(rt.poses[rid, 2])
                tx, ty = rx + float(np.cos(yaw)) * 3.0, ry + float(np.sin(yaw)) * 3.0
                rt.disaster.record_foam_spray(rid, rx, ry, tx, ty, floor=rfl)
                hit_hz = None
                for hz in rt.hazards:
                    if not hz.get("extinguished") and float(np.hypot(float(hz["x"]) - rx, float(hz["y"]) - ry)) <= 4.8:
                        hz["radius_m"] = round(max(0.0, float(hz.get("radius_m", 1.0)) - 0.55), 2)
                        hit_hz = hz.get("id", "HAZ-1")
                        if hz["radius_m"] <= 0.25:
                            hz["extinguished"] = True
                            hz["plume_cells"] = []
                msg = f"CO-OP R{rid}: Sprayed suppression foam" + (f" on {hit_hz}!" if hit_hz else " ahead!")
                rt.disaster.director_ticker = msg
                return JSONResponse({"status": "ok", "msg": msg, "foam_pct": round(float(rt.foam_pct[rid]), 1)})
            else:
                # Tag nearby survivor / drop O2 / dispatch nearest Medic to player's location!
                tagged = None
                all_s = list(rt.survivors)
                for uf in rt.upper_floors.values():
                    all_s.extend(uf.get("survivors", []))
                for sv in all_s:
                    if int(sv.get("floor", 1)) == rfl and float(np.hypot(float(sv["x"]) - rx, float(sv["y"]) - ry)) <= 5.5:
                        sv["discovered"] = True
                        sv["o2_stabilized"] = True
                        sv["stabilized_by_scout"] = True
                        tagged = sv["id"]
                        break
                # Pull nearest active Medic toward player's coordinates
                medics = [i for i in range(rt.num_robots) if i != rid and rt.active_mask[i] and rt.unit_classes[i] == "medic"]
                if medics:
                    m_id = min(medics, key=lambda m: float(np.hypot(float(rt.poses[m, 0]) - rx, float(rt.poses[m, 1]) - ry)))
                    rt.sector_biases[m_id] = (rx, ry)
                    rt.priority_waypoints.append({"x": round(rx, 2), "y": round(ry, 2), "label": f"HELP R{rid}"})
                    msg = f"CO-OP R{rid}: Tagged {tagged or 'sector'} — AI Medic R{m_id} inbound to assist you!"
                else:
                    msg = f"CO-OP R{rid}: Tagged {tagged or 'sector'} for swarm!"
                rt.disaster.director_ticker = msg
                return JSONResponse({"status": "ok", "msg": msg, "tagged": tagged})

    @router.get("/api/map/terrains")
    def api_map_terrains_list():
        return JSONResponse({"terrains": TERRAIN_CATALOG})

    @router.post("/api/map/terrain")
    def api_map_generate_terrain(req: TerrainGenerateRequest):
        spec = generate_outdoor_terrain(
            terrain_id=req.terrain_id,
            half_size_m=req.half_size_m,
            entrance_edge=req.entrance_edge,
            num_survivors=req.num_survivors,
            num_hazards=req.num_hazards,
            seed=req.seed,
        )
        return JSONResponse({
            "status": "ok",
            "terrain_id": spec["terrain_id"],
            "half_size_m": req.half_size_m or next((t["default_half_size_m"] for t in TERRAIN_CATALOG if t["id"] == spec["terrain_id"]), 60.0),
            "spec": spec,
        })

    @router.post("/api/ai/blackbox")
    def api_ai_blackbox():
        rt = get_runtime_fn()
        snap = rt.snapshot_payload(compact=True, lite=True)
        res = investigate_blackbox_incident(snap)
        return JSONResponse(res)

    @router.post("/api/ai/photo-triage")
    def api_ai_photo_triage(req: PhotoTriageRequest):
        import base64 as _b64
        raw_url = req.image_data_url.strip()
        if "," in raw_url:
            raw_url = raw_url.split(",", 1)[1]
        try:
            img_bytes = _b64.b64decode(raw_url)
        except Exception:
            raise HTTPException(status_code=400, detail="Invalid base64 image data")
        res = analyze_real_photo_triage(img_bytes, filename=req.filename)
        return JSONResponse(res)

    @router.post("/api/dataset/generate-batch")
    def api_dataset_generate_batch(req: BatchDatasetRequest):
        out_dir = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
            "exports",
            "synthetic_dataset",
        )
        res = generate_domain_randomized_batch(out_dir, count=req.count)
        return JSONResponse(res)

    @router.get("/mobile")
    def serve_mobile_commander():
        mob_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
            "dashboard",
            "mobile.html",
        )
        if not os.path.exists(mob_path):
            raise HTTPException(status_code=404, detail="mobile.html not found")
        with open(mob_path, "r", encoding="utf-8") as f:
            return HTMLResponse(f.read())

    @router.get("/api/report/html")
    def api_shareable_html_report():
        """#10 Shareable 1-Page Printable HTML Mission Report (Devpost & Professor Ready)."""
        rt = get_runtime_fn()
        snap = rt.snapshot_payload(compact=True, lite=True)
        bb = investigate_blackbox_incident(snap)
        hist = snap.get("history") or []
        pts_svg = ""
        if len(hist) >= 2:
            w_s, h_s = 560, 110
            coords = []
            for idx_h, pt in enumerate(hist):
                x = 12 + (idx_h / max(1, len(hist) - 1)) * (w_s - 24)
                y = h_s - 12 - (min(100.0, float(pt.get("coverage", 0.0))) / 100.0) * (h_s - 24)
                coords.append(f"{x:.1f},{y:.1f}")
            pts_svg = f'<polyline fill="none" stroke="#38bdf8" stroke-width="2.5" points="{" ".join(coords)}"/>'

        import html as _html
        _esc = lambda v: _html.escape(str(v if v is not None else ""), quote=True)
        surv_rows = "".join(
            f"<tr><td>{_esc(s.get('id'))}</td><td>{_esc(s.get('triage_tag','--'))}</td><td>{_esc(s.get('condition_label','Standard'))}</td>"
            f"<td>{_esc(s.get('o2_pct','--'))}%</td><td>{_esc(str(s.get('status','discovered')).upper())}</td></tr>"
            for s in (snap.get("survivors") or []) if s.get("discovered")
        ) or "<tr><td colspan='5'>No victims discovered yet.</td></tr>"

        rover_rows = "".join(
            f"<tr><td>R{_esc(r.get('id'))} ({_esc(str(r.get('unit_class','')).upper())})</td><td>{_esc(r.get('locomotion_label',''))}</td>"
            f"<td>{_esc(r.get('veteran_trait','Active'))}</td><td>{_esc(r.get('distance_m',0))}m</td>"
            f"<td>{_esc(r.get('o2_canisters',0))} O2 / {_esc(r.get('foam_pct',100))}% Foam</td><td>{_esc(r.get('battery_pct',100))}%</td></tr>"
            for r in (snap.get("robots") or [])
        )
        cr = snap.get("crowd") or {}
        html = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>SWARM-X Mission Report</title>
<style>
body{{font-family:Inter,Segoe UI,sans-serif;background:#0b1120;color:#f1f5f9;max-width:920px;margin:24px auto;padding:0 18px;}}
.hdr{{display:flex;justify-content:space-between;align-items:center;border-bottom:1px solid #1e293b;padding-bottom:12px;}}
.kpis{{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin:16px 0;}}
.k{{background:#111827;border:1px solid #1f2937;border-radius:10px;padding:12px;}}
.k small{{color:#94a3b8;text-transform:uppercase;font-size:10px;font-weight:700;}}
.k strong{{display:block;font-size:22px;color:#38bdf8;margin-top:4px;}}
.box{{background:#111827;border:1px solid #1f2937;border-radius:10px;padding:14px;margin-bottom:14px;}}
table{{width:100%;border-collapse:collapse;font-size:12px;}}
th,td{{text-align:left;padding:7px 8px;border-bottom:1px solid #1f2937;}}
th{{color:#94a3b8;font-size:10.5px;text-transform:uppercase;}}
@media print{{body{{background:#fff;color:#0f172a;}} .k,.box{{background:#f8fafc;border-color:#cbd5e1;}} .k strong{{color:#0284c7;}}}}
</style></head><body>
<div class="hdr"><div><h1 style="margin:0;font-size:20px;">SWARM-X Autonomous Rescue Mission Report</h1>
<div style="color:#94a3b8;font-size:12px;">Scenario: {snap.get('scenario')} · Mode: {(snap.get('disaster') or {}).get('mode','earthquake_tower')} · Step {snap.get('step',0)}</div></div>
<button onclick="window.print()" style="padding:8px 14px;border-radius:8px;border:1px solid #38bdf8;background:#0c4a6e;color:#fff;cursor:pointer;font-weight:700;">Print / Save PDF</button></div>
<div class="kpis">
<div class="k"><small>Reachable Coverage</small><strong>{snap.get('reachable_coverage_pct',0)}%</strong></div>
<div class="k"><small>Survivors Rescued</small><strong>{snap.get('survivors_rescued',0)} / {snap.get('survivors_discovered',0)}</strong></div>
<div class="k"><small>Civilians Evacuated</small><strong>{cr.get('evacuated',0)} / {cr.get('total',0)}</strong></div>
<div class="k"><small>CBF Safety Saves</small><strong>{snap.get('cbf_interventions_total',0)}</strong></div>
</div>
<div class="box"><h3 style="margin:0 0 8px 0;">Black Box Incident Investigator ({bb.get('provider')})</h3>
<strong>{bb.get('incident_title')}</strong><p style="margin:6px 0;color:#cbd5e1;">{bb.get('root_cause')}</p>
<div style="color:#34d399;font-size:12px;">Recommended Fix: {bb.get('fix_summary')}</div></div>
<div class="box"><h3 style="margin:0 0 8px 0;">Exploration Coverage Curve</h3>
<svg viewBox="0 0 560 110" style="width:100%;height:110px;background:#070b14;border-radius:8px;">{pts_svg}</svg></div>
<div class="box"><h3 style="margin:0 0 8px 0;">Survivor Medical Triage Summary</h3>
<table><thead><tr><th>ID</th><th>Tag</th><th>Condition</th><th>O2</th><th>Status</th></tr></thead><tbody>{surv_rows}</tbody></table></div>
<div class="box"><h3 style="margin:0 0 8px 0;">Fleet Veteran Traits &amp; Supply Logistics</h3>
<table><thead><tr><th>Unit</th><th>Locomotion</th><th>Veteran Trait</th><th>Dist</th><th>Supplies</th><th>Battery</th></tr></thead><tbody>{rover_rows}</tbody></table></div>
</body></html>"""
        return HTMLResponse(html)

    @router.post("/api/map/city")
    def api_generate_city_map(req: CityMapRequest):
        from mapping.city_gen import generate_city_arena
        spec = generate_city_arena(
            city_id=req.city_id,
            half_size_m=req.half_size_m,
            seed=req.seed,
            num_survivors=req.num_survivors,
            num_hazards=req.num_hazards,
        )
        return JSONResponse({"status": "generated", "spec": spec})

    return router
