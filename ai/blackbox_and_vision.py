"""
SWARM-X Black Box Incident Investigator (#1), Real-Photo Gemma Vision (#14),
and Domain-Randomized Synthetic YOLO Batch Generator (#13).
"""

from __future__ import annotations

import base64
import json
import os
import random
import time
import urllib.request
from typing import Any, Dict, List, Optional

import numpy as np

from ai.local_llm import is_ollama_enabled, ollama_generate_structured_json
from ai.vision_detector import CLASS_NAMES, detect_jpeg_bytes

OLLAMA_URL = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
OLLAMA_MODEL = os.environ.get("SWARMX_OLLAMA_MODEL", "gemma3:4b")

try:
    import cv2  # type: ignore
except Exception:
    cv2 = None


def investigate_blackbox_incident(state_snap: Dict[str, Any]) -> Dict[str, Any]:
    """#1 Swarm Black Box Incident Investigator — plain-language post-mortem + 1-click fix."""
    t0 = time.perf_counter()
    incidents = state_snap.get("blackbox_incidents") or []
    robots = state_snap.get("robots") or []
    faulted = [r for r in robots if not r.get("active", True)]
    dis = state_snap.get("disaster") or {}
    slabs = dis.get("weak_slabs") or []
    collapsed_slabs = [s for s in slabs if s.get("collapsed")]
    survs = state_snap.get("survivors") or []
    low_o2 = [s for s in survs if s.get("discovered") and s.get("status") != "rescued" and float(s.get("o2_pct", 95)) < 82]

    ctx = {
        "step": state_snap.get("step", 0),
        "mode": dis.get("mode", "earthquake_tower"),
        "faulted_rovers": [f"R{r['id']}({r.get('unit_class')})" for r in faulted],
        "collapsed_slabs": [s.get("id") for s in collapsed_slabs],
        "low_o2_victims": [f"{s['id']}(O2:{s.get('o2_pct')}%)" for s in low_o2],
        "recent_incidents": incidents[-4:],
        "flood_m": dis.get("flood_level_m", 0.0),
        "blackout": dis.get("blackout_active", False),
    }

    schema = {
        "type": "object",
        "properties": {
            "incident_title": {"type": "string"},
            "root_cause": {"type": "string"},
            "fix_summary": {"type": "string"},
            "fix_action": {"type": "string", "enum": ["recover_all", "dispatch_floor2", "switch_ppo", "toggle_drones", "none"]},
        },
        "required": ["incident_title", "root_cause", "fix_summary", "fix_action"],
    }
    sys_p = (
        "You are the SWARM-X Flight Recorder Black-Box Investigator. "
        "Explain the single most critical incident in plain, concise English (1 sentence root cause + 1 sentence fix)."
    )
    parsed, ms, model = ollama_generate_structured_json(
        f"Black Box Telemetry:\n{json.dumps(ctx)}",
        sys_p,
        json_schema=schema,
        timeout=14.0,
    )
    if parsed and parsed.get("root_cause"):
        return {
            "incident_title": str(parsed.get("incident_title", "Flight Recorder Analysis")),
            "root_cause": str(parsed.get("root_cause")),
            "fix_summary": str(parsed.get("fix_summary", "")),
            "fix_action": str(parsed.get("fix_action", "none")),
            "provider": f"ollama:{model}",
            "latency_ms": round(ms, 1),
            "cost_usd": 0.0,
        }

    # Instant deterministic edge post-mortem fallback
    if collapsed_slabs:
        title = f"Structural Slab Collapse ({collapsed_slabs[-1].get('id')})"
        rc = "Multiple heavy tracked rovers crossed a damaged upper slab simultaneously, exceeding its weight limit."
        fix_s = "Send 1 lightweight Quadruped Dog Scout across damaged zones first before heavy Medics."
        act = "dispatch_floor2"
    elif faulted:
        ids = ", ".join(f"R{r['id']}" for r in faulted[:3])
        title = f"Fleet Unit Loss ({ids})"
        rc = f"{ids} went offline due to fault injection or battery depletion mid-sweep."
        fix_s = "Trigger atomic fleet recovery or route a Tech unit to restore lost mesh coverage."
        act = "recover_all"
    elif low_o2:
        sv = low_o2[0]
        title = f"Critical Victim Hypoxia ({sv['id']})"
        rc = f"{sv['id']} dropped to {sv.get('o2_pct')}% O2 in smoke before a Scout delivered an oxygen mask."
        fix_s = "Deploy Micro-Drones and fast Quadruped Dogs to tag & stabilize victims earlier."
        act = "toggle_drones"
    elif float(dis.get("flood_level_m", 0.0)) > 0.25:
        title = f"Floor 1 Flood Drag ({dis.get('flood_level_m')}m)"
        rc = "Rising water on Floor 1 reduced tracked rover speed by up to 45%."
        fix_s = "Prioritize Quadruped Dogs on Floor 1 and dispatch Medics upward to Floor 2."
        act = "dispatch_floor2"
    else:
        title = "Nominal Mission — Zero Critical Incidents"
        rc = f"All {len(robots) - len(faulted)}/{len(robots)} units operating safely with zero slab collapses or losses."
        fix_s = "Try triggering an Aftershock or switching to Flooded Subway to stress-test the swarm."
        act = "none"

    return {
        "incident_title": title,
        "root_cause": rc,
        "fix_summary": fix_s,
        "fix_action": act,
        "provider": "deterministic_edge",
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        "cost_usd": 0.0,
    }


def analyze_real_photo_triage(image_bytes: bytes, filename: str = "upload.jpg") -> Dict[str, Any]:
    """#14 Gemma Vision on Real Photos — analyze uploaded rubble/fire/smoke photos locally ($0.00)."""
    t0 = time.perf_counter()
    stage1 = detect_jpeg_bytes(image_bytes)
    if not image_bytes or int(stage1.get("width", 0)) <= 0 or int(stage1.get("height", 0)) <= 0:
        return {
            "ok": False,
            "filename": filename,
            "scene_summary": "Invalid or unreadable image payload.",
            "likely_victims": 0,
            "hazards_detected": [],
            "blocked_passages": "Unknown",
            "recommended_unit": "Quadruped Scout",
            "stage1_counts": {},
            "provider": "invalid_image",
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "cost_usd": 0.0,
        }
    b64_img = base64.b64encode(image_bytes).decode("ascii")

    # Try local Ollama multimodal vision (gemma3:4b supports vision!)
    if is_ollama_enabled():
        try:
            payload = {
                "model": OLLAMA_MODEL,
                "prompt": (
                    "You are a search-and-rescue disaster vision AI. Analyze this real photo and reply in strict JSON "
                    "with keys: scene_summary (string), likely_victims (int), hazards_detected (list of strings), "
                    "blocked_passages (string), recommended_unit (one of: Quadruped Scout, Tracked Medic, Firefighting Tech, Micro-Drone)."
                ),
                "images": [b64_img],
                "stream": False,
                "format": "json",
                "options": {"temperature": 0.2, "num_predict": 220},
            }
            req = urllib.request.Request(
                f"{OLLAMA_URL}/api/generate",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=18.0) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                parsed = json.loads(body.get("response", "{}"))
                if isinstance(parsed, dict) and parsed.get("scene_summary"):
                    return {
                        "ok": True,
                        "filename": filename,
                        "scene_summary": str(parsed.get("scene_summary")),
                        "likely_victims": int(parsed.get("likely_victims", 0)),
                        "hazards_detected": list(parsed.get("hazards_detected") or []),
                        "blocked_passages": str(parsed.get("blocked_passages", "None observed")),
                        "recommended_unit": str(parsed.get("recommended_unit", "Quadruped Scout")),
                        "stage1_counts": stage1.get("counts", {}),
                        "provider": f"ollama-vision:{OLLAMA_MODEL}",
                        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                        "cost_usd": 0.0,
                    }
        except Exception:
            pass

    # Instant OpenCV visual triage fallback when Ollama vision is unavailable
    c = stage1.get("counts") or {}
    surv_n = int(c.get("survivor_beacon", 0))
    fire_n = int(c.get("fire_hazard", 0))
    rub_n = int(c.get("rubble_obstacle", 0))
    haz_list = []
    if fire_n > 0:
        haz_list.append(f"Active Flame/Thermal Plume ({fire_n})")
    if rub_n > 0:
        haz_list.append(f"Dense Rubble/Debris ({rub_n})")
    rec_unit = "Firefighting Tech" if fire_n > 0 else ("Tracked Medic" if surv_n > 0 else "Quadruped Scout")
    summary = (
        f"Visual scan ({stage1.get('width', 0)}×{stage1.get('height', 0)}): "
        f"{surv_n} thermal/vest signature(s), {fire_n} fire/smoke hotspot(s), {rub_n} debris cluster(s)."
    )
    return {
        "ok": True,
        "filename": filename,
        "scene_summary": summary,
        "likely_victims": surv_n,
        "hazards_detected": haz_list or ["Low-visibility corridor"],
        "blocked_passages": "Rubble detected in lower corridor" if rub_n > 0 else "Path appears passable",
        "recommended_unit": rec_unit,
        "stage1_counts": c,
        "provider": "opencv_edge_vision",
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        "cost_usd": 0.0,
    }


def generate_domain_randomized_batch(out_dir: str, count: int = 24) -> Dict[str, Any]:
    """#13 Domain-Randomized Synthetic YOLO Dataset Batch Generator (lighting, smoke, rubble, thermal)."""
    if cv2 is None:
        return {"ok": False, "error": "OpenCV (cv2) unavailable"}
    os.makedirs(os.path.join(out_dir, "images"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "labels"), exist_ok=True)
    rng = random.Random(int(time.time()) % 99999)
    count = max(4, min(200, int(count)))

    w, h = 640, 360
    total_labels = 0
    for idx in range(count):
        # Domain-randomize ambient lighting (bright hall, smoky amber, blackout dark)
        mode = rng.choice(["daylight", "smoke", "blackout"])
        if mode == "blackout":
            bg = (rng.randint(6, 16), rng.randint(8, 18), rng.randint(10, 22))
        elif mode == "smoke":
            bg = (rng.randint(24, 42), rng.randint(32, 52), rng.randint(40, 65))
        else:
            bg = (rng.randint(32, 56), rng.randint(36, 58), rng.randint(42, 66))

        img = np.full((h, w, 3), bg, dtype=np.uint8)
        # Random floor horizon
        hor = rng.randint(int(h * 0.38), int(h * 0.54))
        img[hor:, :] = np.clip(np.array(bg, dtype=np.int32) + rng.randint(8, 22), 0, 255).astype(np.uint8)

        yolo_lines: List[str] = []
        # Spawn 1-2 survivor beacons (class 0)
        for _ in range(rng.randint(1, 2)):
            bw = rng.randint(28, 76)
            bh = rng.randint(48, 120)
            x0 = rng.randint(20, w - bw - 20)
            y0 = rng.randint(max(10, hor - bh // 2), min(h - bh - 10, hor + 40))
            col = (rng.randint(60, 110), rng.randint(205, 255), rng.randint(40, 95))
            cv2.rectangle(img, (x0, y0), (x0 + bw, y0 + bh), col, -1)
            yolo_lines.append(f"0 {(x0 + bw/2)/w:.5f} {(y0 + bh/2)/h:.5f} {bw/w:.5f} {bh/h:.5f}")

        # Spawn 0-2 fire/hazard plumes (class 1)
        for _ in range(rng.randint(0, 2)):
            rad = rng.randint(22, 64)
            cx = rng.randint(rad + 15, w - rad - 15)
            cy = rng.randint(max(rad + 10, hor - 10), min(h - rad - 10, hor + 60))
            col = (rng.randint(10, 45), rng.randint(115, 175), rng.randint(220, 255))
            cv2.circle(img, (cx, cy), rad, col, -1)
            yolo_lines.append(f"1 {cx/w:.5f} {cy/h:.5f} {(2*rad)/w:.5f} {(2*rad)/h:.5f}")

        # Spawn 1-2 rubble debris piles (class 2)
        for _ in range(rng.randint(1, 2)):
            bw = rng.randint(45, 125)
            bh = rng.randint(26, 65)
            x0 = rng.randint(15, w - bw - 15)
            y0 = rng.randint(max(hor, h // 2), h - bh - 8)
            cv2.rectangle(img, (x0, y0), (x0 + bw, y0 + bh), (72, 78, 88), -1)
            cv2.line(img, (x0, y0), (x0 + bw, y0 + bh), (145, 155, 168), 2)
            yolo_lines.append(f"2 {(x0 + bw/2)/w:.5f} {(y0 + bh/2)/h:.5f} {bw/w:.5f} {bh/h:.5f}")

        # Add subtle sensor noise
        noise = np.random.normal(0, rng.uniform(3.0, 9.0), img.shape).astype(np.int16)
        img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

        stem = f"dr_{int(time.time())}_{idx:04d}"
        cv2.imwrite(os.path.join(out_dir, "images", f"{stem}.jpg"), img, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        with open(os.path.join(out_dir, "labels", f"{stem}.txt"), "w", encoding="utf-8") as lf:
            lf.write("\n".join(yolo_lines) + "\n")
        total_labels += len(yolo_lines)

    yaml_path = os.path.join(out_dir, "dataset.yaml")
    with open(yaml_path, "w", encoding="utf-8") as yf:
        yf.write(
            f"path: {out_dir.replace(os.sep, '/')}\n"
            "train: images\nval: images\n"
            "names:\n"
            + "".join(f"  {k}: {v}\n" for k, v in sorted(CLASS_NAMES.items()))
        )
    return {
        "ok": True,
        "frames_generated": count,
        "total_labels": total_labels,
        "dataset_yaml": yaml_path,
        "train_command": "python tools/train_yolo_detector.py --epochs 25",
    }
