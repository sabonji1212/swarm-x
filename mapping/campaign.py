"""SWARM-X Interactive 5-Mission Rescue Campaign (#22).

Five progressive real-scale disaster scenarios across the 5 Flagship Facilities
with Bronze / Silver / Gold scoring and persistent leaderboard saved to
exports/campaign_progress.json.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List

CAMPAIGN_MISSIONS: List[Dict[str, Any]] = [
    {
        "id": "m1_hospital_trauma",
        "order": 1,
        "title": "Mission 1: Hospital Trauma Collapse",
        "flagship_id": "hospital_trauma",
        "half_size_m": 35.0,
        "entrance_edge": "west",
        "damage_mode": "earthquake",
        "time_of_day": "day",
        "fault_mode": "baseline",
        "num_robots": 10,
        "num_survivors": 3,
        "num_hazards": 1,
        "target_cov_pct": 85.0,
        "gold_steps": 140,
        "silver_steps": 210,
        "briefing": "Earthquake hit St. Jude Trauma Wing. Locate & extract 3 victims through collapsed ER corridors.",
    },
    {
        "id": "m2_metro_gas",
        "order": 2,
        "title": "Mission 2: Metro Chemical Plume",
        "flagship_id": "metro_concourse",
        "half_size_m": 40.0,
        "entrance_edge": "west",
        "damage_mode": "chemical_leak",
        "time_of_day": "evacuation",
        "fault_mode": "fault_recover",
        "num_robots": 10,
        "num_survivors": 3,
        "num_hazards": 2,
        "target_cov_pct": 85.0,
        "gold_steps": 165,
        "silver_steps": 240,
        "briefing": "Toxic gas leak in Metro Line 4 during rush hour. Keep CBF shield active and route medics around plumes.",
    },
    {
        "id": "m3_warehouse_night",
        "order": 3,
        "title": "Mission 3: Night Logistics Fire",
        "flagship_id": "logistics_hub",
        "half_size_m": 45.0,
        "entrance_edge": "west",
        "damage_mode": "fire",
        "time_of_day": "night",
        "fault_mode": "permanent_fault",
        "num_robots": 10,
        "num_survivors": 3,
        "num_hazards": 2,
        "target_cov_pct": 82.0,
        "gold_steps": 180,
        "silver_steps": 260,
        "briefing": "High-bay fulfillment warehouse fire at night with 2 permanent rover dropouts. Tech rover must repair.",
    },
    {
        "id": "m4_mall_aftershock",
        "order": 4,
        "title": "Mission 4: Commercial Mall Aftershock",
        "flagship_id": "commercial_mall",
        "half_size_m": 45.0,
        "entrance_edge": "south",
        "damage_mode": "earthquake",
        "time_of_day": "day",
        "fault_mode": "cascading_fault",
        "num_robots": 12,
        "num_survivors": 4,
        "num_hazards": 1,
        "target_cov_pct": 82.0,
        "gold_steps": 195,
        "silver_steps": 280,
        "briefing": "South atrium collapse with cascading rover faults. Maintain comms mesh across retail wings.",
    },
    {
        "id": "m5_research_vault",
        "order": 5,
        "title": "Mission 5: Subterranean Lab Lockdown",
        "flagship_id": "research_campus",
        "half_size_m": 42.0,
        "entrance_edge": "west",
        "damage_mode": "blast",
        "time_of_day": "night",
        "fault_mode": "cascading_fault",
        "num_robots": 12,
        "num_survivors": 4,
        "num_hazards": 2,
        "target_cov_pct": 80.0,
        "gold_steps": 210,
        "silver_steps": 300,
        "briefing": "Blast containment lockdown in underground biolab. Map sealed reactor vault and extract all 4 scientists.",
    },
]


def load_campaign_progress(exports_root: Path) -> Dict[str, Any]:
    path = exports_root / "campaign_progress.json"
    saved: Dict[str, Any] = {}
    if path.exists():
        try:
            saved = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            saved = {}
    records = saved.get("records") if isinstance(saved.get("records"), dict) else {}
    out_missions = []
    for m in CAMPAIGN_MISSIONS:
        rec = records.get(m["id"])
        out_missions.append({**m, "best_record": rec})
    return {"missions": out_missions, "completed_count": len(records)}


def record_campaign_score(
    exports_root: Path,
    mission_id: str,
    steps: int,
    coverage_pct: float,
    survivors_rescued: int,
    survivors_total: int,
    cbf_interventions: int,
) -> Dict[str, Any]:
    m = next((x for x in CAMPAIGN_MISSIONS if x["id"] == mission_id), None)
    if m is None:
        return {"status": "unknown_mission"}

    surv_ratio = (survivors_rescued / max(1, survivors_total))
    medal = "NONE"
    if coverage_pct >= m["target_cov_pct"] * 0.85 and surv_ratio >= 0.99 and steps <= m["gold_steps"]:
        medal = "GOLD"
    elif coverage_pct >= m["target_cov_pct"] * 0.70 and surv_ratio >= 0.65 and steps <= m["silver_steps"]:
        medal = "SILVER"
    elif coverage_pct >= 40.0 or survivors_rescued >= 1:
        medal = "BRONZE"

    cbf_bonus = min(5.0, max(0, int(cbf_interventions)) * 0.1)
    score = round(
        coverage_pct * 0.65 + surv_ratio * 35.0 + max(0.0, (m["silver_steps"] - steps) * 0.15) + cbf_bonus,
        1,
    )

    path = exports_root / "campaign_progress.json"
    saved: Dict[str, Any] = {"records": {}}
    if path.exists():
        try:
            saved = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            saved = {"records": {}}
    records = saved.setdefault("records", {})
    prev = records.get(mission_id)
    entry = {
        "mission_id": mission_id,
        "medal": medal,
        "score": score,
        "steps": int(steps),
        "coverage_pct": round(float(coverage_pct), 1),
        "survivors_rescued": int(survivors_rescued),
        "survivors_total": int(survivors_total),
        "cbf_interventions": int(cbf_interventions),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    if prev is None or score >= float(prev.get("score", 0.0)):
        records[mission_id] = entry
    exports_root.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(saved, indent=2), encoding="utf-8")
    return {"status": "scored", **entry}
