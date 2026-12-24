"""
SWARM-X Embedded SQLite Persistence Layer (bridge/db.py).
Stores mission runs, policy benchmark suites, and user-crafted multi-floor building presets
permanently in exports/swarmx.db so data survives server restarts.
"""

from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
from typing import Any, Dict, List, Optional

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXPORTS_DIR = os.path.join(PROJECT_ROOT, "exports")
DEFAULT_DB_PATH = os.path.join(EXPORTS_DIR, "swarmx.db")


class SwarmXDatabase:
    def __init__(self, db_path: str = DEFAULT_DB_PATH) -> None:
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        self.db_path = db_path
        self._lock = threading.Lock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, check_same_thread=False, timeout=5.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        return conn

    def _init_schema(self) -> None:
        with self._lock:
            conn = self._connect()
            try:
                conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS mission_runs (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        created_at REAL NOT NULL,
                        scenario TEXT NOT NULL,
                        policy_mode TEXT NOT NULL,
                        fault_mode TEXT NOT NULL,
                        num_floors INTEGER NOT NULL DEFAULT 2,
                        num_robots INTEGER NOT NULL DEFAULT 10,
                        steps INTEGER NOT NULL DEFAULT 0,
                        coverage_pct REAL NOT NULL DEFAULT 0.0,
                        reachable_cov_pct REAL NOT NULL DEFAULT 0.0,
                        survivors_found INTEGER NOT NULL DEFAULT 0,
                        survivors_rescued INTEGER NOT NULL DEFAULT 0,
                        cbf_interventions INTEGER NOT NULL DEFAULT 0,
                        stop_reason TEXT NOT NULL DEFAULT '',
                        history_json TEXT NOT NULL DEFAULT '[]'
                    );

                    CREATE TABLE IF NOT EXISTS building_presets (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        created_at REAL NOT NULL,
                        name TEXT NOT NULL,
                        building_type TEXT NOT NULL DEFAULT 'compound',
                        num_floors INTEGER NOT NULL DEFAULT 2,
                        half_size_m REAL NOT NULL DEFAULT 15.0,
                        entrance_json TEXT NOT NULL DEFAULT '{}',
                        spec_json TEXT NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS benchmark_runs (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        created_at REAL NOT NULL,
                        scenario TEXT NOT NULL,
                        results_json TEXT NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS rover_memory (
                        robot_id INTEGER PRIMARY KEY,
                        missions INTEGER NOT NULL DEFAULT 1,
                        rescues INTEGER NOT NULL DEFAULT 0,
                        near_misses INTEGER NOT NULL DEFAULT 0,
                        flood_hits INTEGER NOT NULL DEFAULT 0,
                        rubble_cleared INTEGER NOT NULL DEFAULT 0,
                        trait TEXT NOT NULL DEFAULT 'Active Squad',
                        updated_at REAL NOT NULL
                    );
                    """
                )
                conn.execute("PRAGMA user_version = 1;")
                conn.commit()
            finally:
                conn.close()

    def save_mission_run(self, payload: Dict[str, Any]) -> int:
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.execute(
                    """
                    INSERT INTO mission_runs (
                        created_at, scenario, policy_mode, fault_mode, num_floors,
                        num_robots, steps, coverage_pct, reachable_cov_pct,
                        survivors_found, survivors_rescued, cbf_interventions,
                        stop_reason, history_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        time.time(),
                        str(payload.get("scenario", "SWARM-X Arena")),
                        str(payload.get("policy_mode", "voronoi_astar")),
                        str(payload.get("fault_mode", "baseline")),
                        int(payload.get("num_floors", 2)),
                        int(payload.get("num_robots", 10)),
                        int(payload.get("steps", 0)),
                        float(payload.get("coverage_pct", 0.0)),
                        float(payload.get("reachable_cov_pct", 0.0)),
                        int(payload.get("survivors_found", 0)),
                        int(payload.get("survivors_rescued", 0)),
                        int(payload.get("cbf_interventions", 0)),
                        str(payload.get("stop_reason", "")),
                        json.dumps(payload.get("history", [])[-160:]),
                    ),
                )
                conn.execute("PRAGMA user_version = 1;")
                conn.commit()
                return int(cur.lastrowid)
            finally:
                conn.close()

    def list_mission_runs(self, limit: int = 25) -> List[Dict[str, Any]]:
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    "SELECT * FROM mission_runs ORDER BY id DESC LIMIT ?",
                    (max(1, min(100, int(limit))),),
                ).fetchall()
                out: List[Dict[str, Any]] = []
                for r in rows:
                    d = dict(r)
                    try:
                        d["history"] = json.loads(d.pop("history_json", "[]"))
                    except Exception:
                        d["history"] = []
                    out.append(d)
                return out
            finally:
                conn.close()

    def save_building_preset(
        self,
        name: str,
        spec: Dict[str, Any],
        half_size_m: float,
        entrance: Dict[str, Any],
    ) -> int:
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.execute(
                    """
                    INSERT INTO building_presets (
                        created_at, name, building_type, num_floors, half_size_m, entrance_json, spec_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        time.time(),
                        name.strip() or str(spec.get("title", "Custom Building")),
                        str(spec.get("building_type", "compound")),
                        int(spec.get("num_floors", 2)),
                        float(half_size_m),
                        json.dumps(entrance),
                        json.dumps(spec),
                    ),
                )
                conn.execute("PRAGMA user_version = 1;")
                conn.commit()
                return int(cur.lastrowid)
            finally:
                conn.close()

    def list_building_presets(self, limit: int = 30) -> List[Dict[str, Any]]:
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    "SELECT id, created_at, name, building_type, num_floors, half_size_m FROM building_presets ORDER BY id DESC LIMIT ?",
                    (max(1, min(100, int(limit))),),
                ).fetchall()
                return [dict(r) for r in rows]
            finally:
                conn.close()

    def delete_mission_run(self, run_id: int) -> bool:
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.execute("DELETE FROM mission_runs WHERE id = ?", (int(run_id),))
                conn.execute("PRAGMA user_version = 1;")
                conn.commit()
                return cur.rowcount > 0
            finally:
                conn.close()

    def get_building_preset(self, preset_id: int) -> Optional[Dict[str, Any]]:
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute(
                    "SELECT * FROM building_presets WHERE id = ?", (int(preset_id),)
                ).fetchone()
                if row is None:
                    return None
                d = dict(row)
                d["entrance"] = json.loads(d.pop("entrance_json", "{}"))
                d["spec"] = json.loads(d.pop("spec_json", "{}"))
                return d
            finally:
                conn.close()

    def delete_building_preset(self, preset_id: int) -> bool:
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.execute("DELETE FROM building_presets WHERE id = ?", (int(preset_id),))
                conn.execute("PRAGMA user_version = 1;")
                conn.commit()
                return cur.rowcount > 0
            finally:
                conn.close()

    def save_benchmark_run(self, scenario: str, results: List[Dict[str, Any]]) -> int:
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.execute(
                    "INSERT INTO benchmark_runs (created_at, scenario, results_json) VALUES (?, ?, ?)",
                    (time.time(), str(scenario), json.dumps(results)),
                )
                conn.execute("PRAGMA user_version = 1;")
                conn.commit()
                return int(cur.lastrowid)
            finally:
                conn.close()

    def list_benchmark_runs(self, limit: int = 12) -> List[Dict[str, Any]]:
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    "SELECT * FROM benchmark_runs ORDER BY id DESC LIMIT ?",
                    (max(1, min(50, int(limit))),),
                ).fetchall()
                out = []
                for r in rows:
                    d = dict(r)
                    d["results"] = json.loads(d.pop("results_json", "[]"))
                    out.append(d)
                return out
            finally:
                conn.close()

    def list_rover_memory(self) -> List[Dict[str, Any]]:
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute("SELECT * FROM rover_memory ORDER BY robot_id ASC").fetchall()
                return [dict(r) for r in rows]
            finally:
                conn.close()

    def upsert_rover_memory(self, prof: Dict[str, Any]) -> None:
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    INSERT INTO rover_memory (
                        robot_id, missions, rescues, near_misses, flood_hits, rubble_cleared, trait, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(robot_id) DO UPDATE SET
                        missions=excluded.missions,
                        rescues=excluded.rescues,
                        near_misses=excluded.near_misses,
                        flood_hits=excluded.flood_hits,
                        rubble_cleared=excluded.rubble_cleared,
                        trait=excluded.trait,
                        updated_at=excluded.updated_at
                    """,
                    (
                        int(prof.get("robot_id", 0)),
                        int(prof.get("missions", 1)),
                        int(prof.get("rescues", 0)),
                        int(prof.get("near_misses", 0)),
                        int(prof.get("flood_hits", 0)),
                        int(prof.get("rubble_cleared", 0)),
                        str(prof.get("trait", "Active Squad")),
                        time.time(),
                    ),
                )
                conn.execute("PRAGMA user_version = 1;")
                conn.commit()
            finally:
                conn.close()

    def summary_counts(self) -> Dict[str, Any]:
        with self._lock:
            conn = self._connect()
            try:
                m_cnt = conn.execute("SELECT COUNT(*) FROM mission_runs").fetchone()[0]
                b_cnt = conn.execute("SELECT COUNT(*) FROM building_presets").fetchone()[0]
                bm_cnt = conn.execute("SELECT COUNT(*) FROM benchmark_runs").fetchone()[0]
                return {
                    "db_path": self.db_path,
                    "missions_saved": int(m_cnt),
                    "buildings_saved": int(b_cnt),
                    "benchmarks_saved": int(bm_cnt),
                }
            finally:
                conn.close()


swarmx_db = SwarmXDatabase()
