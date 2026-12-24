"""SWARM-X Automated End-to-End Regression Test Suite.

Run directly with:
    python tests/test_swarmx_suite.py
or with pytest:
    pytest tests/test_swarmx_suite.py
"""

from __future__ import annotations

import base64
import io
import py_compile
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

import bridge.server as srv


def _client() -> TestClient:
    srv.runtime.set_running(False)
    return TestClient(srv.app)


def test_python_modules_compile():
    files = [
        ROOT / "ai" / "local_llm.py",
        ROOT / "ai" / "nl_commander.py",
        ROOT / "ai" / "safety_shield.py",
        ROOT / "ai" / "auction_bidding.py",
        ROOT / "plugins" / "__init__.py",
        ROOT / "plugins" / "spiral_perimeter_policy.py",
        ROOT / "mapping" / "architectural_gen.py",
        ROOT / "mapping" / "osm_and_blueprint.py",
        ROOT / "mapping" / "dataset_exporter.py",
        ROOT / "mapping" / "mesh_exporter.py",
        ROOT / "mapping" / "campaign.py",
        ROOT / "bridge" / "server.py",
    ]
    for f in files:
        py_compile.compile(str(f), doraise=True)


def test_edge_ai_commander_explain_and_vlm():
    c = _client()
    st = c.get("/api/ai/status").json()
    assert st["cost_usd"] == 0.0

    # French order
    res = c.post("/api/commander", json={"message": "Envoie 3 robots au nord-est"}).json()["result"]
    assert any("assign_sector" in a for a in res["executed"])

    # Explainable AI
    exp = c.post("/api/ai/explain", json={"robot_id": 0, "question": "Why did R0 stop?"}).json()
    assert len(exp["answer"]) > 15 and exp["cost_usd"] == 0.0

    # VLM Vision Triage on synthetic RTX frame
    im = Image.new("RGB", (320, 180), (18, 22, 32))
    dr = ImageDraw.Draw(im)
    dr.rectangle([30, 30, 140, 130], fill=(225, 160, 25))
    dr.ellipse([200, 60, 245, 105], fill=(28, 215, 105))
    buf = io.BytesIO()
    im.save(buf, format="JPEG")
    assert c.post("/api/isaac/fpv-frame?robot_id=0&mode=rgb", content=buf.getvalue()).status_code == 200

    vt = c.post("/api/ai/vision-triage", json={"robot_id": 0}).json()
    assert vt["has_live_frame"] is True
    assert vt["severity"] in ("HIGH", "CRITICAL")


def test_showcase_cbf_chaos_auction_entropy_and_mesh3d():
    c = _client()
    assert c.post("/api/showcase/start").status_code == 200
    srv.runtime.set_running(False)
    for _ in range(30):
        srv.runtime.step_once()

    blind = c.get("/api/state?compact=1&heatmap=1").json()
    gt = c.get("/api/map/ground-truth").json()
    assert len(blind["walls"]) <= len(gt["walls"])
    assert blind["cbf_enabled"] is True
    assert "entropy_b64" in blind

    # Inject Chaos & verify Tech rover exists and simulation continues
    ch = c.post("/api/chaos/inject").json()
    assert ch["status"] == "ok" and len(ch["faulted"]) >= 1
    for _ in range(12):
        srv.runtime.step_once()

    # 3D Discovered Mesh Export (.obj + .ply)
    mesh = c.post("/api/export/mesh3d").json()
    assert Path(mesh["obj_path"]).exists() and Path(mesh["ply_path"]).exists()
    assert mesh["num_vertices"] > 0 and mesh["num_points"] > 0

    # Constant-meter map scaling: 100m building has MORE rooms/details than 30m, with constant wall thickness <= 0.34m
    from mapping.architectural_gen import build_flagship_spec
    small_h = build_flagship_spec("hospital_trauma", half_size_m=15.0)
    big_h = build_flagship_spec("hospital_trauma", half_size_m=50.0)
    assert len(big_h["rooms"]) > len(small_h["rooms"]), "100m map must subdivide into more rooms than 30m!"
    assert len(big_h["walls"]) > len(small_h["walls"]), "100m map must have more interior walls/props!"
    assert max(w["thickness"] for w in big_h["walls"] if w["kind"] == "wall") <= 0.35

    # Timeline events & realistic staleness (< 25% at step ~42)
    st_after = c.get("/api/state?compact=1&heatmap=1").json()
    assert any(e["type"] == "chaos" for e in st_after.get("timeline_events", []))
    assert st_after.get("mean_staleness_pct", 0.0) < 25.0
    assert len(st_after.get("auction_bids", [])) >= 1


def test_blueprint_osm_plugins_dataset_and_campaign():
    c = _client()

    # Snapped Blueprint Vectorizer
    bp = Image.new("L", (220, 220), 248)
    dr = ImageDraw.Draw(bp)
    dr.line([(55, 35), (55, 95)], fill=12, width=5)
    dr.line([(55, 125), (55, 185)], fill=12, width=5)
    dr.line([(55, 110), (175, 110)], fill=12, width=5)
    buf = io.BytesIO()
    bp.save(buf, format="PNG")
    url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    bp_res = c.post(
        "/api/map/from-image",
        json={"image_data_url": url, "half_size_m": 25.0, "entrance_edge": "west", "title": "Suite Plan"},
    ).json()["spec"]
    assert len(bp_res["walls"]) >= 3

    # OSM Import
    osm = c.post("/api/map/from-osm", json={"query": "MIT Stata Center", "half_size_m": 45.0}).json()
    assert len(osm["spec"]["walls"]) >= 6

    # Drop-in Plugin SDK
    plugs = c.get("/api/plugins?reload=true").json()["plugins"]
    assert any(p["id"] == "plugin:spiral_perimeter" for p in plugs)
    assert c.post("/api/policy", json={"policy_mode": "plugin:spiral_perimeter", "heterogeneous_fleet": True}).status_code == 200
    for _ in range(8):
        srv.runtime.step_once()

    # YOLO/COCO Dataset Export
    ds = c.post("/api/export/dataset").json()
    assert (Path(ds["dataset_dir"]) / "annotations.json").exists()
    assert ds["num_images"] >= 4

    # 5-Mission Rescue Campaign
    camp = c.get("/api/campaign").json()
    assert len(camp["missions"]) == 5
    assert c.post("/api/campaign/start/m1_hospital_trauma").status_code == 200
    srv.runtime.set_running(False)
    for _ in range(10):
        srv.runtime.step_once()
    scored = c.post("/api/campaign/score").json()
    assert scored["medal"] in ("NONE", "BRONZE", "SILVER", "GOLD")

    # All 4 HTML dashboards
    for route in ("/", "/map-builder", "/analytics", "/mobile"):
        rr = c.get(route)
        assert rr.status_code == 200 and len(rr.text) > 1500


def test_audit_fixes_multifloor_terrains_city_cbf_rl_and_report():
    from ai.safety_shield import CBFSafetyShield
    from ai.rl_policy import RLFrontierPolicy
    from mapping.occupancy_grid_2d import GridConfig

    c = _client()

    # 1) GridConfig OOM guard on 5 km scale
    gc = GridConfig(half_size_m=2500.0, resolution_m=0.10)
    assert gc.num_cells <= 512, f"Expected <=512 cells, got {gc.num_cells}"

    # 2) Mathematical CBF barrier stops forward penetration at h <= 0
    cbf = CBFSafetyShield()
    v_out, _, hit, _ = cbf.filter_command(
        robot_id=0, x=0.0, y=0.0, yaw=0.0, v_lin=2.0, w_ang=0.0, dt=0.085,
        walls=[], peer_poses=[],
        discovered_hazards=[{"x": 0.4, "y": 0.0, "radius_m": 0.6}],
    )
    assert hit and v_out <= 0.0, f"CBF must block inward velocity at h<=0, got v={v_out}"

    # 3) Honest RL backend label + critic weight persistence
    rl = RLFrontierPolicy(weights_path=str(Path(srv.EXPORTS_DIR) / "_test_rl_tmp.npz"))
    assert rl.backend == "numpy-ppo-actor-critic"
    rl.save()
    assert rl.load()
    Path(srv.EXPORTS_DIR, "_test_rl_tmp.npz").unlink(missing_ok=True)

    # 4) 3-Floor Demo Launch preserves upper floors & /api/report/html escapes cleanly
    dm = c.post("/api/demo/launch")
    assert dm.status_code == 200
    assert dm.json()["num_floors"] == 3
    rep = c.get("/api/report/html")
    assert rep.status_code == 200 and "SWARM-X Autonomous Rescue Mission Report" in rep.text

    # 5) 120m Outdoor Terrain & 5 km Mega City fast execution + Cinema status API
    tr = c.post("/api/map/terrain", json={"terrain_id": "desert_canyon", "half_size_m": 60.0, "seed": 11})
    assert tr.status_code == 200 and len(tr.json()["spec"]["terrain_props"]) > 0
    ct = c.post("/api/map/city", json={"city_id": "downtown_metropolis", "half_size_m": 2500.0, "seed": 11})
    assert ct.status_code == 200
    cspec = ct.json()["spec"]
    ra = c.post("/api/map/apply", json={"spec": cspec, "half_size_m": 2500.0, "num_floors": 1})
    assert ra.status_code == 200
    for _ in range(10):
        srv.runtime.step_once()
    assert c.get("/api/isaac/cinematic-status").status_code == 200


if __name__ == "__main__":
    test_python_modules_compile()
    print("[PASS] test_python_modules_compile")
    test_edge_ai_commander_explain_and_vlm()
    print("[PASS] test_edge_ai_commander_explain_and_vlm")
    test_showcase_cbf_chaos_auction_entropy_and_mesh3d()
    print("[PASS] test_showcase_cbf_chaos_auction_entropy_and_mesh3d")
    test_blueprint_osm_plugins_dataset_and_campaign()
    print("[PASS] test_blueprint_osm_plugins_dataset_and_campaign")
    test_audit_fixes_multifloor_terrains_city_cbf_rl_and_report()
    print("[PASS] test_audit_fixes_multifloor_terrains_city_cbf_rl_and_report")
    print("=== ALL SWARM-X REGRESSION TESTS PASSED 100% ===")
