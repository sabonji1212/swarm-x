# SWARM-X Roadmap: Upgrade & Edit Plan

Status: planning only. No code changes are implied by this file.
Each item lists the **problem**, the **change**, the **files likely touched**, and **how to know it is done**.

Priority key: **P0** = credibility/blockers, **P1** = realism and usefulness, **P2** = polish.

---

## A. Credibility (P0)

### A1. Make Isaac Sim do real work, not just display
- **Problem:** physics, LiDAR and robot motion run in our own FastAPI/NumPy engine. Isaac Sim only renders the result.
- **Change:**
  - Add an "Isaac-in-the-loop" mode: robots are Isaac articulations/rigid bodies, driven by velocity commands from the planner.
  - Use Isaac RTX LiDAR and cameras as the sensor source; send point clouds/scans to the bridge to update the occupancy grid.
  - Keep the NumPy engine as the fast headless mode, so both modes share one planner interface.
- **Files:** `run_isaac_3d.py`, `bridge/server.py` (sensor ingest endpoint), `mapping/fast_kernels.py` (scan adapter).
- **Done when:** a mission runs with sensors from Isaac and coverage is computed from Isaac scans. A toggle switches between engines.

### A2. Multi-seed benchmark with honest statistics
- **Problem:** results come from single runs. 96% coverage on one map proves little.
- **Change:**
  - Benchmark policies (Voronoi+A*, auction, PPO, random walk) over N seeds (>=20) and map types (building, village, cave, city).
  - Report mean, std, and 95% confidence interval for coverage-vs-time, time-to-first-survivor, and rescue rate.
  - Add a "blind vs informed" comparison to support the core claim that robots do not know survivor count.
- **Files:** new `tools/run_benchmarks.py`, `tests/`, results table in `README.md` and the PDF report.
- **Done when:** one command produces a CSV, plots, and a README table with error bars.

### A3. Make the RL result meaningful
- **Problem:** the NumPy PPO is small and not shown to beat the baseline.
- **Change:**
  - Train over randomized maps with a fixed seed schedule and save learning curves.
  - Report it against the baseline honestly, including cases where it loses.
  - Optional: move training to Isaac Lab or a GPU PyTorch implementation later.
- **Files:** `ai/rl_policy.py`, new `tools/train_rl.py`.
- **Done when:** learning curve plus a held-out-map evaluation exists.

### A4. Real vision model, honestly evaluated
- **Problem:** vision features use synthetic or simple images.
- **Change:**
  - Use one detector (YOLO) trained on synthetic Isaac Replicator renders, then test on a small set of real disaster photos.
  - Report precision/recall and failure cases.
  - Merge Photo AI, Vision Triage and the YOLO button into one "Vision" panel.
- **Files:** `tools/train_yolo_detector.py`, `ai/vision_detector.py`, `ai/blackbox_and_vision.py`, `dashboard/index.html`.
- **Done when:** one panel, one model, a published accuracy table.

---

## B. Realism (P1)

### B1. Communication loss and relaying
- Radio range drops in deep or shielded areas. Robots out of range must relay through peers, drop a beacon, or return.
- Show link quality on the 3D map. Measure how much coverage the mesh adds versus solo exploration.
- Files: `mapping/comms_manager.py`, `bridge/server.py`, `dashboard/swarmx_3d.js`.

### B2. Battery and charging logistics
- Robots estimate return cost and decide when to go back. Drones recharge on a pad.
- Add a "battery-aware" term in the planner so the fleet does not die in the field.
- Files: `bridge/air_ground_drones.py`, `ai/frontier_swarm.py`.

### B3. Survivor priority and triage
- Rescue by urgency (vitals decay, time-to-death), not distance.
- Show a clear triage queue, with the reason for each assignment.
- Files: `bridge/survivor_care.py`, `ai/auction_bidding.py`.

### B4. Dynamic hazards that change plans
- Collapses block corridors mid-mission. Fire and flood spread. The swarm replans and the UI explains why.
- Files: `bridge/disaster_engine.py`, `ai/astar_planner.py`.

### B5. Robot faults and self-healing
- Tune the fault modes so a failed robot visibly triggers reassignment by neighbors.
- Fix known stuck cases (robots circling or locking on themselves).
- Files: `bridge/server.py`, `ai/frontier_swarm.py`.

---

## C. Useful GenAI (P1)

### C1. Plain-language mission report
- After each run, the local LLM writes: what happened, who was rescued, what failed, and what to change next time. Include only facts from logged data.
- Files: `ai/local_llm.py`, `bridge/routers/studio_db_routes.py`, `/api/report/html`.

### C2. Commander that explains and can be corrected
- "Why did R2 stop?" must answer from real logs, with a deterministic fallback when Ollama is off.
- Add a test that checks the answers against the log.
- Files: `ai/nl_commander.py`, `tests/`.

---

## D. Cleanup and product polish (P2)

### D1. Remove or merge features that do not change outcomes
Audit every button. For each one: keep (works), fix (broken), merge (duplicate), or remove (decorative).
Candidates to review: 2x2 view, auction toggle visibility, extra export formats (ROS2 and 3D mesh), OSM import, duplicate vision buttons.

### D2. Make large maps feel large and populated
- Scale detail with map size (not only wall thickness). Add districts, props and moving objects per scale.
- Keep robot speed realistic so big maps do not feel empty or slow.

### D3. Documentation and repo
- Add `docs/ARCHITECTURE.md`, an "Honest limitations" section in the README, and a short CONTRIBUTING file.
- Add a CI workflow that runs `tests/test_swarmx_suite.py` on every push.

### D4. Demo assets
- Record real Isaac Sim footage and smooth browser clips (see the video notes in chat), with a tighter 2-minute script.

---

## Suggested order
1. D1 cleanup
2. A2 benchmark, then A3 RL
3. B1, B2, B3 (comms, battery, priority)
4. B4, B5 (dynamic hazards, faults)
5. A1 Isaac-in-the-loop (largest change)
6. A4 vision, C1, C2
7. D2, D3, D4

## Known limitations (to state publicly in the README)
- Isaac Sim is currently a visualizer, not the physics source.
- RL results are preliminary.
- Vision models are evaluated mostly on synthetic data.
