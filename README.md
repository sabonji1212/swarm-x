<div align="center">

# SWARM-X
### Autonomous Multi-Rover & Micro-Drone Blind Search-and-Rescue Digital Twin

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![NVIDIA Isaac Sim](https://img.shields.io/badge/NVIDIA%20Isaac%20Sim-6.2.0%20RTX-76B900?logo=nvidia&logoColor=white)](https://developer.nvidia.com/isaac/sim)
[![Ollama Edge AI](https://img.shields.io/badge/Ollama-gemma3%3A4b%20(%240.00)-111827?logo=ollama&logoColor=white)](https://ollama.com/)
[![SQLite WAL](https://img.shields.io/badge/SQLite-WAL%20Persistence-003B57?logo=sqlite&logoColor=white)](https://www.sqlite.org/)
[![Tests](https://img.shields.io/badge/Automated%20Tests-5%2F5%20Passing-22C55E)](#verification--benchmarks)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Zero-cloud, true fog-of-war multi-robot search-and-rescue simulation & digital twin** combining **NVIDIA Isaac Sim 6.2.0** (Live RTX + Offline 1080p Path-Traced Cinema), **Local Ollama GenAI (`$0.00`)**, **Control Barrier Functions (CBF)**, **Clipped-Surrogate PPO RL**, and an **offline zero-CDN 3D/2D Web Command Suite**.

[Technical Report (18-Page LaTeX PDF)](SWARMX_Technical_Report.pdf) · [Devpost Pitch & Demo Script](DEVPOST_SUBMISSION.md) · [Visual Showcase](#visual-showcase) · [Architecture](#system-architecture) · [Quick Start](#quick-start)

<br/>

<img src="docs/images/live_operations_3d.png" alt="SWARM-X Live Operations 3D Command Center" width="96%" />

*Live Operations 3D Command Center — Multi-floor blind exploration (96.9% coverage), autonomous UAVs + quadrupeds, CBF Safety Shield, FPV HUD, and Zero-Cost Bilingual Edge GenAI Commander.*

</div>

---

## Visual Showcase

<table>
  <tr>
    <td width="50%" align="center">
      <img src="docs/images/isaac_sim_rtx_3d.jpg" alt="NVIDIA Isaac Sim 6.2 RTX Multi-Floor Cutaway" width="100%" /><br/>
      <b>NVIDIA Isaac Sim 6.2.0 Live RTX Cutaway</b><br/>
      <sub>DLSS Balanced, exploded steel-column multi-floor view, F1–F4 floor isolation &amp; 6 hands-free camera modes.</sub>
    </td>
    <td width="50%" align="center">
      <img src="docs/images/analytics_telemetry.png" alt="Telemetry, Replay Lab & 3D Semantic Map" width="100%" /><br/>
      <b>Telemetry, Replay Lab &amp; Mesh Attribution</b><br/>
      <sub>3-floor St. Jude Trauma Hospital (93.5% coverage, +8.1% Peer Mesh Lift), frame scrubber &amp; Path-Traced MP4 Cinema.</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <img src="docs/images/mega_city_5km.jpg" alt="5 km x 5 km Mega City Mode" width="100%" /><br/>
      <b>Mega City Mode (1 km – 5 km Urban Districts)</b><br/>
      <sub>Adaptive 140×140 occupancy grid, long-range urban LiDAR, green parks, central roundabouts &amp; river bridges.</sub>
    </td>
    <td width="50%" align="center">
      <img src="docs/images/earthquake_village_120m.png" alt="120m Earthquake Village Biome" width="100%" /><br/>
      <b>120 m Earthquake Village Biome</b><br/>
      <sub>Zero-overlap sealed courtyard buildings with solid roofs, central plaza &amp; dynamic moving hazards.</sub>
    </td>
  </tr>
  <tr>
    <td colspan="2" align="center">
      <img src="docs/images/plane_crash_120m.png" alt="120m Plane Crash Site Biome" width="72%" /><br/>
      <b>120 m Plane Crash Site Biome</b><br/>
      <sub>3-section fractured airliner fuselage, swept wings, scorched impact trench &amp; active ember gusts.</sub>
    </td>
  </tr>
</table>

---

## Core Capabilities

### 1. Three Procedural Environment Modes (30 m to 5 km)
- **Multi-Floor Buildings (1–4 Floors, 30 m – 130 m):** Procedural architectural floorplans (Hospital Trauma Wing, Logistics Warehouse, Subway Concourse, Office Campus, Fortified Compound) connected by sloped 3D staircases, plus image blueprint vectorization and OSM import.
- **Outdoor & Organic Terrains (120 m · 1 Floor):** Zero-overlap procedural biomes with solid 3D props and dynamic moving hazards (`ROCKFALL`, `BOULDER`, `EMBER GUST`, `FLOOD WAVE`):
  - **Earthquake Village** (sealed courtyard houses with solid roofs, central plaza, crossroads)
  - **Plane Crash Site** (3-section broken airliner fuselage, swept wings, scorched impact trench)
  - **Organic Cave** (irregular cavern walls, single cave mouth, subterranean water pools, solid stalagmites)
  - **Desert Canyon** (sandstone canyon walls, mesas, flash-flood riverbed, boulder fields)
- **Mega City Mode (1 km – 5 km Urban Districts):** Spacious, balanced urban districts (**Downtown Disaster Metropolis**, **Coastal Harbor & Industrial City**, **Grand Historic Quarter**) with adaptive occupancy grid resolution (`140×140` cells), long-range urban LiDAR, green parks, central roundabouts, and rivers with bridges.

### 2. True Blind Swarm Intelligence & Formal Safety
- **Strict Fog-of-War Discovery:** Ground rovers (**Quadruped Scouts**, **LiDAR Mappers**, **Tracked Medics**, **Firefighting Techs**) and **0–6 Autonomous Air-Ground Micro-Drones** spawn outside in the Floor 1 Command Bay, enter only through the single open entrance doorway, respect solid walls, and build a shared map via wall-occluded peer-to-peer gossip.
- **Multi-Policy Planner + Safety Shield:** Switch live between **Voronoi + A\*** frontier exploration, **Clipped-Surrogate PPO Actor-Critic RL** (`numpy-ppo-actor-critic`), **Contract-Net Auction Bidding**, and drop-in **Plugin SDK** policies — all guarded by a mathematical **Control Barrier Function (CBF) Safety Shield**.
- **Deep Multi-Step Cooperative Survivor Care & Living Disasters:** Rubble-pinned victims (Tech clears debris → Medic extracts), O2 stabilization, mobile evacuees, active firefighting foam cones, 4 disaster modes (Earthquake, Blackout Fire, Flooded Subway, Hazmat Wind), AI Disaster Director, and persistent SQLite **Rover Veteran Memory**.

### 3. Zero-Cost Local Edge GenAI (`$0.00` via Ollama `gemma3:4b`)
- **Bilingual Natural-Language Commander (EN/FR):** Command sectors, recalls, no-go zones, rescues, and explainability queries (`"Why did R2 stop?"`).
- **AI Root-Cause Coach, Black Box Incident Investigator & Real-Photo Vision Triage:** Structured JSON diagnostics with deterministic edge fallback when Ollama is offline.
- **OpenCV Stage-1 Vision Detector + Synthetic YOLO Dataset Generator** (`tools/train_yolo_detector.py`).

### 4. NVIDIA Isaac Sim 6.2.0 RTX & Path-Traced 1080p HD Cinema Renderer
- **Live RTX 5060 Ti Viewport (`run_isaac_3d.py`):** Pre-tuned with NVIDIA DLSS Balanced, auto Stage Lighting, exploded multi-floor cutaway with 4 steel corner columns, live F1–F4 floor isolation, per-biome PBR materials, and **6 hands-free camera modes** (`Auto-Orbit 360°`, `Overview`, `Top-Down Cutaway`, `Follow Robot`, `Auto Director`, `Robot FPV`).
- **Offline Path-Traced HD MP4 Cinema Renderer (`replay_isaac_3d.py`):** Renders any finished `.swarmx.json` mission into a **1920×1080 Path-Traced MP4** (`128 SPP`, 8 bounces, OptiX AI Denoiser, 1024×1024 procedural PBR textures, Golden-Hour sky dome, and 3 cinematic camera styles) directly from `/analytics`.

---

## System Architecture

```mermaid
flowchart LR
    UI["Offline Zero-CDN Dashboards\n/ · /map-builder · /analytics · /mobile"] <-->|HTTP + WebSocket| API["FastAPI Mission Bridge\nbridge/server.py + routers"]
    API <--> SIM["Swarm Physics, Fog-of-War & Engines\nDisasters · Drones · Medical · SQLite"]
    API <--> AI["Planners & Local Edge AI\nVoronoi/A* · PPO RL · CBF · Ollama gemma3:4b"]
    API <--> MAP["3-Mode Procedural Generators\nBuildings 1-4F · Terrains 120m · Mega City 5km"]
    API <-->|Live Poll + FPV| ISAAC["NVIDIA Isaac Sim 6.2.0\nLive RTX 3D & Path-Traced HD MP4"]
```

---

## Verification & Benchmarks

All subsystems are verified by the 5-suite automated regression harness ([tests/test_swarmx_suite.py](tests/test_swarmx_suite.py)):

| Verification Dimension | Result |
| :--- | :--- |
| **Automated Regression Harness** | **5 / 5 Suites PASS (100%)** — Wall collisions, CBF safety (`h <= 0 => v_safe <= 0`), PPO Actor-Critic, 3-mode generators, REST API & SQLite WAL |
| **3-Floor Hospital Blind Rescue** | **93.5% shared coverage** (`+8.1%` Peer Mesh Lift), `10/10` fleet active, `2/2` survivors extracted |
| **5 km × 5 km Mega City Scalability** | **39.63% coverage in 30 steps** (`140×140` adaptive grid, bounded `<= 32` physics substeps, zero OOM) |
| **Outdoor Biome Geometry Integrity** | **0 overlapping walls** across all 4 biomes (`earthquake_village`, `plane_crash`, `organic_cave`, `desert_canyon`) |
| **Edge AI Operational Cost** | **`$0.00`** — 100% local via Ollama (`gemma3:4b`) with deterministic offline fallback |

> For full mathematical formulations (CBF inequality, Clipped PPO objective, Voronoi partitioning, Raycasting, and 13 benchmark tables), read the **[18-Page LaTeX Technical Report (PDF)](SWARMX_Technical_Report.pdf)**.

---

## Repository Structure

```text
swarm-x/
├── bridge/
│   ├── server.py                     # FastAPI + WebSocket runtime & simulation loop
│   ├── db.py                         # SQLite WAL persistence (missions, presets, memory)
│   ├── disaster_engine.py            # 4 Disaster Modes, AI Director & moving hazards
│   ├── air_ground_drones.py          # 0-6 Micro-Drones + Quadruped/Tracked locomotion
│   ├── survivor_care.py              # Medical vitals (O2, BPM, rubble) & triage care
│   ├── swarm_memory_logistics.py     # Veteran memory, panic crowd & O2/foam logistics
│   └── routers/studio_db_routes.py   # Modular REST routes (DB, City/Terrain, Vision, Report)
├── mapping/
│   ├── architectural_gen.py          # 1-4 floor procedural buildings & staircases
│   ├── terrain_gen.py                # 120m outdoor/organic terrains (zero-overlap)
│   ├── city_gen.py                   # 1-5 km Mega City urban districts
│   ├── occupancy_grid_2d.py          # Adaptive DiscoveredOccupancyGrid2D (OOM-guarded)
│   ├── fast_kernels.py               # Vectorized 2D LiDAR raycaster
│   ├── comms_manager.py              # Wall-occluded peer-to-peer map gossip
│   └── osm_and_blueprint.py          # Floorplan image vectorizer & OSM importer
├── ai/
│   ├── frontier_swarm.py             # Voronoi frontier exploration & repulsion
│   ├── astar_planner.py              # Inflated grid A* path planner
│   ├── rl_policy.py                  # Clipped-Surrogate PPO Actor-Critic (NumPy)
│   ├── safety_shield.py              # Control Barrier Function (CBF) safety filter
│   ├── auction_bidding.py            # Contract-Net multi-rover task auction
│   ├── local_llm.py                  # Local Ollama (gemma3:4b) JSON-guarded Edge AI
│   ├── nl_commander.py               # Bilingual EN/FR tactical command parser
│   ├── vision_detector.py            # OpenCV Stage-1 visual detector
│   └── blackbox_and_vision.py        # Black Box Investigator & Real-Photo Vision
├── dashboard/
│   ├── index.html                    # Live Operations (3D/2D, Whiteboard, Co-Op, Edge AI)
│   ├── map_builder.html              # Arena Studio (Buildings, Outdoor 120m, Mega City 5km)
│   ├── analytics.html                # Telemetry, Replay Lab, Benchmarks & Cinema MP4
│   ├── mobile.html                   # Mobile Incident Commander (/mobile)
│   ├── swarmx_3d.js                  # Zero-CDN 3D isometric/perspective viewport engine
│   └── swarmx.css                    # Shared dark-theme UI styling
├── docs/images/                      # High-resolution README visual showcase assets
├── tools/
│   ├── build_latex_report_pdf.py     # 18-page LaTeX-style PDF technical report builder
│   ├── cinema_pbr_assets.py          # 1024px PBR texture synthesizer & H.264 MP4 encoder
│   └── train_yolo_detector.py        # Ultralytics YOLOv8n synthetic dataset trainer
├── tests/test_swarmx_suite.py        # 5-suite automated regression test harness
├── run_isaac_3d.py                   # NVIDIA Isaac Sim 6.2.0 Live RTX 3D visualizer
├── replay_isaac_3d.py                # Offline RTX Path-Traced 1080p HD MP4 cinema renderer
├── SWARMX_Technical_Report.pdf       # 18-Page LaTeX-Style Technical Monograph
├── DEVPOST_SUBMISSION.md             # Complete Devpost pitch & demo script
├── start_swarmx.bat                  # 1-Click Windows server launcher
├── demo_judge.bat                    # 1-Click Judge/Professor demo launcher (4 modes)
├── clean_swarmx.bat                  # Safe auto-cleaner (preserves code & SQLite DB)
└── LICENSE                           # MIT License
```

---

## Quick Start

```bash
pip install -r requirements.txt
python -m uvicorn bridge.server:app --host 127.0.0.1 --port 8000
```

Or double-click **`start_swarmx.bat`** / **`demo_judge.bat`** on Windows, then open:
- **Live Operations:** `http://127.0.0.1:8000/`
- **Arena Studio (3 Modes):** `http://127.0.0.1:8000/map-builder`
- **Telemetry, Replay & Path-Traced Cinema:** `http://127.0.0.1:8000/analytics`
- **Mobile Commander:** `http://127.0.0.1:8000/mobile`
- **1-Page Printable Report:** `http://127.0.0.1:8000/api/report/html`

Optional local Edge AI (`$0.00`):
```bash
ollama pull gemma3:4b
```

Run automated regression tests:
```bash
python tests/test_swarmx_suite.py
```

Safely clean temporary exports & caches: double-click **`clean_swarmx.bat`**.

---

## License

Released under the [MIT License](LICENSE).
