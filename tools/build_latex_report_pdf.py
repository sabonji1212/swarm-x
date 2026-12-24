r"""
SWARM-X Comprehensive LaTeX-Style Technical Monograph PDF Generator
===================================================================
Generates a publication-grade, multi-chapter LaTeX-styled engineering report
(c:\isaacsim\swarm-x\SWARMX_Technical_Report.pdf) containing 13 chapters,
14 visual figures (live screenshots + vector SVG architecture, pipeline,
state-machine, CBF geometry, neural network & benchmark diagrams),
13 formal booktabs tables, and 7 numbered mathematical equations.
"""

import base64
import os
import subprocess
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
OUT_PDF = BASE_DIR / "SWARMX_Technical_Report.pdf"
TMP_HTML = BASE_DIR / "exports" / "_swarmx_latex_report.html"
EDGE_EXE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"


def _img_b64(path_str: str) -> str:
    p = Path(path_str)
    if not p.exists():
        return ""
    ext = p.suffix.lower().lstrip(".")
    mime = "image/jpeg" if ext in ("jpg", "jpeg") else "image/png"
    data = base64.b64encode(p.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{data}"


def build_report_pdf() -> Path:
    img_live = _img_b64(r"C:\Users\Administrateur\.gemini\antigravity\brain\d647dff1-2253-4f3b-849c-cb528dae6776\browser_sandbox\screenshots\step_4_shot_1.png")
    img_city = _img_b64(r"C:\Users\Administrateur\.gemini\antigravity\brain\d647dff1-2253-4f3b-849c-cb528dae6776\browser_sandbox\screenshots\step_12_shot_1.png")
    img_analytics = _img_b64(r"C:\Users\Administrateur\.gemini\antigravity\brain\fe3420b9-4dc4-488a-9f35-e736c501e7e8\browser_evidence\d647dff1-2253-4f3b-849c-cb528dae6776\final_step_24.png")
    img_village = _img_b64(r"C:\Users\Administrateur\.gemini\antigravity\brain\fe3420b9-4dc4-488a-9f35-e736c501e7e8\browser_evidence\035da735-a741-4358-b6e2-05ccad4537fc\final_step_27.png")
    img_plane = _img_b64(r"C:\Users\Administrateur\.gemini\antigravity\brain\fe3420b9-4dc4-488a-9f35-e736c501e7e8\browser_evidence\035da735-a741-4358-b6e2-05ccad4537fc\final_step_16.png")
    img_isaac = _img_b64(r"C:\Users\Administrateur\.gemini\antigravity\brain\fe3420b9-4dc4-488a-9f35-e736c501e7e8\.user_uploaded\media_1797703169591_98379739.jpg")

    def fig_img(src: str, num: int, caption: str, width: str = "95%") -> str:
        if not src:
            return ""
        return f"""
        <figure class="fig">
          <img src="{src}" style="width:{width};" alt="Figure {num}" />
          <figcaption><strong>Figure {num}:</strong> {caption}</figcaption>
        </figure>
        """

    # ── FIGURE 1: 4-Tier Architecture SVG ────────────────────────────────────
    fig1_arch = """
    <figure class="fig">
      <svg viewBox="0 0 820 265" style="width:100%;background:#fcfcfd;border:1px solid #cbd5e1;border-radius:4px;" xmlns="http://www.w3.org/2000/svg">
        <defs><marker id="a1" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0 1 L10 5 L0 9z" fill="#334155"/></marker></defs>
        <text x="410" y="22" text-anchor="middle" font-family="Georgia,serif" font-size="12" font-weight="bold" fill="#0f172a">SWARM-X Four-Tier Offline Digital Twin Architecture</text>
        <rect x="18" y="40" width="170" height="202" rx="5" fill="#eff6ff" stroke="#1d4ed8" stroke-width="1.3"/>
        <text x="103" y="58" text-anchor="middle" font-family="Georgia,serif" font-size="10.5" font-weight="bold" fill="#1e3a8a">1. Offline Web Suite</text>
        <text x="103" y="72" text-anchor="middle" font-family="Consolas,monospace" font-size="8.5" fill="#475569">0 External CDNs</text>
        <rect x="30" y="84" width="146" height="23" rx="3" fill="#fff" stroke="#93c5fd"/><text x="103" y="99" text-anchor="middle" font-family="Georgia,serif" font-size="9" fill="#0f172a">/ Live Operations (3D/2D)</text>
        <rect x="30" y="113" width="146" height="23" rx="3" fill="#fff" stroke="#93c5fd"/><text x="103" y="128" text-anchor="middle" font-family="Georgia,serif" font-size="9" fill="#0f172a">/map-builder (3 Modes)</text>
        <rect x="30" y="142" width="146" height="23" rx="3" fill="#fff" stroke="#93c5fd"/><text x="103" y="157" text-anchor="middle" font-family="Georgia,serif" font-size="9" fill="#0f172a">/analytics &amp; Replay Lab</text>
        <rect x="30" y="171" width="146" height="23" rx="3" fill="#fff" stroke="#93c5fd"/><text x="103" y="186" text-anchor="middle" font-family="Georgia,serif" font-size="9" fill="#0f172a">/mobile &amp; /api/report</text>
        <text x="103" y="218" text-anchor="middle" font-family="Consolas,monospace" font-size="8.2" fill="#1e40af">swarmx_3d.js · swarmx.css</text>
        <text x="103" y="232" text-anchor="middle" font-family="Consolas,monospace" font-size="8" fill="#475569">Whiteboard · Co-Op Cockpit</text>

        <rect x="224" y="40" width="178" height="202" rx="5" fill="#f0fdf4" stroke="#15803d" stroke-width="1.3"/>
        <text x="313" y="58" text-anchor="middle" font-family="Georgia,serif" font-size="10.5" font-weight="bold" fill="#14532d">2. FastAPI Mission Bridge</text>
        <text x="313" y="72" text-anchor="middle" font-family="Consolas,monospace" font-size="8.5" fill="#475569">bridge/server.py + routers</text>
        <rect x="236" y="84" width="154" height="23" rx="3" fill="#fff" stroke="#86efac"/><text x="313" y="99" text-anchor="middle" font-family="Georgia,serif" font-size="9" fill="#0f172a">25 Hz Blind Sim Runtime</text>
        <rect x="236" y="113" width="154" height="23" rx="3" fill="#fff" stroke="#86efac"/><text x="313" y="128" text-anchor="middle" font-family="Georgia,serif" font-size="9" fill="#0f172a">Disasters · Drones · Care</text>
        <rect x="236" y="142" width="154" height="23" rx="3" fill="#fff" stroke="#86efac"/><text x="313" y="157" text-anchor="middle" font-family="Georgia,serif" font-size="9" fill="#0f172a">Fog-of-War &amp; Mesh Gossip</text>
        <rect x="236" y="171" width="154" height="23" rx="3" fill="#fff" stroke="#86efac"/><text x="313" y="186" text-anchor="middle" font-family="Georgia,serif" font-size="9" fill="#0f172a">SQLite WAL (swarmx.db)</text>
        <text x="313" y="218" text-anchor="middle" font-family="Consolas,monospace" font-size="8.2" fill="#166534">REST + WS /ws/state</text>
        <text x="313" y="232" text-anchor="middle" font-family="Consolas,monospace" font-size="8" fill="#475569">GZip + CORS Middleware</text>

        <rect x="438" y="40" width="174" height="96" rx="5" fill="#fefce8" stroke="#a16207" stroke-width="1.3"/>
        <text x="525" y="57" text-anchor="middle" font-family="Georgia,serif" font-size="10" font-weight="bold" fill="#713f12">3a. Autonomy &amp; Edge AI</text>
        <text x="525" y="74" text-anchor="middle" font-family="Georgia,serif" font-size="8.8" fill="#0f172a">Voronoi + A* · PPO Actor-Critic</text>
        <text x="525" y="89" text-anchor="middle" font-family="Georgia,serif" font-size="8.8" fill="#0f172a">CBF Safety Shield · Auctions</text>
        <text x="525" y="104" text-anchor="middle" font-family="Georgia,serif" font-size="8.8" fill="#0f172a">Ollama gemma3:4b ($0.00)</text>
        <text x="525" y="122" text-anchor="middle" font-family="Consolas,monospace" font-size="8.2" fill="#854d0e">ai/*.py + plugins/</text>

        <rect x="438" y="146" width="174" height="96" rx="5" fill="#faf5ff" stroke="#7e22ce" stroke-width="1.3"/>
        <text x="525" y="163" text-anchor="middle" font-family="Georgia,serif" font-size="10" font-weight="bold" fill="#581c87">3b. 3-Mode World Gen</text>
        <text x="525" y="180" text-anchor="middle" font-family="Georgia,serif" font-size="8.8" fill="#0f172a">Buildings (1-4F, 30-130m)</text>
        <text x="525" y="195" text-anchor="middle" font-family="Georgia,serif" font-size="8.8" fill="#0f172a">Outdoor Biomes (120m)</text>
        <text x="525" y="210" text-anchor="middle" font-family="Georgia,serif" font-size="8.8" fill="#0f172a">Mega City (1-5 km)</text>
        <text x="525" y="228" text-anchor="middle" font-family="Consolas,monospace" font-size="8.2" fill="#6b21a8">mapping/*.py + LiDAR</text>

        <rect x="646" y="40" width="156" height="202" rx="5" fill="#fff7ed" stroke="#c2410c" stroke-width="1.3"/>
        <text x="724" y="58" text-anchor="middle" font-family="Georgia,serif" font-size="10.5" font-weight="bold" fill="#7c2d12">4. NVIDIA Isaac Sim</text>
        <text x="724" y="72" text-anchor="middle" font-family="Consolas,monospace" font-size="8.5" fill="#475569">RTX 5060 Ti (16GB)</text>
        <rect x="656" y="86" width="136" height="44" rx="3" fill="#fff" stroke="#fdba74"/>
        <text x="724" y="102" text-anchor="middle" font-family="Georgia,serif" font-size="9" font-weight="bold" fill="#0f172a">Live RTX 3D</text>
        <text x="724" y="115" text-anchor="middle" font-family="Georgia,serif" font-size="8.2" fill="#475569">DLSS Balanced · 6 Cams</text>
        <text x="724" y="125" text-anchor="middle" font-family="Georgia,serif" font-size="8.2" fill="#475569">F1-F4 Live Isolation</text>
        <rect x="656" y="140" width="136" height="52" rx="3" fill="#fff" stroke="#fdba74"/>
        <text x="724" y="156" text-anchor="middle" font-family="Georgia,serif" font-size="9" font-weight="bold" fill="#0f172a">Path-Traced Cinema</text>
        <text x="724" y="169" text-anchor="middle" font-family="Georgia,serif" font-size="8.2" fill="#475569">1080p · 128 SPP · 8 Bnc</text>
        <text x="724" y="180" text-anchor="middle" font-family="Georgia,serif" font-size="8.2" fill="#475569">OptiX Denoiser + H.264</text>
        <text x="724" y="214" text-anchor="middle" font-family="Consolas,monospace" font-size="8" fill="#9a3412">run_isaac_3d.py</text>
        <text x="724" y="228" text-anchor="middle" font-family="Consolas,monospace" font-size="8" fill="#9a3412">replay_isaac_3d.py</text>

        <line x1="188" y1="140" x2="221" y2="140" stroke="#334155" stroke-width="1.5" marker-end="url(#a1)" marker-start="url(#a1)"/>
        <line x1="402" y1="90" x2="435" y2="90" stroke="#334155" stroke-width="1.5" marker-end="url(#a1)" marker-start="url(#a1)"/>
        <line x1="402" y1="194" x2="435" y2="194" stroke="#334155" stroke-width="1.5" marker-end="url(#a1)" marker-start="url(#a1)"/>
        <line x1="612" y1="140" x2="643" y2="140" stroke="#334155" stroke-width="1.5" marker-end="url(#a1)" marker-start="url(#a1)"/>
      </svg>
      <figcaption><strong>Figure 1:</strong> SWARM-X four-tier modular architecture connecting offline zero-CDN web command dashboards, the FastAPI simulation bridge, local Edge AI/planners, 3-mode procedural world generators, and NVIDIA Isaac Sim 6.2.0 RTX.</figcaption>
    </figure>
    """

    # ── FIGURE 2: 25 Hz Real-Time Tick Pipeline SVG ──────────────────────────
    fig2_loop = """
    <figure class="fig">
      <svg viewBox="0 0 820 138" style="width:100%;background:#fcfcfd;border:1px solid #cbd5e1;border-radius:4px;" xmlns="http://www.w3.org/2000/svg">
        <defs><marker id="a2" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 1 L10 5 L0 9z" fill="#1e3a8a"/></marker></defs>
        <text x="410" y="19" text-anchor="middle" font-family="Georgia,serif" font-size="11" font-weight="bold" fill="#0f172a">Single Simulation Tick Execution Pipeline (25 Hz / dt = 0.085 s)</text>

        <rect x="14" y="34" width="112" height="50" rx="4" fill="#eff6ff" stroke="#2563eb"/>
        <text x="70" y="54" text-anchor="middle" font-family="Georgia,serif" font-size="9" font-weight="bold" fill="#1e3a8a">1. 2D LiDAR</text>
        <text x="70" y="69" text-anchor="middle" font-family="Georgia,serif" font-size="8" fill="#334155">Vectorized Rays</text>

        <rect x="146" y="34" width="112" height="50" rx="4" fill="#f0fdf4" stroke="#16a34a"/>
        <text x="202" y="54" text-anchor="middle" font-family="Georgia,serif" font-size="9" font-weight="bold" fill="#14532d">2. Grid &amp; Gossip</text>
        <text x="202" y="69" text-anchor="middle" font-family="Georgia,serif" font-size="8" fill="#334155">Wall-Occluded Merge</text>

        <rect x="278" y="34" width="118" height="50" rx="4" fill="#fefce8" stroke="#ca8a04"/>
        <text x="337" y="54" text-anchor="middle" font-family="Georgia,serif" font-size="9" font-weight="bold" fill="#713f12">3. Policy + A*</text>
        <text x="337" y="69" text-anchor="middle" font-family="Georgia,serif" font-size="8" fill="#334155">Voronoi / PPO / Bid</text>

        <rect x="416" y="34" width="118" height="50" rx="4" fill="#fef2f2" stroke="#dc2626"/>
        <text x="475" y="54" text-anchor="middle" font-family="Georgia,serif" font-size="9" font-weight="bold" fill="#7f1d1d">4. CBF Shield</text>
        <text x="475" y="69" text-anchor="middle" font-family="Georgia,serif" font-size="8" fill="#334155">h_dot + a*h &gt;= 0</text>

        <rect x="554" y="34" width="118" height="50" rx="4" fill="#faf5ff" stroke="#7e22ce"/>
        <text x="613" y="54" text-anchor="middle" font-family="Georgia,serif" font-size="9" font-weight="bold" fill="#581c87">5. World Engines</text>
        <text x="613" y="69" text-anchor="middle" font-family="Georgia,serif" font-size="8" fill="#334155">Disasters · UAV · Med</text>

        <rect x="692" y="34" width="114" height="50" rx="4" fill="#fff7ed" stroke="#ea580c"/>
        <text x="749" y="54" text-anchor="middle" font-family="Georgia,serif" font-size="9" font-weight="bold" fill="#7c2d12">6. Broadcast</text>
        <text x="749" y="69" text-anchor="middle" font-family="Georgia,serif" font-size="8" fill="#334155">WS + Isaac + Replay</text>

        <line x1="126" y1="59" x2="143" y2="59" stroke="#1e3a8a" stroke-width="1.4" marker-end="url(#a2)"/>
        <line x1="258" y1="59" x2="275" y2="59" stroke="#1e3a8a" stroke-width="1.4" marker-end="url(#a2)"/>
        <line x1="396" y1="59" x2="413" y2="59" stroke="#1e3a8a" stroke-width="1.4" marker-end="url(#a2)"/>
        <line x1="534" y1="59" x2="551" y2="59" stroke="#1e3a8a" stroke-width="1.4" marker-end="url(#a2)"/>
        <line x1="672" y1="59" x2="689" y2="59" stroke="#1e3a8a" stroke-width="1.4" marker-end="url(#a2)"/>

        <!-- Feedback arrow -->
        <path d="M 749 84 L 749 112 L 70 112 L 70 87" fill="none" stroke="#64748b" stroke-width="1.2" stroke-dasharray="4,3" marker-end="url(#a2)"/>
        <text x="410" y="126" text-anchor="middle" font-family="Georgia,serif" font-size="8.5" font-style="italic" fill="#475569">Closed-loop state update: updated rover poses (x, y, yaw, floor), discovered occupancy grid, battery/foam/O2 &amp; survivor vitals feed next tick</text>
      </svg>
      <figcaption><strong>Figure 2:</strong> Deterministic 6-stage real-time tick pipeline executed inside <code>SwarmRuntime.step_once()</code>, guaranteeing strict fog-of-war separation between ground-truth physics and robot perception.</figcaption>
    </figure>
    """

    # ── FIGURE 6: Wall-Occluded Peer Gossip Diagram ──────────────────────────
    fig6_gossip = """
    <figure class="fig">
      <svg viewBox="0 0 760 175" style="width:96%;background:#fcfcfd;border:1px solid #cbd5e1;border-radius:4px;" xmlns="http://www.w3.org/2000/svg">
        <text x="380" y="20" text-anchor="middle" font-family="Georgia,serif" font-size="11" font-weight="bold" fill="#0f172a">Strict Fog-of-War &amp; Wall-Occluded Peer-to-Peer Map Gossip</text>
        <!-- Left panel: LOS Link -->
        <rect x="20" y="34" width="340" height="125" rx="4" fill="#f0fdf4" stroke="#86efac"/>
        <text x="190" y="51" text-anchor="middle" font-family="Georgia,serif" font-size="9.5" font-weight="bold" fill="#14532d">Clear Line-of-Sight (d &lt;= R_comm) -&gt; Map Merge</text>
        <circle cx="95" cy="105" r="34" fill="rgba(37,99,235,0.12)" stroke="#2563eb" stroke-dasharray="3,2"/>
        <circle cx="95" cy="105" r="8" fill="#2563eb"/><text x="95" y="132" text-anchor="middle" font-family="Consolas,monospace" font-size="8.5" fill="#1e3a8a">R0 (Scout)</text>
        <circle cx="285" cy="105" r="34" fill="rgba(16,185,129,0.14)" stroke="#059669" stroke-dasharray="3,2"/>
        <circle cx="285" cy="105" r="8" fill="#059669"/><text x="285" y="132" text-anchor="middle" font-family="Consolas,monospace" font-size="8.5" fill="#065f46">R4 (Medic)</text>
        <line x1="106" y1="105" x2="274" y2="105" stroke="#059669" stroke-width="2" stroke-dasharray="5,3"/>
        <text x="190" y="96" text-anchor="middle" font-family="Georgia,serif" font-size="8.5" font-weight="bold" fill="#15803d">Gossip Sync OK</text>
        <text x="190" y="148" text-anchor="middle" font-family="Consolas,monospace" font-size="8" fill="#334155">M_merged = M_R0 U M_R4 (Mesh Lift +18%)</text>

        <!-- Right panel: Wall Occluded -->
        <rect x="400" y="34" width="340" height="125" rx="4" fill="#fef2f2" stroke="#fca5a5"/>
        <text x="570" y="51" text-anchor="middle" font-family="Georgia,serif" font-size="9.5" font-weight="bold" fill="#7f1d1d">Solid Wall / Radio Jammer -&gt; Link Blocked</text>
        <circle cx="475" cy="105" r="8" fill="#2563eb"/><text x="475" y="132" text-anchor="middle" font-family="Consolas,monospace" font-size="8.5" fill="#1e3a8a">R1 (Mapper)</text>
        <rect x="564" y="64" width="12" height="72" fill="#334155" stroke="#0f172a"/>
        <text x="570" y="148" text-anchor="middle" font-family="Georgia,serif" font-size="8" fill="#7f1d1d">Concrete Wall / Jam Zone blocks RF</text>
        <circle cx="665" cy="105" r="8" fill="#d97706"/><text x="665" y="132" text-anchor="middle" font-family="Consolas,monospace" font-size="8.5" fill="#92400e">R7 (Tech)</text>
        <line x1="486" y1="105" x2="562" y2="105" stroke="#dc2626" stroke-width="1.8" stroke-dasharray="3,3"/>
        <text x="524" y="96" text-anchor="middle" font-family="Georgia,serif" font-size="8.5" font-weight="bold" fill="#dc2626">BLOCKED X</text>
      </svg>
      <figcaption><strong>Figure 6:</strong> Peer-to-peer gossip topology in <code>mapping/comms_manager.py</code>. Robots exchange discovered occupancy cells only when within <code>comms_radius_m</code>, outside radio jamming dead-zones, and unobstructed by solid walls.</figcaption>
    </figure>
    """

    # ── FIGURE 7: CBF Safety Shield Geometry SVG ─────────────────────────────
    fig7_cbf = """
    <figure class="fig">
      <svg viewBox="0 0 760 185" style="width:96%;background:#fcfcfd;border:1px solid #cbd5e1;border-radius:4px;" xmlns="http://www.w3.org/2000/svg">
        <defs><marker id="a7" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 1 L10 5 L0 9z" fill="#dc2626"/></marker>
        <marker id="a7g" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 1 L10 5 L0 9z" fill="#15803d"/></marker></defs>
        <text x="380" y="20" text-anchor="middle" font-family="Georgia,serif" font-size="11" font-weight="bold" fill="#0f172a">Control Barrier Function (CBF) Safety Shield Projection (ai/safety_shield.py)</text>

        <!-- Hazard / Obstacle -->
        <circle cx="520" cy="108" r="56" fill="rgba(239,68,68,0.14)" stroke="#dc2626" stroke-width="1.5" stroke-dasharray="5,3"/>
        <circle cx="520" cy="108" r="24" fill="rgba(249,115,22,0.45)" stroke="#ea580c" stroke-width="1.5"/>
        <text x="520" y="111" text-anchor="middle" font-family="Georgia,serif" font-size="8.5" font-weight="bold" fill="#7c2d12">HAZARD</text>
        <text x="520" y="176" text-anchor="middle" font-family="Consolas,monospace" font-size="8.2" fill="#991b1b">Unsafe Set: h(x) = d - r_safe &lt; 0</text>

        <!-- Rover approaching -->
        <circle cx="330" cy="108" r="11" fill="#2563eb" stroke="#0f172a" stroke-width="1.2"/>
        <text x="330" y="132" text-anchor="middle" font-family="Consolas,monospace" font-size="8.5" fill="#1e3a8a">Rover i</text>

        <!-- Unsafe Desired Vector -->
        <line x1="342" y1="108" x2="455" y2="108" stroke="#dc2626" stroke-width="2" stroke-dasharray="4,2" marker-end="url(#a7)"/>
        <text x="400" y="100" text-anchor="middle" font-family="Georgia,serif" font-size="8.5" fill="#dc2626">Nominal v_des (Unsafe)</text>

        <!-- Safe Projected Vector -->
        <line x1="337" y1="99" x2="412" y2="54" stroke="#15803d" stroke-width="2.4" marker-end="url(#a7g)"/>
        <text x="355" y="54" text-anchor="middle" font-family="Georgia,serif" font-size="8.8" font-weight="bold" fill="#15803d">CBF Safe (v_safe, w_safe)</text>

        <!-- Left Legend Box -->
        <rect x="22" y="38" width="245" height="128" rx="4" fill="#f8fafc" stroke="#cbd5e1"/>
        <text x="34" y="56" font-family="Georgia,serif" font-size="9.5" font-weight="bold" fill="#0f172a">Barrier Invariance Rules:</text>
        <text x="34" y="74" font-family="Georgia,serif" font-size="8.6" fill="#1e293b">1. Barrier: h(x) = dist - r_safe</text>
        <text x="34" y="91" font-family="Georgia,serif" font-size="8.6" fill="#1e293b">2. Condition: h_dot + alpha * h &gt;= 0</text>
        <text x="34" y="108" font-family="Georgia,serif" font-size="8.6" fill="#1e293b">3. If h &lt;= 0: v_safe &lt;= 0.0 (Hard Stop)</text>
        <text x="34" y="125" font-family="Georgia,serif" font-size="8.6" fill="#1e293b">4. Tangential steer w_safe deflects</text>
        <text x="34" y="140" font-family="Georgia,serif" font-size="8.6" fill="#1e293b">   around walls, peers, DYN &amp; fires.</text>
        <text x="34" y="156" font-family="Consolas,monospace" font-size="8" fill="#15803d">Verified by unit test in suite #5</text>
      </svg>
      <figcaption><strong>Figure 7:</strong> Geometric projection of the Control Barrier Function (CBF) safety filter. Nominal velocities violating forward invariance are clamped (strictly <code>v_safe &lt;= 0</code> when <code>h &lt;= 0</code>) and smoothly deflected tangentially.</figcaption>
    </figure>
    """

    # ── FIGURE 8: PPO Actor-Critic Neural Network SVG ────────────────────────
    fig8_ppo = """
    <figure class="fig">
      <svg viewBox="0 0 780 190" style="width:98%;background:#fcfcfd;border:1px solid #cbd5e1;border-radius:4px;" xmlns="http://www.w3.org/2000/svg">
        <text x="390" y="20" text-anchor="middle" font-family="Georgia,serif" font-size="11" font-weight="bold" fill="#0f172a">Clipped-Surrogate PPO Actor-Critic Network Architecture (ai/rl_policy.py)</text>

        <!-- Input Features -->
        <rect x="18" y="36" width="168" height="138" rx="4" fill="#eff6ff" stroke="#2563eb"/>
        <text x="102" y="52" text-anchor="middle" font-family="Georgia,serif" font-size="9.5" font-weight="bold" fill="#1e3a8a">8 Frontier Features (x)</text>
        <text x="28" y="68" font-family="Consolas,monospace" font-size="8" fill="#0f172a">1. inv_dist (1 / (1+d))</text>
        <text x="28" y="81" font-family="Consolas,monospace" font-size="8" fill="#0f172a">2. norm_info_gain</text>
        <text x="28" y="94" font-family="Consolas,monospace" font-size="8" fill="#0f172a">3. voronoi_dominance</text>
        <text x="28" y="107" font-family="Consolas,monospace" font-size="8" fill="#0f172a">4. teammate_separation</text>
        <text x="28" y="120" font-family="Consolas,monospace" font-size="8" fill="#0f172a">5. heading_alignment</text>
        <text x="28" y="133" font-family="Consolas,monospace" font-size="8" fill="#0f172a">6. obstacle_clearance</text>
        <text x="28" y="146" font-family="Consolas,monospace" font-size="8" fill="#0f172a">7. role_sensor_range</text>
        <text x="28" y="159" font-family="Consolas,monospace" font-size="8" fill="#0f172a">8. late_stage_progress</text>

        <!-- Hidden 1 -->
        <rect x="224" y="56" width="108" height="82" rx="4" fill="#f0fdf4" stroke="#16a34a"/>
        <text x="278" y="82" text-anchor="middle" font-family="Georgia,serif" font-size="9.5" font-weight="bold" fill="#14532d">Hidden 1</text>
        <text x="278" y="99" text-anchor="middle" font-family="Consolas,monospace" font-size="8.5" fill="#0f172a">Dense(8 -&gt; 24)</text>
        <text x="278" y="114" text-anchor="middle" font-family="Consolas,monospace" font-size="8.5" fill="#15803d">tanh(x W1 + b1)</text>

        <!-- Hidden 2 -->
        <rect x="368" y="56" width="108" height="82" rx="4" fill="#f0fdf4" stroke="#16a34a"/>
        <text x="422" y="82" text-anchor="middle" font-family="Georgia,serif" font-size="9.5" font-weight="bold" fill="#14532d">Hidden 2</text>
        <text x="422" y="99" text-anchor="middle" font-family="Consolas,monospace" font-size="8.5" fill="#0f172a">Dense(24 -&gt; 16)</text>
        <text x="422" y="114" text-anchor="middle" font-family="Consolas,monospace" font-size="8.5" fill="#15803d">tanh(h1 W2 + b2)</text>

        <!-- Actor Head -->
        <rect x="520" y="38" width="240" height="62" rx="4" fill="#fefce8" stroke="#ca8a04"/>
        <text x="640" y="55" text-anchor="middle" font-family="Georgia,serif" font-size="9.5" font-weight="bold" fill="#713f12">Actor Policy Head + Linear Skip</text>
        <text x="640" y="72" text-anchor="middle" font-family="Consolas,monospace" font-size="8.2" fill="#0f172a">score = (h2 W3 + b3) + (x . w_skip)</text>
        <text x="640" y="88" text-anchor="middle" font-family="Georgia,serif" font-size="8.2" fill="#854d0e">Softmax -&gt; Frontier Target Probability</text>

        <!-- Critic Head -->
        <rect x="520" y="112" width="240" height="62" rx="4" fill="#faf5ff" stroke="#7e22ce"/>
        <text x="640" y="129" text-anchor="middle" font-family="Georgia,serif" font-size="9.5" font-weight="bold" fill="#581c87">Critic Value Head V(s)</text>
        <text x="640" y="146" text-anchor="middle" font-family="Consolas,monospace" font-size="8.2" fill="#0f172a">V(s) = h2 . v_w + v_b (Persisted in .npz)</text>
        <text x="640" y="162" text-anchor="middle" font-family="Georgia,serif" font-size="8.2" fill="#6b21a8">Advantage A_t = R_t - V(s_t) · Clip eps=0.20</text>

        <!-- Connections -->
        <line x1="186" y1="97" x2="224" y2="97" stroke="#334155" stroke-width="1.5"/>
        <line x1="332" y1="97" x2="368" y2="97" stroke="#334155" stroke-width="1.5"/>
        <line x1="476" y1="84" x2="520" y2="68" stroke="#ca8a04" stroke-width="1.5"/>
        <line x1="476" y1="112" x2="520" y2="140" stroke="#7e22ce" stroke-width="1.5"/>
        <!-- Skip line -->
        <path d="M 102 36 L 102 27 L 640 27 L 640 38" fill="none" stroke="#2563eb" stroke-width="1.2" stroke-dasharray="4,2"/>
        <text x="370" y="25" text-anchor="middle" font-family="Consolas,monospace" font-size="7.8" fill="#1d4ed8">Prior Skip Connection (w_skip)</text>
      </svg>
      <figcaption><strong>Figure 8:</strong> Pure-NumPy Clipped-Surrogate PPO Actor-Critic network (<code>numpy-ppo-actor-critic</code>) with domain-informed skip priors and full actor+critic checkpoint persistence in <code>exports/rl_frontier_policy.npz</code>.</figcaption>
    </figure>
    """

    # ── FIGURE 9: Multi-Step Survivor Triage State Machine SVG ───────────────
    fig9_med = """
    <figure class="fig">
      <svg viewBox="0 0 780 132" style="width:98%;background:#fcfcfd;border:1px solid #cbd5e1;border-radius:4px;" xmlns="http://www.w3.org/2000/svg">
        <defs><marker id="a9" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 1 L10 5 L0 9z" fill="#0f172a"/></marker></defs>
        <text x="390" y="19" text-anchor="middle" font-family="Georgia,serif" font-size="11" font-weight="bold" fill="#0f172a">Cooperative Multi-Step Survivor Triage &amp; Extraction State Machine</text>

        <rect x="14" y="42" width="118" height="46" rx="4" fill="#f1f5f9" stroke="#64748b"/>
        <text x="73" y="61" text-anchor="middle" font-family="Georgia,serif" font-size="9" font-weight="bold" fill="#334155">1. HIDDEN</text>
        <text x="73" y="76" text-anchor="middle" font-family="Georgia,serif" font-size="7.8" fill="#475569">Unknown in Fog</text>

        <rect x="160" y="42" width="134" height="46" rx="4" fill="#ecfdf5" stroke="#10b981"/>
        <text x="227" y="61" text-anchor="middle" font-family="Georgia,serif" font-size="9" font-weight="bold" fill="#065f46">2. DISCOVERED</text>
        <text x="227" y="76" text-anchor="middle" font-family="Georgia,serif" font-size="7.8" fill="#047857">LiDAR / UAV Thermal</text>

        <rect x="322" y="34" width="150" height="62" rx="4" fill="#fef2f2" stroke="#dc2626"/>
        <text x="397" y="51" text-anchor="middle" font-family="Georgia,serif" font-size="8.8" font-weight="bold" fill="#991b1b">3. STABILIZATION</text>
        <text x="397" y="65" text-anchor="middle" font-family="Georgia,serif" font-size="7.8" fill="#7f1d1d">Tech: Cut Rubble</text>
        <text x="397" y="78" text-anchor="middle" font-family="Georgia,serif" font-size="7.8" fill="#7f1d1d">Scout: O2 Mask · Med: Triage</text>

        <rect x="500" y="42" width="128" height="46" rx="4" fill="#fefce8" stroke="#d97706"/>
        <text x="564" y="61" text-anchor="middle" font-family="Georgia,serif" font-size="9" font-weight="bold" fill="#92400e">4. EXTRACTION</text>
        <text x="564" y="76" text-anchor="middle" font-family="Georgia,serif" font-size="7.8" fill="#b45309">A* Route to Bay</text>

        <rect x="656" y="42" width="110" height="46" rx="4" fill="#dcfce7" stroke="#15803d" stroke-width="1.5"/>
        <text x="711" y="61" text-anchor="middle" font-family="Georgia,serif" font-size="9" font-weight="bold" fill="#14532d">5. RESCUED</text>
        <text x="711" y="76" text-anchor="middle" font-family="Georgia,serif" font-size="7.8" fill="#166534">Safe in Command</text>

        <line x1="132" y1="65" x2="157" y2="65" stroke="#0f172a" stroke-width="1.4" marker-end="url(#a9)"/>
        <line x1="294" y1="65" x2="319" y2="65" stroke="#0f172a" stroke-width="1.4" marker-end="url(#a9)"/>
        <line x1="472" y1="65" x2="497" y2="65" stroke="#0f172a" stroke-width="1.4" marker-end="url(#a9)"/>
        <line x1="628" y1="65" x2="653" y2="65" stroke="#0f172a" stroke-width="1.4" marker-end="url(#a9)"/>
        <text x="390" y="118" text-anchor="middle" font-family="Georgia,serif" font-size="8.2" font-style="italic" fill="#475569">Vitals (O2%, BPM, Health%) evolve every tick; [GREEN] mobile victims walk out behind any rover without waiting for a Medic.</text>
      </svg>
      <figcaption><strong>Figure 9:</strong> Cooperative multi-step rescue lifecycle implemented in <code>bridge/survivor_care.py</code> and orchestrated across Tech, Scout, Medic, and UAV roles.</figcaption>
    </figure>
    """

    # ── FIGURE 10: Local Edge GenAI Pipeline SVG ─────────────────────────────
    fig10_ai = """
    <figure class="fig">
      <svg viewBox="0 0 760 155" style="width:96%;background:#fcfcfd;border:1px solid #cbd5e1;border-radius:4px;" xmlns="http://www.w3.org/2000/svg">
        <defs><marker id="a10" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 1 L10 5 L0 9z" fill="#334155"/></marker></defs>
        <text x="380" y="20" text-anchor="middle" font-family="Georgia,serif" font-size="11" font-weight="bold" fill="#0f172a">Zero-Cost ($0.00) Local Edge GenAI Pipeline with Deterministic Fallback</text>

        <rect x="18" y="46" width="152" height="78" rx="4" fill="#eff6ff" stroke="#2563eb"/>
        <text x="94" y="65" text-anchor="middle" font-family="Georgia,serif" font-size="9" font-weight="bold" fill="#1e3a8a">Operator / Telemetry</text>
        <text x="94" y="81" text-anchor="middle" font-family="Georgia,serif" font-size="8" fill="#334155">EN/FR Voice or Text</text>
        <text x="94" y="95" text-anchor="middle" font-family="Georgia,serif" font-size="8" fill="#334155">Mission Black-Box Log</text>
        <text x="94" y="109" text-anchor="middle" font-family="Georgia,serif" font-size="8" fill="#334155">Uploaded Disaster Photo</text>

        <rect x="212" y="34" width="232" height="46" rx="4" fill="#f0fdf4" stroke="#16a34a"/>
        <text x="328" y="52" text-anchor="middle" font-family="Georgia,serif" font-size="9" font-weight="bold" fill="#14532d">Primary: Local Ollama (gemma3:4b)</text>
        <text x="328" y="68" text-anchor="middle" font-family="Consolas,monospace" font-size="8" fill="#166534">JSON-Schema Constrained · $0.00 Local GPU</text>

        <rect x="212" y="94" width="232" height="46" rx="4" fill="#fefce8" stroke="#ca8a04"/>
        <text x="328" y="112" text-anchor="middle" font-family="Georgia,serif" font-size="9" font-weight="bold" fill="#713f12">Fallback: Deterministic Edge Engine</text>
        <text x="328" y="128" text-anchor="middle" font-family="Consolas,monospace" font-size="8" fill="#854d0e">&lt; 2 ms · Regex Parser + OpenCV Stage-1</text>

        <rect x="492" y="46" width="248" height="78" rx="4" fill="#faf5ff" stroke="#7e22ce"/>
        <text x="616" y="65" text-anchor="middle" font-family="Georgia,serif" font-size="9" font-weight="bold" fill="#581c87">Validated Structured Actions</text>
        <text x="616" y="82" text-anchor="middle" font-family="Consolas,monospace" font-size="8" fill="#0f172a">CommanderDirective (Sector / Recall / No-Go)</text>
        <text x="616" y="97" text-anchor="middle" font-family="Consolas,monospace" font-size="8" fill="#0f172a">Root-Cause Coach + 1-Click Fix Buttons</text>
        <text x="616" y="112" text-anchor="middle" font-family="Consolas,monospace" font-size="8" fill="#0f172a">Photo Triage Summary + Recommended Unit</text>

        <line x1="170" y1="74" x2="209" y2="58" stroke="#16a34a" stroke-width="1.5" marker-end="url(#a10)"/>
        <line x1="170" y1="96" x2="209" y2="115" stroke="#ca8a04" stroke-width="1.5" stroke-dasharray="4,2" marker-end="url(#a10)"/>
        <line x1="444" y1="58" x2="489" y2="74" stroke="#16a34a" stroke-width="1.5" marker-end="url(#a10)"/>
        <line x1="444" y1="115" x2="489" y2="96" stroke="#ca8a04" stroke-width="1.5" stroke-dasharray="4,2" marker-end="url(#a10)"/>
      </svg>
      <figcaption><strong>Figure 10:</strong> Dual-path local Edge AI architecture ensuring zero cloud dependencies, zero API cost, schema-safe JSON outputs, and instant graceful degradation when Ollama is disabled or offline.</figcaption>
    </figure>
    """

    # ── FIGURE 14: Benchmarks & Storage Hygiene SVG ──────────────────────────
    fig14_bench = """
    <figure class="fig">
      <svg viewBox="0 0 780 205" style="width:98%;background:#fcfcfd;border:1px solid #cbd5e1;border-radius:4px;" xmlns="http://www.w3.org/2000/svg">
        <text x="390" y="20" text-anchor="middle" font-family="Georgia,serif" font-size="11.5" font-weight="bold" fill="#0f172a">Verified Multi-Scale Grid Scaling &amp; Workspace Hygiene Metrics</text>

        <text x="195" y="42" text-anchor="middle" font-family="Georgia,serif" font-size="9.5" font-weight="bold" fill="#334155">Adaptive Grid Cells (OOM Guard &lt;= 512)</text>
        <text x="18" y="72" font-family="Georgia,serif" font-size="9" fill="#0f172a">Building (30 m)</text>
        <rect x="132" y="61" width="134" height="15" fill="#2563eb"/><text x="272" y="72" font-family="Consolas,monospace" font-size="8.5" fill="#0f172a">134×134 (0.25m)</text>
        <text x="18" y="100" font-family="Georgia,serif" font-size="9" fill="#0f172a">Terrain (120 m)</text>
        <rect x="132" y="89" width="190" height="15" fill="#059669"/><text x="328" y="100" font-family="Consolas,monospace" font-size="8.5" fill="#0f172a">190×190 (0.65m)</text>
        <text x="18" y="128" font-family="Georgia,serif" font-size="9" fill="#0f172a">Mega City (5 km)</text>
        <rect x="132" y="117" width="140" height="15" fill="#d97706"/><text x="278" y="128" font-family="Consolas,monospace" font-size="8.5" fill="#0f172a">140×140 (35.7m)</text>
        <text x="18" y="156" font-family="Georgia,serif" font-size="9" fill="#0f172a">5 km 30-Step Cov</text>
        <rect x="132" y="145" width="158" height="15" fill="#7c3aed"/><text x="296" y="156" font-family="Consolas,monospace" font-size="8.5" fill="#5b21b6" font-weight="bold">39.63% (~3.2 km)</text>
        <text x="18" y="186" font-family="Georgia,serif" font-size="8.2" fill="#475569">Substep cap (&lt;=32) eliminates 5 km physics freezes.</text>

        <line x1="448" y1="36" x2="448" y2="192" stroke="#cbd5e1" stroke-dasharray="3,3"/>

        <text x="614" y="42" text-anchor="middle" font-family="Georgia,serif" font-size="9.5" font-weight="bold" fill="#334155">clean_swarmx.bat Disk Footprint</text>
        <text x="468" y="78" font-family="Georgia,serif" font-size="9.2" fill="#0f172a">Before</text>
        <rect x="524" y="65" width="210" height="19" fill="#dc2626"/><text x="532" y="79" font-family="Consolas,monospace" font-size="9" fill="#fff" font-weight="bold">348.48 MB</text>
        <text x="468" y="114" font-family="Georgia,serif" font-size="9.2" fill="#0f172a">After</text>
        <rect x="524" y="101" width="16" height="19" fill="#16a34a"/><text x="546" y="115" font-family="Consolas,monospace" font-size="9.2" fill="#15803d" font-weight="bold">18.89 MB (-94.6%)</text>
        <text x="468" y="148" font-family="Georgia,serif" font-size="8.5" fill="#334155">Automated Suite: 5/5 Modules PASS (100%)</text>
        <text x="468" y="164" font-family="Georgia,serif" font-size="8.5" fill="#334155">External Web CDNs: 0 (100% Offline)</text>
        <text x="468" y="180" font-family="Georgia,serif" font-size="8.5" fill="#334155">Local GenAI Token Cost: $0.00</text>
      </svg>
      <figcaption><strong>Figure 14:</strong> Empirical performance benchmarks across 30 m–5 km scales (left) and safe automated disk reclamation via <code>clean_swarmx.bat</code> preserving all code, assets, and SQLite persistence (right).</figcaption>
    </figure>
    """

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<title>SWARM-X Comprehensive Technical Report</title>
<style>
  @page {{
    size: A4 portrait;
    margin: 18mm 17mm 19mm 17mm;
    @top-left {{
      content: "SWARM-X: Autonomous Multi-Robot Search-and-Rescue Digital Twin";
      font-family: Georgia, "Times New Roman", serif;
      font-size: 8.2pt;
      color: #475569;
      border-bottom: 0.5pt solid #cbd5e1;
      padding-bottom: 3pt;
    }}
    @top-right {{
      content: "Technical Monograph";
      font-family: Georgia, "Times New Roman", serif;
      font-size: 8.2pt;
      font-style: italic;
      color: #475569;
      border-bottom: 0.5pt solid #cbd5e1;
      padding-bottom: 3pt;
    }}
    @bottom-center {{
      content: "— " counter(page) " —";
      font-family: Georgia, "Times New Roman", serif;
      font-size: 8.8pt;
      color: #334155;
    }}
  }}
  @page :first {{
    @top-left {{ content: none; }}
    @top-right {{ content: none; }}
  }}

  body {{
    font-family: "Computer Modern Serif", Georgia, "Cambria", "Times New Roman", serif;
    font-size: 9.8pt;
    line-height: 1.46;
    color: #111827;
    margin: 0;
    padding: 0;
    text-align: justify;
    hyphens: auto;
  }}

  .title-block {{
    text-align: center;
    border-top: 2.4pt solid #0f172a;
    border-bottom: 1.2pt solid #0f172a;
    padding: 14pt 8pt 12pt 8pt;
    margin-bottom: 12pt;
  }}
  .title-block h1 {{
    font-size: 18.5pt;
    line-height: 1.22;
    margin: 0 0 6pt 0;
    color: #0f172a;
    font-weight: 700;
  }}
  .title-block .subtitle {{
    font-size: 10.8pt;
    font-style: italic;
    color: #334155;
    margin: 0 0 9pt 0;
  }}
  .title-block .meta {{
    font-size: 8.9pt;
    color: #1e293b;
    line-height: 1.45;
  }}

  .abstract-box {{
    background: #f8fafc;
    border-left: 2.5pt solid #1e3a8a;
    border: 0.5pt solid #cbd5e1;
    border-left-width: 2.8pt;
    border-left-color: #1e3a8a;
    padding: 9pt 12pt;
    margin: 8pt 4pt 12pt 4pt;
    font-size: 9.1pt;
  }}
  .abstract-box .abs-title {{
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.6pt;
    font-size: 8.8pt;
    color: #1e3a8a;
    margin-bottom: 4pt;
  }}
  .keywords {{ margin-top: 5pt; font-size: 8.6pt; color: #334155; }}

  .toc {{
    border: 0.6pt solid #cbd5e1;
    background: #ffffff;
    padding: 8pt 11pt;
    margin-bottom: 12pt;
    font-size: 8.9pt;
    columns: 2;
    column-gap: 16pt;
  }}
  .toc-title {{
    font-weight: 700;
    font-size: 9.8pt;
    margin-bottom: 4pt;
    column-span: all;
    border-bottom: 0.5pt solid #cbd5e1;
    padding-bottom: 3pt;
    color: #0f172a;
  }}
  .toc div {{ margin: 2pt 0; }}

  h2 {{
    font-size: 12.6pt;
    color: #0f172a;
    border-bottom: 0.8pt solid #334155;
    padding-bottom: 2.5pt;
    margin: 14pt 0 6pt 0;
    page-break-after: avoid;
  }}
  h3 {{
    font-size: 10.4pt;
    color: #1e293b;
    margin: 9pt 0 3.5pt 0;
    page-break-after: avoid;
  }}
  p {{ margin: 0 0 6.5pt 0; }}
  ul, ol {{ margin: 0 0 7pt 0; padding-left: 15pt; }}
  li {{ margin-bottom: 2.5pt; }}

  code {{
    font-family: Consolas, "Courier New", monospace;
    font-size: 8.3pt;
    background: #f1f5f9;
    padding: 0.5pt 2.5pt;
    border-radius: 2pt;
    color: #0f172a;
  }}
  pre {{
    font-family: Consolas, "Courier New", monospace;
    font-size: 8.1pt;
    background: #f8fafc;
    border: 0.6pt solid #cbd5e1;
    border-left: 2.4pt solid #1e3a8a;
    padding: 6.5pt 9pt;
    margin: 5pt 0 9pt 0;
    line-height: 1.38;
    white-space: pre-wrap;
    page-break-inside: avoid;
  }}

  .eq-row {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    background: #fafafa;
    border-top: 0.4pt solid #e2e8f0;
    border-bottom: 0.4pt solid #e2e8f0;
    padding: 5.5pt 9pt;
    margin: 5.5pt 0 7.5pt 0;
    page-break-inside: avoid;
  }}
  .eq-body {{
    flex: 1;
    text-align: center;
    font-family: "Cambria Math", Georgia, serif;
    font-size: 10pt;
    font-style: italic;
    color: #0f172a;
  }}
  .eq-num {{ font-size: 9pt; color: #334155; margin-left: 8pt; }}

  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 6pt 0 10pt 0;
    font-size: 8.4pt;
    page-break-inside: avoid;
  }}
  thead tr {{
    border-top: 1.3pt solid #0f172a;
    border-bottom: 0.8pt solid #0f172a;
    background: #f8fafc;
  }}
  tbody tr:last-child {{ border-bottom: 1.3pt solid #0f172a; }}
  th, td {{
    padding: 4pt 5.5pt;
    text-align: left;
    vertical-align: top;
    border-bottom: 0.35pt solid #e2e8f0;
  }}
  th {{ font-weight: 700; color: #0f172a; }}

  figure.fig {{
    margin: 8pt 0 11pt 0;
    text-align: center;
    page-break-inside: avoid;
  }}
  figure.fig img {{
    border: 0.7pt solid #94a3b8;
    border-radius: 3pt;
    box-shadow: 0 2pt 6pt rgba(15, 23, 42, 0.14);
    max-height: 235pt;
    object-fit: contain;
    background: #0b1120;
  }}
  figure.fig figcaption {{
    font-size: 8.3pt;
    color: #334155;
    margin-top: 3.5pt;
    text-align: left;
    padding: 0 3pt;
  }}

  .two-col {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 9pt;
    margin: 6pt 0 9pt 0;
    page-break-inside: avoid;
  }}
  .note-box {{
    background: #f8fafc;
    border: 0.6pt solid #cbd5e1;
    border-top: 2pt solid #1e3a8a;
    padding: 6.5pt 8.5pt;
    font-size: 8.6pt;
  }}
  .theorem-box {{
    background: #fefce8;
    border: 0.6pt solid #fde047;
    border-left: 2.5pt solid #ca8a04;
    padding: 6.5pt 9pt;
    margin: 6pt 0 9pt 0;
    font-size: 8.8pt;
    page-break-inside: avoid;
  }}
  .page-break {{ page-break-before: always; }}
</style>
</head>
<body>

<!-- ==================== COVER & ABSTRACT ==================== -->
<div class="title-block">
  <h1>SWARM-X: An Offline Autonomous Multi-Robot Search-and-Rescue Digital Twin with Local Edge GenAI and NVIDIA Isaac Sim RTX</h1>
  <div class="subtitle">Complete Technical Monograph: System Architecture, Mathematical Formulations, Multi-Scale World Generation, Edge AI, RTX Visualization &amp; Operations Manual</div>
  <div class="meta">
    <strong>Core Stack:</strong> Python 3 · FastAPI · WebSockets · Vectorized NumPy · OpenCV · SQLite WAL · Ollama (<code>gemma3:4b</code>) · NVIDIA Isaac Sim 6.2.0<br/>
    <strong>Target Hardware:</strong> Windows Workstation · NVIDIA GeForce RTX 5060 Ti (16 GB VRAM) · 100% Offline Zero-CDN Web Suite
  </div>
</div>

<div class="abstract-box">
  <div class="abs-title">Abstract</div>
  In real-world earthquakes, structural collapses, aircraft crashes, subterranean cave rescues, and urban floods, autonomous first-responder teams operate inside completely unknown, GPS-denied environments without cloud internet connectivity. <strong>SWARM-X</strong> is a comprehensive, 100% offline multi-robot search-and-rescue (SAR) digital twin engineered to bridge blind decentralized autonomy, zero-cost local Edge Generative AI (<code>$0.00</code> via Ollama <code>gemma3:4b</code>), and photorealistic NVIDIA Isaac Sim 6.2.0 RTX visualization. The platform supports three distinct procedural scales — <strong>1–4 floor indoor buildings (30 m – 130 m)</strong>, <strong>120 m organic/outdoor disaster biomes</strong>, and <strong>1 km – 5 km Mega City urban districts</strong> — while enforcing strict fog-of-war discovery from a single exterior Command Bay entrance. A heterogeneous fleet of up to 16 ground rovers (Quadruped Scouts, LiDAR Mappers, Tracked Medics, Firefighting Techs) and 0–6 Air-Ground Micro-Drones coordinates via wall-occluded peer-to-peer map gossip, Voronoi information-gain frontier partitioning, inflated grid A*, a Clipped-Surrogate PPO Actor-Critic policy, Contract-Net task auctions, and a mathematically verified Control Barrier Function (CBF) safety shield. Beyond real-time browser and RTX 3D operations, SWARM-X includes an offline 1080p 128-SPP Path-Traced MP4 cinema renderer, embedded SQLite WAL persistence, printable 1-page incident reports, and a 5-suite automated regression test harness passing 100%.
  <div class="keywords"><strong>Keywords:</strong> Blind Multi-Robot SLAM, Search-and-Rescue Digital Twin, Control Barrier Functions, PPO Actor-Critic, Voronoi Frontier Exploration, Local Edge GenAI, NVIDIA Isaac Sim RTX, Path Tracing.</div>
</div>

<div class="toc">
  <div class="toc-title">Table of Contents</div>
  <div><strong>1.</strong> Problem Statement, Motivation &amp; Glossary</div>
  <div><strong>2.</strong> End-to-End System Architecture &amp; 25 Hz Loop</div>
  <div><strong>3.</strong> Three Procedural Environment Modes (30 m – 5 km)</div>
  <div><strong>4.</strong> Blind Perception, Adaptive Grids &amp; Peer Gossip</div>
  <div><strong>5.</strong> Mathematical Formulations &amp; Swarm Autonomy</div>
  <div><strong>6.</strong> Heterogeneous Fleet, Drones &amp; Survivor Care</div>
  <div><strong>7.</strong> Living Disasters, Crowd, Logistics &amp; Memory</div>
  <div><strong>8.</strong> Zero-Cost Local Edge GenAI (Ollama) &amp; Vision</div>
  <div><strong>9.</strong> NVIDIA Isaac Sim RTX &amp; Path-Traced Cinema</div>
  <div><strong>10.</strong> Offline Zero-CDN Web Command Suite</div>
  <div><strong>11.</strong> REST/WebSocket API &amp; SQLite WAL Schema</div>
  <div><strong>12.</strong> Benchmarks, Verification &amp; Storage Hygiene</div>
  <div><strong>13.</strong> Deployment, Launchers &amp; Plugin SDK Guide</div>
</div>

<!-- ==================== CHAPTER 1 ==================== -->
<h2>1. Problem Statement, Motivation &amp; Nomenclature</h2>
<p>Existing robotics simulators typically exhibit one of three fatal gaps for disaster search-and-rescue: (1) <em>ground-truth leakage</em>, where planners secretly read global walls and victim positions instead of exploring blindly; (2) <em>cloud lock-in</em>, where natural-language reasoning and frontend libraries break offline or incur per-token API fees; or (3) <em>single-scale rigidity</em>, failing when moving from tight multi-story hospital corridors (30 m) to sprawling urban disaster zones (5 km). SWARM-X resolves all three simultaneously.</p>

<table>
  <thead>
    <tr><th style="width:22%;">Capability Dimension</th><th style="width:26%;">Typical Academic / Toy Sim</th><th style="width:24%;">Cloud-Dependent AI Stack</th><th style="width:28%;">SWARM-X Digital Twin</th></tr>
  </thead>
  <tbody>
    <tr><td><strong>Map Knowledge</strong></td><td>Global ground-truth leaked</td><td>Often pre-loaded static map</td><td><strong>Strict Blind Fog-of-War</strong> (Single Doorway)</td></tr>
    <tr><td><strong>Spatial Scale</strong></td><td>Fixed 10 m – 30 m 2D box</td><td>Single building / room</td><td><strong>3 Modes: 30 m (4F) → 120 m → 5 km City</strong></td></tr>
    <tr><td><strong>GenAI &amp; Vision Cost</strong></td><td>None</td><td>Paid Cloud APIs (breaks offline)</td><td><strong>Local Ollama gemma3:4b ($0.00) + Fallback</strong></td></tr>
    <tr><td><strong>Safety Guarantees</strong></td><td>Simple collision rollback</td><td>Unbounded LLM waypoints</td><td><strong>Mathematical CBF Barrier (h &lt;= 0 =&gt; v &lt;= 0)</strong></td></tr>
    <tr><td><strong>3D &amp; Cinema Output</strong></td><td>Basic 2D matplotlib plot</td><td>WebGL CDN-dependent</td><td><strong>Zero-CDN 3D + Isaac RTX + 1080p Path-Traced MP4</strong></td></tr>
  </tbody>
</table>

<h3>1.1 Nomenclature &amp; Acronyms</h3>
<table>
  <thead>
    <tr><th style="width:14%;">Term</th><th style="width:36%;">Definition</th><th style="width:14%;">Term</th><th style="width:36%;">Definition</th></tr>
  </thead>
  <tbody>
    <tr><td><code>SAR</code></td><td>Search-and-Rescue autonomous mission</td><td><code>CBF</code></td><td>Control Barrier Function formal safety filter</td></tr>
    <tr><td><code>SLAM</code></td><td>Simultaneous Localization &amp; Mapping</td><td><code>PPO</code></td><td>Proximal Policy Optimization Actor-Critic RL</td></tr>
    <tr><td><code>UAV</code></td><td>Unmanned Aerial Vehicle (Micro-Drone)</td><td><code>FPV</code></td><td>First-Person View onboard rover camera</td></tr>
    <tr><td><code>RTX / DLSS</code></td><td>NVIDIA Ray Tracing &amp; Deep Learning Super Sampling</td><td><code>SPP</code></td><td>Samples Per Pixel (offline Path Tracing quality)</td></tr>
    <tr><td><code>PBR</code></td><td>Physically Based Rendering (Albedo/Normal/Rough)</td><td><code>WAL</code></td><td>SQLite Write-Ahead Logging concurrency mode</td></tr>
  </tbody>
</table>

<div class="page-break"></div>

<!-- ==================== CHAPTER 2 ==================== -->
<h2>2. End-to-End System Architecture &amp; Real-Time Loop</h2>
<p>SWARM-X is structured into four loosely coupled tiers: (1) an offline zero-CDN Web Command Suite, (2) a FastAPI + WebSocket Mission Bridge housing the 25 Hz deterministic runtime and SQLite WAL database, (3) modular autonomy planners, local Edge AI, and 3-mode procedural world generators, and (4) dual NVIDIA Isaac Sim 6.2.0 USD/RTX visualization &amp; offline cinema runners.</p>

{fig1_arch}
{fig2_loop}

<h3>2.1 Complete Repository Module Inventory</h3>
<table>
  <thead>
    <tr><th style="width:24%;">File / Package</th><th style="width:22%;">Subsystem</th><th style="width:54%;">Detailed Role in SWARM-X</th></tr>
  </thead>
  <tbody>
    <tr><td><code>bridge/server.py</code></td><td>Core Runtime</td><td>FastAPI app, CORS/GZip, <code>SwarmRuntime</code> 25 Hz loop, LiDAR/A*/CBF integration, WebSocket <code>/ws/state</code>, Isaac Sim process lifecycle.</td></tr>
    <tr><td><code>bridge/routers/studio_db_routes.py</code></td><td>Modular REST API</td><td>SQLite CRUD, <code>/api/map/terrain</code>, <code>/api/map/city</code>, <code>/api/demo/launch</code>, whiteboard, Co-Op cockpit, drones, disasters, HTML-escaped <code>/api/report/html</code>.</td></tr>
    <tr><td><code>bridge/db.py</code></td><td>SQLite WAL Store</td><td>Thread-safe persistence for <code>mission_runs</code>, <code>building_presets</code>, <code>benchmark_runs</code>, and <code>rover_memory</code> with WAL + 5s busy timeout.</td></tr>
    <tr><td><code>bridge/disaster_engine.py</code></td><td>Living Disasters</td><td>4 disaster modes, AI Disaster Director (aftershocks, blackouts, radio jam), rising floodwater, weak upper-floor slabs, and 3 dynamic moving hazards.</td></tr>
    <tr><td><code>bridge/air_ground_drones.py</code></td><td>Aerial Fleet</td><td>0–6 Micro-Drones launching from Floor 1 Command Bay, respecting solid walls/stairwells, thermal discovery, and rover roof-docking recharge.</td></tr>
    <tr><td><code>bridge/survivor_care.py</code></td><td>Medical Triage</td><td>Multi-step victim vitals (O2%, BPM, health%), rubble-pin unlocking by Techs, O2 stabilization by Scouts, and Medic extraction.</td></tr>
    <tr><td><code>bridge/swarm_memory_logistics.py</code></td><td>Crowd &amp; Logistics</td><td>Panicked civilian evacuation, unit O2/foam supply resupply, and persistent veteran traits saved across missions.</td></tr>
    <tr><td><code>mapping/architectural_gen.py</code></td><td>Building Gen</td><td>1–4 floor procedural architectural compounds (hospitals, warehouses, subways, campuses), distinct upper-floor topologies, and 3D staircases.</td></tr>
    <tr><td><code>mapping/terrain_gen.py</code></td><td>Outdoor Biomes</td><td>120 m zero-overlap outdoor/organic terrains (Earthquake Village, Plane Crash, Organic Cave, Desert Canyon) with solid 3D caps &amp; water pools.</td></tr>
    <tr><td><code>mapping/city_gen.py</code></td><td>Mega City Gen</td><td>1 km – 5 km urban districts (Downtown Metropolis, Coastal Harbor, Historic Medina) with boulevards, roundabouts, parks, and river bridges.</td></tr>
    <tr><td><code>mapping/occupancy_grid_2d.py</code></td><td>SLAM Grid</td><td>Adaptive <code>DiscoveredOccupancyGrid2D</code> with OOM cell guard (<code>&lt;= 512</code>), semantic classes <code>0..6</code>, and frontier extraction.</td></tr>
    <tr><td><code>mapping/fast_kernels.py</code></td><td>LiDAR Raycaster</td><td>Vectorized NumPy 2D ray-segment &amp; circle-hazard intersection kernel (zero wall overhang, sub-millisecond per tick).</td></tr>
    <tr><td><code>mapping/comms_manager.py</code></td><td>Peer Mesh</td><td>Wall-occluded peer-to-peer gossip map merging and mesh coverage lift telemetry.</td></tr>
    <tr><td><code>ai/frontier_swarm.py</code> &amp; <code>astar_planner.py</code></td><td>Navigation</td><td>Voronoi information-gain frontier allocation, inter-robot repulsion, inflated grid A*, and 12-direction anti-stall escape.</td></tr>
    <tr><td><code>ai/rl_policy.py</code> &amp; <code>safety_shield.py</code></td><td>RL &amp; Safety</td><td>Clipped-Surrogate PPO Actor-Critic (<code>numpy-ppo-actor-critic</code>) with critic persistence and mathematical CBF safety shield.</td></tr>
    <tr><td><code>ai/local_llm.py</code> &amp; <code>nl_commander.py</code></td><td>Edge GenAI</td><td>Local Ollama (<code>gemma3:4b</code>) structured JSON output + bilingual EN/FR tactical command parser and deterministic fallback.</td></tr>
    <tr><td><code>ai/vision_detector.py</code> &amp; <code>blackbox_and_vision.py</code></td><td>Vision &amp; Post-Mortem</td><td>OpenCV Stage-1 visual detector, Black Box Incident Investigator, Real-Photo Vision Triage, and synthetic YOLO batch generator.</td></tr>
    <tr><td><code>run_isaac_3d.py</code> &amp; <code>replay_isaac_3d.py</code></td><td>NVIDIA Isaac Sim</td><td>Live RTX 5060 Ti 3D visualizer (DLSS Balanced, exploded cutaway, 6 cameras) and offline 1080p 128-SPP Path-Traced MP4 renderer.</td></tr>
    <tr><td><code>tools/cinema_pbr_assets.py</code></td><td>PBR &amp; Video</td><td>1024×1024 seamless procedural PBR map synthesizer (Albedo/Normal/Roughness/Sky Dome) and browser-playable H.264/MP4 encoder.</td></tr>
  </tbody>
</table>

<div class="page-break"></div>

<!-- ==================== CHAPTER 3 ==================== -->
<h2>3. Three Procedural Environment Modes (30 m to 5 km)</h2>
<p>A core strength of SWARM-X is its unified <strong>Arena Studio</strong> (<code>/map-builder</code>) offering three purpose-built spatial generators — allowing researchers and first responders to benchmark the exact same swarm across tight indoor buildings, irregular outdoor disaster sites, and kilometer-scale urban cities.</p>

<table>
  <thead>
    <tr><th style="width:18%;">Mode</th><th style="width:14%;">Scale &amp; Floors</th><th style="width:26%;">Built-In Presets</th><th style="width:42%;">Geometric Invariants &amp; Interactive Features</th></tr>
  </thead>
  <tbody>
    <tr><td><strong>Mode 1:<br/>Building</strong></td><td>30 m – 130 m<br/>1–4 Floors</td><td>Hospital Trauma Wing, Logistics Warehouse, Urban Block, Metro Subway, Office Campus, Fortified Compound</td><td>Per-floor distinct topologies (BSP Rooms, Ward Spine, Ring Atrium, L-Wing, Mezzanine, Penthouse), sloped 3D staircases, interactive 2D wall/obstacle/entrance drawing, Damaged vs. Intact toggle, Blueprint Image Vectorizer, OSM Import, and SQLite preset library.</td></tr>
    <tr><td><strong>Mode 2:<br/>Outdoor / Cave</strong></td><td>80 m – 120 m<br/>1 Floor</td><td>Earthquake Village, Plane Crash Site, Organic Cave, Desert Canyon</td><td>Strict geometric non-overlap solver (<code>_segs_too_close</code> + <code>_try_add_group</code> guaranteeing <code>0</code> intersecting wall crossings), flush solid 3D roofs/stalagmites/mesas, translucent water pools, scorched crash trench, and 3 dynamic moving environmental hazards.</td></tr>
    <tr><td><strong>Mode 3:<br/>Mega City</strong></td><td>1 km – 5 km<br/>1 Floor</td><td>Downtown Metropolis, Coastal Harbor &amp; Industrial City, Grand Historic Quarter</td><td>40–65 varied architectural blocks (malls, towers, apartments, open courtyards), wide boulevards, central roundabouts, green civic parks, rivers with bridges, bounded <code>140×140</code> occupancy grid, and auto-scaled urban LiDAR &amp; cruising speeds.</td></tr>
  </tbody>
</table>

{fig_img(img_village, 3, "Mode 2 — Earthquake Village (120 m × 120 m) running in Live Operations (/): blind discovery reveals solid 3D house roofs only after scanning, alongside the central circular plaza, 10 rovers + 2 UAVs, and glowing moving hazards (ROCKFALL, BOULDER, TREMOR DEBRIS).", "92%")}
{fig_img(img_plane, 4, "Mode 2 — Plane Crash Site (120 m × 120 m) live mission at Step 184 (70.3% coverage): 3-section broken airliner fuselage and swept wings, scorched impact trench, scattered cargo debris, and active medic extraction of SURV-1 and SURV-2.", "92%")}

<div class="page-break"></div>

{fig_img(img_city, 5, "Mode 3 — Mega City (5.00 km × 5.00 km Downtown Disaster Metropolis) previewed in Arena Studio (/map-builder): balanced architectural blocks, grand cross-boulevards, central monument roundabout, green civic parks, and river bridge corridors (Realism 98/100).", "94%")}

<!-- ==================== CHAPTER 4 ==================== -->
<h2>4. Blind Perception, Adaptive Grids &amp; Peer-to-Peer Gossip</h2>
<p>Every robot starts with zero prior knowledge of the interior. On every simulation tick, each active rover casts <code>N_rays</code> (32–48) vectorized 2D LiDAR rays using <code>mapping/fast_kernels.py</code>. For ray origin <strong>O</strong>, unit direction <strong>D</strong>, and wall segment <strong>P</strong><sub>1</sub> → <strong>P</strong><sub>2</sub> (vector <strong>V</strong> = <strong>P</strong><sub>2</sub> − <strong>P</strong><sub>1</sub>), exact analytical ray-segment intersection solves:</p>
<div class="eq-row">
  <div class="eq-body">t = ((P<sub>1</sub> − O) × V) / (D × V), &nbsp;&nbsp; u = ((P<sub>1</sub> − O) × D) / (D × V), &nbsp;&nbsp; hit ⇔ t ∈ [0.05, R<sub>max</sub>) ∧ u ∈ [−0.002, 1.002]</div>
  <div class="eq-num">(1)</div>
</div>
<p>Discovered free/occupied cells and semantic labels (<code>0=Unknown, 1=Wall, 2=Obstacle, 3=Dynamic, 4=Robot, 5=Survivor, 6=Hazard</code>) are written into <code>DiscoveredOccupancyGrid2D</code>. Robots within communication radius <code>R<sub>comm</sub></code>, outside active radio jamming zones, and with unobstructed wall line-of-sight merge maps via:</p>
<div class="eq-row">
  <div class="eq-body">M<sub>i</sub><sup>(t+1)</sup> = M<sub>i</sub><sup>(t)</sup> ∪ {{ M<sub>j</sub><sup>(t)</sup> | ‖p<sub>i</sub> − p<sub>j</sub>‖<sub>2</sub> ≤ R<sub>comm</sub> ∧ LOS(p<sub>i</sub>, p<sub>j</sub>, W) = True ∧ Jam(p<sub>i</sub>, p<sub>j</sub>) = False }}</div>
  <div class="eq-num">(2)</div>
</div>

{fig6_gossip}

<h3>4.1 Adaptive Multi-Scale Grid &amp; Sensor Scaling Table</h3>
<p>To prevent memory blowups when transitioning from 30 m rooms to 5 km cities, <code>GridConfig</code> enforces an OOM cap (<code>max_cells = 512</code>) and <code>bridge/server.py</code> dynamically scales resolution, LiDAR range, and rover cruising speed:</p>
<table>
  <thead>
    <tr><th>Arena Half-Size</th><th>Total Span</th><th>Grid Resolution</th><th>Grid Dimensions</th><th>LiDAR Range</th><th>Typical 30-Step Progress</th></tr>
  </thead>
  <tbody>
    <tr><td><code>15.0 m</code></td><td>30 m × 30 m</td><td><code>0.25 m/cell</code></td><td>134 × 134</td><td><code>6.8 m</code></td><td>Full Wing Entry + F2 Climb</td></tr>
    <tr><td><code>30.0 m</code></td><td>60 m × 60 m</td><td><code>0.35 m/cell</code></td><td>181 × 181</td><td><code>13.5 m</code></td><td>Multi-Corridor Sweep</td></tr>
    <tr><td><code>60.0 m</code></td><td>120 m × 120 m</td><td><code>0.65 m/cell</code></td><td>190 × 190</td><td><code>22.0 m</code></td><td>Village / Cave / Crash Site</td></tr>
    <tr><td><code>500.0 m</code></td><td>1.0 km × 1.0 km</td><td><code>7.14 m/cell</code></td><td>140 × 140</td><td><code>120.0 m</code></td><td>Urban District Cruise</td></tr>
    <tr><td><code>1250.0 m</code></td><td>2.5 km × 2.5 km</td><td><code>17.86 m/cell</code></td><td>140 × 140</td><td><code>300.0 m</code></td><td>Multi-Boulevard Sweep</td></tr>
    <tr><td><code>2500.0 m</code></td><td>5.0 km × 5.0 km</td><td><code>35.71 m/cell</code></td><td>140 × 140</td><td><code>600.0 m</code></td><td><strong>39.6% Cov (~3.2 km traveled)</strong></td></tr>
  </tbody>
</table>

<div class="page-break"></div>

<!-- ==================== CHAPTER 5 ==================== -->
<h2>5. Mathematical Formulations &amp; Autonomous Swarm Algorithms</h2>

<h3>5.1 Voronoi Information-Gain Frontier Utility</h3>
<p>Frontiers are cells on the boundary between known free space and unexplored fog-of-war. Each rover <em>i</em> ranks candidate frontiers <em>f</em> using soft Voronoi spatial dominance and teammate target repulsion:</p>
<div class="eq-row">
  <div class="eq-body">U(f, i) = w<sub>g</sub> · G(f) − w<sub>d</sub> · ‖p<sub>i</sub> − f‖<sub>2</sub> + w<sub>v</sub> · V<sub>voronoi</sub>(f, i) − w<sub>s</sub> · Σ<sub>j≠i</sub> exp(−‖f − t<sub>j</sub>‖<sup>2</sup> / 2σ<sup>2</sup>)</div>
  <div class="eq-num">(3)</div>
</div>

<h3>5.2 Inflated Grid A* &amp; Anti-Stall Corridor Escape</h3>
<p>Routes are planned on an obstacle-inflated occupancy grid minimizing Euclidean-admissible cost:</p>
<div class="eq-row">
  <div class="eq-body">f(n) = g(n) + h(n), &nbsp;&nbsp; h(n) = ‖n − n<sub>goal</sub>‖<sub>2</sub></div>
  <div class="eq-num">(4)</div>
</div>
<p>If rubble partially closes a corridor, <code>SwarmRuntime</code> falls back to the closest reachable partial-path node and executes a 12-direction open-corridor escape maneuver, maintaining zero permanent stalls.</p>

<h3>5.3 Control Barrier Function (CBF) Safety Shield</h3>
<p>All velocity commands <code>(v<sub>lin</sub>, ω)</code> are filtered through <code>ai/safety_shield.py</code>. For each discovered hazard, wall, peer, or dynamic obstacle at distance <em>d</em> with safety margin <em>r<sub>safe</sub></em>, the barrier <code>h(x) = d − r<sub>safe</sub></code> enforces forward invariance of the safe set <code>h(x) ≥ 0</code>:</p>
<div class="eq-row">
  <div class="eq-body">ḣ(x, u) + α · h(x) ≥ 0 &nbsp;⇒&nbsp; v<sub>safe</sub> ≤ max(0, (α · h) / max(0.12, −cos θ<sub>out</sub>)), &nbsp;&nbsp; v<sub>safe</sub> ≤ 0 if h ≤ 0</div>
  <div class="eq-num">(5)</div>
</div>

{fig7_cbf}

<h3>5.4 Clipped-Surrogate PPO Actor-Critic &amp; Contract-Net Auctions</h3>
<p><code>ai/rl_policy.py</code> trains a lightweight pure-NumPy 8→24→16→1 MLP actor with prior skip weights and a critic baseline <code>V(s)</code> via Clipped-Surrogate PPO (persisting both actor and critic weights in <code>exports/rl_frontier_policy.npz</code>):</p>
<div class="eq-row">
  <div class="eq-body">L<sup>CLIP</sup>(θ) = Ê<sub>t</sub> [ min( r<sub>t</sub>(θ) Â<sub>t</sub>, clip(r<sub>t</sub>(θ), 1 − ε, 1 + ε) Â<sub>t</sub> ) ], &nbsp;&nbsp; Â<sub>t</sub> = R<sub>t</sub> − V<sub>φ</sub>(s<sub>t</sub>), &nbsp;&nbsp; ε = 0.20</div>
  <div class="eq-num">(6)</div>
</div>
<p>For multi-rover task allocation, <code>ai/auction_bidding.py</code> runs a decentralized Contract-Net auction where each rover submits a bid combining distance, battery health, and role affinity:</p>
<div class="eq-row">
  <div class="eq-body">Bid(i, task) = 100 · RoleMatch(i, task) + 0.5 · Battery<sub>i</sub> − 6.5 · ‖p<sub>i</sub> − task<sub>xy</sub>‖<sub>2</sub></div>
  <div class="eq-num">(7)</div>
</div>

{fig8_ppo}

<table>
  <thead>
    <tr><th style="width:20%;">Policy Mode</th><th style="width:26%;">Core Algorithm</th><th style="width:27%;">Strengths</th><th style="width:27%;">Best Use Case</th></tr>
  </thead>
  <tbody>
    <tr><td><code>voronoi_astar</code></td><td>Voronoi Frontier + Inflated A*</td><td>Deterministic, fast convergence, zero training</td><td>Default blind multi-floor &amp; Mega City SAR</td></tr>
    <tr><td><code>rl_policy</code></td><td>Clipped-Surrogate PPO Actor-Critic</td><td>Learns adaptive weights from mission rewards</td><td>Online/offline RL benchmarking &amp; 5v5 battles</td></tr>
    <tr><td><code>auction_bidding</code></td><td>Contract-Net Decentralized Bids</td><td>Explicit role-to-task matching (Tech/Medic)</td><td>High-casualty &amp; fault-injection scenarios</td></tr>
    <tr><td><code>plugin:*</code></td><td>Drop-In Python Plugin SDK</td><td>Zero-core-edit custom research policies</td><td>Academic experiments (e.g., <code>spiral_perimeter</code>)</td></tr>
  </tbody>
</table>

<div class="page-break"></div>

<!-- ==================== CHAPTER 6 ==================== -->
<h2>6. Heterogeneous Fleet, Air-Ground Micro-Drones &amp; Medical Care</h2>
<p>SWARM-X models specialized ground and aerial robotics roles that must cooperate physically to rescue trapped victims and survive dynamic hazards.</p>

<table>
  <thead>
    <tr><th style="width:18%;">Unit Class</th><th style="width:16%;">Locomotion</th><th style="width:24%;">Kinematic &amp; Sensor Profile</th><th style="width:42%;">Operational Capabilities</th></tr>
  </thead>
  <tbody>
    <tr><td><strong>Scout Dog</strong></td><td>Quadruped</td><td>1.35× speed · 32 rays · nimble</td><td>Fast corridor exploration, stairwell scouting, rubble traversal, and O2 stabilizer delivery to smoke victims.</td></tr>
    <tr><td><strong>LiDAR Mapper</strong></td><td>Heavy Tracked</td><td>0.88× speed · 48 rays · 1.28× range</td><td>Deep-range frontier mapping, wall-occluded relay bridging, and high-accuracy SLAM convergence.</td></tr>
    <tr><td><strong>Tracked Medic</strong></td><td>Heavy Tracked</td><td>1.08× base · 1.42× rescue boost</td><td>Field medical stabilization, casualty pickup, and priority A* extraction to the Command Bay medical tent.</td></tr>
    <tr><td><strong>Firefighting Tech</strong></td><td>Heavy Tracked</td><td>1.18× speed · foam + cutter</td><td>Cuts rubble pinning <code>[RED]</code> victims, repairs faulted teammates, and sprays foam cones to extinguish fires.</td></tr>
    <tr><td><strong>Micro-Drones (0–6)</strong></td><td>Quadrotor UAV</td><td>4.6 m thermal cone · roof dock</td><td>Spawns at Floor 1 Command Bay, enters only via open doorway, climbs via stairwells, tags victims/fires, and recharges on rover roofs.</td></tr>
  </tbody>
</table>

{fig9_med}

<table>
  <thead>
    <tr><th style="width:18%;">Triage Tag</th><th style="width:22%;">Condition</th><th style="width:28%;">Required Team Workflow</th><th style="width:32%;">Vital Dynamics</th></tr>
  </thead>
  <tbody>
    <tr><td><strong>[RED] Critical</strong></td><td>Pinned Under Rubble</td><td>1) Tech cuts debris → 2) Medic extracts</td><td>Health decays until unpinned; cannot be carried while rubble-locked.</td></tr>
    <tr><td><strong>[RED] Critical</strong></td><td>Smoke Inhalation</td><td>1) Scout delivers O2 → 2) Medic extracts</td><td>O2% drops near active fires; O2 canister restores +35% O2 immediately.</td></tr>
    <tr><td><strong>[YELLOW] Urgent</strong></td><td>Trauma / Fracture</td><td>1) Medic stabilizes &amp; extracts via A*</td><td>Moderate decay; Medic boosts stability during extraction.</td></tr>
    <tr><td><strong>[GREEN] Mobile</strong></td><td>Conscious &amp; Ambulatory</td><td>Any rover escorts out to Command Bay</td><td>Walks autonomously behind nearest rover, freeing Medics for Red tags.</td></tr>
  </tbody>
</table>

<!-- ==================== CHAPTER 7 ==================== -->
<h2>7. Living Disaster Physics, Panic Crowd, Logistics &amp; Veteran Memory</h2>
<p>Unlike static mazes, SWARM-X simulates living disaster physics via <code>bridge/disaster_engine.py</code> and <code>bridge/swarm_memory_logistics.py</code>:</p>

<table>
  <thead>
    <tr><th style="width:20%;">Disaster Mode</th><th style="width:42%;">Active Physical &amp; Environmental Effects</th><th style="width:38%;">Swarm Countermeasures</th></tr>
  </thead>
  <tbody>
    <tr><td><strong>Earthquake Tower</strong></td><td>Aftershocks spawn live rubble walls; weak upper-floor slabs crack under heavy tracked weight; rolling <code>ROCKFALL</code> / <code>BOULDER</code> / <code>TREMOR DEBRIS</code> hazards.</td><td>Quadruped Dogs cross weak slabs safely; Techs clear rubble; CBF shield deflects around moving boulders.</td></tr>
    <tr><td><strong>Blackout Hospital Fire</strong></td><td>Power blackouts plunge visibility; volumetric fire plumes expand &amp; degrade LiDAR by 38% in smoke; drifting <code>EMBER GUST</code> hazards.</td><td>Tech rovers spray active firefighting foam cones to extinguish fires; Co-Op volumetric headlight illuminates corridors.</td></tr>
    <tr><td><strong>Flooded Subway</strong></td><td>Rising translucent water sheet on Floor 1 slows ground rovers; sweeping <code>FLOOD WAVE</code> / <code>DEBRIS LOG</code> hazards.</td><td>Micro-Drones scout above floodwater; rovers prioritize evacuation to upper floors via stairwells.</td></tr>
    <tr><td><strong>Hazmat Wind Leak</strong></td><td>Toxic plumes expand with wind drift; Radio Jamming Dead-Zones sever peer-to-peer mesh gossip.</td><td>CBF safety shield enforces expanded hazard standoff; LiDAR Mappers act as RF relays outside jam zones.</td></tr>
  </tbody>
</table>

<p><strong>Panicked Civilian Crowd, Supply Logistics &amp; Persistent Veteran Memory:</strong> Up to 6 panicked civilians dynamically flee fire/smoke until calmed and guided out by nearby rovers. Units consume real O2 canisters and firefighting foam and automatically resupply at the Command Bay. Every completed mission updates each rover's lifetime record in SQLite (<code>rover_memory</code>), unlocking persistent <strong>Veteran Traits</strong> (e.g., <em>Rubble Breaker</em>, <em>Life Saver</em>, <em>Hazard Survivor</em>).</p>

<div class="page-break"></div>

<!-- ==================== CHAPTER 8 ==================== -->
<h2>8. Zero-Cost Local Edge GenAI (<code>$0.00</code>) &amp; Computer Vision</h2>
<p>All generative AI features in SWARM-X execute locally via <strong>Ollama (<code>gemma3:4b</code>)</strong> at <strong>zero cost</strong>, using strict JSON-schema formatting (<code>ollama_generate_structured_json</code>) and automatic deterministic edge fallbacks when Ollama is offline or toggled off.</p>

{fig10_ai}

<table>
  <thead>
    <tr><th style="width:22%;">Edge AI Feature</th><th style="width:24%;">Backend Module &amp; Route</th><th style="width:54%;">Capabilities &amp; Verified Behavior</th></tr>
  </thead>
  <tbody>
    <tr><td><strong>Bilingual NL Commander</strong></td><td><code>ai/nl_commander.py</code><br/><code>POST /api/commander</code></td><td>Parses English &amp; French tactical orders (<em>"Send 3 scouts NE"</em>, <em>"Envoie 2 robots nord"</em>, <em>"Avoid gas 4m"</em>, <em>"Recall all except relays"</em>, <em>"Why did R2 stop?"</em>) into validated directives.</td></tr>
    <tr><td><strong>AI Root-Cause Coach</strong></td><td><code>ai/local_llm.py</code><br/><code>POST /api/ai/review</code></td><td>Audits post-mission coverage, upper-floor progress, and CBF saves; returns structured root-cause diagnosis + 1-click UI fix buttons.</td></tr>
    <tr><td><strong>Black Box Investigator</strong></td><td><code>ai/blackbox_and_vision.py</code><br/><code>POST /api/ai/blackbox</code></td><td>Reconstructs mission fault cascades and near-misses into a structured incident report embedded directly into <code>/api/report/html</code>.</td></tr>
    <tr><td><strong>Real-Photo Vision Triage</strong></td><td><code>ai/blackbox_and_vision.py</code><br/><code>POST /api/vision/photo</code></td><td>Analyzes uploaded real disaster photographs via multimodal Ollama Vision + OpenCV Stage-1 fallback (guards against invalid/0×0 images).</td></tr>
    <tr><td><strong>Synthetic YOLO Pipeline</strong></td><td><code>ai/vision_detector.py</code><br/><code>tools/train_yolo_detector.py</code></td><td>Generates domain-randomized synthetic disaster frames (smoke, dim light, rubble, beacons) with YOLO labels for local YOLOv8n training.</td></tr>
  </tbody>
</table>

<!-- ==================== CHAPTER 9 ==================== -->
<h2>9. NVIDIA Isaac Sim 6.2.0 Live RTX &amp; Path-Traced 1080p HD Cinema</h2>
<p>SWARM-X connects directly to <strong>NVIDIA Isaac Sim 6.2.0</strong> on the user's <strong>RTX 5060 Ti (16 GB VRAM)</strong> in two complementary modes: a real-time 45–60 FPS interactive digital twin and an offline Blender/Bodycam-grade Path-Traced cinema renderer.</p>

{fig_img(img_isaac, 11, "NVIDIA Isaac Sim 6.2.0 Live RTX 3D multi-floor exploded architectural cutaway (DLSS Balanced, auto Stage Lighting, steel corner columns, sloped 3D staircases, brightly lit Floor 1 interior, and articulated rovers).", "86%")}

<table>
  <thead>
    <tr><th style="width:20%;">Parameter</th><th style="width:40%;">Live RTX 3D (<code>run_isaac_3d.py</code>)</th><th style="width:40%;">Offline Path-Traced Cinema (<code>replay_isaac_3d.py</code>)</th></tr>
  </thead>
  <tbody>
    <tr><td><strong>Render Engine</strong></td><td><code>RayTracedLighting</code> + <strong>NVIDIA DLSS Balanced</strong></td><td>True <strong>RTX PathTracing</strong> (<code>128 SPP</code>, <code>8 Bounces</code>, OptiX AI Denoiser)</td></tr>
    <tr><td><strong>Resolution &amp; FPS</strong></td><td>Interactive Viewport (45–60+ FPS on RTX 5060 Ti)</td><td>Full HD <strong>1920×1080</strong> offline (18 subframes/frame → 20 fps H.264 MP4)</td></tr>
    <tr><td><strong>Materials &amp; Sky</strong></td><td>Per-biome PBR palettes + flush 3D roofs + dark studio sky</td><td><strong>1024×1024 Procedural PBR Maps</strong> (Albedo/Normal/Roughness) + Golden-Hour Sky Dome + Infinite Horizon</td></tr>
    <tr><td><strong>Camera Modes</strong></td><td>6 Live Modes: <code>Auto-Orbit 360°</code>, <code>Overview</code>, <code>Top-Down</code>, <code>Follow</code>, <code>Director</code>, <code>FPV</code> + Live <code>F1–F4</code> Isolation</td><td>3 Cinema Styles: <code>Director Review</code> (4-Act film), <code>360° Orbit</code>, <code>Bodycam Chase</code> (zero neon debug lines)</td></tr>
    <tr><td><strong>Output &amp; Hygiene</strong></td><td>Live interactive window + onboard FPV JPEG stream to web</td><td>Browser-playable H.264 MP4 (<code>ffmpeg</code> / OpenCV) + automatic raw PNG frame cleanup</td></tr>
  </tbody>
</table>

<div class="page-break"></div>

<!-- ==================== CHAPTER 10 ==================== -->
<h2>10. Offline Zero-CDN Web Command Suite</h2>
<p>Every web page in <code>dashboard/</code> operates with <strong>0 external CDN requests</strong>, verified across all HTML, CSS, and JS files. The custom <code>dashboard/swarmx_3d.js</code> engine renders true perspective/isometric 3D cuboids with exact backface culling, painter's depth sorting, flush solid rooftops (strictly hidden in fog-of-war until scanned), volumetric fires, foam cones, and clickable rover/drone 3D follow cameras.</p>

{fig_img(img_live, 12, "Live Operations (/) Dashboard: real-time 3D viewport, live FPV + Explainability panel, Local Ollama Edge GenAI Commander, Fire Chief Whiteboard, Co-Op Cockpit button, and clickable Swarm Units list.", "93%")}
{fig_img(img_analytics, 13, "Telemetry & Replay Lab (/analytics): 3D multi-floor playback scrubber, Exploration & Mesh Convergence charts, 6-Trial Fault-Tolerance & Policy Benchmark Suite, SQLite Mission Archive, and 1-Click Path-Traced HD MP4 export.", "93%")}

<div class="two-col">
  <div class="note-box">
    <strong>Fire Chief Whiteboard &amp; Co-Op Cockpit:</strong><br/>
    Operators can draw freehand blue tactical sweep arrows or red containment circles directly on the 3D/2D map, or enter First-Person Co-Op Cockpit mode to drive <code>Robot_0</code> with <code>W/A/S/D</code>, a volumetric blackout headlight, and live mini-radar while 9 AI rovers + drones assist.
  </div>
  <div class="note-box">
    <strong>Mobile Commander &amp; 1-Page Printable Report:</strong><br/>
    <code>/mobile</code> provides large touch controls (Start, Pause, Toggle UAVs, Send Upstairs, Aftershock, Blackout) for tablets/phones on LAN, while <code>/api/report/html</code> generates an XSS-safe, print-ready 1-page PDF/HTML executive mission dossier.
  </div>
</div>

<div class="page-break"></div>

<!-- ==================== CHAPTER 11 ==================== -->
<h2>11. REST/WebSocket API Reference &amp; SQLite WAL Schema</h2>

<h3>11.1 Core API Endpoints</h3>
<table>
  <thead>
    <tr><th style="width:12%;">Method</th><th style="width:32%;">Endpoint</th><th style="width:56%;">Function &amp; Payload Summary</th></tr>
  </thead>
  <tbody>
    <tr><td><code>WS / GET</code></td><td><code>/ws/state</code> · <code>/api/state</code></td><td>Live 15–25 Hz compact telemetry stream (base64 grids, rovers, drones, disasters, triage, floor summaries).</td></tr>
    <tr><td><code>POST</code></td><td><code>/api/control</code> · <code>/api/policy</code></td><td>Start/pause/reset/step simulation; switch planner (<code>voronoi_astar</code>, <code>rl_policy</code>, <code>auction_bidding</code>, <code>plugin:*</code>).</td></tr>
    <tr><td><code>POST</code></td><td><code>/api/map/generate</code> · <code>/api/map/apply</code></td><td>Generate 1–4 floor buildings and hot-reload active arena, entrance, fleet size, and floor count (up to 5 km).</td></tr>
    <tr><td><code>POST</code></td><td><code>/api/map/terrain</code> · <code>/api/map/city</code></td><td>Generate 120 m zero-overlap outdoor/organic terrains and 1–5 km Mega City districts.</td></tr>
    <tr><td><code>POST</code></td><td><code>/api/map/from-image</code> · <code>/from-osm</code></td><td>Vectorize uploaded floorplan images (5 MB bound) or import real-world OpenStreetMap footprints.</td></tr>
    <tr><td><code>POST</code></td><td><code>/api/demo/launch</code> · <code>/api/floor/dispatch</code></td><td>Launch 1-click 3-Floor Rescue Showcase or dispatch rovers to a target floor (F1–F4).</td></tr>
    <tr><td><code>POST</code></td><td><code>/api/commander</code> · <code>/api/ai/review</code></td><td>Execute bilingual EN/FR Edge GenAI tactical orders and Ollama structured-JSON root-cause reviews.</td></tr>
    <tr><td><code>POST</code></td><td><code>/api/ai/blackbox</code> · <code>/api/vision/photo</code></td><td>Run Black Box Incident Investigator and Real-Photo Disaster Vision Triage.</td></tr>
    <tr><td><code>POST/GET</code></td><td><code>/api/isaac/launch</code> · <code>/cinematic-replay</code> · <code>/cinematic-status</code></td><td>Launch Live Isaac Sim RTX 3D, trigger offline 1080p Path-Traced MP4 rendering (with concurrency guard), and poll render progress.</td></tr>
    <tr><td><code>GET/POST</code></td><td><code>/api/db/missions</code> · <code>/api/db/buildings</code> · <code>/api/report/html</code></td><td>SQLite WAL mission &amp; building preset CRUD and printable HTML-escaped 1-page executive report.</td></tr>
  </tbody>
</table>

<h3>11.2 Embedded SQLite WAL Schema (<code>exports/swarmx.db</code>)</h3>
<table>
  <thead>
    <tr><th style="width:22%;">Table Name</th><th style="width:36%;">Primary Columns</th><th style="width:42%;">Operational Purpose</th></tr>
  </thead>
  <tbody>
    <tr><td><code>mission_runs</code></td><td><code>id, scenario, policy_mode, num_floors, steps, coverage_pct, survivors_rescued, cbf_interventions, history_json</code></td><td>Archives completed missions for long-term replay, analytics comparison, and executive reporting.</td></tr>
    <tr><td><code>building_presets</code></td><td><code>id, name, building_type, num_floors, half_size_m, entrance_json, spec_json</code></td><td>Stores custom user-authored multi-floor buildings &amp; terrains for 1-click reload in Arena Studio.</td></tr>
    <tr><td><code>benchmark_runs</code></td><td><code>id, created_at, scenario, results_json</code></td><td>Persists 6-trial fault-tolerance &amp; policy benchmark suites across sessions.</td></tr>
    <tr><td><code>rover_memory</code></td><td><code>robot_id, missions, rescues, near_misses, rubble_cleared, trait</code></td><td>Tracks lifetime per-unit operational history and unlocks persistent Veteran Traits.</td></tr>
  </tbody>
</table>

<!-- ==================== CHAPTER 12 ==================== -->
<h2>12. Automated Verification, Benchmarks &amp; Storage Hygiene</h2>

{fig14_bench}

<table>
  <thead>
    <tr><th style="width:36%;">Automated Test Suite (<code>tests/test_swarmx_suite.py</code>)</th><th style="width:52%;">Verified Coverage</th><th style="width:12%;">Status</th></tr>
  </thead>
  <tbody>
    <tr><td><code>test_python_modules_compile</code></td><td>Bytecode compilation across all core Python modules (<code>bridge/</code>, <code>mapping/</code>, <code>ai/</code>, <code>tools/</code>)</td><td><strong>PASS</strong></td></tr>
    <tr><td><code>test_edge_ai_commander_explain_and_vlm</code></td><td>Bilingual EN/FR NL Commander directives, Rover Explainability, and OpenCV Stage-1 VLM</td><td><strong>PASS</strong></td></tr>
    <tr><td><code>test_showcase_cbf_chaos_auction_entropy_and_mesh3d</code></td><td>Chaos injection, CBF saves, Contract-Net auctions, staleness bounds, 100 m room subdivision, 3D mesh export</td><td><strong>PASS</strong></td></tr>
    <tr><td><code>test_blueprint_osm_plugins_dataset_and_campaign</code></td><td>Blueprint vectorizer, OSM import, Plugin SDK hot-reload, YOLO dataset export, 5-Mission Campaign, all 4 web UIs</td><td><strong>PASS</strong></td></tr>
    <tr><td><code>test_audit_fixes_multifloor_terrains_city_cbf_rl_and_report</code></td><td>5 km <code>GridConfig</code> OOM guard, CBF <code>h &lt;= 0</code> hard stop, RL critic persistence, 3F Demo, 120 m Terrain, 5 km Mega City, HTML report &amp; Cinema API</td><td><strong>PASS</strong></td></tr>
  </tbody>
</table>

<div class="page-break"></div>

<!-- ==================== CHAPTER 13 ==================== -->
<h2>13. Deployment, Windows Launchers, Troubleshooting &amp; Plugin SDK</h2>

<h3>13.1 One-Click Windows Launchers &amp; CLI Commands</h3>
<pre># 1. Install dependencies (FastAPI, Uvicorn, Pydantic, NumPy, Pillow, OpenCV, HTTPX)
pip install -r requirements.txt

# 2. Windows 1-Click Launchers (all repo-relative with /api/health readiness polling)
start_swarmx.bat         # Starts FastAPI bridge on :8000, waits for /api/health, opens /
demo_judge.bat           # 4-mode Demo Launcher: [1] Web 3F Showcase  [2] Isaac Ultra RTX
                         #                       [3] Isaac PhysX      [4] Isaac Simple
clean_swarmx.bat         # Safe Auto-Cleaner: removes __pycache__, raw PNGs, old exports
                         # Preserves all code, assets, newest recording/MP4 &amp; swarmx.db

# 3. Optional Zero-Cost Local Edge GenAI ($0.00)
ollama pull gemma3:4b

# 4. Run full 5-suite automated regression harness
python tests/test_swarmx_suite.py</pre>

<h3>13.2 Extending SWARM-X via the Drop-In Plugin SDK</h3>
<p>Researchers can benchmark custom multi-robot exploration algorithms without editing core runtime code by dropping a Python file into <code>plugins/</code> exporting <code>PLUGIN_META</code> and <code>compute_targets(ctx)</code>:</p>
<pre># plugins/my_custom_policy.py
PLUGIN_META = {{"id": "my_custom_policy", "name": "My Custom Policy", "description": "Custom frontier selector"}}

def compute_targets(ctx: dict) -&gt; dict:
    # ctx provides: robots, frontiers, arena_half_size_m, step
    return {{r["id"]: ctx["frontiers"][idx % len(ctx["frontiers"])]
             for idx, r in enumerate(ctx["robots"]) if r["active"] and ctx["frontiers"]}}
# Reload live via: GET http://127.0.0.1:8000/api/plugins?reload=true</pre>

<h3>13.3 Operational Troubleshooting Quick Reference</h3>
<table>
  <thead>
    <tr><th style="width:30%;">Observed Symptom</th><th style="width:70%;">Verified Resolution</th></tr>
  </thead>
  <tbody>
    <tr><td>Browser shows "Connection Refused" on launch</td><td>Use <code>start_swarmx.bat</code> or <code>demo_judge.bat</code> (polls <code>/api/health</code> before opening the browser).</td></tr>
    <tr><td>Ollama shows "Deterministic Edge" instead of <code>gemma3:4b</code></td><td>Ensure Ollama is running locally (<code>ollama serve</code>) and <code>ollama pull gemma3:4b</code> completed; toggle <em>Ollama RTX</em> ON in Live Operations.</td></tr>
    <tr><td>Exports folder grows large after many renders</td><td>Double-click <code>clean_swarmx.bat</code> — safely reclaims 90%+ temporary caches/frames while keeping <code>swarmx.db</code> and all code intact.</td></tr>
    <tr><td>Isaac Sim 3D upper floors occlude Floor 1</td><td>Use the <code>F1 / F2 / F3 / F4 / All</code> buttons on <code>/</code> to isolate any floor live in Isaac Sim, or switch <code>Cam:</code> to <code>Auto-Orbit 360°</code> or <code>Top-Down Cutaway</code>.</td></tr>
  </tbody>
</table>

<div class="theorem-box">
  <strong>Conclusion &amp; Readiness Summary:</strong> SWARM-X delivers a fully verified, zero-CDN, zero-API-cost autonomous multi-robot search-and-rescue digital twin spanning 30 m multi-floor buildings, 120 m organic disaster biomes, and 5 km Mega Cities — uniting formal CBF safety, PPO reinforcement learning, local Ollama Edge GenAI, and photorealistic NVIDIA Isaac Sim RTX visualization in one reproducible Windows workstation package.
</div>

</body>
</html>
"""
    TMP_HTML.parent.mkdir(parents=True, exist_ok=True)
    TMP_HTML.write_text(html, encoding="utf-8")

    if not os.path.exists(EDGE_EXE):
        raise FileNotFoundError(f"Microsoft Edge not found at {EDGE_EXE}")

    cmd = [
        EDGE_EXE,
        "--headless",
        "--disable-gpu",
        "--no-sandbox",
        "--no-pdf-header-footer",
        f"--print-to-pdf={str(OUT_PDF)}",
        TMP_HTML.resolve().as_uri(),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if proc.returncode != 0 or not OUT_PDF.exists():
        raise RuntimeError(f"Edge PDF build failed (rc={proc.returncode}): {proc.stderr}")

    try:
        TMP_HTML.unlink(missing_ok=True)
    except Exception:
        pass
    return OUT_PDF


if __name__ == "__main__":
    pdf_path = build_report_pdf()
    print(f"GENERATED EXPANDED PDF: {pdf_path} ({pdf_path.stat().st_size / 1024:.1f} KB)")
