"""
SWARM-X Live Browser 1080p Demo Recorder (Edge CDP)
===================================================
Boots a local SWARM-X FastAPI server + headless Microsoft Edge (1920x1080)
and captures REAL LIVE MOVING VIDEO CLIPS of the running 3D/2D web app:
  1. exports/_live_clips/01_live_ops.mp4        (Multi-floor blind exploration + UAVs + 3D orbit + Edge AI cmd)
  2. exports/_live_clips/02_outdoor_biomes.mp4  (120m Earthquake Village -> 120m Plane Crash live 3D + orbit)
  3. exports/_live_clips/03_mega_city_5km.mp4   (5km x 5km Mega City live 3D exploration + orbit)
  4. exports/_live_clips/04_analytics_live.mp4  (Telemetry & Replay Lab live 3D map, replay & charts)
"""

from __future__ import annotations

import asyncio
import base64
import json
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import websockets

BASE_DIR = Path(__file__).resolve().parent.parent
CLIPS_DIR = BASE_DIR / "exports" / "_live_clips"
EDGE_EXE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
PORT = 8012
CDP_PORT = 9231
W, H = 1920, 1080
CAPTURE_FPS = 12


def _get_ffmpeg() -> str:
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def _http_post(path: str, payload: Optional[dict] = None) -> dict:
    data = json.dumps(payload or {}).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}{path}",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=15) as r:
        return json.loads(r.read().decode("utf-8"))


class CDPClient:
    def __init__(self, ws):
        self.ws = ws
        self._id = 0

    async def call(self, method: str, params: Optional[dict] = None) -> dict:
        self._id += 1
        cid = self._id
        await self.ws.send(json.dumps({"id": cid, "method": method, "params": params or {}}))
        while True:
            raw = await self.ws.recv()
            msg = json.loads(raw)
            if msg.get("id") == cid:
                return msg.get("result", {})

    async def navigate(self, url: str, wait_s: float = 2.0):
        await self.call("Page.navigate", {"url": url})
        await asyncio.sleep(wait_s)

    async def eval_js(self, expr: str):
        return await self.call("Runtime.evaluate", {"expression": expr, "awaitPromise": False})

    async def mouse_drag(self, x0: int, y0: int, x1: int, y1: int, steps: int = 8):
        await self.call("Input.dispatchMouseEvent", {"type": "mousePressed", "x": x0, "y": y0, "button": "left", "clickCount": 1})
        for i in range(1, steps + 1):
            t = i / steps
            await self.call("Input.dispatchMouseEvent", {"type": "mouseMoved", "x": x0 + (x1 - x0) * t, "y": y0 + (y1 - y0) * t, "button": "left"})
            await asyncio.sleep(0.015)
        await self.call("Input.dispatchMouseEvent", {"type": "mouseReleased", "x": x1, "y": y1, "button": "left", "clickCount": 1})

    async def grab_rgb(self) -> np.ndarray:
        res = await self.call("Page.captureScreenshot", {"format": "jpeg", "quality": 88})
        b = base64.b64decode(res["data"])
        arr = np.frombuffer(b, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            return np.zeros((H, W, 3), dtype=np.uint8)
        if bgr.shape[1] != W or bgr.shape[0] != H:
            bgr = cv2.resize(bgr, (W, H), interpolation=cv2.INTER_LINEAR)
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


async def record_clip(
    cdp: CDPClient,
    out_mp4: Path,
    duration_sec: float,
    orbit_canvas: bool = True,
    mid_actions: Optional[list] = None,
):
    ffmpeg_exe = _get_ffmpeg()
    n_frames = int(round(duration_sec * CAPTURE_FPS))
    log_f = (CLIPS_DIR / f"{out_mp4.stem}.log").open("wb")
    proc = subprocess.Popen(
        [
            ffmpeg_exe, "-y",
            "-f", "rawvideo", "-vcodec", "rawvideo",
            "-s", f"{W}x{H}", "-pix_fmt", "rgb24", "-r", str(CAPTURE_FPS),
            "-i", "-",
            "-c:v", "libx264", "-preset", "faster", "-crf", "19", "-pix_fmt", "yuv420p",
            str(out_mp4),
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=log_f,
    )
    fired = set()
    print(f"[REC] Recording {out_mp4.name} ({n_frames} live frames @ {CAPTURE_FPS}fps)...", flush=True)
    for i in range(n_frames):
        t0 = time.perf_counter()
        frac = i / max(1, n_frames - 1)
        if mid_actions:
            for idx, (trigger_frac, fn) in enumerate(mid_actions):
                if idx not in fired and frac >= trigger_frac:
                    fired.add(idx)
                    await fn()
        # Gentle 3D camera orbit drag every few frames so the 3D viewport feels alive
        if orbit_canvas and i > 4 and i % 6 == 0:
            await cdp.mouse_drag(480, 520, 502, 520, steps=3)
        rgb = await cdp.grab_rgb()
        assert proc.stdin is not None
        proc.stdin.write(rgb.tobytes())
        dt = time.perf_counter() - t0
        sleep_s = (1.0 / CAPTURE_FPS) - dt
        if sleep_s > 0.005:
            await asyncio.sleep(sleep_s)

    assert proc.stdin is not None
    proc.stdin.close()
    rc = proc.wait()
    log_f.close()
    if rc != 0:
        raise RuntimeError(f"FFmpeg clip encode failed for {out_mp4.name} (rc={rc})")
    print(f"      -> Saved {out_mp4.name} ({out_mp4.stat().st_size / (1024*1024):.2f} MB)", flush=True)


async def run_recording_session():
    CLIPS_DIR.mkdir(parents=True, exist_ok=True)
    srv = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "bridge.server:app", "--host", "127.0.0.1", "--port", str(PORT)],
        cwd=str(BASE_DIR),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    udir = tempfile.mkdtemp(prefix="swarmx_edge_rec_")
    edge = subprocess.Popen(
        [
            EDGE_EXE,
            "--headless=new",
            "--disable-gpu-sandbox",
            "--no-sandbox",
            f"--window-size={W},{H}",
            f"--remote-debugging-port={CDP_PORT}",
            f"--user-data-dir={udir}",
            "about:blank",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    try:
        # Wait for FastAPI server
        for _ in range(60):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/api/health", timeout=1) as r:
                    if r.status == 200:
                        break
            except Exception:
                time.sleep(0.25)
        else:
            raise RuntimeError("SWARM-X server failed to start on port 8012")

        # Wait for Edge CDP websocket
        ws_url = None
        for _ in range(60):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{CDP_PORT}/json", timeout=1) as r:
                    for tab in json.loads(r.read().decode()):
                        if tab.get("type") == "page" and "webSocketDebuggerUrl" in tab:
                            ws_url = tab["webSocketDebuggerUrl"]
                            break
                if ws_url:
                    break
            except Exception:
                time.sleep(0.25)
        if not ws_url:
            raise RuntimeError("Edge CDP websocket not found")

        async with websockets.connect(ws_url, max_size=32 * 1024 * 1024) as ws:
            cdp = CDPClient(ws)
            await cdp.call("Page.enable")
            await cdp.call(
                "Emulation.setDeviceMetricsOverride",
                {"width": W, "height": H, "deviceScaleFactor": 1, "mobile": False},
            )

            # ── CLIP 1: Multi-Floor Blind Operations (Live 3D + UAVs + Edge AI Cmd) ──
            _http_post("/api/demo/launch", {"mode": "hospital"})
            await cdp.navigate(f"http://127.0.0.1:{PORT}/", wait_s=2.2)
            _http_post("/api/control", {"action": "start"})
            await asyncio.sleep(0.8)

            async def _send_ai_cmd():
                try:
                    _http_post("/api/commander", {"command": "Send 3 scouts NE and check Floor 2"})
                except Exception:
                    pass

            async def _switch_policy_auction():
                try:
                    _http_post("/api/policy", {"policy": "auction"})
                except Exception:
                    pass

            await record_clip(
                cdp,
                CLIPS_DIR / "01_live_ops.mp4",
                duration_sec=16.0,
                orbit_canvas=True,
                mid_actions=[(0.35, _send_ai_cmd), (0.68, _switch_policy_auction)],
            )

            # ── CLIP 2: 120m Outdoor Biomes (Earthquake Village -> Plane Crash) ──
            ev = _http_post("/api/map/terrain", {"terrain_id": "earthquake_village", "half_size_m": 60.0, "entrance_edge": "west", "num_survivors": 5, "num_hazards": 3})
            _http_post("/api/map/apply", {"spec": ev["spec"], "half_size_m": 60.0, "num_robots": 8, "num_floors": 1})
            await cdp.navigate(f"http://127.0.0.1:{PORT}/", wait_s=2.0)
            _http_post("/api/control", {"action": "start"})
            await asyncio.sleep(0.8)

            async def _switch_plane_crash():
                pc = _http_post("/api/map/terrain", {"terrain_id": "plane_crash", "half_size_m": 60.0, "entrance_edge": "west", "num_survivors": 5, "num_hazards": 3})
                _http_post("/api/map/apply", {"spec": pc["spec"], "half_size_m": 60.0, "num_robots": 8, "num_floors": 1})
                _http_post("/api/control", {"action": "start"})
                await asyncio.sleep(1.0)

            await record_clip(
                cdp,
                CLIPS_DIR / "02_outdoor_biomes.mp4",
                duration_sec=15.0,
                orbit_canvas=True,
                mid_actions=[(0.50, _switch_plane_crash)],
            )

            # ── CLIP 3: 5 km x 5 km Mega City Live 3D Exploration ──
            mc = _http_post("/api/map/city", {"city_id": "downtown_metropolis", "half_size_m": 2500.0, "num_survivors": 6, "num_hazards": 4})
            _http_post("/api/map/apply", {"spec": mc["spec"], "half_size_m": 2500.0, "num_robots": 8, "num_floors": 1})
            await cdp.navigate(f"http://127.0.0.1:{PORT}/", wait_s=2.2)
            _http_post("/api/control", {"action": "start"})
            await asyncio.sleep(1.0)
            await record_clip(
                cdp,
                CLIPS_DIR / "03_mega_city_5km.mp4",
                duration_sec=14.0,
                orbit_canvas=True,
            )

            # ── CLIP 4: Telemetry & Replay Lab (/analytics) Live ──
            _http_post("/api/demo/launch", {"mode": "hospital"})
            _http_post("/api/control", {"action": "start"})
            await asyncio.sleep(4.0)
            await cdp.navigate(f"http://127.0.0.1:{PORT}/analytics", wait_s=2.2)

            async def _scroll_analytics():
                await cdp.eval_js("window.scrollTo({top: 380, behavior: 'smooth'})")

            async def _scroll_analytics_top():
                await cdp.eval_js("window.scrollTo({top: 0, behavior: 'smooth'})")

            await record_clip(
                cdp,
                CLIPS_DIR / "04_analytics_live.mp4",
                duration_sec=14.0,
                orbit_canvas=False,
                mid_actions=[(0.42, _scroll_analytics), (0.78, _scroll_analytics_top)],
            )

    finally:
        edge.terminate()
        srv.terminate()
        try:
            edge.wait(timeout=3)
            srv.wait(timeout=3)
        except Exception:
            edge.kill()
            srv.kill()
    print("[REC] All 4 live moving 1080p clips recorded successfully!", flush=True)


if __name__ == "__main__":
    asyncio.run(run_recording_session())
