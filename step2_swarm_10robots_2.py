import os
import runpy
import sys

PROJECT_ROOT = r"C:\isaacsim\swarm-x"
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

if __name__ == "__main__":
    runpy.run_path(os.path.join(PROJECT_ROOT, "sim", "step2_swarm_10robots.py"), run_name="__main__")
