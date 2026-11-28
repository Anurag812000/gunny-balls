"""
Root Wrapper for Gunny Balls Live Industrial Inspection Application.
Invokes gunny_balls_jetson_deployment/run_live.py with all CLI options preserved.
"""

import os
import sys
import subprocess

if __name__ == "__main__":
    script_path = os.path.join(
        os.path.dirname(__file__),
        "gunny_balls_jetson_deployment",
        "run_live.py"
    )
    cmd = [sys.executable, script_path] + sys.argv[1:]
    sys.exit(subprocess.call(cmd))
