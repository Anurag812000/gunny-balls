#!/usr/bin/env python3
"""
Launcher alias for Gunny Balls Vision System.
Delegates directly to run_live_camera.py preserving all command-line arguments.
Ensures 'python3 runlivecamera.py' and 'python3 run_live_camera.py' work identically.
"""

import os
import sys
import subprocess

if __name__ == "__main__":
    current_dir = os.path.dirname(os.path.abspath(__file__))
    target_script = os.path.join(current_dir, "run_live_camera.py")
    if not os.path.isfile(target_script):
        nested_cand = os.path.join(current_dir, "Ganny_Ball_5_balls - Copy", "run_live_camera.py")
        if os.path.isfile(nested_cand):
            target_script = nested_cand

    cmd = [sys.executable, target_script] + sys.argv[1:]
    sys.exit(subprocess.call(cmd))
