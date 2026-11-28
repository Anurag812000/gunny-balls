#!/usr/bin/env python3
"""
Root Launcher for Gunny Balls Real-Time Live Camera Vision System

Launches gunny_balls_jetson_deployment/live_camera_app.py directly from repository root.
Automatically selects CUDA-enabled Python environment (e.g. Python 3.11 with RTX 4050 GPU PyTorch)
so live inference runs at maximum GPU speed (>23 FPS) rather than defaulting to CPU.
"""

import os
import sys
import subprocess
import shutil

def get_best_python():
    # 1. Check if current python has CUDA
    try:
        import torch
        if torch.cuda.is_available():
            return sys.executable
    except Exception:
        pass

    # 2. Candidate Python installations with CUDA support
    known_cuda_pythons = [
        "/usr/bin/python3",
        "/usr/local/bin/python3",
    ]
    for p in known_cuda_pythons:
        if os.path.exists(p):
            try:
                out = subprocess.check_output([p, "-c", "import torch; print(torch.cuda.is_available())"], text=True)
                if "True" in out:
                    return p
            except Exception:
                pass

    # 3. Check py launcher for python 3.11
    py_launcher = shutil.which("py")
    if py_launcher:
        try:
            out = subprocess.check_output(["py", "-3.11", "-c", "import torch; print(torch.cuda.is_available())"], text=True)
            if "True" in out:
                return ["py", "-3.11"]
        except Exception:
            pass

    return sys.executable

if __name__ == "__main__":
    target_script = "live_camera_app_optimized.py"
    cleaned_args = []
    for arg in sys.argv[1:]:
        if arg == "--legacy":
            target_script = "live_camera_app.py"
        else:
            cleaned_args.append(arg)

    cand_nested = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "gunny_balls_jetson_deployment",
        target_script
    )
    cand_direct = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        target_script
    )
    script_path = cand_nested if os.path.isfile(cand_nested) else cand_direct

    best_py = get_best_python()
    if isinstance(best_py, list):
        cmd = best_py + [script_path] + cleaned_args
    else:
        cmd = [best_py, script_path] + cleaned_args

    print(f"[Launcher] Running live vision app with Python: {best_py}")
    sys.exit(subprocess.call(cmd))
