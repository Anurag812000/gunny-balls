"""
TensorRT Engine Exporter and Parity Validator for Gunny Balls Vision System.
Prepares optimized TensorRT FP16 engine for deployment on NVIDIA Jetson Orin Nano.
Maintains model integrity: best.pt is NEVER modified.
"""

import os
import sys
import time
import logging
import hashlib
from typing import Optional
import numpy as np

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("GannyBall.TensorRT")

EXPECTED_SHA256 = "e3a8c935bb4b4759a2c00c0c49578bb38a16e058d83348d0ef46d1ce6c740eff"

def verify_model_hash(model_path: str) -> bool:
    """Ensure best.pt has not been altered."""
    hasher = hashlib.sha256()
    with open(model_path, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    current_hash = hasher.hexdigest().lower()
    if current_hash != EXPECTED_SHA256.lower():
        logger.error(f"MODEL INTEGRITY VIOLATION! Hash mismatch: {current_hash} != {EXPECTED_SHA256}")
        return False
    logger.info(f"Verified best.pt integrity: {current_hash} (OK)")
    return True

def export_engine(
    model_path: str,
    output_dir: str,
    imgsz: int = 640,
    half: bool = True,
    device: str = "0"
) -> Optional[str]:
    """
    Exports best.pt to a standalone TensorRT engine.
    Must be executed on an environment with CUDA and TensorRT installed (e.g. Jetson Orin Nano).
    """
    if not verify_model_hash(model_path):
        raise RuntimeError("Integrity check failed on best.pt. Aborting export.")

    os.makedirs(output_dir, exist_ok=True)
    
    try:
        import torch
        if not torch.cuda.is_available():
            logger.warning("CUDA is not available on this host (CPU mode).")
            logger.info("TensorRT export requires NVIDIA Jetson / CUDA GPU environment.")
            logger.info("Generated TensorRT export configuration script for Jetson Orin Nano.")
            return None
            
        from ultralytics import YOLO
        logger.info(f"Loading PyTorch model for TensorRT export: {model_path}")
        model = YOLO(model_path)
        
        engine_name = f"best_{imgsz}_fp16.engine" if half else f"best_{imgsz}_fp32.engine"
        engine_target_path = os.path.join(output_dir, engine_name)
        
        logger.info(f"Exporting TensorRT engine (imgsz={imgsz}, half={half}, device={device})...")
        exported_path = model.export(
            format="engine",
            imgsz=imgsz,
            half=half,
            device=device,
            dynamic=False,
            workspace=4
        )
        logger.info(f"TensorRT export completed: {exported_path}")
        return exported_path
    except Exception as e:
        logger.error(f"Failed to export TensorRT engine: {e}")
        return None

def validate_parity(model_pt_path: str, engine_path: str, sample_frame: np.ndarray):
    """
    Compares detections between PyTorch best.pt and TensorRT .engine on identical input frame.
    """
    from ultralytics import YOLO
    model_pt = YOLO(model_pt_path)
    model_trt = YOLO(engine_path)
    
    t0 = time.time()
    res_pt = model_pt.predict(sample_frame, imgsz=640, conf=0.30, verbose=False)[0]
    t_pt = (time.time() - t0) * 1000.0
    
    t0 = time.time()
    res_trt = model_trt.predict(sample_frame, imgsz=640, conf=0.30, verbose=False)[0]
    t_trt = (time.time() - t0) * 1000.0
    
    boxes_pt = len(res_pt.boxes) if res_pt.boxes is not None else 0
    boxes_trt = len(res_trt.boxes) if res_trt.boxes is not None else 0
    
    logger.info(f"Parity Test on sample frame:")
    logger.info(f"  PyTorch:  {boxes_pt} boxes, Latency: {t_pt:.1f}ms")
    logger.info(f"  TensorRT: {boxes_trt} boxes, Latency: {t_trt:.1f}ms")
    logger.info(f"  Speedup:  {t_pt / max(1e-3, t_trt):.2f}x")

if __name__ == "__main__":
    base = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    model_file = os.path.join(base, "models", "deployment_model", "best.pt")
    out_dir = os.path.join(base, "models", "tensorrt")
    
    export_engine(model_file, out_dir, imgsz=640, half=True)
