"""
YOLO Ball Detector with Integrated Validated Preprocessing

Supports:
  - Ultralytics PyTorch (.pt) weights
  - TensorRT Engine (.engine) for optimized inference on Jetson Nano
  - Integrated optical preprocessor (CLAHE + Sharpening)
"""

import os
import logging
from typing import List, Dict, Any, Optional
import numpy as np
from ultralytics import YOLO

from src.preprocessing.preprocessing import GunnyBallPreprocessor
from src.processing.post_filters import DetectionFilterManager

logger = logging.getLogger("GannyBall.Detector")


class BallDetector:
    def __init__(
        self,
        model_path: str = "models/deployment_model/best.pt",
        imgsz: int = 640,
        enable_preprocessing: bool = True,
        clahe_clip_limit: float = 2.5,
        sharpen_strength: float = 0.8,
        filter_config_path: str = "config/detection_regions.json"
    ):
        """
        Initialize the YOLO ball detector.

        Args:
            model_path (str): Path to YOLO weights (.pt or .engine).
            imgsz (int): Inference image dimension (optimal: 640).
            enable_preprocessing (bool): Enable validated CLAHE + Sharpening pipeline.
            clahe_clip_limit (float): CLAHE contrast limit.
            sharpen_strength (float): Unsharp masking strength.
            filter_config_path (str): Path to detection regions & exclusion zones config.
        """
        if not os.path.exists(model_path):
            dep_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
            cand_m = os.path.join(dep_root, model_path)
            if os.path.exists(cand_m):
                model_path = cand_m
            else:
                raise FileNotFoundError(f"Model file not found at {model_path}")

        logger.info(f"Loading YOLO model weights: {model_path} (imgsz={imgsz})")
        self.model = YOLO(model_path)
        self.imgsz = imgsz
        self.enable_preprocessing = enable_preprocessing

        if self.enable_preprocessing:
            self.preprocessor = GunnyBallPreprocessor(
                clahe_clip_limit=clahe_clip_limit,
                sharpen_strength=sharpen_strength
            )
            logger.info("Integrated GunnyBallPreprocessor enabled (CLAHE 2.5 + Sharpen 0.8)")
        else:
            self.preprocessor = None

        self.filter_mgr = None
        if filter_config_path:
            resolved_cfg = filter_config_path
            if not os.path.isabs(resolved_cfg) and not os.path.exists(resolved_cfg):
                dep_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
                cand_cfg = os.path.join(dep_root, resolved_cfg)
                if os.path.exists(cand_cfg):
                    resolved_cfg = cand_cfg

            if os.path.exists(resolved_cfg):
                self.filter_mgr = DetectionFilterManager(resolved_cfg)
                logger.info(f"Loaded DetectionFilterManager from {resolved_cfg}")
            else:
                logger.warning(f"Detection regions filter config not found at {filter_config_path}")

    def detect(
        self,
        frame: np.ndarray,
        conf_threshold: float = 0.40,
        iou_threshold: float = 0.30,
        imgsz: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """
        Run preprocessing and YOLO inference on a single frame.

        Args:
            frame (np.ndarray): Raw input frame (BGR).
            conf_threshold (float): Minimum detection confidence (default 0.40).
            iou_threshold (float): IoU NMS threshold (default 0.30).
            imgsz (int, optional): Override inference resolution.

        Returns:
            List[Dict[str, Any]]: List of detected balls.
        """
        if frame is None or frame.size == 0:
            return []

        # 1. Apply validated optical enhancement if enabled
        if self.enable_preprocessing and self.preprocessor is not None:
            processed_frame = self.preprocessor.process(frame)
        else:
            processed_frame = frame

        # 2. Run YOLO inference
        target_imgsz = imgsz if imgsz is not None else self.imgsz
        results = self.model.predict(
            processed_frame,
            imgsz=target_imgsz,
            conf=conf_threshold,
            iou=iou_threshold,
            verbose=False
        )

        detected_balls = []
        if not results:
            return detected_balls

        result = results[0]
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return detected_balls

        for box in boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            conf = float(box.conf[0])
            cls_id = int(box.cls[0])

            width = x2 - x1
            height = y2 - y1
            center_x = x1 + (width / 2.0)
            center_y = y1 + (height / 2.0)
            area = width * height

            ball_data = {
                "class_id": cls_id,
                "confidence": conf,
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
                "center_x": center_x,
                "center_y": center_y,
                "width_px": width,
                "height_px": height,
                "area_px": area
            }
            detected_balls.append(ball_data)

        # Apply post-inference spatial & geometric filters
        if self.filter_mgr is not None:
            accepted, _ = self.filter_mgr.filter_detections(
                detected_balls,
                apply_exclusion=True,
                apply_roi=True,
                apply_geom=True
            )
            return accepted

        return detected_balls
