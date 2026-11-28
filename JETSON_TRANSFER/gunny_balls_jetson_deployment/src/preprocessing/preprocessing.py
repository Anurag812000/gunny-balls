"""
Gunny Balls Production Image Preprocessing Module

Designed to enhance raw camera/video frames prior to YOLO inference.
Compensates for underexposure, poor contrast, and dull ball edges on industrial lines
WITHOUT retraining the existing YOLO model.

Pipeline:
  1. Contrast Limited Adaptive Histogram Equalization (CLAHE) on Luminance (LAB color space)
  2. Controlled Unsharp Masking (Sharpening)
"""

import cv2
import numpy as np


class GunnyBallPreprocessor:
    def __init__(self, clahe_clip_limit: float = 2.5, tile_grid_size: tuple = (8, 8), sharpen_strength: float = 0.8):
        """
        Initialize the preprocessor with validated optimal parameters.
        
        Args:
            clahe_clip_limit (float): Clip limit for CLAHE (default 2.5).
            tile_grid_size (tuple): Grid size for CLAHE local tiles (default (8, 8)).
            sharpen_strength (float): Unsharp masking strength (default 0.8).
        """
        self.clahe_clip_limit = clahe_clip_limit
        self.tile_grid_size = tile_grid_size
        self.sharpen_strength = sharpen_strength
        self.clahe = cv2.createCLAHE(clipLimit=self.clahe_clip_limit, tileGridSize=self.tile_grid_size)

    def process(self, frame: np.ndarray) -> np.ndarray:
        """
        Enhance a single raw BGR frame.
        
        Args:
            frame (np.ndarray): Input BGR image (H, W, 3).
            
        Returns:
            np.ndarray: Enhanced BGR image ready for YOLO inference.
        """
        if frame is None or frame.size == 0:
            return frame

        # Step 1: LAB Color Space CLAHE (Enhances contrast without distorting color channels)
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        enhanced_l = self.clahe.apply(l)
        enhanced_lab = cv2.merge((enhanced_l, a, b))
        clahe_bgr = cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2BGR)

        # Step 2: Unsharp Masking (Edge enhancement for ball boundary delineation)
        if self.sharpen_strength > 0:
            blurred = cv2.GaussianBlur(clahe_bgr, (0, 0), 2.0)
            enhanced_bgr = cv2.addWeighted(clahe_bgr, 1.0 + self.sharpen_strength, blurred, -self.sharpen_strength, 0)
            return enhanced_bgr

        return clahe_bgr


# Global singleton instance for convenient functional usage
_default_preprocessor = GunnyBallPreprocessor()


def preprocess_frame(frame: np.ndarray) -> np.ndarray:
    """Convenience function to preprocess a frame using optimal settings."""
    return _default_preprocessor.process(frame)


if __name__ == "__main__":
    import time
    # Quick self-test and latency benchmark
    test_img = np.random.randint(40, 100, (1024, 1916, 3), dtype=np.uint8)
    prep = GunnyBallPreprocessor()
    
    # Warmup
    _ = prep.process(test_img)
    
    t0 = time.time()
    for _ in range(50):
        _ = prep.process(test_img)
    elapsed = (time.time() - t0) / 50 * 1000.0
    print(f"Preprocessor benchmark on 1916x1024 frame: {elapsed:.2f} ms per frame ({1000.0/elapsed:.1f} FPS)")
