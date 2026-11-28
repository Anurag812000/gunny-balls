import type { InspectionSettings } from './types';

// Settings-form defaults shown until the backend reports the active pipeline settings.
// (Fabricated demo balls / metrics / PLC state were removed: the dashboard only shows
// values published by the vision process.)
export const INITIAL_SETTINGS: InspectionSettings = {
  exposureUs: 35000, // Canonical default 35000 µs (35 ms)
  gainDb: 3.0,
  requiredBalls: 5,
  minDiameterMm: 40.0,
  confThreshold: 0.10,
  iouThreshold: 0.68,
  imgsz: 512,
  maxCoastFrames: 3,
};
