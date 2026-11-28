import React from 'react';
import { Gauge, Clock, Cpu, Film, Server } from 'lucide-react';
import type { TelemetryMetrics, TelemetryStreamState } from '../types';

interface PerformanceMetricsProps {
  metrics: TelemetryMetrics | null;
  streamState: TelemetryStreamState;
}

export const PerformanceMetrics: React.FC<PerformanceMetricsProps> = ({ metrics, streamState }) => {
  const hasData = metrics !== null && streamState !== 'waiting';

  return (
    <div className="panel-container perf-panel">
      <div className="panel-header">
        <div className="panel-title-group">
          <Gauge size={16} className="text-neon" />
          <h3 className="panel-title">PIPELINE TELEMETRY</h3>
        </div>
        {streamState === 'waiting' && (
          <span className="badge badge-waiting">WAITING FOR DATA</span>
        )}
        {streamState === 'live' && (
          <span className="badge badge-tech">LIVE (10 Hz)</span>
        )}
        {streamState !== 'waiting' && streamState !== 'live' && (
          <span className="badge badge-amber">LAST RECEIVED, NOT LIVE</span>
        )}
      </div>

      <div className="perf-grid">
        {/* Camera FPS */}
        <div className="perf-stat-item">
          <div className="perf-label-row">
            <Film size={13} className="text-gray" />
            <span className="perf-label">CAMERA FPS</span>
          </div>
          <div className="perf-value-row">
            <span className={`perf-value font-mono ${hasData ? 'text-neon' : 'text-gray'}`}>
              {hasData ? metrics.cameraFps.toFixed(1) : 'N/A'}
            </span>
            <span className="perf-unit">FPS</span>
          </div>
          <span className="perf-meta">
            {hasData ? (streamState === 'live' ? 'GigE Acquisition' : 'Frozen / Last Known') : 'Unavailable'}
          </span>
        </div>

        {/* AI Inference Latency */}
        <div className="perf-stat-item">
          <div className="perf-label-row">
            <Cpu size={13} className="text-neon" />
            <span className="perf-label">YOLO LATENCY</span>
          </div>
          <div className="perf-value-row">
            <span className={`perf-value font-mono ${hasData ? 'text-neon' : 'text-gray'}`}>
              {hasData ? metrics.aiLatencyMs.toFixed(1) : 'N/A'}
            </span>
            <span className="perf-unit">ms</span>
          </div>
          <span className="perf-meta">
            {hasData ? `${metrics.aiFps.toFixed(1)} FPS Throughput` : 'Unavailable'}
          </span>
        </div>

        {/* Frame Age */}
        <div className="perf-stat-item">
          <div className="perf-label-row">
            <Clock size={13} className="text-gray" />
            <span className="perf-label">FRAME AGE</span>
          </div>
          <div className="perf-value-row">
            <span className={`perf-value font-mono ${hasData ? 'text-neon' : 'text-gray'}`}>
              {hasData ? metrics.frameAgeMs.toFixed(1) : 'N/A'}
            </span>
            <span className="perf-unit">ms</span>
          </div>
          <span className="perf-meta">
            {hasData ? 'Pipeline Lag' : 'Unavailable'}
          </span>
        </div>

        {/* Hardware & Model */}
        <div className="perf-stat-item perf-stat-wide">
          <div className="perf-label-row">
            <Server size={13} className="text-gray" />
            <span className="perf-label">COMPUTE ENGINE &amp; MODEL SPEC</span>
          </div>
          <div className="perf-info-block font-mono">
            <div>
              <strong className="text-white">HW:</strong>{' '}
              {hasData ? metrics.device : 'NVIDIA Orin Nano (CUDA:0) [STANDBY]'}
            </div>
            <div>
              <strong className="text-white">MDL:</strong>{' '}
              {hasData ? metrics.model : 'YOLOv11s (final_model.pt @ 640px)'}
            </div>
            <div>
              <strong className="text-white">RES:</strong>{' '}
              {hasData ? metrics.imageResolution : '1224 x 1024 px [STANDBY]'}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
