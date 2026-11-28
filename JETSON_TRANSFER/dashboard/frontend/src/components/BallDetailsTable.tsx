import React from 'react';
import { ListOrdered, Check, X, Radio } from 'lucide-react';
import type { BallDetection, TelemetryStreamState } from '../types';

interface BallDetailsTableProps {
  balls: BallDetection[];
  minDiameterMm: number;
  streamState: TelemetryStreamState;
}

export const BallDetailsTable: React.FC<BallDetailsTableProps> = ({
  balls,
  minDiameterMm,
  streamState,
}) => {
  const isWaiting = streamState === 'waiting';

  return (
    <div className="panel-container table-panel">
      <div className="panel-header">
        <div className="panel-title-group">
          <ListOrdered size={16} className="text-neon" />
          <h3 className="panel-title">
            ACTIVE TRACKED BALLS ({isWaiting ? '—' : balls.length})
          </h3>
        </div>
        {streamState === 'waiting' && (
          <span className="badge badge-waiting font-mono">WAITING FOR DATA</span>
        )}
        {streamState === 'live' && (
          <span className="badge badge-tech font-mono">BYTETRACK + 3-FRAME KALMAN</span>
        )}
        {streamState !== 'waiting' && streamState !== 'live' && (
          <span className="badge badge-amber font-mono">LAST RECEIVED &mdash; NOT LIVE</span>
        )}
      </div>

      <div className="table-responsive-wrapper">
        <table className="balls-table">
          <thead>
            <tr>
              <th>ID</th>
              <th>STATUS</th>
              <th>DIAMETER</th>
              <th>CONFIDENCE</th>
              <th>VELOCITY</th>
              <th>BBOX [X,Y,W,H]</th>
              <th>QUALIFICATION</th>
            </tr>
          </thead>
          <tbody>
            {isWaiting ? (
              <tr>
                <td colSpan={7} className="table-empty">
                  <div className="table-empty-waiting">
                    <Radio size={16} className="text-amber animate-pulse" />
                    <span>WAITING FOR TELEMETRY STREAM... (NO CURRENT DETECTIONS)</span>
                  </div>
                </td>
              </tr>
            ) : balls.length === 0 ? (
              <tr>
                <td colSpan={7} className="table-empty">
                  No active balls detected in circular pan ROI
                </td>
              </tr>
            ) : (
              balls.map((ball) => {
                const isQualifying = ball.diameterMm >= minDiameterMm;
                const isCoasting = ball.status === 'coasting';
                const bw = ball.bbox[2] - ball.bbox[0];
                const bh = ball.bbox[3] - ball.bbox[1];

                return (
                  <tr
                    key={ball.id}
                    className={`table-row ${isQualifying ? 'row-qualifying' : 'row-undersized'}`}
                  >
                    {/* ID */}
                    <td className="cell-id font-mono">
                      #{ball.id}
                      {streamState !== 'live' && (
                        <span className="tag-row-stale"> [FROZEN]</span>
                      )}
                    </td>

                    {/* STATUS */}
                    <td>
                      <span
                        className={`status-pill ${
                          isCoasting ? 'pill-cyan' : 'pill-green'
                        }`}
                      >
                        {isCoasting ? 'COASTING' : 'MATCHED'}
                      </span>
                    </td>

                    {/* DIAMETER */}
                    <td className="cell-diameter font-mono">
                      <div className="diameter-cell-content">
                        <span className={isQualifying ? 'text-neon font-bold' : 'text-amber'}>
                          {ball.diameterMm.toFixed(1)} mm
                        </span>
                        <div className="diameter-mini-bar">
                          <div
                            className={`mini-bar-fill ${
                              isQualifying ? 'bg-neon' : 'bg-amber'
                            }`}
                            style={{
                              width: `${Math.min(100, (ball.diameterMm / 60) * 100)}%`,
                            }}
                          ></div>
                        </div>
                      </div>
                    </td>

                    {/* CONFIDENCE */}
                    <td className="font-mono">
                      {(ball.confidence * 100).toFixed(0)}%
                    </td>

                    {/* VELOCITY */}
                    <td className="font-mono text-gray">
                      [{ball.velocity[0].toFixed(1)}, {ball.velocity[1].toFixed(1)}]
                    </td>

                    {/* BBOX */}
                    <td className="font-mono text-gray">
                      [{ball.bbox[0]}, {ball.bbox[1]}, {bw}, {bh}]
                    </td>

                    {/* QUALIFICATION */}
                    <td>
                      {isQualifying ? (
                        <span className="badge-qualify badge-pass">
                          <Check size={12} />
                          <span>PASS (&gt;{minDiameterMm}mm)</span>
                        </span>
                      ) : (
                        <span className="badge-qualify badge-fail">
                          <X size={12} />
                          <span>UNDERSIZED</span>
                        </span>
                      )}
                    </td>
                  </tr>
                );
              })
            )}
          </tbody>
        </table>
      </div>
    </div>
  );
};
