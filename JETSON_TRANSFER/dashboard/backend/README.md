# Gunny Balls Jetson Inspection Dashboard — FastAPI Backend Scaffolding

This backend provides a standalone telemetry and API interface for the Gunny Balls Phase 11 vision inspection system on NVIDIA Jetson.

## Architecture & Safety Principles
- **Completely Isolated:** Located entirely within `dashboard/backend/`. Zero changes to existing vision applications, camera drivers, or Modbus PLC logic.
- **Zero Brokers & Databases:** No Redis, RabbitMQ, SQLite, or external DBs. Operates strictly in-memory.
- **No Duplicate Hardware Connections:** Does not open a secondary connection to the HIKROBOT GigE camera (`192.168.10.10:8000`) and does not initiate direct Modbus TCP writes to the Siemens S7-1200 PLC (`192.168.10.2:502`).
- **Industrial State Disambiguation:** Strictly distinguishes computed quorum conditions from acknowledged PLC register writes and physical actuator feedback.
- **Disabled Mutations:** `PATCH /api/settings` is guarded and disabled by default (`403 Forbidden`).

## Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/api/health` | Service status, IPC ingestion mode, and connectivity flags |
| `GET` | `/api/telemetry` | Snapshot from IPC cache (returns 503 if WAITING_FOR_DATA) |
| `GET` | `/api/telemetry/status` | Diagnostic metrics (packet counters, listener state, message age) |
| `GET` | `/api/settings` | Active baseline inspection parameters |
| `PATCH` | `/api/settings` | Safety-guarded mutation endpoint (disabled by default, returns 403) |
| `WS` | `/ws/telemetry` | WebSocket stream broadcasting IPC-fed frames at ~10 Hz |

## IPC Ingestion & Hardening (Phase 16)

The backend includes a hardened local UDP-based IPC consumer (`127.0.0.1:9099`) that ingests telemetry JSON datagrams from an external publisher (either the synthetic test generator or a future read-only vision publisher).

Key Hardening Guarantees:
- **Out-of-Order Rejection:** Delayed sequence numbers (`seq < last_accepted_seq`) are rejected without updating the cache or arrival timers.
- **Timestamp Guards:** Packets older than `max_payload_age_sec` (2.0s) or future-dated beyond `max_future_skew_sec` (5.0s) are rejected; rejected packets cannot refresh the monotonic arrival timer or restore `LIVE` state.
- **Conservative Restart Rule:** Sequence resets are accepted only if `seq <= 1` after confirmed progression (`last_seq >= 5`), or a massive reset to `seq <= 3` (`last_seq - seq >= 20`).
- **Production Status Normalization:** Production ByteTrack status `coasting_kalman` is deliberately normalized to `coasting` at the integration boundary.
- **Honest Input Source Disambiguation:** Differentiates `HIKROBOT_GIGE` from `SIMULATION_VIDEO_FALLBACK` and `NO_INPUT`. Recorded video fallback is never labeled as live GigE.

### Running Tests
Execute the unit and integration test suite:
```bash
python -m unittest discover -s tests -v
```

### Running the Synthetic Publisher
To stream synthetic test messages to the backend without running the production vision pipeline:
```bash
# Continuous 10 Hz synthetic stream:
python -m app.synthetic_publisher

# Transmit 30 frames and stop:
python -m app.synthetic_publisher --count 30

# Transmit burst then stop to test stale timeout (DATA_STALE):
python -m app.synthetic_publisher --stale-burst 20
```

## Installation & Running (Isolated Environment)

When ready to run in an isolated virtual environment:

```bash
# 1. Create a dedicated virtualenv
python -m venv .venv

# 2. Activate
source .venv/bin/activate  # Linux/Jetson
# or .venv\Scripts\activate on Windows

# 3. Install minimal requirements
pip install -r requirements.txt

# 4. Start the server
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

