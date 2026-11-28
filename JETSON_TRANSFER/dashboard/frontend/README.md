# Gunny Balls Inspection Dashboard — React Frontend

Industrial single-screen operator dashboard for the **Gunny Balls Jetson Vision Inspection System**. Built with React 19, TypeScript, and Vite.

---

## Features
- **Industrial Design:** Black (`#06080b`) and neon-green (`#00ff66`) palette with high-contrast status chips.
- **Single-Screen 1080p Layout:** Zero vertical page scrolling at 1920×1080 resolution.
- **Real-Time Telemetry Stream:** Consumes live frame packets at ~10 Hz over WebSocket (`/ws/telemetry`).
- **Connection Health Watchdog:** Automatic staleness detection (>2.5s) and resilient reconnection backoff.
- **Frozen State Persistence:** Retains last valid frame on disconnect with prominent warning banner.
- **Simulation-Only Parameters:** Camera exposure (6000 µs), gain (3.0 dB), required balls (5), and min diameter (40 mm) sliders are simulation-only (no hardware writes).
- **Fullscreen Mode:** High-resolution camera feed with Esc-key exit and return controls.

---

## Configuration

Configured via Vite environment variable in `.env` or `.env.production`:

```bash
# Backend REST & WebSocket host (default: http://127.0.0.1:8000)
VITE_BACKEND_URL=http://127.0.0.1:8000
```

---

## Available Scripts

```bash
# Start development server with Hot Module Replacement (HMR)
npm run dev

# Run TypeScript type check and build production distribution into dist/
npm run build

# Preview production build locally on port 5173
npm run preview

# Run Oxlint static analysis linter
npm run lint
```

---

## Build Output

Running `npm run build` generates optimized production static assets in `dist/`:
- `dist/index.html` — Application entry point
- `dist/assets/index-*.css` — Complete scoped stylesheet (~21 kB)
- `dist/assets/index-*.js` — Minified JS bundle (~271 kB)

Can be hosted by any lightweight static web server (Vite preview, Nginx, or Python `http.server`) bound to `127.0.0.1`.
