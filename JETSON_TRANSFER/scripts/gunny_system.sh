#!/bin/bash
# =============================================================================
# Gunny Balls Inspection System — control script (compatibility wrapper)
# =============================================================================
# The maintained control script is ../gunny_system.sh (project root). This file used to be an
# older copy whose paths were relative to scripts/ (scripts/scripts/..., scripts/dashboard/...),
# so running it from here could install or launch the wrong files. It now forwards to the root
# script with the same arguments.
# =============================================================================

exec /bin/bash "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/gunny_system.sh" "$@"
