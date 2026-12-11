#!/usr/bin/env bash
# Start the whole GeomPT app (Python backend + Next.js frontend) with one command:
#
#     ./start.sh
#
# First run: creates a Python virtual environment, installs both apps' dependencies,
# fetches the frontend repo if it is not next to this one, and builds it (a few minutes).
# Later runs start in seconds. Opens http://localhost:3000; sign in as "demo".
# Ctrl-C stops both servers.
#
# Needs: Python 3.10-3.12 (the pinned MediaPipe has no wheels for newer versions),
# Node.js 18+ and git. No cloud account: data is stored in ./data.
set -euo pipefail

BACKEND_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BACKEND_PORT="${GEOMPT_PORT:-5001}"
FRONTEND_PORT="${GEOMPT_FRONTEND_PORT:-3000}"
FRONTEND_REPO="https://github.com/wildwastaken/geompt-frontend.git"
FRONTEND_BRANCH="hardening-pass"
LOG_DIR="$BACKEND_DIR/.geompt-logs"
mkdir -p "$LOG_DIR"

say() { printf '\033[1m[geompt]\033[0m %s\n' "$*"; }
die() { printf '\033[1;31m[geompt]\033[0m %s\n' "$*" >&2; exit 1; }

# --- find the frontend -------------------------------------------------------
FRONTEND_DIR="${GEOMPT_FRONTEND_DIR:-}"
if [[ -z "$FRONTEND_DIR" ]]; then
  for candidate in "$BACKEND_DIR/../frontend" "$BACKEND_DIR/../geompt-frontend"; do
    if [[ -f "$candidate/package.json" ]]; then FRONTEND_DIR="$(cd "$candidate" && pwd)"; break; fi
  done
fi
if [[ -z "$FRONTEND_DIR" ]]; then
  FRONTEND_DIR="$(cd "$BACKEND_DIR/.." && pwd)/geompt-frontend"
  command -v git >/dev/null || die "git is needed to fetch the frontend."
  say "Fetching the frontend into $FRONTEND_DIR"
  git clone --quiet --branch "$FRONTEND_BRANCH" "$FRONTEND_REPO" "$FRONTEND_DIR"
fi

# --- checks ------------------------------------------------------------------
PYTHON=""
for candidate in python3.12 python3.11 python3.10; do
  if command -v "$candidate" >/dev/null; then PYTHON="$candidate"; break; fi
done
[[ -n "$PYTHON" ]] || die "Python 3.10-3.12 is needed (MediaPipe has no wheels for newer versions). Install 3.12 from python.org or 'brew install python@3.12'."
command -v node >/dev/null && command -v npm >/dev/null || die "Node.js 18+ is needed: https://nodejs.org or 'brew install node'."

port_busy() { lsof -ti "tcp:$1" -sTCP:LISTEN >/dev/null 2>&1; }
port_busy "$BACKEND_PORT" && die "Port $BACKEND_PORT is in use. Stop whatever is on it, or run GEOMPT_PORT=5002 ./start.sh"
port_busy "$FRONTEND_PORT" && die "Port $FRONTEND_PORT is in use. Stop whatever is on it, or run GEOMPT_FRONTEND_PORT=3001 ./start.sh"

# --- backend setup (only when requirements change) ---------------------------
VENV="$BACKEND_DIR/.venv"
if [[ ! -x "$VENV/bin/python" ]]; then
  say "Creating a Python environment with $PYTHON"
  "$PYTHON" -m venv "$VENV"
fi
REQ_STAMP="$VENV/.requirements.sha"
REQ_SHA="$(shasum "$BACKEND_DIR/requirements.txt" | cut -d' ' -f1)"
if [[ ! -f "$REQ_STAMP" || "$(cat "$REQ_STAMP")" != "$REQ_SHA" ]]; then
  say "Installing backend dependencies (first run takes a minute or two)"
  "$VENV/bin/python" -m pip install --quiet --upgrade pip
  "$VENV/bin/python" -m pip install --quiet -r "$BACKEND_DIR/requirements.txt"
  echo "$REQ_SHA" > "$REQ_STAMP"
fi

# --- frontend setup (only when dependencies or sources change) ---------------
API_URL="http://127.0.0.1:$BACKEND_PORT"
cd "$FRONTEND_DIR"
LOCK_STAMP="node_modules/.package-lock.sha"
LOCK_SHA="$(shasum package-lock.json | cut -d' ' -f1)"
if [[ ! -d node_modules || ! -f "$LOCK_STAMP" || "$(cat "$LOCK_STAMP")" != "$LOCK_SHA" ]]; then
  say "Installing frontend dependencies"
  npm ci --silent --no-audit --no-fund
  echo "$LOCK_SHA" > "$LOCK_STAMP"
fi
BUILD_STAMP=".next/.geompt-api-url"
needs_build=0
[[ -f .next/BUILD_ID ]] || needs_build=1
[[ -f "$BUILD_STAMP" && "$(cat "$BUILD_STAMP")" == "$API_URL" ]] || needs_build=1
if [[ $needs_build -eq 0 ]] && [[ -n "$(find app components lib public next.config.mjs package.json -newer .next/BUILD_ID -print -quit 2>/dev/null)" ]]; then
  needs_build=1
fi
if [[ $needs_build -eq 1 ]]; then
  say "Building the frontend (about a minute)"
  NEXT_PUBLIC_API_URL="$API_URL" NEXT_TELEMETRY_DISABLED=1 npm run build --silent > "$LOG_DIR/frontend-build.log" 2>&1 \
    || die "Frontend build failed; see $LOG_DIR/frontend-build.log"
  echo "$API_URL" > "$BUILD_STAMP"
fi

# --- run ---------------------------------------------------------------------
PIDS=()
cleanup() {
  trap - INT TERM EXIT
  if [[ ${#PIDS[@]} -gt 0 ]]; then
    say "Stopping"
    for pid in "${PIDS[@]}"; do kill "$pid" 2>/dev/null || true; done
    wait 2>/dev/null || true
  fi
}
trap cleanup INT TERM EXIT

say "Starting the backend on $API_URL (log: $LOG_DIR/backend.log)"
( cd "$BACKEND_DIR" && GEOMPT_PORT="$BACKEND_PORT" exec "$VENV/bin/python" main.py ) > "$LOG_DIR/backend.log" 2>&1 &
PIDS+=($!)
for _ in $(seq 1 120); do
  curl -fs "$API_URL/healthz" >/dev/null 2>&1 && break
  kill -0 "${PIDS[0]}" 2>/dev/null || die "The backend stopped; see $LOG_DIR/backend.log"
  sleep 0.5
done
curl -fs "$API_URL/healthz" >/dev/null 2>&1 || die "The backend did not come up; see $LOG_DIR/backend.log"

say "Starting the frontend on http://localhost:$FRONTEND_PORT (log: $LOG_DIR/frontend.log)"
( cd "$FRONTEND_DIR" && NEXT_TELEMETRY_DISABLED=1 exec npx --no-install next start -p "$FRONTEND_PORT" ) > "$LOG_DIR/frontend.log" 2>&1 &
PIDS+=($!)
for _ in $(seq 1 60); do
  curl -fs -o /dev/null "http://localhost:$FRONTEND_PORT/" && break
  kill -0 "${PIDS[1]}" 2>/dev/null || die "The frontend stopped; see $LOG_DIR/frontend.log"
  sleep 0.5
done

URL="http://localhost:$FRONTEND_PORT"
say "Ready: $URL  (click Sign In and type: demo, then Assess)"
say "Press Ctrl-C to stop."
if [[ -z "${GEOMPT_NO_BROWSER:-}" ]]; then
  if command -v open >/dev/null; then open "$URL"; elif command -v xdg-open >/dev/null; then xdg-open "$URL" >/dev/null 2>&1 || true; fi
fi
# Works on macOS's bash 3.2 (no `wait -n`): poll until either server exits.
while kill -0 "${PIDS[0]}" 2>/dev/null && kill -0 "${PIDS[1]}" 2>/dev/null; do sleep 1; done
say "A server exited; see the logs in $LOG_DIR"
