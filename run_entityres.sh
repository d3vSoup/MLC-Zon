#!/usr/bin/env bash
# Full-Stack Launcher for EntityRes (FastAPI Backend + React/Vite Frontend)
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/entityres" && pwd)"

echo "================================================================="
echo "  EntityRes — Multilingual Business Entity Resolution Workbench"
echo "================================================================="

cleanup() {
  echo ""
  echo "Stopping EntityRes servers..."
  kill "${BACKEND_PID:-}" "${FRONTEND_PID:-}" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

# Use the project's virtualenv if one exists
for venv in "$ROOT_DIR/../.venv" "$ROOT_DIR/backend/.venv"; do
  [ -f "$venv/bin/activate" ] && source "$venv/bin/activate" && break
done

# Start FastAPI backend on port 8000
cd "$ROOT_DIR/backend"
python3 -m uvicorn main:app --host 127.0.0.1 --port 8000 &
BACKEND_PID=$!

# Start Vite frontend on port 5173
cd "$ROOT_DIR/frontend"
npm run dev -- --port 5173 &
FRONTEND_PID=$!

sleep 2
echo "Backend API:  http://127.0.0.1:8000/docs"
echo "Frontend UI:  http://localhost:5173"
echo "Press Ctrl+C to stop both servers."

(open "http://localhost:5173" || xdg-open "http://localhost:5173") >/dev/null 2>&1 || true

wait
