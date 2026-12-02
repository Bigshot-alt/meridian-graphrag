#!/usr/bin/env bash
# One-command check of the Meridian GraphRAG companion project.
#
#   bash check_book.sh
#
# It prepares Python, runs the tests and the data pipeline, starts the Neo4j
# database with Docker, and checks the connection. Everything it prints is
# also saved to check_report.txt. No password or key is printed.
cd "$(dirname "$0")" || exit 1
exec > >(tee check_report.txt) 2>&1

RESULTS=()
VENV_PY=.venv/bin/python

step() {
  local name="$1"; shift
  echo
  echo "=== $name ==="
  if "$@"; then RESULTS+=("PASS  $name"); else RESULTS+=("FAIL  $name"); fi
}

show_system() {
  uname -sm
  echo "Memory: $(awk '/MemTotal/ {printf "%.1f GB", $2/1048576}' /proc/meminfo 2>/dev/null)"
  echo "Disk free here: $(df -h . | awk 'NR==2 {print $4}')"
  for tool in python3 docker curl; do
    command -v "$tool" >/dev/null && echo "$tool: $($tool --version 2>&1 | head -1)" \
      || echo "$tool: NOT FOUND"
  done
}

is_312() { "$1" -c 'import sys; sys.exit(sys.version_info[:2] != (3, 12))' 2>/dev/null; }

make_venv() {
  if [ -x "$VENV_PY" ] && is_312 "$VENV_PY"; then
    echo "Using the existing .venv"
  else
    rm -rf .venv
    local found=""
    for candidate in python3.12 python3 python; do
      if command -v "$candidate" >/dev/null && is_312 "$candidate"; then
        found="$candidate"; break
      fi
    done
    if [ -n "$found" ]; then
      "$found" -m venv .venv || return 1
    else
      echo "No Python 3.12 on this machine. Fetching one with uv."
      python3 -m pip install --quiet --user uv || return 1
      python3 -m uv venv --python 3.12 --seed .venv || return 1
    fi
  fi
  "$VENV_PY" --version
}

install_packages() {
  echo "Installing packages. This is the slow step (several minutes)."
  "$VENV_PY" -m pip install --quiet --upgrade pip || return 1
  "$VENV_PY" -m pip install --quiet -e ".[dev]" || return 1
  "$VENV_PY" -m pip list 2>/dev/null |
    grep -i -E "^(neo4j|neo4j-graphrag|sentence-transformers|openai|ollama|langgraph|python-dotenv|pytest|torch) "
}

make_dotenv() {
  if [ -f .env ]; then
    echo ".env already exists. Leaving it alone."
    return 0
  fi
  local password
  password=$("$VENV_PY" -c "import secrets; print(secrets.token_hex(12))") || return 1
  cat > .env <<ENV
NEO4J_URI=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=$password
NEO4J_DATABASE=neo4j

EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2

LLM_PROVIDER=openai
LLM_MODEL=replace-with-your-model-name
OPENAI_API_KEY=
OLLAMA_HOST=http://localhost:11434
ENV
  echo ".env created with a new random database password (not shown)."
}

run_tests() { "$VENV_PY" -m pytest -q; }

run_pipeline() {
  "$VENV_PY" -m meridian.ingestion &&
    "$VENV_PY" -m meridian.extraction tests/scripted_model.json &&
    "$VENV_PY" -m meridian.resolution
}

start_database() {
  docker compose version || return 1
  docker compose up -d || return 1
  echo "Waiting for Neo4j to start (up to 3 minutes)."
  for attempt in $(seq 1 60); do
    if curl -s -o /dev/null http://localhost:7474; then
      echo "Neo4j answered after about $((attempt * 3)) seconds."
      sleep 8
      docker compose ps
      return 0
    fi
    sleep 3
  done
  echo "Neo4j did not answer. Last lines of its log:"
  docker compose logs --tail 40
  return 1
}

check_environment() {
  local output
  output=$("$VENV_PY" verify_setup.py 2>&1)
  echo "$output"
  echo
  echo "Note: the 'Model call' line and OVERALL are expected to FAIL until an"
  echo "API key and a model name are added to .env. This step passes when the"
  echo "database lines and the embedding line pass."
  ! echo "$output" | grep -E "^\[FAIL\] (Database|Embedding)" >/dev/null &&
    echo "$output" | grep -E "^\[PASS\] Database" >/dev/null &&
    echo "$output" | grep -E "^\[PASS\] Embedding" >/dev/null
}

echo "Meridian GraphRAG check, started $(date -u '+%Y-%m-%d %H:%M UTC')"
step "1. System" show_system
step "2. Python 3.12 environment" make_venv
step "3. Package installation" install_packages
step "4. Settings file" make_dotenv
step "5. Tests (expected: 53 passed)" run_tests
step "6. Data pipeline with the scripted model" run_pipeline
step "7. Neo4j database in Docker" start_database
step "8. Database and embedding check" check_environment

echo
echo "=============== SUMMARY ==============="
printf '%s\n' "${RESULTS[@]}"
echo "======================================="
echo "Finished $(date -u '+%Y-%m-%d %H:%M UTC')"
echo "Everything above is saved in check_report.txt."
