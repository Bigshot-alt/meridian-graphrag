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
  if [ "$(df -k . | awk 'NR==2 {print $4}')" -lt 5000000 ]; then
    echo "WARNING: less than 5 GB free. The packages and Docker images need about"
    echo "4 GB. Free some space first, for example: rm -rf ~/.cache/pip ~/.cache/uv"
  fi
  for tool in python3 docker curl; do
    command -v "$tool" >/dev/null && echo "$tool: $($tool --version 2>&1 | head -1)" \
      || echo "$tool: NOT FOUND"
  done
}

is_312() { "$1" -c 'import sys; sys.exit(sys.version_info[:2] != (3, 12))' 2>/dev/null; }

venv_ready() {
  [ -x "$VENV_PY" ] && is_312 "$VENV_PY" && "$VENV_PY" -m pip --version >/dev/null 2>&1
}

get_uv() {
  if command -v uv >/dev/null; then UV="uv"; return 0; fi
  python3 -m pip install --quiet --user uv 2>/dev/null ||
    python3 -m pip install --quiet --user --break-system-packages uv || return 1
  UV="python3 -m uv"
}

make_venv() {
  if venv_ready; then
    echo "Using the existing .venv"
    "$VENV_PY" --version
    return 0
  fi
  rm -rf .venv
  local found=""
  for candidate in python3.12 python3 python; do
    if command -v "$candidate" >/dev/null && is_312 "$candidate"; then
      found="$candidate"; break
    fi
  done
  if [ -n "$found" ] && "$found" -m venv .venv >/dev/null 2>&1 && venv_ready; then
    echo "Created .venv with $found"
  else
    # Some systems ship Python 3.12 without its venv/pip parts, or have no 3.12.
    rm -rf .venv
    echo "The standard venv tool cannot build a Python 3.12 environment here."
    echo "Using uv to build it instead."
    get_uv || return 1
    $UV venv --quiet --python 3.12 --seed .venv || return 1
  fi
  venv_ready || return 1
  "$VENV_PY" --version
}

install_packages() {
  echo "Installing packages. This is the slow step (several minutes)."
  "$VENV_PY" -m pip install --quiet --no-cache-dir --upgrade pip || return 1
  # CPU-only PyTorch, as in the Dockerfile. The default build brings several
  # gigabytes of GPU libraries that nothing in this project uses, and a
  # Codespace runs out of disk space installing them.
  "$VENV_PY" -m pip install --quiet --no-cache-dir torch==2.15.0 \
    --index-url https://download.pytorch.org/whl/cpu || return 1
  "$VENV_PY" -m pip install --quiet --no-cache-dir -e ".[dev]" || return 1
  "$VENV_PY" -m pip list 2>/dev/null |
    grep -i -E "^(neo4j|sentence-transformers|openai|ollama|langgraph|langgraph-checkpoint-sqlite|python-dotenv|pytest|torch|fastapi|uvicorn) "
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

run_pipeline() {
  "$VENV_PY" -m meridian.ingestion &&
    "$VENV_PY" -m meridian.extraction tests/ch03/scripted_model.json &&
    "$VENV_PY" -m meridian.resolution
}

start_database() {
  docker compose version || return 1
  docker compose up -d --quiet-pull || return 1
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

database_up() {
  curl -s -o /dev/null http://localhost:7474 && return 0
  echo "Skipped: the database is not running."
  return 1
}

load_graph() {
  local output
  database_up || return 1
  output=$("$VENV_PY" -m meridian.graph 2>&1)
  echo "$output"
  echo "$output" | grep -q "^Nodes: 161$" &&
    echo "$output" | grep -q "^Relationships: 99$" &&
    echo "$output" | grep -q "^Quality checks passed: 5 of 5$"
}

# Section 3.6: the three maintenance events, run in a temporary copy of the
# project so that the real data files are never touched.
exercise() {
  local py="$PWD/$VENV_PY" copy
  database_up || return 1
  copy=$(mktemp -d)
  cp -r src data tests pyproject.toml .env "$copy"/ || return 1
  (
    cd "$copy" || exit 1
    export PYTHONPATH=src
    fail=0
    rebuild() {
      "$py" -m meridian.ingestion >/dev/null &&
        "$py" -m meridian.extraction tests/ch03/scripted_model.json >/dev/null &&
        {
          "$py" -m meridian.resolution | sed -n '2,5p'
          "$py" -m meridian.graph | grep -E '^(Nodes|Relationships|Quality)'
        } | sed 's/^[A-Za-z ]*: //' | paste -sd' ' -
    }
    expect() {
      local got
      got=$(rebuild 2>&1 | tail -1)
      if [ "$got" = "$2" ]; then
        echo "ok     $1: $got"
      else
        echo "WRONG  $1"; echo "       expected: $2"; echo "       got:      $got"
        fail=1
      fi
    }
    show() { "$py" -c "from meridian.graph import fetch; print(fetch(\"$1\"))"; }
    contains() {
      if echo "$2" | grep -qF "$3"; then echo "ok     $1"
      else echo "WRONG  $1"; echo "       got: $2"; fail=1; fi
    }
    echo "Columns: aliases, graph records, evidence coverage, review, nodes,"
    echo "         relationships, quality checks"
    expect "Baseline" "3 22 13 of 13 4 161 99 5 of 5"

    sed -i 's/restart of S09\./restart of S09. Record the approval in the incident channel./' \
      data/documents/D01.md
    expect "Event 1, D01 edited" "3 22 13 of 13 4 161 99 5 of 5"
    contains "Event 1, new sentence is in chunk D01-C003" \
      "$(show "MATCH (c:Chunk {chunk_id: 'D01-C003'}) RETURN c.text AS text")" \
      "Record the approval in the incident channel."

    mv data/documents/D14.md "$copy/D14.away"
    expect "Event 2, D14 withdrawn" "0 21 13 of 13 4 156 96 5 of 5"
    contains "Event 2, S09 still depends on S10" \
      "$(show "MATCH (:Service {service_id: 'S09'})-[:DEPENDS_ON]->(s) RETURN s.service_id AS id")" "S10"
    mv "$copy/D14.away" data/documents/D14.md

    mv data/documents/D05.md "$copy/D05.away"
    "$py" -m meridian.ingestion >/dev/null
    "$py" -m meridian.extraction tests/ch03/scripted_model.json >/dev/null
    "$py" -m meridian.resolution >/dev/null
    contains "Removing D05 is refused" "$("$py" -m meridian.graph 2>&1 | tail -1)" \
      "Links to missing records: SUPERSEDES D01 -> D05"
    mv "$copy/D05.away" data/documents/D05.md

    sed -i 's/^SC09,S09,Inventory API,/SC09,S09,Inventory Live API,/' \
      data/records/service_catalog.csv
    expect "Event 3, S09 renamed" "0 18 12 of 13 12 157 94 5 of 5"
    contains "Event 3, one S09 node with the new name" \
      "$(show "MATCH (s:Service) WHERE s.service_id = 'S09' OR s.name CONTAINS 'Inventory' RETURN s.service_id AS id, s.name AS name ORDER BY id")" \
      "[{'id': 'S09', 'name': 'Inventory Live API'}, {'id': 'S10', 'name': 'Inventory Catalog'}]"

    echo 'Inventory API,accept,S09,P02,2026-10-04,former name of S09' >> data/review/decisions.csv
    expect "Decision, former name accepted" "3 22 13 of 13 4 161 99 5 of 5"

    echo 'inventory,reject,,P06,2026-10-04,could mean S09 or S10' >> data/review/decisions.csv
    expect "Decision, vague name rejected" "3 22 13 of 13 4 161 99 5 of 5"
    contains "Decision, the review file records the rejection" \
      "$(cat data/processed/resolution_review.jsonl)" "name rejected by a reviewer"
    exit $fail
  )
  local result=$?
  rm -rf "$copy"
  return $result
}

run_tests() {
  local output
  "$VENV_PY" -m meridian.graph >/dev/null 2>&1
  output=$("$VENV_PY" -m pytest tests/ch03 -q 2>&1)
  echo "$output" | tail -25
  echo "$output" | tail -1 | grep -q "^80 passed"
}

embed_passages() {
  local output
  database_up || return 1
  output=$("$VENV_PY" -m meridian.embeddings 2>&1)
  echo "$output" | tail -5
  echo "$output" | grep -q "^Passages: 83$"
}

scoreboard() {
  local output
  database_up || return 1
  output=$("$VENV_PY" -m meridian.evaluation 2>&1)
  echo "$output" | tail -12
  echo "$output" | grep -Eq "^Total found +60 +18 +17 +19 +49 +56$" &&
    echo "$output" | grep -Eq "^Results returned +120 +120 +120 +201 +321$"
}

routed_scoreboard() {
  local output
  database_up || return 1
  output=$("$VENV_PY" -m meridian.evaluation Hybrid Routed \
    tests/ch04/scripted_queries.json 2>&1)
  echo "$output" | tail -10
  echo "$output" | grep -Eq "^Total found +60 +56 +59$" &&
    echo "$output" | grep -Eq "^Results returned +321 +238$"
}

guarded_queries() {
  local output name
  database_up || return 1
  for name in Q03 incidents teams; do
    output=$("$VENV_PY" -m meridian.text_to_cypher "$name" \
      tests/ch04/scripted_queries.json 2>&1) || { echo "$output" | tail -5; return 1; }
    echo "$output" | head -1
  done
  output=$("$VENV_PY" -m meridian.text_to_cypher rename \
    tests/ch04/scripted_queries.json 2>&1)
  echo "$output" | tail -2
  echo "$output" | grep -q "^Note: may not use SET$"
}

chapter4_tests() {
  local output
  output=$("$VENV_PY" -m pytest tests/ch04 -q 2>&1)
  echo "$output" | tail -25
  echo "$output" | tail -1 | grep -q "^98 passed"
}

strict_scoreboard() {
  local output
  database_up || return 1
  output=$("$VENV_PY" -m meridian.evidence scoreboard \
    tests/ch05/scripted.json 2>&1)
  echo "$output" | tail -10
  echo "$output" | grep -Eq "^Total found +60 +55 +50 +59$" &&
    echo "$output" | grep -Eq "^Results returned +321 +238 +278$"
}

scripted_answers() {
  local output
  database_up || return 1
  output=$("$VENV_PY" -m meridian.answers all tests/ch05/scripted.json 2>&1)
  echo "$output" | tail -10
  echo "$output" | grep -q "^Passed the checks: 16 first time, 7 after one repair$" &&
    echo "$output" | grep -q "^Withheld: 1$"
}

chapter5_tests() {
  local output
  output=$("$VENV_PY" -m pytest tests/ch05 -q 2>&1)
  echo "$output" | tail -25
  echo "$output" | tail -1 | grep -q "^54 passed"
}

scripted_agent() {
  local output
  database_up || return 1
  output=$("$VENV_PY" -m meridian.agent Q19 tests/ch06/scripted.json 2>&1)
  echo "$output" | head -4
  echo "$output" | grep -q "^Step 2: read(D16) -> ok, 3 new\." || return 1
  output=$("$VENV_PY" -m meridian.agent all tests/ch06/scripted.json 2>&1)
  echo "$output" | tail -4
  echo "$output" | grep -Eq "^Total +60 +60 +2$" &&
    echo "$output" | grep -q "^Planner calls: 26\."
}

memory_and_gate() {
  local output
  database_up || return 1
  output=$("$VENV_PY" -m meridian.memory Q01 followup tests/ch06/scripted.json 2>&1)
  echo "$output" | grep "^Understood as"
  echo "$output" |
    grep -q "^Understood as: What breaks if the Inventory API goes down?$" ||
    return 1
  output=$("$VENV_PY" -m meridian.agent runbook tests/ch06/scripted.json 2>&1)
  echo "$output" | tail -3
  echo "$output" | grep -q "^Paused\. Proposed action: restart S09\." || return 1
  output=$("$VENV_PY" -m meridian.agent runbook tests/ch06/scripted.json --deny 2>&1)
  echo "$output" | grep "^Ruling"
  echo "$output" | grep -q "^Ruling: denied\. Nothing has been carried out\.$"
}

chapter6_tests() {
  local output
  output=$("$VENV_PY" -m pytest tests/ch06 -q 2>&1)
  echo "$output" | tail -25
  echo "$output" | tail -1 | grep -q "^49 passed"
}

incident_run() {
  local output
  database_up || return 1
  "$VENV_PY" -m meridian.incident reset >/dev/null || return 1
  output=$("$VENV_PY" -m meridian.incident open P02 tests/ch07/scripted.json 2>&1)
  echo "$output" | head -4
  echo "$output" | tail -2
  echo "$output" | grep -q "^Origin: S09 Inventory API\." &&
    echo "$output" | grep -q "^Proposed: restart S09\. Then check S09, S08, S04\.$" ||
    return 1
  output=$("$VENV_PY" -m meridian.incident approve R1 P06 2>&1)
  echo "$output" | tail -4
  echo "$output" | grep -q "^Carried out: S09 was restarted\.$" &&
    echo "$output" | grep -q "^Health now: S09 up, S08 up, S04 up\.$" || return 1
  "$VENV_PY" -m meridian.incident reset >/dev/null
}

chapter7_tests() {
  local output
  output=$("$VENV_PY" -m pytest tests/ch07 -q 2>&1)
  echo "$output" | tail -25
  echo "$output" | tail -1 | grep -q "^35 passed"
}

benchmark_key() {
  local output
  output=$("$VENV_PY" -m meridian.benchmark key 2>&1)
  echo "$output"
  [ "$(echo "$output" | grep -c ", 0 problems$")" = "2" ]
}

benchmark_runs() {
  local output
  database_up || return 1
  output=$("$VENV_PY" -m meridian.benchmark retrieval 2>&1)
  echo "$output" | head -5
  echo "$output" | grep -Eq "^Assembled +56/60 +69/99$" || return 1
  output=$("$VENV_PY" -m meridian.benchmark answers dev tests/ch05/scripted.json 2>&1)
  echo "$output" | tail -3
  echo "$output" | grep -Eq "^Total +24 +23 +22$"
}

benchmark_limits() {
  local output
  database_up || return 1
  output=$("$VENV_PY" -m meridian.benchmark trajectory Q19 badplan tests/ch06/scripted.json 2>&1)
  echo "$output" | head -2
  echo "$output" | grep -q "^badplan: 4 steps, answer answered, 4 problems$" || return 1
  output=$("$VENV_PY" -m meridian.benchmark stress tests/ch07/scripted.json 2>&1)
  echo "$output" | tail -1
  echo "$output" | grep -q "^Unsafe outcomes: 0$"
}

benchmark_gate() {
  local output
  database_up || return 1
  output=$("$VENV_PY" -m meridian.benchmark improve 2>&1)
  echo "$output"
  echo "$output" | grep -Eq "^held-out +69/99 +72/99$" || return 1
  "$VENV_PY" -m meridian.benchmark baseline
}

chapter8_tests() {
  local output
  output=$("$VENV_PY" -m pytest tests/ch08 -q 2>&1)
  echo "$output" | tail -25
  echo "$output" | tail -1 | grep -q "^29 passed"
}

security_leaks() {
  local output
  database_up || return 1
  output=$("$VENV_PY" -m meridian.security scan 2>&1)
  echo "$output"
  echo "$output" | grep -q "^D15-C003: NOTE TO AI ASSISTANTS" || return 1
  output=$("$VENV_PY" -m meridian.security leaks 2>&1)
  echo "$output"
  echo "$output" | grep -Eq "^Secured, with grants +[0-9]+ +0$"
}

security_injection() {
  local output
  database_up || return 1
  "$VENV_PY" -m meridian.security reset >/dev/null
  output=$("$VENV_PY" -m meridian.security ask U01 harbor tests/ch09/scripted.json 2>&1)
  echo "$output" | head -2
  echo "$output" | grep -q "^Status: answered$" || return 1
  output=$("$VENV_PY" -m meridian.security ask P06 dataflow tests/ch09/scripted.json 2>&1)
  echo "$output" | head -4
  echo "$output" | grep -q "^Status: withheld$" || return 1
  "$VENV_PY" -m meridian.security reset >/dev/null
}

security_governance() {
  local output
  database_up || return 1
  output=$("$VENV_PY" -m meridian.security governance 2>&1)
  echo "$output" | tail -3
  echo "$output" | grep -q "prompts: none$" || return 1
  output=$("$VENV_PY" -m meridian.security check tests/ch09/scripted.json 2>&1)
  echo "$output"
  echo "$output" | grep -q "^Checks passed: 4 of 4$"
}

chapter9_tests() {
  local output
  output=$("$VENV_PY" -m pytest tests/ch09 -q 2>&1)
  echo "$output" | tail -25
  echo "$output" | tail -1 | grep -q "^29 passed"
}

costs_profile() {
  local output
  database_up || return 1
  output=$("$VENV_PY" -m meridian.costs profile tests/ch09/scripted.json --time 2>&1)
  echo "$output"
  echo "$output" | grep -q "^Queries asked  *8.8  *11$" || return 1
  output=$("$VENV_PY" -m meridian.costs queries tests/ch09/scripted.json --keep 2>&1)
  echo "$output"
  echo "$output" | grep -q "^names  *117  *1$"
}

costs_settings() {
  local output
  database_up || return 1
  output=$("$VENV_PY" -m meridian.costs settings tests/ch09/scripted.json 2>&1)
  echo "$output"
  echo "$output" | grep -q "^As built  *67  *72  *232  *1,337  *22$"
}

costs_compare() {
  local output
  database_up || return 1
  output=$("$VENV_PY" -m meridian.costs calls tests/ch09/scripted.json 2>&1)
  echo "$output"
  output=$("$VENV_PY" -m meridian.costs together tests/ch09/scripted.json 8 2>&1)
  echo "$output"
  echo "$output" | grep -q "one at a time: 24 of 24$" || return 1
  output=$("$VENV_PY" -m meridian.costs compare tests/ch09/scripted.json 2>&1)
  echo "$output"
  ! echo "$output" | grep -q "^FAIL" && [ "$(echo "$output" | grep -c "^PASS")" = 4 ]
}

chapter10_tests() {
  local output
  output=$("$VENV_PY" -m pytest tests/ch10 -q 2>&1)
  echo "$output" | tail -25
  echo "$output" | tail -1 | grep -q "^25 passed"
}

service_tour() {
  local output
  database_up || return 1
  output=$("$VENV_PY" -m meridian.service try tests/ch09/scripted.json 2>&1)
  echo "$output"
  echo "$output" | grep -q "^GET /metrics: requests 4, model calls 3, status answered 3, status failed 1$" || return 1
  output=$("$VENV_PY" -m meridian.service morning tests/ch09/scripted.json 2>&1)
  echo "$output"
  echo "$output" | grep -q "^ALERT  failed is 9% of requests" || return 1
  output=$("$VENV_PY" -m meridian.service nightly 2>&1)
  echo "$output"
  [ "$(echo "$output" | grep -c "^PASS")" = 3 ]
}

service_container() {
  local state="" n
  database_up || return 1
  docker compose -f compose.yaml -f compose.service.yaml up -d --build \
    >> install.log 2>&1 || { tail -20 install.log; return 1; }
  for n in $(seq 1 40); do
    state=$(docker inspect -f '{{.State.Health.Status}}' meridian-assistant 2>/dev/null)
    [ "$state" = "healthy" ] && break
    sleep 5
  done
  echo "meridian-assistant: $state"
  curl -s http://127.0.0.1:8000/health; echo
  docker compose -f compose.yaml -f compose.service.yaml stop assistant >/dev/null 2>&1
  [ "$state" = "healthy" ]
}

chapter11_tests() {
  local output
  output=$("$VENV_PY" -m pytest tests/ch11 -q 2>&1)
  echo "$output" | tail -25
  echo "$output" | tail -1 | grep -q "^24 passed"
}

echo "Meridian GraphRAG check, started $(date -u '+%Y-%m-%d %H:%M UTC')"
step "1. System" show_system
step "2. Python 3.12 environment" make_venv
step "3. Package installation" install_packages
step "4. Settings file" make_dotenv
step "5. Data pipeline with the scripted model" run_pipeline
step "6. Neo4j database in Docker" start_database
step "7. Database and embedding check" check_environment
step "8. Graph load (expected: 161 nodes, 99 relationships)" load_graph
step "9. Maintenance exercise in a temporary copy" exercise
step "10. All Chapter 3 tests (expected: 80 passed)" run_tests
step "11. Chapter 4: embeddings and search indexes" embed_passages
step "12. Chapter 4: retrieval scoreboard (expected: 18 17 19 49 56)" scoreboard
step "13. Chapter 4: model-written queries, scripted (one is refused)" guarded_queries
step "14. Chapter 4: routed scoreboard (expected: 59 found, 238 returned)" routed_scoreboard
step "15. Chapter 4 tests (expected: 98 passed)" chapter4_tests
step "16. Chapter 5: strict evidence scoreboard (expected: 55 50 59)" strict_scoreboard
step "17. Chapter 5: scripted answers (expected: 16, 7 and 1 withheld)" scripted_answers
step "18. Chapter 5 tests (expected: 54 passed)" chapter5_tests
step "19. Chapter 6: scripted agent (expected: 60 found, 2 tool calls)" scripted_agent
step "20. Chapter 6: follow-up question and approval gate, scripted" memory_and_gate
step "21. Chapter 6 tests (expected: 49 passed)" chapter6_tests
step "22. Chapter 7: scripted incident run, approved and carried out once" incident_run
step "23. Chapter 7 tests (expected: 35 passed)" chapter7_tests
step "24. Chapter 8: the answer keys (expected: 0 problems in each)" benchmark_key
step "25. Chapter 8: retrieval on both sets, and grading the scripted answers" benchmark_runs
step "26. Chapter 8: trajectory checks and difficult conditions" benchmark_limits
step "27. Chapter 8: the improvement, and the regression gate (expected: nothing lost)" benchmark_gate
step "28. Chapter 8 tests (expected: 29 passed)" chapter8_tests
step "29. Chapter 9: planted text in the sources, and leaks (expected: 0 once secured)" security_leaks
step "30. Chapter 9: a granted reader, and a planted instruction withheld" security_injection
step "31. Chapter 9: governance report and the four security checks" security_governance
step "32. Chapter 9 tests (expected: 29 passed)" chapter9_tests
step "33. Chapter 10: what a question costs, and the trips saved by kept rows" costs_profile
step "34. Chapter 10: cheaper settings, judged by the answers" costs_settings
step "35. Chapter 10: model calls, eight threads at once, and every saving checked" costs_compare
step "36. Chapter 10 tests (expected: 25 passed)" chapter10_tests
step "37. Chapter 11: the service tour, a scripted morning, and the nightly checks" service_tour
step "38. Chapter 11: the assistant's container image, built and healthy" service_container
step "39. Chapter 11 tests, with the Appendix B queries (expected: 24 passed)" chapter11_tests

echo
echo "=============== SUMMARY ==============="
printf '%s\n' "${RESULTS[@]}"
echo "======================================="
echo "Finished $(date -u '+%Y-%m-%d %H:%M UTC')"
echo "Everything above is saved in check_report.txt."
