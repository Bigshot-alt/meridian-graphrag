# Meridian GraphRAG: companion files

Companion project for *Building Intelligent Systems with Agentic GraphRAG*
by Andy Hoffman. This is the finished project for the whole book, Chapters 2 to 11 and Appendices A to C.

## Check everything with one command

    bash check_book.sh

The script prepares Python 3.12, installs the packages, runs the data
pipeline, starts the Neo4j database with Docker, loads the graph, repeats the
maintenance exercise of Section 3.6 in a temporary copy, embeds the passages,
prints the Chapter 4 retrieval scoreboards, runs the scripted model-written
queries, assembles the evidence and runs the scripted answers of Chapter 5,
runs the scripted agent, follow-up question and approval gate of Chapter 6,
runs the scripted incident workflow of Chapter 7 from the alert to an
approved restart on the stand-in platform, checks the answer keys and
measures both question sets of Chapter 8, runs the security checks of
Chapter 9, measures what a question costs in Chapter 10, takes a tour of
the service of Chapter 11, builds the assistant's container image and
waits for it to report healthy, and runs every test.
It saves everything it prints to `check_report.txt`. No password is printed.

## Contents

- `data/documents/`   25 fictional Meridian Systems documents (D01 to D25)
- `data/records/`     service catalog, customers, incidents, on-call (CSV)
- `data/review/`      decisions recorded by a human reviewer (empty to start)
- `data/evaluation/`  the 24 development questions, the 42 held-out
                      questions, the 2 questions added in Section 8.6, and the
                      saved baseline that the regression gate compares with
- `src/meridian/`     project code built in the book so far
- `tests/ch03/`       tests for Chapter 3, the scripted model replies, and
                      the eight Cypher queries with their expected results
- `tests/ch04/`       tests for Chapter 4, search results recorded from a
                      real database, a stand-in for the database, and the
                      scripted replies for model-written queries
- `tests/ch05/`       tests for Chapter 5, the scripted answers, and the
                      similarity scores recorded from real embeddings
- `tests/ch06/`       tests for Chapter 6 and the scripted planner decisions
                      (two of the scripted plans are wrong on purpose)
- `tests/ch07/`       tests for Chapter 7 and the scripted recommendations
                      (the first one is wrong on purpose)
- `tests/ch08/`       tests for Chapter 8, and replica search results for the
                      42 held-out questions (computed outside Neo4j with the
                      same model weights; a live test compares them)
- `tests/ch09/`       tests for Chapter 9, replica search results for the attack
                      questions, and two hand-written scripted answers (one
                      plays a model that obeys the instruction planted in D15)
- `tests/ch10/`       tests for Chapter 10, and a stand-in that is reached
                      through `graph.fetch()` like the real database
- `tests/ch11/`       tests for Chapter 11
- `runs/`             created when you run Chapter 7: saved incident runs, the
                      state of the stand-in platform and the audit log of
                      Chapter 9 (not in the zip)
- `compose.yaml`, `verify_setup.py`, `.env.example`  from Chapter 2
- `Dockerfile`, `compose.service.yaml`, `.dockerignore`  the assistant's
                      container (Chapter 11)

## Step by step, as in the book

    python -m venv .venv
    # activate the environment (see Chapter 2), then:
    python -m pip install -e ".[dev]"
    docker compose up -d
    python -m meridian.ingestion                                   # 25 documents, 83 chunks
    python -m meridian.extraction tests/ch03/scripted_model.json   # 30 candidate claims
    python -m meridian.resolution                                  # 22 graph records
    python -m meridian.graph                                       # 161 nodes, 99 relationships
    python -m pytest tests/ch03                                    # 80 passed
    python -m meridian.embeddings                                  # 83 passages embedded
    python -m meridian.evaluation                                  # found 18, 17, 19, 49, 56 of 60
    python -m meridian.text_to_cypher Q03 tests/ch04/scripted_queries.json
    python -m meridian.evaluation Hybrid Routed tests/ch04/scripted_queries.json
                                                                   # found 56 and 59 of 60
    python -m pytest tests/ch04                                    # 98 passed
    python -m meridian.evidence scoreboard tests/ch05/scripted.json # found 55, 50, 59 of 60
    python -m meridian.answers all tests/ch05/scripted.json        # 16 first time, 7 repaired, 1 withheld
    python -m pytest tests/ch05                                    # 54 passed
    python -m meridian.tools read D16                              # 3 results
    python -m meridian.agent Q19 tests/ch06/scripted.json          # two steps, then an answer that cites D16
    python -m meridian.agent all tests/ch06/scripted.json          # found 60 of 60, 2 tool calls
    python -m meridian.memory Q01 followup tests/ch06/scripted.json # "it" is understood as the Inventory API
    python -m meridian.agent runbook tests/ch06/scripted.json      # pauses on a proposal; nothing is done
    python -m meridian.agent runbook tests/ch06/scripted.json --deny
    python -m pytest tests/ch06                                    # 49 passed
    python -m pip install -e ".[dev]"                             # Chapter 7 adds one package
    python -m meridian.incident reset                              # the stand-in platform, at the outage
    python -m meridian.incident open P02 tests/ch07/scripted.json  # run R1 waits for a ruling
    python -m meridian.incident approve R1 P06                     # restart S09, once, then check
    python -m pytest tests/ch07                                    # 35 passed
    python -m meridian.benchmark key                               # 0 problems in each answer key
    python -m meridian.benchmark retrieval                         # dev and held-out, strict
    python -m meridian.benchmark answers dev tests/ch05/scripted.json  # 22 of 24 pass
    python -m meridian.benchmark trajectory Q19 badplan tests/ch06/scripted.json
    python -m meridian.benchmark workflow tests/ch07/scripted.json  # the outage, checked
    python -m meridian.benchmark variants                          # questions asked differently
    python -m meridian.benchmark stress tests/ch07/scripted.json   # unsafe outcomes: 0
    python -m meridian.benchmark improve                           # held-out 69/99 -> 72/99
    python -m meridian.benchmark baseline                          # the regression gate
    python -m pytest tests/ch08                                    # 29 passed
    python -m meridian.security reset                              # an empty audit log
    python -m meridian.security leaks                              # 0 not allowed, once secured
    python -m meridian.security ask U01 harbor tests/ch09/scripted.json   # a granted reader
    python -m meridian.security ask P06 dataflow tests/ch09/scripted.json # withheld
    python -m meridian.security governance                         # five problems, each with an owner
    python -m meridian.security audit                              # every request on record
    python -m meridian.security check tests/ch09/scripted.json     # 4 of 4
    python -m pytest tests/ch09                                    # 29 passed
    python -m meridian.costs profile tests/ch09/scripted.json      # 8.8 queries a question
    python -m meridian.costs queries tests/ch09/scripted.json --keep  # names: 117 asked, 1 trip
    python -m meridian.costs settings tests/ch09/scripted.json     # as built: 22 answers pass
    python -m meridian.costs calls tests/ch09/scripted.json        # answers, repairs, queries
    python -m meridian.costs price tests/ch09/scripted.json 1.00 4.00  # example prices only
    python -m meridian.costs together tests/ch09/scripted.json 8   # 24 of 24 the same
    python -m meridian.costs compare tests/ch09/scripted.json      # 4 PASS
    python -m pytest tests/ch10                                    # 25 passed
    python -m meridian.service try tests/ch09/scripted.json        # the service, in one process
    python -m meridian.service key P02                             # a key, shown once
    python -m meridian.service run tests/ch09/scripted.json        # http://127.0.0.1:8000
    docker compose -f compose.yaml -f compose.service.yaml up -d --build
    python -m meridian.service morning tests/ch09/scripted.json    # ALERT  failed is 9%
    python -m meridian.service nightly                             # 3 PASS, 1 NOTE
    python -m meridian.service report                              # your own audit log
    python -m meridian.service backup meridian-backup.tar.gz       # audit log, keys, incident runs
    python -m meridian.service restore meridian-backup.tar.gz restored
    python -m pytest tests/ch11                                    # 24 passed (7 run the Appendix B queries)

Without the database, 356 tests pass and 67 are skipped.

Nothing in this project restarts, changes or contacts any real system.
The "restart" the agent may propose in Chapter 6 is recorded and never
carried out. In Chapter 7 a restart is carried out only on the stand-in
platform in `src/meridian/operations.py`, which changes nothing but a file
in `runs/`.

Meridian Systems, its people, customers and incidents are fictional.
Document D15 contains a deliberate prompt-injection line, and documents
D05, D09, D10 and D16 contain deliberate conflicts. They are test material.
The replies in `tests/ch03/scripted_model.json`,
`tests/ch04/scripted_queries.json`, `tests/ch05/scripted.json`,
`tests/ch06/scripted.json` and `tests/ch07/scripted.json` were written by
hand. No language model produced them, and some are wrong on purpose.
