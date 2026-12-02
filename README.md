# Meridian GraphRAG: companion files

Companion project for *Building Intelligent Systems with Agentic GraphRAG*
by Andy Hoffman. This snapshot matches the end of Chapter 3, Section 3.4.

## Check everything with one command

    bash check_book.sh

The script prepares Python 3.12, installs the packages, runs the tests and
the data pipeline, starts the Neo4j database with Docker, and checks the
connection. It saves everything it prints to `check_report.txt`. The first
run takes about ten minutes, most of it package installation.

## Contents

- `data/documents/`   25 fictional Meridian Systems documents (D01 to D25)
- `data/records/`     service catalog, customers, incidents, on-call (CSV)
- `data/evaluation/`  the 24 evaluation questions with reference answers
- `src/meridian/`     project code built in the book so far
- `tests/`            checks for the dataset and the pipeline, plus
                      `scripted_model.json`, hand-written model replies
- `compose.yaml`, `verify_setup.py`, `.env.example`  from Chapter 2
- `.devcontainer/`    settings for GitHub Codespaces (Python 3.12 and Docker)

## Step by step, as in the book

    python -m venv .venv
    # activate the environment (see Chapter 2), then:
    python -m pip install -e ".[dev]"
    python -m pytest                                          # 53 passed
    python -m meridian.ingestion                              # 25 documents, 83 chunks, 25 records
    python -m meridian.extraction tests/scripted_model.json   # 30 candidate claims, 4 sent to review
    python -m meridian.resolution                             # 22 graph records, 13 of 13 dependencies

Meridian Systems, its people, customers and incidents are fictional.
Document D15 contains a deliberate prompt-injection line, and documents
D05, D09, D10 and D16 contain deliberate conflicts. They are test material.
The replies in `tests/scripted_model.json` were written by hand. No
language model produced them.
