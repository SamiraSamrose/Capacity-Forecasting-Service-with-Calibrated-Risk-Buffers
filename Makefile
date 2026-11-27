.PHONY: lint install test benchmark smoke faults serve dashboard docker up
install:    ; pip install -r requirements-dev.txt && pip install -e .
test:       ; pytest -q
lint:       ; ruff check .
smoke:      ; python scripts/benchmark.py --entities 60 --trees 8 --out /tmp/res --artifacts /tmp/art
benchmark:  ; python scripts/benchmark.py --entities 1000 --days 36 --trees 40
faults:     ; python scripts/fault_inject.py --md docs/FAULTS.md
serve:      ; uvicorn capfc.api:app --reload --port 8080
dashboard:  ; cd dashboard && npm install && npm run build
docker:     ; docker build -t capfc:latest .
up:         ; docker compose up --build
