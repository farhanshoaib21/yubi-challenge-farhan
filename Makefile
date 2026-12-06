.PHONY: run run-local test
# One command: build container, run invariant tests, then the end-to-end benchmark (<3 min).
run:
	docker build -t yubi-val . && docker run --rm -v $$(pwd)/results:/app/results yubi-val

run-local:
	pip install -r requirements.txt && PYTHONPATH=src python -m pytest -q && PYTHONPATH=src python -m yubi_val.run

test:
	PYTHONPATH=src python -m pytest -q
