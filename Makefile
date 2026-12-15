PYTHON ?= python

.PHONY: help install reproduce-baseline bronze silver gold features validate splits train scorecard calibrate threshold explain tune monitor register governance report demo api dashboard application-model portal-install portal-build portal-dev portal portal-test test test-fast lint typecheck check clean-bronze clean-silver clean-gold

help:
	@echo "install             install the platform package in editable mode (+dev extras)"
	@echo "reproduce-baseline  Phase 1: recompute and verify the frozen Legacy V0 baseline"
	@echo "bronze              Phase 2.1: build + verify the bronze zone (raw CSV -> Parquet)"
	@echo "silver              Phase 2.2: build applicant history aggregates + leakage matrix"
	@echo "gold                Phase 2.4: join silver onto the applicant table"
	@echo "features            bronze + silver + gold end to end"
	@echo "validate            Phase 3: run the data contracts (exits non-zero on breach)"
	@echo "splits              Phase 5: materialise the canonical train/val/test assignment"
	@echo "train               Phase 6: train + compare the champion/challenger field"
	@echo "scorecard           Phase 8: fit the traditional WoE/IV scorecard challenger"
	@echo "calibrate           Phase 9: compare calibration methods, persist the champion"
	@echo "threshold           Phase 10/11: cost-optimal threshold + frozen policy"
	@echo "explain             Phase 12/14: SHAP explanations + subgroup analysis"
	@echo "tune                Phase 7: Optuna study (reports a null result as a null result)"
	@echo "monitor             Phase 25/26: drift monitoring + labelled drift simulation"
	@echo "register            Phase 18/23: init the database, track runs, register the champion"
	@echo "governance          Phase 15/16: model card, data card, validation verdict"
	@echo "pipeline            every stage above, in order"
	@echo "report              Phase 33: regenerate the Word modernisation report (Part B)"
	@echo "demo                Phase 35: score a fixed sample end to end"
	@echo "api                 run the FastAPI service on :8000"
	@echo "dashboard           run the Streamlit dashboard on :8501"
	@echo "application-model   train the form-only risk model behind the CrediFlow portal"
	@echo "portal-install      npm ci for the CrediFlow front end"
	@echo "portal-build        build the front end into frontend/dist (served by the API at /)"
	@echo "portal-dev          Vite dev server on :5173, proxying /v1 to the API on :8000"
	@echo "portal              build the front end, then serve portal + API on :8000"
	@echo "portal-test         type-check and unit-test the front end"
	@echo "test                run the whole test suite"
	@echo "test-fast           run everything except tests marked 'slow'"
	@echo "lint                ruff check"
	@echo "typecheck           mypy on src/credit_risk"
	@echo "check               lint + typecheck + fast tests"

install:
	$(PYTHON) -m pip install -e ".[dev]"

reproduce-baseline:
	$(PYTHON) scripts/reproduce_baseline.py

bronze:
	$(PYTHON) scripts/build_bronze.py

silver:
	$(PYTHON) scripts/build_silver.py

gold:
	$(PYTHON) scripts/build_gold.py

features: bronze silver gold

validate:
	$(PYTHON) scripts/validate_data.py

splits:
	$(PYTHON) scripts/build_splits.py

train:
	$(PYTHON) scripts/train_models.py

scorecard:
	$(PYTHON) scripts/train_scorecard.py

calibrate:
	$(PYTHON) scripts/calibrate_model.py

threshold:
	$(PYTHON) scripts/threshold_lab.py

explain:
	$(PYTHON) scripts/explain_and_fairness.py

tune:
	$(PYTHON) scripts/tune_model.py

monitor:
	$(PYTHON) scripts/monitoring.py

register:
	$(PYTHON) scripts/register.py

governance:
	$(PYTHON) scripts/governance.py

report:
	$(PYTHON) scripts/before_after.py
	$(PYTHON) scripts/final_report.py
	$(PYTHON) scripts/build_word_report.py

demo:
	$(PYTHON) scripts/demo.py

api:
	$(PYTHON) -m uvicorn api.main:app --host 0.0.0.0 --port 8000

dashboard:
	$(PYTHON) -m streamlit run app/dashboard.py

application-model:
	$(PYTHON) scripts/train_application_model.py

portal-install:
	cd frontend && npm ci

portal-build:
	cd frontend && npm run build

portal-dev:
	cd frontend && npm run dev

portal: portal-build api

portal-test:
	cd frontend && npm run typecheck && npm test

pipeline: features validate splits train scorecard calibrate threshold explain tune monitor register governance report

clean-bronze:
	rm -rf data/bronze

clean-silver:
	rm -rf data/silver

clean-gold:
	rm -rf data/gold

test:
	$(PYTHON) -m pytest

test-fast:
	$(PYTHON) -m pytest -m "not slow"

lint:
	$(PYTHON) -m ruff check src scripts tests

typecheck:
	$(PYTHON) -m mypy

check: lint typecheck test-fast
