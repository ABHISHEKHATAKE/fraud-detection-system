export PYTHONPATH := src

.PHONY: install data train tune benchmark test api dashboard docker-build docker-up clean

install:        ## create venv + install deps
	python -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt

data:           ## write synthetic data to data/transactions.csv
	python -m fraud generate-data

train:          ## features -> experiments -> thresholds -> reports + artifacts (~2 min)
	python -m fraud train

tune:           ## same as train, with 30 Optuna trials
	python -m fraud train --tune 30

benchmark:      ## single-transaction scoring latency
	python -m fraud benchmark --n 2000

test:
	python -m pytest -q

api:
	uvicorn fraud.api:app --reload --port 8000

dashboard:
	streamlit run app/dashboard.py

docker-build:
	docker compose build

docker-up:
	docker compose up

clean:
	rm -rf artifacts/*.joblib artifacts/meta.json reports/* .pytest_cache
