# Convenience targets. On Windows without `make`, run the commands after each ':' directly.
.PHONY: install data train evaluate serve test docker-build docker-run clean

install:
	pip install -r requirements.txt

data:
	python -c "from src.train import load_config; from src.data import build_dataset; build_dataset(load_config()); print('data ready')"

train:
	python -m src.train

evaluate:
	python -m src.train   # train.py writes metrics.json + reports/qini.png

serve:
	uvicorn src.serve:app --host 0.0.0.0 --port 8000 --reload

test:
	pytest -q

docker-build:
	docker build -t uplift-service .

docker-run:
	docker run --rm -p 8000:8000 uplift-service

clean:
	rm -rf data/raw data/processed models/*.joblib reports/*.png reports/metrics.json
