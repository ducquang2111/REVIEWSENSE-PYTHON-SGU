.PHONY: help install install-dev data preprocess baseline train test lint run-api run-ui ablation clean

help:
	@echo "make install      - cài thư viện chạy hệ thống"
	@echo "make install-dev  - cài thêm pytest, ruff, scipy"
	@echo "make data         - tải UIT-ViSFD, chia train/val/test, dựng mô hình khôi phục dấu, tiền xử lý"
	@echo "make baseline     - huấn luyện TF-IDF + Logistic Regression"
	@echo "make train        - tinh chỉnh PhoBERT (nên chạy trên GPU)"
	@echo "make ablation     - chạy lại các thực nghiệm CPU trong báo cáo"
	@echo "make test         - chạy kiểm thử"
	@echo "make run-api / make run-ui"

install:
	pip install -r requirements.txt

install-dev:
	pip install -r requirements-dev.txt

data:
	python -m src.load_dataset
	python -m src.split_data --keep-duplicates
	python -m src.build_lexicon
	python -m src.preprocess

baseline:
	python -m src.baseline_sentiment --class-weight balanced

train:
	python -m src.phobert_sentiment --class-weights

ablation:
	python -m experiments.run_ablation

test:
	pytest tests -q

lint:
	ruff check src api app tests experiments

run-api:
	uvicorn api.main:app --host 0.0.0.0 --port 8000

run-ui:
	streamlit run app/streamlit_app.py

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	rm -rf .pytest_cache .ruff_cache
