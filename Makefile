# Shortcuts for the commands in README. Training needs a GPU (we used Kaggle T4).
PY ?= python
SEEDS = 0 1 2
IMG ?= data/test/apple/IMG_6429.jpg

.PHONY: install data train predict metrics analysis demo all report report-watch app test docker-build docker-run slides explain calibrate

install:
	$(PY) -m pip install -r requirements.txt

data:                 ## download Open Images train/val (seed 42)
	$(PY) src/download_openimages.py

train:                ## final model, 3 seeds
	for s in $(SEEDS); do \
		$(PY) src/train.py --model resnet18_finetune --data data/train_val_oi --optim sgd --lr 1e-3 \
			--aug strong --seed $$s --exp Confirm --name conf_sgd_strong_seed$$s; \
	done

predict:              ## test predictions of the final model (the test set was used once, in E09)
	for s in $(SEEDS); do $(PY) src/predict.py --run conf_sgd_strong_seed$$s --model resnet18_finetune; done

metrics:              ## accuracy and macro-F1 from saved prediction CSVs
	$(PY) src/metrics.py

analysis:             ## confusion matrix, curves, threshold table, errors, single vs multi fruit
	$(PY) src/analyze.py
	$(PY) src/subset_metrics.py

demo:                 ## make demo IMG=path/to/photo.jpg
	$(PY) src/demo.py $(IMG) --threshold 0.8

all: metrics analysis demo   ## everything that runs on a laptop without training

report:               ## build report/report.pdf
	typst compile report/report.typ

report-watch:         ## rebuild the PDF on every save (Ctrl+C to stop)
	typst watch report/report.typ

app:                  ## web app on http://localhost:8000 (API docs: /docs)
	uvicorn app.main:app --reload --port 8000

test:                 ## API tests (need checkpoints/conf_sgd_strong_seed2.pt)
	$(PY) -m pytest -q tests

docker-build:         ## image with the app and the final weights
	docker build -t fruit-app .

docker-run:           ## run the image on http://localhost:8000 (history kept in the fruit-storage volume)
	docker run --rm -p 8000:8000 -v fruit-storage:/srv/storage fruit-app

slides:               ## charts from the saved predictions, then slides/slides.pdf
	$(PY) slides/make_charts.py
	typst compile slides/slides.typ

explain:              ## why black grapes are misclassified: probe + Grad-CAM (needs the weights)
	$(PY) src/explain_grape.py

calibrate:            ## choose the website's "is it a fruit?" gate threshold on dev + Open Images (not the test set)
	$(PY) src/calibrate_gate.py
