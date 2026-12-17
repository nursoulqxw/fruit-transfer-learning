# Shortcuts for the commands in README. Training needs a GPU (we used Kaggle T4).
PY ?= python
SEEDS = 0 1 2
IMG ?= data/test/apple/IMG_6429.jpg

.PHONY: install data train predict metrics analysis demo all report report-watch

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
