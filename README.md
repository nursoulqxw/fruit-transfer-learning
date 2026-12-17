# Fruit Transfer Learning

## Question
How much better is a pretrained CNN (fine-tuned) than a small CNN trained
from scratch, when both are tested on real fruit photos I took with my phone?

Main metric: macro-F1 on my own test set.

## Classes (7)
banana, lemon, mandarin, clementine, grape, apple, pear

## Test set
- 205 photos, all taken by me with an iPhone on Dec 14–15, 2026.
- Per class: banana 25, lemon 25, mandarin 23, clementine 28, grape 38, apple 30, pear 36.
- Different fruits per class: 5 bananas, 3 lemons, 4 mandarins, 4 clementines,
  1 bunch of black grapes (split into smaller bunches), 3 apples (red, green, yellow),
  3 pears (different colors and sizes).
- Different light, angles, distances and backgrounds. Some hard photos
  (peeled, cut, partly hidden).
- Photos were resized so the longest side is 1024 px (macOS `sips -Z 1024`),
  to keep the repository small. Full-size originals with EXIF metadata are kept locally.
- Location data was turned off. No faces or personal information.
- The test set is used only once, for the final evaluation. It is not used for training or for choosing models.

## Training and validation data (v2)
- Source: [Open Images V7](https://storage.googleapis.com/openimages/web/index.html),
  human-verified image-level labels. Images: CC BY 2.0, labels: CC BY 4.0.
- Script: `python src/download_openimages.py` (seed 42).
- A photo is used only if, of my 7 classes, exactly one is labeled on it.
  Many Open Images photos carry several citrus labels at once (clementine + mandarin
  + tangerine), so these are dropped as ambiguous.
- Photos removed from Open Images (HTTP 404) are skipped.
- Up to 300 photos per class, split 80/20 into train/val at random (seed 42).
  Each photo is in exactly one split.

| class | train | val |
|---|---|---|
| apple | 240 | 60 |
| banana | 240 | 60 |
| clementine | 68 | 16 |
| grape | 240 | 60 |
| lemon | 240 | 60 |
| mandarin | 66 | 16 |
| pear | 240 | 60 |

- No Open Images photo is in my test set: the test set contains only my own phone photos.
- v1 used Fruits-360 instead (see `results/`, negative result).

## Labeling rules
- The label is the fruit the photo was taken for. Some photos also show other fruits (for example an apple next to a lemon). They were kept as hard cases and are
  analysed separately in the error analysis.
- banana: any banana.
- lemon: any lemon, whole or cut.
- mandarin: fruit from batch A (bigger, deeper orange).
- clementine: fruit from batch B (smaller, lighter orange). Mandarin vs clementine
  is decided by which batch the fruit came from, not by its color in the photo,
  because light changes the color.
- grape: black grapes, one or more berries.
- apple: any apple, any color (red, green, yellow).
- pear: any pear, any color or size.

## Unclear cases
- If I was not sure about the class of a photo, I removed it.
- Example: IMG_6475.jpg was copied into two class folders (mandarin and apple)
  by mistake. I checked the photo and kept it only in `mandarin`, the correct class.
  
## Labeled examples
One test photo per class (all were predicted correctly by the final model):

| banana | lemon | mandarin | clementine | grape | apple | pear |
|---|---|---|---|---|---|---|
| <img src="data/test/banana/IMG_6310.jpg" width="110"> | <img src="data/test/lemon/IMG_6333.jpg" width="110"> | <img src="data/test/mandarin/IMG_6354.jpg" width="110"> | <img src="data/test/clementine/IMG_6519.jpg" width="110"> | <img src="data/test/grape/IMG_6522.jpg" width="110"> | <img src="data/test/apple/IMG_6432.jpg" width="110"> | <img src="data/test/pear/IMG_6450.jpg" width="110"> |


## Where the model fails and how I would fix it

Error analysis of the final model (`results/analysis/`, seed 2 = median test F1):
112 of 205 test photos are wrong, but the true class is in the top-3 for 82% of photos.
I labelled the 20 most confident mistakes by cause (`results/analysis/errors.csv`, `top20_errors.jpg`):

| cause | count | example |
|---|---|---|
| other fruit present in the photo | 11 | clementine/IMG_6346: a big cut lemon next to a peeled clementine → "lemon" 0.98 |
| tiny, cut or peeled fruit | 5 | grape/IMG_6374: one grape and two mandarin segments → "lemon" 0.81 |
| unusual colour | 2 | pear/IMG_6518: a red pear → "apple" 0.89 |
| distractor | 2 | banana/IMG_6316: photos of pears on a laptop screen → "pear" 0.93 |
| clear single whole fruit | 0 | – |

**Example: the red pear.** The shape is clearly a pear (long neck, stem), but the model says "apple" with 0.89 confidence.
Most pears in the Open Images training data are green or yellow, and red objects there are mostly apples,
so colour was the cheapest feature to lower the loss. ImageNet-trained CNNs are known to rely on colour and texture
more than on shape (Geirhos et al., ICLR 2019). My augmentation used `hue=0.02`, which almost never changes colour,
so nothing forced the model to look at shape.

### Proposed fixes (not done because of time)

| problem | fix | why it should help | how I would check it |
|---|---|---|---|
| domain gap (val F1 0.66 vs test 0.43) | add ~20 own phone photos per class to training | the data source was the biggest lever so far (Fruits-360 → Open Images: test F1 0.13 → 0.42) | new photos only; `data/test` stays untouched; compare on a new held-out set |
| several fruits in one photo | multi-label output (sigmoid + BCE) or a detector trained on Open Images boxes | 11 of 20 confident errors are "a fruit that is really in the photo" | a multi-label test set where each photo lists every fruit in it |
| colour shortcut (red pear → apple) | stronger hue jitter (e.g. `hue=0.3`) or random grayscale | if colour stops being reliable during training, the model has to use shape | dev photos of red pears and green apples; watch lemon vs mandarin, where colour does help |
| tiny or cut fruit | higher input resolution, or split the photo into tiles and vote | at 224×224 one grape is a few pixels; strong crop aug (scale 0.25) already helped dev recall | recall on the tiny/partial photos |
| clementine vs mandarin | more data for both (~70 training photos each) or merge into one class | they are near-identical even for people | per-class F1 |
| photos stored sideways | `ImageOps.exif_transpose` before resizing (`src/demo.py --upright`) | 177/205 test photos were fed rotated by 90° | measured on dev: no mean effect (0.652 vs 0.651) |

### How it should be used in a real app
- Show the top-3 instead of one answer: top-3 accuracy is 0.82, top-1 is 0.45.
- Say "not sure" below a confidence threshold. On the test set, confidence ≥ 0.8 gives 73% accuracy on 36% of the photos (`results/analysis/threshold.csv`). This curve is descriptive only: a real threshold would be chosen on a separate set.

## Results

Test set: 205 own photos, evaluated **once**. Metric: macro-F1 (mean ± std over seeds).

**Answer to the question:** on my photos the fine-tuned ResNet18 reaches **0.425 ± 0.036** macro-F1, the SmallCNN trained from scratch **0.111 ± 0.015**. The difference (+0.31) is about 9× the seed spread, so it is not noise.

| training data | model | seeds | test macro-F1 | test accuracy |
|---|---|---|---|---|
| Open Images (v2) | SmallCNN from scratch, aug | 3 | 0.111 ± 0.015 | 0.190 |
| Open Images (v2) | SmallCNN from scratch, no aug | 1 | 0.166 | 0.220 |
| Open Images (v2) | ResNet18 frozen + new head | 1 | 0.385 | 0.434 |
| Open Images (v2) | ResNet18 fine-tune, Adam 1e-4, aug | 3 | 0.415 ± 0.057 | 0.455 |
| Open Images (v2) | ResNet18 fine-tune, no aug | 1 | 0.456 | 0.502 |
| **Open Images (v2)** | **final: ResNet18 fine-tune, SGD 1e-3, strong aug** | **3** | **0.425 ± 0.036** | **0.460** |
| Fruits-360 (v1) | SmallCNN, aug | 3 | 0.090 ± 0.017 | 0.133 |
| Fruits-360 (v1) | ResNet18 fine-tune, aug | 3 | 0.128 ± 0.017 | 0.198 |
| Fruits-360 (v1) | ResNet18 frozen | 1 | 0.262 | 0.317 |

- The no-aug fine-tune (0.456) is higher on test than the main model, but it was not chosen: the choice was made on validation, and a single seed is within the ±0.04–0.06 seed spread.
- **v1 is a negative result:** Fruits-360 photos (one fruit on a white background) do not transfer to real photos; every model was near chance. Details: `results/FINDINGS.md`.
- **Experiments after v2** (optimizer, learning rate, LP-FT, schedule, augmentation, 3-seed confirmation) are in `EXPERIMENTS.md`, with predictions committed before each result. Main lesson: tuning moved the test score only within seed noise (0.415 → 0.425); the data source was the big lever.
- Figures: `results/analysis/confusion_matrix.png`, `results/analysis/curves.png`.

## How to reproduce

Training ran on Kaggle (Tesla T4, torch 2.11, ~2.5 min per run). Analysis and demo run on a laptop (CPU or Apple MPS).

```bash
pip install -r requirements.txt
python src/download_openimages.py                 # data/train_val_oi, seed 42

# final model (repeat for seed 0, 1, 2)
python src/train.py --model resnet18_finetune --data data/train_val_oi --optim sgd --lr 1e-3 --aug strong --seed 0 --exp Confirm --name conf_sgd_strong_seed0
python src/predict.py --run conf_sgd_strong_seed0 --model resnet18_finetune

# v2 baselines (e.g. SmallCNN; models: small_cnn, resnet18_frozen, resnet18_finetune)
python src/train.py --model small_cnn --augment --seed 0 --data data/train_val_oi --tag v2_
python src/predict.py --run v2_small_cnn_aug1_seed0

python src/metrics.py     # accuracy and macro-F1 from all prediction CSVs -> results/test_summary.csv
python src/analyze.py     # confusion matrix, curves, threshold table, error list
```

- The exact arguments of every experiment run are in `results/experiments.csv`. The notebooks that ran them are in `notebooks/`.
- Same seed gives the same numbers: all E01–E06 reruns matched the first runs to 4 decimals.

## Demo

```bash
python src/demo.py data/test/apple/IMG_6429.jpg                       # top-3 classes
python src/demo.py my_photo.jpg --upright --threshold 0.8             # rotate by EXIF, say "not sure" below 0.8
```

## Weights

The final model weights (`conf_sgd_strong_seed0/1/2.pt`, ~45 MB each) are not in git: [Google Drive](LINK).
Put them into `checkpoints/`.

## AI use

I used Claude (Anthropic) as an assistant during this project:
- planning the experiment protocol and explaining concepts (optimizers, LP-FT, augmentation);
- drafting code, which I typed in myself, ran, and checked (`train.py` flags, `analyze.py`, `demo.py`);
- a first draft of error-cause labels for the 20 most confident mistakes, which I checked against the photos and corrected (for example pear/IMG_6455: a lemon next to a lemon-shaped yellow pear);
- supporting of wording the README.

All photos, all training runs (Colab, Kaggle) and all decisions about the data and the final model are mine. The predictions in `EXPERIMENTS.md` were committed before each result.