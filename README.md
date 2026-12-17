# Fruit Transfer Learning

## Question
How much better is a pretrained CNN (fine-tuned) than a small CNN trained
from scratch, when both are tested on real fruit photos I took with my phone?

Main metric: macro-F1 on my own test set.

**Answer:** the fine-tuned ResNet18 reaches **0.425 ± 0.036** test macro-F1, the SmallCNN trained from scratch **0.111 ± 0.015** (3 seeds each, same training data). The gap (+0.31) is about 9× the seed spread, so it is not noise. Both models are much worse on my photos than on validation (domain gap), and the main failure is photos with several fruits in them.

## Classes (7)
banana, lemon, mandarin, clementine, grape, apple, pear

## Data

### Test set (`data/test`, committed before any training: commit `b57cb84`)
- 205 photos, all taken by me with an iPhone on Dec 14–15, 2026.
- Per class: banana 25, lemon 25, mandarin 23, clementine 28, grape 38, apple 30, pear 36.
- Different fruits per class: 5 bananas, 3 lemons, 4 mandarins, 4 clementines,
  1 bunch of black grapes (split into smaller bunches), 3 apples (red, green, yellow),
  3 pears (different colors and sizes).
- Different light, angles, distances and backgrounds. Some hard photos
  (peeled, cut, partly hidden, several fruits in one photo).
- Photos were resized so the longest side is 1024 px (macOS `sips -Z 1024`),
  to keep the repository small. Full-size originals are kept locally.
- Location data was turned off. No faces or personal information.
- The test set was used **once** (experiment E09 in `EXPERIMENTS.md`). It was never used for training or for choosing models.
- `data/test_multi_fruit.csv` marks the 88 photos where another fruit or vegetable is visible. It was labelled by hand after the test run, for analysis only.

### Dev set (`data/dev`, commit `8761a90`)
- 50 new phone photos taken on Dec 17, 2026, after the test set was frozen: apple 15, pear 18, lemon 17.
- Used together with validation to choose training settings, because validation (Open Images) does not look like my photos.
- No file overlaps with the test set.

### Training and validation data (v2)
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
- v1 used Fruits-360 instead (one fruit on a white background). It failed on real photos; see Results.

### Labeling rules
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

### Unclear cases
- If I was not sure about the class of a photo, I removed it.
- Example: IMG_6475.jpg was copied into two class folders (mandarin and apple)
  by mistake. I checked the photo and kept it only in `mandarin`, the correct class.

### Labeled examples
One test photo per class (all predicted correctly by the final model, seed 2):

| banana | lemon | mandarin | clementine | grape | apple | pear |
|---|---|---|---|---|---|---|
| <img src="data/test/banana/IMG_6310.jpg" width="110"> | <img src="data/test/lemon/IMG_6333.jpg" width="110"> | <img src="data/test/mandarin/IMG_6354.jpg" width="110"> | <img src="data/test/clementine/IMG_6519.jpg" width="110"> | <img src="data/test/grape/IMG_6522.jpg" width="110"> | <img src="data/test/apple/IMG_6432.jpg" width="110"> | <img src="data/test/pear/IMG_6450.jpg" width="110"> |

67 

## Method

| model | what it is | trainable parameters |
|---|---|---|
| SmallCNN | 4 blocks (conv 3×3 → BatchNorm → ReLU → max-pool; 16, 32, 64, 128 channels) → global average pool → linear | 98,823 |
| ResNet18 frozen | ImageNet weights, all layers frozen, only a new last layer (512 → 7) is trained | 3,591 |
| ResNet18 fine-tune | ImageNet weights, new last layer, all layers trained | 11.18 M |

- Input: 224×224, normalised with the ImageNet mean/std. Loss: cross-entropy. 10 epochs, batch size 32.
- The saved checkpoint is the epoch with the best **validation** macro-F1, not the last epoch.
- **Final model:** ResNet18 fine-tune, SGD (momentum 0.9) with lr 1e-3, strong augmentation (random resized crop with scale 0.25–1, flip, rotation ±20°, colour jitter).
  It was chosen in a pre-registered protocol (`EXPERIMENTS.md`): optimizer and learning rate (E01), LP-FT / head lr / cosine schedule (E05), augmentation (E06), then a 3-seed confirmation of the top configs. Each prediction was committed to git before its result.

## Results

Test set: 205 own photos, evaluated **once**. Metric: macro-F1 (mean ± std over seeds).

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

- **Pretrained beats from scratch** with both data sources, and the frozen ResNet18 (3,591 trained parameters) already beats the SmallCNN (98,823).
- The no-aug fine-tune (0.456) is higher on test than the main model, but it was not chosen: the choice was made on validation, and one seed is within the ±0.04–0.06 seed spread.
- **v1 is a negative result:** Fruits-360 photos do not transfer to real photos; every model was near chance. Details: `results/FINDINGS.md`.
- **Experiments after v2:** tuning moved the test score only within seed noise (0.415 → 0.425). My prediction for the final config was rejected in the 3-seed check, and an early "SGD beats Adam" result turned out to be seed luck. The data source was the big lever (0.13 → 0.42). Full log: `EXPERIMENTS.md`.
- Validation F1 is about 0.66, test F1 0.43: the **domain gap** between Open Images photos and my kitchen photos.
- Figures: `results/analysis/confusion_matrix.png`, `results/analysis/curves.png`.

## What we measure and how to read the outputs

### The metrics

| metric | what it measures | why we use it | example from this project |
|---|---|---|---|
| **accuracy** | share of photos where the top answer is right | easy to understand | 0.460: about 94 of 205 photos right |
| **precision** (per class) | of the photos the model called X, how many really are X | shows "false alarms" | lemon 0.268: most "lemon" answers are wrong, lemon is where errors go |
| **recall** (per class) | of the real X photos, how many the model found | shows "missed" photos | grape 0.158: 32 of 38 grape photos were missed |
| **F1** (per class) | 2·P·R / (P + R), the harmonic mean | low if *either* precision or recall is low | grape: P = 1.00, R = 0.158 → F1 = 0.273 |
| **macro-F1** (main metric) | the plain average of the 7 per-class F1 scores | every fruit counts the same, no matter how many photos it has (grape 38, mandarin 23); a model cannot score well by always guessing the biggest class | (0.500 + 0.656 + 0.171 + 0.273 + 0.396 + 0.421 + 0.585) / 7 = **0.429** |
| **mean ± std over seeds** | the same run repeated with seeds 0, 1, 2 | a seed changes initialisation and data order; a difference smaller than the std is noise | final model 0.425 ± 0.036 |
| **top-k accuracy** | is the true class among the k most likely answers | a fair view when photos contain several fruits | top-1 0.454, top-3 0.820 |
| **coverage / accuracy at a threshold** | answer only if confidence ≥ t, otherwise say "not sure" | how a real app could avoid wrong answers | t = 0.8: answers 36% of photos, 73% of them right |
| **dev recall** | macro recall on the 50 dev photos (apple, pear, lemon) | a selection set from my own phone, used together with val F1 to choose settings | see `EXPERIMENTS.md` |

### `make metrics`: scores from the saved predictions

Reads every `results/predictions/*.csv` (one row per test photo: true class, predicted class, 7 probabilities) and recomputes the scores. Every test number in this README can be recomputed from these files without running a model.

```
                          accuracy               macro_f1
                              mean     std count     mean     std count
conf_sgd_strong             0.4602  0.0203     3   0.4254  0.0359     3   <- final model
v2_resnet18_finetune_aug1   0.4553  0.0373     3   0.4148  0.0565     3
v2_resnet18_frozen_aug1     0.4341     NaN     1   0.3851     NaN     1
v2_small_cnn_aug1           0.1902  0.0176     3   0.1114  0.0152     3   <- from scratch
small_cnn_aug1              0.1333  0.0197     3   0.0899  0.0166     3   <- v1 (Fruits-360)
```
`NaN` std means only one seed was run.

### `make analysis`: where the final model fails

**Per-class report** (seed 2, the median seed, so neither the best nor the worst):
```
              precision    recall  f1-score   support
       apple      0.447     0.567     0.500        30
      banana      0.538     0.840     0.656        25
  clementine      0.429     0.107     0.171        28
       grape      1.000     0.158     0.273        38
       lemon      0.268     0.760     0.396        25
    mandarin      0.533     0.348     0.421        23
        pear      0.655     0.528     0.585        36
   macro avg      0.553     0.472     0.429       205
```
- Banana is the easiest (unique shape). Clementine and grape are the hardest.
- **Grape: precision 1.00, recall 0.16.** When the model says "grape" it is always right, but it almost never says it. In Open Images, grapes are bunches; in my photos they are often one or two berries.
- **Lemon: recall 0.76, precision 0.27.** Lemon "absorbs" other classes (19 clementines, 12 grapes). Many of those photos really contain a cut lemon.

**Most frequent confusions** (true → predicted): clementine → lemon 19, grape → lemon 12, grape → banana 11, pear → apple 10.

**Confidence threshold:**
```
 threshold  coverage  accuracy_on_kept
       0.0     1.000             0.454
       0.5     0.698             0.524
       0.8     0.361             0.730
       0.9     0.254             0.808
mean confidence: correct 0.775, wrong 0.587
```
Higher confidence means more often right, so confidence carries useful information. This table is descriptive: the threshold was not tuned on the test set.

**Single fruit vs several fruits in the photo** (`make analysis` also runs `src/subset_metrics.py`):
```
single-fruit photos: 117, multi-fruit photos: 88
                                 accuracy        macro_f1
final ResNet18 FT    single       0.578 ± 0.039   0.540 ± 0.054
                     multi        0.303 ± 0.017   0.241 ± 0.015
SmallCNN (v2)        single       0.197 ± 0.015   0.086 ± 0.018
                     multi        0.182 ± 0.023   0.115 ± 0.013
```
On photos with one fruit the final model is about twice as good as on photos with several. SmallCNN is near chance on both, so it shows no gap. Caveat: the class mix differs between the subsets (21 of 38 grape photos are multi-fruit).

**Files in `results/analysis/`:** `confusion_matrix.png` (rows = true class, columns = predicted, the diagonal is correct), `curves.png` (train/val loss and val F1 per epoch for the final model and SmallCNN), `errors.csv` (all 112 errors, the 20 most confident labelled by cause), `top20_errors.jpg`, `threshold.csv`, `subset_metrics.csv`, `per_class.txt`.

## Where the model fails and how I would fix it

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

**A pipeline bug found while tracing one photo.** iPhone photos are stored sideways with an EXIF "rotate" tag, and `ImageFolder` ignores it, so 177/205 test photos and 46/50 dev photos reached the model rotated by 90°. I measured the effect on dev only: dev recall 0.652 as fed vs 0.651 upright (3 seeds), so no mean effect. The test numbers are kept as reported, because the test set was used once.

### Proposed fixes (not done because of time)

| problem | fix | why it should help | how I would check it |
|---|---|---|---|
| domain gap (val F1 0.66 vs test 0.43) | add ~20 own phone photos per class to training | the data source was the biggest lever so far (Fruits-360 → Open Images: test F1 0.13 → 0.42) | new photos only; `data/test` stays untouched; compare on a new held-out set |
| several fruits in one photo | multi-label output (sigmoid + BCE) or a detector trained on Open Images boxes | 11 of 20 confident errors are "a fruit that is really in the photo"; F1 0.54 on single-fruit vs 0.24 on multi-fruit photos | a multi-label test set where each photo lists every fruit in it |
| colour shortcut (red pear → apple) | stronger hue jitter (e.g. `hue=0.3`) or random grayscale | if colour stops being reliable during training, the model has to use shape | dev photos of red pears and green apples; watch lemon vs mandarin, where colour does help |
| tiny or cut fruit | higher input resolution, or split the photo into tiles and vote | at 224×224 one grape is a few pixels; strong crop aug (scale 0.25) already helped dev recall | recall on the tiny/partial photos |
| clementine vs mandarin | more data for both (~70 training photos each) or merge into one class | they are near-identical even for people | per-class F1 |
| photos stored sideways | `ImageOps.exif_transpose` before resizing (`src/demo.py --upright`) | the model sees the photo the way people do | already measured on dev: no mean effect, so not urgent |

### How it should be used in a real app
- Show the top-3 instead of one answer: top-3 accuracy is 0.82, top-1 is 0.45.
- Say "not sure" below a confidence threshold. On the test set, confidence ≥ 0.8 gives 73% accuracy on 36% of the photos. A real threshold would be chosen on a separate set, not on the test set.
- Rotate photos by their EXIF tag before the model.

## How to reproduce

Training ran on Kaggle (Tesla T4, torch 2.11, ~2.5 min per run). Analysis and demo run on a laptop (CPU or Apple MPS).
The `Makefile` has shortcuts for the commands below (`make all` = metrics + analysis + demo, no training needed).

```bash
pip install -r requirements.txt
python src/download_openimages.py                 # data/train_val_oi, seed 42       (make data)

# final model (repeat for seed 0, 1, 2)                                              (make train)
python src/train.py --model resnet18_finetune --data data/train_val_oi --optim sgd --lr 1e-3 --aug strong --seed 0 --exp Confirm --name conf_sgd_strong_seed0
python src/predict.py --run conf_sgd_strong_seed0 --model resnet18_finetune         # (make predict)

# v2 baselines (models: small_cnn, resnet18_frozen, resnet18_finetune)
python src/train.py --model small_cnn --augment --seed 0 --data data/train_val_oi --tag v2_
python src/predict.py --run v2_small_cnn_aug1_seed0

python src/metrics.py          # accuracy and macro-F1 from all prediction CSVs     (make metrics)
python src/analyze.py          # confusion matrix, curves, threshold, error list    (make analysis)
python src/subset_metrics.py   # single-fruit vs multi-fruit photos
```

- The exact arguments of every experiment run are in `results/experiments.csv`. The notebooks that ran them are in `notebooks/`.
- Same seed gives the same numbers: all E01–E06 reruns matched the first runs to 4 decimals.

## Demo

```bash
python src/demo.py data/test/apple/IMG_6429.jpg                  # top-3 classes, same numbers as the predictions CSV
python src/demo.py my_photo.jpg --upright --threshold 0.8        # rotate by EXIF, say "not sure" below 0.8
make demo IMG=my_photo.jpg                                       # the same with threshold 0.8
```

Example output:
```
lemon       0.560
apple       0.293
pear        0.084
answer: not sure (top confidence 0.560 < threshold 0.8)
```
The steps are the same as for the test set: open the photo → RGB → resize to 224×224 → normalise with ImageNet mean/std → ResNet18 → softmax over 7 classes → top-3. The numbers match the row of this photo in `results/predictions/conf_sgd_strong_seed2.csv`. Here the true class (apple) is second. The photo shows an apple *and* a lemon, and the threshold turns the answer into "not sure".
iPhone HEIC photos must be converted first: `sips -s format jpeg photo.heic --out photo.jpg`.

## Repository structure

```
data/test/                 my 205 test photos (frozen before training)
data/dev/                  50 dev photos for choosing settings
data/test_multi_fruit.csv  single vs multi-fruit labels (analysis only)
src/                       download, data, models, train, predict, metrics, analyze, subset_metrics, demo
results/                   predictions, training histories, experiment logs, analysis figures
EXPERIMENTS.md             pre-registered experiment protocol: predictions, results, decisions
notebooks/                 the Colab and Kaggle notebooks that ran the training
Makefile, requirements.txt
```

## Weights

The final model weights (`conf_sgd_strong_seed0/1/2.pt`, ~45 MB each) are not in git: [Google Drive](https://drive.google.com/drive/folders/1mduWWrPpUpikVgdAb1g15ti6QRUBaYMk?usp=sharing).
Put them into `checkpoints/`.

## AI use

I used Claude (Anthropic) as an assistant during this project:
- planning the experiment protocol and explaining concepts (optimizers, LP-FT, augmentation);
- drafting code, which I typed in myself, ran, and checked (`train.py` flags, `analyze.py`, `demo.py`);
- a first draft of error-cause labels for the 20 most confident mistakes, which I checked against the photos and corrected (for example pear/IMG_6455: a lemon next to a lemon-shaped yellow pear);
- supporting of wording the README.

All photos, all training runs (Colab, Kaggle) and all decisions about the data and the final model are mine. The predictions in `EXPERIMENTS.md` were committed before each result.
