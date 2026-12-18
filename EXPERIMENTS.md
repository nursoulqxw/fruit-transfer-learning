# Experiment protocol (written and committed before any of these runs)

## Why
v2 (ResNet18 fine-tuned on Open Images) reached val macro-F1 0.66 but test macro-F1 0.41.
These experiments test *why*, and whether training choices can close part of that gap.
Each experiment changes one thing and has a hypothesis written before running it.

## Honesty note
This protocol was written on 17 Dec 2026, after the v2 test evaluation.
No test number is used for any decision below. The test set (`data/test/`, commit b57cb84)
is evaluated **once more**, only for the final configuration (E09).

## Data
| Set | Source | Size | Used for |
|---|---|---|---|
| train | Open Images (`src/download_openimages.py`) | 1376 | training |
| val | Open Images, stratified 20%, seed 42 | 332 | best epoch inside a run |
| dev | **new** phone photos, taken 17 Dec 2026 | 50 (apple 15, pear 18, lemon 17) | choosing between configurations |
| test | my phone photos, commit b57cb84 | 205 | final answer, once |

Dev limitations: only 3 of 7 classes (the fruits I had at home); may show the same physical
fruits as the test set; same labeling rule as the test set.

## Selection rule
**score = (val macro-F1 + dev recall) / 2**
- val macro-F1 (7 classes) stops the model from dropping classes.
- dev recall = mean per-class accuracy on apple, pear, lemon (a prediction of any other class is wrong).
  Using dev alone would reward a model that predicts apple/pear/lemon for everything.
- A change is adopted only if it improves the score by **≥ 0.02** over the current baseline
  (one dev photo ≈ 0.02); otherwise the simpler option is kept.
- Experiments run in order; each winner becomes the baseline for the next one.

## Baseline (start)
ResNet18 fine-tune, Adam, lr 1e-4, batch 32, 10 epochs, full augmentation, constant lr, seed 0.

## Experiments
| ID | Changes | Options | Hypothesis |
|---|---|---|---|
| E01 | optimizer, lr | Adam 1e-5 / 1e-4 / 1e-3; AdamW 1e-4 (wd 0.01); SGD m=0.9 × 1e-3 / 1e-2 / 1e-1 | 1e-3 destroys pretrained features, 1e-5 learns too slowly in 10 epochs; SGD below Adam in 10 epochs |
| E05 | how to fine-tune | full fine-tune; LP-FT (3 epochs frozen, then all); backbone lr ×0.1 of head lr; 1-epoch warmup + cosine | in v1 frozen beat fine-tune: fine-tuning distorts pretrained features under domain shift (Kumar et al., ICLR 2022). LP-FT should help on dev more than on val |
| E06 | augmentation | none; geometric only; color only; full; strong crop (scale 0.25–1) | test/dev fruits are small and off-center, so strong crop should help on dev; color jitter matters less |
| E04 | regularization (optional) | label smoothing 0 / 0.1 | less overconfident, small gain on dev |
| E03 | capacity (optional) | ResNet18 / ResNet50 / EfficientNet-B0 | bigger models overfit 1376 images on val, but may transfer better to dev |
| Confirm | top 2 configurations by score | seeds 0, 1, 2 | the winner on one seed may be noise |
| E07 | data amount | 25% / 50% / 100% of train × 3 seeds, final config | if F1 still rises at 100%, more data is the next step |
| E08 | ensemble, TTA | mean of 3 seeds; + horizontal flip | ensembling reduces the large seed spread seen on test (± 0.057) |
| E09 | **final test, once** | final config × 3 seeds vs current main (0.415 ± 0.057) | does the dev gain transfer to the test set? |
| E10 | robustness | test with rotation / brightness / blur / crop | which shooting condition hurts most |
| E11 | confidence threshold | reject if confidence < t, t = 0…0.9 | accuracy on accepted photos rises as coverage falls |
| E12 | errors + Grad-CAM | 10+ errors grouped by cause | wrong predictions look at background, bags, other fruits |
| E13 | feature map | PCA of ResNet features: Open Images vs dev vs test | the domain gap is visible as separate clusters |

All runs are logged in `results/experiment_log.csv`, including failed ones.

## Predictions before E01 results
- Mine: AdamW 1e-4 will be the best. Reason: fine-tuned ResNet18 overfits (val loss rises after
  epoch 3–5 while train loss falls to 0.11); weight decay regularizes, especially the new fc head, and AdamW applies it correctly (decoupled from Adam's per-weight scaling).
  Rejected if AdamW's score is not at least 0.02 above Adam 1e-4.
  Risk: lr·wd = 1e-6 per step, so the effect may be too small to see in 430 steps.

## E01 result (seed 0)
| run | val F1 | dev recall | score |
|---|---|---|---|
| SGD 1e-3 | 0.642 | 0.665 | 0.654 |
| Adam 1e-4 (baseline) | 0.659 | 0.595 | 0.627 |
| AdamW 1e-4 | 0.658 | 0.593 | 0.626 |
| SGD 1e-2 | 0.635 | 0.534 | 0.584 |
| Adam 1e-5 | 0.573 | 0.580 | 0.576 |
| Adam 1e-3 | 0.528 | 0.459 | 0.494 |
| SGD 1e-1 | 0.159 | 0.282 | 0.221 |

Decision: SGD 1e-3 is +0.027 over the baseline (≥ 0.02), so it is the new baseline.
- My AdamW prediction is rejected: −0.001, curves almost identical (weight decay shrank weights ~0.04%).
- Claude's "SGD 1e-3 underfits" is rejected: it overfits less (val loss stays ~0.85, Adam's rises to 1.08).
  Likely reason: Adam moves every weight by ~lr, SGD moves weights with small gradients
  (early layers) very little, so pretrained features are kept; this helps on dev (+0.07), not on val.
- SGD 1e-1 diverged (val loss 3768 in epoch 1), then stayed near chance.
- Adam 1e-4 reproduced the v2 seed-0 run exactly (same losses), so runs are deterministic.

## E05 result (base: SGD 1e-3, full aug, seed 0)
| run | val F1 | dev recall | score |
|---|---|---|---|
| baseline (e01_sgd_1e-3) | 0.642 | 0.665 | 0.654 |
| LP-FT, 3 epochs | 0.644 | 0.644 | 0.644 |
| head lr ×10 | 0.649 | 0.626 | 0.638 |
| warmup + cosine | 0.627 | 0.619 | 0.623 |

Decision: no option is ≥ 0.02 better; SGD 1e-3 (constant lr, one lr) stays the baseline.
- LP-FT hypothesis not supported here: SGD already barely changes early layers, so there is
  little feature distortion left to prevent. Tested only with SGD (see E05x).
- Head lr 1e-2 is unstable (val loss 1.06 → 1.63 → 1.21), like SGD 1e-2 in E01.
- Cosine decays lr to ~0 in 10 epochs; val F1 is flat from epoch 7 (under-training).

## Predictions before E06
- strong crop is best on dev (dev/test fruits are small and off-center);
- none overfits most (like v2 no-aug: train loss → 0.007);
- E05x: LP-FT helps Adam more than SGD (score > 0.627 + 0.02).

## E06 result (base: SGD 1e-3, seed 0) and E05x
| run | val F1 | dev recall | score |
|---|---|---|---|
| full (baseline) | 0.642 | 0.665 | 0.654 |
| strong crop | 0.655 | 0.648 | 0.652 |
| geo only | 0.648 | 0.640 | 0.644 |
| none | 0.645 | 0.522 | 0.583 |
| color only | 0.640 | 0.519 | 0.580 |
| E05x: Adam 1e-4 + LP-FT 3 | 0.661 | 0.507 | 0.584 |

Decision: nothing is ≥ 0.02 better; SGD 1e-3 + full augmentation stays the baseline.
- Augmentation barely changes val (0.640–0.655) but changes dev a lot: without geometric
  augmentation dev recall is ~0.52, with it 0.64–0.67 (+0.12, ~6 of 50 photos).
  Open Images val alone would have said "augmentation does not matter".
- Geometric augmentation does the work (color ≈ none, geo ≈ full): dev fruits are small,
  off-center and rotated; colors are similar in both domains.
- Strong crop: best epoch is the last one and val loss still falls, so it may need more than
  10 epochs (not tested).
- E05x is not a fair LP-FT test: with lr 1e-4 the head barely learned in 3 epochs
  (val F1 0.255), so the LP phase was wasted.
- Prediction check: "strong best on dev" rejected; "none overfits most" confirmed
  (train loss 0.084); "LP-FT helps Adam" rejected, with the caveat above.
- E04 and E03 (optional) were not run because of time.

## Predictions before Confirm
- SGD 1e-3 + full keeps a higher mean score than strong crop, but the difference is < 0.02.
- Both SGD configurations beat Adam 1e-4 on dev recall in the mean over 3 seeds.
- Rule: choose the higher mean score; if the gap is < 0.02, keep full (the simpler, tested one).

## Confirm result (3 seeds, mean ± std)
| config | val F1 | dev recall | score |
|---|---|---|---|
| sgd_strong | 0.661 ± 0.018 | 0.652 ± 0.028 | 0.657 ± 0.007 |
| adam_full  | 0.663 ± 0.003 | 0.616 ± 0.029 | 0.640 ± 0.016 |
| sgd_full   | 0.648 ± 0.007 | 0.610 ± 0.051 | 0.629 ± 0.022 |

- Rule: strong − full = 0.028 ≥ 0.02 → final config = SGD 1e-3 + strong aug.
- My prediction (full ≥ strong) is rejected.
- E01's "SGD beats Adam on dev" was seed-0 luck: over 3 seeds dev recall is 0.610 vs 0.616.
- Dev noise: one photo ≈ 0.02 macro recall, so the 0.02 threshold ≈ 1 photo.
- Not tested: Adam + strong. Strong's best epoch was 10 in all seeds, so it may need more epochs.
- Reproducibility: all E01–E06 reruns matched the first runs to 4 decimals.

## Predictions before E09 (test, run once)
- Final model (sgd_strong, 3 seeds) test macro-F1 mean > 0.415 (v2 main), around 0.45.
- Still a large gap from val (0.66) because of the domain gap.
- Clementine vs mandarin will remain the worst pair (~70 train images each, visually near-identical).

## E09 result (test, run once)
| model | test macro-F1 | test acc |
|---|---|---|
| final: SGD 1e-3 + strong aug (3 seeds) | 0.425 ± 0.036 | 0.460 ± 0.020 |
| v2 main: Adam 1e-4 + full aug (3 seeds) | 0.415 ± 0.057 | 0.455 ± 0.037 |

- Prediction "> 0.415" holds formally, "≈ 0.45" does not. +0.010 is well inside seed noise: no real test improvement, only lower variance.
- Dev gain (+0.04) did not transfer: dev covers only 3 of 7 classes and is small (1 photo ≈ 0.02), so selection partly fit dev noise.
- Conclusion: data source was the big lever (v1 0.13 → v2 0.42); optimizer and augmentation tuning moved test only within noise.
- Test set not used for any further decision.

## E12 finding: EXIF orientation (found while tracing one photo)
- iPhone photos are stored sideways with an EXIF rotation tag; torchvision ImageFolder ignores it.
- 177/205 test and 46/50 dev photos were fed to the model rotated by 90°.
- Impact measured on dev only (final model, 3 seeds): dev recall 0.652 as fed vs 0.651 upright, so no mean effect (round fruit, RandomRotation(20) in training). Single photos can change a lot (test apple/IMG_6429: lemon 0.56 vs 0.88).
- Test numbers are kept as reported (test used once). Fix for a real app: ImageOps.exif_transpose before resizing (src/demo.py --upright).

## E12 result: error causes (20 most confident mistakes, seed 2)
- other_fruit_present 11, tiny_or_partial 5, unusual_color 2, distractor 2, clear single whole fruit 0.
- Top-1 accuracy 0.454, top-3 0.820: the true fruit is usually among the top guesses; the single-label metric punishes multi-fruit photos.

## E12b: single-fruit vs multi-fruit photos
- Labelled after E09, for analysis only: multi = 1 if another fruit or vegetable is visible (88 of 205). File: data/test_multi_fruit.csv.
- Final model (3 seeds): single 0.578 acc / 0.540 macro-F1, multi 0.303 / 0.241. SmallCNN: 0.197 / 0.086 vs 0.182 / 0.115 (near chance on both).
- Confirms the error analysis: multiple fruits in one photo are the main failure. Caveat: the class mix differs between subsets (21 of 38 grape photos are multi).

## E12c: why black grapes are called apple / banana / pear (diagnosis, no decision)
- Script: `src/explain_grape.py` (final model seed 2, 38 grape test photos; the model and the test set are unchanged).
- Bunch or >= 8 berries: 4/4 correct (as fed, upright and cropped). 1-3 loose berries: 2/9 as fed (p(grape) 0.43 and 0.51, both flip to "apple" when upright), 0/9 upright or cropped. Grape with other fruit: 0/21.
- Hypothesis "the berry is too small after resizing to 224": rejected, cropping until one berry fills the frame does not help.
- Hypothesis "more berries = grape": rejected, one berry tiled 2x2..4x4 lowers p(grape) (0.34 -> 0.07).
- Supported: the model's "grape" is a bunch. Open Images sample (30 "grape" photos): ~19 bunches on the vine, ~9 other berries or label noise (blueberries, elderberries), 0 loose berries on a table. Grad-CAM: on correct photos the evidence sits on the tight cluster and stems; on a loose berry the berry pushes "pear"/"apple" and the weak "grape" evidence comes from background texture.

## Website gate: "is it a fruit at all?" (no test set used)
- Problem: a photo of a card got "apple 45.6%"; the closed-set model must always pick one of 7 fruits.
- Gate: original ImageNet ResNet18, fruit score = total probability of produce classes 936-957 and 987-990. Calibrated with `src/calibrate_gate.py` on dev (50) + Open Images fruit (64) + Open Images non-fruit (84).
- AUC fruit vs non-fruit: gate 0.968, max softmax of my model 0.790.
- Threshold 0.003: rejects 14% of dev photos (small fruit in kitchen scenes) and 3% of Open Images fruit; catches 85% of non-fruit.
