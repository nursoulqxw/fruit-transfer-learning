# Findings (v2: trained on Open Images, tested once on my own phone photos)

All numbers are macro-F1. Test = my 205 phone photos (`data/test/`), evaluated once after all training was finished.
Chance level for 7 classes is about 0.14.

## Results

| Model | Val (Open Images) | Test v1 (trained on Fruits-360) | Test v2 (trained on Open Images) |
|---|---|---|---|
| Small CNN, aug, 3 seeds | 0.295 ± 0.013 | 0.090 ± 0.017 | **0.111 ± 0.015** |
| ResNet18 fine-tune, aug, 3 seeds | 0.663 ± 0.004 | 0.128 ± 0.017 | **0.415 ± 0.057** |
| ResNet18 frozen, aug | 0.585 | 0.262 | 0.385 |
| ResNet18 fine-tune, no aug | 0.645 | 0.128 | 0.456 |
| Small CNN, no aug | 0.304 | 0.045 | 0.166 |

Source: `results/test_scores.csv`, `results/test_summary.csv`, `results/experiment_log.csv`.

## What this means

1. **Transfer learning works on real photos, but only with suitable training data.**
   Fine-tuned ResNet18 went from 0.13 (v1) to 0.41 (v2), about 3×. The small CNN trained from scratch
   stays near chance (0.11).
2. **The training data source mattered more than the model.** The same ResNet18 scored 0.13 when trained
   on Fruits-360 (white background, frames from rotation videos) and 0.41 when trained on Open Images.
3. **A domain gap remains: val 0.66 vs test 0.41.** Open Images photos still differ from my test photos
   (kitchen scenes, plastic bags, several fruits in one frame, label = the fruit the photo was taken for).
4. **Seed spread is much larger on the test set (± 0.057) than on val (± 0.004).** On unfamiliar data,
   models trained with different seeds make different mistakes.
5. **Negative result: augmentation did not help on the test set.** No aug 0.456 (1 run) vs aug
   0.415 ± 0.057 (3 runs). The difference is smaller than the seed spread, so the honest conclusion is
   "no measurable effect, within noise". On training data, augmentation did reduce overfitting
   (final train loss 0.11 with aug vs 0.007 without).

## Model selection rule

The main model is **ResNet18 fine-tune + augmentation**. It was chosen on the validation set, before
the test set was used. The no-aug model scores slightly higher on test, but it is a single run, the
difference is within noise, and choosing it because of the test score would be tuning on the test set.