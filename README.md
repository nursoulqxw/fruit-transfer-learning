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
![banana](data/test/banana/IMG_???.jpg)
![lemon](data/test/lemon/IMG_???.jpg)
![mandarin](data/test/mandarin/IMG_???.jpg)
![clementine](data/test/clementine/IMG_???.jpg)
![grape](data/test/grape/IMG_???.jpg)
![apple](data/test/apple/IMG_???.jpg)
![pear](data/test/pear/IMG_???.jpg)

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