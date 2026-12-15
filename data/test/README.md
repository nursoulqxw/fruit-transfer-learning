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
- Different fruits per class: 5 bananas, 3 lemons, ??? mandarins, ??? clementines,
  1 bunch of black grapes (split into smaller bunches), ??? apples (red, green, yellow),
  ??? pears (different colors and sizes).
- Different light, angles, distances and backgrounds. Some hard photos
  (peeled, cut, partly hidden).
- Photos were resized so the longest side is 1024 px (macOS `sips -Z 1024`),
  to keep the repository small. Full-size originals with EXIF metadata are kept locally.
- Location data was turned off. No faces or personal information.
- The test set is used only once, for the final evaluation. It is not used for training or for choosing models.

## Labeling rules
- Each photo contains one fruit class only.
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