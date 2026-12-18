#set page(paper: "a4", margin: (x: 1.6cm, y: 1.4cm))
#set text(size: 9.5pt)
#set par(justify: true, leading: 0.55em, spacing: 0.75em)
#set heading(numbering: "1.")
#show heading.where(level: 1): it => block(above: 0.9em, below: 0.45em, text(size: 11pt, it))
#set table(inset: (x: 4pt, y: 2.5pt), stroke: 0.4pt + gray)
#show table: set text(size: 8.5pt)

#align(center)[
  #text(size: 14pt, weight: "bold")[Pretrained vs from-scratch CNNs on my own fruit photos] \
  #v(0.15em)
  CSCI1409 Deep Learning, final project (Option A) · Student: Nurislam Aliyev · Instructor: Aidyn Abirov · December 2026 \
  Code and data: #link("https://github.com/nursoulqxw/fruit-transfer-learning")[github.com/nursoulqxw/fruit-transfer-learning]
]

= Question and answer
*How much better is a fine-tuned pretrained CNN than a small CNN trained from scratch, when both are tested on real fruit photos I took with my phone?* Seven classes: apple, banana, clementine, grape, lemon, mandarin, pear. Main metric: macro-F1, so that every class counts the same despite unequal class sizes (23–38 photos).

*Answer:* the fine-tuned ResNet18 reaches *0.425 ± 0.036* test macro-F1, the SmallCNN trained from scratch *0.111 ± 0.015* (3 seeds each, the same training data). The gap (+0.31) is about 9× the seed spread. Both models are much worse on my photos than on validation (domain gap), and the main failure is photos with several fruits.

= Data and why there is no leakage
- *Test set:* 205 own iPhone photos (Dec 14–15), committed to git (`b57cb84`) *before any training*, never changed afterwards, evaluated *once* (experiment E09). It holds only my photos, so it cannot overlap with internet training data.
- *Training/validation:* Open Images V7, human-verified labels; a photo is kept only if exactly one of my 7 classes is labelled on it. Up to 300 per class, random 80/20 split with seed 42 (1376 train / 332 val); clementine and mandarin have only about 70 training photos each.
- *Dev set:* 50 new phone photos (apple, pear, lemon), taken on Dec 17 after the test set was frozen, with no file overlap. Used with validation to choose settings, because validation does not look like my photos.
- *v1 (negative result):* trained on Fruits-360 (one fruit on a white background): every model was near chance on my photos (fine-tune 0.128, SmallCNN 0.090). This motivated the switch of data source.

= Method
SmallCNN: 4 blocks (conv 3×3, BatchNorm, ReLU, max-pool; 16–128 channels), global average pool, linear layer; *98,823* parameters. ResNet18 with ImageNet weights and a new 512→7 layer, either *frozen* (3,591 trained parameters) or *fully fine-tuned* (11.18 M). Input 224×224 with ImageNet normalisation, cross-entropy loss, 10 epochs, batch 32. The saved checkpoint is the epoch with the best validation macro-F1.

Settings were chosen in a *pre-registered protocol* (`EXPERIMENTS.md`): before each experiment I committed a prediction and a decision rule (score = mean of val macro-F1 and dev recall; adopt a change only if it gains ≥ 0.02), then ran it. E01 compared optimizers and learning rates, E05 LP-FT / head learning rate / cosine schedule, E06 augmentation; the top three configurations were then repeated with 3 seeds. Same seed gives identical numbers: all reruns matched to 4 decimals.

= Results
#grid(columns: (1.15fr, 1fr), gutter: 10pt,
  table(columns: (auto, 1fr, auto, auto), align: (left, left, center, center),
    table.header([*data*], [*model*], [*test macro-F1*], [*acc.*]),
    [v2], [SmallCNN from scratch (3 seeds)], [0.111 ± 0.015], [0.190],
    [v2], [ResNet18 frozen (1 seed)], [0.385], [0.434],
    [v2], [ResNet18 fine-tune, Adam 1e-4 (3 seeds)], [0.415 ± 0.057], [0.455],
    [v2], [*final:* fine-tune, SGD 1e-3, strong aug (3 seeds)], [*0.425 ± 0.036*], [*0.460*],
    [v1], [SmallCNN, Fruits-360 (3 seeds)], [0.090 ± 0.017], [0.133],
    [v1], [ResNet18 fine-tune, Fruits-360 (3 seeds)], [0.128 ± 0.017], [0.198],
  ),
  [
    - Pretrained beats from scratch with both data sources; even the frozen ResNet18 with 3,591 trained parameters beats the SmallCNN.
    - Validation F1 ≈ 0.66 vs test 0.43: the domain gap between Open Images and my kitchen photos.
    - The data source was the big lever (0.13 → 0.42). Tuning moved the test score only within seed noise (0.415 → 0.425).
  ]
)

*What the experiments showed.* SGD 1e-3 looked better than Adam 1e-4 on seed 0 (dev recall 0.665 vs 0.595), but over 3 seeds the dev recall was equal (0.610 vs 0.616): it was seed luck. Geometric augmentation raised dev recall by about 0.12 while barely changing validation, and colour-only augmentation did nothing. LP-FT, a higher head learning rate and a cosine schedule did not help. My prediction that the standard augmentation would match the strong crop augmentation was rejected (score 0.629 vs 0.657), so the strong one became the final configuration. One dev photo moves dev recall by ≈ 0.02, so dev differences below that are noise.

= Where the model fails and why
#grid(columns: (1fr, 1.35fr), gutter: 10pt,
  image("confusion_matrix.png", width: 100%),
  [
    *Per class* (seed 2, the median seed): banana is easiest (F1 0.66); clementine (0.17) and grape (0.27) are hardest. Grape has precision 1.00 but recall 0.16: Open Images grapes are bunches (plus blueberries as label noise), mine are often one or two berries. Bunches are 4/4 correct, 1–3 loose berries 0/9 when upright; zooming in on a berry or tiling it does not help, and Grad-CAM puts the "grape" evidence on tight clusters, so the model learned "grape = bunch" (`src/explain_grape.py`). Lemon has recall 0.76 but precision 0.27: it absorbs 19 clementines and 12 grapes.

    *Causes of the 20 most confident errors* (labelled by looking at each photo): another fruit really present 11, tiny/cut/peeled fruit 5, unusual colour 2 (a red pear called "apple" 0.89, because the model relies on colour, not shape), distractor 2 (pears on a laptop screen), clear single whole fruit 0.

    *Single vs several fruits* (88 photos marked by hand after the test run): the final model scores 0.54 macro-F1 on single-fruit photos vs 0.24 on multi-fruit ones; SmallCNN is near chance on both. Top-3 accuracy is 0.82 vs top-1 0.45: the true fruit is usually among the guesses, but the task allows one label for a photo with several fruits.

    *A pipeline bug:* iPhone photos are stored sideways with an EXIF rotation tag that `ImageFolder` ignores, so 177/205 test photos reached the model rotated by 90°. Measured on dev only: 0.652 as fed vs 0.651 upright, so no mean effect; test numbers are kept as reported.
  ]
)

#figure(image("curves.png", width: 88%), caption: [Training curves: final model (seed 2) vs SmallCNN (seed 0). The pretrained model starts at a much higher validation F1 after one epoch and its validation loss stops improving after epoch 6 while the training loss keeps falling (mild overfitting); the SmallCNN barely learns in 10 epochs.])

= How the model is used, run and updated (system design)
I built and tested a website (`app/`, `Dockerfile`; diagram in the README): try a photo, browse all results and the 205 test photos with their predictions (and re-run the model on any of them), and see the prediction history.
- *Use:* the browser page sends a photo to `POST /predict` (FastAPI). The server rotates the photo by its EXIF tag and resizes it to 224×224. A *gate* (the original ImageNet ResNet18) first checks that the photo shows a fruit at all, because my 7-class model must always pick a fruit (a photo of a card got "apple 45.6%"); the gate separates fruit from non-fruit with AUC 0.97 vs 0.79 for my model's own confidence, with a threshold chosen on dev and Open Images photos, not on the test set. Then the server returns the *top-3* fruits with probabilities. Below a confidence threshold (default 0.8) the answer is "not sure": on the test set, confidence ≥ 0.8 is right 73% of the time on 36% of photos (descriptive only; a real threshold must be chosen on a separate set).
- *Run:* the weights (43 MB) are loaded once when the server starts; one prediction takes about 15–40 ms on a laptop CPU. The serving code imports the same preprocessing and model code as training, so the two cannot drift apart. Code, pinned dependencies and the weights are packed into one Docker image (CPU-only torch, non-root user, health check). The container returns exactly the saved test prediction (lemon 0.5599 for apple/IMG_6429 with the test pipeline), and 10 API tests check this, the reported scores and the gate.
- *Update:* every prediction is logged in SQLite and a photo is kept only with user consent (re-encoded without EXIF). Label the low-confidence photos, add them to training (they are the target domain), retrain, and deploy the new image only if it beats the old one on a *fixed* held-out set of real photos that is never trained on.

= Limitations and next steps
One person's kitchen, 205 test photos and 3 seeds give wide uncertainty (±0.04 on test). Next steps in order of expected impact: (1) add about 20 own photos per class to training, since the data source mattered most; (2) multi-label output or a detector (Open Images has boxes) for photos with several fruits; (3) stronger hue jitter so colour stops being a shortcut; (4) higher resolution or tiling for tiny fruit; (5) more clementine/mandarin data or merging the two classes.

= AI use
I used Claude (Anthropic) as an assistant for planning the experiment protocol, explaining concepts, drafting code that I typed in myself, ran and checked, a first draft of the error-cause labels that I checked against the photos and corrected, and the wording of the README and this report. All photos, all training runs (Colab, Kaggle) and all decisions about the data and the final model are mine; predictions were committed before each result.
