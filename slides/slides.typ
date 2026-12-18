// 5 slides, 16:9.  Build: make slides  (typst compile slides/slides.typ)
// Charts: python slides/make_charts.py (computed from results/predictions/*.csv)
#let bg = rgb("#d6e3d8")
#let navy = rgb("#13154a")
#let ink = rgb("#1d1d1b")
#let muted = rgb("#55595a")
#let teal = rgb("#00927f")
#let orange = rgb("#d0702a")

#set page(width: 33.867cm, height: 19.05cm, margin: (x: 1.3cm, top: 1.0cm, bottom: 0.9cm), fill: bg,
  footer: context [#set text(size: 10pt, fill: muted); Pretrained vs from-scratch CNNs on my own fruit photos · CSCI1409 Deep Learning #h(1fr) #counter(page).display() / 5])
#set text(font: "Avenir Next", size: 15pt, fill: ink)
#set par(leading: 0.55em)
#set list(spacing: 0.6em, marker: text(fill: teal)[●])

#let title(t, sub: none) = grid(columns: (auto, 1fr), align: (left + horizon, right + horizon),
  text(font: "Georgia", weight: "bold", size: 40pt, fill: navy, t),
  if sub != none { text(size: 16pt, fill: navy, sub) })
#let num(n) = box(width: 1.25cm, height: 1.25cm, radius: 50%, fill: navy,
  align(center + horizon, text(size: 20pt, fill: white, weight: "medium", str(n))))
#let card(body, inset: 14pt, fill: white, height: 100%) = box(width: 100%, height: height, radius: 16pt, fill: fill, inset: inset, body)
#let step(n, icon, head, body) = card[
  #grid(columns: (auto, 1fr), align: (left + horizon, right + horizon), num(n), text(size: 26pt, icon))
  #v(0.15em)
  #align(center)[#text(weight: "bold", size: 15.5pt, head)]
  #v(-0.2em)
  #align(center)[#text(size: 13.5pt, body)]
]
#let arrow(dir: 0deg) = align(center + horizon, rotate(dir, reflow: true,
  polygon(fill: navy, (0pt, 12pt), (26pt, 12pt), (26pt, 0pt), (50pt, 24pt), (26pt, 48pt), (26pt, 36pt), (0pt, 36pt))))
#let stat(value, label, color: teal) = card(fill: color.lighten(85%))[
  #let (main, ..rest) = value.split(" ± ")
  #text(font: "Georgia", weight: "bold", size: 38pt, fill: color, main)#if rest.len() > 0 { text(font: "Georgia", size: 20pt, fill: color, " ± " + rest.at(0)) } \
  #text(size: 13pt, label)]
#let check(req, how) = grid(columns: (0.7cm, 1fr), gutter: 6pt,
  text(fill: teal, weight: "bold", size: 16pt)[✓], [#text(weight: "bold", req) \ #text(size: 12.5pt, fill: muted, how)])

// ─────────────────────────── 1. Question, answer, requirements
#title("Fruit Transfer Learning", sub: [Final project, Option A · own test photos])
#v(0.3em)
#grid(columns: (1.05fr, 1fr), gutter: 20pt, rows: 14.2cm,
  [
    #card(inset: 16pt, height: 6.4cm)[
      #text(size: 13pt, fill: muted, weight: "medium")[RESEARCH QUESTION]\
      #text(size: 19pt, weight: "medium")[Does a CNN pretrained on ImageNet beat a small CNN trained from scratch on real fruit photos I took with my phone?]
      #v(0.2em)
      #text(size: 13pt, fill: muted)[7 classes: apple · banana · clementine · grape · lemon · mandarin · pear. Main metric: macro-F1, so every fruit counts the same.]
    ]
    #v(0.6em)
    #box(height: 4.6cm, grid(columns: (1fr, 1fr), gutter: 14pt,
      stat("0.425 ± 0.036", [fine-tuned ResNet18 · test macro-F1 · 3 seeds]),
      stat("0.111 ± 0.015", [SmallCNN from scratch · same data · 3 seeds], color: orange)))
    #v(0.6em)
    #text(size: 15pt)[*Answer: yes.* The gap (+0.31) is about 9× the seed spread, so it is not noise.]
  ],
  card(inset: 18pt)[
    #text(size: 13pt, fill: muted, weight: "medium")[PROJECT REQUIREMENTS → HOW THEY ARE MET]
    #v(0.3em)
    #check[Own test set, frozen before training][205 iPhone photos (≥150), committed in git `b57cb84` before any run]
    #check[Pretrained vs from-scratch baseline][SmallCNN (99K params) vs ResNet18 frozen / fine-tuned]
    #check[Seeds and spread][3 seeds per main model, reported as mean ± std]
    #check[Test set used once; choices on validation][all settings chosen on val + dev; test run once (E09)]
    #check[Error analysis, 10+ errors by cause][20 confident errors labelled; confusion matrix; subsets]
    #check[Reproducible, weights, demo][Makefile, pinned requirements, weights link, website in Docker]
  ]
)

// ─────────────────────────── 2. Methodology pipeline
#pagebreak()
#title("Methodology", sub: [Research pipeline: from my photos to a deployed model])
#v(0.4em)
#let h = 6.3cm
#grid(columns: (1fr, 1.1cm, 1fr, 1.1cm, 1fr, 1.1cm, 1fr), rows: (h, 1.5cm, h), row-gutter: 0pt,
  step(1, "📱", [Test set first], [205 own iPhone photos of 7 fruits, labelled, committed to git *before* training]),
  arrow(),
  step(2, "🗂️", [Training data], [Open Images V7: one of my 7 labels per photo, up to 300 per class, 80/20 split (1376 / 332)]),
  arrow(),
  step(3, "🖼️", [Preprocessing], [Resize 224×224, ImageNet normalisation; augmentation: crop, flip, rotation, colour]),
  arrow(),
  step(4, "🧠", [Models], [SmallCNN from scratch (99K) vs ResNet18 from ImageNet, frozen (3.6K) or fine-tuned (11.2M)]),
  [], [], [], [], [], [], arrow(dir: 90deg),
  [], [],
  step(7, "🚀", [Deployment], [FastAPI website + "is it a fruit?" gate, top-3 and "not sure", Docker image]),
  arrow(dir: 180deg),
  step(6, "📊", [Evaluation], [Test set *once*: macro-F1, accuracy, per class, confusion matrix, mean ± std over 3 seeds]),
  arrow(dir: 180deg),
  step(5, "⚖️", [Selection protocol], [Choose on val F1 + 50 own dev photos; prediction committed *before* each experiment]),
)
#v(0.3em)
#align(center, text(size: 12.5pt, fill: muted)[Figure: seven-step methodology. Steps 1–5 never look at the test set; step 6 uses it exactly once.])

// ─────────────────────────── 3. Methodology detail
#pagebreak()
#title("Methodology", sub: [Data split · models · pre-registered experiments])
#v(0.3em)
#grid(columns: (1fr, 1.05fr, 1.15fr), gutter: 16pt, rows: 13.6cm,
  card(inset: 16pt)[
    #text(weight: "bold", size: 18pt, fill: navy)[1 · Data and no leakage]
    #v(0.2em)
    #table(columns: (auto, 1fr), stroke: none, inset: (x: 0pt, y: 5pt), row-gutter: 2pt, column-gutter: 8pt,
      text(fill: teal, weight: "bold")[train / val], [Open Images: 1376 / 332 photos, random split, seed 42],
      text(fill: teal, weight: "bold")[dev], [50 new own photos (apple, pear, lemon), Dec 17],
      text(fill: orange, weight: "bold")[test], [205 own photos, Dec 14–15, frozen, *used once*],
    )
    #v(0.2em)
    #set text(size: 13pt)
    - The test set holds only my photos, so it cannot overlap with internet data.
    - Dev was shot *after* the test set was frozen; no shared files.
    - *v1 failed:* Fruits-360 (white background) → test F1 0.13. I changed the data source, not the test set.
  ],
  card(inset: 16pt)[
    #text(weight: "bold", size: 18pt, fill: navy)[2 · Models]
    #v(0.3em)
    #table(columns: (1fr, auto), stroke: none, inset: (x: 0pt, y: 6pt), align: (left, right),
      [*model*], [*trained params*],
      [SmallCNN, 4 conv blocks], text(fill: orange, weight: "bold")[98,823],
      [ResNet18 frozen + new head], text(fill: teal, weight: "bold")[3,591],
      [ResNet18 fine-tuned], text(fill: teal, weight: "bold")[11.18 M],
    )
    #v(0.2em)
    #set text(size: 13pt)
    - Cross-entropy, 10 epochs, batch 32.
    - Checkpoint = epoch with the best *validation* macro-F1.
    - Same data and preprocessing for all models, so only the starting weights differ.
  ],
  card(inset: 16pt)[
    #text(weight: "bold", size: 18pt, fill: navy)[3 · Pre-registered experiments]
    #v(0.2em)
    #text(size: 12.5pt, fill: muted)[Score = (val macro-F1 + dev recall) / 2; adopt a change only if ≥ 0.02 better. Prediction committed to git before every run.]
    #v(0.2em)
    #set text(size: 13pt)
    #table(columns: (auto, 1fr), stroke: (x, y) => if y > 0 { (top: 0.5pt + rgb("#dddddd")) }, inset: (x: 4pt, y: 5pt),
      text(weight: "bold", fill: navy)[E01], [optimizer & lr: SGD 1e-3 best on seed 0],
      text(weight: "bold", fill: navy)[E05], [LP-FT, head lr, cosine: none helped],
      text(weight: "bold", fill: navy)[E06], [augmentation: geometric +0.12 dev recall, colour ≈ none],
      text(weight: "bold", fill: navy)[Confirm], [3 seeds: strong aug wins (0.657 vs 0.629); *my prediction rejected*; "SGD > Adam" was *seed luck*],
      text(weight: "bold", fill: orange)[E09], [final model on the test set, *once*],
    )
  ],
)

// ─────────────────────────── 4. Experimental results
#pagebreak()
#title("Experimental results", sub: [Test set: 205 own photos, evaluated once])
#v(0.3em)
#grid(columns: (1.45fr, 1fr), gutter: 18pt, rows: 13.6cm,
  card(inset: 14pt)[
    #text(weight: "bold", size: 17pt, fill: navy)[Test macro-F1, models trained on Open Images]
    #v(0.1em)
    #image("chart_results.png", width: 100%)
    #text(size: 12pt, fill: muted)[Whiskers = ± 1 std over 3 seeds. Every number is recomputed from the saved prediction files.]
  ],
  [
    #let finding(color, head, body) = box(width: 100%, radius: 14pt, fill: white, inset: 13pt, stroke: (left: 5pt + color))[
      #text(weight: "bold", size: 15pt, head) \ #text(size: 13pt, body)]
    #finding(teal)[Pretrained ≫ from scratch][+0.31 macro-F1; even the frozen ResNet18 (3,591 trained params) beats the SmallCNN (98,823).]
    #v(0.35em)
    #finding(orange)[Domain gap][Val F1 ≈ 0.66, test 0.43: internet photos ≠ my kitchen.]
    #v(0.35em)
    #finding(navy)[Data mattered most, tuning didn't][Data source: 0.13 → 0.42. All tuning: 0.415 → 0.425, inside the seed noise.]
    #v(0.35em)
    #finding(muted)[Honest negatives][A 1-seed win was luck; my own prediction was rejected; v1 kept as a negative result.]
  ],
)

// ─────────────────────────── 5. Error analysis and system
#pagebreak()
#title("Failures & deployment", sub: [Error analysis · website · next steps])
#v(0.3em)
#grid(columns: (1fr, 1fr, 1fr), gutter: 16pt, rows: 13.6cm,
  card(inset: 14pt)[
    #text(weight: "bold", size: 17pt, fill: navy)[Several fruits = main failure]
    #image("chart_subsets.png", width: 100%)
    #set text(size: 12.5pt)
    *20 most confident errors:* another fruit really in the photo *11* · tiny / cut fruit *5* · unusual colour *2* · distractor *2* · clean single fruit *0*. Top-3 accuracy 0.82 vs top-1 0.45.
  ],
  card(inset: 14pt)[
    #text(weight: "bold", size: 17pt, fill: navy)[Why: shortcuts in the data]
    #v(0.2em)
    #grid(columns: (1fr, 1fr), gutter: 8pt, image("red_pear.jpg", height: 3.6cm), image("clem_lemon.jpg", height: 3.6cm))
    #set text(size: 12.5pt)
    - *Red pear → "apple" 0.89:* the model uses colour, not shape.
    - *Black grapes:* bunches 4/4 correct, 1–3 loose berries 0/9 when upright. Open Images "grape" = bunches on the vine (+ blueberries as label noise). Zooming in or tiling berries does not help (tested); Grad-CAM agrees.
    - *EXIF bug:* 177/205 photos fed sideways; no mean effect on dev.
  ],
  card(inset: 14pt)[
    #text(weight: "bold", size: 17pt, fill: navy)[Website (FastAPI, Docker)]
    #v(0.1em)
    #image("app_screenshot.png", width: 100%)
    #set text(size: 12.5pt)
    - Photo → EXIF rotate → *gate: is it a fruit?* (AUC 0.97 vs 0.79 for my model's confidence) → top-3, "not sure" below 0.8.
    - History in SQLite, photos only with consent → label → retrain.
    - *Next:* own photos in training · multi-label · hue jitter.
  ],
)
