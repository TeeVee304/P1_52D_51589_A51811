# LEGO Brick Detection and Counting

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?logo=opencv&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white)

A computer-vision pipeline that detects, counts and classifies rectangular LEGO bricks (`2x2`, `2x4`, `2x6` and `2x8`) in top-down photographs of a table. 

The capture setup must be consistent throughout all images: bricks lie on a homogeneous, light-coloured table, photographed by a tripod-mounted camera whose sensor plane is parallel to the table.

> Academic project — Image Processing and Vision (*Processamento de Imagem e Visão*), BSc in Computer Science and Multimedia Engineering (LEIM), ISEL. 

---

## Process

The pipeline is four independent layers, orchestrated by `Pipeline.run()`. Each layer has a single function and pushes the processed data to the next.

### 1. Segmentation — `img_prc/masking.py`

The background is calculated per image.

- Two passes of a 31-pixel median blur flatten texture and specular highlights while keeping brick edges.
- The image is downsampled to $100×100$ and each colour channel quantized into steps of $16$. The most frequent quantized colour is taken as the background.
- A binary mask is built with `inRange` over that colour widened by $−110$ / $+60$ per channel, covering the lighter and darker shades the table takes under uneven lighting, then inverted so the bricks are foreground.
- An elliptical erosion ($75×75$) followed by a dilation ($65×65$) breaks the bridges between bricks that touch each other, then restores most of their area.

### 2. Detection — `dac/detection.py`

External contours are extracted from the mask and each one is reduced to a `minAreaRect`. Width and height are normalized so the longer side is always the height, with the angle corrected accordingly, which makes the later aspect-ratio test rotation-invariant.

A brick whose bounding box comes within 5 pixels of any image edge is flagged '**partial**'.

### 3. Classification — `dac/classification.py`

A brick must first pass a rectangularity test: contour area over bounding-box area $≥ 0.70$. Anything less is assumed to be shadow, a cluster or a non-rectangular piece, and is labelled 'undefined'.

Complete bricks are then classified by aspect ratio, with roughly $±15\%$ tolerance:

| Type | Ideal ratio | Accepted band |
| :-: | :-: | :-: |
| `2x2` | $1.0$ | $0.85$ – $1.15$ |
| `2x4` | $2.0$ | $1.70$ – $2.40$ |
| `2x6` | $3.0$ | $2.55$ – $3.39$ |
| `2x8` | $4.0$ | $3.40$ – $4.60$ |

Because the ratio is dimensionless, a brick nearer the camera classifies the same as one further away — no calibration needed.

**Partial bricks** go through a different classification process. Their measured ratio is wrong by construction, so the classifier scores each candidate type with a confidence heuristic. The deviation from the ideal ratio, penalized $1.5×$ when the measured ratio *overshoots* (a brick cut lengthwise looks shorter, rarely longer), then divided by how completely the contour fills its bounding box. The best-scoring type is accepted only above $0.8$ confidence; otherwise the brick is reported as undefined rather than guessed.

### 4. Visualization — `visual/visualization.py`

Contours are drawn colour-coded by type, annotated with the type, the measured aspect ratio and the confidence. The `toolkit/` module provides connected-component labelling and a pseudo-colour map for inspecting intermediate masks.

## Repository structure

```
.
├── docs/
│   └── P1_52D_51589_A51811.pdf     # project report (PT)
├── src/
│   ├── teste.ipynb                 # entry point: runs the pipeline over every sample image
│   ├── lib/
│   │   ├── pipeline.py             # orchestrates the four layers
│   │   ├── piece.py                # dataclasses
│   │   ├── img_prc/masking.py      # layer 1 — background segmentation + morphology
│   │   ├── dac/detection.py        # layer 2 — contours, min-area rects, partial detection
│   │   ├── dac/classification.py   # layer 3 — aspect-ratio classification + confidence
│   │   └── visual/visualization.py # layer 4 — annotated output
│   └── resources/                  # 14 sample photographs
├── requirements.txt
└── README.md
```

`LegoPiece` carries geometry and area, and exposes `aspect_ratio` and `rectangularity` as derived properties, so the classifier never re-measures anything the detector already established.

## Results

The pipeline was run over the 14 sample photographs and its output compared against a manual ground truth. Full analysis in [`docs/P1_52D_51589_A51811.pdf`](docs/P1_52D_51589_A51811.pdf) (section 3).

| True class | Correctly classified | Misclassified | Not detected |
| :-- | :-: | :-- | :-- |
| `2x2` | $14$ / $15$ | — | $1$, overlapping a `2x8` |
| `2x4` | $20$ / $21$ | $1$ as `2x8` | — |
| `2x6` | $5$ / $6$ | $1$ as `2x8` | — |
| `2x8` | $7$ / $7$ | — | — |
| Non-rectangular | $6$ / $9$ | $1$ as `2x2` | $2$, erased by morphology |

**Overall accuracy: $88.1\%$**. 

The `2x8` class was classified without error; `2x2` and `2x4` reached $93.3\%$ and $95.2\%$ of their respective true classes.

Two failure modes account for nearly every error:

1. **Aspect-ratio tolerance.** One `2x4` and one `2x6` were read as `2x8`. The $±15\%$ bands are not wide enough when uneven lighting or a slightly deformed contour distorts the measured ratio. Because the bands are adjacent, a distorted ratio lands in a neighbouring class rather than falling through to undefined.
2. **Over-aggressive separation.** The erosion that splits touching bricks removed two non-rectangular pieces entirely. The kernel that makes contact separable is, at this scale, large enough to destroy small or thin components.

Better results would come from calibrating the morphological parameters per image scale, and from working in a different colour space so the segmentation no longer depends on a static background colour.

## Authors

Group project for Image Processing and Vision (T52D), ISEL — DEI, 2025/26. Supervised by Prof. João Costa and Prof. Pedro Mendes Jorge.

- Ricardo Faria (51589)
- Bruno Pereira (51811)
