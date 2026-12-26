<div align="center">

<img src="docs/images/icon.png" width="112" alt="">

# FID Lab

**How real do AI-generated images look, and can machines still tell?**

A local lab for scoring image generators, spotting AI-made pictures, and testing face recognition against synthetic faces.

![Python](https://img.shields.io/badge/Python-3-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![Swift](https://img.shields.io/badge/Mac_app-Swift-F05138?logo=swift&logoColor=white)

[What it does](#what-it-does) · [Results](#results) · [Quick start](#quick-start) · [How it works](#how-it-works) · [Limits](#limits)

<img src="docs/images/history.png" width="850" alt="FID Lab history page: summary tiles above a line chart of FID falling for two models between two runs">

</div>

## Why

Image generators have gone from blurry faces to pictures that pass for photos. FID Lab measures that change from three sides:

1. **Realism:** how close are generated images to real ones, statistically?
2. **Detection:** can a model still tell AI images from photos, even after social media compresses them?
3. **Security:** do AI-generated faces set off face recognition more often than real strangers do?

Scoring, detection and recognition all run on your own computer.

## What it does

| Part | What you can do with it |
| --- | --- |
| **New run** and **History** | Score sets of generated images against real ones and track each model across training checkpoints |
| **Compare images** | Put two images side by side: features, colour distributions and where the pair sits among real images |
| **Results** | Browse the published measurements: 33 image sets, edit and degradation tests, and the face-match test |
| **AI check** | Get the likelihood that an image or video is AI-generated, with the suspicious areas marked |
| **Recognize** | Name objects and faces live from a webcam, network camera or video, and teach it your own |
| **Mac app** | Use all of it in a native window, and press <kbd>⌃</kbd><kbd>⌥</kbd><kbd>F</kbd> anywhere to check what is on screen |

### Scores for every run

Each run gets a score table, a chart and a map of the images in feature space. Generated sets that overlap the grey "real" cloud match it better.

<img src="docs/images/run.png" width="850" alt="Run page: score table and bar chart for two models, with a scatter plot of image features below">

### The three metrics

Lower is better for all of them.

| Metric | In plain words | Good to know |
| --- | --- | --- |
| **FID** (Fréchet Inception Distance) | Compares the overall statistics of two image sets, as seen by an Inception network | The standard in papers, but it reads too high on small sets. Only compare runs with the same number of images |
| **KID** (Kernel Inception Distance) | Uses the same features without assuming a bell curve | More trustworthy below about 10,000 images |
| **CMMD** (CLIP Maximum Mean Discrepancy) | Compares sets using CLIP, a newer and broader vision model | Makes no bell-curve assumption and is only slightly affected by set size |

## Results

All numbers come from the files in [`data/`](data).

### 1. The scorer agrees with published numbers

FID on 50,000 generated faces per model, against the FFHQ face dataset:

| Model | FID Lab | Reproduced by dgm-eval | Reported by the authors |
| --- | ---: | ---: | ---: |
| StyleNAT | 2.39 | 2.11 | 2.05 |
| StyleGAN-XL | 2.44 | 2.26 | 2.19 |
| StyleGAN2-ADA | 4.35 | 5.30 | 4.30 |
| Latent Diffusion | 7.23 | 8.11 | 4.98 |

Across nine models, FID Lab's 10,000-image scores rank them almost exactly as dgm-eval's 50,000-image scores do (Spearman correlation 0.97).

### 2. The AI-image detector holds up under compression

Tested on 12,241 held-out images:

| Image quality | Balanced accuracy | Real photos wrongly flagged |
| --- | ---: | ---: |
| Original | 95.6% | 4.9% |
| Like a social media reel (720p, JPEG 70) | 95.7% | 5.4% |
| Heavily compressed | 94.7% | 3.5% |

When a generator was left out of training, the detector still caught 90% to 99% of its images. Those images came from the same datasets as the training data, so expect lower accuracy on real social media posts. The weakest case is latent-diffusion faces: 85% caught, falling to 66% under heavy compression.

### 3. AI faces mostly do not trigger more false matches

Each set was checked against a watchlist of 1,000 real people, using three open face recognition models.

<img src="docs/images/results.png" width="850" alt="Results page: bar chart of false-alarm rates for real and AI-generated face sets under four camera conditions">

AI faces set off **fewer** false alarms than real strangers in 112 of 120 comparisons (5 AI sets, 4 camera conditions, 3 models, 2 thresholds). All 8 exceptions came from one model, OpenCV SFace, with StyleGAN faces.

The watchlist and the real strangers both come from FFHQ. Real faces from other datasets also scored lower, so part of the gap comes from the dataset and not from the faces being AI-made.

## Quick start

```bash
git clone https://github.com/heloo-star/fid-lab.git
cd fid-lab
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install fastapi uvicorn python-multipart opencv-python onnxruntime huggingface_hub
```

**Score the sample images.** They are small synthetic pictures, made only for trying the tool:

```bash
.venv/bin/python fid_tester.py \
  --real sample_data/real \
  --fake sample_data/ckpt_050/ddpm sample_data/ckpt_050/stylegan \
  --kid-subset-size 100 --no-cmmd --no-bench --record --name "Checkpoint 50"
```

```
Generated set                   N       FID          KID x1e3      CMMD
------------------------------------------------------------------------------
stylegan                      300     97.94     50.81 ±  3.13         -
ddpm                          300    139.05     86.78 ±  4.59         -
```

**Open the web app**, then go to <http://127.0.0.1:8765>:

```bash
.venv/bin/python app.py
```

**Use your own images** by pointing `--real` and `--fake` at any folders. Drop `--no-cmmd` to add CMMD, which downloads a large CLIP model the first time.

<details>
<summary><b>Optional setup</b></summary>

<br>

- **Face benchmarks:** `.venv/bin/python benchmarks.py setup` prepares FFHQ and CelebA-HQ. It downloads about 10 GB and takes roughly 1 to 2 hours.
- **AI check:** the trained detector is not included. Collect the source images listed in [`sources.json`](data/aidetect_data/sources.json), then run `tools/aidetect_data.py` and `tools/train_aidetect.py`.
- **Recognize:** the standard object detector downloads itself. Face recognition needs the YuNet and SFace files from the OpenCV model zoo in `data/face_models/`.
- **Mac app:** `macapp/build.sh` builds it and installs it to `~/Applications`. It needs Apple's Command Line Tools. The app looks for the project beside itself or in a folder called `fid-tester` on a connected drive; edit `driveSubpaths` in `macapp/main.swift` to change that.
- **Camera RAW and iPhone photos:** `pip install rawpy pillow-heif`

</details>

## How it works

```mermaid
flowchart LR
  A[Real images] --> F[Inception and CLIP features]
  B[Generated images] --> F
  F --> M[FID, KID, CMMD]
  M --> H[(Local history)]
  H --> W[Web app and Mac app]
  I[Any image or video frame] --> C[CLIP features] --> D[AI detector] --> W
  V[Camera or video] --> R[Object and face models] --> W
```

- **Scoring** turns each image into a list of features and compares the two sets. It uses the same Inception weights as the original FID, so scores can be compared with papers.
- **AI check** is a small classifier on top of CLIP. Its training images were shrunk, blurred and re-compressed the way social apps do it. Frequency and noise measurements are shown as extra evidence but do not affect the score.
- **Recognize** combines a standard object detector with one trained on 36 everyday items such as phones, bottles and glasses. Each object type uses whichever detector scored better on held-out images.

<details>
<summary><b>Project layout</b></summary>

<br>

| Path | Contents |
| --- | --- |
| `fid_tester.py` | Metrics and the command-line scorer |
| `benchmarks.py` | FFHQ and CelebA-HQ benchmarks |
| `app.py`, `static/` | Web server and interface |
| `store.py` | Local run history (SQLite) |
| `aidetect.py` | AI-image detector |
| `vision.py` | Object and face recognition |
| `macapp/` | Mac app and screen overlay, in Swift |
| `tools/` | Dataset, training and evaluation scripts |
| `sample_data/` | Synthetic images for trying the scorer |
| `data/` | Published results and source lists |
| `test_fid.py`, `test_regression.py` | Tests |

Run the metric tests with `.venv/bin/python test_fid.py`. `test_regression.py` needs `pytest` and skips tests whose data is missing.

</details>

## Limits

- **An AI check is a likelihood, never proof.** Filters, repeated screenshots and newer generators all lower its accuracy.
- **FID is not human judgement.** Across the nine models above, none of the metrics had a statistically significant link with how often people were fooled.
- **Everyday-object detection is uneven.** It works well for laptops and tablets, and poorly for small things such as keys and wallets.
- **About 43 GB is not included:** datasets, face photos, cached features and model weights. They are too large, and several sources do not clearly allow sharing. The `sources.json` files in [`data/`](data) list where the data came from.

## Built on

[pytorch-fid](https://github.com/mseitzer/pytorch-fid), [clean-fid](https://github.com/GaParmar/clean-fid), [CMMD](https://github.com/google-research/google-research/tree/master/cmmd), [dgm-eval](https://github.com/layer6ai-labs/dgm-eval), [CLIP](https://github.com/openai/CLIP), [torchvision](https://github.com/pytorch/vision), [InsightFace](https://github.com/deepinsight/insightface) and the [OpenCV model zoo](https://github.com/opencv/opencv_zoo). The detector follows the approach of Ojha et al., CVPR 2023.
