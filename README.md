# ForenSight

**An Explainable Multimodal Deepfake and Synthetic Media Detection System**
Final Year Project, Kulliyyah of Information and Communication Technology, IIUM.
Team: Farhan Aiman bin Ahmad Nadzri and Muhammad Hazim bin Rosnizam. Supervisor: Ts. Dr. Hafizah binti Mansor.

ForenSight checks whether a recorded video or voice message has been manipulated or made by AI. Three detection modules each score the file, a fusion step combines their scores into one verdict, and the report explains which parts look suspicious. It is meant as a first check for non-experts, not as legal evidence.

## How it works

| Part | Model | Trained or fitted on | Notes |
|---|---|---|---|
| Video | EfficientNet-B4 on face crops, 32 frames per video (`runs/video_effnet_b4_v2`) | FaceForensics++ c23, all four methods | MediaPipe face detection |
| Audio | AASIST, official pretrained weights | ASVspoof 2019 LA (by the AASIST authors) | 4 s windows at 16 kHz; a small MelCNN is kept as a baseline |
| Lip-sync | Pretrained SyncNet + an anomaly model of normal lip-sync | Real clips only (1,000 LAV-DF train clips) | After Feng et al. (CVPR 2023); can be re-fitted on a few hundred real clips from a new setting |
| Fusion | Logistic regression on the module scores (late fusion) | LAV-DF dev subset, 1,200 clips | Chosen on dev: **audio + lip-sync**; handles a missing input (e.g. no sound) |

## Results so far

AUC is the main metric (EER for audio). Every number comes from a test set that played no part in training or in choosing settings, unless stated. Full details, including every attempt that did not help, are in [`docs/experiments.md`](docs/experiments.md).

| Test | What is tested | AUC | EER |
|---|---|---|---|
| FaceForensics++ c23 test (700 videos) | Video module, in-domain | 0.988 | 4.3% |
| Celeb-DF v2 test (517 videos) | Video module, unseen dataset | 0.746 | 32.6% |
| ASVspoof 2019 LA eval (71,237 clips) | Audio module, in-domain | 0.999 | 0.82% |
| ASVspoof 2021 DF eval, part 00 (133,464 clips) | Audio module, unseen attacks and codecs | 0.916 | 17.0% |
| LAV-DF test subset (2,000 clips) | Chosen system (audio + lip-sync) | 0.761 | 30.0% |
| DeepSpeak v2 test subset (840 clips) | Chosen system, unseen dataset, nothing refitted | 0.535 | 48.8% |
| DeepSpeak v2 test subset (840 clips) | Chosen system, lip-sync "normal" and thresholds re-set on 300 real clips of other people | 0.733 | |

What these show:

- The modules work well on data like their training data, and lose accuracy on newer kinds of fakes.
- A fusion and thresholds fitted on one dataset (LAV-DF) did not transfer to DeepSpeak. Re-learning what *real* footage looks like from 300 genuine clips, with no fakes or labels, recovered most of the loss.
- The published Self-Blended Images (SBI) face model beat ours on Celeb-DF (0.900) but not on DeepSpeak (0.631 vs 0.719), so the video module above is kept. SBI is better on face swaps; ours is better on lip-sync fakes.
- Precision, recall, F1 and confusion matrices for every module are produced by notebook section 9a. Because most test clips are fake, F1 and accuracy are reported but not used to compare models.

## Datasets

FaceForensics++ c23, Celeb-DF v2, ASVspoof 2019 LA, ASVspoof 2021 DF, LAV-DF and DeepSpeak v2, each used under its owner's licence for non-commercial research. Each dataset's official split is kept, so no person appears in both training and test data. Data stay in the team's private Google Drive and are never committed here. Access steps: [`docs/datasets.md`](docs/datasets.md).

## Running it

Everything that needs a GPU or the datasets runs from [`notebooks/colab_quickstart.ipynb`](notebooks/colab_quickstart.ipynb) in Google Colab. Open it from GitHub each time (so you get the latest cells), run the two Setup cells, then only the section you need.

| Section | What it does | Runtime |
|---|---|---|
| 1 | Setup: mount Drive, install the package and tools | CPU or T4 |
| 2 | Audio: AASIST check on ASVspoof 2019 LA, MelCNN training, ASVspoof 2021 DF test | T4 |
| 3 | Video: face crops from FaceForensics++, EfficientNet-B4 training and test | T4 |
| 4 | Analyse your own video or audio file and get a verdict | T4 |
| 5 | LAV-DF: download and build the balanced subset | CPU |
| 6 | Score LAV-DF with all three modules, fit the lip-sync model and fusion, report on test | T4 |
| 7 | DeepSpeak v2: build the test subset, score it, re-set "normal" on real clips (7e to 7g) | CPU and T4 |
| 8 | Celeb-DF baseline, SBI comparison, SBI re-test on DeepSpeak and FF++ | T4 |
| 9 | Precision, recall, F1 and confusion matrices from the existing scores | CPU |
| 10 | Explanation page: the normal range in real clips, and whether fakes fall outside it | CPU |

Local development and tests (CPU, no datasets needed):

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
ruff check src tests
```

Analyse a file from the command line (needs the `dl` extras and the trained video checkpoint):

```bash
pip install -e ".[dl]"
python -m forensight.inference path/to/video.mp4 --video-checkpoint runs/video_effnet_b4_v2/best.pt
```

## Repository layout

```
configs/            YAML configs for training and evaluation
src/forensight/
  data/             datasets and preprocessing (FF++, ASVspoof, LAV-DF, DeepSpeak, frames, faces, audio)
  models/           video (EfficientNet-B4), audio (AASIST, MelCNN), lip-sync (SyncNet)
  training/         training entry points
  evaluation/       metrics and every evaluation used in the report
  fusion/           late fusion and the lip-sync anomaly model
  inference.py      analyse one file end to end
notebooks/          Colab notebook (all GPU work)
scripts/            setup helpers for third-party code and weights
docs/               datasets, experiment log, team workflow
tests/              pytest suite (runs on CPU)
```

## Status

FYP1:

- [x] Data pipelines for all six datasets
- [x] Video, audio and lip-sync modules; late fusion
- [x] Analyse function (file in, verdict out)
- [x] Tests on unseen data: Celeb-DF, ASVspoof 2021 DF, DeepSpeak v2
- [x] Adapting the system to a new setting with real clips only
- [x] Web prototype demonstrated at the FYP1 presentation (its code is not in this repository yet)

FYP2:

- [ ] Grad-CAM face heatmaps and a per-second suspicion timeline
- [ ] Lip-sync and fusion connected to the web app; PDF report
- [ ] Combining the two face models (SBI for face swaps, ours for lip sync), fitted on non-test data
- [ ] More than 32 frames per video
- [ ] Usability study with at least 12 participants (System Usability Scale)

## Team

| Area | Lead |
|---|---|
| Dataset access and preparation, evaluation runs, report | Hazim |
| Model training and experiments to improve accuracy | Farhan |
| Fusion, web app, user studies | Both |

Branching and review rules: [`docs/workflow.md`](docs/workflow.md).
