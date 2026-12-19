# Ektara

One small ECG model, trained from scratch, that keeps working when most leads are missing.

An *ektara* is an Indian instrument that makes music with a single string. This model can read a
heartbeat from a single lead.

**Research only. Not a medical device, and not for diagnosis.**

Trained models: [huggingface.co/theakhileshnanda/ektara-ecg](https://huggingface.co/theakhileshnanda/ektara-ecg)

![Macro AUC against the number of leads](reports/lead_curve.png)

Hospitals record 12 ECG leads; a watch records one. Ektara is a single model for both. These are
its final scores on PTB-XL's test fold, which was opened only after every choice was frozen:

<!-- begin:main -->
| Leads | One Ektara (95% range) | Separate Ektaras | Separate baselines | Never saw missing leads |
| --- | ---: | ---: | ---: | ---: |
| 12 | 0.935 (0.927 to 0.941) | 0.935 | 0.935 | 0.935 |
| 6 | 0.901 (0.893 to 0.909) | 0.903 | 0.900 | 0.741 |
| 4 | 0.923 (0.915 to 0.929) | 0.922 | 0.921 | 0.721 |
| 3 | 0.922 (0.914 to 0.929) | 0.923 | 0.921 | 0.691 |
| 2 | 0.901 (0.892 to 0.908) | 0.902 | 0.900 | 0.590 |
| 1 | 0.836 (0.824 to 0.846) | 0.844 | 0.840 | 0.560 |
<!-- end:main -->

Scores are macro AUC over five labels, averaged over three trainings. 0.5 is guessing and 1.0 is
perfect. The published 12-lead score for a comparable network is 0.930
([Strodthoff et al.](https://arxiv.org/abs/2004.13701)). "Separate" models were each trained for
one lead set.

- **With 2 to 12 leads, one model does about as well as a separate model for each lead set.** The gaps
  are 0.002 or less, within the range of chance.
- **With one lead there is a small, clear cost:** 0.008 below the separate model (95% range 0.004 to
  0.012).
- **With all 71 PTB-XL labels and 12 leads, the flexibility also has a cost.** The single model scores
  0.925, against 0.931 for the same design trained on 12 leads only. The published score for a
  comparable network is 0.919.

## Size and speed

<!-- begin:size -->
| Model | Parameters | ONNX file | CPU time per ECG |
| --- | ---: | ---: | ---: |
| Ektara | 200,525 | 0.8 MB | 3.6 ms |
| Baseline | 440,837 | 1.8 MB | 7.9 ms |
<!-- end:size -->

Typical (median) time for one ten-second ECG in ONNX Runtime, on one laptop CPU thread.

## Other hospitals

A version with all 71 PTB-XL labels was scored once on 20,539 ECGs from two other hospital groups,
with no retraining. Macro AUC over seven shared labels:

<!-- begin:external -->
| Model | PTB-XL fold 9 | Georgia | Chapman |
| --- | ---: | ---: | ---: |
| Ektara, 12 leads | 0.978 | 0.950 | 0.965 |
| Ektara, 2 leads | 0.977 | 0.947 | 0.964 |
| Ektara, 1 lead | 0.972 | 0.940 | 0.952 |
| Baseline, 12 leads | 0.973 | 0.942 | 0.947 |
<!-- end:external -->

The ranking holds up, but the confidence does not: calibration error rose from 0.009 at home to
about 0.11, mostly because those hospitals use the normal and slow rhythm labels differently.

## What worked and what didn't

- **Hiding leads during training does nearly all the work.** Without it, the average score over the
  six lead sets falls from 0.90 to 0.70 (fold 9).
- **Practising on the lead sets we care about** adds about 0.006 over purely random ones.
- **Telling the model which leads are missing made no clear difference** on the original ECGs.
  Neither did extra noise in training.
- **Six limb leads are no better than two.** The other four are calculated from leads I and II.
- **Subtle findings are often missed.** On fold 9 it flagged 98 to 100% of complete bundle branch
  blocks, but only 26% of enlarged left atriums.

## Run it

You need [uv](https://docs.astral.sh/uv/) and Python 3.12. An NVIDIA GPU is needed only for
practical training times.

```
uv sync --group demo
uv run hf download theakhileshnanda/ektara-ecg --include "ektara-*/*" --local-dir release
uv run python demo/app.py
```

The second line downloads the trained models (about 3 MB). To train them yourself instead, download
[PTB-XL 1.0.3](https://physionet.org/content/ptb-xl/1.0.3/) to `data/raw/ptb-xl-1.0.3.zip`, then:

```
uv run python scripts/reproduce.py
uv run python -m ektara.export runs/<run> --release release/ektara-5
```

`reproduce.py` checks the download, prepares the data, trains three models, calibrates and exports.

Score your own ECG files, and measure accuracy if you have the true labels:

```
uv run python scripts/try_ecg.py my_ecg.csv --rate 500
uv run python scripts/try_ecg.py my_folder --rate 500 --labels labels.csv
```

A CSV needs lead names as its header and at least ten seconds of signal; WFDB `.hea` files also work.
`scripts/make_practice.py` writes 200 test ECGs to try. **The model always gives an answer, even for a
flat line,** so the tool warns about inputs that do not look like an ECG. It cannot catch them all.

Use the model from Python:

```python
import numpy as np
import onnxruntime as ort

session = ort.InferenceSession("release/ektara-5/model.onnx")
ecg = np.zeros((1, 12, 1000), dtype=np.float32)  # millivolts, 10 seconds at 100 Hz
present = np.zeros((1, 12), dtype=np.float32)
present[0, 0] = 1  # only lead I was recorded
scores = session.run(None, {"ecg_mv": ecg, "lead_present": present})[0]
```

Leads go in the order I, II, III, aVR, aVL, aVF, V1 to V6. Labels, cut-offs and settings are in
`config.json`.

## How the numbers were made

- PTB-XL's own patient-level folds: 1 to 8 train, 9 for every choice, 10 for final scores.
- Three trainings per model. Ranges are 95% bootstrap intervals that resample whole patients.
- Every table here is written by `scripts/make_reports.py` from saved results.
- `uv run pytest` includes a check that no patient appears in two folds.

This is a careful, repeatable study, not new research: fewer-lead ECG was the theme of the
[PhysioNet/CinC Challenge 2021](https://moody-challenge.physionet.org/2021/). See
[model_card.md](model_card.md) for intended use, limits and full results.

## Credits

Code: MIT. Data, both CC BY 4.0:

- PTB-XL: Wagner et al. (2022), *PTB-XL, a large publicly available electrocardiography dataset*,
  version 1.0.3, PhysioNet, [DOI 10.13026/kfzx-aw45](https://doi.org/10.13026/kfzx-aw45). Paper:
  Wagner et al. (2020), *Scientific Data*,
  [DOI 10.1038/s41597-020-0495-6](https://doi.org/10.1038/s41597-020-0495-6).
- Georgia and Chapman-Shaoxing ECGs:
  [PhysioNet/CinC Challenge 2021, version 1.0.3](https://physionet.org/content/challenge-2021/1.0.3/).
- PhysioNet: Goldberger et al. (2000), *Circulation* 101(23), e215 to e220.
