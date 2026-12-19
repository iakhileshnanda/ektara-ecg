---
license: cc-by-4.0
library_name: onnx
tags: [ecg, time-series, calibration, medical-research]
---

# LeadLite model card

A compact 1D convolutional network that scores ten-second ECGs with any set of the 12 standard
leads. Trained from scratch on PTB-XL.

Code, tests and full method: [github.com/iakhileshnanda/leadlite](https://github.com/iakhileshnanda/leadlite)

**Research only. Not a medical device. Do not use it for diagnosis, triage or treatment.**

## Files

| File | What it is |
| --- | --- |
| `model.onnx` | The whole pipeline: raw millivolts in, calibrated probabilities out |
| `model.safetensors` | The weights, for PyTorch |
| `config.json` | Labels, lead order, input scaling, calibration and cut-offs |

Inputs: `ecg_mv`, shape (batch, 12, 1000), ten seconds at 100 Hz in millivolts; and `lead_present`,
shape (batch, 12), 1 for a recorded lead and 0 for a missing one. Values in missing leads are
ignored. At least one lead must be present.

There are two versions: `leadlite-5` (five diagnostic groups) and `leadlite-71` (all 71 PTB-XL
statements). The files are the seed 0 training, fixed in advance. Scores below average three
trainings.

## Intended use

- Learning, research and benchmarking on ECG classification with missing leads.
- Not intended: any use with patients, medical decisions, children, ambulatory monitoring, or
  recordings from watches. Lead I here comes from a hospital machine and only stands in for a watch.

## Training data

PTB-XL 1.0.3: 21,799 ECGs from 18,869 patients, recorded in Germany from 1989 to 1996. Folds 1 to 8
train, fold 9 sets every choice, and fold 10 gives the final scores. No patient is in two folds.

## Results on the test fold

Fold 10 was opened for LeadLite once, after the design, calibration and cut-offs were frozen. It holds
2,158 ECGs with a label in the five groups and 2,198 for the 71 statements. The earlier 12-lead
baseline was scored on it once before, to check the training setup against published results.

**Five diagnostic groups**

<!-- begin:metrics -->
| Leads | Macro AUC (95% range) | Average precision | F1 | Calibration error | Brier score |
| --- | ---: | ---: | ---: | ---: | ---: |
| 12 | 0.935 (0.927 to 0.941) | 0.837 | 0.756 | 0.020 | 0.078 |
| 6 | 0.901 (0.893 to 0.909) | 0.768 | 0.698 | 0.020 | 0.095 |
| 4 | 0.923 (0.915 to 0.929) | 0.807 | 0.729 | 0.021 | 0.084 |
| 3 | 0.922 (0.914 to 0.929) | 0.805 | 0.726 | 0.020 | 0.084 |
| 2 | 0.901 (0.892 to 0.908) | 0.766 | 0.700 | 0.022 | 0.095 |
| 1 | 0.836 (0.824 to 0.846) | 0.655 | 0.609 | 0.023 | 0.120 |
<!-- end:metrics -->

**AUC by label**

<!-- begin:labels -->
| Label | 12 leads | 6 leads | 4 leads | 3 leads | 2 leads | 1 lead |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Normal | 0.952 | 0.934 | 0.944 | 0.943 | 0.934 | 0.893 |
| Heart attack signs (MI) | 0.939 | 0.886 | 0.934 | 0.935 | 0.886 | 0.784 |
| ST/T change | 0.940 | 0.922 | 0.932 | 0.931 | 0.921 | 0.877 |
| Conduction problem | 0.933 | 0.901 | 0.926 | 0.926 | 0.901 | 0.821 |
| Enlarged muscle (hypertrophy) | 0.910 | 0.864 | 0.877 | 0.875 | 0.863 | 0.804 |
<!-- end:labels -->

**All 71 statements**

<!-- begin:all71 -->
| Leads | Macro AUC (95% range) | Average precision | F1 | Calibration error | Brier score |
| --- | ---: | ---: | ---: | ---: | ---: |
| 12 | 0.925 (0.915 to 0.935) | 0.366 | 0.353 | 0.006 | 0.016 |
| 6 | 0.903 (0.891 to 0.913) | 0.316 | 0.305 | 0.006 | 0.018 |
| 4 | 0.918 (0.907 to 0.928) | 0.351 | 0.330 | 0.006 | 0.016 |
| 3 | 0.917 (0.906 to 0.928) | 0.354 | 0.337 | 0.006 | 0.016 |
| 2 | 0.902 (0.889 to 0.913) | 0.312 | 0.303 | 0.006 | 0.018 |
| 1 | 0.864 (0.849 to 0.876) | 0.245 | 0.247 | 0.006 | 0.020 |
<!-- end:all71 -->

For scale, guessing gives an AUC of 0.5. Its average precision would be 0.259 for the five groups and
0.039 for the 71 statements, many of which are rare. Average precision, F1 and calibration error are
averages over labels.

F1 uses yes/no cut-offs tuned on fold 9 for each lead set. Other lead sets have no tuned cut-offs.

## Calibration

![Score against observed share for 12, 3 and 1 lead](reports/reliability.png)

One temperature, fitted on fold 9, is shared by all lead sets and is already inside the ONNX file.
The closer the line is to the diagonal, the more honest the score.

## Other hospitals

`leadlite-71` was scored once on 10,292 Georgia and 10,247 Chapman-Shaoxing ECGs, with nothing
retrained or retuned. Macro AUC over the seven labels in the mapping below:

<!-- begin:external -->
| Model | PTB-XL fold 9 | Georgia | Chapman |
| --- | ---: | ---: | ---: |
| LeadLite, 12 leads | 0.978 | 0.950 | 0.965 |
| LeadLite, 2 leads | 0.977 | 0.947 | 0.964 |
| LeadLite, 1 lead | 0.972 | 0.940 | 0.952 |
| Baseline, 12 leads | 0.973 | 0.942 | 0.947 |
<!-- end:external -->

Fold 9 was also used to make choices, so the home column is slightly flattering. **Scores do not
stay calibrated elsewhere:** calibration error was 0.009 at home, 0.106 in Georgia and 0.109 in
Chapman. Check the scores and cut-offs on local data before relying on them.

<!-- begin:mapping -->
| PTB-XL statement | Meaning | SNOMED CT codes |
| --- | --- | --- |
| SR | Normal sinus rhythm | 426783006 |
| AFIB | Atrial fibrillation | 164889003 |
| SBRAD | Sinus bradycardia | 426177001 |
| STACH | Sinus tachycardia | 427084000 |
| 1AVB | First-degree AV block | 270492004 |
| CLBBB | Left bundle branch block | 733534002, 164909002 |
| CRBBB | Right bundle branch block | 713427006, 59118001 |
<!-- end:mapping -->

## Known limits

- **One German source, recorded decades ago.** There are no Indian patients, for example, and
  results will differ between populations, machines and labelling habits.
- **Labels are not perfect.** In a review of 20 extreme mistakes on fold 9, about half looked like
  label problems. That was an informal reading by an AI assistant, not by a cardiologist.
- **Subtle findings are often missed:** on fold 9, 26% of enlarged left atriums were flagged, against
  98 to 100% of complete bundle branch blocks.
- **Older patients:** on fold 9, at least one label was wrong in 47% of ECGs at 70 and over, against
  22% under 50.
- **Some findings need the chest leads.** With lead I alone, the AUC for heart attack signs is 0.784,
  against 0.939 with all 12.
- **It cannot recognise a bad input.** A flat line and random noise both get “yes” for heart attack signs.
  Check the recording before scoring it.
- The saliency colours in the demo show what the model used, not whether it was medically right.

## Licence and credits

Weights and example ECGs: CC BY 4.0. Code: MIT. Trained on PTB-XL (Wagner et al., 2022,
[DOI 10.13026/kfzx-aw45](https://doi.org/10.13026/kfzx-aw45); paper
[DOI 10.1038/s41597-020-0495-6](https://doi.org/10.1038/s41597-020-0495-6)). Outside test:
[PhysioNet/CinC Challenge 2021](https://physionet.org/content/challenge-2021/1.0.3/). PhysioNet:
Goldberger et al. (2000), *Circulation* 101(23), e215 to e220.
