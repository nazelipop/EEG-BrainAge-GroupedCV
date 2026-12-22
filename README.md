# EEG brain-age prediction with subject-grouped cross-validation

This repository contains the code, fold assignment, predictions and analyses of the manuscript
*"Predicting chronological age from clinical resting-state EEG in adults aged 20–50 years:
a leakage-free, baseline-referenced comparison of fifteen pipelines"*.
It builds on the authors' earlier project
[alessamelo/EEG-BrainAge-MLP-RF-Prediction](https://github.com/alessamelo/EEG-BrainAge-MLP-RF-Prediction)
(commit `7580f23`) and corrects the cross-validation of the image and sequence models.
The original README is kept as [`README_original.md`](README_original.md).

## What was wrong and what changed

The `Step_2_Cross_Validation` notebooks of the image (Mel, STFT) and sequence branches
extracted the subject identifier into a column `subject` but passed the recording
identifier (`subject_id`) to `GroupKFold`. The recordings of the 35 subjects with more
than one recording (75 of 625 recordings) were therefore split across folds
(subject-level leakage). The tabular branch was grouped correctly.

Changes, all in this repository:

1. **Folds.** `tools/apply_subject_grouped_folds.py` copies the subject-grouped fold of the
   tabular branch onto `preprocessing/{images/mel,images/stft,nlp}/final_filtered_by_age_metadata.csv`
   (the old value is kept in `fold_recording_level_old`). All 15 configurations now share
   one subject-grouped partition. The Step 2 notebooks were corrected to group by `subject`.
2. **Inputs.** STFT images and sequence files (not stored in git) were regenerated from the
   Kaggle dataset with the original Step 1 notebooks (`preprocessing/*/step1_run.py`, paths only).
   Regenerated Mel images are pixel-identical to the stored ones; the segment counts of all
   625 sequences match the stored metadata.
3. **Training.** Each model notebook was converted to a script (`tools/nb_to_run.py`) with
   unchanged architectures, settings, epochs and seeds (0–9). Only paths changed; TensorFlow
   imports used only to set a seed were removed, and one single cross-validation call before
   the 10-run loop was skipped. Scripts and results are in `runs_grouped/`.
4. **Analysis.** `tools/manuscript_analysis.py`, `tools/make_manuscript_tables.py` and
   `tools/make_manuscript_figures.py` compute every number, table and figure of the manuscript.

The original record-grouped results in `models/` are left untouched and are used only to
measure the effect of the leakage.

## Results

`runs_grouped/before_after_grouped_cv.csv` and `runs_grouped/analysis/` (metrics, subject-level
tests, leakage effect and all out-of-fold predictions in long format).

## Data

The EEG data are **not** included. They come from the Kaggle dataset *EEG for Age Prediction*,
a derivative of the TUH Abnormal EEG Corpus
(https://www.kaggle.com/datasets/ayurgo/data-eeg-age-v1, declared on Kaggle as CC0: Public Domain).
The underlying recordings are also subject to the terms of use of the TUH EEG Corpus
(https://isip.piconepress.com/projects/nedc/html/tuh_eeg). The Mel spectrogram images in
`preprocessing/images/mel/representation/images` are inherited from the original repository. Expected layout:
`<data>/data_eeg_age_v1/data2kaggle/{train,eval}/*.csv` (set the path in `tools/step1_to_run.py`).

## How to run

```bash
pip install -r requirements.txt            # PyTorch with CUDA: see the comment in the file
python tools/apply_subject_grouped_folds.py   # already applied in this repository
# regenerate inputs (CPU; about 20 min for STFT, about 3 h for sequences)
python tools/step1_to_run.py preprocessing/images/stft/Step_1_STFT.ipynb preprocessing/images/stft/step1_run.py
python tools/step1_to_run.py preprocessing/nlp/Step_1_NLP.ipynb preprocessing/nlp/step1_run.py
(cd preprocessing/images/stft && python step1_run.py)
(cd preprocessing/nlp && python step1_run.py)
# train (GPU; about 26 h in total on an RTX 5060 Laptop); one folder per configuration
(cd runs_grouped/mel/manual_cnn && python run.py)     # ... and so on for each folder
# analysis, tables and figures
python tools/compare_before_after.py
python tools/manuscript_analysis.py
python tools/make_manuscript_tables.py <tables folder>
python tools/make_manuscript_figures.py <figures folder>
```

`runs_grouped/run_mel_all.cmd` and `runs_grouped/run_stft_nlp_after.ps1` are the Windows
batch files used for the actual runs. Set `N_RUNS` and `EPOCHS` as environment variables for a
short pilot.

## License

LICENSE_TO_BE_CHOSEN_BY_THE_AUTHORS
