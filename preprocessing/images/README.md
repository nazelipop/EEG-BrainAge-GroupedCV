
**Status:** Updated  
**Date:** July 5, 2026

---


# Image Representations

The following image representations were considered for this project.

| Representation   | Cost     | Storage  | CNN Performance Potential |
| ---------------- | -------- | -------- | ------------------------- |
| PSD Heatmap      | Very Low | Very Low | Medium                    |
| STFT             | Low      | Medium   | High                      |
| Mel Spectrogram  | Low      | Medium   | Medium–High               |
| MFCC             | Low      | Low      | Medium                    |
| Wavelet          | High     | High     | Very High                 |
| Topographic Maps | Medium   | Medium   | High                      |

For this version of the project, the following representations will be implemented:

- STFT Spectrogram (generated)
- Mel Spectrogram (generated)
- Wavelet Scalogram

The remaining representations may be explored in future work.

---

# Data Storage Architecture

To ensure reproducibility and maintain a modular preprocessing pipeline, each image representation will have its own directory.

```
image/

├── stft/ 
│   ├── images/
│   └── metadata.csv
│
├── mel_spectrogram/
│   ├── images/
│   └── metadata.csv
│
└── wavelet/
    ├── images/
    └── metadata.csv
```

Each representation stores the generated images inside the `images/` directory. Images keep the same filename as the original EEG CSV file.

Example:

```
images/

00000021_s004_t000.png
00000022_s003_t000.png
...
```

Each representation also contains a `metadata.csv` file with the following structure:

| Column | Description |
|--------|-------------|
| `subject_id` | Subject identifier (same as the original CSV filename) |
| `age` | Chronological age of the subject |
| `image_path` | Relative path to the generated image |

Example:

```csv
subject_id,age,image_path
00000021_s004_t000,34,images/00000021_s004_t000.png
00000022_s003_t000,57,images/00000022_s003_t000.png
```

---

# Cross-Validation

Image generation is performed independently of the machine learning experiments.

After all images have been generated, the metadata file will be updated by adding a `fold` column using GroupKFold. The subject identifier will be used as the grouping variable to ensure that images from the same subject are never assigned to different folds, preventing data leakage during model evaluation