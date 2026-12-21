
**Status:** Updated  
**Date:** July 5, 2026

---

The preprocessing pipeline has been updated to create a standardized dataset before generating the different data representations (tabular, image-based, and future NLP-based representations).

Since this project has undergone several modifications over time, this document serves as a checkpoint describing the current preprocessing configuration and the metadata used throughout the remaining notebooks.

---

# Step 0 – Channel and Frequency Analysis

**Notebook**

```
Step_0_channel_and_frequency_analysis.ipynb
```

This notebook performs the initial preprocessing of the original EEG dataset.

Its objectives are:

- Extract patient metadata.
- Filter patients according to the selected age interval.
- Analyze the available EEG channel configurations.
- Estimate recording duration and sampling frequency.
- Analyze recording lengths.
- Generate metadata files describing the filtered dataset.

Several intermediate metadata files are generated during this process. However, the final metadata used by the remaining notebooks is:

```
FINAL_FILTERED_CONFIGURATION.csv
```

### Metadata structure

| Column | Description |
|---------|-------------|
| **Patient** | Patient identifier (CSV filename). |
| **Age** | Chronological age of the patient (years). |
| **NumberOfChannels** | Number of EEG channels available in the recording. |
| **ChannelPattern** | Identifier describing the EEG channel configuration. Different patterns originate from recordings acquired with different hospital EEG systems. |
| **Samples** | Number of recorded samples (rows) contained in the EEG recording. |

---

# Step 1 – Exploratory Data Analysis

**Notebook**

```
Step_1_EDA_filtered_configuration.ipynb
```

This notebook analyzes the metadata generated in Step 0.

The analyses include:

- Age distribution.
- Recording length distribution.
- Channel configuration distribution.
- Relationship between age, recording length, and number of channels.
- Estimation of the sampling frequency under different recording duration assumptions.
- Selection of the final preprocessing configuration.

The exploratory analysis showed no significant relationship between:

- Age and recording length.
- Age and number of channels.
- Recording length and number of channels.

Since the original dataset does not report either the recording duration or the sampling frequency, several recording duration assumptions (18–25 minutes) were evaluated.

Assuming a **20-minute recording** produced estimated sampling frequencies concentrated around the **250–256 Hz** range. Consequently, a sampling frequency of **256 Hz** was adopted for all subsequent preprocessing stages to provide a consistent and reproducible pipeline.

---

# Final Dataset Configuration

The following configuration is used by every subsequent preprocessing notebook.

## Age interval

```
20–50 years
```

Reason:

- Avoid developmental brain maturation observed in children and adolescents.
- Reduce the influence of accelerated aging processes typically observed in older adults.

---

## Channel configuration

```
27 common EEG channels
```

Only channels shared across every recording were retained to obtain a homogeneous dataset.

---

## Recording length filtering

The recording-length interval was selected using the elbow method.

| Parameter | Value |
|-----------|------:|
| Minimum samples | 281,000 |
| Maximum samples | 369,750 |
| Patients retained | 625 |
| Coefficient of Variation (CV) | 0.068761 |

---

## Sampling frequency

```
250 Hz
```

This value was estimated through the exploratory analysis and selected as the standard sampling frequency for every preprocessing pipeline.

---

# Final Filtered Dataset

The final dataset contains:

- **625 patients**
- **Age range:** 20–50 years
- **27 common EEG channels**
- Homogeneous recording lengths
- Standardized sampling frequency of **250 Hz**

This dataset serves as the input for all subsequent preprocessing pipelines and model training experiments.

---

# Notes

This document should be updated whenever:

- The filtering criteria change.
- A different age interval is selected.
- The common channel set is modified.
- Recording length thresholds are updated.
- A new sampling frequency is adopted.
- The preprocessing pipeline is significantly modified.

Keeping this document synchronized with the notebooks helps maintain reproducibility and prevents inconsistencies between different stages of the project.