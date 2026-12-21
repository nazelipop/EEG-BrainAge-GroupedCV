# **Project Progress**

## **Permutation Evaluation**

For the experiments that use permutation analysis, the predicted age from **each trial** is stored individually.

After completing the trials:

1. The predicted ages from all trials are collected.
2. The predictions are averaged to obtain the **mean predicted age** for each subject.
3. The mean predicted age is compared with the subject's true chronological age.
4. The **Brain Age Gap (BAG)** is calculated from the mean prediction.
5. The BAG and other evaluation metrics are reported in the experiment summary.

This procedure is applied consistently across the evaluated models and representation types.

---

# **Preprocessing**

The dataset was filtered according to:

* Age range
* EEG channel names
* Examination length

These filtering criteria were applied to improve data quality and ensure greater consistency across the dataset before generating the different representations.

---

# **Tabular Representation**

The first stage of the project focused on comparing different preprocessing strategies before applying the selected pipeline to the machine learning models.

## **Preprocessing Comparison**

| Preprocessing   | Status | Tested With | Result       |
| --------------- | ------ | ----------- | ------------ |
| Preprocessing 1 | 🟢     | MLP         | Discarded    |
| Preprocessing 2 | 🟢     | MLP         | **Selected** |
| Preprocessing 3 | 🟢     | MLP         | Discarded    |

### **Notes**

* Three preprocessing pipelines were implemented and compared.
* The MLP was used as a **baseline model** to evaluate the preprocessing strategies.
* The three preprocessing strategies produced very similar performance.
* Preprocessing 2 was selected as the default pipeline for the remaining tabular experiments.
* The results from Preprocessing 1 and Preprocessing 3 were documented to justify their exclusion.

## **Models**

The tabular representation was evaluated using:

* **MLP**
* **Random Forest**
* **Logistic Regression**
* **XGBoost**

---

# **Image Representations**

The image branch evaluates whether time-frequency representations of EEG signals can provide useful information for brain age prediction.

## **Representations and Models**

| Representation      | Models              | Status       |
| ------------------- | ------------------- | ------------ |
| **STFT**            | CNN                 | 🟢 Completed |
| **STFT**            | Frozen ResNet18     | 🟢 Completed |
| **STFT**            | Fine-tuned ResNet18 | 🟢 Completed |
| **Mel Spectrogram** | CNN                 | 🟢 Completed |
| **Mel Spectrogram** | Frozen ResNet18     | 🟢 Completed |
| **Mel Spectrogram** | Fine-tuned ResNet18 | 🟢 Completed |

### **Notes**

* STFT was evaluated as an image representation for brain age prediction.
* Mel Spectrogram was also evaluated as an alternative time-frequency representation.
* Custom CNN models were evaluated for both image representations.
* ResNet18 was evaluated using both frozen and fine-tuned configurations.
* The image-based experiments were completed using the defined evaluation pipeline.

---

# **Sequence Representation**

**Status:** 🟢 Completed

The sequence branch explores an alternative representation in which EEG-derived information is treated as an ordered sequence rather than as tabular features or an image.

The objective was to investigate whether sequence-based architectures could capture relationships within the ordered EEG-derived representation.

## **Models**

The sequence representation was evaluated using:

* **Transformer**
* **MLP**
* **LSTM**
* **GRU**
* **1D CNN**

These models provide a comparison between attention-based, recurrent, feed-forward, and convolutional approaches for sequence-based EEG representation learning.

---

# **General Roadmap**

| Task                                      | Status |
| ----------------------------------------- | ------ |
| Dataset filtering                         | 🟢     |
| Compare tabular preprocessing pipelines   | 🟢     |
| Select final tabular preprocessing        | 🟢     |
| Evaluate MLP                              | 🟢     |
| Evaluate Random Forest                    | 🟢     |
| Evaluate Logistic Regression              | 🟢     |
| Evaluate XGBoost                          | 🟢     |
| Evaluate STFT representation              | 🟢     |
| Evaluate Mel Spectrogram representation   | 🟢     |
| Evaluate CNN                              | 🟢     |
| Evaluate Frozen ResNet18                  | 🟢     |
| Evaluate Fine-tuned ResNet18              | 🟢     |
| Develop sequence representation           | 🟢     |
| Evaluate Transformer                      | 🟢     |
| Evaluate sequence MLP                     | 🟢     |
| Evaluate LSTM                             | 🟢     |
| Evaluate GRU                              | 🟢     |
| Evaluate 1D CNN                           | 🟢     |
| Store predictions from permutation trials | 🟢     |
| Calculate mean predicted age              | 🟢     |
| Calculate Brain Age Gap (BAG)             | 🟢     |
| Report evaluation metrics                 | 🟢     |
| Final comparison and analysis             | 🟢     |
