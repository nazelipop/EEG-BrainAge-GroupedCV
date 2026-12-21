## Project Status

**Status:** Updated
**Data:** July 6

The project currently includes three EEG representation approaches:

### 1. Tabular Representation

The tabular approach uses structured EEG-derived numerical features for regression.

**Models implemented:**

* Multilayer Perceptron (MLP)
* Random Forest Regressor
* XGBoost Regressor
* Linear Regression

### 2. Image-Based Representations

EEG signals are transformed into time-frequency image representations for convolutional and transfer-learning models.

**Representations and models:**

| Image Representation | Models                                        |
| -------------------- | --------------------------------------------- |
| **STFT**             | CNN, ResNet18 (Frozen), ResNet18 (Fine-tuned) |
| **Mel Spectrogram**  | CNN, ResNet18 (Frozen), ResNet18 (Fine-tuned) |

### 3. Sequence-Based Representation

EEG-derived features are represented as ordered sequences for sequence-learning approaches.

**Models implemented:**

* Transformer-based architecture
