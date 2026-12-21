<h1 align="center">EEG Brain Age Prediction with Machine Learning</h1>

<p align="center">
  <b>Biomedical AI · Machine Learning · Deep Learning · Neuroinformatics</b>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Field-Biomedical-blue">
  <img src="https://img.shields.io/badge/Field-Computer%20Science-green">
  <img src="https://img.shields.io/badge/AI-Machine%20Learning-orange">
  <img src="https://img.shields.io/badge/AI-Deep%20Learning-red">
</p>

<hr>

<h2>Project Overview</h2>

<p>
This project focuses on predicting <b>biological brain age</b> using EEG signals through
<b>machine learning and deep learning approaches</b>. Different EEG preprocessing and
data representation pipelines are investigated and compared.
</p>

<p>
The goal is to develop a robust and reproducible pipeline for EEG-based biomarkers that may
contribute to the development of <b>future medical diagnostic systems</b>.
</p>

<hr>

<h2>Dataset</h2>

<p>
The dataset is derived from the <b>Temple University EEG Corpus</b>, specifically:
</p>

<ul>
  <li><b>TUH Abnormal EEG Corpus</b></li>
</ul>

<h3>Dataset Details</h3>

<ul>
  <li>Total patients: <b>1297</b></li>
  <li>Train set: <b>1171 files</b></li>
  <li>Evaluation set: <b>126 files</b></li>
  <li>Patients after filtering (20–50 years): <b>625</b></li>
</ul>

<p>
Each <code>.csv</code> file contains:
</p>

<ol>
  <li>Row 1: Patient age (target variable)</li>
  <li>Row 2: EEG channel names (10–20 system)</li>
  <li>Row 3+: EEG signal data</li>
</ol>

<p>
<b>Note:</b> In this project, we work exclusively with <b>785 patients</b>.
</p>

<hr>

<h2>Proposed Methodology</h2>

<h3>Research Objective</h3>

<p>
The objective of this study is to investigate the impact of different EEG data
representations on brain age prediction performance. Starting from large-scale raw EEG
recordings extracted from the Temple University Hospital EEG Corpus, three alternative
data representation strategies will be evaluated and compared.
</p>

<p>
The predicted brain age will be compared with chronological age to calculate the
<b>Brain Age Gap (BAG)</b>, allowing the identification of accelerated or resilient
brain aging patterns.
</p>

<hr>

<h2>Phase 1: Tabular Representation Learning</h2>

<p>
EEG recordings will be processed into structured numerical features that can be used as
inputs for conventional machine learning and neural network regression models.
</p>

<h3>Models</h3>

<p>The following regression models will be evaluated:</p>

<ul>
  <li>Linear Regression</li>
  <li>Random Forest Regressor</li>
  <li>XGBoost Regressor</li>
  <li>Multilayer Perceptron (MLP)</li>
</ul>

<h3>Evaluation</h3>

<p>
Models will be evaluated using:
</p>

<ul>
  <li>Mean Absolute Error (MAE)</li>
  <li>Root Mean Squared Error (RMSE)</li>
  <li>R² Score</li>
  <li>Pearson Correlation Coefficient</li>
  <li>Brain Age Gap (BAG)</li>
</ul>

<hr>

<h2>Phase 2: Image-Based Representation Learning</h2>

<h3>Data Transformation</h3>

<p>
Raw EEG recordings will be transformed into image representations using time-frequency
analysis techniques, including:
</p>

<ul>
  <li>Short-Time Fourier Transform (STFT)</li>
  <li>Mel-Spectrograms</li>
  <li>Wavelet Transform (pending)</li>
</ul>

<p>
These representations will preserve temporal and frequency information while enabling
the application of computer vision approaches to EEG analysis.
</p>

<h3>Models</h3>

<p>
The following convolutional architectures will be evaluated:
</p>

<ul>
  <li>Custom CNN</li>
  <li>ResNet18</li>
</ul>

<h3>Evaluation</h3>

<p>
The same evaluation metrics will be used to allow direct comparison with the tabular
representation:
</p>

<ul>
  <li>Mean Absolute Error (MAE)</li>
  <li>Root Mean Squared Error (RMSE)</li>
  <li>R² Score</li>
  <li>Pearson Correlation Coefficient</li>
  <li>Brain Age Gap (BAG)</li>
</ul>

<hr>

<h2>Phase 3: NLP-Inspired Representation Learning</h2>

<h3>Data Transformation</h3>

<p>
EEG-derived numerical features will be converted into a sequential token-based
representation inspired by Natural Language Processing methodologies.
</p>

<p>
The objective is not to generate natural language, but to create an alternative symbolic
representation capable of preserving feature relationships and patterns.
</p>

<p>
This representation will allow EEG information to be interpreted as an ordered sequence
of tokens.
</p>

<h3>Models</h3>

<p>
Potential models include:
</p>

<ul>
  <li>Multilayer Perceptron (MLP)</li>
  <li>Transformer-based architectures</li>
  <li>Sequence learning models</li>
</ul>

<p>
The final architecture will be selected based on exploratory experiments and comparative
performance.
</p>

<h3>Evaluation</h3>

<p>
Performance will be measured using:
</p>

<ul>
  <li>Mean Absolute Error (MAE)</li>
  <li>Root Mean Squared Error (RMSE)</li>
  <li>R² Score</li>
  <li>Pearson Correlation Coefficient</li>
  <li>Brain Age Gap (BAG)</li>
</ul>

<hr>

<h2>Comparative Analysis</h2>

<p>
A final comparative study will evaluate three EEG representation strategies:
</p>

<ol>
  <li>Tabular representations</li>
  <li>Image representations</li>
  <li>NLP-inspired representations</li>
</ol>

<p>
The goal is to determine which representation strategy provides the best balance between
predictive performance, computational efficiency, interpretability, and scalability for
large EEG datasets.
</p>

<p>
Additionally, feature importance and explainability analyses will be conducted whenever
applicable to identify the EEG characteristics most strongly associated with brain aging.
</p>
