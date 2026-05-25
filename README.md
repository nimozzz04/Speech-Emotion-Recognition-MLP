# Speech Emotion Recognition (SER) Using Multi-Layer Perceptron (MLP)

An advanced Machine Learning and Digital Signal Processing (DSP) pipeline designed to automatically categorize human emotional states from raw speech audio signals (`.wav`).

## 🎯 Project Objective
The core objective of this project is to develop an end-to-end audio classification architecture. By utilizing acoustic feature extraction methodologies and optimizing an artificial neural network, the system translates temporal and spectral audio variants into designated emotional tags.

## 📊 Dataset Specifications
- **Dataset Used:** RAVDESS (Ryerson Audio-Visual Database of Emotional Speech and Song).
- **Audio Profile:** 24 professional actors executing distinct vocal emotional tracks.
- **Observed Classes:** `Calm`, `Happy`, `Fearful`, `Disgust`.

## 🧠 Technical Pipeline & Feature Engineering
The pipeline processes raw audio waveforms and extracts a **180-dimensional acoustic feature vector**:
1. **MFCC (Mel-Frequency Cepstral Coefficients):** 40 features capturing timbral and vocal tract profiles.
2. **Chroma Features:** 12 features representing tonal distributions across semitones.
3. **Mel Spectrogram:** 128 features modeling acoustic power across human-perceived frequencies.

### Model Architecture
- **Classifier:** Multi-Layer Perceptron (MLPClassifier via Scikit-Learn).
- **Hidden Layer Configuration:** 1 Hidden Layer with 300 Neurons.
- **Optimizer:** Adam (Adaptive Moment Estimation).
- **Learning Rate:** Adaptive.
- **Maximum Training Epochs:** 500.
- **Core Accuracy Achieved:** ~63.35% - 71.73% on dynamic splits.

## 🚀 Key Implementation Features
- **Robust Path Debugging:** Implemented environment-agnostic file traversal utilizing Python raw-strings (`r-strings`) to neutralize Windows-specific Unicode configuration errors.
- **Signal Truncation Safety:** Integrated custom DSP validations (`len(X) < 2048`) to automatically filter and skip corrupted or heavily truncated files.
- **Live Inference Engine:** Built an interactive command-line utility for dynamic testing via drag-and-drop file path inputs.

## 👨‍💻 Author
- **Md. Nazmul Hossain Nayeem**
- Department of Computer Science and Engineering
- **University of Asia Pacific (UAP)**
- *Note: This project is researched, debugged, and developed entirely as an individual project.*
