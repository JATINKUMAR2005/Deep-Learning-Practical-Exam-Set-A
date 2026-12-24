# Deep Learning Practical Exam — Set A

> **Institute:** Red & White Skill Education  
> **Track:** Deep Learning (`Set A` Practical Exam)  
> **Author:** Jatin Kumar  
> **Deliverable:** Five self-contained Deep Learning mini-projects (ANN, OpenCV, CNN, RNN, Transformers) in one clean, reproducible notebook (`DeepLearning_Practical_Exam_SetA.ipynb`) with saved `.h5` models, visual outputs, and a full reflection report.

---

## Project Overview

This repository completes **all six steps** of the Deep Learning Practical Exam (Set A). Each mini-project loads real-world or publicly available data, applies domain-appropriate preprocessing, builds and runs a Deep Learning or Computer Vision pipeline, evaluates performance, saves outputs cleanly, and documents *why* each architectural choice was made.

---

## Steps Covered & Datasets

| Step | Topic | Task Type | Dataset Used & Source | Saved Artifact |
| :--- | :--- | :--- | :--- | :--- |
| **Step 1** | **ANN** (Artificial Neural Network) | Binary Tabular Classification | [Pima Indians Diabetes Dataset](https://www.kaggle.com/datasets/kumargh/pimaindiansdiabetescsv) (`768` rows, `8` clinical features) | `ann_diabetes_model.h5` |
| **Step 2** | **OpenCV** Preprocessing Pipeline | Image Preprocessing & Contours | 5 local real-world images (`01_butterfly.jpg`, `02_squirrel.jpg`, `03_fruits.jpg`, `04_building.jpg`, `05_smarties.png`) | `outputs/opencv/` (`5×5` grid + `30` stage images) |
| **Step 3** | **CNN** (Convolutional Neural Network) | 10-Class Image Classification | [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) via `tensorflow.keras.datasets.cifar10` (`20,000` train / `4,000` test, `32×32` RGB) | `cnn_cifar10_model.h5` |
| **Step 4** | **RNN** (Recurrent Neural Network) | Time-Series Regression | [Monthly Airline Passengers](https://raw.githubusercontent.com/jbrownlee/Datasets/master/airline-passengers.csv) (`144` months, Jan 1949 – Dec 1960) | `rnn_airline_model.h5` |
| **Step 5** | **Transformers** (Hugging Face) | Zero-Shot Sentiment Inference | `25` custom movie reviews (`10` POS, `10` NEG, `5` NEU) + Indian-English Hinglish probes using [`distilbert-base-uncased-finetuned-sst-2-english`](https://huggingface.co/distilbert-base-uncased-finetuned-sst-2-english) | `outputs/plots/step5_transformer_sentiment.png` |
| **Step 6** | **Comparison & Reflection** | Synthesis & Documentation | Consolidated metrics across Steps 1–5 | `summary_report.md` & `README.md` |

---

## Results Summary Table

| Step / Topic | Task Type | Dataset Used | Key Metric | Result Achieved | Compute Time |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Step 1 — ANN** | Classification | Pima Indians Diabetes (`768` rows, `8` features) | Accuracy | **`72.73%`** (`Precision: 0.6250`, `Recall: 0.5556`, `F1: 0.5882`) | `< 1 min` (`8.5s`) |
| **Step 2 — OpenCV** | Preprocessing | 5 sample images (animals & objects, JPG/PNG) | N/A | **`5×5` grid + `30` stage outputs saved** | `< 1 min` (`5.9s`) |
| **Step 3 — CNN** | Classification | CIFAR-10 subset (`20,000` train / `4,000` test) | Accuracy | **`62.88%`** (`Test Loss: 1.0887`) | `< 1 min` (`46.0s`) |
| **Step 4 — RNN** | Regression | Monthly Airline Passengers (`144` months, `132` windows) | RMSE | **`42.59` passengers** (`LSTM(50)` comparison: `60.37`) | `< 1 min` (`10.6s`) |
| **Step 5 — Transformer** | Inference | `25` custom movie reviews (`10` POS, `10` NEG, `5` NEU) | Accuracy (manual) | **`20 / 20` (`100.0%`)** on clear positive/negative reviews | `< 1 min` (`4.1s`) |

---

## Visual Highlights

### Step 2 — OpenCV 5×5 Preprocessing Grid
![OpenCV 5x5 Preprocessing Grid](outputs/opencv/opencv_5x5_summary_grid.png)

### Step 1 (ANN) & Step 3 (CNN) Training & Predictions
| ANN Training vs Validation Loss | CNN 10 Test Predictions |
| :---: | :---: |
| ![ANN Loss Curve](outputs/plots/step1_ann_loss.png) | ![CNN Test Predictions](outputs/plots/step3_cnn_predictions.png) |

### Step 4 (RNN Forecast) & Step 5 (Transformer Sentiment Confidence)
| RNN Actual vs Predicted Passengers | DistilBERT Sentiment Confidence (25 Reviews) |
| :---: | :---: |
| ![RNN Forecast](outputs/plots/step4_rnn_predictions.png) | ![Transformer Sentiment](outputs/plots/step5_transformer_sentiment.png) |

---

## Project Structure

```text
EXAM PROJECT/
├── DeepLearning_Practical_Exam_SetA.ipynb   # Single fully executed notebook (Steps 1–6)
├── ann_diabetes_model.h5                    # Trained Step 1 ANN model (Keras HDF5)
├── cnn_cifar10_model.h5                     # Trained Step 3 CNN model (Keras HDF5)
├── rnn_airline_model.h5                     # Trained Step 4 SimpleRNN model (Keras HDF5)
├── data/                                    # Local copies of raw tabular & image datasets
│   ├── diabetes.csv                         # Raw Pima Indians Diabetes CSV (768 rows)
│   ├── airline-passengers.csv               # Monthly Airline Passengers CSV (144 rows)
│   └── images/                              # 5 raw OpenCV input images (JPG/PNG)
├── outputs/
│   ├── opencv/                              # 5x5 summary grid + per-image stage outputs
│   │   ├── opencv_5x5_summary_grid.png
│   │   ├── 01_butterfly/ ... 05_smarties/   # 6 saved stages per image (30 files)
│   └── plots/                               # Saved Matplotlib/Seaborn charts for Steps 1–5
├── summary_report.md                        # ~450-word written report & reflection
├── requirements.txt                         # Python package dependencies
├── README.md                                # Project guide, setup, results, and video link
└── .gitignore                               # Standard Python/Jupyter ignore rules
```

---

## How to Install & Run

1. **Clone the repository**
   ```bash
   git clone https://github.com/<your-username>/deep-learning-practical-exam-set-a.git
   cd deep-learning-practical-exam-set-a
   ```

2. **Create a virtual environment & install dependencies**
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   # Linux / macOS:
   # source .venv/bin/activate

   pip install -r requirements.txt
   ```

3. **Launch and run the notebook**
   ```bash
   jupyter notebook DeepLearning_Practical_Exam_SetA.ipynb
   ```
   Or execute the entire notebook cleanly from the command line:
   ```bash
   jupyter nbconvert --to notebook --execute --inplace DeepLearning_Practical_Exam_SetA.ipynb
   ```
   > **Note:** An internet connection is only needed on the very first run if CIFAR-10 or `distilbert-base-uncased-finetuned-sst-2-english` is not already cached locally (`data/diabetes.csv` and `data/airline-passengers.csv` are already included in `data/`).

---

## Recorded Video Walkthrough

- **Naming Convention:** `Practical_Exam_YourName_GRID.mp4` (`5–10` min, webcam picture-in-picture + full screen)
- **Video URL:** `[Paste Google Drive (Anyone with link can view) or Unlisted YouTube Link Here]`

---

## Key Takeaways

Read the full ~450-word analysis in [`summary_report.md`](summary_report.md).
