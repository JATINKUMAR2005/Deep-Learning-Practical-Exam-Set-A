# Deep Learning Practical Exam (Set A) — Summary Report

## 1. Tasks & Datasets Covered

This project implements five standalone Deep Learning mini-projects inside a single reproducible notebook (`DeepLearning_Practical_Exam_SetA.ipynb`), covering preprocessing, training, evaluation, and model saving:

1. **ANN (Tabular Classification):** Built a `16 -> 8 -> 1` Keras Sequential network on the **Pima Indians Diabetes Dataset** (`768` patients, `8` features) after imputing physiologically impossible zero values with column medians and standardizing features.
2. **OpenCV (Image Preprocessing Pipeline):** Processed **5 real-world images** (`butterfly`, `squirrel`, `fruits`, `building`, `smarties` in JPG/PNG formats) using `128×128` resizing, grayscale conversion, `5×5` Gaussian blur, Canny edge detection (`100, 200`), and largest-contour bounding boxes, saving a `5×5` summary grid and `30` stage images under `outputs/opencv/`.
3. **CNN (Image Classification):** Built a 2-block `Conv2D(32) -> MaxPooling2D -> Conv2D(64) -> MaxPooling2D -> Flatten -> Dense(64) -> Dense(10)` classifier (`167,562` parameters) on a **CIFAR-10 subset** (`20,000` train / `4,000` test `32×32` RGB images).
4. **RNN (Time-Series Forecasting):** Built a `SimpleRNN(50) -> Dense(1)` forecaster (`2,651` parameters) on the **Monthly Airline Passengers Dataset** (`144` months, 1949–1960), using a `12`-month sliding window and chronological `80/20` split.
5. **Transformers (Zero-Shot Inference):** Applied Hugging Face's pre-trained `distilbert-base-uncased-finetuned-sst-2-english` pipeline without fine-tuning to **25 custom movie reviews** (`10` positive, `10` negative, `5` neutral) plus Indian-English Hinglish probes.

## 2. New Concepts & Key Learnings

Observing how **pre-trained Transformers** handle out-of-domain **Indian-English / Hinglish** text was particularly illuminating. Testing phrases such as *"The movie was timepass only."*, *"Total bakwaas picture."*, and *"Full paisa vasool entertainer!"* showed that English-only WordPiece tokenizers fragment local slang and rely on surrounding English cue words rather than cultural meaning. I also saw empirically why a compact `SimpleRNN(50)` outperformed a heavier `LSTM(50)` on just `105` training sequences, and why chronological splitting is essential in forecasting.

## 3. Observed Results

- **Step 1 (ANN):** `72.73%` test accuracy (`Precision: 0.6250`, `Recall: 0.5556`, `F1-Score: 0.5882`), with smoothly converging loss and no overfitting (`ann_diabetes_model.h5`).
- **Step 2 (OpenCV):** Saved a crisp `5×5` grid and `30` intermediate images (`outputs/opencv/`), illustrating how cluttered backgrounds affect raw contour boxes (`02_squirrel`).
- **Step 3 (CNN):** `62.88%` 10-class test accuracy on `4,000` CIFAR-10 images (`cnn_cifar10_model.h5`).
- **Step 4 (RNN):** `42.59` test RMSE for `SimpleRNN(50)` versus `60.37` for `LSTM(50)` (`rnn_airline_model.h5`).
- **Step 5 (Transformers):** `20/20` (`100.0%`) accuracy on clear reviews, while neutral reviews exposed binary SST-2 overconfidence (`0.964–0.999`).

## 4. Next Steps With More Time & Compute

With more time and GPU compute, I would train the CNN on all `50,000` CIFAR-10 images using data augmentation and `BatchNormalization` (or fine-tune `MobileNetV2`), fine-tune a multilingual Transformer (`MuRIL` / `XLM-RoBERTa`) for Hinglish sentiment analysis, and deploy the models behind a FastAPI inference service.
