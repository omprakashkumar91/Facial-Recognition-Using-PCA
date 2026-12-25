# Facial Recognition Using PCA (Eigenfaces)

A complete, from-scratch implementation of **Turk & Pentland (1991) Eigenfaces** for facial recognition — built as a 2nd-semester capstone project using **NumPy**, **OpenCV**, **Matplotlib**, and **Flask**.

Unlike black-box library wrappers, the entire PCA / Eigenfaces math pipeline (mean face, mean subtraction, snapshot covariance matrix `L = A Aᵀ`, eigendecomposition, eigenface normalization, projection, reconstruction, distance matching, and unknown-face thresholding) is implemented from scratch in pure **NumPy**.

---

## Key Features

- **From-Scratch Eigenfaces PCA** (`src/pca_model.py`):
  - Uses the **snapshot PCA trick** (`L = A @ A.T`) with `np.linalg.eigh` (guaranteed real eigenvalues and orthonormal eigenvectors).
  - Zero-norm guards, `float64` precision, and pickle-free `.npz` model serialization (`allow_pickle=False`).
- **Complete Evaluation Suite** (`src/evaluate.py` & `train.py`):
  - Leak-free stratified train/test split & **5-Fold Stratified Cross-Validation**.
  - Accuracy, Macro Precision, Macro Recall, Macro F1, and Confusion Matrix heatmap.
  - Component sweep (`k`) comparing **Euclidean (L2)** vs. **Cosine** distance.
  - **Explained Variance** (scree + cumulative curve) and **Face Reconstruction** (RMSE & PSNR).
  - **Unknown Face Detection** via leave-one-out **FAR / FRR / EER** threshold calibration and leave-`N`-subjects-out evaluation.
- **CLI Recognition Tool** (`predict.py`):
  - Recognizes a single image or a full folder using OpenCV **Haar Cascade** face detection & cropping, optional CLAHE lighting normalization, and annotated output saving.
- **Interactive Flask Web App** (`app.py`):
  - **Recognize Face**: upload an image or snap from your webcam; inspect the detected face box, `92 × 112` preprocessed crop, PCA reconstruction, closest reference thumbnail, similarity score meter, distance vs. threshold, and Top-3 candidates.
  - **Enroll New Person**: add new people from uploaded or webcam photos directly into the saved model without retraining from scratch.
  - **Model Insights & Charts**: browse live Mean Face, Top 12 Eigenfaces, enrolled subjects gallery, KPI metrics, and generated evaluation charts.
- **Standalone Jupyter / Colab Notebook** (`Facial_Recognition_Using_PCA3.ipynb`):
  - Runs seamlessly in both Google Colab and local Jupyter with no manual Colab-only upload lock-in.
  - Saves `artifacts/pca_face_model.npz` in the exact same format used by `predict.py` and `app.py`.

---

## Project Structure

```text
Facial-Recognition-Using-PCA/
├── Facial_Recognition_Using_PCA3.ipynb  # Complete standalone Colab / Jupyter notebook
├── train.py                             # Train, evaluate, generate plots & save model
├── predict.py                           # CLI single-image or folder face recognition
├── app.py                               # Flask web application (Upload / Webcam / Enroll / Insights)
├── src/
│   ├── dataset.py                       # Dataset discovery, zip safety, AT&T/ORL download & splits
│   ├── pca_model.py                     # From-scratch PCAFaceRecognizer class
│   ├── face_detector.py                 # OpenCV Haar Cascade face detector & preprocessor
│   └── evaluate.py                      # Metrics, CV, FAR/FRR calibration & matplotlib plots
├── templates/index.html                 # Responsive web UI (no external CDN required)
├── static/style.css                     # Clean dark-slate styling
├── tests/test_pca_project.py            # Offline pytest suite (unit + integration tests)
├── data/                                # Place archive.zip or orl_faces/ here (auto-ignored by git)
├── artifacts/                           # Generated model (.npz), JSON metrics & PNG plots
├── requirements.txt
└── .gitignore
```

---

## Quick Start

### 1. Clone & Install Dependencies

```bash
git clone https://github.com/<your-username>/Facial-Recognition-Using-PCA.git
cd Facial-Recognition-Using-PCA

python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Get the Dataset & Train

This project uses the classic **AT&T / ORL Database of Faces** (40 subjects × 10 grayscale images = 400 `.pgm` images, `92 × 112` pixels).

**Option A — Automatic download (recommended):**
```bash
python train.py --download
```

**Option B — Use your own Kaggle `archive.zip` or extracted `orl_faces/` folder:**
Place `archive.zip` (or the extracted `orl_faces/` folder) inside `data/` and run:
```bash
python train.py
```

**Option C — Offline smoke test (synthetic demo faces):**
```bash
python train.py --demo
```

Running `train.py` saves:
- `artifacts/pca_face_model.npz` (trained model, default trained on the train split so held-out test images remain unseen; pass `--fit-all` to enroll 100% of images for deployment)
- `artifacts/metrics_summary.json`
- 7 evaluation plots inside `artifacts/` (`mean_and_eigenfaces.png`, `explained_variance.png`, `reconstruction.png`, `accuracy_vs_k.png`, `confusion_matrix.png`, `predictions_grid.png`, `threshold_analysis.png`)

Useful flags:
```bash
python train.py --k 50 --metric euclidean --cv-folds 5 --deterministic-split
python train.py --k 40 --metric cosine --fit-all
```

### 3. Recognize a Face from the CLI

```bash
# Real-world photo (auto-detects & crops the face with Haar Cascade)
python predict.py --image path/to/photo.jpg --save-annotated output.png

# Pre-cropped ORL dataset image (e.g. data/orl_faces/s1/10.pgm)
python predict.py --image data/orl_faces/s1/10.pgm --no-detect

# Batch classify every image in a folder
python predict.py --dir path/to/photos/ --save-annotated annotated_out/
```

### 4. Launch the Web App

```bash
python app.py
```

Open `http://127.0.0.1:5000` in your browser to:
- Upload a photo or use your webcam for live recognition
- Enroll new people into the gallery
- Inspect Eigenfaces, enrolled thumbnails, KPI metrics, and evaluation charts

### 5. Run the Notebook (Local Jupyter or Google Colab)

- **Locally**: open `Facial_Recognition_Using_PCA3.ipynb` in Jupyter / VS Code and click **Run All**.
- **Google Colab**: upload `Facial_Recognition_Using_PCA3.ipynb` to Colab and click **Runtime → Run all**. It automatically downloads the official AT&T/ORL dataset (or lets you upload `archive.zip` if `AUTO_DOWNLOAD = False`).

### 6. Run Automated Tests

```bash
pytest -v
```

---

## How PCA (Eigenfaces) Works

Given $N$ grayscale face images resized to $112 \times 92$ and flattened into vectors of length $D = 10{,}304$:

1. **Mean Face & Centering**:
   $$\mu = \frac{1}{N}\sum_{i=1}^{N} x_i, \qquad A = X - \mu$$
2. **Snapshot Covariance Trick**:
   Since $D \gg N$, computing eigenvectors of $A^T A \in \mathbb{R}^{D \times D}$ directly is slow. Instead we solve the symmetric eigenproblem for $L = A A^T \in \mathbb{R}^{N \times N}$ using `np.linalg.eigh`.
3. **Eigenfaces**:
   $$u_i = \frac{A^T v_i}{\|A^T v_i\|_2}$$
   Keep the top $k$ eigenfaces sorted by descending eigenvalue to form basis matrix $U_k \in \mathbb{R}^{D \times k}$.
4. **Projection & Reconstruction**:
   $$w = (x - \mu) U_k, \qquad \hat{x} = \mu + w U_k^T$$
5. **Matching & Unknown Rejection**:
   Compare $w$ against gallery projections using Euclidean or Cosine distance. If the smallest distance exceeds the calibrated **EER threshold**, return `Unknown`.

---

## Limitations

- Classical PCA is sensitive to large **head-pose changes**, **extreme lighting variations**, **occlusion** (e.g., masks/sunglasses), and **alignment differences**. Modern deep learning embeddings (FaceNet, ArcFace) handle unconstrained real-world photos much better.
- The displayed similarity percentage is a **heuristic score** derived from distance relative to the threshold — it is **not** a calibrated probability.
- Online enrollment adds new people into the existing eigenface basis for convenience; retraining with `train.py` updates the mean face and principal components for best accuracy.

---

## Dataset Attribution

The AT&T / ORL Database of Faces was collected at AT&T Laboratories Cambridge:
- Official archive: https://www.cl.cam.ac.uk/research/dtg/attarchive/facedatabase.html
- Please follow the dataset's attribution and usage terms. Raw dataset images are excluded from git via `.gitignore`.

---

## Deploy Publicly (Render / Docker)

This repo includes ready-to-use deployment files:
- `requirements-deploy.txt` — uses `opencv-python-headless<5.0.0` (avoids Linux `libGL.so.1` errors) and `gunicorn`
- `render.yaml` — one-click Render Blueprint (`ALLOW_PUBLIC_ENROLL=false` by default for visitor privacy)
- `Dockerfile` & `.dockerignore` — ready for Hugging Face Spaces (Docker), Railway, or Fly.io

### Deploy on Render (Free Tier)
1. Push this repo to GitHub (make sure `data/` and personal `artifacts/` stay excluded via `.gitignore`).
2. Sign in at [render.com](https://render.com) → **New → Blueprint** (or **New → Web Service**).
3. Connect your GitHub repository — Render reads `render.yaml`, installs `requirements-deploy.txt`, runs `python train.py --download --metric cosine` on a clean AT&T/ORL dataset, and starts `gunicorn` on HTTPS automatically (so browser webcams work!).

> **Privacy note:** `ALLOW_PUBLIC_ENROLL` defaults to `true` locally and `false` in `render.yaml` / `Dockerfile` so random visitors cannot upload faces into a shared public gallery. Do not commit an `artifacts/pca_face_model.npz` file containing personal webcam photos to a public repo.

---

## Uploading to GitHub

```bash
git init
git add .
git commit -m "Complete PCA Eigenfaces facial recognition capstone project"
git branch -M main
git remote add origin https://github.com/<your-username>/Facial-Recognition-Using-PCA.git
git push -u origin main
```
