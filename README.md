# DeviceIQ — Laptop & Desktop Performance Predictor

DeviceIQ is a Streamlit application that predicts a laptop or desktop performance tier from hardware specifications, recommends devices for different use cases, and provides catalog insights.

## Features

- **Performance prediction:** classifies a device as Entry, Mid, High, or Flagship using a trained XGBoost pipeline.
- **Device recommendations:** filters the catalog by budget, device type, and use case (Gaming, Productivity, AI/ML, or Everyday).
- **Catalog exploration:** interactive charts and summaries for the available device catalog.
- **Interactive dashboard:** built with Streamlit.

> The original project documentation reports 92% hold-out accuracy. Treat this as the notebook's reported result; reproduce the evaluation with the included notebook before using it as a formal benchmark.

## Repository structure

| File | Purpose |
|---|---|
| `app.py` | Main Streamlit application |
| `Laptop_Desktop_Prediction_Model.ipynb` | Model training and exploration notebook |
| `model_pipeline.pkl` | Trained preprocessing and prediction pipeline |
| `model_meta.pkl` | Model metadata and feature information |
| `clean_catalog.csv` | Cleaned device catalog used by the app |
| `ui_choices.json` | Dropdown choices for the prediction form |
| `requirements.txt` | Python dependencies |
| `Dockerfile` | Docker configuration |

## Run locally

**1. Install Python 3.12 or 3.13.**

**2. Clone the repository:**

```bash
git clone https://github.com/YOUR-USERNAME/YOUR-REPOSITORY.git
cd YOUR-REPOSITORY
```

**3. Create and activate a virtual environment (recommended):**

Windows PowerShell:
```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
```

macOS / Linux:
```bash
python3 -m venv .venv
source .venv/bin/activate
```

**4. Install dependencies and launch:**

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

Open the local URL printed in the terminal (usually `http://localhost:8501`).

## Run with Docker

From the repository folder:

```bash
docker build -t deviceiq .
docker run --rm -p 8501:8501 deviceiq
```

Then open `http://localhost:8501`.

## Deploy on Streamlit Community Cloud

1. Push this repository to GitHub.
2. Sign in at [Streamlit Community Cloud](https://share.streamlit.io/) using GitHub.
3. Select **Create app** / **New app**.
4. Choose this repository and the `main` branch.
5. Set **Main file path** to `app.py`.
6. Select **Deploy**.

## Notes

- The model files are included so the app can load the trained pipeline without retraining.
- Keep the model and data files in the repository root, alongside `app.py`.
- The notebook is included for transparency and retraining.
- Do not upload virtual environments (`.venv`, `venv`), Python cache folders, temporary test files, or runtime logs.
- Pickled scikit-learn/XGBoost models can be sensitive to library-version changes. Use compatible package versions when loading or retraining the model.

## Tech stack

Python · Streamlit · Pandas · NumPy · scikit-learn · XGBoost · Joblib · Altair · Matplotlib · Seaborn

## Author
Jayram Kolage


