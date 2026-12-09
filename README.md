# IPO Analytics — Comparative Regression Analysis

A **standalone full-stack Regression Analysis capstone** that compares **10 machine-learning regression algorithms** for predicting the **listing-day percentage gain of Indian IPOs**.

This project is intentionally independent of **Stockify**. It has **no TensorFlow, MongoDB, login/signup, Gemini, LSTM forecasting, or chatbot dependencies**.

## What the website includes

| Page | What you can demonstrate |
|---|---|
| **Overview** | Dataset size, best-model scores and experiment workflow |
| **Dataset Explorer** | Gain distribution, subscription distribution, year-wise mean gains, correlation heatmap, descriptive statistics and sample rows |
| **IPO Predictor** | Enter six IPO inputs and receive **all 10 model predictions at once**, with predicted listing prices, a best-performing-model highlight, and a quantile-modeled range |
| **Model Comparison** | Rank by test MAE, RMSE or R²; compare train/test metrics and inspect overfitting |
| **Model Diagnostics** | Actual-vs-predicted and residual scatterplots for each model; permutation feature importance; quantile interval coverage |
| **Methodology** | Explanations of the algorithms, data leakage, preprocessing and evaluation |

## Set up in VS Code (Windows)

**Prerequisites:** Python **3.11** (recommended), Node.js **20 or later** and internet access to download the original CSV once.

Clone your new repository — **not** your old Stockify repository:

```powershell
cd $HOME\OneDrive\Desktop
git clone https://github.com/heyarnika/IPO-Analytics.git
cd IPO-Analytics
code .
```

### Terminal 1: Flask backend

From your project root:

```powershell
cd backend
py -3.11 -m pip install -r requirements.txt
py -3.11 app.py
```

If the `py -3.11` command is unavailable but you have another compatible Python environment, use `python -m pip install -r requirements.txt` and `python app.py`.

Flask runs at **http://localhost:5000**. On the first data request, it downloads the original historical CSV to `backend/data/ipo_history.csv` if missing, then fits the models. **This initial preparation can take several seconds.** Keep Flask running in the first terminal.

If automatic download fails, obtain `Initial Public Offering 00.csv` from the [source repository](https://github.com/nathriddhima/Indian-IPO-EDA/blob/main/Initial%20Public%20Offering%2000.csv), and save it manually to `backend/data/ipo_history.csv`.

### Terminal 2: React frontend

Open another VS Code terminal in the **IPO-Analytics root** (the folder containing `package.json`):

```powershell
npm install
npm run dev
```

Open **http://localhost:5173**.

If you are in `backend` in this second terminal, run `cd ..` first.

### Test the project

```powershell
cd backend
python -m unittest test_app.py -v
```

The GitHub Actions workflow also runs backend tests and a frontend production build on every push.

## Problem statement

The target is the **listing-day gain (%)**:

```text
Listing gain (%) = 100 × (Listing price − Offer price) / Offer price
```

The six predictors are **issue size (₹ crore)**, **offer price (₹ per share)**, and the **QIB, HNI, retail, and overall subscription multiples**.

Crucially, **listing price**, **later market prices**, and **current gains** are never used as prediction inputs. They would reveal information unavailable before listing and cause **data leakage**.

### Implemented algorithms

1. Linear Regression
2. Ridge Regression
3. Lasso Regression
4. Polynomial Regression (degree 2 + Ridge)
5. Decision Tree Regression
6. Random Forest Regression
7. Gradient Boosting Regression
8. Support Vector Regression (RBF)
9. Huber Regression
10. Quantile Regression (median)

A simple **training-set mean baseline** is included for context but is **not counted among the ten regression algorithms**.

### Methodology and fair comparison

- Clean and chronologically sort the CSV. The original analysis retained **559 IPOs** from 2010 to August 2025.
- Apply `log1p` to issue size and subscription features. Standardization is fitted **only on training data** within each pipeline.
- **Train:** IPOs before 2023; **Test:** IPOs from 2023 through the dataset's end (expected 378/181 records with the original source file).
- Fit each model on the same training data; report **train R² and test R², MAE and RMSE**.
- Select the recommended model by **lowest holdout MAE**, *not* the highest predicted IPO gain.
- After evaluation, **refit all ten models on the complete historical dataset**. The Predictor page uses these refitted models for real-world input.
- Fit the 10th and 90th conditional quantile models separately to display an approximate range. The actual test-set coverage is reported; it is **not a guarantee**.

Metrics are measured against **true listing gains on the chronological holdout set**. Gains are in %, so MAE/RMSE are in **percentage points**. R² can be negative.

## API

Backend: `http://localhost:5000`.

| Endpoint | Usage |
|---|---|
| `GET /api/health` | Health check, instant |
| `GET /api/overview` | Study size, best model and summary metrics |
| `GET /api/dataset` | Histograms, correlations, yearly trends, preview |
| `GET /api/models` | All model scores, holdout scatter/residuals, feature importance |
| `POST /api/predict` | Real predictions using **all ten models** |

Example request body:

```json
{
  "issue_size": 500,
  "offer_price": 100,
  "qib": 20,
  "hni": 12,
  "rii": 5,
  "total": 12
}
```

The predicted listing price is computed using the regression prediction and offer price. This is an *estimate*, not a known listing price.

You can configure another backend address by creating a local `.env` in the frontend root:

```text
VITE_API_URL=http://localhost:5000
```

Restart Vite after modifying the variable.

## Project structure

```text
IPO-Analytics/
├── backend/
│   ├── app.py                  Flask REST API
│   ├── analysis.py             Data preparation, models, metrics, inference
│   ├── test_app.py             Backend smoke tests
│   ├── requirements.txt
│   └── data/
│       └── ipo_history.csv     Downloaded automatically, not tracked
├── src/
│   ├── App.jsx                 Six interactive views
│   ├── App.css                 Responsive design
│   └── main.jsx
├── .github/workflows/ci.yml
├── package.json
├── vite.config.js
└── README.md
```

## Dataset attribution and use

The historical CSV is sourced from [nathriddhima/Indian-IPO-EDA](https://github.com/nathriddhima/Indian-IPO-EDA). That source currently does not indicate a repository license. **The current project files do not track the CSV**; the code downloads it to a local, gitignored cache. An early development commit briefly contained the CSV, so it remains in repository history unless that history is rewritten. Check the original source's permissions before redistributing the CSV or publishing it elsewhere.

## Important limitations

- Historical 2010–August 2025 data; **no automatic 2026 IPO updates**.
- Limited predictors; does not use current market regime, sector, sentiment or grey-market premium.
- Strongly skewed gains and outliers make regression difficult. Some models can score below the mean baseline.
- This project is for **education and regression-comparison research only**. It does **not** provide dependable trading recommendations.
