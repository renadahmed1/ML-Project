# ML-Project
# Bank Customer Churn Prediction

End-to-end machine learning project for the **Machine Learning course (AIN3101), Badr University in Assiut — Fall 2026**.

We predict whether a bank customer will **leave the bank (churn)** or stay, using customer information and banking behaviour. Three machine learning methods — **Logistic Regression, Random Forest and SVM** — are trained, tuned and compared on **two different churn datasets**, giving six models in total.

## Problem Statement

Losing customers is expensive for banks, and keeping an existing customer costs much less than winning a new one. If the bank knows in advance which customers are likely to leave, it can contact them with retention offers.

- **Task:** binary classification (1 = churn, 0 = stay)
- **Inputs:** customer demographics, account information and transaction behaviour
- **Target:** `Exited` (Dataset 1) and `Attrition_Flag` (Dataset 2)
- **Focus:** Recall and F1-score of the churn class, because churners are the minority class and missing a churner is the costly error

## Dataset Sources and Licenses

| # | Dataset | File | Size | Churn rate | Source |
|---|---------|------|------|-----------|--------|
| 1 | BankChurn (Bank Customer Churn / Churn Modelling) | `BankChurn.csv` | 10,000 rows × 14 columns | 20.37% | Kaggle — https://www.kaggle.com/datasets/shrutimechlearn/churn-modelling |
| 2 | BankChurners (Credit Card Customers) | `BankChurners.csv` | 10,127 rows × 23 columns | 16.07% | Kaggle — https://www.kaggle.com/datasets/sakshigoyal7/credit-card-customers |

**Licenses:** both datasets are public Kaggle datasets released for educational and research use. The license of each dataset is the one shown on its Kaggle page (see the links above). The datasets are not redistributed in this repository; download them from Kaggle.

## Technologies and Libraries

- Python 3.10+
- Jupyter Notebook / Google Colab
- pandas, numpy — data handling
- matplotlib, seaborn — visualisation
- scikit-learn — preprocessing pipelines, models, GridSearchCV, metrics
- scipy — chi-square test
- python-docx — exporting the final tables to Word

## Models Used

| Model | Family | Notes |
|-------|--------|-------|
| Logistic Regression | Linear model | Scaled features, L1/L2 regularisation |
| Random Forest | Ensemble of decision trees | No scaling needed, gives feature importance |
| SVM (RBF kernel) | Kernel method | Scaled features, tuned C and gamma |

All models use the same preprocessing pipeline (imputation, one-hot encoding, scaling where needed), the same stratified 80/20 train/test split (`random_state=42`) and the same metrics: Accuracy, Precision, Recall, F1-score and Confusion Matrix. Hyperparameters are tuned with `GridSearchCV` using 5-fold `StratifiedKFold` and `scoring="recall"`.

## How to Install Requirements

```bash
pip install -r requirements.txt
```

or

```bash
pip install pandas numpy matplotlib seaborn scikit-learn scipy python-docx jupyter
```

## How to Run the Notebook

**Google Colab (recommended)**

1. Open `Bank_Churn_MLProject.ipynb` in Google Colab.
2. Upload `BankChurn.csv` and `BankChurners.csv` to the Colab files panel (they will be saved in `/content/`).
3. Run `!pip install python-docx` once (Colab does not include it).
4. Click **Runtime → Run all**.

**Locally (Jupyter)**

1. Put `BankChurn.csv` and `BankChurners.csv` in the same folder as the notebook.
2. Change the two paths `"/content/BankChurn.csv"` and `"/content/BankChurners.csv"` to `"BankChurn.csv"` and `"BankChurners.csv"`.
3. Run `jupyter notebook Bank_Churn_MLProject.ipynb` and run all cells.

The full run takes about 5–6 minutes (mostly the Random Forest and SVM grid searches). When it finishes:

- every figure is saved as a separate PNG image in the `results/` folder
- the final tables are saved in `results/final_tables.docx`
- the six-model comparison is saved in `results/six_models_comparison.csv`

## Project Structure

```
├── Bank_Churn_MLProject.ipynb   # full code (runs end to end)
├── Report.pdf                   # scientific report (10 pages)
├── README.md
├── requirements.txt
└── results/
    ├── ds1_*.png                # Dataset 1 figures (EDA, confusion matrices, comparison)
    ├── ds2_*.png                # Dataset 2 figures
    ├── comparison_*.png         # six-model comparison figures
    ├── confusion_matrices_six_models.png
    ├── final_tables.docx        # all final tables in Word
    └── six_models_comparison.csv
```

## Summary of Results

Test-set results of the six tuned models, sorted by F1-score:

| Rank | Dataset | Model | Accuracy | Precision | Recall | F1-score |
|------|---------|-------|----------|-----------|--------|----------|
| 1 | BankChurners | **Random Forest** | **0.9413** | **0.7784** | 0.8862 | **0.8288** |
| 2 | BankChurners | SVM | 0.9191 | 0.6930 | **0.8892** | 0.7790 |
| 3 | BankChurners | Logistic Regression | 0.8425 | 0.5057 | 0.8154 | 0.6243 |
| 4 | BankChurn | Random Forest | 0.8155 | 0.5341 | 0.7322 | 0.6176 |
| 5 | BankChurn | SVM | 0.7675 | 0.4571 | 0.7592 | 0.5706 |
| 6 | BankChurn | Logistic Regression | 0.7610 | 0.4485 | 0.7592 | 0.5639 |

Key findings:

- **Best model:** Random Forest on BankChurners (highest Accuracy, Precision and F1-score, and almost the highest Recall).
- **Random Forest is the best method on both datasets**, SVM is second and Logistic Regression is last.
- **All methods perform better on BankChurners**, because its transaction-behaviour features (transaction count, amount and their change) carry much stronger churn signal than the mostly demographic features of BankChurn. The non-linear models gained the most (about +0.21 F1), Logistic Regression only +0.06.
- **Tuning with `class_weight="balanced"`** was chosen by every model and raised Recall strongly (for example SVM on BankChurn: 0.388 → 0.759), at the cost of lower precision.

## Team Members and Contributions

| Member | Contribution |
|--------|--------------|
| Mohamed Abdalrasoul | Dataset 1 (BankChurn): data inspection, EDA, preprocessing pipeline, training and tuning of the three models |
| Renad Ahmed | Dataset 2 (BankChurners): data inspection, EDA, chi-square analysis, preprocessing, training and tuning of the three models |
| Maryam Tarek | Comparative analysis of the six models, results tables and figures, scientific report and README |

All members reviewed the full project and can explain every part of it.
