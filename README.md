# YZTA Datathon — Group 103 Product Price Prediction

Product price prediction solution developed by Group 103 for the Yapay Zeka ve Teknoloji Akademisi (YZTA) Datathon. The pipeline joins daily USD/TRY exchange rates as an external macroeconomic signal, engineers temporal and categorical features, compares tree-based models (XGBoost, LightGBM, Random Forest) against a tuned Keras neural network, and reaches a best leaderboard RMSE of **4.6025**.

## Methodology

1. **External data join:** Merged daily USD/TRY exchange rates (`usd_clean.csv`, 2019–2025) with the competition dataset (`train.csv`, `testFeatures.csv`).
2. **Feature engineering & preprocessing:** Extracted calendar features (year, month, day of week), encoded categorical fields (product, category, market, city), applied log transformation to targets/skewed numeric features, and standardized inputs with `StandardScaler`.
3. **Model comparison:**
   - Tree-based baselines and ensembles — **XGBoost**, **LightGBM**, and **Random Forest** (archived experiments and submissions in [`Deneme ve Karsilastirmalar/academy2025/`](./Deneme%20ve%20Karsilastirmalar/academy2025/)).
   - **Keras / TensorFlow MLP with Keras Tuner** hyperparameter search (`grup-103.ipynb`, `Grup103.py`): searched hidden layer widths (32–128 units), optimizers (`adam`, `rmsprop`), and `EarlyStopping`.

## Results

| Submission | RMSE | File |
|---|---|---|
| Best model (USD/TRY features + tuned Keras model) | **4.6025** (4.6025400670) | [en-iyi-sonuc-rmse-4.6025400670.csv](./en-iyi-sonuc-rmse-4.6025400670.csv) |
| Runner-up submission | 4.7136 (4.7135808154) | [submission-rmse-4.7135808154.csv](./submission-rmse-4.7135808154.csv) |

Additional intermediate model comparisons (LightGBM, Random Forest, XGBoost, feature-engineered ensembles) are preserved under [`Deneme ve Karsilastirmalar/academy2025/SUBS/`](./Deneme%20ve%20Karsilastirmalar/academy2025/SUBS/).

## Quick Start

```bash
git clone https://github.com/SIYAKS-ARES/yzta-datathon-grup103.git
cd yzta-datathon-grup103
pip install -r requirements.txt
jupyter notebook grup-103.ipynb
```

Or run the standalone script:

```bash
python Grup103.py
```

## Team (Group 103)

- **Mehmet Said Huseyinoglu** — data integration (USD/TRY join), feature engineering, model experimentation (XGBoost/LightGBM/Random Forest/Keras Tuner), and repository maintenance
- Kadir Akyurek
- Eda Nur Isik
- Medine Kaynak

## License

Licensed under the [MIT License](./LICENSE).
