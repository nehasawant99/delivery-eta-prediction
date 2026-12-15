# Delivery ETA Prediction using Scikit-learn

An end-to-end machine learning project built in Google Colab to predict delivery estimated time of arrival (ETA) using Python and Scikit-learn.

## Overview

The project uses order-related factors such as delivery distance, pending orders, available couriers, time, weather, and delivery zone to estimate delivery time.

Developed as a hands-on activity inspired by a TCS iON Jobinars machine learning workshop.

## Workflow

- **Dataset:** Generated 3,000 time-ordered order records with delivery-related features and approximately 4% missing values in selected columns.
- **Data Preprocessing:** Handled missing values using `SimpleImputer`, scaled numerical features using `StandardScaler`, and encoded categorical features using `OneHotEncoder`.
- **Pipeline:** Used `ColumnTransformer` and `Pipeline` to combine preprocessing and model training.
- **Time-Based Split:** Split the dataset chronologically into 80% training and 20% testing data to avoid future data leakage.
- **Model Training:** Compared `Ridge`, `RandomForestRegressor`, and `HistGradientBoostingRegressor` with a median ETA baseline.
- **Evaluation:** Used MAE and RMSE to compare prediction errors.
- **Visualisation:** Analysed prediction performance across weather conditions and plotted actual versus predicted ETA.

## Project Structure

```text
Delivery-ETA-Prediction/
│
├── delivery_eta_sklearn.ipynb
├── requirements.txt
└── README.md
```

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Google Colab

## Run Locally / Google Colab

1. Open `delivery_eta_sklearn.ipynb` in [Google Colab](https://colab.research.google.com/).
2. Upload or open the notebook.
3. Install the required dependencies if needed:

```bash
pip install -r requirements.txt
```

4. Run all cells to generate the dataset, train models, evaluate results, and view visualisations.

## Learning Outcomes

- Data preprocessing and feature transformation
- Building machine learning pipelines
- Regression model comparison
- Time-based model evaluation
- Prediction error analysis and visualisation
