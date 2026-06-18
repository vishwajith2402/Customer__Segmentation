"""Main pipeline to run Customer Segmentation end-to-end.

Usage: python main.py
"""
import os
from pathlib import Path
import pandas as pd
import numpy as np

from src.utils import ensure_dirs, save_model, save_df_csv
from src.preprocessing import load_data, basic_eda, clean_data, treat_outliers_iqr
from src.clustering import scale_features, inertia_scores, train_kmeans
from src.evaluation import evaluate_clustering
from src.visualization import hist_plot, box_plot, scatter_2d, interactive_3d


ROOT = Path(__file__).parent
DATA_DIR = ROOT / 'data'
OUTPUTS = ROOT / 'outputs'
PLOTS = OUTPUTS / 'plots'
REPORTS = OUTPUTS / 'reports'
MODELS = OUTPUTS / 'models'


def generate_synthetic(path, n=600, random_state=42):
    rng = np.random.RandomState(random_state)
    ids = np.arange(1, n+1)
    genders = rng.choice(['Male', 'Female'], size=n, p=[0.5,0.5])
    ages = rng.normal(38, 12, size=n).clip(18, 70).astype(int)
    income = (rng.normal(60, 30, size=n)).clip(15, 137).round(0).astype(int)
    # Spending score correlated loosely with income and age
    spending = (100 - (income/1.5) + rng.normal(0,15,size=n)).clip(1,100).round(0).astype(int)
    df = pd.DataFrame({
        'CustomerID': ids,
        'Gender': genders,
        'Age': ages,
        'Annual Income (k$)': income,
        'Spending Score (1-100)': spending
    })
    df.to_csv(path, index=False)
    return df


def run():
    ensure_dirs([DATA_DIR, PLOTS, REPORTS, MODELS])

    csv_path = DATA_DIR / 'Mall_Customers.csv'
    if not csv_path.exists() or csv_path.stat().st_size < 200:
        print('Mall_Customers.csv missing or small — generating synthetic dataset (600 rows).')
        df = generate_synthetic(csv_path, n=600)
    else:
        df = load_data(csv_path)

    print('Basic EDA:')
    eda = basic_eda(df)
    print('Shape:', eda['shape'])
    print('Columns:', eda['columns'])

    df = clean_data(df)
    df = treat_outliers_iqr(df, ['age', 'annual_income_k$', 'spending_score_1-100']) if 'annual_income_k$' in df.columns else df

    # Standardize column names for pipeline
    df.columns = [c.strip().replace(' ', '_').replace('(', '').replace(')', '').replace('-', '_').lower() for c in df.columns]

    # Feature engineering: encode gender
    df['gender_encoded'] = df['gender'].map({'Male':0, 'Female':1})

    features = ['age', 'annual_income_k$', 'spending_score_1_100', 'gender_encoded']
    # Fix column names mapping if necessary
    features = [f if f in df.columns else {'annual_income_k$':'annual_income_k$','spending_score_1_100':'spending_score_1-100'}.get(f,f) for f in features]
    # Ensure numeric feature names
    feature_cols = [c for c in ['age','annual_income_k$','spending_score_1-100','gender_encoded'] if c in df.columns]
    X = df[feature_cols].copy()

    # Scale
    Xs, scaler = scale_features(X)

    # Find optimal k
    K, inertias, sil_scores = inertia_scores(Xs, max_k=10)
    # Choose K by silhouette max
    best_k = K[int(np.argmax(sil_scores))]
    print('Chosen K (by silhouette):', best_k)

    # Train model
    model, labels = train_kmeans(Xs, n_clusters=best_k)
    df['cluster'] = labels

    # Save model and clustered dataset
    model_path = MODELS / 'kmeans_model.joblib'
    save_model(model, model_path)
    save_df_csv(df, OUTPUTS / 'clustered_customers.csv')

    # Basic plots
    try:
        hist_plot(df, 'age', out_path=str(PLOTS / 'age_hist.png'))
        hist_plot(df, 'annual_income_k$', out_path=str(PLOTS / 'income_hist.png'))
    except Exception:
        # try alternative column names
        hist_plot(df, 'age', out_path=str(PLOTS / 'age_hist.png'))

    # 3D interactive
    if all(c in df.columns for c in ['age','annual_income_k$','spending_score_1-100']):
        interactive_3d(df, 'annual_income_k$', 'spending_score_1-100', 'age', 'cluster', out_path=str(PLOTS / '3d_clusters.html'))

    # Evaluation
    metrics = evaluate_clustering(Xs, labels)
    print('Evaluation metrics:', metrics)

    # Save report summary
    report_path = REPORTS / 'business_report.md'
    with open(report_path, 'w', encoding='utf-8') as fh:
        fh.write('# Business Report - Customer Segmentation\n')
        fh.write('\n')
        fh.write('## Chosen Clusters: {}\n'.format(best_k))
        fh.write('\n')
        fh.write('## Metrics:\n')
        for k,v in metrics.items():
            fh.write(f'- {k}: {v}\n')

    print('Pipeline finished. Outputs saved to', OUTPUTS)


if __name__ == '__main__':
    run()
