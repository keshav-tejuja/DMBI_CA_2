# analysis.py
import os
import sys
import pandas as pd
import matplotlib
# Use non-interactive backend so saving PNGs works on any environment
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Base directory (works whether __file__ exists or not)
BASE_DIR = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd()

DATA_FILENAME = 'WA_Fn-UseC_-Telco-Customer-Churn.csv'   # <- your exact filename
DATA_PATH = os.path.join(BASE_DIR, 'data', DATA_FILENAME)

IMAGES_DIR = os.path.join(BASE_DIR, 'images')
MODELS_DIR = os.path.join(BASE_DIR, 'models')

os.makedirs(IMAGES_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)


def load_data(path=DATA_PATH):
    if not os.path.isfile(path):
        print(f"❌ File not found: {path}")
        print("Make sure the CSV file is inside the `data/` folder and named exactly:")
        print(f"  {DATA_FILENAME}")
        sys.exit(1)

    df = pd.read_csv(path)
    print("✅ Data loaded successfully!")
    print("Shape:", df.shape)
    print("Columns:", df.columns.tolist())
    print("\nFirst 5 rows:\n", df.head().to_string(index=False))
    return df


def basic_checks_and_plots(df):
    print("\n--- Basic checks ---")
    print("Missing values (per column):")
    print(df.isnull().sum())

    # Plot 1: Tenure distribution (if column exists)
    if 'tenure' in df.columns:
        try:
            plt.figure(figsize=(8, 4))
            df['tenure'].dropna().astype(float).hist(bins=30)
            plt.title('Tenure distribution')
            plt.xlabel('Tenure (months)')
            plt.ylabel('Count')
            out = os.path.join(IMAGES_DIR, 'tenure_distribution.png')
            plt.tight_layout()
            plt.savefig(out)
            plt.close()
            print(f"Saved: {out}")
        except Exception as e:
            print("Could not plot tenure distribution:", e)
    else:
        print("Column 'tenure' not found — skipping tenure plot.")

    # Plot 2: Churn rate by Contract (if columns exist)
    if set(['Contract', 'Churn']).issubset(df.columns):
        try:
            # Convert churn to boolean (Yes -> 1, No -> 0) safely
            churn_bool = (df['Churn'].astype(str).str.strip().str.lower() == 'yes').astype(int)
            churn_rate = df.groupby('Contract').apply(lambda g: (g['Churn'].astype(str).str.strip().str.lower() == 'yes').mean())
            churn_rate = churn_rate.reset_index(name='churn_rate')
            plt.figure(figsize=(8, 4))
            plt.bar(churn_rate['Contract'], churn_rate['churn_rate'])
            plt.title('Churn rate by Contract type')
            plt.ylabel('Churn rate')
            plt.xlabel('Contract type')
            plt.ylim(0, 1)
            out = os.path.join(IMAGES_DIR, 'churn_rate_by_contract.png')
            plt.tight_layout()
            plt.savefig(out)
            plt.close()
            print(f"Saved: {out}")
        except Exception as e:
            print("Could not plot churn rate by contract:", e)
    else:
        print("Columns 'Contract' and/or 'Churn' not found — skipping churn-by-contract plot.")


def main():
    df = load_data()
    basic_checks_and_plots(df)
    print("\nAll done for this quick check. Next steps:")
    print("- If these plots saved correctly, tell me and I'll add more EDA (correlations, monthy charges histograms).")
    print("- After EDA we'll do preprocessing, clustering and modeling (train/test split + classifier).")


if __name__ == '__main__':
    main()
