"""Creates a Telco-style demo dataset (data/churn.csv) if you don't have the real Kaggle one.
For the real project, download 'Telco Customer Churn' from Kaggle and save it as data/churn.csv
(same column names, so everything keeps working)."""
import numpy as np, pandas as pd
rng = np.random.default_rng(42)
n = 7000
df = pd.DataFrame({
    "gender": rng.choice(["Male", "Female"], n),
    "SeniorCitizen": rng.choice([0, 1], n, p=[.84, .16]),
    "Partner": rng.choice(["Yes", "No"], n),
    "Dependents": rng.choice(["Yes", "No"], n, p=[.3, .7]),
    "tenure": rng.integers(1, 73, n),
    "InternetService": rng.choice(["DSL", "Fiber optic", "No"], n, p=[.34, .44, .22]),
    "OnlineSecurity": rng.choice(["Yes", "No"], n, p=[.3, .7]),
    "TechSupport": rng.choice(["Yes", "No"], n, p=[.3, .7]),
    "Contract": rng.choice(["Month-to-month", "One year", "Two year"], n, p=[.55, .21, .24]),
    "PaperlessBilling": rng.choice(["Yes", "No"], n, p=[.6, .4]),
    "PaymentMethod": rng.choice(["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"], n),
})
base = {"DSL": 45, "Fiber optic": 80, "No": 20}
df["MonthlyCharges"] = (df.InternetService.map(base) + rng.normal(0, 8, n)).clip(18, 120).round(2)
df["TotalCharges"] = (df.MonthlyCharges * df.tenure).round(2)
z = (-0.8 + 1.3*(df.Contract == "Month-to-month") - 1.0*(df.Contract == "Two year")
     + 0.8*(df.InternetService == "Fiber optic") - 0.04*df.tenure + 0.012*(df.MonthlyCharges - 60)
     + 0.5*(df.PaymentMethod == "Electronic check") + 0.3*df.SeniorCitizen
     - 0.5*(df.OnlineSecurity == "Yes") - 0.4*(df.TechSupport == "Yes") + 0.2*(df.PaperlessBilling == "Yes"))
df["Churn"] = np.where(rng.random(n) < 1/(1+np.exp(-z)), "Yes", "No")
df.to_csv("data/churn.csv", index=False)
print("Saved data/churn.csv", df.shape, "churn rate:", (df.Churn == "Yes").mean().round(3))
