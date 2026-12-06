"""Trains 3 models, picks the best by ROC-AUC, saves model + metrics + dashboard stats."""
import json, os, joblib, numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, roc_curve

if not os.path.exists("data/churn.csv"):
    import generate_data  # noqa

df = pd.read_csv("data/churn.csv")
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df["TotalCharges"] = df["TotalCharges"].fillna(df["MonthlyCharges"] * df["tenure"])
y = (df["Churn"] == "Yes").astype(int)

CAT = ["gender", "Partner", "Dependents", "InternetService", "OnlineSecurity", "TechSupport",
       "Contract", "PaperlessBilling", "PaymentMethod"]
NUM = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
X = df[CAT + NUM]
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

pre = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), CAT),
                         ("num", StandardScaler(), NUM)])
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(random_state=42),
}
results, best_name, best_auc, best_pipe = {}, None, -1, None
for name, clf in models.items():
    pipe = Pipeline([("pre", pre), ("clf", clf)]).fit(Xtr, ytr)
    p = pipe.predict_proba(Xte)[:, 1]; pred = (p >= .5).astype(int)
    auc = roc_auc_score(yte, p)
    results[name] = {"accuracy": accuracy_score(yte, pred), "precision": precision_score(yte, pred),
                     "recall": recall_score(yte, pred), "f1": f1_score(yte, pred), "roc_auc": auc}
    print(f"{name:22s} acc={results[name]['accuracy']:.3f} auc={auc:.3f}")
    if auc > best_auc: best_name, best_auc, best_pipe, best_p = name, auc, pipe, p

fpr, tpr, _ = roc_curve(yte, best_p)
idx = np.linspace(0, len(fpr) - 1, 60).astype(int)
cm = confusion_matrix(yte, (best_p >= .5).astype(int)).tolist()

names = best_pipe.named_steps["pre"].get_feature_names_out()
clf = best_pipe.named_steps["clf"]
imp = clf.feature_importances_ if hasattr(clf, "feature_importances_") else np.abs(clf.coef_[0])
top = sorted(zip(names, imp), key=lambda t: -t[1])[:8]

df["tenure_group"] = pd.cut(df.tenure, [0, 12, 24, 48, 72], labels=["0-12", "13-24", "25-48", "49-72"])
by = lambda col: {str(k): round(float(v) * 100, 1) for k, v in df.groupby(col, observed=True)["Churn"].apply(lambda s: (s == "Yes").mean()).items()}
stats = {"total": int(len(df)), "churned": int(y.sum()), "churn_rate": round(float(y.mean()) * 100, 1),
         "avg_monthly": round(float(df.MonthlyCharges.mean()), 2),
         "by_contract": by("Contract"), "by_internet": by("InternetService"), "by_tenure": by("tenure_group")}
metrics = {"best_model": best_name, "models": results, "confusion_matrix": cm,
           "roc": {"fpr": fpr[idx].round(4).tolist(), "tpr": tpr[idx].round(4).tolist()},
           "importance": [{"feature": f.split("__")[-1], "value": round(float(v), 4)} for f, v in top]}
joblib.dump(best_pipe, "model/churn_model.joblib")
json.dump({"metrics": metrics, "stats": stats}, open("model/report.json", "w"), indent=2)
print("Best model:", best_name, "-> saved to model/churn_model.joblib")
