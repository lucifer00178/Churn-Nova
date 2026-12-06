"""Churn Nova - machine learning engine: loading, scoring, explanations and what-if scenarios."""
import json, os
import joblib, numpy as np, pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE, "model", "churn_model.joblib")
REPORT_PATH = os.path.join(BASE, "model", "report.json")
DATA_PATH = os.path.join(BASE, "data", "churn.csv")

FEATURES = ["gender", "Partner", "Dependents", "InternetService", "OnlineSecurity", "TechSupport",
            "Contract", "PaperlessBilling", "PaymentMethod", "SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
REQUIRED = [c for c in FEATURES if c != "TotalCharges"]
LABELS = {"gender": "Gender", "Partner": "Partner", "Dependents": "Dependents", "InternetService": "Internet service",
          "OnlineSecurity": "Online security", "TechSupport": "Tech support", "Contract": "Contract type",
          "PaperlessBilling": "Paperless billing", "PaymentMethod": "Payment method", "SeniorCitizen": "Senior citizen",
          "tenure": "Time with company", "MonthlyCharges": "Monthly charges"}
LOW, HIGH = 0.35, 0.60

class Engine:
    def __init__(self):
        if not os.path.exists(MODEL_PATH):
            raise RuntimeError("Model file not found. Run: python train_model.py")
        self.model = joblib.load(MODEL_PATH)
        self.report = json.load(open(REPORT_PATH))
        base = pd.read_csv(DATA_PATH)
        base["TotalCharges"] = pd.to_numeric(base["TotalCharges"], errors="coerce").fillna(base.MonthlyCharges * base.tenure)
        # "typical customer" used as the reference point for explanations
        self.ref = {c: base[c].mode()[0] for c in REQUIRED if not pd.api.types.is_numeric_dtype(base[c])}
        self.ref.update({"SeniorCitizen": int(base.SeniorCitizen.mode()[0]), "tenure": int(base.tenure.median()),
                         "MonthlyCharges": float(round(base.MonthlyCharges.median(), 2))})
        self.bg = base[REQUIRED].sample(40, random_state=7).to_dict("records")   # background customers for explanations
        self.customers = self.score_frame(base).reset_index().rename(columns={"index": "id"})
        self.customers["id"] += 1
        cnt = self.customers["risk"].value_counts()
        s = self.report["stats"]
        s["risk_counts"] = {k: int(cnt.get(k, 0)) for k in ["Low", "Medium", "High"]}
        s["revenue_at_risk"] = round(float(self.customers.loc[self.customers.risk == "High", "MonthlyCharges"].sum()))
        s["avg_probability"] = round(float(self.customers.probability.mean()), 1)

    # ---------- scoring ----------
    @staticmethod
    def risk(p): return "High" if p >= HIGH else "Medium" if p >= LOW else "Low"

    def score_frame(self, df):
        df = df.copy()
        tc = pd.to_numeric(df["TotalCharges"], errors="coerce") if "TotalCharges" in df else pd.Series(np.nan, index=df.index)
        df["TotalCharges"] = tc.fillna(df["MonthlyCharges"] * df["tenure"])
        p = self.model.predict_proba(df[FEATURES])[:, 1]
        df["probability"] = (p * 100).round(1)
        df["risk"] = [self.risk(x) for x in p]
        return df

    @staticmethod
    def clean(d):
        d = {k: d[k] for k in REQUIRED}
        d["SeniorCitizen"] = int(d["SeniorCitizen"]); d["tenure"] = int(d["tenure"]); d["MonthlyCharges"] = float(d["MonthlyCharges"])
        if not 0 <= d["tenure"] <= 120: raise ValueError("tenure must be between 0 and 120")
        if not 0 <= d["MonthlyCharges"] <= 1000: raise ValueError("MonthlyCharges must be between 0 and 1000")
        d["TotalCharges"] = round(d["MonthlyCharges"] * d["tenure"], 2)
        return d

    def proba(self, rows):
        return self.model.predict_proba(pd.DataFrame(rows)[FEATURES])[:, 1] * 100

    # ---------- explanations (model-agnostic, compared with the average customer) ----------
    def explain(self, d, p):
        """Impact of each feature = score minus the average score when that feature is swapped
        for values seen in the customer base (a marginal-attribution approach)."""
        rows, idx = [], []
        for f in LABELS:
            for b in self.bg:
                v = dict(d); v[f] = b[f]
                if f in ("tenure", "MonthlyCharges"): v["TotalCharges"] = round(v["MonthlyCharges"] * v["tenure"], 2)
                rows.append(v); idx.append(f)
        pr = self.proba(rows); out = []
        for i, f in enumerate(LABELS):
            q = pr[i * len(self.bg):(i + 1) * len(self.bg)].mean()
            delta = p - q
            if abs(delta) >= 0.5:
                out.append({"feature": LABELS[f], "value": self.fmt(f, d[f]), "impact": round(float(delta), 1)})
        out.sort(key=lambda x: -abs(x["impact"]))
        return out[:7]

    @staticmethod
    def fmt(f, v):
        if f == "tenure": return f"{v} months"
        if f == "MonthlyCharges": return f"${float(v):.0f}"
        if f == "SeniorCitizen": return "Yes" if int(v) else "No"
        return str(v)

    # ---------- what-if scenarios ----------
    def scenarios(self, d, p):
        c = []
        if d["Contract"] == "Month-to-month":
            c += [("Move to a 1-year contract", {"Contract": "One year"}), ("Move to a 2-year contract", {"Contract": "Two year"})]
        elif d["Contract"] == "One year": c.append(("Move to a 2-year contract", {"Contract": "Two year"}))
        if d["InternetService"] != "No" and d["TechSupport"] == "No": c.append(("Add tech support", {"TechSupport": "Yes"}))
        if d["InternetService"] != "No" and d["OnlineSecurity"] == "No": c.append(("Add online security", {"OnlineSecurity": "Yes"}))
        if d["PaymentMethod"] == "Electronic check": c.append(("Switch to automatic card payment", {"PaymentMethod": "Credit card (automatic)"}))
        if d["MonthlyCharges"] > 40: c.append(("Give a $10 monthly discount", {"MonthlyCharges": round(d["MonthlyCharges"] - 10, 2)}))
        if not c: return []
        rows = []
        for _, ch in c:
            v = {**d, **ch}; v["TotalCharges"] = round(v["MonthlyCharges"] * v["tenure"], 2); rows.append(v)
        out = [{"label": l, "changes": ch, "probability": round(float(q), 1), "delta": round(float(q - p), 1)}
               for (l, ch), q in zip(c, self.proba(rows)) if abs(q - p) >= 0.1]
        out.sort(key=lambda x: x["delta"])
        return out[:4]

    @staticmethod
    def advice(d):
        t = []
        if d["Contract"] == "Month-to-month": t.append("Offer a discounted 1-year or 2-year contract.")
        if d["InternetService"] == "Fiber optic": t.append("Review fibre service quality and pricing; consider a loyalty discount.")
        if d["TechSupport"] == "No" and d["InternetService"] != "No": t.append("Offer a complimentary tech-support add-on for 3 months.")
        if d["OnlineSecurity"] == "No" and d["InternetService"] != "No": t.append("Bundle online security at a reduced price.")
        if d["PaymentMethod"] == "Electronic check": t.append("Encourage automatic payment with a small cashback.")
        if d["tenure"] < 12: t.append("Schedule an onboarding check-in during the first year.")
        return t[:4] or ["Customer looks stable. Keep regular engagement."]

    def predict(self, raw, full=True):
        d = self.clean(raw)
        p = float(self.proba([d])[0])
        res = {"probability": round(p, 1), "risk": self.risk(p / 100)}
        if full:
            res.update(explanation=self.explain(d, p), scenarios=self.scenarios(d, p), advice=self.advice(d))
        return res, d
