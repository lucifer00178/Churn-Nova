# Churn Nova

Customer churn intelligence: predict which customers are about to leave, understand why, and test
retention actions before you spend money on them.

## Features
- **Public site**: landing page, API docs, contact form, privacy and terms pages
- **Accounts**: registration, sign-in, demo account, settings, password change, account deletion
- **Predict**: live scoring with per-customer factor explanations and a what-if retention simulator
- **Batch analysis**: drag-and-drop CSV, search, sort, filter, export, saved analyses
- **Customers**: ranked churn watchlist with search and pagination
- **Model**: model comparison, ROC curve, confusion matrix, feature importance
- **REST API**: API-key authenticated `POST /api/v1/predict`
- **Security**: hashed passwords, CSRF protection, security headers (CSP), rate limiting, upload limits
- Fully self-contained: no CDN calls (font and chart library are bundled)

## Quick start
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python train_model.py        # trains 3 models and saves the best one
python tests.py              # 65 automated end-to-end checks
python app.py                # http://127.0.0.1:5000
```

## Using your own data
Place a CSV with the Telco Customer Churn columns at `data/churn.csv` (the public Kaggle
"Telco Customer Churn" file works as-is), then run `python train_model.py` again.
Required columns: gender, SeniorCitizen, Partner, Dependents, tenure, InternetService, OnlineSecurity,
TechSupport, Contract, PaperlessBilling, PaymentMethod, MonthlyCharges, Churn (TotalCharges optional).

## Configuration
| Variable | Purpose | Default |
|---|---|---|
| `SECRET_KEY` | Session signing key (set a long random value in production) | auto-generated in `instance/` |
| `COOKIE_SECURE` | Set to `1` when served over HTTPS | `0` |
| `DATABASE_PATH` | SQLite file location | `instance/churnnova.db` |
| `PORT` / `HOST` | Dev server binding | `5000` / `127.0.0.1` |

## Deploy
- **Render**: connect the repo; `render.yaml` is included (build trains the model, health check at `/healthz`).
  SQLite needs a persistent disk, which the blueprint declares.
- **Docker**: `docker build -t churn-nova . && docker run -p 8000:8000 -e SECRET_KEY=... churn-nova`
- **Any PaaS**: `Procfile` runs gunicorn. Run `python train_model.py` as the build step.

Before going public: set `SECRET_KEY`, serve over HTTPS with `COOKIE_SECURE=1`, review the privacy and
terms pages for your jurisdiction, and consider PostgreSQL if you expect many users (the schema is small
and lives in `db.py`). Rate limits are kept in memory per worker.

## API
```bash
curl -X POST https://YOUR-DOMAIN/api/v1/predict?explain=1 \
  -H "Authorization: Bearer cn_live_..." -H "Content-Type: application/json" \
  -d '{"gender":"Male","SeniorCitizen":0,"Partner":"No","Dependents":"No","tenure":3,
       "InternetService":"Fiber optic","OnlineSecurity":"No","TechSupport":"No",
       "Contract":"Month-to-month","PaperlessBilling":"Yes",
       "PaymentMethod":"Electronic check","MonthlyCharges":90}'
```

## Project layout
```
app.py            Flask application (routes, auth, security, API)
ml.py             Model loading, scoring, explanations, what-if scenarios
db.py             SQLite schema and helpers
train_model.py    Trains and compares models, writes model/report.json
templates/        Jinja templates (public site + app)
static/           CSS, JavaScript, bundled font and chart library
tests.py          End-to-end test suite
```

## How the explanations work
For each factor, the app measures how much the customer's score changes when that factor is replaced by
values from the wider customer base. Positive impact means the factor raises churn risk. This works for
any model, not just linear ones.

## Honest limitations
The bundled dataset is a 7,000-row generated Telco-style dataset so the project runs out of the box.
Retrain on your own data before drawing business conclusions. Predictions are probabilities, not certainties.
