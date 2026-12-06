"""Churn Nova - customer churn intelligence platform (Flask application)."""
import hashlib, io, json, logging, os, re, secrets, time
from collections import defaultdict, deque
from datetime import datetime, timezone
from functools import wraps
from urllib.parse import urlparse

import pandas as pd
from flask import (Flask, Response, abort, g, jsonify, redirect, render_template, request, session, url_for)
from werkzeug.security import check_password_hash, generate_password_hash

import db
from ml import Engine, FEATURES, REQUIRED

BASE = os.path.dirname(os.path.abspath(__file__))
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]{2,}$")
MAX_ROWS = 20000

def _secret():
    if os.environ.get("SECRET_KEY"): return os.environ["SECRET_KEY"]
    p = os.path.join(BASE, "instance", "secret.key")
    if not os.path.exists(p):
        os.makedirs(os.path.dirname(p), exist_ok=True); open(p, "w").write(secrets.token_hex(32))
    return open(p).read().strip()

def create_app():
    app = Flask(__name__, instance_path=os.path.join(BASE, "instance"))
    app.config.update(SECRET_KEY=_secret(), MAX_CONTENT_LENGTH=5 * 1024 * 1024, SESSION_COOKIE_HTTPONLY=True,
                      SESSION_COOKIE_SAMESITE="Lax", SESSION_COOKIE_SECURE=os.environ.get("COOKIE_SECURE") == "1",
                      PERMANENT_SESSION_LIFETIME=60 * 60 * 24 * 14, JSON_SORT_KEYS=False)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    db.init_db(os.environ.get("DATABASE_PATH", os.path.join(BASE, "instance", "churnnova.db")))
    app.teardown_appcontext(db.close_db)
    engine = Engine()
    hits = defaultdict(deque)

    def limited(key, n, per):
        now = time.time(); q = hits[key]
        while q and q[0] < now - per: q.popleft()
        if len(q) >= n: return True
        q.append(now); return False

    def jerr(msg, code=400): return jsonify({"error": msg}), code
    def is_api(): return request.path.startswith("/api/")
    def current_user():
        if "user" not in g:
            g.user = None
            if session.get("uid"):
                g.user = db.get_db().execute("SELECT * FROM users WHERE id=?", (session["uid"],)).fetchone()
        return g.user

    def login_required(f):
        @wraps(f)
        def w(*a, **k):
            if not current_user():
                if is_api(): return jerr("Please sign in to continue.", 401)
                return redirect(url_for("login", next=request.path))
            return f(*a, **k)
        return w

    def no_demo(f):
        @wraps(f)
        def w(*a, **k):
            if current_user()["is_demo"]: return jerr("This action is not available in the demo account.", 403)
            return f(*a, **k)
        return w

    # ---------- security ----------
    @app.before_request
    def csrf():
        if "csrf" not in session: session["csrf"] = secrets.token_hex(16)
        if request.method in ("POST", "PUT", "DELETE", "PATCH") and not request.path.startswith("/api/v1/"):
            tok = request.headers.get("X-CSRF-Token") or request.form.get("csrf_token")
            if not tok or not secrets.compare_digest(tok, session["csrf"]):
                return jerr("Session expired. Please refresh the page.", 400) if is_api() else abort(400)

    @app.after_request
    def headers(r):
        r.headers["X-Content-Type-Options"] = "nosniff"; r.headers["X-Frame-Options"] = "DENY"
        r.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        r.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
        r.headers["Content-Security-Policy"] = ("default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; "
                                                "script-src 'self'; font-src 'self'; connect-src 'self'; frame-ancestors 'none'; base-uri 'self'; form-action 'self'")
        if request.path.startswith(("/api/", "/app")): r.headers["Cache-Control"] = "no-store"
        return r

    @app.context_processor
    def ctx():
        return {"user": current_user(), "csrf_token": session.get("csrf", ""), "year": datetime.now().year}

    # ---------- public pages ----------
    @app.route("/")
    def landing():
        m = engine.report["metrics"]; b = m["models"][m["best_model"]]
        return render_template("landing.html", model=m["best_model"], auc=round(b["roc_auc"], 3), acc=round(b["accuracy"] * 100, 1),
                               n=engine.report["stats"]["total"], nmodels=len(m["models"]))

    @app.route("/docs")
    def docs(): return render_template("docs.html")

    @app.route("/privacy")
    def privacy(): return render_template("legal.html", kind="privacy")

    @app.route("/terms")
    def terms(): return render_template("legal.html", kind="terms")

    @app.route("/contact", methods=["GET", "POST"])
    def contact():
        sent = False; err = None
        if request.method == "POST":
            f = request.form; name = f.get("name", "").strip(); email = f.get("email", "").strip(); msg = f.get("message", "").strip()
            if f.get("website"): return redirect(url_for("contact"))          # honeypot
            if limited("contact:" + (request.remote_addr or ""), 5, 3600): err = "Too many messages. Please try again later."
            elif not (2 <= len(name) <= 80) or not EMAIL_RE.match(email) or not (10 <= len(msg) <= 2000): err = "Please enter your name, a valid email and a message of at least 10 characters."
            else:
                db.get_db().execute("INSERT INTO messages(name,email,message) VALUES(?,?,?)", (name, email, msg)); db.get_db().commit(); sent = True
        return render_template("contact.html", sent=sent, err=err)

    @app.route("/healthz")
    def healthz(): return jsonify({"status": "ok", "model": engine.report["metrics"]["best_model"]})

    @app.route("/robots.txt")
    def robots(): return Response("User-agent: *\nAllow: /\nDisallow: /app\nDisallow: /api\n", mimetype="text/plain")

    # ---------- auth ----------
    def safe_next(n): 
        n = n or ""; p = urlparse(n)
        return n if n.startswith("/") and not n.startswith("//") and not p.netloc else url_for("dashboard")

    def start_session(uid):
        session.clear(); session["uid"] = uid; session["csrf"] = secrets.token_hex(16); session.permanent = True

    @app.route("/login", methods=["GET", "POST"])
    def login():
        if current_user(): return redirect(url_for("dashboard"))
        err = None
        if request.method == "POST":
            email = request.form.get("email", "").strip().lower(); pw = request.form.get("password", "")
            if limited(f"login:{request.remote_addr}:{email}", 8, 600): err = "Too many attempts. Please wait a few minutes."
            else:
                u = db.get_db().execute("SELECT * FROM users WHERE email=?", (email,)).fetchone()
                if u and not u["is_demo"] and check_password_hash(u["pw_hash"], pw):
                    start_session(u["id"]); return redirect(safe_next(request.args.get("next")))
                err = "Incorrect email or password."
        return render_template("auth.html", mode="login", err=err)

    @app.route("/register", methods=["GET", "POST"])
    def register():
        if current_user(): return redirect(url_for("dashboard"))
        err = None
        if request.method == "POST":
            f = request.form; name = f.get("name", "").strip(); email = f.get("email", "").strip().lower(); pw = f.get("password", "")
            if limited("reg:" + (request.remote_addr or ""), 10, 3600): err = "Too many sign-ups from this network. Try again later."
            elif not (2 <= len(name) <= 60): err = "Please enter your name."
            elif not EMAIL_RE.match(email): err = "Please enter a valid email address."
            elif len(pw) < 8: err = "Password must be at least 8 characters."
            elif db.get_db().execute("SELECT 1 FROM users WHERE email=?", (email,)).fetchone(): err = "An account with this email already exists."
            else:
                cur = db.get_db().execute("INSERT INTO users(email,name,pw_hash) VALUES(?,?,?)", (email, name, generate_password_hash(pw)))
                db.get_db().commit(); start_session(cur.lastrowid); return redirect(url_for("dashboard"))
        return render_template("auth.html", mode="register", err=err)

    @app.route("/logout", methods=["POST"])
    def logout():
        session.clear(); return redirect(url_for("landing"))

    @app.route("/demo", methods=["POST"])
    def demo():
        d = db.get_db(); u = d.execute("SELECT id FROM users WHERE is_demo=1").fetchone()
        if not u:
            cur = d.execute("INSERT INTO users(email,name,pw_hash,is_demo) VALUES(?,?,?,1)", ("demo@churnnova.app", "Demo User", generate_password_hash(secrets.token_hex(16))))
            d.commit(); uid = cur.lastrowid
        else: uid = u["id"]
        start_session(uid); return redirect(url_for("dashboard"))

    # ---------- app pages ----------
    def page(name, title):
        @login_required
        def view(): return render_template(f"app/{name}.html", title=title, active=name)
        view.__name__ = "page_" + name
        return view
    app.add_url_rule("/app", "dashboard", page("dashboard", "Dashboard"))
    for n, t in [("predict", "Predict"), ("batch", "Batch analysis"), ("customers", "Customers"), ("history", "History"), ("model", "Model"), ("settings", "Settings")]:
        app.add_url_rule(f"/app/{n}", n, page(n, t))

    # ---------- JSON API ----------
    @app.route("/api/overview")
    @login_required
    def api_overview():
        s = engine.report["stats"]; d = db.get_db(); uid = session["uid"]
        recent = [{"id": r["id"], "created_at": r["created_at"], "probability": r["probability"], "risk": r["risk"], "inputs": json.loads(r["inputs"])}
                  for r in d.execute("SELECT * FROM predictions WHERE user_id=? ORDER BY id DESC LIMIT 5", (uid,))]
        mine = {"predictions": d.execute("SELECT COUNT(*) c FROM predictions WHERE user_id=?", (uid,)).fetchone()["c"],
                "analyses": d.execute("SELECT COUNT(*) c FROM analyses WHERE user_id=?", (uid,)).fetchone()["c"]}
        return jsonify({"stats": s, "importance": engine.report["metrics"]["importance"], "mine": mine, "recent": recent,
                        "model": engine.report["metrics"]["best_model"]})

    @app.route("/api/model")
    @login_required
    def api_model(): return jsonify(engine.report["metrics"])

    @app.route("/api/predict", methods=["POST"])
    @login_required
    def api_predict():
        try: res, d = engine.predict(request.get_json(force=True))
        except (KeyError, ValueError, TypeError) as e: return jerr(f"Invalid input: {e}")
        u = current_user()
        if request.args.get("save") == "1" and not u["is_demo"]:
            c = db.get_db(); c.execute("INSERT INTO predictions(user_id,inputs,probability,risk) VALUES(?,?,?,?)", (u["id"], json.dumps(d), res["probability"], res["risk"]))
            c.execute("DELETE FROM predictions WHERE user_id=? AND id NOT IN (SELECT id FROM predictions WHERE user_id=? ORDER BY id DESC LIMIT 200)", (u["id"], u["id"])); c.commit()
        return jsonify(res)

    @app.route("/api/customers")
    @login_required
    def api_customers():
        df = engine.customers; r = request.args.get("risk", ""); q = request.args.get("q", "").strip().lower()
        if r in ("Low", "Medium", "High"): df = df[df.risk == r]
        if q:
            hay = (df.Contract + " " + df.InternetService + " " + df.PaymentMethod + " " + df.gender + " " + df.id.astype(str)).str.lower()
            df = df[hay.str.contains(q, regex=False)]
        sort = request.args.get("sort", "probability"); asc = request.args.get("dir") == "asc"
        if sort not in ("probability", "tenure", "MonthlyCharges", "id"): sort = "probability"
        df = df.sort_values(sort, ascending=asc); total = len(df)
        try: page = max(int(request.args.get("page", 1)), 1)
        except ValueError: page = 1
        size = 15
        return jsonify({"total": total, "page": page, "pages": max((total + size - 1) // size, 1),
                        "rows": df.iloc[(page - 1) * size: page * size].drop(columns=["Churn"]).to_dict("records")})

    @app.route("/api/customers/<int:cid>")
    @login_required
    def api_customer(cid):
        df = engine.customers; row = df[df.id == cid]
        if row.empty: return jerr("Customer not found.", 404)
        return jsonify(row.drop(columns=["Churn"]).iloc[0].to_dict())

    @app.route("/api/sample-csv")
    def sample_csv():
        df = pd.read_csv(os.path.join(BASE, "data", "churn.csv")).head(25)[REQUIRED]
        return Response(df.to_csv(index=False), mimetype="text/csv", headers={"Content-Disposition": "attachment; filename=churn-nova-sample.csv"})

    @app.route("/api/batch", methods=["POST"])
    @login_required
    def api_batch():
        f = request.files.get("file")
        if not f or not f.filename: return jerr("Choose a CSV file first.")
        if not f.filename.lower().endswith(".csv"): return jerr("Only .csv files are supported.")
        try: raw = pd.read_csv(f)
        except Exception: return jerr("The file could not be read as a CSV.")
        if len(raw) > MAX_ROWS: return jerr(f"Files are limited to {MAX_ROWS:,} rows.")
        missing = [c for c in REQUIRED if c not in raw.columns]
        if missing: return jerr("Missing columns: " + ", ".join(missing))
        n0 = len(raw); raw = raw.dropna(subset=REQUIRED)
        try: raw["SeniorCitizen"] = raw["SeniorCitizen"].astype(int); raw["tenure"] = raw["tenure"].astype(int); raw["MonthlyCharges"] = raw["MonthlyCharges"].astype(float)
        except (ValueError, TypeError): return jerr("SeniorCitizen, tenure and MonthlyCharges must be numeric.")
        if raw.empty: return jerr("No complete rows were found in the file.")
        df = engine.score_frame(raw).reset_index(drop=True); df.insert(0, "id", df.index + 1)
        s = {"total": len(df), "high": int((df.risk == "High").sum()), "medium": int((df.risk == "Medium").sum()),
             "low": int((df.risk == "Low").sum()), "avg": round(float(df.probability.mean()), 1), "skipped": n0 - len(df)}
        rows = json.loads(df.head(5000).drop(columns=[c for c in ("Churn",) if c in df]).to_json(orient="records"))
        u = current_user(); aid = None
        if not u["is_demo"]:
            top = json.dumps(sorted(rows, key=lambda r: -r["probability"])[:1000])
            c = db.get_db(); cur = c.execute("INSERT INTO analyses(user_id,filename,total,high,medium,low,avg,rows) VALUES(?,?,?,?,?,?,?,?)",
                                             (u["id"], f.filename[:120], s["total"], s["high"], s["medium"], s["low"], s["avg"], top))
            c.commit(); aid = cur.lastrowid
        return jsonify({"summary": s, "rows": rows, "analysis_id": aid})

    @app.route("/api/history")
    @login_required
    def api_history():
        d = db.get_db(); uid = session["uid"]
        p = [{"id": r["id"], "created_at": r["created_at"], "probability": r["probability"], "risk": r["risk"], "inputs": json.loads(r["inputs"])}
             for r in d.execute("SELECT * FROM predictions WHERE user_id=? ORDER BY id DESC LIMIT 100", (uid,))]
        a = [dict(r) for r in d.execute("SELECT id,created_at,filename,total,high,medium,low,avg FROM analyses WHERE user_id=? ORDER BY id DESC LIMIT 50", (uid,))]
        return jsonify({"predictions": p, "analyses": a})

    @app.route("/api/history", methods=["DELETE"])
    @login_required
    def api_history_clear():
        d = db.get_db(); d.execute("DELETE FROM predictions WHERE user_id=?", (session["uid"],)); d.execute("DELETE FROM analyses WHERE user_id=?", (session["uid"],)); d.commit()
        return jsonify({"ok": True})

    @app.route("/api/analyses/<int:aid>")
    @login_required
    def api_analysis(aid):
        r = db.get_db().execute("SELECT * FROM analyses WHERE id=? AND user_id=?", (aid, session["uid"])).fetchone()
        if not r: return jerr("Analysis not found.", 404)
        return jsonify({"summary": {k: r[k] for k in ("total", "high", "medium", "low", "avg")}, "filename": r["filename"], "created_at": r["created_at"],
                        "rows": json.loads(r["rows"]), "note": "Showing the highest-risk customers from this analysis."})

    @app.route("/api/analyses/<int:aid>", methods=["DELETE"])
    @login_required
    def api_analysis_del(aid):
        d = db.get_db(); d.execute("DELETE FROM analyses WHERE id=? AND user_id=?", (aid, session["uid"])); d.commit(); return jsonify({"ok": True})

    # ---------- settings ----------
    @app.route("/api/settings/profile", methods=["POST"])
    @login_required
    @no_demo
    def set_profile():
        name = (request.get_json(force=True).get("name") or "").strip()
        if not 2 <= len(name) <= 60: return jerr("Please enter a name between 2 and 60 characters.")
        d = db.get_db(); d.execute("UPDATE users SET name=? WHERE id=?", (name, session["uid"])); d.commit(); return jsonify({"ok": True, "name": name})

    @app.route("/api/settings/password", methods=["POST"])
    @login_required
    @no_demo
    def set_password():
        j = request.get_json(force=True); u = current_user()
        if not check_password_hash(u["pw_hash"], j.get("current", "")): return jerr("Your current password is incorrect.")
        if len(j.get("new", "")) < 8: return jerr("New password must be at least 8 characters.")
        d = db.get_db(); d.execute("UPDATE users SET pw_hash=? WHERE id=?", (generate_password_hash(j["new"]), u["id"])); d.commit(); return jsonify({"ok": True})

    @app.route("/api/settings/apikey", methods=["POST"])
    @login_required
    @no_demo
    def make_key():
        key = "cn_live_" + secrets.token_urlsafe(24)
        d = db.get_db(); d.execute("UPDATE users SET api_key_hash=?, api_key_prefix=? WHERE id=?", (hashlib.sha256(key.encode()).hexdigest(), key[:12], session["uid"])); d.commit()
        return jsonify({"key": key})

    @app.route("/api/settings/apikey", methods=["DELETE"])
    @login_required
    @no_demo
    def del_key():
        d = db.get_db(); d.execute("UPDATE users SET api_key_hash=NULL, api_key_prefix=NULL WHERE id=?", (session["uid"],)); d.commit(); return jsonify({"ok": True})

    @app.route("/api/account", methods=["DELETE"])
    @login_required
    @no_demo
    def del_account():
        if not check_password_hash(current_user()["pw_hash"], (request.get_json(force=True).get("password") or "")): return jerr("Password is incorrect.")
        d = db.get_db(); d.execute("DELETE FROM users WHERE id=?", (session["uid"],)); d.commit(); session.clear(); return jsonify({"ok": True})

    @app.route("/api/me")
    @login_required
    def me():
        u = current_user(); return jsonify({"name": u["name"], "email": u["email"], "demo": bool(u["is_demo"]), "api_key_prefix": u["api_key_prefix"], "created_at": u["created_at"]})

    # ---------- public REST API (API key) ----------
    @app.route("/api/v1/predict", methods=["POST"])
    def v1_predict():
        auth = request.headers.get("Authorization", "")
        if not auth.startswith("Bearer "): return jerr("Missing API key. Send 'Authorization: Bearer <key>'.", 401)
        h = hashlib.sha256(auth[7:].strip().encode()).hexdigest()
        u = db.get_db().execute("SELECT id FROM users WHERE api_key_hash=?", (h,)).fetchone()
        if not u: return jerr("Invalid API key.", 401)
        if limited("key:" + h, 120, 60): return jerr("Rate limit exceeded (120 requests per minute).", 429)
        try: res, _ = engine.predict(request.get_json(force=True), full=request.args.get("explain") == "1")
        except (KeyError, ValueError, TypeError) as e: return jerr(f"Invalid input: {e}", 422)
        return jsonify(res)

    # ---------- errors ----------
    @app.errorhandler(404)
    def e404(e): return (jerr("Not found.", 404) if is_api() else (render_template("error.html", code=404, msg="We couldn't find that page."), 404))
    @app.errorhandler(400)
    def e400(e): return (jerr("Bad request.", 400) if is_api() else (render_template("error.html", code=400, msg="Your session expired. Please go back and try again."), 400))
    @app.errorhandler(413)
    def e413(e): return jerr("File too large (max 5 MB).", 413)
    @app.errorhandler(500)
    def e500(e):
        app.logger.exception("Server error")
        return (jerr("Something went wrong on our side.", 500) if is_api() else (render_template("error.html", code=500, msg="Something went wrong on our side."), 500))
    return app

app = create_app()

if __name__ == "__main__":
    app.run(host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", 5000)), debug=os.environ.get("FLASK_DEBUG") == "1")
