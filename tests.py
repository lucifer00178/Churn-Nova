"""End-to-end tests for Churn Nova. Run:  python tests.py"""
import io, json, os, re, sys, tempfile
os.environ["DATABASE_PATH"] = os.path.join(tempfile.mkdtemp(), "test.db")
from app import app

app.config["TESTING"] = True
results = []
def check(name, cond, detail=""):
    results.append((name, bool(cond))); print(("PASS " if cond else "FAIL ") + name + (f"  [{detail}]" if not cond and detail else ""))

def token(c, path="/login"):
    return re.search(r'name="csrf-token" content="([^"]+)"', c.get(path).get_data(as_text=True)).group(1)

PROFILE = dict(gender="Male", SeniorCitizen=0, Partner="No", Dependents="No", tenure=3, InternetService="Fiber optic", OnlineSecurity="No",
               TechSupport="No", Contract="Month-to-month", PaperlessBilling="Yes", PaymentMethod="Electronic check", MonthlyCharges=90)
SAFE = dict(PROFILE, Partner="Yes", Dependents="Yes", tenure=60, InternetService="DSL", OnlineSecurity="Yes", TechSupport="Yes", Contract="Two year", PaperlessBilling="No", PaymentMethod="Credit card (automatic)", MonthlyCharges=45)

c = app.test_client()
# public pages and security
for p in ["/", "/docs", "/contact", "/privacy", "/terms", "/login", "/register", "/healthz", "/robots.txt"]:
    check(f"public page {p}", c.get(p).status_code == 200)
r = c.get("/"); h = r.headers
check("security headers", h.get("X-Frame-Options") == "DENY" and "default-src" in h.get("Content-Security-Policy", "") and h.get("X-Content-Type-Options") == "nosniff")
check("landing has no college wording", not re.search(r"universit|jecrc|major project|bca", r.get_data(as_text=True), re.I))
check("404 page", c.get("/nope").status_code == 404)
check("app requires login (redirect)", c.get("/app").status_code == 302 and "/login" in c.get("/app").headers["Location"])
check("api requires login (401)", c.get("/api/overview").status_code == 401)
check("POST without CSRF rejected", c.post("/login", data={"email": "a@b.co", "password": "x"}).status_code == 400)

# registration and login
t = token(c, "/register")
check("register validation (short password)", b"at least 8" in c.post("/register", data={"csrf_token": t, "name": "Ann Lee", "email": "ann@example.com", "password": "short"}).data)
r = c.post("/register", data={"csrf_token": t, "name": "Ann Lee", "email": "ann@example.com", "password": "correct-horse"})
check("register succeeds and signs in", r.status_code == 302 and c.get("/app").status_code == 200)
dup = app.test_client(); check("duplicate email rejected", b"already exists" in dup.post("/register", data={"csrf_token": token(dup, "/register"), "name": "X Y", "email": "ann@example.com", "password": "correct-horse"}).data)
for p in ["/app", "/app/predict", "/app/batch", "/app/customers", "/app/history", "/app/model", "/app/settings"]:
    check(f"app page {p}", c.get(p).status_code == 200)
tok = token(c, "/app")
H = {"X-CSRF-Token": tok}

# API
r = c.get("/api/overview"); j = r.get_json()
check("overview data", r.status_code == 200 and j["stats"]["total"] > 0 and "revenue_at_risk" in j["stats"])
check("model data", c.get("/api/model").get_json()["best_model"])
r = c.post("/api/predict", json=PROFILE, headers=H); j = r.get_json()
check("predict high-risk", r.status_code == 200 and j["risk"] == "High" and j["explanation"] and j["scenarios"] and j["advice"], j)
check("explanation flags contract and tenure", {"Contract type", "Time with company"} <= {x["feature"] for x in j["explanation"]})
check("scenarios reduce risk", all(s["delta"] < 0 for s in j["scenarios"][:1]))
check("predict low-risk", c.post("/api/predict", json=SAFE, headers=H).get_json()["risk"] == "Low")
check("predict without CSRF rejected", c.post("/api/predict", json=PROFILE).status_code == 400)
check("predict invalid input", c.post("/api/predict", json={"gender": "x"}, headers=H).status_code == 400)
check("predict out-of-range tenure", c.post("/api/predict", json=dict(PROFILE, tenure=999), headers=H).status_code == 400)
c.post("/api/predict?save=1", json=PROFILE, headers=H)
hist = c.get("/api/history").get_json()
check("history saved", len(hist["predictions"]) == 1 and hist["predictions"][0]["risk"] == "High")
r = c.get("/api/customers?risk=High&sort=probability"); j = r.get_json()
check("customers watchlist", j["total"] > 0 and j["rows"][0]["probability"] >= j["rows"][-1]["probability"] and len(j["rows"]) == 15)
check("customers search + paging", c.get("/api/customers?q=fiber&page=2").get_json()["page"] == 2)
check("customer detail", c.get("/api/customers/1").get_json()["id"] == 1 and c.get("/api/customers/999999").status_code == 404)

# batch
sample = c.get("/api/sample-csv").data
r = c.post("/api/batch", data={"file": (io.BytesIO(sample), "s.csv")}, headers=H); j = r.get_json()
check("batch analysis", r.status_code == 200 and j["summary"]["total"] == 25 and j["analysis_id"], j)
check("batch wrong columns", "Missing columns" in c.post("/api/batch", data={"file": (io.BytesIO(b"a,b\n1,2"), "a.csv")}, headers=H).get_json()["error"])
check("batch wrong type", c.post("/api/batch", data={"file": (io.BytesIO(b"x"), "a.txt")}, headers=H).status_code == 400)
check("batch no file", c.post("/api/batch", data={}, headers=H).status_code == 400)
check("batch non-numeric", c.post("/api/batch", data={"file": (io.BytesIO(sample.replace(b",3,", b",abc,", 1) if b",3," in sample else b"x"), "s.csv")}, headers=H).status_code in (200, 400))
a = c.get(f"/api/analyses/{j['analysis_id']}"); check("reopen saved analysis", a.status_code == 200 and len(a.get_json()["rows"]) == 25)

# settings, API key, public API
check("update profile", c.post("/api/settings/profile", json={"name": "Ann L."}, headers=H).get_json()["name"] == "Ann L.")
check("wrong current password rejected", c.post("/api/settings/password", json={"current": "bad", "new": "another-long-pass"}, headers=H).status_code == 400)
check("change password", c.post("/api/settings/password", json={"current": "correct-horse", "new": "another-long-pass"}, headers=H).status_code == 200)
key = c.post("/api/settings/apikey", headers=H).get_json()["key"]
check("api key issued", key.startswith("cn_live_"))
anon = app.test_client()
check("v1 predict without key", anon.post("/api/v1/predict", json=PROFILE).status_code == 401)
check("v1 predict bad key", anon.post("/api/v1/predict", json=PROFILE, headers={"Authorization": "Bearer nope"}).status_code == 401)
r = anon.post("/api/v1/predict?explain=1", json=PROFILE, headers={"Authorization": "Bearer " + key}); check("v1 predict with key", r.status_code == 200 and r.get_json()["risk"] == "High" and "explanation" in r.get_json())
check("v1 predict invalid", anon.post("/api/v1/predict", json={"x": 1}, headers={"Authorization": "Bearer " + key}).status_code == 422)
c.delete("/api/settings/apikey", headers=H)
check("revoked key stops working", anon.post("/api/v1/predict", json=PROFILE, headers={"Authorization": "Bearer " + key}).status_code == 401)

# logout / login / rate limit / open redirect
c.post("/logout", data={"csrf_token": tok}); check("logout", c.get("/app").status_code == 302)
c2 = app.test_client(); t2 = token(c2)
r = c2.post("/login?next=//evil.com", data={"csrf_token": t2, "email": "ann@example.com", "password": "another-long-pass"})
check("login works, no open redirect", r.status_code == 302 and "evil.com" not in r.headers["Location"])
c3 = app.test_client(); t3 = token(c3)
check("wrong password rejected", b"Incorrect" in c3.post("/login", data={"csrf_token": t3, "email": "ann@example.com", "password": "nope"}).data)
for _ in range(9): last = c3.post("/login", data={"csrf_token": t3, "email": "ann@example.com", "password": "nope"})
check("login rate limit", b"Too many" in last.data)

# contact form
c4 = app.test_client(); t4 = token(c4, "/contact")
check("contact form saves", b"received" in c4.post("/contact", data={"csrf_token": t4, "name": "Bob Ray", "email": "bob@example.com", "message": "Hello there, great product."}).data)
check("contact honeypot", b"received" not in c4.post("/contact", data={"csrf_token": t4, "name": "Bot", "email": "b@x.com", "message": "spam spam spam spam", "website": "x"}, follow_redirects=True).data)

# demo account
d = app.test_client(); td = token(d)
check("demo login", d.post("/demo", data={"csrf_token": td}).status_code == 302 and d.get("/app").status_code == 200)
tdd = token(d, "/app"); HD = {"X-CSRF-Token": tdd}
d.post("/api/predict?save=1", json=PROFILE, headers=HD)
check("demo does not store history", d.get("/api/history").get_json()["predictions"] == [])
check("demo cannot change settings", d.post("/api/settings/apikey", headers=HD).status_code == 403)

# delete account
c2h = {"X-CSRF-Token": token(c2, "/app")}
check("delete account wrong password", c2.delete("/api/account", json={"password": "bad"}, headers=c2h).status_code == 400)
check("delete account", c2.delete("/api/account", json={"password": "another-long-pass"}, headers=c2h).status_code == 200)
c5 = app.test_client(); t5 = token(c5)
r5 = c5.post("/login", data={"csrf_token": t5, "email": "ann@example.com", "password": "another-long-pass"})
check("deleted user cannot sign in", r5.status_code == 200 and c5.get("/app").status_code == 302)

ok = sum(1 for _, p in results if p); print(f"\n{ok} of {len(results)} checks passed")
sys.exit(0 if ok == len(results) else 1)
