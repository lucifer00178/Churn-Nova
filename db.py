"""SQLite helpers for Churn Nova."""
import os, sqlite3
from flask import g

SCHEMA = """
CREATE TABLE IF NOT EXISTS users(
  id INTEGER PRIMARY KEY AUTOINCREMENT, email TEXT UNIQUE NOT NULL, name TEXT NOT NULL, pw_hash TEXT NOT NULL,
  api_key_hash TEXT, api_key_prefix TEXT, is_demo INTEGER NOT NULL DEFAULT 0, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS predictions(
  id INTEGER PRIMARY KEY AUTOINCREMENT, user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP, inputs TEXT NOT NULL, probability REAL NOT NULL, risk TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS idx_pred_user ON predictions(user_id, id DESC);
CREATE TABLE IF NOT EXISTS analyses(
  id INTEGER PRIMARY KEY AUTOINCREMENT, user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP, filename TEXT, total INTEGER, high INTEGER, medium INTEGER, low INTEGER,
  avg REAL, rows TEXT);
CREATE INDEX IF NOT EXISTS idx_an_user ON analyses(user_id, id DESC);
CREATE TABLE IF NOT EXISTS messages(
  id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT, email TEXT, message TEXT, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP);
"""

def get_db():
    if "db" not in g:
        g.db = sqlite3.connect(g_path(), detect_types=sqlite3.PARSE_DECLTYPES)
        g.db.row_factory = sqlite3.Row
        g.db.execute("PRAGMA foreign_keys=ON")
    return g.db

_PATH = None
def g_path(): return _PATH

def close_db(e=None):
    d = g.pop("db", None)
    if d is not None: d.close()

def init_db(path):
    global _PATH
    _PATH = path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    c = sqlite3.connect(path); c.executescript(SCHEMA); c.commit(); c.close()
