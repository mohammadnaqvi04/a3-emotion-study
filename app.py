import csv
import hmac
import io
import json
import os
import random
import secrets
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path

from flask import Flask, Response, abort, g, redirect, render_template, request, url_for

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "study_dataset.csv"
DB_PATH = Path(os.environ.get("DB_PATH", BASE_DIR / "data" / "study.db"))
N_TRIALS = int(os.environ.get("TRIALS_PER_PARTICIPANT", "20"))
AI_MODE = os.environ.get("AI_MODE", "cached")


def _admin_key():
    if os.environ.get("ADMIN_KEY"):
        return os.environ["ADMIN_KEY"]
    key_file = DB_PATH.parent / ".admin_key"
    if not key_file.exists():
        key_file.parent.mkdir(parents=True, exist_ok=True)
        key_file.write_text(secrets.token_urlsafe(12))
    return key_file.read_text().strip()


ADMIN_KEY = _admin_key()
FAILS_TO_TERMINATE = 2
CHECK_ANSWER = "surprise"

LABELS = ["anger", "disgust", "fear", "joy", "sadness", "surprise", "neutral"]
DEFINITIONS = {
    "anger": "includes annoyance and disapproval",
    "disgust": "revulsion or strong distaste",
    "fear": "includes nervousness and worry",
    "joy": "includes amusement, approval, gratitude, love, admiration, optimism, caring, excitement",
    "sadness": "includes disappointment, embarrassment, grief, remorse",
    "surprise": "includes realization, confusion, curiosity",
    "neutral": "no clear emotion",
}
CONDITIONS = {"baseline": "Without AI", "ai": "With AI"}

app = Flask(__name__)
app.config["TEMPLATES_AUTO_RELOAD"] = False


def load_trials():
    trials = {}
    with open(DATA_PATH, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            tid = int(row["trial_id"])
            trials[tid] = {
                "trial_id": tid,
                "text": row["text"],
                "gold": row["gold_label"],
                "probs": {lab: float(row[f"p_{lab}"]) for lab in LABELS},
            }
    return trials


TRIALS = load_trials()


class CachedAI:
    source = "cached"

    def predict(self, trial_id):
        probs = TRIALS[trial_id]["probs"]
        return _shape(probs, self.source)


class LiveAI:
    source = "live"

    def __init__(self):
        src = os.environ.get("A2_SRC", str(BASE_DIR.parent.parent / "A2_submission" / "src"))
        sys.path.insert(0, src)
        from predict import EmotionModel  # imported lazily, torch is only needed in live mode
        self.model = EmotionModel()
        self.fallback = CachedAI()

    def predict(self, trial_id):
        try:
            p = self.model.predict_proba([TRIALS[trial_id]["text"]])[0]
            return _shape({lab: float(p[i]) for i, lab in enumerate(LABELS)}, self.source)
        except Exception:
            out = self.fallback.predict(trial_id)
            out["source"] = "cached_fallback"
            return out


def _shape(probs, source):
    dist = sorted(probs.items(), key=lambda kv: -kv[1])
    return {"label": dist[0][0], "conf": dist[0][1], "dist": dist, "source": source}


AI = LiveAI() if AI_MODE == "live" else CachedAI()


def get_db():
    if "db" not in g:
        g.db = sqlite3.connect(DB_PATH, timeout=15)
        g.db.row_factory = sqlite3.Row
    return g.db


@app.teardown_appcontext
def close_db(exc=None):
    db = g.pop("db", None)
    if db is not None:
        db.close()


def init_db():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(DB_PATH) as db:
        db.execute("PRAGMA journal_mode=WAL")
        db.executescript(
            """
            CREATE TABLE IF NOT EXISTS participants (
                pid TEXT PRIMARY KEY,
                participant_key TEXT NOT NULL,
                name TEXT NOT NULL,
                condition TEXT NOT NULL,
                status TEXT NOT NULL,
                n_items INTEGER NOT NULL,
                order_json TEXT NOT NULL,
                started_at TEXT NOT NULL,
                completed_at TEXT,
                user_agent TEXT,
                q_mental_effort INTEGER,
                q_confidence INTEGER,
                q_ai_helpful INTEGER,
                q_ai_reliance INTEGER,
                comment TEXT
            );
            CREATE TABLE IF NOT EXISTS responses (
                pid TEXT NOT NULL,
                position INTEGER NOT NULL,
                trial_id INTEGER,
                is_check INTEGER NOT NULL,
                shown_at TEXT NOT NULL,
                answered_at TEXT,
                answer TEXT,
                correct INTEGER,
                rt_ms INTEGER,
                ai_label TEXT,
                ai_confidence REAL,
                ai_probs_json TEXT,
                ai_source TEXT,
                ai_correct INTEGER,
                followed_ai INTEGER,
                PRIMARY KEY (pid, position)
            );
            """
        )


def now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def build_order(participant_key, condition):
    db = get_db()
    seen = {
        r["trial_id"]
        for r in db.execute(
            """SELECT r.trial_id FROM responses r JOIN participants p ON p.pid = r.pid
               WHERE p.participant_key = ? AND r.trial_id IS NOT NULL""",
            (participant_key,),
        )
    }
    pool = [t for t in TRIALS if t not in seen]
    if len(pool) < N_TRIALS:
        pool = list(TRIALS)
    chosen = random.sample(pool, N_TRIALS)
    items = [{"trial_id": t, "check": False} for t in chosen]
    half = len(items) // 2
    first = random.randint(2, max(2, half))
    second = random.randint(half + 2, len(items))
    for pos in sorted([first, second], reverse=True):
        items.insert(pos, {"trial_id": None, "check": True})
    return items


def get_participant(pid):
    row = get_db().execute("SELECT * FROM participants WHERE pid = ?", (pid,)).fetchone()
    if row is None:
        abort(404)
    return row


def answered_count(pid):
    return get_db().execute(
        "SELECT COUNT(*) FROM responses WHERE pid = ? AND answered_at IS NOT NULL", (pid,)
    ).fetchone()[0]


def failed_checks(pid):
    return get_db().execute(
        "SELECT COUNT(*) FROM responses WHERE pid = ? AND is_check = 1 AND answered_at IS NOT NULL AND correct = 0",
        (pid,),
    ).fetchone()[0]


@app.route("/")
def index():
    return render_template("index.html", conditions=CONDITIONS, n_items=N_TRIALS + 2)


@app.route("/<condition>")
def start_page(condition):
    if condition not in CONDITIONS:
        abort(404)
    return render_template("start.html", condition=condition, labels=LABELS, defs=DEFINITIONS,
                           n_items=N_TRIALS + 2, error=request.args.get("error"))


@app.route("/<condition>/start", methods=["POST"])
def start(condition):
    if condition not in CONDITIONS:
        abort(404)
    name = request.form.get("name", "").strip()[:80]
    key = request.form.get("uniqname", "").strip().lower()[:40]
    if not name or not key:
        return redirect(url_for("start_page", condition=condition, error="Please enter your name and uniqname."))
    items = build_order(key, condition)
    pid = secrets.token_urlsafe(6)
    get_db().execute(
        """INSERT INTO participants (pid, participant_key, name, condition, status, n_items, order_json, started_at, user_agent)
           VALUES (?, ?, ?, ?, 'in_progress', ?, ?, ?, ?)""",
        (pid, key, name, condition, len(items), json.dumps(items), now(), (request.user_agent.string or "")[:300]),
    )
    get_db().commit()
    return redirect(url_for("trial", pid=pid, pos=0))


@app.route("/s/<pid>/<int:pos>", methods=["GET", "POST"])
def trial(pid, pos):
    p = get_participant(pid)
    if p["status"] == "terminated":
        return redirect(url_for("terminated", pid=pid))
    if p["status"] == "completed":
        return redirect(url_for("done", pid=pid))
    items = json.loads(p["order_json"])
    n_done = answered_count(pid)
    if n_done >= len(items):
        return redirect(url_for("survey", pid=pid))
    if pos != n_done:
        return redirect(url_for("trial", pid=pid, pos=n_done))

    item = items[pos]
    db = get_db()

    if request.method == "POST":
        answer = request.form.get("emotion", "")
        if answer not in LABELS:
            return redirect(url_for("trial", pid=pid, pos=pos))
        try:
            rt_ms = max(0, min(int(float(request.form.get("rt_ms", "0"))), 3_600_000))
        except ValueError:
            rt_ms = 0
        row = db.execute("SELECT * FROM responses WHERE pid = ? AND position = ?", (pid, pos)).fetchone()
        if row is None:
            return redirect(url_for("trial", pid=pid, pos=pos))
        if row["answered_at"] is None:
            if item["check"]:
                correct, ai_correct, followed = int(answer == CHECK_ANSWER), None, None
            else:
                gold = TRIALS[item["trial_id"]]["gold"]
                correct = int(answer == gold)
                ai_correct = int(row["ai_label"] == gold) if row["ai_label"] else None
                followed = int(answer == row["ai_label"]) if row["ai_label"] else None
            db.execute(
                """UPDATE responses SET answered_at = ?, answer = ?, correct = ?, rt_ms = ?, ai_correct = ?, followed_ai = ?
                   WHERE pid = ? AND position = ?""",
                (now(), answer, correct, rt_ms, ai_correct, followed, pid, pos),
            )
            db.commit()
        if failed_checks(pid) >= FAILS_TO_TERMINATE:
            db.execute("UPDATE participants SET status = 'terminated' WHERE pid = ?", (pid,))
            db.commit()
            return redirect(url_for("terminated", pid=pid))
        return redirect(url_for("trial", pid=pid, pos=pos + 1))

    row = db.execute("SELECT * FROM responses WHERE pid = ? AND position = ?", (pid, pos)).fetchone()
    pred = None
    if row is None:
        ai_label = ai_conf = ai_probs = ai_source = None
        if p["condition"] == "ai" and not item["check"]:
            pred = AI.predict(item["trial_id"])
            ai_label, ai_conf, ai_source = pred["label"], pred["conf"], pred["source"]
            ai_probs = json.dumps(dict(pred["dist"]))
        db.execute(
            """INSERT INTO responses (pid, position, trial_id, is_check, shown_at, ai_label, ai_confidence, ai_probs_json, ai_source)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (pid, pos, item["trial_id"], int(item["check"]), now(), ai_label, ai_conf, ai_probs, ai_source),
        )
        db.commit()
    elif row["ai_probs_json"]:
        probs = json.loads(row["ai_probs_json"])
        pred = _shape(probs, row["ai_source"])

    if item["check"]:
        text = ("ATTENTION CHECK. This is not a real comment. To show you are reading, "
                "select “Surprise” below, whatever else you think.")
    else:
        text = TRIALS[item["trial_id"]]["text"]
    return render_template("trial.html", pid=pid, pos=pos, n_items=len(items), text=text, is_check=item["check"],
                           pred=pred, show_ai=p["condition"] == "ai", labels=LABELS, defs=DEFINITIONS,
                           condition=p["condition"])


@app.route("/s/<pid>/survey", methods=["GET", "POST"])
def survey(pid):
    p = get_participant(pid)
    if p["status"] == "terminated":
        return redirect(url_for("terminated", pid=pid))
    if p["status"] == "completed":
        return redirect(url_for("done", pid=pid))
    if answered_count(pid) < p["n_items"]:
        return redirect(url_for("trial", pid=pid, pos=answered_count(pid)))
    is_ai = p["condition"] == "ai"
    if request.method == "POST":
        def likert(name):
            try:
                v = int(request.form.get(name, ""))
            except ValueError:
                return None
            return v if 1 <= v <= 7 else None
        effort, conf = likert("q_mental_effort"), likert("q_confidence")
        helpful, reliance = (likert("q_ai_helpful"), likert("q_ai_reliance")) if is_ai else (None, None)
        missing = effort is None or conf is None or (is_ai and (helpful is None or reliance is None))
        if missing:
            return render_template("survey.html", pid=pid, is_ai=is_ai, error="Please answer every rating question.")
        get_db().execute(
            """UPDATE participants SET status = 'completed', completed_at = ?, q_mental_effort = ?, q_confidence = ?,
               q_ai_helpful = ?, q_ai_reliance = ?, comment = ? WHERE pid = ?""",
            (now(), effort, conf, helpful, reliance, request.form.get("comment", "").strip()[:2000], pid),
        )
        get_db().commit()
        return redirect(url_for("done", pid=pid))
    return render_template("survey.html", pid=pid, is_ai=is_ai, error=None)


@app.route("/s/<pid>/done")
def done(pid):
    p = get_participant(pid)
    return render_template("done.html", p=p, condition_name=CONDITIONS[p["condition"]])


@app.route("/s/<pid>/terminated")
def terminated(pid):
    p = get_participant(pid)
    return render_template("terminated.html", condition=p["condition"])


def require_key():
    if not hmac.compare_digest(request.args.get("key", ""), ADMIN_KEY):
        abort(403)


@app.route("/admin/status")
def admin_status():
    require_key()
    db = get_db()
    rows = db.execute(
        "SELECT condition, status, COUNT(*) AS n FROM participants GROUP BY condition, status ORDER BY condition, status"
    ).fetchall()
    return {"counts": [dict(r) for r in rows], "trials_per_participant": N_TRIALS, "ai_mode": AI_MODE}


def _csv_response(rows, name):
    buf = io.StringIO()
    if rows:
        w = csv.DictWriter(buf, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    return Response(buf.getvalue(), mimetype="text/csv",
                    headers={"Content-Disposition": f"attachment; filename={name}"})


@app.route("/admin/participants.csv")
def admin_participants():
    require_key()
    rows = [dict(r) for r in get_db().execute("SELECT * FROM participants ORDER BY started_at")]
    for r in rows:
        r.pop("order_json", None)
    return _csv_response(rows, "participants.csv")


@app.route("/admin/responses.csv")
def admin_responses():
    require_key()
    rows = [dict(r) for r in get_db().execute(
        """SELECT p.participant_key, p.name, p.condition, p.status, r.*
           FROM responses r JOIN participants p ON p.pid = r.pid ORDER BY p.started_at, r.pid, r.position"""
    )]
    for r in rows:
        r["gold_label"] = TRIALS[r["trial_id"]]["gold"] if r["trial_id"] else ""
    return _csv_response(rows, "responses.csv")


init_db()

if __name__ == "__main__":
    print(f"\nAdmin key (needed for /admin/* ?key=...): {ADMIN_KEY}\n")
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", "5100")), debug=False)
