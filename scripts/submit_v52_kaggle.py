#!/usr/bin/env python3
import json, os, subprocess, time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KAGGLE_BIN = str(ROOT / ".venv" / "bin" / "kaggle")
COMPETITION = "enveda-CASMI26-molecule-id-mass-spectra"
SLUG = "nukaladevisaiganesh/casmi26-v52-complementary-fusion"
LABEL = "V52: Complementary Stage Fusion (c19+c24 lock1) + Class-3-Safe VT0 (fill=[8,14], kmax=1)"
OUT_JSON = ROOT / "experiments" / "kaggle_v52_score.json"

env = os.environ.copy()
tok = Path.home() / ".kaggle" / "access_token"
if tok.is_file():
    env["KAGGLE_API_TOKEN"] = tok.read_text().strip()

def log(m):
    print(f"[{datetime.now(timezone.utc).strftime('%H:%M:%S')}] {m}", flush=True)

def save(d):
    OUT_JSON.write_text(json.dumps(d, indent=2) + "\n", encoding="utf-8")

state = {"slug": SLUG, "label": LABEL, "status": "kernel_running"}
save(state)

# 1. Wait for smoke commit to finish
deadline = time.time() + 7200
while time.time() < deadline:
    r = subprocess.run([KAGGLE_BIN, "kernels", "status", SLUG], env=env, capture_output=True, text=True, timeout=60)
    out = (r.stdout + " " + r.stderr).strip()
    log(f"kernel status: {out[:160]}")
    low = out.lower()
    if "complete" in low and "error" not in low:
        break
    if "error" in low or "failed" in low or "cancel" in low:
        state.update({"status": "kernel_error", "error": out})
        save(state)
        raise SystemExit(1)
    time.sleep(30)
else:
    state.update({"status": "kernel_timeout"})
    save(state)
    raise SystemExit(1)

# 2. Submit for hidden test evaluation
r2 = subprocess.run(
    [KAGGLE_BIN, "competitions", "submit", "-c", COMPETITION, "-f", "submission.csv", "-k", SLUG, "-v", "1", "-m", LABEL],
    cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=120,
)
sub_out = (r2.stdout + " " + r2.stderr).strip()
log(f"submit rc={r2.returncode}: {sub_out[:200]}")
state.update({"status": "submitted_hidden" if r2.returncode == 0 else "submit_error", "submit_output": sub_out})
save(state)
if r2.returncode != 0:
    raise SystemExit(1)

# 3. Poll until COMPLETE or ERROR
from kaggle.api.kaggle_api_extended import KaggleApi
os.environ["KAGGLE_API_TOKEN"] = env.get("KAGGLE_API_TOKEN", "")
api = KaggleApi()
api.authenticate()

poll_deadline = time.time() + 18000
while time.time() < poll_deadline:
    time.sleep(60)
    try:
        subs = api.competition_submissions(COMPETITION)
    except Exception as exc:
        log(f"poll err: {exc!r}")
        continue
    for s in subs[:15]:
        if (getattr(s, "description", "") or "") == LABEL:
            st = str(getattr(s, "status", ""))
            ps = getattr(s, "public_score", getattr(s, "publicScore", None))
            ref = getattr(s, "ref", None)
            log(f"V52 hidden-test status={st} publicScore={ps} ref={ref}")
            if "COMPLETE" in st.upper() or "ERROR" in st.upper():
                state.update({"status": "COMPLETE" if "COMPLETE" in st.upper() else "SUBMISSION_ERROR", "ref": ref, "public_score": ps})
                save(state)
                raise SystemExit(0)
            break
