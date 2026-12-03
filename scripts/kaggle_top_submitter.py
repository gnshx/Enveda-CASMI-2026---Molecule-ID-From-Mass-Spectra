#!/usr/bin/env python3
import json
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KAGGLE_BIN = str(ROOT / ".venv" / "bin" / "kaggle")
COMPETITION = "enveda-CASMI26-molecule-id-mass-spectra"
OUT_JSON = ROOT / "experiments" / "kaggle_top_pipelines_scores.json"

TARGETS = [
    {
        "name": "koushik_v80",
        "dir": str(ROOT / "deploy_kernel_koushik_v80"),
        "slug": "nukaladevisaiganesh/casmi26-koushik-v80-repro",
        "label": "Public baseline repro: koushikrudra/lb-0-511-casmi-v80 v1",
        "already_pushed": True,
    },
    {
        "name": "jiyuhao_v168",
        "dir": str(ROOT / "deploy_kernel_jiyuhao_v168"),
        "slug": "nukaladevisaiganesh/casmi26-jiyuhao-v168-kmax1-npf-repro",
        "label": "Public baseline repro: jiyuhao1213/casmi26-v168-kmax1-npf v1",
        "already_pushed": True,
    },
    {
        "name": "lucifer_ionwraith",
        "dir": str(ROOT / "deploy_kernel_ionwraith"),
        "slug": "nukaladevisaiganesh/casmi26-ionwraith-v11-repro",
        "label": "Public baseline repro: lucifer19/ionwraith-v11-evidence-guided-molecule-id v23",
        "already_pushed": False,
    },
    {
        "name": "kozykappa_0511",
        "dir": str(ROOT / "deploy_kernel_kozykappa_0511"),
        "slug": "nukaladevisaiganesh/casmi26-kozykappa-0511-repro",
        "label": "Public baseline repro: kozykappa/casmi26-from-0-501-to-0-511-npx-e180x-vt v9",
        "already_pushed": False,
    },
]


def make_env():
    env = os.environ.copy()
    tok = Path.home() / ".kaggle" / "access_token"
    if tok.is_file():
        env["KAGGLE_API_TOKEN"] = tok.read_text().strip()
    return env


def run_cli(args, env, timeout=120):
    r = subprocess.run([KAGGLE_BIN] + args, cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=timeout)
    return r.returncode, (r.stdout + " " + r.stderr).strip()


def get_api(env):
    os.environ["KAGGLE_API_TOKEN"] = env.get("KAGGLE_API_TOKEN", "")
    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi()
    api.authenticate()
    return api


def get_kernel_version(slug, env):
    from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelRequest
    api = get_api(env)
    client = api.build_kaggle_client()
    req = ApiGetKernelRequest()
    req.user_name, req.kernel_slug = slug.split("/", 1)
    res = client.kernels.kernels_api_client.get_kernel(req)
    ver = getattr(res.metadata, "current_version_number", getattr(res.metadata, "currentVersionNumber", None))
    return int(ver)


def log(msg):
    ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def save_results(res):
    OUT_JSON.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")


def main():
    env = make_env()
    results = json.loads(OUT_JSON.read_text()) if OUT_JSON.is_file() else {}

    active = []
    for item in TARGETS:
        name = item["name"]
        if name in results and results[name].get("status") == "COMPLETE":
            sc = results[name].get("public_score")
            log(f"{name}: already COMPLETE (score={sc})")
            continue
        if item["already_pushed"]:
            results.setdefault(name, {"slug": item["slug"], "status": "kernel_running"})
            active.append(item)
        else:
            results.setdefault(name, {"slug": item["slug"], "status": "queued"})
    save_results(results)

    while active or any(results.get(t["name"], {}).get("status") == "queued" for t in TARGETS):
        for item in TARGETS:
            if len(active) >= 2:
                break
            name = item["name"]
            if results.get(name, {}).get("status") == "queued":
                rc, out = run_cli(["kernels", "push", "-p", item["dir"]], env)
                log(f"[{name}] push rc={rc}: {out[:180]}")
                if rc == 0:
                    results[name] = {"slug": item["slug"], "status": "kernel_running"}
                    save_results(results)
                    active.append(item)
                elif "maximum batch gpu" in out.lower():
                    break
                else:
                    results[name] = {"slug": item["slug"], "status": "push_error", "error": out}
                    save_results(results)

        if not active:
            break

        time.sleep(30)
        still_active = []
        for item in active:
            name = item["name"]
            rc, st = run_cli(["kernels", "status", item["slug"]], env)
            low = st.lower()
            log(f"[{name}] kernel status: {st[:160]}")
            if "complete" in low and "error" not in low:
                try:
                    ver = get_kernel_version(item["slug"], env)
                except Exception as exc:
                    ver = 1
                    log(f"[{name}] version lookup fallback 1 ({exc!r})")
                rc2, sub_out = run_cli(
                    ["competitions", "submit", "-c", COMPETITION, "-f", "submission.csv", "-k", item["slug"], "-v", str(ver), "-m", item["label"]],
                    env,
                )
                log(f"[{name}] submit v{ver} rc={rc2}: {sub_out[:200]}")
                results[name] = {
                    "slug": item["slug"],
                    "kernel_version": ver,
                    "label": item["label"],
                    "status": "submitted_hidden" if rc2 == 0 else "submit_error",
                    "submit_output": sub_out,
                }
                save_results(results)
            elif "error" in low or "failed" in low or "cancel" in low:
                results[name] = {"slug": item["slug"], "status": "kernel_error", "error": st}
                save_results(results)
            else:
                still_active.append(item)
        active = still_active

    pending_scores = [t for t in TARGETS if results.get(t["name"], {}).get("status") == "submitted_hidden"]
    deadline = time.time() + 14400
    while pending_scores and time.time() < deadline:
        time.sleep(60)
        try:
            api = get_api(env)
            subs = api.competition_submissions(COMPETITION)
        except Exception as exc:
            log(f"API poll error: {exc!r}")
            continue

        next_pending = []
        for item in pending_scores:
            name = item["name"]
            matched = None
            for s in subs[:15]:
                if (getattr(s, "description", "") or "") == item["label"]:
                    matched = s
                    break
            if matched:
                st_s = str(getattr(matched, "status", ""))
                ps = getattr(matched, "public_score", getattr(matched, "publicScore", None))
                ref = getattr(matched, "ref", None)
                log(f"[{name}] hidden-test status={st_s} publicScore={ps} ref={ref}")
                if "COMPLETE" in st_s.upper() or "ERROR" in st_s.upper():
                    results[name].update({
                        "status": "COMPLETE" if "COMPLETE" in st_s.upper() else "SUBMISSION_ERROR",
                        "ref": ref,
                        "public_score": ps,
                    })
                    save_results(results)
                else:
                    next_pending.append(item)
            else:
                next_pending.append(item)
        pending_scores = next_pending

    log("ALL DONE: " + json.dumps(results))


if __name__ == "__main__":
    main()
