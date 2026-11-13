"""The analysis of the 11 real sessions (C1-C3, S1-S8; C3 added 2026-11-12), written and tested on synthetic session
data before any real session exists (tests/test_final_analysis.py), then frozen with the spec.

THE NEURAL ACTIVITY IN THESE SESSIONS IS SIMULATED (an encoding model of monkey M's recordings
driven by my hand); the only participant is me (Willa). Both statements open the report.

    python -m analysis.final --blinded            # any time: per-code usability/exclusion summary
    python -m analysis.final --unblind            # once, after all 11 sessions are committed

Stages, in order:
  1. inventory   every directory under sessions/: complete (a scheduled session whose
                 session.json has an "end"), missing, aborted (a scheduled session's directory
                 without a complete session.json, not yet moved aside) or unknown (not in the
                 schedule). Every attempt of every session is listed with its status and, for an
                 aborted attempt, the reason from its abort.json (sessions/_aborted/, §5.5; the
                 only file read from an aborted attempt). Only complete scheduled sessions are
                 analyzed. pilot/ is refused (guards.check_not_pilot).
  2. integrity   per complete session, reported (never silently fixed): the run's tree was clean;
                 the block codes in the logs are the schedule's, in its order (reruns at the end);
                 every block completed; S1's fixed and adaptive decoders are the same model; S2-S8
                 load S1's fixed decoder unchanged; each session's recording day is the schedule's;
                 the sealed key matches its committed sha256.
  3. blinded     per session and block CODE: trial counts, exclusions, reruns, completion. No
                 outcome is broken down by condition before stage 4.
  4. unblinded   (--unblind; refused unless all 11 scheduled sessions are complete)
                 H11a and H11b in the modes the pre-freeze power decisions chose
                 (checks/power_decisions.json: confirmatory = verdict, estimation = estimates
                 and CIs only; unblinding is refused without it). H11a's verdict has no
                 stability arm (descriptive; Willa 2026-11-11). The frozen rules (analysis/rules.py, via
                 analysis/report.py): block bootstrap, runs of 4, sessions resampled; runs of 2
                 and 8 descriptive; the S8 - S1 learning check. Secondary outcomes per session x
                 condition and averaged over sessions: success rate, path efficiency, bits/s,
                 clutches per trial and clutch time per trial (J-20). H11b also reports bits/s
                 and path efficiency per decoder and the Spearman correlation of the two ranks.
Outputs (--out, default results/): analysis.json and report.md. Writing to this repo's results/
requires a clean tree; the output records git HEAD, the sha256 of every analysis file, and
whether the analysis code changed since the freeze commit (a change is an amendment, reported).
"""
import argparse
import hashlib
import json
import subprocess
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy import stats as _stats

from analysis import outcomes, report, rules
from sim import attempts, config, guards, logio, schedule

SESSIONS_DIR = config.ROOT / "sessions"
SCHEDULE_DIR = config.ROOT / "schedule"
RESULTS_DIR = config.ROOT / "results"
ANALYSIS_FILES = ("analysis/final.py", "analysis/report.py", "analysis/rules.py", "analysis/outcomes.py",
                  "sim/schedule.py", "sim/logio.py")
SECONDARY = ("success_rate", "path_eff", "bps", "clutches_per_trial", "clutch_time_s")
STATEMENT = ("**The neural activity in this experiment is simulated.** An encoding model fit to monkey M's "
             "recordings (DANDI 000688) turned my tracked hand velocity into synthetic spike counts every "
             "20 ms; a decoder read those counts and moved the cursor. Results are about decoders under this "
             "model's noise and drift, not about recorded neural activity. I (Willa) am the only "
             "participant; testing anyone else needs ethics approval.")


# ------------------------------------------------------------------ stage 1
def inventory(sessions_dir, sched):
    sessions_dir = Path(sessions_dir)
    guards.check_not_pilot(sessions_dir)
    names = [e["session"] for e in sched["sessions"]]
    inv = {"complete": [], "missing": [], "aborted": [], "unknown": []}
    present = {p.name: p for p in sessions_dir.iterdir() if p.is_dir()} if sessions_dir.exists() else {}
    for n in names:
        p = present.get(n)
        if p is None:
            inv["missing"].append(n)
            continue
        f = p / "session.json"
        rec = json.loads(f.read_text()) if f.exists() else {}
        (inv["complete"] if "end" in rec else inv["aborted"]).append(n)
    inv["unknown"] = sorted(set(present) - set(names) - {attempts.ABORTED, "_practice"})
    pp = sessions_dir / "_practice" / "practice.json"
    inv["pre_s1_practice"] = json.loads(pp.read_text()) if pp.exists() else None
    inv["attempts"] = {}
    for n in names:
        rows = [{"attempt": r["attempt"], "status": "aborted", "reason": r["reason"], "logged_at": r["logged_at"]}
                for r in attempts.aborted_attempts(sessions_dir, n)]
        if n in inv["complete"]:
            rec = json.loads((sessions_dir / n / "session.json").read_text())
            rows.append({"attempt": rec.get("attempt", 0), "status": "complete", "reason": None,
                         "logged_at": rec.get("end")})
        elif n in inv["aborted"]:
            rows.append({"attempt": len(rows), "status": "unfinished, not yet aborted", "reason": None,
                         "logged_at": None})
        if rows:
            inv["attempts"][n] = rows
    return inv


# ------------------------------------------------------------------ stage 2
def integrity(sessions_dir, schedule_dir, sched, complete):
    problems, notes = [], {}
    try:
        kb = (Path(schedule_dir) / "key-sealed.json").read_bytes()
        key_ok = hashlib.sha256(kb).hexdigest() == sched["key_sha256"]
    except FileNotFoundError:
        key_ok = None
    if key_ok is False:
        problems.append("sealed key does not match the committed sha256")
    fixed_fp = None
    for e in sched["sessions"]:
        name = e["session"]
        if name not in complete:
            continue
        sdir = Path(sessions_dir) / name
        rec = json.loads((sdir / "session.json").read_text())
        notes[name] = {"git_head": rec.get("git_head"), "start": rec.get("start"), "end": rec.get("end"),
                       "attempt": rec.get("attempt", 0)}
        n_ab = len(attempts.aborted_attempts(sessions_dir, name))
        if rec.get("attempt", 0) != n_ab:
            problems.append(f"{name}: completed attempt {rec.get('attempt', 0)} but {n_ab} aborted attempts on record")
        if n_ab > attempts.MAX_REDOS:
            problems.append(f"{name}: {n_ab} aborted attempts exceed the cap of {attempts.MAX_REDOS} redos")
        if rec.get("git_dirty"):
            problems.append(f"{name}: run from a dirty tree ({len(rec['git_dirty'])} paths)")
        if rec.get("day") != e["day"]:
            problems.append(f"{name}: recording day {rec.get('day')} != schedule {e['day']}")
        codes, reruns = [], []
        for p in sorted(sdir.glob("*_block_*.json")):
            meta = json.loads(p.read_text())["meta"]
            (reruns if meta.get("rerun_of") else codes).append(meta["code"])
            if not meta.get("completed", False):
                problems.append(f"{name}: block {p.stem} did not complete ({meta.get('aborted', 'unknown')})")
        if codes != list(e["blocks"]):
            problems.append(f"{name}: block codes {codes} != schedule {e['blocks']}")
        notes[name]["reruns"] = reruns
        if e["kind"] == "h11a":
            ff, af = rec.get("fixed_fingerprint"), rec.get("adaptive_fingerprint")
            if name == "S1":
                fixed_fp = ff
                if ff != af:
                    problems.append("S1: fixed and adaptive decoders differ (they are fit on the same block)")
            elif fixed_fp is not None and ff != fixed_fp:
                problems.append(f"{name}: fixed decoder {ff} != S1's {fixed_fp}")
    return {"sealed_key_matches": key_ok, "problems": problems, "sessions": notes}


# ------------------------------------------------------------------ stage 3
def blinded(sessions_dir, sched, complete):
    """Every block attempt, including first attempts replaced by a rerun (marked "replaced")."""
    out = {}
    for e in sched["sessions"]:
        if e["session"] not in complete:
            continue
        sdir = Path(sessions_dir) / e["session"]
        analyzed = set(report.session_blocks(sdir))
        rows = {}
        for p in sorted(sdir.glob("*_block_*.json")):
            doc, arrays = logio.load_block(p)
            tr = outcomes.trial_outcomes(doc, arrays)
            rows[p.stem] = {"code": doc["meta"]["code"], "rerun_of": doc["meta"].get("rerun_of"),
                            "replaced": p.stem not in analyzed, "completed": doc["meta"].get("completed"),
                            "n_trials": len(tr), "n_excluded": int(sum(r["excluded"] for r in tr)),
                            **report.block_timing(arrays)}
        out[e["session"]] = rows
    return out


# ------------------------------------------------------------------ stage 4
def secondary(per_session, sched, kind, conditions, sessions=None):
    """Mean over sessions of each per-session secondary outcome, per condition."""
    out = {}
    for c in conditions:
        vals = {k: [] for k in SECONDARY}
        for e in sched["sessions"]:
            if e["kind"] != kind or (sessions and e["session"] not in sessions):
                continue
            s = per_session[e["session"]].get(c, {})
            for k in SECONDARY:
                if k in s and np.isfinite(s[k]):
                    vals[k].append(s[k])
        out[c] = {k: (float(np.mean(v)) if v else None) for k, v in vals.items()}
        out[c]["n_sessions"] = len(vals["success_rate"])
    return out


POWER_DECISIONS = config.ROOT / "checks" / "power_decisions.json"


def load_modes(path=None):
    """The pre-freeze power decisions' modes; refuses when missing or still pending. The path is
    resolved at call time (default POWER_DECISIONS), so it can be redirected in tests."""
    path = POWER_DECISIONS if path is None else path
    if not Path(path).exists():
        raise SystemExit(f"unblinding refused: {path} (the pre-freeze power decisions) is missing")
    d = json.loads(Path(path).read_text())
    modes = {h: d.get(h, {}).get("mode") for h in ("H11a", "H11b")}
    if any(m not in rules.MODES for m in modes.values()):
        raise SystemExit(f"unblinding refused: power decisions incomplete: {modes}")
    return modes


# ------------------------------------------------------------------ small-sample t intervals
# Pre-freeze amendment (Willa 2026-11-12, decision log b18d37b): reported beside the registered
# bootstrap intervals, never used by a verdict.
H11B_DECODERS = ("Wiener", "Kalman", "GRU")          # as in analysis/report.py
H11B_BOOT_SCOPE = ("bootstrap CIs are conditional on the C sessions (C1-C3): within-session uncertainty only "
                   "(three sessions are not a sample of sessions)")


def t_mean_interval(d, level=0.95):
    """t interval for the mean of session-level values d: mean +- t_{df} sd/sqrt(n), df = n - 1."""
    d = np.asarray(d, float)
    n, m = len(d), float(np.mean(d))
    out = {"method": "t on session-level differences", "estimate": m, "n_sessions": n, "df": n - 1}
    if n < 2:
        return {**out, "se": None, "t_crit": None, "ci95": [float("nan"), float("nan")]}
    se = float(d.std(ddof=1) / np.sqrt(n))
    q = float(_stats.t.ppf(0.5 + level / 2, n - 1))
    return {**out, "se": se, "t_crit": q, "ci95": [m - q * se, m + q * se]}


def t_slope_interval(x, y, level=0.95):
    """OLS slope of y on x with a t interval from the residual variance, df = n - 2."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    n = len(x)
    xc = x - x.mean()
    sxx = float((xc ** 2).sum())
    b = float((xc * (y - y.mean())).sum() / sxx)
    resid = y - y.mean() - b * xc
    df = n - 2
    se = float(np.sqrt((resid ** 2).sum() / df / sxx))
    q = float(_stats.t.ppf(0.5 + level / 2, df))
    return {"method": "t on session-level slopes (OLS)", "estimate": b, "n_sessions": n, "df": df,
            "se": se, "t_crit": q, "ci95": [b - q * se, b + q * se]}


def h11a_t(sched, a):
    """Session-level t intervals for H11a: S1-S7 cell means (the same values the bootstrap's point
    estimates use) on x = log10(1 + day)."""
    days = [e["day"] for e in sched["sessions"] if e["kind"] == "h11a" and e["session"] != "S8"]
    x = np.log10(1 + np.asarray(days, float))
    yf, ya = np.asarray(a["cell_means_fixed"]), np.asarray(a["cell_means_adaptive"])
    if len(x) != len(yf):
        raise ValueError("H11a: schedule days and cell means differ in length")
    return {"fixed": t_slope_interval(x, yf), "adaptive": t_slope_interval(x, ya),
            "diff": t_slope_interval(x, yf - ya)}


def h11b_session_scores(sessions_dir, sched, per_session):
    """Per C session: offline R2 (held-out calibration bins, the registered statistic) and the
    closed-loop score (-mean log T) per decoder."""
    out = {}
    for e in sched["sessions"]:
        if e["kind"] != "h11b":
            continue
        z = np.load(Path(sessions_dir) / e["session"] / "02_offline.npz")
        out[e["session"]] = {
            "offline": {d: float(rules._r2_from(rules.offline_runs(z["y_true"], z[f"y_pred_{d}"], z["trial_of_bin"],
                                                                   rules.RUN_LEN).sum(0))) for d in H11B_DECODERS},
            "closed": {d: -per_session[e["session"]][d]["mean_log_t"] for d in H11B_DECODERS}}
    return out


def add_h11b_t(b, scores):
    b["bootstrap_scope"] = H11B_BOOT_SCOPE
    sess = sorted(scores)
    for q in b["pairs"]:
        x, y = q["pair"]
        q["t_offline"] = t_mean_interval([scores[s]["offline"][x] - scores[s]["offline"][y] for s in sess])
        q["t_closed"] = t_mean_interval([scores[s]["closed"][x] - scores[s]["closed"][y] for s in sess])
    b["session_scores"] = scores


def unblind(sessions_dir, schedule_dir, sched, n_boot=rules.N_BOOT, modes=None):
    res = report.unblinded(sessions_dir, schedule_dir, n_boot=n_boot, modes=modes)
    res["modes"] = modes
    ps = res["per_session"]
    res["secondary"] = {
        "H11a_sessions_1_7": secondary(ps, sched, "h11a", ("fixed", "adaptive"), [f"S{i}" for i in range(1, 8)]),
        "S8": {c: {k: ps["S8"][c].get(k) for k in SECONDARY} for c in ("fixed", "adaptive")} if "S8" in ps else None,
        "H11b": secondary(ps, sched, "h11b", ("Wiener", "Kalman", "GRU")),
    }
    if "H11a" in res:
        span = np.log10(1 + config.H11A_LATE_DAY)
        res["H11a"]["late_day"] = config.H11A_LATE_DAY
        res["H11a"]["fold_change_day0_to_late"] = {
            "fixed": float(np.exp(res["H11a"]["slope_fixed"] * span)),
            "adaptive": float(np.exp(res["H11a"]["slope_adaptive"] * span))}
        res["H11a"]["t_interval"] = h11a_t(sched, res["H11a"])          # amendment b18d37b
    if "H11b" in res:
        add_h11b_t(res["H11b"], h11b_session_scores(sessions_dir, sched, ps))   # amendment b18d37b
    return res


# ------------------------------------------------------------------ provenance and output
def provenance():
    head, dirty = logio.git_state()
    hashes = {f: hashlib.sha256((config.ROOT / f).read_bytes()).hexdigest() for f in ANALYSIS_FILES}
    changed = None
    if config.FREEZE_COMMIT:
        r = subprocess.run(["git", "-C", str(config.ROOT), "diff", "--quiet", config.FREEZE_COMMIT, "HEAD", "--",
                            *ANALYSIS_FILES])
        changed = r.returncode != 0
    return {"git_head": head, "git_dirty": dirty, "freeze_commit": config.FREEZE_COMMIT,
            "analysis_changed_since_freeze": changed, "analysis_sha256": hashes,
            "run_at": datetime.now().isoformat(timespec="seconds")}


def run(sessions_dir=SESSIONS_DIR, schedule_dir=SCHEDULE_DIR, out=RESULTS_DIR, unblind_now=False,
        n_boot=rules.N_BOOT, modes=None):
    """modes: tests pass them; otherwise they come from checks/power_decisions.json."""
    out = Path(out)
    prov = provenance()
    if out.resolve() == RESULTS_DIR.resolve():
        if prov["git_dirty"]:
            raise SystemExit("results/ is written from a clean tree only; commit first")
        # Willa 2026-11-12: dry-run / synthetic sessions never become real results
        if Path(sessions_dir).resolve() != SESSIONS_DIR.resolve() or Path(schedule_dir).resolve() != SCHEDULE_DIR.resolve():
            raise SystemExit(f"results/ is written only from {SESSIONS_DIR} and {SCHEDULE_DIR}; "
                             f"analyse {sessions_dir} into a scratch --out")
    sched = schedule.load(schedule_dir)
    inv = inventory(sessions_dir, sched)
    res = {"provenance": prov, "statement": STATEMENT, "inventory": inv,
           "integrity": integrity(sessions_dir, schedule_dir, sched, inv["complete"]),
           "blinded": blinded(sessions_dir, sched, inv["complete"])}
    if unblind_now:
        if inv["missing"] or inv["aborted"]:
            raise SystemExit(f"unblinding refused: sessions not complete: missing {inv['missing']}, "
                             f"aborted {inv['aborted']}")
        if res["integrity"]["sealed_key_matches"] is not True:
            raise SystemExit("unblinding refused: the sealed key is missing or does not match its hash")
        res["unblinded"] = unblind(sessions_dir, schedule_dir, sched, n_boot=n_boot, modes=modes or load_modes())
        res["n_boot"] = n_boot
    out.mkdir(parents=True, exist_ok=True)
    (out / "analysis.json").write_text(json.dumps(report._jsonable(res), indent=1, sort_keys=True))
    (out / "report.md").write_text(markdown(res))
    return res


def _timing_line(u, h):
    """Pre-registered timing sensitivity (Willa 2026-11-12): without the flagged blocks."""
    t = u.get("timing_sensitivity", {})
    head = f"Timing sensitivity (blocks with > {config.TIMING_FLAG_MISSED_TICKS} missed ticks excluded; primary includes them): "
    if not t.get("flagged_blocks"):
        return head + "no flagged block, identical to the primary."
    r = t.get(h) or {}
    if "not_computable" in t or "not_computable" in r:
        return head + f"not computable ({t.get('not_computable') or r.get('not_computable')})."
    if h == "H11a":
        est = f"slope fixed {_f(r['slope_fixed'])}, adaptive {_f(r['slope_adaptive'])}, difference 95% {_ci(r['ci95_diff'])}"
    else:
        est = f"Spearman {_f(r['spearman'], 2)}"
    verdict = f"verdict {r['verdict']}; " if r.get("verdict") is not None else ""
    return head + verdict + est + f" (flagged: {', '.join(t['flagged_blocks'])})."


def _headline(r):
    if r.get("mode") == "estimation":
        return "**Estimation only** (pre-freeze decision, checks/power_decisions.json): estimates and CIs, no verdict."
    return f"**Verdict: {r['verdict']}**"


def _f(x, nd=3):
    return "—" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{nd}f}"


def _ci(c, nd=3):
    return f"[{_f(c[0], nd)}, {_f(c[1], nd)}]"


def markdown(res):
    L = ["# Experiment J: results", "", res["statement"], "",
         "Intervals: block bootstrap (runs of 4 consecutive outward trials, sessions resampled), "
         "percentile CIs. H11a's slopes and H11b's comparisons also resample sessions; the S8 − S1 "
         "learning check resamples trials only. H11b's bootstrap CIs are conditional on its two "
         "sessions (within-session uncertainty only). Beside them (pre-freeze amendment b18d37b), "
         "small-sample t intervals on the session-level estimates, with their df: H11a df 5, H11b df 2. "
         "No interval generalizes beyond me.", ""]
    p = res["provenance"]
    L += [f"- git HEAD `{p['git_head'][:10]}`; tree {'clean' if not p['git_dirty'] else 'DIRTY'}; "
          f"freeze commit `{(p['freeze_commit'] or 'not set')[:10]}`; analysis changed since freeze: "
          f"{p['analysis_changed_since_freeze']}", ""]
    inv = res["inventory"]
    L += ["## Sessions", "", f"- complete: {', '.join(inv['complete']) or 'none'}",
          f"- missing: {', '.join(inv['missing']) or 'none'}",
          f"- aborted (listed, not analyzed): {', '.join(inv['aborted']) or 'none'}",
          f"- unknown directories: {', '.join(inv['unknown']) or 'none'}", "",
          "Every attempt (§5.5; at most 2 redos, seeds = schedule seeds + attempt index):", ""]
    redone = {n: r for n, r in inv["attempts"].items() if len(r) > 1 or r[0]["status"] != "complete"}
    if not redone:
        L += ["- every session completed at its first attempt", ""]
    for n, rows in redone.items():
        L += [f"- {n}: " + "; ".join(f"attempt {r['attempt']} {r['status']}" + (f" ({r['reason']})" if r["reason"] else "")
                                     for r in rows)]
    L += [""]
    integ = res["integrity"]
    L += ["## Integrity", "", f"- sealed key matches its hash: {integ['sealed_key_matches']}"]
    L += [f"- PROBLEM: {x}" for x in integ["problems"]] or ["- no problems found"]
    pr = inv.get("pre_s1_practice")
    L += [f"- pre-S1 practice (hand control): {len(pr['blocks'])} blocks, {pr['reason']}" if pr
          else "- pre-S1 practice: no record"]
    reruns = {s: v["reruns"] for s, v in integ["sessions"].items() if v.get("reruns")}
    L += [f"- block reruns (§5.5): {reruns or 'none'}", ""]
    blocks = [b for s in res["blinded"].values() for b in s.values()]
    kept = [b for b in blocks if not b["replaced"]]
    L += [f"- excluded outward trials (tracking lost > 10%) in analyzed blocks: "
          f"{sum(b['n_excluded'] for b in kept)} of {sum(b['n_trials'] for b in kept)}",
          f"- first attempts replaced by a rerun: {len(blocks) - len(kept)} blocks, "
          f"{sum(b['n_excluded'] for b in blocks if b['replaced'])} excluded trials in them",
          "- missed ticks (started > 20 ms late) per analyzed block: "
          + ", ".join(f"{s}/{k} {b['missed_ticks']}" for s, v in res["blinded"].items() for k, b in v.items()
                      if not b["replaced"]),
          f"- blocks flagged for timing (> {config.TIMING_FLAG_MISSED_TICKS} missed ticks): "
          + (", ".join(f"{s}/{k}" for s, v in res["blinded"].items() for k, b in v.items()
                       if b["timing_flagged"] and not b["replaced"]) or "none"), ""]
    u = res.get("unblinded")
    if u is None:
        L += ["Not unblinded."]
        return "\n".join(L) + "\n"
    a = u.get("H11a")
    if a:
        L += ["## H11a: drift (sessions 1–7)", "", _headline(a), "",
              f"| | slope (log T per log10(1+day)) | bootstrap CI | t 95% CI (df {a['t_interval']['diff']['df']}) | T ratio day 0 → {a['late_day']} |",
              "|---|---|---|---|---|",
              f"| fixed | {_f(a['slope_fixed'])} | 95% {_ci(a['ci95_fixed'])} | {_ci(a['t_interval']['fixed']['ci95'])} | {_f(a['fold_change_day0_to_late']['fixed'], 2)} |",
              f"| adaptive | {_f(a['slope_adaptive'])} | 90% {_ci(a['ci90_adaptive'])} | {_ci(a['t_interval']['adaptive']['ci95'])} | {_f(a['fold_change_day0_to_late']['adaptive'], 2)} |",
              f"| fixed − adaptive | {_f(a['slope_diff'])} | 95% {_ci(a['ci95_diff'])} | {_ci(a['t_interval']['diff']['ci95'])} | |", "",
              "t intervals (pre-freeze amendment b18d37b; reported, no verdict uses them): OLS of the S1–S7 "
              "session-level cell means on log10(1 + day), SE from the residual variance, "
              f"df = {a['t_interval']['diff']['n_sessions']} sessions − 2 = {a['t_interval']['diff']['df']}.", "",
              "Contrast (across sessions, not paired): slope over S1–S7 of each session's mean log T in a "
              "condition on log10(1 + recording day), OLS; CIs resample sessions, then runs of 4 trials.", "",
              f"Margin δ = {_f(a['delta'], 4)}. Fixed rises (95% CI > 0): {a['fixed_rises']}; interaction "
              f"(95% CI of fixed − adaptive > 0): {a['interaction']}.", "",
              f"Descriptive, outside the verdict: adaptive stable (non-inferiority: 90% CI upper bound < +δ): "
              f"{a['adaptive_stable']}; adaptive rises beyond δ (95% CI lower bound > δ): "
              f"{a['adaptive_rises_beyond_margin_descriptive']}.", "",
              "**Practice confound.** S1 (day 0) is always the first H11a session, so session order correlates "
              "with recording day, and my practice gains push both slopes down. The adaptive slope alone is "
              "therefore confounded with practice and biased toward passing the stability test. The "
              "learning-adjusted comparison is the interaction (fixed − adaptive slope, on the same resampled "
              "sessions), where practice common to both conditions cancels.", ""]
        lc = a.get("learning_check")
        if lc:
            L += ["Learning check (S8 − S1, mean log T; reported, does not change the verdict):", ""]
            L += [f"- {c}: {_f(v['diff_mean_log_t'])} 95% {_ci(v['ci95'])}; exceeds the 15% margin: {v['exceeds_margin']}"
                  for c, v in lc.items()]
            L += [""]
        if a.get("mode") != "estimation":
            L += ["Sensitivity (descriptive): " + "; ".join(f"runs of {k}: {v['verdict']}"
                                                             for k, v in u["H11a_sensitivity_descriptive"].items()), ""]
        L += [_timing_line(u, "H11a"), ""]
    b = u.get("H11b")
    if b:
        L += ["## H11b: offline R² vs closed loop (C1–C3)", "", _headline(b), "",
              "| decoder | offline R² | closed-loop −mean log T | rank offline | rank closed | bits/s | path eff. |",
              "|---|---|---|---|---|---|---|"]
        sec = u["secondary"]["H11b"]
        for d in sorted(b["offline_r2"]):
            L += [f"| {d} | {_f(b['offline_r2'][d])} | {_f(b['closed_score'][d])} | {b['rank_offline'][d] + 1} | "
                  f"{b['rank_closed'][d] + 1} | {_f(sec[d]['bps'])} | {_f(sec[d]['path_eff'])} |"]
        L += ["", f"Spearman correlation of the ranks: {_f(b['spearman'], 2)}", "",
              f"Bootstrap 95% CIs: {b['bootstrap_scope']}. t 95% CIs (pre-freeze amendment b18d37b; reported, "
              "no verdict uses them): mean of the per-session differences ± t · sd/√n, "
              f"df = {b['pairs'][0]['t_closed']['n_sessions']} sessions − 1 = {b['pairs'][0]['t_closed']['df']}.", "",
              "| pair | offline diff | bootstrap 95% CI (conditional on C1–C3) | t 95% CI | closed diff | "
              "bootstrap 95% CI (conditional on C1–C3) | t 95% CI | opposite order |",
              "|---|---|---|---|---|---|---|---|"]
        for q in b["pairs"]:
            L += [f"| {q['pair'][0]} − {q['pair'][1]} | {_f(q['offline_diff'])} | {_ci(q['ci_offline'])} | "
                  f"{_ci(q['t_offline']['ci95'])} | {_f(q['closed_diff'])} | {_ci(q['ci_closed'])} | "
                  f"{_ci(q['t_closed']['ci95'])} | {q['opposite']} |"]
        if b.get("mode") != "estimation":
            L += ["", "Sensitivity (descriptive): " + "; ".join(f"runs of {k}: {v['verdict']}"
                                                                 for k, v in u["H11b_sensitivity_descriptive"].items()), ""]
        else:
            L += [""]
        L += [_timing_line(u, "H11b"), ""]
    L += ["## Secondary outcomes (mean over sessions)", "",
          "| group | condition | success | path eff. | bits/s | clutches / trial | clutch s / trial |",
          "|---|---|---|---|---|---|---|"]
    for g, tab in (("S1–S7", u["secondary"]["H11a_sessions_1_7"]), ("S8", u["secondary"]["S8"] or {}),
                   ("C1–C3", u["secondary"]["H11b"])):
        for c, v in tab.items():
            L += [f"| {g} | {c} | {_f(v['success_rate'])} | {_f(v['path_eff'])} | {_f(v['bps'])} | "
                  f"{_f(v['clutches_per_trial'])} | {_f(v['clutch_time_s'])} |"]
    L += ["", "Acquisition time includes clutch time (J-20). Per-session values are in analysis.json.", ""]
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--blinded", action="store_true")
    g.add_argument("--unblind", action="store_true")
    ap.add_argument("--sessions", default=str(SESSIONS_DIR))
    ap.add_argument("--schedule", default=str(SCHEDULE_DIR))
    ap.add_argument("--out", default=str(RESULTS_DIR))
    a = ap.parse_args()
    guards.install_write_guard()
    run(a.sessions, a.schedule, a.out, unblind_now=a.unblind)
    print((Path(a.out) / "report.md").read_text())


if __name__ == "__main__":
    main()
