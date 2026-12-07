"""Figures and a figure report for Experiment J, drawn from analysis/final.py's output only.

POST-FREEZE ADDITION (Willa 2026-11-13; decision log f893aa8, 769194c): reporting only. This file is
not one of the frozen ANALYSIS_FILES and computes no new statistic. Its main input is `analysis.json`
(written by `python -m analysis.final`), recorded by sha256. Every interval drawn is copied from it.
Its one other input (Willa, option 1): each complete session's session.json, read only for the
per-block encoder-guard counts, n_ticks, label and code (blinded data; see (c)). The only derived
quantities are plotting conveniences and sums:
  - the OLS intercept that places each H11a slope line through the session means (the slope is
    final.py's);
  - H11b closed-loop values in log-T units: final.py's closed-loop score is -mean log T, so the
    sign is flipped (and each interval's ends are swapped).

THE NEURAL ACTIVITY IS SIMULATED; I (Willa) AM THE ONLY PARTICIPANT. Every output opens with that.

    python -m analysis.figures                       # reads results/analysis.json -> results/figures/
    python -m analysis.figures --in DIR --out DIR    # e.g. a dry-run analysis in scratch/

Outputs: fig_h11a.png, fig_h11b.png (only when analysis.json has an "unblinded" section),
fig_usability.png, figures.md and figures.json (the plotted numbers).
  (a) H11a: session mean log T by recording day (x = log10(1 + day)), fixed and adaptive, S1-S7, with
      S8 shown separately (the learning check, not in the slope); slopes with bootstrap 95% CIs
      (and the adaptive 90% CI) and t intervals (df 5); +-delta.
  (b) H11b: per decoder, closed-loop mean log T against offline R2, for each C session and the mean;
      pairwise differences with bootstrap 95% CIs (conditional on C1-C3) and t intervals (df 2).
  (c) Usability per session (blinded stage): block attempts, trials, exclusions, reruns and replaced
      attempts, missed ticks, timing flags, integrity problems; encoder-guard counts summed PER SESSION
      ONLY (closed-loop blocks over every attempt; hand blocks separately), never per code.
  (d) Only when analysis.json is unblinded and its sealed key matched: encoder-guard counts per code
      and condition (read with schedule.condition_of, as analysis/report.py does at unblinding). The
      planned post hoc breakdown (decision log c1ef821): POST HOC, descriptive.
      Aborted attempts (Willa 2026-11-15, decision log 9dfea99; implemented 2026-12-07 before
      unblinding): each attempt under sessions/_aborted/<S>-a<n>/ is listed per code, labelled
      "aborted", and shown separately, never pooled with the completed sessions. From an aborted
      attempt only each block JSON's meta label, code, n_ticks and encoder_guard are read (its
      session.json may be missing; its identity sidecar is never read).
Writing under results/ requires a clean tree, results/analysis.json as the input, and the real
sessions/ and schedule/ directories.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from sim import attempts, config, logio, schedule  # noqa: E402

RESULTS_DIR = config.ROOT / "results"
SESSIONS_DIR = config.ROOT / "sessions"
SCHEDULE_DIR = config.ROOT / "schedule"
HAND_BLOCKS = ("00_practice", "01_calibration")
GUARD_KEYS = ("vel_clipped_ticks", "ceiling_hit_ticks", "ceiling_hit_channel_ticks")
SESSION_ORDER = ["C1", "C2", "C3"] + [f"S{i}" for i in range(1, 9)]
POST_HOC = "POST HOC (planned 2026-11-13, decision log c1ef821; descriptive, decides nothing)"
SIMULATED = ("The neural activity in Experiment J is simulated (an encoding model of monkey M driven by "
             "my tracked hand); I am the only participant.")
# validated categorical slots 1-3 (dataviz default palette, light surface); markers add a second cue
SURFACE, INK, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
H11A_STYLE = {"fixed": ("#2a78d6", "o"), "adaptive": ("#eb6834", "s")}
H11B_STYLE = {"Wiener": ("#2a78d6", "o"), "Kalman": ("#eb6834", "s"), "GRU": ("#1baf7a", "^")}
H11B_DECODERS = tuple(H11B_STYLE)
H11B_SESSIONS_NOTE = "bootstrap CIs conditional on C1-C3 (within-session uncertainty only)"


# ------------------------------------------------------------------ data (copied from analysis.json)
def load(in_dir):
    p = Path(in_dir) / "analysis.json"
    raw = p.read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def h11a_data(u):
    a, ps = u["H11a"], u["per_session"]
    s17 = [f"S{i}" for i in range(1, 8)]
    days = [ps[s]["day"] for s in s17]
    x = np.log10(1 + np.asarray(days, float))
    out = {"sessions": s17, "days": days, "x": x.tolist(), "delta": a.get("delta"), "mode": a.get("mode"),
           "verdict": a.get("verdict"), "means": {}, "lines": {}, "s8": None, "slopes": []}
    for c in ("fixed", "adaptive"):
        y = np.asarray(a[f"cell_means_{c}"], float)
        b = a[f"slope_{c}"]
        out["means"][c] = y.tolist()
        out["lines"][c] = {"slope": b, "intercept": float(y.mean() - b * x.mean())}   # plotting only
    if "S8" in ps:
        out["s8"] = {"day": ps["S8"]["day"], "x": float(np.log10(1 + ps["S8"]["day"])),
                     **{c: ps["S8"][c]["mean_log_t"] for c in ("fixed", "adaptive")}}
    t = a.get("t_interval", {})
    for key, name in (("fixed", "fixed"), ("adaptive", "adaptive"), ("diff", "fixed - adaptive")):
        est = a["slope_diff"] if key == "diff" else a[f"slope_{key}"]
        out["slopes"].append({"name": name, "estimate": est, "boot95": a.get(f"ci95_{key}"),
                              "boot90": a.get("ci90_adaptive") if key == "adaptive" else None,
                              "t95": t.get(key, {}).get("ci95"), "t_df": t.get(key, {}).get("df")})
    return out


def _neg(ci):
    return None if ci is None else [-ci[1], -ci[0]]


def h11b_data(u):
    b = u["H11b"]
    sc = b["session_scores"]
    sess = sorted(sc)
    out = {"sessions": sess, "mode": b.get("mode"), "verdict": b.get("verdict"), "spearman": b.get("spearman"),
           "scope": b.get("bootstrap_scope", H11B_SESSIONS_NOTE), "decoders": {}, "pairs": []}
    for d in H11B_DECODERS:
        out["decoders"][d] = {"offline_r2": b["offline_r2"][d], "mean_log_t": -b["closed_score"][d],
                              "rank_offline": b["rank_offline"][d], "rank_closed": b["rank_closed"][d],
                              "per_session": {s: {"offline_r2": sc[s]["offline"][d],
                                                  "mean_log_t": -sc[s]["closed"][d]} for s in sess}}
    for q in b["pairs"]:
        x, y = q["pair"]
        out["pairs"].append({
            "pair": f"{x} - {y}",
            "offline_r2_diff": q["offline_diff"], "offline_boot95": q["ci_offline"],
            "offline_t95": q.get("t_offline", {}).get("ci95"),
            # closed-loop score is -mean log T: the log-T difference is its negative
            "log_t_diff": -q["closed_diff"], "log_t_boot95": _neg(q["ci_closed"]),
            "log_t_t95": _neg(q.get("t_closed", {}).get("ci95")), "t_df": q.get("t_closed", {}).get("df")})
    return out


def usability_rows(res):
    rows = []
    problems = res.get("integrity", {}).get("problems", [])
    for s, blocks in res.get("blinded", {}).items():
        att = list(blocks.values())
        kept = [b for b in att if not b.get("replaced")]
        n_tr = sum(b["n_trials"] for b in kept)
        n_ex = sum(b["n_excluded"] for b in kept)
        rows.append({"session": s, "block_attempts": len(att), "analyzed_blocks": len(kept),
                     "reruns": sum(1 for b in att if b.get("rerun_of")),
                     "replaced_excluded": sum(b["n_excluded"] for b in att if b.get("replaced")),
                     "trials": n_tr, "excluded": n_ex, "excluded_frac": n_ex / n_tr if n_tr else None,
                     "max_block_excluded_frac": max((b["n_excluded"] / b["n_trials"] for b in att if b["n_trials"]),
                                                    default=None),
                     "missed_ticks": sum(b.get("missed_ticks", 0) for b in att),
                     "timing_flagged_blocks": sum(1 for b in att if b.get("timing_flagged")),
                     "all_completed": all(b.get("completed") for b in att),
                     "integrity_problems": [p for p in problems if s in str(p)]})
    order = {s: i for i, s in enumerate(["C1", "C2", "C3"] + [f"S{i}" for i in range(1, 9)])}
    return sorted(rows, key=lambda r: order.get(r["session"], 99))


def _session_blocks(sessions_dir, name):
    """Only label, code, n_ticks and encoder_guard of each block in session.json (nothing else is kept)."""
    rec = json.loads((Path(sessions_dir) / name / "session.json").read_text())
    return [{"label": b["label"], "code": b.get("code"), "n_ticks": int(b.get("n_ticks") or 0),
             "guard": {k: int((b.get("encoder_guard") or {}).get(k, 0)) for k in GUARD_KEYS},
             "has_guard": b.get("encoder_guard") is not None} for b in rec["blocks"]]


def _aborted_attempt_blocks(sessions_dir):
    """Aborted attempts: {"C2-a0": (session, [blocks])}. Reads only meta label, code, n_ticks and
    encoder_guard of each block JSON (NN_*.json; never the identity sidecar, session.json or arrays)."""
    d = Path(sessions_dir) / attempts.ABORTED
    out = {}
    for a in sorted(d.iterdir()) if d.exists() else []:
        if not (a.is_dir() and "-a" in a.name):
            continue
        bl = []
        for jp in sorted(a.glob("[0-9][0-9]_*.json")):
            m = json.loads(jp.read_text())["meta"]
            bl.append({"label": m["label"], "code": m.get("code"), "n_ticks": int(m.get("n_ticks") or 0),
                       "guard": {k: int((m.get("encoder_guard") or {}).get(k, 0)) for k in GUARD_KEYS},
                       "has_guard": m.get("encoder_guard") is not None, "completed": bool(m.get("completed"))})
        out[a.name] = (a.name.rsplit("-a", 1)[0], bl)
    return out


def _guard_sum(blocks):
    n = sum(b["n_ticks"] for b in blocks)
    tot = {k: sum(b["guard"][k] for b in blocks) for k in GUARD_KEYS}
    return {"blocks": len(blocks), "n_ticks": n, **tot,
            "vel_clipped_frac": tot["vel_clipped_ticks"] / n if n else None,
            "ceiling_hit_frac": tot["ceiling_hit_ticks"] / n if n else None,
            "ceiling_channels_per_tick": tot["ceiling_hit_channel_ticks"] / n if n else None,
            "guard_logged": all(b["has_guard"] for b in blocks)}


def _complete(res):
    done = set(res.get("inventory", {}).get("complete", []))
    return [s for s in SESSION_ORDER if s in done]


def _check_same_blocks(res, s, bl):
    """session.json's closed-loop block labels must be analysis.json's (same sessions directory)."""
    mine = sorted(b["label"] for b in bl if b["code"])
    theirs = sorted(res.get("blinded", {}).get(s, {}))
    if mine != theirs:
        raise SystemExit(f"{s}: session.json blocks {mine} differ from analysis.json's {theirs}: "
                         "--sessions is not the directory this analysis read")


def guard_by_session(res, sessions_dir):
    """Blinded: per session totals only (closed-loop blocks pooled over every attempt; hand blocks)."""
    out = []
    for s in _complete(res):
        bl = _session_blocks(sessions_dir, s)
        _check_same_blocks(res, s, bl)
        out.append({"session": s, "closed_loop": _guard_sum([b for b in bl if b["code"]]),
                    "hand": _guard_sum([b for b in bl if b["label"] in HAND_BLOCKS])})
    return out


def guard_by_code(res, sessions_dir, schedule_dir):
    """Unblinded only (POST HOC): per session, code and condition; plus totals per condition."""
    if "unblinded" not in res or res.get("integrity", {}).get("sealed_key_matches") is not True:
        return None
    rows, pooled = [], {}
    for s in _complete(res):
        bl = [b for b in _session_blocks(sessions_dir, s) if b["code"]]
        for code in dict.fromkeys(b["code"] for b in bl):
            cond = schedule.condition_of(s, code, schedule_dir)
            mine = [b for b in bl if b["code"] == code]
            rows.append({"session": s, "code": code, "condition": cond, **_guard_sum(mine)})
            pooled.setdefault(cond, []).extend(mine)
    aborted = []   # labelled "aborted"; never pooled into by_condition (decision log 9dfea99)
    for att, (s, bl) in _aborted_attempt_blocks(sessions_dir).items():
        cl = [b for b in bl if b["code"]]
        for code in dict.fromkeys(b["code"] for b in cl):
            mine = [b for b in cl if b["code"] == code]
            aborted.append({"attempt": att, "session": s, "status": "aborted", "code": code,
                            "condition": schedule.condition_of(s, code, schedule_dir),
                            "all_blocks_completed": all(b["completed"] for b in mine), **_guard_sum(mine)})
    return {"label": POST_HOC, "rows": rows,
            "by_condition": {c: _guard_sum(v) for c, v in pooled.items()},
            "aborted_rows": aborted}


# ------------------------------------------------------------------ drawing
def _style(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def _fig(ncols, title):
    fig, axes = plt.subplots(1, ncols, figsize=(5.2 * ncols, 4.2), facecolor=SURFACE)
    fig.suptitle(title, color=INK, fontsize=11, x=0.01, ha="left")
    fig.text(0.01, 0.005, SIMULATED, color=MUTED, fontsize=7, ha="left", va="bottom")
    return fig, np.atleast_1d(axes)


def _interval_rows(ax, rows, ref_lines=(), xlabel=""):
    """Forest plot: per row the estimate, bootstrap 95% (thick), optional 90% (thicker), t 95% (thin, offset)."""
    _style(ax)
    ys = np.arange(len(rows))[::-1]
    for y, r in zip(ys, rows):
        if r.get("boot95"):
            ax.plot(r["boot95"], [y + 0.12] * 2, color=INK, linewidth=2, solid_capstyle="round")
        if r.get("boot90"):
            ax.plot(r["boot90"], [y + 0.12] * 2, color=INK, linewidth=4.5, solid_capstyle="round", alpha=0.45)
        if r.get("t95"):
            ax.plot(r["t95"], [y - 0.12] * 2, color=MUTED, linewidth=1.2, linestyle=(0, (3, 2)))
        ax.plot([r["estimate"]], [y + 0.12], "o", color=INK, markersize=5, markeredgecolor=SURFACE)
    for v in ref_lines:
        ax.axvline(v, color=MUTED, linewidth=0.8, linestyle=":")
    ax.set_yticks(ys, [r["name"] for r in rows], color=INK, fontsize=8)
    ax.set_ylim(-0.7, len(rows) - 0.3)
    ax.set_xlabel(xlabel, color=MUTED, fontsize=8)
    ax.plot([], [], color=INK, linewidth=2, label="bootstrap 95% CI")
    if any(r.get("boot90") for r in rows):
        ax.plot([], [], color=INK, linewidth=4.5, alpha=0.45, label="bootstrap 90% CI")
    ax.plot([], [], color=MUTED, linewidth=1.2, linestyle=(0, (3, 2)), label="t 95% CI")
    ax.legend(fontsize=7, frameon=False, loc="best")


def plot_h11a(d, path):
    fig, (ax, ax2) = _fig(2, f"H11a: fixed vs adaptive decoder across recording days ({d['mode']})")
    _style(ax)
    x = np.asarray(d["x"])
    xx = np.linspace(min(x.min(), d["s8"]["x"] if d["s8"] else x.min()), max(x.max(), 0.1), 50)
    dx = {"fixed": -0.04, "adaptive": 0.04}               # display offset only (same-day sessions)
    for c, (col, mk) in H11A_STYLE.items():
        ax.plot(x + dx[c], d["means"][c], mk, color=col, markersize=7, markeredgecolor=SURFACE, markeredgewidth=1.5,
                label=f"{c} (S1-S7)", zorder=3)
        ln = d["lines"][c]
        ax.plot(xx, ln["intercept"] + ln["slope"] * xx, color=col, linewidth=2, zorder=2)
        ax.annotate(f"{c}  slope {ln['slope']:+.3f}", (xx[-1], ln["intercept"] + ln["slope"] * xx[-1]),
                    xytext=(4, 0), textcoords="offset points", color=INK, fontsize=7, va="center")
        if d["s8"]:
            ax.plot([d["s8"]["x"] + dx[c] + 0.12], [d["s8"][c]], mk, color=SURFACE, markeredgecolor=col, markersize=8,
                    markeredgewidth=1.8, zorder=3)
    if d["s8"]:
        ax.plot([], [], "o", color=SURFACE, markeredgecolor=MUTED, label="S8 (learning check; not in slope)")
    ticks = sorted(set(d["days"]))
    ax.set_xticks(np.log10(1 + np.asarray(ticks, float)), [str(t) for t in ticks], fontsize=7)
    ax.set_xlabel("recording day (log10(1 + day) scale)", color=MUTED, fontsize=8)
    ax.set_ylabel("session mean log acquisition time T", color=MUTED, fontsize=8)
    ax.set_title("session means; lines: final.py's slopes", color=INK, fontsize=9, loc="left")
    ax.legend(fontsize=7, frameon=False, loc="upper left")
    ax.margins(x=0.18)
    delta = d["delta"] or 0.0
    _interval_rows(ax2, d["slopes"], ref_lines=(0.0, -delta, delta) if delta else (0.0,),
                   xlabel="slope of mean log T per log10(1 + day)")
    ax2.set_title(f"slopes (t intervals: df {d['slopes'][0]['t_df']}); dotted: 0 and ±δ = {delta:.4f}",
                  color=INK, fontsize=9, loc="left")
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def plot_h11b(d, path):
    fig, (ax, ax2, ax3) = _fig(3, f"H11b: offline R² vs closed-loop log T per decoder ({d['mode']})")
    _style(ax)
    for dec, (col, mk) in H11B_STYLE.items():
        v = d["decoders"][dec]
        px = [v["per_session"][s]["offline_r2"] for s in d["sessions"]]
        py = [v["per_session"][s]["mean_log_t"] for s in d["sessions"]]
        ax.plot(px, py, mk, color=col, markersize=5, alpha=0.55, markeredgecolor=SURFACE, zorder=2)
        ax.plot([v["offline_r2"]], [v["mean_log_t"]], mk, color=col, markersize=10, markeredgecolor=SURFACE,
                markeredgewidth=2, zorder=3, label=dec)
        ax.annotate(dec, (v["offline_r2"], v["mean_log_t"]), xytext=(7, 4), textcoords="offset points",
                    color=INK, fontsize=8)
    ax.set_xlabel("offline R² (held-out calibration bins)", color=MUTED, fontsize=8)
    ax.set_ylabel("closed-loop mean log T (lower is faster)", color=MUTED, fontsize=8)
    ax.set_title(f"large: mean of {', '.join(d['sessions'])}; small: each session", color=INK, fontsize=9,
                 loc="left")
    ax.legend(fontsize=7, frameon=False, loc="best")
    ax.margins(0.2)
    df = d["pairs"][0]["t_df"] if d["pairs"] else "-"
    _interval_rows(ax2, [{"name": p["pair"], "estimate": p["offline_r2_diff"], "boot95": p["offline_boot95"],
                          "t95": p["offline_t95"]} for p in d["pairs"]], ref_lines=(0.0,),
                   xlabel="difference in offline R²")
    ax2.set_title(f"Δ offline R² (t df {df})", color=INK, fontsize=9, loc="left")
    _interval_rows(ax3, [{"name": p["pair"], "estimate": p["log_t_diff"], "boot95": p["log_t_boot95"],
                          "t95": p["log_t_t95"]} for p in d["pairs"]], ref_lines=(0.0,),
                   xlabel="difference in closed-loop mean log T")
    ax3.set_title(f"Δ closed-loop log T (t df {df})", color=INK, fontsize=9, loc="left")
    fig.text(0.99, 0.005, "bootstrap CIs conditional on C1-C3 (within-session uncertainty only)",
             color=MUTED, fontsize=7, ha="right", va="bottom")
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def plot_usability(rows, guard, path):
    fig, (ax, ax2, ax3) = _fig(3, "Usability per session (blinded stage)")
    names = [r["session"] for r in rows]
    _style(ax)
    vals = [100 * (r["excluded_frac"] or 0) for r in rows]
    ax.bar(names, vals, color="#2a78d6", width=0.6)
    for i, r in enumerate(rows):
        if r["reruns"]:
            ax.annotate(f"{r['reruns']} rerun", (i, vals[i]), xytext=(0, 3), textcoords="offset points",
                        ha="center", fontsize=7, color=INK)
    ax.set_ylim(0, max(vals + [1.0]) * 1.25)
    ax.set_ylabel("excluded trials in analyzed blocks (%)", color=MUTED, fontsize=8)
    ax.set_title("exclusions (tracking lost > 10% of a trial)", color=INK, fontsize=9, loc="left")
    _style(ax2)
    missed = [r["missed_ticks"] for r in rows]
    ax2.bar(names, missed, color="#2a78d6", width=0.6)
    ax2.set_ylim(0, max(missed + [1]) * 1.25)
    ax2.set_ylabel("missed ticks (> 20 ms late), all attempts", color=MUTED, fontsize=8)
    ax2.set_title("timing", color=INK, fontsize=9, loc="left")
    _style(ax3)
    g = {r["session"]: r for r in guard}
    xs = np.arange(len(names))
    for off, part, col, lab in ((-0.18, "closed_loop", "#2a78d6", "closed-loop blocks (all attempts)"),
                                (0.18, "hand", "#eb6834", "hand blocks")):
        v = [100 * (g[n][part]["vel_clipped_frac"] or 0) if n in g else 0 for n in names]
        ax3.bar(xs + off, v, width=0.34, color=col, label=lab)
    ax3.set_xticks(xs, names)
    ax3.set_ylim(0, max([100 * (r[p]["vel_clipped_frac"] or 0) for r in guard for p in ("closed_loop", "hand")]
                        + [1.0]) * 1.25)
    ax3.set_ylabel("ticks with the encoder's velocity clipped (%)", color=MUTED, fontsize=8)
    ax3.set_title("encoder guard, per session (never per code)", color=INK, fontsize=9, loc="left")
    ax3.legend(fontsize=7, frameon=False, loc="upper left")
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def plot_guard_by_condition(gc, path):
    fig, axes = _fig(2, "Encoder guard by condition, per session: " + POST_HOC)
    for ax, kind, style in ((axes[0], "C", H11B_STYLE), (axes[1], "S", H11A_STYLE)):
        _style(ax)
        rows = [r for r in gc["rows"] if r["session"].startswith(kind)]
        sess = [s for s in SESSION_ORDER if s.startswith(kind) and any(r["session"] == s for r in rows)]
        xi = {s: i for i, s in enumerate(sess)}
        conds = list(style)
        for j, c in enumerate(conds):
            col, mk = style[c]
            pts = [(xi[r["session"]] + 0.12 * (j - (len(conds) - 1) / 2), 100 * (r["vel_clipped_frac"] or 0))
                   for r in rows if r["condition"] == c]
            if pts:
                ax.plot(*zip(*pts), mk, color=col, markersize=7, markeredgecolor=SURFACE, label=c, linestyle="none")
        ab = [r for r in gc.get("aborted_rows", []) if r["session"].startswith(kind)]
        atts = list(dict.fromkeys(r["attempt"] for r in ab))
        for a in atts:   # aborted attempts: own x positions, hollow markers, never pooled
            xi[a] = len(xi)
        for j, c in enumerate(conds):
            col, mk = style[c]
            pts = [(xi[r["attempt"]] + 0.12 * (j - (len(conds) - 1) / 2), 100 * (r["vel_clipped_frac"] or 0))
                   for r in ab if r["condition"] == c]
            if pts:
                ax.plot(*zip(*pts), mk, color=col, markersize=7, markerfacecolor="none", linestyle="none")
        if atts:
            ax.axvline(len(sess) - 0.5, color=GRID, linewidth=1)
        ax.set_xticks(range(len(sess) + len(atts)), sess + [f"{a}\n(aborted)" for a in atts])
        top = max([100 * (r["vel_clipped_frac"] or 0) for r in rows + ab] + [1.0])
        ax.set_ylim(0, top * 1.2)
        ax.set_ylabel("ticks with the encoder's velocity clipped (%)", color=MUTED, fontsize=8)
        ax.set_title("H11b decoders (C sessions)" if kind == "C" else "H11a conditions (S sessions)",
                     color=INK, fontsize=9, loc="left")
        ax.legend(fontsize=7, frameon=False, loc="best")
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


# ------------------------------------------------------------------ report
def _ci(c, nd=3):
    return "–" if c is None else f"[{c[0]:.{nd}f}, {c[1]:.{nd}f}]"


def _pct(x):
    return "–" if x is None else f"{100 * x:.1f}%"


def markdown(res, sha, h11a, h11b, urows, guard=None, gcode=None):
    prov = res.get("provenance", {})
    L = ["# Experiment J: figures", "", f"**{SIMULATED}**", "",
         f"Source: `analysis.json` sha256 `{sha}`; analysis git HEAD `{prov.get('git_head')}`; "
         f"analysis changed since freeze: {prov.get('analysis_changed_since_freeze')}; n_boot {res.get('n_boot')}. "
         "Generated by `analysis/figures.py` (post-freeze, reporting only; every interval is copied from analysis.json).",
         ""]
    if h11a:
        L += [f"## (a) H11a ({h11a['mode']}; verdict: {h11a['verdict']})", "", "![H11a](fig_h11a.png)", "",
              "| session | day | fixed mean log T | adaptive mean log T |", "|---|---|---|---|"]
        L += [f"| {s} | {dy} | {f:.3f} | {a:.3f} |" for s, dy, f, a in
              zip(h11a["sessions"], h11a["days"], h11a["means"]["fixed"], h11a["means"]["adaptive"])]
        if h11a["s8"]:
            L += [f"| S8 (learning check) | {h11a['s8']['day']} | {h11a['s8']['fixed']:.3f} | {h11a['s8']['adaptive']:.3f} |"]
        L += ["", "| slope | estimate | bootstrap 95% | bootstrap 90% | t 95% (df) |", "|---|---|---|---|---|"]
        L += [f"| {r['name']} | {r['estimate']:+.4f} | {_ci(r['boot95'], 4)} | {_ci(r['boot90'], 4)} | "
              f"{_ci(r['t95'], 4)} ({r['t_df']}) |" for r in h11a["slopes"]]
        L += ["", f"δ = {h11a['delta']}. No per-session CI is drawn: final.py reports none.", ""]
    if h11b:
        L += [f"## (b) H11b ({h11b['mode']}; verdict: {h11b['verdict']}; Spearman {h11b['spearman']})", "",
              "![H11b](fig_h11b.png)", "", f"*{h11b['scope']}*", "",
              "| decoder | offline R² | closed-loop mean log T | rank offline | rank closed |", "|---|---|---|---|---|"]
        L += [f"| {k} | {v['offline_r2']:.3f} | {v['mean_log_t']:.3f} | {v['rank_offline']} | {v['rank_closed']} |"
              for k, v in h11b["decoders"].items()]
        L += ["", "| pair | Δ offline R² | bootstrap 95% | t 95% | Δ log T | bootstrap 95% | t 95% |",
              "|---|---|---|---|---|---|---|"]
        L += [f"| {p['pair']} | {p['offline_r2_diff']:+.3f} | {_ci(p['offline_boot95'])} | {_ci(p['offline_t95'])} | "
              f"{p['log_t_diff']:+.3f} | {_ci(p['log_t_boot95'])} | {_ci(p['log_t_t95'])} |" for p in h11b["pairs"]]
        L += ["", f"t intervals: df {h11b['pairs'][0]['t_df'] if h11b['pairs'] else '-'} (session-level). "
              "Closed-loop values are log T (final.py's score is −mean log T; signs flipped for display).", ""]
    if not (h11a or h11b):
        L += ["*Blinded analysis: no outcome figures (analysis.json has no unblinded section).*", ""]
    L += ["## (c) Usability per session (blinded stage)", "", "![usability](fig_usability.png)", "",
          "| session | block attempts | analyzed | reruns | trials | excluded | max block excl. | "
          "excl. in replaced | missed ticks | timing-flagged | all completed | integrity problems |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in urows:
        mx = "–" if r["max_block_excluded_frac"] is None else f"{100 * r['max_block_excluded_frac']:.0f}%"
        L += [f"| {r['session']} | {r['block_attempts']} | {r['analyzed_blocks']} | {r['reruns']} | {r['trials']} | "
              f"{r['excluded']} | {mx} | {r['replaced_excluded']} | {r['missed_ticks']} | {r['timing_flagged_blocks']} | "
              f"{r['all_completed']} | {len(r['integrity_problems'])} |"]
    if guard is not None:
        L += ["", "**Encoder guard, per session only (blinded; from session.json).** Fractions of ticks; "
              "closed-loop blocks pooled over every attempt (reruns and replaced first attempts included).", "",
              "| session | closed-loop ticks | velocity clipped | any channel at ceiling | channels at ceiling per tick "
              "| hand ticks | hand velocity clipped | hand ceiling |", "|---|---|---|---|---|---|---|---|"]
        for r in guard:
            c, h = r["closed_loop"], r["hand"]
            cpt = "–" if c["ceiling_channels_per_tick"] is None else f"{c['ceiling_channels_per_tick']:.3f}"
            L += [f"| {r['session']} | {c['n_ticks']} | {_pct(c['vel_clipped_frac'])} | {_pct(c['ceiling_hit_frac'])} | "
                  f"{cpt} | {h['n_ticks']} | {_pct(h['vel_clipped_frac'])} | {_pct(h['ceiling_hit_frac'])} |"]
    if gcode is not None:
        L += ["", f"## (d) Encoder guard by condition ({gcode['label']})", "", "![guard by condition](fig_guard_by_condition.png)",
              "", "| session | code | condition | blocks (attempts) | ticks | velocity clipped | any channel at ceiling |",
              "|---|---|---|---|---|---|---|"]
        L += [f"| {r['session']} | {r['code']} | {r['condition']} | {r['blocks']} | {r['n_ticks']} | "
              f"{_pct(r['vel_clipped_frac'])} | {_pct(r['ceiling_hit_frac'])} |" for r in gcode["rows"]]
        L += ["", "| condition (pooled over sessions) | blocks | ticks | velocity clipped | any channel at ceiling |",
              "|---|---|---|---|---|"]
        L += [f"| {c} | {v['blocks']} | {v['n_ticks']} | {_pct(v['vel_clipped_frac'])} | {_pct(v['ceiling_hit_frac'])} |"
              for c, v in gcode["by_condition"].items()]
        ab = gcode.get("aborted_rows") or []
        if ab:
            L += ["", "**Aborted attempts (labelled \"aborted\"; shown separately, never pooled with the completed "
                  "sessions above; decision log 9dfea99).** In the figure: hollow markers right of the divider.", "",
                  "| attempt | status | code | condition | blocks | all blocks completed | ticks | velocity clipped "
                  "| any channel at ceiling |", "|---|---|---|---|---|---|---|---|---|"]
            L += [f"| {r['attempt']} | {r['status']} | {r['code']} | {r['condition']} | {r['blocks']} | "
                  f"{r['all_blocks_completed']} | {r['n_ticks']} | {_pct(r['vel_clipped_frac'])} | "
                  f"{_pct(r['ceiling_hit_frac'])} |" for r in ab]
        L += ["", "Limitation (decision log c1ef821): a decoder that controls poorly can drive faster corrective hand "
              "movement, which saturates the simulated encoder and may degrade that decoder further.", ""]
    L += [""]
    return "\n".join(L)


def run(in_dir=RESULTS_DIR, out=None, sessions_dir=SESSIONS_DIR, schedule_dir=SCHEDULE_DIR):
    in_dir = Path(in_dir)
    out = Path(out) if out is not None else in_dir / "figures"
    if RESULTS_DIR.resolve() in (out.resolve(), *out.resolve().parents):
        if (in_dir.resolve() != RESULTS_DIR.resolve() or Path(sessions_dir).resolve() != SESSIONS_DIR.resolve()
                or Path(schedule_dir).resolve() != SCHEDULE_DIR.resolve()):
            raise SystemExit(f"results/ figures are drawn only from {RESULTS_DIR}/analysis.json, {SESSIONS_DIR} "
                             f"and {SCHEDULE_DIR}; write {in_dir} figures to a scratch --out")
        if logio.git_state()[1]:
            raise SystemExit("results/ is written from a clean tree only; commit first")
    res, sha = load(in_dir)
    u = res.get("unblinded")
    h11a = h11a_data(u) if u and "H11a" in u else None
    h11b = h11b_data(u) if u and "H11b" in u else None
    urows = usability_rows(res)
    guard = guard_by_session(res, sessions_dir)
    gcode = guard_by_code(res, sessions_dir, schedule_dir)
    out.mkdir(parents=True, exist_ok=True)
    files = ["fig_usability.png", "figures.md", "figures.json"]
    if h11a:
        plot_h11a(h11a, out / "fig_h11a.png")
        files.insert(0, "fig_h11a.png")
    if h11b:
        plot_h11b(h11b, out / "fig_h11b.png")
        files.insert(1 if h11a else 0, "fig_h11b.png")
    plot_usability(urows, guard, out / "fig_usability.png")
    if gcode is not None:
        plot_guard_by_condition(gcode, out / "fig_guard_by_condition.png")
        files.insert(files.index("fig_usability.png") + 1, "fig_guard_by_condition.png")
    data = {"statement": SIMULATED, "source_sha256": sha, "h11a": h11a, "h11b": h11b, "usability": urows,
            "guard_by_session": guard, "guard_by_code_post_hoc": gcode}
    (out / "figures.json").write_text(json.dumps(data, indent=1))
    (out / "figures.md").write_text(markdown(res, sha, h11a, h11b, urows, guard, gcode))
    return {"out": str(out), "files": files, "source_sha256": sha}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--in", dest="in_dir", default=str(RESULTS_DIR), help="directory holding analysis.json")
    ap.add_argument("--out", default=None, help="output directory (default: <in>/figures)")
    ap.add_argument("--sessions", default=str(SESSIONS_DIR), help="sessions directory (guard counts)")
    ap.add_argument("--schedule", default=str(SCHEDULE_DIR), help="schedule directory (unblinded guard breakdown)")
    a = ap.parse_args(argv)
    r = run(a.in_dir, a.out, a.sessions, a.schedule)
    print(f"{SIMULATED}\nfigures -> {r['out']}: {', '.join(r['files'])}")


if __name__ == "__main__":
    main()
