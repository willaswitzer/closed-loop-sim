"""J-S step 4 (spec experiment-js-v1, frozen b7b9a8934158): gates G1-G5, DESCRIPTIVE ONLY, for the
new J-S models, with checks/encoding_known_answer.py's revision-2 definitions unchanged.

A thin wrapper: encoding_known_answer.main() runs with its model loader replaced by the J-S model
and its output redirected to a scratch directory (so J's committed gate files are never
touched); the result is copied into checks/js_gates.json. No gate decides anything.

    python -m checks.js_gates          -> checks/js_gates.json
"""
import json
import sys
import tempfile
import types
from pathlib import Path

from analysis import js_common as js
from sim import config, guards

OUT = config.ROOT / "checks" / "js_gates.json"
GATES = ("G1_psth", "G2_pseudo_r2", "G3_mean_rate", "G4_shared_noise", "G5_decoder")


def run_gates(model, day):
    from checks import encoding_known_answer as eka
    tmp = Path(tempfile.mkdtemp(prefix="js_gates_"))
    (tmp / "checks").mkdir()
    proxy = types.SimpleNamespace(**{k: getattr(config, k) for k in dir(config) if not k.startswith("__")})
    proxy.ROOT = tmp
    stub = types.SimpleNamespace(load_for_day=lambda d: model)
    saved = (eka.config, eka.build_encoding, eka.OUT, sys.argv)
    try:
        eka.config, eka.build_encoding, eka.OUT = proxy, stub, tmp / "checks" / "encoding_known_answer.json"
        sys.argv = ["encoding_known_answer", "--day", str(day)]
        eka.main()
    finally:
        eka.config, eka.build_encoding, eka.OUT, sys.argv = saved
    name = "encoding_known_answer.json"
    if day != 0:
        name = f"encoding_known_answer_day{day}.json"
    return json.loads((tmp / "checks" / name).read_text())


def main():
    guards.install_write_guard()
    head, dirty = js.check_spec_and_tree()
    conv = json.loads((config.ROOT / "checks" / "js_convergence.json").read_text())
    out = {"step": "J-S gates G1-G5 (descriptive only; no gate decides anything)", "spec_sha256": js.SPEC_SHA256,
           "git_head": head, "git_dirty": dirty, "models": []}
    for row in conv["cells"]:
        if row["existing"]:
            continue
        entry = {"day": row["day"], "structure": row["structure"]}
        if not row["converged"]:
            entry["status"] = "not fit; no gates"
            out["models"].append(entry)
            continue
        m = js.load_cell(row["day"], row["structure"])
        r = run_gates(m, row["day"])
        if r["encoding_fingerprint"] != row["fingerprint"]:
            raise SystemExit("gate run used a different model")
        entry["gates"] = r
        entry["pass_by_gate"] = {g: r[g]["pass"] for g in GATES}
        out["models"].append(entry)
        print(f"day {row['day']} {row['structure']}: {entry['pass_by_gate']}", flush=True)
    if len(out["models"]) != 2:
        sys.exit("expected 2 new models")
    OUT.write_text(json.dumps(out, indent=1) + "\n")
    print(f"saved {OUT.relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()
