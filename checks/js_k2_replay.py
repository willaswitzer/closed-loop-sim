"""J-S known answer K2 (spec experiment-js-v2, frozen 56cb8d3bd028): replay identity.

Each of the 8 hand-mode calibration blocks of S1-S8 is re-driven through its own session's
existing encoding model with the logged enc_seed, exactly as the loop did; the logged counts and
smoothed arrays must be reproduced bit for bit in 8 of 8 blocks. Any mismatch: stop (exit 1).

    python -m checks.js_k2_replay      -> checks/js_k2_replay_v2.json
"""
import json
import sys

import numpy as np

from analysis import js_common as js
from sim import build_encoding, config, guards

OUT = config.ROOT / "checks" / "js_k2_replay_v2.json"   # v1 run: checks/js_k2_replay.json (1bcf080)
EXPECTED_BLOCKS = 8


def main():
    guards.install_write_guard()
    head, dirty = js.check_spec_and_tree()
    rows = []
    n_ok = 0
    for s in js.BLOCK_SESSIONS:
        arrays, rec = js.load_block(s)
        day, seed, fp = rec["meta"]["day"], rec["meta"]["enc_seed"], rec["meta"]["encoding_fingerprint"]
        m = build_encoding.load_for_day(day)
        if m.fingerprint() != fp:
            raise SystemExit(f"{s}: model fingerprint {m.fingerprint()} != logged {fp}")
        v, p = js.encoder_inputs(arrays)
        counts, smoothed = js.replay(m, v, p, seed)
        c_ok = bool(np.array_equal(counts.astype(np.uint8), arrays["counts"]) and np.array_equal(counts, arrays["counts"].astype(np.float32)))
        s_ok = bool(np.array_equal(smoothed, arrays["smoothed"]))
        ok = c_ok and s_ok
        if ok:
            n_ok += 1
        rows.append({"session": s, "day": day, "enc_seed": seed, "encoding_fingerprint": fp, "n_ticks": int(len(v)),
                     "counts_identical": c_ok, "smoothed_identical": s_ok,
                     "n_count_mismatch": int((counts.astype(np.uint8) != arrays["counts"]).sum())})
        print(f"{s} day {day}: counts identical {c_ok}, smoothed identical {s_ok}", flush=True)
    res = {"check": "J-S K2 replay identity", "spec_sha256": js.SPEC_SHA256, "git_head": head, "git_dirty": dirty,
           "expected_blocks": EXPECTED_BLOCKS, "blocks_checked": len(rows), "blocks_identical": n_ok,
           "pass": bool(len(rows) == EXPECTED_BLOCKS and n_ok == EXPECTED_BLOCKS), "blocks": rows}
    OUT.write_text(json.dumps(res, indent=1) + "\n")
    print(f"K2: {n_ok} of {len(rows)} blocks identical (expected {EXPECTED_BLOCKS}); pass {res['pass']}")
    if not res["pass"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
