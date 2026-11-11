# Provenance of vendored motor-decoding code

- Source: `~/motor-decoding`, commit `ad94d4ed50e43a4405b4f638828ecb515253cd19` (copied with `git show`, 2026-11-11). Read-only; nothing is written back.
- Whole files (byte-identical to the commit):
  - `data.py` sha256 `563b2549aa8b2a61927494d958b880d88361bdbdf958a96946a0facd38337391`
  - `decoders/__init__.py` sha256 `bf6c17117e0b499f856433d718aa0bb189037915eb116be3bb975fd0fdf8392b`
  - `decoders/linear.py` sha256 `43a52679ce33210b9d31fe7ce6316d043e80d2141ca3bde79e000a6930da701c`
  - `decoders/rnn.py` sha256 `89028d4a818aeb4e7a1cc8216d402ac50439de81537a3372b469a8e2cd510f76`
- `extracted.py`: verbatim function bodies of `experiments/common.py::split_trials`, `experiments/drift_day0.py::pool_by_electrode`, `experiments/electrode_loss.py::electrode_labels`.
- Use rules: `data.get_session` is never called (it writes a cache); `sim/data.py` calls `data.load_session` only, through the blind guard, and caches inside this repo. `tests/test_vendor.py` re-checks every file and function against the commit.
