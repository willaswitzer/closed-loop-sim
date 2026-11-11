"""Vendored motor-decoding code is byte-identical to the pinned commit (read-only git show)."""
import ast
import hashlib
import re
import subprocess
from pathlib import Path

import pytest

from sim import config

V = config.ROOT / "vendor" / "motor_decoding"
PROV = (V / "PROVENANCE.md").read_text()
COMMIT = re.search(r"commit `([0-9a-f]{40})`", PROV).group(1)


def show(path):
    r = subprocess.run(["git", "-C", str(config.MD_ROOT), "show", f"{COMMIT}:{path}"], capture_output=True)
    if r.returncode:
        pytest.skip("motor-decoding repo not available")
    return r.stdout


@pytest.mark.parametrize("path", ["data.py", "decoders/__init__.py", "decoders/linear.py", "decoders/rnn.py"])
def test_whole_files_identical(path):
    local = (V / path).read_bytes()
    assert local == show(path)
    assert hashlib.sha256(local).hexdigest() in PROV


@pytest.mark.parametrize("src,name", [("experiments/common.py", "split_trials"),
                                      ("experiments/drift_day0.py", "pool_by_electrode"),
                                      ("experiments/electrode_loss.py", "electrode_labels")])
def test_extracted_functions_identical(src, name):
    def segment(text):
        for node in ast.parse(text).body:
            if isinstance(node, ast.FunctionDef) and node.name == name:
                return ast.get_source_segment(text, node)
    assert segment((V / "extracted.py").read_text()) == segment(show(src).decode())
