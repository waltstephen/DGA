import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
D1_EVAL = os.path.join(os.environ.get("DGA_ARTIFACTS", os.path.join(ROOT, "artifacts")), "baselines", "d1", "eval")


def require_d1():
    """Skip a test module that needs the d1 evaluation code (Hugging Face dataset YijiaFan/DGA-artifacts)."""
    if not os.path.isdir(D1_EVAL):
        pytest.skip("artifacts/baselines/d1 missing: download YijiaFan/DGA-artifacts to artifacts/",
                    allow_module_level=True)
