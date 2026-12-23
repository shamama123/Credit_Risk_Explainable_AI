"""Network tests, each run in a fresh Python process.

PyTorch and XGBoost/LightGBM ship separate OpenMP runtimes; loading both in one
process can crash or hang on macOS. The checks below import PyTorch only inside
their own subprocess, so the main test process never loads it.
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _run(check: str) -> None:
    code = f"from tests.test_mlp import {check}; {check}()"
    result = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stderr[-2000:]


def check_reproducible_probabilities() -> None:
    import numpy as np
    from sklearn.metrics import roc_auc_score

    from src.gbm import gbm_frame
    from src.mlp import MLPClassifier
    from tests.test_gbm import applications

    df, y = applications(n=4000)
    X = gbm_frame(df)
    p1 = MLPClassifier(max_epochs=5).fit(X, y).predict_proba(X)[:, 1]
    p2 = MLPClassifier(max_epochs=5).fit(X, y).predict_proba(X)[:, 1]
    assert ((p1 > 0) & (p1 < 1)).all()
    np.testing.assert_allclose(p1, p2, rtol=1e-5)
    assert roc_auc_score(y, p1) > 0.6


def check_scaler_fitted_on_training_rows() -> None:
    import numpy as np

    from src.gbm import gbm_frame
    from src.mlp import MLPClassifier
    from tests.test_gbm import applications

    df, y = applications(n=4000)
    X = gbm_frame(df)
    m = MLPClassifier(max_epochs=1).fit(X, y)
    scaler = m.prep_.named_transformers_["plain"][-1]
    cut = int(len(X) * 0.9)
    np.testing.assert_allclose(scaler.mean_[0], X["fico_n"].iloc[:cut].mean())


def test_mlp_learns_reproducible_probabilities():
    _run("check_reproducible_probabilities")


def test_scaler_is_fitted_on_training_rows_only():
    _run("check_scaler_fitted_on_training_rows")
