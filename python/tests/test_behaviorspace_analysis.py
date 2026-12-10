"""Unit tests verifying BehaviorSpace aggregation and explicit censoring handling."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PYTHON_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PYTHON_ROOT.parent
if str(PYTHON_ROOT) not in sys.path:
    sys.path.insert(0, str(PYTHON_ROOT))

from analysis.behaviorspace import (
    aggregate_mc_profiles_and_metrics,
    detect_behaviorspace_header_row,
    mean_and_ci,
    read_behaviorspace_table,
)


def test_aggregate_synthetic_behaviorspace_csv():
    csv_path = PYTHON_ROOT / "tests" / "data" / "synthetic_behaviorspace_sample.csv"
    assert csv_path.exists()
    assert detect_behaviorspace_header_row(csv_path) == 6
    df = read_behaviorspace_table(csv_path)
    summary, profiles = aggregate_mc_profiles_and_metrics(
        df, dx=0.02, dt=1.0e4, fit_t_start=4.0e5, fit_t_end=2.0e6, fit_b_start=1.0e6, fit_b_end=2.0e6, group_cols=("framework",)
    )
    assert set(summary["framework"]) == {"CA", "ABM"}
    assert (summary["total_runs"] == 2).all()
    assert (summary["speed_winA_mm_day_valid_n"] == 2).all()
    assert (summary["speed_winA_mm_day_mean"] > 0.0).all()
    assert len(profiles) == 2 * 6 * 80  # 2 frameworks * 6 logged steps * 80 x-columns


def test_censored_undefined_metrics_never_silently_dropped():
    stats = mean_and_ci(np.array([0.4, np.nan, 0.6, np.nan]))
    assert stats["valid_n"] == 2
    assert stats["total_n"] == 4
    assert np.isclose(stats["undefined_frac"], 0.5)
    assert np.isclose(stats["mean"], 0.5)

    # Synthetic profile where run 2 has eta1 < 0.5 everywhere at late steps -> censored gap
    nx = 80
    e2_str = "[" + " ".join(["1.0"] * 10 + ["0.0"] * 70) + "]"
    e2_str_late = "[" + " ".join(["1.0"] * 15 + ["0.0"] * 65) + "]"
    e1_valid = "[" + " ".join(["0.0"] * 25 + ["1.0"] * 55) + "]"
    e1_undef = "[" + " ".join(["0.3"] * nx) + "]"
    ac_zero = "[" + " ".join(["0.0"] * nx) + "]"

    df_syn = pd.DataFrame(
        [
            {"[run number]": 1, "framework": "CA", "[step]": 500, "col-eta1": e1_valid, "col-eta2": e2_str, "col-acid": ac_zero},
            {"[run number]": 1, "framework": "CA", "[step]": 2000, "col-eta1": e1_valid, "col-eta2": e2_str_late, "col-acid": ac_zero},
            {"[run number]": 2, "framework": "CA", "[step]": 500, "col-eta1": e1_valid, "col-eta2": e2_str, "col-acid": ac_zero},
            {"[run number]": 2, "framework": "CA", "[step]": 2000, "col-eta1": e1_undef, "col-eta2": e2_str_late, "col-acid": ac_zero},
        ]
    )
    summary, _ = aggregate_mc_profiles_and_metrics(df_syn, group_cols=("framework",))
    row = summary.iloc[0]
    assert row["total_runs"] == 2
    assert row["x_n1_final_cm_valid_n"] == 1
    assert np.isclose(row["x_n1_final_cm_undef_frac"], 0.5)
    assert row["gap_final_cm_valid_n"] == 1
    assert np.isclose(row["n1_undef_tick_frac"], 0.25)
