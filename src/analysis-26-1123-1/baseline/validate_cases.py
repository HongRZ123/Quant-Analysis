from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from prepare_panel import INDUSTRIES
from temporal import LAG_HORIZONS, lag_matrices, load_panel, remove_market


def snapshot_checks(new_file, old_file):
    if not old_file.is_file():
        return pd.DataFrame()
    checked = []
    with h5py.File(new_file, "r") as new, h5py.File(old_file, "r") as old:
        for code in [*INDUSTRIES, "000985", "000300"]:
            suffix = ".INDX" if code in INDUSTRIES else ".XSHG"
            field = code + suffix
            left, right = new[field][:], old[field][:]
            found, a, b = np.intersect1d(left["datetime"], right["datetime"], return_indices=True)
            recent = (found >= 20211213000000) & (found <= 20260820000000)
            a, b, found = a[recent], b[recent], found[recent]
            checked.append({
                "code": code, "common_n": len(found),
                "first": str(found[0])[:8], "last": str(found[-1])[:8],
                **{f"mismatch_{col}": int(np.count_nonzero(left[col][a] != right[col][b]))
                   for col in ("close", "volume", "total_turnover")},
            })
    return pd.DataFrame(checked)


def unit_samples(bundle):
    references = [
        ("801193", 20241022000000, 6591.44, 78.312127, 848.761688, "公开转引的申万样例，量额为亿"),
        ("801010", 20191206000000, 3273.24, 7.63, 106.32, "公开转引的申万样例，量额为亿"),
    ]
    results = []
    for code, date, close, unit_volume, unit_amount, note in references:
        obs = bundle[code+".INDX"][:]
        obs = obs[obs["datetime"] == date]
        if len(obs) != 1:
            raise ValueError(f"Expected one dated record for {code} on {date}")
        values = obs[0]
        results.append({
            "code": code, "date": str(date)[:8], "hdf_close": values["close"],
            "hdf_volume": values["volume"], "hdf_total_turnover": values["total_turnover"],
            "reference_close": close, "reference_1e8_shares": unit_volume, "reference_1e8_yuan": unit_amount,
            "note": note,
        })
    return pd.DataFrame(results)


def lag_influence(panel):
    market, industries, _ = load_panel(panel, "000985")
    residuals = remove_market(industries, market)
    futures = {name: residuals.rolling(days).sum().shift(-days) if cumulative else residuals.shift(-days)
               for name, (days, cumulative) in LAG_HORIZONS.items()}
    controls = residuals.shift(1).rolling(5).mean()
    valid = residuals.notna().all(axis=1) & controls.notna().all(axis=1)
    for outcome in futures.values():
        valid &= outcome.notna().all(axis=1)
    _, whole, x, y = lag_matrices(residuals, futures, np.ones(len(residuals), dtype=bool))
    i, j = [list(industries.columns).index(code) for code in ("801170", "801710")]
    k = list(futures).index("daily_10")
    x_adj, y_adj = x[:, j, i], y[:, j, k]
    score = x_adj * y_adj
    order = np.argsort(-np.abs(score), kind="stable")
    frame = pd.DataFrame({
        "origin_date": residuals.index[valid], "outcome_date": pd.Series(
            residuals.index, index=residuals.index).shift(-10).loc[valid].to_numpy(),
        "source_residual_return": residuals.loc[valid, "801170"].to_numpy(),
        "target_future_residual_return": futures["daily_10"].loc[valid, "801710"].to_numpy(),
        "target_current_residual_return": residuals.loc[valid, "801710"].to_numpy(),
        "target_prior_5_residual_mean": controls.loc[valid, "801710"].to_numpy(),
        "partial_covariance_contribution": score,
    })
    fits = []
    for count in (0, 1, 5, 10, 20):
        keep = np.ones(len(score), dtype=bool)
        keep[order[:count]] = False
        selected = frame.loc[keep]
        data = selected[["source_residual_return", "target_future_residual_return"]].to_numpy()
        regressors = np.c_[np.ones(len(selected)), selected["target_current_residual_return"],
                           selected["target_prior_5_residual_mean"]]
        fitted = regressors @ np.linalg.lstsq(regressors, data, rcond=None)[0]
        partial = float(np.corrcoef((data - fitted).T)[0, 1])
        fits.append({"dropped": count, "kept": int(keep.sum()), "partial_refit": partial,
                     "partial_after_original_fit": float(np.corrcoef(x_adj[keep], y_adj[keep])[0, 1])})
    assert np.isclose(fits[0]["partial_refit"], whole[j, i, k])
    return frame.iloc[order[:20]], pd.DataFrame(fits)


def main():
    parser = argparse.ArgumentParser(description="Verify snapshot parity, field units and an influential lag case.")
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--old-bundle", type=Path, default=(Path.home() / ".rqalpha" / "bundle" / "indexes.h5"))
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    evidence = root / "evidence"
    snapshots = snapshot_checks(args.bundle, args.old_bundle)
    if not snapshots.empty:
        snapshots.to_csv(evidence / "snapshot_parity.csv", index=False, encoding="utf-8-sig")
    with h5py.File(args.bundle, "r") as bundle:
        unit_samples(bundle).to_csv(evidence / "field_unit_examples.csv", index=False, encoding="utf-8-sig")
    influence, fits = lag_influence(root / "panel.csv")
    influence.to_csv(evidence / "lag_influential_dates.csv", index=False, encoding="utf-8-sig", float_format="%.9g")
    fits.to_csv(evidence / "lag_influence_sensitivity.csv", index=False, encoding="utf-8-sig", float_format="%.9g")
    print(json.dumps(fits.to_dict(orient="records"), ensure_ascii=False))


if __name__ == "__main__":
    main()

