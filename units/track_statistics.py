"""Area and volume reporting shared by the tracking and random-frame pipelines."""

import math

import numpy as np
import pandas as pd

from .quantification import calculate_volume, is_extrapolated, projected_diameter_um


VOLUME_SUMMARY_COLUMNS = (
    "N_all", "N_extrapolated", "volume_all(uL)", "volume_extrapolated(uL)",
    "volume_for_concentration(uL)",
)


def measure_tracks(df, scale_bar):
    """Measure each representative area once, including out-of-range droplets."""
    if df.empty:
        return df.assign(projected_diameter_um=np.nan, volume_ul=np.nan, is_extrapolated=False)
    valid = df[np.isfinite(df["area"]) & (df["area"] > 0) & df["class"].isin([0, 1])]
    areas = valid["area"]
    return valid.assign(
        projected_diameter_um=[projected_diameter_um(a, scale_bar) for a in areas],
        volume_ul=[calculate_volume(a, scale_bar) for a in areas],
        is_extrapolated=[is_extrapolated(a, scale_bar) for a in areas],
    )


def split_volume_statistics(df, scale_bar):
    """Return the concentration subset alongside totals for the full sample."""
    if not {"volume_ul", "is_extrapolated"}.issubset(df.columns):
        df = measure_tracks(df, scale_bar)
    extrapolated = df["is_extrapolated"].astype(bool)
    eligible = df.loc[~extrapolated]
    extra_volume = math.fsum(df.loc[extrapolated, "volume_ul"])
    eligible_volume = math.fsum(eligible["volume_ul"])
    return eligible, {
        "N_all": len(df),
        "N_extrapolated": int(extrapolated.sum()),
        "volume_all(uL)": eligible_volume + extra_volume,
        "volume_extrapolated(uL)": extra_volume,
        "volume_for_concentration(uL)": eligible_volume,
    }


def channel_summary(df, scale_bar, channel_count, confidence_column):
    rows = []
    for channel_id in range(1, channel_count + 1):
        group = df if df.empty else df.loc[df["channel_id"] == channel_id]
        eligible, stats = split_volume_statistics(group, scale_bar)
        n = len(eligible)
        positive = int((eligible["class"] == 1).sum()) if n else 0
        rows.append({
            "channel_id": channel_id,
            "N_positive": positive,
            "N_negative": n - positive,
            "N_total": n,
            "Positive_Rate": positive / n if n else np.nan,
            "avg_confidence": float(eligible[confidence_column].mean()) if n else np.nan,
            "avg_area": float(eligible["area"].mean()) if n else np.nan,
            **stats,
        })
    return pd.DataFrame(rows)
