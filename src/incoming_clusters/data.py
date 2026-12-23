"""Load wafer maps and per-wafer sensor summaries from the public BOSCH etch data."""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / 'outputs/data_patterns'


def load():
    """88 wafers, 88 sites each (centre excluded, as in the earlier benchmarks)."""
    frame = pd.read_csv(ROOT / 'work/public_data/Si_Oxide_etch_89_points.csv')
    frame = frame[~((frame.X == 0) & (frame.Y == 0))]
    xy = frame[['X', 'Y']].drop_duplicates().sort_values(['Y', 'X'])
    index = pd.MultiIndex.from_frame(xy)
    rows, pre, post = [], [], []
    for key, wafer in frame.groupby('experiment_key', sort=True):
        wafer = wafer.set_index(['X', 'Y']).reindex(index)
        if wafer[['preox_thickness', 'postox_thickness']].isna().any().any():
            continue
        rows.append(dict(key=key, lot=int(wafer.lot_number.iloc[0]), wafer_number=int(wafer.wafer_number.iloc[0])))
        pre.append(wafer.preox_thickness.to_numpy(float))
        post.append(wafer.postox_thickness.to_numpy(float))
    return pd.DataFrame(rows), xy.to_numpy(float), np.stack(pre), np.stack(post)


def radial_descriptors(incoming, xy):
    radius = np.hypot(*xy.T)
    thirds = np.empty(len(radius), int)
    for region, sites in enumerate(np.array_split(np.argsort(radius), 3)):
        thirds[sites] = region
    features = []
    for wafer in incoming:
        means = [wafer[thirds == k].mean() for k in range(3)]
        spread = [wafer[thirds == k].std() for k in range(3)]
        quadratic, linear, _ = np.polyfit(radius / radius.max(), wafer, 2)
        features.append(means + spread + [means[2] - means[0], means[1] - means[0], linear, quadratic])
    return np.asarray(features)


def process_table(keys):
    """Mean, p10, p90 and late-minus-early of each sensor, one row per wafer."""
    raw = pd.read_csv(HERE / 'process_summaries.csv')
    raw = raw[~raw.channel.isin({'EpdIntensity', 'moriInnerCurrent'})]
    wide = raw.pivot(index='key', columns='channel', values=['mean', 'p10', 'p90', 'late_minus_early'])
    return wide.reindex(keys)


def jumping_sites(post, min_gap=.08):
    """Sites whose outgoing value (relative to the wafer mean) falls into two separated groups, in um.

    The threshold was chosen after looking at the data. The flag uses all wafers, so scores without these
    sites are a sensitivity check, not a new benchmark.
    """
    values = np.sort(post - post.mean(1, keepdims=True), axis=0)
    return np.diff(values, axis=0)[4:-4].max(0) > min_gap
