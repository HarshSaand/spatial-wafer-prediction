"""What the data shows: main spatial patterns of etch removal and what moves with them."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from data import OUT, jumping_sites, load, process_table, radial_descriptors


def jump_figure(meta, xy, post, jump):
    rel = post - post.mean(1, keepdims=True)
    site = np.flatnonzero(jump)[np.argmax(rel[:, jump].std(0))]
    order = np.lexsort((meta.wafer_number, meta.lot))
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.4), layout='constrained', gridspec_kw={'width_ratios': [1, 2]})
    a.scatter(*(xy[~jump].T / 1000), c='#bbbbbb', s=45)
    a.scatter(*(xy[jump].T / 1000), c='#c65d21', s=45)
    a.set_aspect('equal'); a.axis('off'); a.set_title(f'{jump.sum()} of {len(jump)} sites flagged')
    lot = meta.lot.to_numpy()[order]
    b.scatter(np.arange(len(order)), rel[order, site], c='#1f5fa8', s=18)
    for edge in np.flatnonzero(np.diff(lot)):
        b.axvline(edge + .5, color='#999999', lw=.8)
    b.set_xticks([np.flatnonzero(lot == v).mean() for v in np.unique(lot)], np.unique(lot))
    b.set_xlabel('Wafers in processing order, by lot')
    b.set_ylabel('Outgoing minus wafer mean (um)')
    x, y = xy[site] / 1000
    b.set_title(f'One flagged site (x={x:.0f} mm, y={y:.0f} mm)')
    fig.savefig(OUT / 'jumping_sites.png', dpi=170)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    meta, xy, pre, post = load()
    jump = jumping_sites(post)
    all_xy, all_post = xy, post
    xy, pre, post = xy[~jump], pre[:, ~jump], post[:, ~jump]
    removal = pre - post
    level = removal.mean(1)
    shape = removal - level[:, None]
    pca = PCA(3).fit(shape)
    scores = {'Average removal': level}
    scores.update({f'Shape pattern {i + 1}': v for i, v in enumerate(pca.transform(shape).T)})

    sensors = process_table(meta.key)['mean']
    radial = radial_descriptors(pre, xy)
    features = {name: sensors[name].to_numpy() for name in sensors.columns}
    features.update({'Wafer number in lot': meta.wafer_number.to_numpy(float),
                     'Incoming average': radial[:, 1], 'Incoming edge minus centre': radial[:, 6]})
    features = pd.DataFrame(features)
    features = features.loc[:, features.std() > 1e-9]

    lot = meta.lot.to_numpy()

    def within(v):
        return v - pd.Series(v).groupby(lot).transform('mean').to_numpy()

    rows = []
    for target, y in scores.items():
        for name in features:
            x = features[name].to_numpy()
            rows.append(dict(pattern=target, feature=name,
                             all_wafers=pd.Series(x).corr(pd.Series(y), method='spearman'),
                             within_lot=pd.Series(within(x)).corr(pd.Series(within(y)), method='spearman')))
    table = pd.DataFrame(rows)
    table.to_csv(OUT / 'pattern_feature_links.csv', index=False)
    share = dict(zip(list(scores)[1:], pca.explained_variance_ratio_))
    pd.DataFrame([dict(pattern=k, share_of_shape_variation=v) for k, v in share.items()]).to_csv(
        OUT / 'pattern_share.csv', index=False)

    plt.rcParams.update({'font.size': 10})
    fig, axes = plt.subplots(2, 4, figsize=(14, 7.2), layout='constrained',
                             gridspec_kw={'height_ratios': [1, 1.15]})
    maps = [removal.mean(0)] + list(pca.components_)
    titles = ['Average removal (um)'] + [f'Shape pattern {i + 1} ({share[f"Shape pattern {i + 1}"]:.0%})'
                                         for i in range(3)]
    for ax, values, title, target in zip(axes[0], maps, titles, scores):
        cmap = 'viridis' if target == 'Average removal' else 'coolwarm'
        limit = None if target == 'Average removal' else np.abs(values).max()
        sc = ax.scatter(*(xy.T / 1000), c=values, cmap=cmap, s=34,
                        vmin=None if limit is None else -limit, vmax=limit)
        ax.set_aspect('equal'); ax.set_title(title, fontsize=9, pad=10); ax.axis('off')
        fig.colorbar(sc, ax=ax, orientation='horizontal', shrink=.7)
    for ax, target in zip(axes[1], scores):
        top = table[table.pattern == target].assign(size=lambda d: d.all_wafers.abs()).nlargest(5, 'size')[::-1]
        y = np.arange(len(top))
        ax.barh(y + .2, top.all_wafers.abs(), .4, color='#1f5fa8', label='all wafers')
        ax.barh(y - .2, top.within_lot.abs(), .4, color='#c65d21', label='within a lot')
        ax.set_yticks(y, top.feature, fontsize=8)
        ax.set_xlim(0, 1); ax.set_title(f'Moves with: {target.lower()}')
        ax.set_xlabel('rank correlation (size)')
    axes[1, 0].legend(fontsize=8, loc='lower right')
    fig.savefig(OUT / 'data_patterns.png', dpi=170)
    jump_figure(meta, all_xy, all_post, jump)
    print(pd.DataFrame(share.items()).to_string(index=False))
    for target in scores:
        t = table[table.pattern == target]
        print('\n' + target)
        print(t.reindex(t.all_wafers.abs().sort_values(ascending=False).index).head(5)[['feature', 'all_wafers', 'within_lot']].round(2).to_string(index=False))


if __name__ == '__main__':
    main()
