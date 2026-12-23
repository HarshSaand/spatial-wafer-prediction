"""Cluster wafers on the incoming map only; compare one model with one model per cluster."""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold

from data import OUT, jumping_sites, load, process_table, radial_descriptors

SEEDS = (42, 7, 21, 84, 123)


def scaled(train, test):
    median = np.median(train, 0)
    iqr = np.subtract(*np.percentile(train, [75, 25], axis=0))
    keep = iqr > 1e-9
    return [np.clip((x[:, keep] - median[keep]) / iqr[keep], -4, 4) for x in (train, test)]


def predict(x, delta, weight, train, test, ensemble):
    a, b = x[train], x[test]
    median = np.nanmedian(a, 0)
    a, b = [np.where(np.isfinite(v), v, median) for v in (a, b)]
    vary = np.ptp(a, 0) > 0
    a, b = a[:, vary], b[:, vary]
    w = weight[train] / weight[train].mean()
    y = delta[train]
    trees = ExtraTreesRegressor(n_estimators=350, min_samples_leaf=2, max_features=.7, random_state=42, n_jobs=-1)
    out = trees.fit(a, y, sample_weight=w).predict(b)
    if not ensemble:
        return out
    za, zb = scaled(a, b)
    d = za.shape[1]
    mean = np.average(y, 0, weights=w)
    kernel = KernelRidge(alpha=.1, kernel='laplacian', gamma=.5 / d).fit(za, y - mean, sample_weight=w)
    ridge = Ridge(alpha=d * .3).fit(za, y, sample_weight=w)
    return (out + kernel.predict(zb) + mean + ridge.predict(zb)) / 3


def cluster(shape, train, test, k):
    """Scaler, PCA and k-means are fitted on the training wafers only."""
    a, b = scaled(shape[train], shape[test])
    pca = PCA().fit(a)
    n = min(5, int(np.searchsorted(np.cumsum(pca.explained_variance_ratio_), .90)) + 1)
    pca = PCA(n).fit(a)
    km = KMeans(k, n_init=20, random_state=42).fit(pca.transform(a))
    return km.labels_, km.predict(pca.transform(b))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    meta, xy, pre, post = load()
    x = np.column_stack([pre, radial_descriptors(pre, xy), process_table(meta.key).to_numpy(float)])
    delta = post - pre
    weight = 1 / post.var(1)  # only training entries are ever used
    shape = pre - pre.mean(1, keepdims=True)
    lot = meta.lot.to_numpy()
    steady = ~jumping_sites(post)
    splits = {f'seed{s}': list(KFold(5, shuffle=True, random_state=s).split(meta)) for s in SEEDS}
    splits['unseen lot'] = [(np.flatnonzero(lot != v), np.flatnonzero(lot == v)) for v in np.unique(lot)]
    rows = []
    for split, folds in splits.items():
        for train, test in folds:
            for model, ensemble in (('extra trees', False), ('ensemble', True)):
                one = pre[test] + predict(x, delta, weight, train, test, ensemble)
                for k in (2, 3, 4):
                    ltr, lte = cluster(shape, train, test, k)
                    per = one.copy()
                    for c in range(k):
                        a, b = train[ltr == c], np.flatnonzero(lte == c)
                        if len(a) >= 8 and len(b):
                            per[b] = pre[test[b]] + predict(x, delta, weight, a, test[b], ensemble)
                    for j, i in enumerate(test):
                        rows.append(dict(validation='unseen lot' if split == 'unseen lot' else 'known lots',
                                         model=model, clusters=k, one_model=r2_score(post[i], one[j]),
                                         per_cluster=r2_score(post[i], per[j]),
                                         one_model_steady=r2_score(post[i, steady], one[j, steady]),
                                         per_cluster_steady=r2_score(post[i, steady], per[j, steady])))
        print('done', split, flush=True)
    out = pd.DataFrame(rows).groupby(['validation', 'model', 'clusters'])[['one_model', 'per_cluster', 'one_model_steady', 'per_cluster_steady']].mean()
    out.to_csv(OUT / 'incoming_cluster_models.csv')
    print(out.round(3).to_string())


if __name__ == '__main__':
    main()
