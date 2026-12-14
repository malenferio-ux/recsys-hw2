"""Персональная сортировка без расширения уже отфильтрованных i2i-списков."""
from hashlib import blake2b

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from .data import SEED
from .ranking import booster, interactions

RIDGE = 80
MISSING = 80


def fold(uid):
    return int.from_bytes(blake2b(uid.encode(), digest_size=8).digest(), 'big') % 2


def ease(matrix):
    """Решение EASE с нулевой диагональю и L2-регуляризацией."""
    gram = (matrix.T @ matrix).toarray()
    gram.flat[::gram.shape[0] + 1] += RIDGE
    factor = cho_factor(gram, overwrite_a=True, check_finite=False)
    inverse = cho_solve(factor, np.eye(gram.shape[0], dtype=gram.dtype), check_finite=False)
    weights = -inverse / np.diag(inverse)
    np.fill_diagonal(weights, 0)
    return np.ascontiguousarray(weights)


class PersonalRanker:
    def __init__(self, users, lists, catalog):
        self.items = sorted(catalog)
        self.index = {i: j for j, i in enumerate(self.items)}
        self.edges = {}
        for anchor, group in lists.items():
            items = np.array([self.index[i] for i, _ in group['rel']], dtype=int)
            rel = np.array([r for _, r in group['rel']])
            attr = dict(group['attr'])
            self.edges[self.index[anchor]] = items, rel, np.array([attr[i] for i, _ in group['rel']])

        # Признаки EASE для каждого читателя построены по другой половине читателей.
        folds = np.array([fold(u[0]) for u in users])
        seen = interactions(users, self.index, False)
        liked = interactions(users, self.index, True)
        self.weights = [(ease(seen[folds != f]), ease(liked[folds != f])) for f in (0, 1)]
        total = np.asarray(seen.sum(axis=0)).ravel()
        pos = np.asarray(liked.sum(axis=0)).ravel()
        self.stats = np.column_stack([np.log1p(total), np.log1p(pos), (pos + 1) / (total + 5)])

    def features(self, uid, known):
        seen = np.array([self.index[i] for i in known if i in self.index], dtype=int)
        likes = np.array([self.index[i] for i, v in known.items()
                          if i in self.index and v == 1], dtype=int)
        count, total, best, attr = np.zeros((4, len(self.items)))
        for anchor in likes:
            js, r, a = self.edges[anchor]
            count[js] += 1
            total[js] += r
            best[js] = np.maximum(best[js], r)
            attr[js] = np.maximum(attr[js], a)
        count[seen] = 0
        js = np.flatnonzero(count)
        exposures, positive = self.weights[fold(uid)]

        def score(weights, anchors):
            return weights[anchors].sum(axis=0)[js]

        x = np.column_stack([self.stats[js], np.log1p(count[js]), total[js], best[js],
                             count[js] / max(1, len(likes)), np.full(len(js), len(seen)),
                             np.full(len(js), len(likes)), score(exposures, seen),
                             score(exposures, likes), score(positive, likes)])
        # Парная аттрактивность обучалась на A. В признаки обучения её не включаем.
        return js, x.astype(np.float32), attr[js]

    def fit(self, users):
        rng = np.random.default_rng(SEED)
        rows, rated, y, weights = [], [], [], []
        for uid, h, fit, _ in users:
            js, x, _ = self.features(uid, h)
            labels = np.array([fit.get(self.items[j], -1) for j in js])
            obs, missing = np.flatnonzero(labels >= 0), np.flatnonzero(labels < 0)
            sample = rng.choice(missing, min(len(missing), MISSING), replace=False)
            take = np.r_[obs, sample]
            rows.append(x[take])
            rated.extend(labels[take] >= 0)
            y.extend(labels[take])
            # Коррекция вероятности включения для подвыборки ненаблюдаемых пар.
            weights.extend([1.] * len(obs) + [len(missing) / max(1, len(sample))] * len(sample))
        x = np.concatenate(rows)
        mask, y = np.array(rated), np.array(y)
        self.observed = booster().fit(x, mask, sample_weight=weights)
        assert set(y[mask]) == {0, 1}
        self.like = booster().fit(x[mask], y[mask])
        return {'Есть оценка': int(mask.sum()), 'Из них лайки': int((y == 1).sum()),
                'Без оценки, выборка': int((~mask).sum())}

    def rank(self, uid, known):
        js, x, attr = self.features(uid, known)
        if not len(js):
            return []
        p_observed = self.observed.predict_proba(x)[:, 1]
        p_like = self.like.predict_proba(x)[:, 1]
        score = p_observed * (p_like + attr) / 2
        return [self.items[j] for j in js[np.argsort(-score, kind='stable')]]
