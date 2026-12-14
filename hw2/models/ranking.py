"""Двудольный граф взаимодействий, текстовые соседи и два бустинга."""
from collections import Counter
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from .data import SEED, records
from .evaluation import observations

CATALOG = 5000
NEIGHBORS = 35
LEXICAL = .09
QUANTILE = .45
FEATURES = ['graph', 'all_graph', 'title_cos', 'title_words', 'title_chars',
            'log_views', 'ctr', 'log_anchor_views']
PAIR_FEATURES = FEATURES + ['rel']


def interactions(users, ix, likes_only):
    rows, cols = [], []
    for u, (_, hist, *_) in enumerate(users):
        for i, v in hist.items():
            if (not likes_only or v == 1) and i in ix:
                rows.append(u)
                cols.append(ix[i])
    return csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)),
                      shape=(len(users), len(ix)))


def interaction_walk(users, ix, likes_only):
    # Два шага случайного блуждания по графу «статья → читатель → статья».
    matrix = interactions(users, ix, likes_only)
    return (normalize(matrix.T, norm='l1') @ normalize(matrix, norm='l1')).tocsr()


def candidates(users, folder):
    views, likes = Counter(), Counter()
    for _, hist, *_ in users:
        views.update(hist.keys())
        likes.update(i for i, v in hist.items() if v == 1)
    ids = sorted(views, key=lambda i: (-views[i], i))[:CATALOG]
    ix = {key: j for j, key in enumerate(ids)}
    names, bodies = {}, {}
    for row in records(folder / 'item_meta.gz'):
        key = row['itemId']
        if key in ix:
            names[key], bodies[key] = row['title'], row['content'][:5000]
    def tfidf(texts):
        return TfidfVectorizer(min_df=2, max_df=.85, sublinear_tf=True,
                               max_features=40000, dtype=np.float32).fit_transform(
                                   [texts.get(key, '') for key in ids])
    titles = csr_matrix(tfidf(names))
    chars = csr_matrix(TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 4), min_df=2,
                                       dtype=np.float32).fit_transform([names.get(i, '') for i in ids]))
    vectors = normalize(TruncatedSVD(n_components=64, random_state=SEED).fit_transform(titles))
    teacher = csr_matrix(tfidf(bodies))
    walks = interaction_walk(users, ix, likes_only=True)
    broad = interaction_walk(users, ix, likes_only=False)
    exposures = np.array([views[i] for i in ids])
    ctr = np.array([(likes[i]+1)/(views[i]+5) for i in ids])
    frames = []
    for a, anchor in enumerate(ids):
        graph = walks[a:a+1].toarray().ravel()
        all_graph = broad[a:a+1].toarray().ravel()
        cos = vectors @ vectors[a]
        graph[a] = all_graph[a] = cos[a] = -1
        def top(scores):
            return [j for j in np.argsort(-scores, kind='stable')[:NEIGHBORS] if scores[j] > 0]
        js = np.array(sorted(set(top(graph)) | set(top(all_graph)) | set(top(cos))), dtype=int)
        lexical = (teacher[js] @ teacher[a].T).toarray().ravel()
        labeled = (teacher[a].nnz > 0) & (teacher[js].getnnz(axis=1) > 0)
        frames.append(pd.DataFrame(dict(anchor=anchor, item=[ids[j] for j in js],
            graph=graph[js], all_graph=all_graph[js], title_cos=cos[js],
            title_words=(titles[js] @ titles[a].T).toarray().ravel(),
            title_chars=(chars[js] @ chars[a].T).toarray().ravel(),
            log_views=np.log1p(exposures[js]),
            ctr=ctr[js], log_anchor_views=np.log1p(exposures[a]), lexical=lexical,
            labeled=labeled, fold=(np.minimum(a,js)*1009 + np.maximum(a,js)*9176) % 5)))
    return pd.concat(frames, ignore_index=True), names, sorted(ids, key=lambda i: (-likes[i], i))


def booster():
    return HistGradientBoostingClassifier(max_iter=90, max_leaf_nodes=15,
        learning_rate=.08, l2_regularization=1, early_stopping=False, random_state=SEED)


def relevance(pairs):
    fit = pairs.labeled & pairs.fold.ne(0)
    pairs['related'] = pairs.lexical >= LEXICAL
    model = booster().fit(pairs.loc[fit, FEATURES], pairs.loc[fit, 'related'])
    pairs['rel'] = model.predict_proba(pairs[FEATURES])[:, 1]
    threshold = pairs.loc[fit, 'rel'].quantile(QUANTILE)
    pairs['kept'] = pairs.rel >= threshold
    return threshold


def make_lists(pairs):
    lists = {}
    for a, group in pairs.groupby('anchor', sort=False):
        group = group.sort_values(['rel', 'item'], ascending=[False, True])
        kept = group[group.kept]
        lists[a] = {'raw': list(zip(group.item, group.rel)), 'rel': list(zip(kept.item, kept.rel))}
        if 'attr' in kept:
            kept = kept.sort_values(['attr', 'item'], ascending=[False, True])
            lists[a]['attr'] = list(zip(kept.item, kept.attr))
    return lists


def attractiveness(users, pairs, lists):
    rows = [(a, i, v) for a, group in observations(users, lists, 'fit') for i, v in group]
    train = pd.DataFrame(rows, columns=['anchor','item','y']).merge(
        pairs[['anchor','item',*PAIR_FEATURES]], on=['anchor','item'], validate='many_to_one')
    model = booster().fit(train[PAIR_FEATURES], train.y)
    pairs['attr'] = np.nan
    kept = pairs.kept
    pairs.loc[kept,'attr'] = model.predict_proba(pairs.loc[kept, PAIR_FEATURES])[:,1]
    return train.y.value_counts()
