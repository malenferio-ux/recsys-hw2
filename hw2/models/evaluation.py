"""Одна реализация метрик для всех моделей. Вход — готовые ранжирования."""
from collections import Counter
from itertools import islice
import numpy as np
import pandas as pd

from .data import SEED

POPULAR = 'Популярность'
RAW = 'i2i · до фильтра'
REL = 'i2i · релевантность'
ATTR = 'i2i · аттрактивность'
FINAL = 'i2i · персональный бустинг'
SERVED = 'Бустинг + заполнение до 10'


def histories(users, stage):
    if stage not in ('fit', 'val', 'test'):
        raise ValueError(stage)
    for uid, h, a, v in users:
        known = h if stage == 'fit' else h | a
        yield uid, known | v if stage == 'test' else known


def observations(users, lists, stage):
    """Группа — один пользователь и одна положительная опора."""
    assert stage in ('fit', 'val')
    for _, h, a, v in users:
        known, labels = (h, a) if stage == 'fit' else (h | a, v)
        for anchor, value in known.items():
            if value != 1 or anchor not in lists:
                continue
            group = [(item, labels[item]) for item, _ in lists[anchor]['rel']
                     if item not in known and labels.get(item) in (0, 1)]
            if group:
                yield anchor, group


def pool(known, lists, score):
    best = {}
    for anchor, value in known.items():
        if value == 1 and anchor in lists:
            for item, weight in lists[anchor][score]:
                if item not in known:
                    best[item] = max(weight, best.get(item, -np.inf))
    return sorted(best, key=lambda i: (-best[i], i))


def metrics(order, target, k):
    """Для бинарной релевантности IDCG зависит от всех доступных целей."""
    hits = [rank for rank, item in enumerate(order[:k]) if item in target]
    discount = 1 / np.log2(np.arange(k) + 2)
    return len(hits) / len(target), discount[hits].sum() / discount[:min(len(target), k)].sum()


def generate(histories_by_user, lists, popularity, ranker=None, k=10):
    """Собираем выдачу без доступа к отложенным оценкам."""
    result = {}
    for uid, known in histories_by_user:
        raw = pool(known, lists, 'raw')
        kept = pool(known, lists, 'rel')
        orders = {RAW: raw[:k], REL: kept[:k]}
        if ranker is not None:
            popular = list(islice((i for i in popularity if i not in known), k))
            attr = pool(known, lists, 'attr')
            final = ranker.rank(uid, known)
            assert set(final) == set(attr) == set(kept)
            orders.update({POPULAR: popular, ATTR: attr[:k], FINAL: final[:k]})
            # Бэкап нужен только для коротких списков. Считаем его отдельной строкой.
            orders[SERVED] = list(dict.fromkeys(final[:k] + popular))[:k]
            assert len(orders[SERVED]) == k
        assert all(not set(o).intersection(known) and len(set(o)) == len(o)
                   for o in orders.values())
        result[uid] = orders
    return result


def evaluate(predictions, histories_by_user, held, popularity, k):
    """Общий контур фильтрации, включая пользователей с нулём попаданий."""
    catalog = set(popularity)
    scores, audit = [], Counter()
    for uid, known in histories_by_user:
        positives = {i for i, v in held[uid].items() if v == 1}
        target = (positives & catalog) - known.keys()
        audit.update({'Читатели': 1, 'Лайки': len(positives),
                      'Вне каталога': len(positives - catalog),
                      'Уже известны': len(positives & catalog & known.keys()),
                      'Допустимые цели': len(target)})
        if not target:
            audit['Без целей'] += 1
            continue
        for method, order in predictions[uid].items():
            rec, ndcg = metrics(order, target, k)
            scores.append((uid, method, rec, ndcg, len(order[:k])))
    audit['В оценке'] = audit['Читатели'] - audit['Без целей']
    audit['Исключено целей'] = audit['Лайки'] - audit['Допустимые цели']
    frame = pd.DataFrame(scores, columns=['uid', 'Метод', f'Recall@{k}', f'NDCG@{k}', 'Длина'])
    assert frame.groupby('Метод').size().eq(audit['В оценке']).all()
    return frame, pd.Series(audit)


def summary(scores):
    return scores.groupby('Метод', sort=False).mean(numeric_only=True)


def difference(scores, first, second, n=1500):
    """Парный bootstrap по пользователям, 95%-й процентильный интервал."""
    rows = []
    rng = np.random.default_rng(SEED)
    for metric in ('Recall@10', 'NDCG@10'):
        wide = scores.pivot(index='uid', columns='Метод', values=metric)
        delta = (wide[second] - wide[first]).to_numpy()
        boot = [rng.choice(delta, len(delta)).mean() for _ in range(n)]
        rows.append((metric, delta.mean(), *np.quantile(boot, [.025, .975])))
    return pd.DataFrame(rows, columns=['Метрика', 'Разница', '2,5%', '97,5%']).set_index('Метрика')
