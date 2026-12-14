"""Таблицы и графики для experiments.ipynb. Пользовательские ID не выводим."""
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display

from .evaluation import observations, metrics, RAW, REL

BLUE, TEAL, ORANGE = '#34599B', '#08776F', '#BD5725'


def describe(train, counts):
    columns = ['Читатели', 'Статьи', 'Train', 'Test', 'Всего оценок']
    sizes = [
        [counts['users'], counts['items'], counts['train'], counts['test']],
        [len(train), counts['sample_items'], counts['sample_train'], counts['sample_test']]]
    display(pd.DataFrame([r + [sum(r[2:])] for r in sizes], columns=columns,
                         index=['Архив', 'Подвыборка']))
    print(f"Прошли отбор по train: {counts['eligible']:,}. Из них в пилоте: {counts['pilot']:,}.")
    labels = Counter(v for h in train.values() for v in h.values())
    lengths = np.array([len(h) for h in train.values()])
    popularity = Counter(i for h in train.values() for i in h)
    print(f"Нули: {labels[0]:,}. Единицы: {labels[1]:,} ({labels[1] / sum(labels.values()):.2%}).")
    print(f"Длина истории, медиана и 90-й перцентиль: {np.median(lengths):g} и {np.quantile(lengths, .9):g}.")
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.35), layout='constrained')
    bars = axes[0].bar(['0', '1'], [labels[0], labels[1]], color=[BLUE, TEAL], width=.63)
    shares = [f'{labels[i] / sum(labels.values()):.1%}' for i in (0, 1)]
    axes[0].bar_label(bars, labels=shares, padding=3)
    axes[0].set(ylim=(0, max(labels.values()) * 1.18), xlabel='Оценка', ylabel='Число оценок')
    axes[1].hist(lengths, bins=np.geomspace(lengths.min(), lengths.max()+1, 28), color=BLUE)
    axes[1].axvline(np.median(lengths), color=ORANGE, label='Медиана', linestyle='--')
    axes[1].set(xscale='log', xlabel='Оценок у читателя, лог. шкала', ylabel='Читатели')
    axes[1].legend(frameon=False)
    freq = sorted(popularity.values(), reverse=True)
    axes[2].loglog(range(1, len(freq)+1), freq, color=TEAL, lw=2)
    axes[2].set(xlabel='Ранг статьи, лог. шкала', ylabel='Оценки, лог. шкала')
    for ax, title in zip(axes, ['Оценки в train', 'Длина истории', 'Популярность статей']):
        ax.set_title(title, loc='left', fontweight='bold', fontsize=12)
        ax.spines[['top', 'right']].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis='y', alpha=.18)
    plt.show()


def filter_table(pairs, catalog, scores):
    hold = pairs[pairs.labeled & pairs.fold.eq(0)]
    rows = []
    for label, method, kept in [('До', RAW, False), ('После', REL, True)]:
        check = hold[hold.kept] if kept else hold
        length = (pairs.kept.sum() if kept else len(pairs)) / len(catalog)
        rows.append((label, len(check), check.related.sum(), check.related.mean(), length,
                     scores.loc[scores['Метод'].eq(method), 'Recall@100'].mean()))
    return pd.DataFrame(rows, columns=['Фильтр', 'Пары', 'Связанные', 'Доля связанных',
                                       'Длина i2i', 'Recall@100']).set_index('Фильтр')


def group_quality(users, lists):
    rows, skipped = [], 0
    for anchor, group in observations(users, lists, 'val'):
        target = {i for i, v in group if v == 1}
        if not target:
            skipped += 1
            continue
        rated = dict(group)
        orders = [[i for i, _ in lists[anchor][m] if i in rated] for m in ('rel', 'attr')]
        assert set(orders[0]) == set(orders[1]) == set(rated)
        rows.append((len(rated), len(target), *(metrics(order, target, 10)[1] for order in orders)))
    df = pd.DataFrame(rows, columns=['Размер', 'Лайки', 'По релевантности', 'По аттрактивности'])
    out = []
    for name, g in [('Все с лайком', df), ('Есть и 0, и 1', df[df['Лайки'] < df['Размер']])]:
        out.append([name, len(g), g['Размер'].mean(), g['По релевантности'].mean(),
                    g['По аттрактивности'].mean(), (g['По аттрактивности'] - g['По релевантности']).mean()])
    print('Группы с оценками, но без лайка:', skipped)
    return pd.DataFrame(out, columns=['Группы', 'Число', 'Ср. размер', 'NDCG rel', 'NDCG attr',
                                       'Разница']).set_index('Группы')


def example(pairs, lists, titles):
    # Один пример, выбранный для иллюстрации по заголовку исходной статьи.
    anchor = next(i for i, title in titles.items() if 'капусту в кляре' in title and 'Научили' in title)
    group = lists[anchor]
    scores = pairs[pairs.anchor == anchor].set_index('item')
    ranks = {k: {item: n for n, (item, _) in enumerate(group[k], 1)} for k in ('rel', 'attr')}
    rows = []
    for key, pos in [('raw', -1), ('rel', 0), ('attr', 0)]:
        item = group[key][pos][0]
        row = scores.loc[item]
        rows.append([titles[item][:60] + ('…' if len(titles[item]) > 60 else ''),
                     row.lexical, row.rel, round(row.attr, 4) if row.kept else '—',
                     ranks['rel'].get(item, '—'), ranks['attr'].get(item, '—')])
    return pd.DataFrame(rows, columns=['Кандидат', 'TF-IDF', 'Rel', 'Attr', 'Место rel', 'Место attr'])


def chart(table):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4), sharey=True, layout='constrained')
    for ax, metric in zip(axes, ['Recall@10', 'NDCG@10']):
        values = table[metric]
        colors = [BLUE] * (len(values)-1) + [TEAL]
        bars = ax.barh(values.index, values, height=.59, color=colors)
        fmt = '.2%' if metric == 'Recall@10' else '.4f'
        ax.bar_label(bars, labels=[format(v, fmt) for v in values], padding=5, fontsize=10)
        ax.set_title(metric, loc='left', fontweight='bold')
        ax.set_xlim(0, values.max()*1.34)
        ax.spines[:].set_visible(False)
        ax.tick_params(left=False, bottom=False, labelbottom=False)
    axes[0].invert_yaxis()
    plt.show()
