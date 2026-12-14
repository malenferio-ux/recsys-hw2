"""Два прохода по CSV. До финальной оценки testRatings остаются строками."""
import csv
import gzip
import json
import random
import sys
from collections import Counter

SEED = 2412
SAMPLE = 5000
PILOT_SEED = 42
PILOT_SIZE = 5000
csv.field_size_limit(sys.maxsize)


def records(path):
    with gzip.open(path, 'rt', encoding='utf-8-sig', newline='') as stream:
        yield from csv.DictReader(stream)


def ratings(field):
    # Строковые ID в одинарных кавычках, значения — числа.
    return json.loads(field.replace("'", '"'))


def choose(eligible):
    """Воспроизводим резервуар пилота только по ID и исключаем этих читателей."""
    rng = random.Random(PILOT_SEED)
    pilot = eligible[:PILOT_SIZE]
    for n, uid in enumerate(eligible[PILOT_SIZE:], PILOT_SIZE + 1):
        j = rng.randrange(n)
        if j < PILOT_SIZE:
            pilot[j] = uid
    excluded = set(pilot)
    remaining = [u for u in eligible if u not in excluded]
    selected = set(random.Random(SEED).sample(remaining, SAMPLE))
    assert len(selected) == SAMPLE and selected.isdisjoint(excluded)
    return selected


def prepare(folder):
    """Считаем размеры архива, выбираем пользователей только по train."""
    path = folder / 'user_ratings.gz'
    eligible, all_items = [], set()
    counts = Counter()
    for row in records(path):
        train = ratings(row['trainRatings'])
        # Для размера каталога и числа оценок достаточно ключей, без значений test.
        test_keys = row['testRatings'].split("'")[1::2]
        counts.update(users=1, train=len(train), test=len(test_keys))
        all_items.update(train)
        all_items.update(test_keys)
        if len(train) >= 20 and sum(v == 1 for v in train.values()) >= 5:
            eligible.append(row['userId'])
    counts.update(items=len(all_items), eligible=len(eligible), pilot=PILOT_SIZE)
    selected = choose(eligible)
    train, sealed = {}, {}
    for row in records(path):
        uid = row['userId']
        if uid in selected:
            train[uid] = ratings(row['trainRatings'])
            sealed[uid] = row['testRatings']
    assert len(train) == SAMPLE
    train_ids = {i for history in train.values() for i in history}
    test_ids = [i for raw in sealed.values() for i in raw.split("'")[1::2]]
    counts.update(sample_items=len(train_ids.union(test_ids)), sample_test=len(test_ids),
                  sample_train=sum(map(len, train.values())))
    return train, sealed, dict(counts)


def split(train):
    """H — исходная история, A — обучение, V — валидация."""
    rng = random.Random(SEED)
    users = []
    for uid in sorted(train):
        events = sorted(train[uid].items())
        rng.shuffle(events)
        h, a = int(.60 * len(events)), int(.82 * len(events))
        history, fit, val = dict(events[:h]), dict(events[h:a]), dict(events[a:])
        assert len(history | fit | val) == len(events)
        users.append((uid, history, fit, val))
    return users
