"""Минимальные тесты протокола без датасета. Запуск из hw2: python -m unittest."""
import unittest
import numpy as np

from models.data import split
from models.evaluation import (RAW, REL, FINAL, SERVED, evaluate, generate, histories,
                               metrics, observations, pool)


class ProtocolTest(unittest.TestCase):
    def test_split_is_deterministic_and_disjoint(self):
        train = {'u': {str(i): i % 2 for i in range(100)}}
        u, h, a, v = split(train)[0]
        self.assertEqual(split(train), split({'u': dict(reversed(list(train['u'].items())))}))
        self.assertEqual((len(h), len(a), len(v)), (60, 22, 18))
        self.assertEqual(h | a | v, train[u])
        row = [(u, h, a, v)]
        self.assertEqual(dict(histories(row, 'val'))[u], h | a)
        self.assertEqual(dict(histories(row, 'test'))[u], train[u])

    def test_unretrieved_target_affects_both_metrics(self):
        recall, ndcg = metrics(['a'], {'a', 'b'}, 10)
        self.assertEqual(recall, .5)
        self.assertAlmostEqual(ndcg, 1 / (1 + 1 / np.log2(3)))
        self.assertEqual(metrics([], {'a'}, 10), (0., 0.))

    def test_groups_only_contain_observed_pairs(self):
        users = [('u', {'a': 1, 'b': 0}, {'c': 0, 'd': 1}, {'e': 1})]
        items = {'a': {'rel': [(i, 1) for i in 'bcdef']}}
        self.assertEqual(list(observations(users, items, 'fit')), [('a', [('c', 0), ('d', 1)])])
        self.assertEqual(list(observations(users, items, 'val')), [('a', [('e', 1)])])

    def test_pool_excludes_seen_and_keeps_maximum(self):
        lists = {'a': {'rel': [('b', 1.), ('x', .2), ('y', .5)]},
                 'c': {'rel': [('x', .8), ('a', .9)]}}
        self.assertEqual(pool({'a': 1, 'c': 1, 'b': 0}, lists, 'rel'), ['x', 'y'])

    def test_identical_users_and_full_denominators(self):
        known = [('u', {'a': 1}), ('v', {}), ('w', {})]
        held = {'u': {'a': 1, 'b': 1, 'c': 1, 'outside': 1}, 'v': {'b': 1}, 'w': {'c': 0}}
        pred = {u: {RAW: ['b'] if u == 'u' else [], REL: []} for u, _ in known}
        scores, audit = evaluate(pred, known, held, ['a', 'b', 'c'], 10)
        self.assertEqual((audit['В оценке'], audit['Исключено целей'], audit['Допустимые цели']), (2, 2, 3))
        self.assertEqual(scores.groupby('Метод')['Recall@10'].mean().to_dict(), {RAW: .25, REL: 0.})

    def test_no_anchor_does_not_remove_user(self):
        class Empty:
            def rank(self, uid, known):
                return []
        pop = [str(i) for i in range(12)]
        pred = generate([('u', {'0': 0})], {}, pop, Empty())['u']
        self.assertEqual(pred[FINAL], [])
        self.assertEqual(pred[SERVED], pop[1:11])


if __name__ == '__main__':
    unittest.main()
