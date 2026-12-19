import argparse
import json
import random
import unittest

from convergence import (HERE, alternatives, bind_colours, choose, commit, evaluate,
                         make_task, merge, predict, probes, saved_trace)


class LabTests(unittest.TestCase):
    def setUp(self):
        self.args = argparse.Namespace(seed=731, budget=80)
        self.archive = json.loads((HERE/'block8.json').read_text())
        rng = random.Random(731)
        self.tasks = [make_task(rng, 2) for _ in range(39)]

    def test_order(self):
        a, b, c = ('a',), ('b',), ('c',)
        self.assertEqual(list(merge([a,b,c], [a,c,b], 2)), [a,c])

    def test_archive(self):
        for i, t in enumerate(self.tasks):
            names, apply = bind_colours(t['train'])
            trace = saved_trace(self.archive[i], t['train'], names)
            self.assertEqual(commit(t['train'], trace, apply)[1], len(trace))
        with self.assertRaises(ValueError):
            saved_trace(self.archive[0], t['train'], names)

    def test_shared_mistake(self):
        task = self.tasks[38]
        r = evaluate(task, 38, self.args, None, self.archive, [])
        self.assertTrue(r['agree'])
        self.assertEqual(r['scores']['expand']['query'], r['scores']['active']['query'])
        self.assertFalse(r['scores']['audit']['right'])
        self.assertTrue(r['scores']['active']['right'])
        self.assertEqual(r['scores']['active']['path'], ('tile2', 'crop'))
        changed = dict(task, test=[([[1]], [[0]])])
        other = evaluate(changed, 38, self.args, None, self.archive, [])
        for key in r['scores']:
            for field in ('path', 'query'):
                self.assertEqual(r['scores'][key].get(field), other['scores'][key].get(field))

    def test_no_question_for_equivalent_programs(self):
        train = self.tasks[0]['train']
        _, apply = bind_colours(train)
        fits = [('rot180',), ('flip_lr','flip_ud')]
        self.assertIsNone(choose(fits, probes(train, 123), apply)[0])

    def test_missing_colour(self):
        rng = random.Random(732)
        for _ in range(29):
            t = make_task(rng, 2)
        names, apply = bind_colours(t['train'])
        self.assertEqual(alternatives(t['train'], names, apply), [])
        names, apply = bind_colours(t['train'], expand=True)
        path = alternatives(t['train'], names, apply)[0]
        self.assertEqual(predict(path, [x for x,y in t['test']], apply), [y for x,y in t['test']])


if __name__ == '__main__':
    unittest.main()
