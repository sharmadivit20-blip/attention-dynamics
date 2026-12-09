import unittest
from dataclasses import replace

import numpy as np

from analyze import decisions, summarize
from empirical import evaluate, windows
from model import BASE, Learner, gini, run, top_k


class SimulationTests(unittest.TestCase):
    small = replace(BASE, users=24, creators=16, entrants=4, launch=2, periods=5, warmup=2)

    def test_gini_and_sorted_positions(self):
        self.assertAlmostEqual(gini([1, 1, 1]), 0.)
        self.assertAlmostEqual(gini([0, 0, 3]), 2 / 3)
        np.testing.assert_array_equal(top_k(np.array([[2, 1, 9, 6]]), 3), [[2, 3, 0]])

    def test_learner_only_updates_from_examined_feedback(self):
        learner = Learner(2, 3, 2, np.array([0, 1, 1]))
        slate = np.array([[0, 1], [1, 2]])
        examined = np.array([[True, False], [True, True]])
        clicked = np.array([[True, False], [False, False]])
        prior = learner.score()
        learner.observe(slate, examined, clicked)
        np.testing.assert_array_equal(learner.item_views, [1, 1, 1])
        np.testing.assert_array_equal(learner.item_clicks, [1, 0, 0])
        np.testing.assert_array_equal(learner.topic_views, [[1, 0], [0, 2]])
        self.assertGreater(learner.score()[0, 0], prior[0, 0])

    def test_reproducibility_launch_and_outcome_ranges(self):
        rows = run(4, self.small, .06, trace=True)
        self.assertEqual(rows, run(4, self.small, .06, trace=True))
        self.assertEqual(rows[0]["entrant_share"], 0.)
        self.assertEqual(rows[1]["entrant_share"], 0.)
        self.assertGreater(rows[-1]["entrant_share"], 0.)
        for row in rows:
            self.assertEqual(row["fill"], 1.)
            self.assertEqual(row["retention"], 1.)
            self.assertLessEqual(row["engagement"], 5.)
            for key in ("exposure_gini", "click_gini", "coverage"):
                self.assertTrue(0 <= row[key] <= 1)

    def test_empty_market_does_not_create_ghost_impressions_or_drop_visits(self):
        c = replace(self.small, base_exit=1., examination=(0.,)*5, launch=10)
        rows = run(1, c, trace=True)
        self.assertEqual(rows[0]["fill"], 1.)
        self.assertEqual(rows[0]["retention"], 0.)
        self.assertAlmostEqual(rows[-1]["fill"], 1 / c.periods)
        self.assertEqual(rows[-1]["engagement"], 0.)

    def test_all_random_exploration_couples_policies(self):
        c = replace(self.small, exploration=1.)
        self.assertEqual(run(13, c, .48), run(13, c, policy="popularity"))

    def test_intervals_pair_by_seed_and_tolerances_are_monotone(self):
        rows = []
        for penalty, order in ((0., (1, 2, 3)), (.06, (3, 1, 2))):
            for seed in order:
                row = dict(scenario="reference", period=40, policy="learned",
                           penalty=penalty, seed=seed, engagement=seed / 4 - (0.015 if penalty else 0.),
                           exposure_gini=.8 - penalty)
                row.update({key: 1. for key in ("click_gini", "entrant_share", "coverage",
                                              "retention", "p10_engagement", "fill")})
                rows.append(row)
        summary = summarize(rows)
        self.assertAlmostEqual(summary[1]["engagement_lo"], -.015)
        self.assertEqual([r["qualifies"] for r in decisions(summary)],
                         [False, False, False, True, True, True, True])
        with self.assertRaises(ValueError):
            summarize(rows[:-1])


class EmpiricalTests(unittest.TestCase):
    def test_timestamp_boundaries_and_disjoint_test(self):
        rows = np.repeat(np.arange(100).reshape(-1, 1), 4, axis=1)
        splits = list(windows(rows))
        for train, test in splits:
            self.assertLess(train[:, 3].max(), test[:, 3].min())
        heldout = np.concatenate([test[:, 3] for _, test in splits])
        self.assertEqual(len(heldout), len(set(heldout)))
        self.assertEqual(heldout[-1], 99)

    def test_seen_movies_are_never_ranked_even_with_penalty(self):
        scores = np.array([[-np.inf, .6, .5]])
        result = evaluate(scores, np.ones(3), [{1}], [0], .48, "svd")
        self.assertAlmostEqual(result["coverage"], 2/3)
        self.assertEqual(result["ndcg"], 1.)
        self.assertEqual(result["recall"], 1.)


if __name__ == "__main__":
    unittest.main()
