"""Independent checks for evaluation denominators and train/negative boundaries."""
import math
import json
from pathlib import Path
import tempfile
import unittest
from evidencerank.data import BM25, canonical_training, metrics, sha256, split_training, training_pairs


class IndependentEvaluationTests(unittest.TestCase):
    def test_frozen_run_rejects_changed_data_or_candidates(self):
        from evidencerank.pipeline import CONFIG, MODEL_REVISION, verify_run
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            data, run = root / 'data', root / 'run'
            data.mkdir(); run.mkdir()
            source, candidates = data / 'queries.jsonl', run / 'candidates.json'
            source.write_text('original query text')
            candidates.write_text('{}')
            (run / 'manifest.json').write_text(json.dumps({
                'config': CONFIG, 'model_revision': MODEL_REVISION,
                'data_sha256': {'queries.jsonl': sha256(source)},
                'candidates_sha256': sha256(candidates)}))
            verify_run(data, run)
            source.write_text('changed query text')
            with self.assertRaisesRegex(ValueError, 'dataset changed'):
                verify_run(data, run)
            source.write_text('original query text')
            candidates.write_text('{"injected": []}')
            with self.assertRaisesRegex(ValueError, 'candidate sets changed'):
                verify_run(data, run)

    def test_unlabeled_test_text_excludes_equivalent_training_text(self):
        queries = {'a': {'text': 'Obesity decreases life quality.'},
                   'b': {'text': 'Another claim'},
                   'test': {'text': ' OBESITY decreases life quality! '}}
        canonical, excluded, groups = canonical_training(
            queries, {'a': {'doc1': 1}, 'b': {'doc2': 1}}, ['test'])
        self.assertEqual(excluded, ['a'])
        self.assertEqual(canonical, {'b': {'doc2': 1}})
        self.assertEqual(groups, {'b': ['b']})

    def test_duplicate_train_text_unions_all_positives_before_mining(self):
        queries = {'b': {'text': 'Shared claim!'}, 'a': {'text': 'shared claim.'}}
        judgments = {'b': {'p2': 1, 'p1': 2}, 'a': {'p1': 1}}
        canonical, excluded, groups = canonical_training(queries, judgments, [])
        self.assertEqual(canonical, {'a': {'p1': 2, 'p2': 1}})
        self.assertEqual(groups, {'a': ['a', 'b']})
        self.assertEqual(excluded, [])
        pairs = training_pairs(['a'], canonical, {'a': [('p2', 4), ('p1', 3), ('n', 2)]}, 1)
        self.assertEqual({d for _, d, label in pairs if label == 0}, {'n'})
        reversed_labels = dict(reversed(list(judgments.items())))
        self.assertEqual(canonical_training(queries, judgments, []),
                         canonical_training(queries, reversed_labels, []))

    def test_metric_key_cannot_mislabel_another_cutoff(self):
        with self.assertRaises(ValueError):
            metrics(['gold'], {'gold': 1}, k=5)

    def test_all_gold_positives_are_removed_from_hard_negatives(self):
        labels = {'train-q': {'p1': 1, 'p2': 1}}
        candidates = {'train-q': [('p1', 9), ('p2', 8), ('n1', 7), ('n2', 6), ('n3', 5)]}
        pairs = training_pairs(['train-q'], labels, candidates, negatives=3)
        positives = {did for _, did, label in pairs if label == 1}
        negatives = {did for _, did, label in pairs if label == 0}
        self.assertEqual(positives, {'p1', 'p2'})
        self.assertEqual(negatives, {'n1', 'n2', 'n3'})
        self.assertFalse(positives & negatives)

    def test_missing_positive_candidate_does_not_drop_training_positive(self):
        pairs = training_pairs(['q'], {'q': {'gold': 1}}, {'q': [('neg', 1)]}, negatives=1)
        self.assertIn(('q', 'gold', 1.0), pairs)
        self.assertIn(('q', 'neg', 0.0), pairs)

    def test_insufficient_negatives_after_positive_exclusion_is_an_error(self):
        with self.assertRaises(ValueError):
            training_pairs(['q'], {'q': {'p': 1}}, {'q': [('p', 1), ('n', .5)]}, negatives=2)

    def test_training_pairs_do_not_add_unrequested_queries(self):
        labels = {'train': {'p1': 1}, 'held-out': {'p2': 1}}
        candidates = {'train': [('n1', 1)], 'held-out': [('n2', 1)]}
        pairs = training_pairs(['train'], labels, candidates, negatives=1)
        self.assertEqual({qid for qid, _, _ in pairs}, {'train'})

    def test_split_is_disjoint_exhaustive_deterministic_and_order_independent(self):
        ids = [str(i) for i in range(809)]
        train, validation = split_training(ids, seed=23)
        self.assertFalse(set(train) & set(validation))
        self.assertEqual(set(train) | set(validation), set(ids))
        self.assertEqual(len(validation), 81)
        self.assertEqual((train, validation), split_training(list(reversed(ids)), seed=23))

    def test_recall_denominator_includes_unretrieved_gold(self):
        measured = metrics(['found', 'irrelevant'], {'found': 1, 'missing': 1})
        self.assertAlmostEqual(measured['recall_at_10'], .5)
        self.assertAlmostEqual(measured['mrr_at_10'], 1)
        self.assertLess(measured['ndcg_at_10'], 1)

    def test_graded_ndcg_matches_independent_hand_calculation(self):
        measured = metrics(['noise', 'low', 'high'], {'high': 2, 'low': 1})
        dcg = 1 / math.log2(3) + 3 / math.log2(4)
        idcg = 3 + 1 / math.log2(3)
        self.assertAlmostEqual(measured['ndcg_at_10'], dcg / idcg)
        self.assertAlmostEqual(measured['mrr_at_10'], .5)
        self.assertAlmostEqual(measured['recall_at_10'], 1)

    def test_relevant_item_after_cutoff_does_not_count(self):
        ranking = [f'noise-{i}' for i in range(10)] + ['gold']
        self.assertEqual(metrics(ranking, {'gold': 1}),
                         {'ndcg_at_10': 0, 'mrr_at_10': 0, 'recall_at_10': 0})

    def test_duplicate_ranked_ids_are_not_double_counted(self):
        with self.assertRaises(ValueError):
            metrics(['gold', 'gold'], {'gold': 1})

    def test_bm25_ties_are_reproducible_and_do_not_inject_relevance(self):
        index = BM25({'b': {'text': 'weather report'}, 'a': {'text': 'shipping updates'}})
        self.assertEqual(index.search('unseen-vocabulary', k=2), [('a', 0.0), ('b', 0.0)])
        self.assertEqual(len(index.search('weather', k=1)), 1)


if __name__ == '__main__':
    unittest.main()
