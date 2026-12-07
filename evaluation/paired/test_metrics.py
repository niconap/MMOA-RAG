import copy
import unittest
from .metrics import paired, summarize


class TestComparison(unittest.TestCase):
    def test_equal(self):
        rows = {str(i): {'f1': i / 10} for i in range(10)}
        result = paired(rows, rows, 'f1')
        self.assertEqual(result['gain_percentage_points'], 0.)
        self.assertEqual(result['paired_bootstrap_95_percent_interval'], [0., 0.])
        self.assertEqual(result['questions_tied'], 10)

    def test_order_and_sign(self):
        first = {'b': {'em': 1.}, 'a': {'em': 0.}}
        second = {'a': {'em': 1.}, 'b': {'em': 1.}}
        result = paired(first, second, 'em')
        self.assertEqual(result['gain_percentage_points'], 50.)
        self.assertEqual(result['questions_improved'], 1)
        self.assertEqual(result['questions_worsened'], 0)
        self.assertEqual(paired(second, first, 'em')['gain_percentage_points'], -50.)

    def test_id_mismatch(self):
        with self.assertRaises(ValueError):
            paired({'a': {'em': 1}}, {'b': {'em': 1}}, 'em')

    def test_complete_summary_and_missing_records(self):
        records = []
        for i in range(200):
            for variant in ['sft', 'ppo']:
                records.append({'id': str(i), 'variant': variant, 'mode': 'full',
                    'em': float(variant == 'ppo'), 'f1': float(variant == 'ppo'),
                    'prediction': 'answer', 'generator_cap_hit': False,
                    'selected_indices': [0, 1], 'selector_parse_status': 'ok',
                    'selector_strict_format': True, 'selector_cap_hit': False,
                    'rewriter_cap_hit': False, 'candidate_doc_ids': list(map(str, range(10)))})
        result = summarize(records, False)
        self.assertEqual(result['variants']['ppo_full']['EM_percent'], 100.)
        self.assertEqual(result['ppo_minus_sft']['full']['em']['gain_percentage_points'], 100.)
        self.assertEqual(result['ppo_minus_sft']['full']['em']['paired_bootstrap_95_percent_interval'], [100., 100.])
        with self.assertRaises(ValueError):
            summarize(records[:-1], False)

    def test_fixed_document_ablation(self):
        records = []
        for i in range(200):
            for variant in ['sft', 'ppo']:
                for mode in ['full', 'fixed_docs']:
                    records.append({'id': str(i), 'variant': variant, 'mode': mode,
                        'em': float(mode == 'full'), 'f1': float(mode == 'full'),
                        'prediction': 'answer', 'generator_cap_hit': False,
                        'selected_indices': [0], 'selector_parse_status': 'ok',
                        'selector_strict_format': True, 'selector_cap_hit': False,
                        'rewriter_cap_hit': False, 'candidate_doc_ids': ['x'] * 10})
        result = summarize(records, True)
        self.assertEqual(result['ppo_full_minus_fixed_docs']['em']['gain_percentage_points'], 100.)
        self.assertEqual(result['ppo_minus_sft']['full']['em']['gain_percentage_points'], 0.)
        self.assertEqual(result['variants']['ppo_full']['duplicate_candidate_slots'], 1800)


if __name__ == '__main__':
    unittest.main(verbosity=2)
