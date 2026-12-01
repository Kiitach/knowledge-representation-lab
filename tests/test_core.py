"""以手算、独立枚举、直接公式和真实数据验证核心机制。"""
import itertools
import math
from pathlib import Path
import unittest

from src.bayes import check_network, estimate_network
from src.data_loader import ROOT, load_course, split_validation
from src.decision_tree import build_tree, entropy, extract_rules, information_gain, predict, tree_size
from src.inference import Factor, direct_posterior, enumerate_posterior, infer
from src.raw_data_loader import load_prepared, parse_evidences, encode_row


def tiny_network():
    """三节点链，验证通用算法而非只验证星形快捷公式。"""
    return {'A': {'parents': (), 'domain': (0, 1), 'cpt': {(0,): .6, (1,): .4}},
            'B': {'parents': ('A',), 'domain': (0, 1),
                  'cpt': {(0, 0): .8, (0, 1): .2, (1, 0): .3, (1, 1): .7}},
            'C': {'parents': ('B',), 'domain': (0, 1),
                  'cpt': {(0, 0): .9, (0, 1): .1, (1, 0): .2, (1, 1): .8}}}


class FactorTests(unittest.TestCase):
    """因子的输入输出以具体数字为预期。"""
    def test_restrict_positive_negative_unknown(self):
        f = Factor(('D', 'S'), {('a', 0): .2, ('a', 1): .8, ('b', 0): .9, ('b', 1): .1})
        self.assertEqual(f.restrict({'S': 1}).table, {('a',): .8, ('b',): .1})
        self.assertEqual(f.restrict({'S': 0}).table, {('a',): .2, ('b',): .9})
        self.assertEqual(f.restrict({}), f)

    def test_multiply_shared_columns_different_order(self):
        a = Factor(('X', 'Y'), {(0, 1): 2, (1, 0): 3})
        b = Factor(('Z', 'X'), {(4, 0): 5, (4, 1): 7})
        self.assertEqual(a.multiply(b).table, {(0, 1, 4): 10, (1, 0, 4): 21})

    def test_disjoint_and_scalar(self):
        a = Factor(('X',), {(0,): 2, (1,): 3})
        self.assertEqual(a.multiply(Factor((), {(): 4})).table, {(0,): 8, (1,): 12})
        self.assertEqual(len(a.multiply(Factor(('Y',), {(0,): 1, (1,): 1})).table), 4)

    def test_sum_out_and_normalize(self):
        f = Factor(('D', 'S'), {('a', 0): .04, ('a', 1): .16, ('b', 0): .72, ('b', 1): .08})
        self.assertAlmostEqual(f.sum_out('S').table['a',], .2)
        n, z = f.restrict({'S': 1}).normalize()
        self.assertAlmostEqual(z, .24)
        self.assertAlmostEqual(n.table['a',], 2 / 3)

    def test_zero_factor_rejected(self):
        with self.assertRaises(ValueError):
            Factor(('x',), {(0,): 0}).normalize()


class InferenceTests(unittest.TestCase):
    """独立求和校验一般离散网络。"""
    def test_generic_network_matches_enumeration(self):
        net = tiny_network()
        for query in net:
            for evidence in ({}, {k: 1 for k in net if k != query}):
                result = infer(net, evidence, query=query)['posterior']
                expected = enumerate_posterior(net, evidence, query)
                for d in expected:
                    self.assertAlmostEqual(result[d], expected[d], places=12)

    def test_all_orders_generic_network(self):
        net = tiny_network()
        results = [infer(net, {}, query='A', order=o)['posterior'] for o in itertools.permutations(['B', 'C'])]
        self.assertAlmostEqual(results[0][1], results[1][1], places=12)

    def test_manual_chain(self):
        # P(C=1|A=1)=0.3*0.1+0.7*0.8=0.59
        result = infer(tiny_network(), {'A': 1}, query='C')
        self.assertAlmostEqual(result['posterior'][1], .59)

    def test_invalid_evidence_order_query(self):
        net = tiny_network()
        for args in [({'C': 9}, None), ({'wrong': 1}, None), ({}, ['B', 'B'])]:
            with self.assertRaises(ValueError):
                infer(net, args[0], query='A', order=args[1])
        with self.assertRaises(ValueError):
            infer(net, {'A': 1}, query='A')

    def test_numerical_underflow(self):
        features = {f'S{i}': {'domain': [0, 1]} for i in range(1100)}
        rows = [{'x': {k: 0 for k in features}, 'label': d} for d in ['a', 'b']]
        net = estimate_network(rows, features, ['a', 'b'])
        result = infer(net, dict.fromkeys(features, 1), trace=False)
        self.assertEqual(result['posterior'], {'a': .5, 'b': .5})
        self.assertTrue(math.isfinite(result['log_normalizer']))
        self.assertEqual(result['normalizer'], 0)  # exp(logZ)下溢可披露，但后验仍正确。


class DataModelTests(unittest.TestCase):
    """实际课程与完整来源派生子集检查。"""
    @classmethod
    def setUpClass(cls):
        """只加载一次小型课程数据和派生子集。"""
        cls.course = load_course()
        cls.raw = load_prepared()
        cls.net = estimate_network(cls.course['train'], cls.course['features'], cls.course['labels'])

    def test_course_schema_and_bit_decoding(self):
        self.assertEqual((len(self.course['train']), len(self.course['test'])), (4000, 1000))
        self.assertEqual(self.course['train'][0]['x']['E_201'], (20495 >> 2) & 1)
        self.assertEqual(self.course['train'][0]['x']['age'], '18–39')
        self.assertEqual(self.course['train'][0]['label'], 'urti')

    def test_labels_and_ids_never_features(self):
        banned = {'label', 'id', 'PATHOLOGY', 'DIFFERENTIAL_DIAGNOSIS', 'INITIAL_EVIDENCE'}
        for data in [self.course, self.raw]:
            for row in data['train'] + data['test']:
                self.assertFalse(banned & row['x'].keys())

    def test_split_reproducible_and_disjoint(self):
        first = split_validation(self.course['train'])
        second = split_validation(self.course['train'])
        self.assertEqual(first, second)
        self.assertEqual(tuple(map(len, first)), (3200, 800))
        self.assertFalse({r['id'] for r in first[0]} & {r['id'] for r in first[1]})
        self.assertFalse({r['id'] for r in self.raw['train'] + self.raw['validation']} & {r['id'] for r in self.raw['test']})

    def test_cpt_probability_and_prior(self):
        self.assertTrue(check_network(self.net))
        for node in self.net.values():
            self.assertTrue(all(0 < p <= 1 for p in node['cpt'].values()))
        result = infer(self.net, {})['posterior']
        for d, p in result.items():
            self.assertAlmostEqual(p, self.net['Disease']['cpt'][d,], places=12)

    def test_smoothing_zero_and_multivalued(self):
        rows = [{'label': 'a', 'x': {'s': 'x'}}]
        net = estimate_network(rows, {'s': {'domain': ['x', 'y', 'z']}}, ['a', 'b'], 1)
        self.assertAlmostEqual(net['s']['cpt']['a', 'y'], 1 / 4)
        self.assertAlmostEqual(net['s']['cpt']['b', 'z'], 1 / 3)
        self.assertTrue(check_network(net))

    def test_unknown_training_not_negative(self):
        rows = [{'label': 'a', 'x': {'s': 1}}, {'label': 'a', 'x': {}}]
        net = estimate_network(rows, {'s': {'domain': [0, 1]}}, ['a'])
        self.assertAlmostEqual(net['s']['cpt']['a', 1], 2 / 3)

    def test_direct_validation_and_sum(self):
        for evidence in [{}, {'E_201': 1}, {'E_201': 0}, {'E_201': 1, 'E_123': 0}]:
            result = infer(self.net, evidence)['posterior']
            expected = direct_posterior(self.net, evidence)
            self.assertAlmostEqual(sum(result.values()), 1, places=12)
            for d in expected:
                self.assertAlmostEqual(result[d], expected[d], places=12)

    def test_unknown_differs_from_negative(self):
        prior = infer(self.net, {})['posterior']
        negative = infer(self.net, {'E_123': 0})['posterior']
        self.assertGreater(max(abs(prior[d] - negative[d]) for d in prior), .05)
        self.assertEqual(infer(self.net, {'E_201': 1})['eliminations'], 15)

    def test_raw_binary_categorical_multi_encoding(self):
        definitions = {'B': {'data_type': 'B'}, 'C': {'data_type': 'C', 'possible-values': [0, 1]},
                       'M': {'data_type': 'M', 'possible-values': ['x', 'y']}}
        parsed = parse_evidences("['B','C_@_1','M_@_y','M_@_x']", definitions)
        self.assertEqual(parsed, {'B': 1, 'C': '1', 'M': 'x|y'})
        with self.assertRaises(ValueError):
            parse_evidences("['C_@_0','C_@_1']", definitions)
        with self.assertRaises((ValueError, SyntaxError)):
            parse_evidences("__import__('os').getcwd()", definitions)

    def test_raw_case_provenance_and_candidate_novelty(self):
        case = self.raw['extended']
        self.assertEqual(case['id'], 'test.csv:row-1')
        self.assertEqual(case['label'], 'GERD')
        self.assertFalse(set(self.raw['labels']) & {'URTI', 'Bronchitis', 'Pneumonia', 'Influenza', 'Allergic sinusitis'})
        self.assertEqual(self.raw['meta']['cross_split_identical_full_inputs'], 0)
        self.assertEqual([len(self.raw[k]) for k in ['train', 'validation', 'test']], [1920, 480, 600])

    def test_raw_model_domains_and_inference(self):
        net = estimate_network(self.raw['train'], self.raw['features'], self.raw['labels'])
        self.assertEqual(len(net['E_56']['domain']), 11)
        self.assertIn('__OTHER__', net['E_54']['domain'])
        self.assertTrue(check_network(net))
        result = infer(net, self.raw['extended']['x'])['posterior']
        expected = direct_posterior(net, self.raw['extended']['x'])
        for d in expected:
            self.assertAlmostEqual(result[d], expected[d], places=12)

    def test_original_raw_case_if_available(self):
        """本地有原始目录时核对原记录；克隆后无原始数据则明确跳过。"""
        import csv
        from src.raw_data_loader import locate_raw, read_definitions
        try:
            root = locate_raw()
        except FileNotFoundError:
            self.skipTest('未配置完整原始数据')
        definitions, _ = read_definitions(root)
        with (root / 'test.csv').open(encoding='utf-8', newline='') as f:
            raw = next(csv.DictReader(f))
        self.assertEqual(raw['PATHOLOGY'], self.raw['extended']['label'])
        self.assertEqual(int(raw['AGE']), self.raw['extended']['age'])
        self.assertTrue(parse_evidences(raw['EVIDENCES'], definitions))


class TreeTests(unittest.TestCase):
    """用教材玩具计数检验信息论与规则。"""
    def setUp(self):
        """20个A、80个B，其中咳嗽阳性分别16和8。"""
        self.rows = [{'label': label, 'x': {'cough': value}}
                     for label, value, n in [('a', 1, 16), ('a', 0, 4), ('b', 1, 8), ('b', 0, 72)]
                     for _ in range(n)]

    def test_entropy_and_information_gain(self):
        self.assertAlmostEqual(entropy(self.rows), .7219280948873623)
        gain, _ = information_gain(self.rows, 'cough')
        self.assertAlmostEqual(gain, .27545818553562473, places=10)
        self.assertEqual(entropy([]), 0)

    def test_prediction_rules_coverage_and_size(self):
        tree = build_tree(self.rows, ['cough'], None, 1)
        self.assertEqual(predict(tree, {'cough': 1})['label'], 'a')
        self.assertEqual(predict(tree, {'cough': 0})['label'], 'b')
        self.assertEqual(tree_size(tree), {'nodes': 3, 'leaves': 2, 'depth': 1})
        self.assertEqual(sum(r['n'] for r in extract_rules(tree)), 100)

    def test_unknown_fallback_and_unseen_branch(self):
        tree = build_tree(self.rows, ['cough'])
        for evidence in [{}, {'cough': None}, {'cough': 2}]:
            result = predict(tree, evidence)
            self.assertEqual(result['label'], 'b')
            self.assertTrue(result['fallback'])
            self.assertEqual(result['path'][0]['n'], 100)

    def test_prepruning_min_leaf_and_depth(self):
        self.assertEqual(tree_size(build_tree(self.rows, ['cough'], None, 30))['nodes'], 1)
        self.assertEqual(tree_size(build_tree(self.rows, ['cough'], 0, 1))['nodes'], 1)

    def test_reproducible_tree(self):
        self.assertEqual(build_tree(self.rows, ['cough']), build_tree(self.rows, ['cough']))


if __name__ == '__main__':
    unittest.main()
