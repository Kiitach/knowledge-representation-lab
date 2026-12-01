"""实际执行 Streamlit 应用，核对证据编辑、重置、配置和拓展数据。"""
import unittest

from streamlit.testing.v1 import AppTest
from src.data_loader import ROOT, load_course, split_validation
from src.bayes import estimate_network
from src.inference import direct_posterior


class AppTests(unittest.TestCase):
    """以 Streamlit 会话运行真实 app.py，不模拟推理输出。"""
    def setUp(self):
        """新建隔离应用会话。"""
        self.app = AppTest.from_file(str(ROOT / 'app.py')).run(timeout=30)

    def select(self, label):
        """按可见控件名称定位。"""
        return next(s for s in self.app.selectbox if s.label == label)

    def posterior(self):
        """读取界面实际显示的概率表，而非测试专用内部状态。"""
        frame = next(d.value for d in self.app.dataframe if '后验概率 / %' in d.value.columns)
        return dict(zip(frame['疾病'], frame['后验概率 / %'] / 100))

    def eliminations(self):
        """读取真实渲染的消元次数。"""
        return int(next(m.value for m in self.app.metric if m.label == '隐藏变量消元'))

    def test_page_loads_and_matches_core(self):
        self.assertFalse(self.app.exception)
        course = load_course()
        train, _ = split_validation(course['train'])
        net = estimate_network(train, course['features'], course['labels'], .1)
        x = {k: v for k, v in course['test'][156]['x'].items() if k in course['features']}
        expected = direct_posterior(net, x)
        shown = self.posterior()
        for disease, value in expected.items():
            self.assertAlmostEqual(shown[course['labels'][disease]], value, places=12)
        self.assertEqual(self.eliminations(), 0)

    def test_unknown_fallback_and_reset(self):
        self.select('COPD 史 · E_123').set_value(None).run()
        self.assertFalse(self.app.exception)
        self.assertEqual(self.eliminations(), 1)
        self.assertTrue(any('回退' in w.value for w in self.app.warning))
        next(b for b in self.app.button if b.label == '重置病例').click().run()
        self.assertEqual(self.eliminations(), 0)

    def test_change_evidence_updates_output(self):
        before = self.posterior()
        self.select('COPD 史 · E_123').set_value(1).run()
        after = self.posterior()
        self.assertNotEqual(before, after)
        self.assertFalse(self.app.exception)

    def test_no_evidence_equals_prior_and_order(self):
        next(b for b in self.app.button if b.label == '全部设为不知道').click().run()
        self.assertEqual(self.eliminations(), 16)
        before = self.posterior()
        self.select('变量消元顺序').set_value('逆序').run()
        after = self.posterior()
        for d in before:
            self.assertAlmostEqual(before[d], .2, places=12)
            self.assertAlmostEqual(before[d], after[d], places=12)

    def test_extended_case_and_parameters(self):
        self.select('数据集').set_value('完整来源四分类').run(timeout=30)
        self.assertFalse(self.app.exception)
        self.assertTrue(any('test.csv:row-1' in h.value for h in self.app.subheader))
        self.assertEqual(max(self.posterior(), key=self.posterior().get), '胃食管反流')
        self.select('拉普拉斯平滑系数 α').set_value(5.0).run()
        self.select('ID3 最大深度').set_value(2).run()
        self.assertFalse(self.app.exception)
        self.assertTrue(any('深度 2；' in c.value for c in self.app.caption))


if __name__ == '__main__':
    unittest.main()
