"""可重复检查报告字数、图片、公式标记与公开提交内容；生成排版预览。"""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data_loader import ROOT, dump_json


def report_checks(path):
    """正文按中文字逐字、连续英文/数字词一次计数，排除代码、图片语法与参考文献。"""
    source = path.read_text(encoding='utf-8')
    body = source[source.index('## 1.'):source.index('## 9.')]
    body = re.sub(r'```.*?```', '', body, flags=re.S)
    body = re.sub(r'!\[[^]]*\]\([^)]+\)', '', body)
    words = len(re.findall(r'[\u4e00-\u9fff]|[A-Za-z0-9]+(?:[.%-][A-Za-z0-9]+)*', body))
    chinese = len(re.findall(r'[\u4e00-\u9fff]', body))
    images = re.findall(r'!\[[^]]*\]\(([^)]+)\)', source)
    assert len(re.findall(r'^# ', source, re.M)) == 1
    assert 1500 <= words <= 3000
    assert len(images) == 6
    assert all((path.parent / image).is_file() for image in images)
    assert not [c for c in source if ord(c) < 32 and c not in '\n\r\t']
    assert source.count('$$') == 2
    assert 'https://github.com/Kiitach/knowledge-representation-lab' in source
    return {'body_words': words, 'chinese_characters': chinese, 'embedded_images': len(images),
            'relative_image_paths_valid': True, 'single_h1': True, 'formula_markers_valid': True,
            'count_method': '第1至8章，含表格/图题/标题，排除代码块、图片语法及引用URL；中文字逐字，连续英文/数字词一次'}


def generate_preview(source):
    """Markdown转HTML供真实浏览器检查，公式用KaTeX渲染。"""
    import markdown
    body = markdown.markdown(source, extensions=['tables', 'fenced_code', 'pymdownx.arithmatex'],
                             extension_configs={'pymdownx.arithmatex': {'generic': True}})
    page = r'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>实验报告排版检查</title>
<link rel="stylesheet" href="../output/preview-assets/katex.min.css">
<style>body{font:16px/1.8 'Microsoft YaHei',sans-serif;max-width:980px;margin:32px auto;padding:0 24px;color:#182c40}img{max-width:100%}table{border-collapse:collapse}td,th{border:1px solid #ccc;padding:6px 12px}pre{background:#f4f6f8;padding:16px;overflow:auto}h1{font-size:27px}h2{border-bottom:1px solid #ddd;padding-bottom:8px}</style><body>'''
    page += body + r'''<script src="../output/preview-assets/katex.min.js"></script>
<script src="../output/preview-assets/auto-render.min.js"></script>
<script>renderMathInElement(document.body,{delimiters:[{left:'\\(',right:'\\)',display:false},{left:'\\[',right:'\\]',display:true}],throwOnError:false});</script></body></html>'''
    (ROOT / 'report/preview.html').write_text(page, encoding='utf-8')


def main():
    """检查本地交付和Git暂存内容；不将本地身份写入公开检查结果。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--staged', action='store_true')
    parser.add_argument('--private-term', action='append', default=[])
    args = parser.parse_args()
    report = ROOT / 'report/实验报告_公开版.md'
    result = report_checks(report)
    generate_preview(report.read_text(encoding='utf-8'))
    tests = (ROOT / 'verification/test_results.txt').read_text(encoding='utf-8')
    assert 'Ran 32 tests' in tests and tests.rstrip().endswith('OK')
    result['tests_passed'] = 32
    result['project_screenshots'] = len(list((ROOT / 'report/assets/screenshots').glob('*.png')))
    result['experiment_figures'] = len(list((ROOT / 'results/figures').glob('*.png')))
    for path in [ROOT / 'app.py', *list((ROOT / 'src').glob('*.py')), *list((ROOT / 'experiments').glob('*.py'))]:
        ast.parse(path.read_text(encoding='utf-8'))
    result['python_syntax_valid'] = True
    ev = json.loads((ROOT / 'results/evaluation.json').read_text(encoding='utf-8'))
    assert abs(ev['reproduction/tutorial-BN/test']['accuracy'] - .978) < 1e-12
    result['tutorial_reproduction_verified'] = True
    numerical = json.loads((ROOT / 'results/extended_case.json').read_text(encoding='utf-8'))['derivation']
    for disease, row in numerical['classes'].items():
        assert abs(row['weight'] / numerical['normalizer'] - numerical['posterior'][disease]) < 1e-12
    result['numerical_derivation_recomputed'] = True
    if args.staged:
        names = subprocess.check_output(['git', 'ls-files', '-z'], cwd=ROOT).decode('utf-8').split('\0')
        names = [name for name in names if name]
        forbidden = ['.venv/', 'reference/', 'output/', 'ddxplus-raw/', '__pycache__/']
        for name in names:
            assert not any(part in name for part in forbidden), name
            path = ROOT / name
            assert path.stat().st_size < 50 * 1024 ** 2, name
            if path.suffix in ['.py', '.md', '.txt', '.json', '.csv', '.js'] or name == '.gitignore':
                text = path.read_text(encoding='utf-8-sig')
                for private in args.private_term:
                    assert private not in text, f'Private identity in {name}'
                assert not re.search(r'(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|sk-[A-Za-z0-9]{25,})', text), name
        result.update(staged_files=len(names), staged_content_scan_passed=True)
    dump_json(ROOT / 'verification/delivery_checks.json', result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
