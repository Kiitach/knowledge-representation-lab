"""从只读原始文件生成可公开的 CC BY 4.0 派生教学子集。"""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data_loader import ROOT, dump_json
from src.raw_data_loader import prepare_raw


def main():
    """保留官方划分、来源行号和固定抽样种子。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw-dir')
    args = parser.parse_args()
    data = prepare_raw(args.raw_dir)
    dump_json(ROOT / 'data/extended_subset.json', data)
    print({k: len(data[k]) for k in ('train', 'validation', 'test')})
    print('extended:', data['extended']['id'], data['extended']['label'])


if __name__ == '__main__':
    main()
