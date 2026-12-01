"""用已有gh授权核对远程公开仓库、HEAD及全部Git blob，不读取凭据。"""
from datetime import datetime, timezone
import argparse
import json
from pathlib import Path
import subprocess
import sys
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data_loader import ROOT, dump_json


def command(args):
    """参数数组调用CLI，不调用shell、不提取认证令牌。"""
    return subprocess.check_output(args, cwd=ROOT).decode('utf-8').strip()


def main():
    """把某一已推送提交的实际核对结果保存为快照。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default='verification/local_final_remote.json')
    args = parser.parse_args()
    repo = 'Kiitach/knowledge-representation-lab'
    info = json.loads(command(['gh', 'api', f'repos/{repo}']))
    branch = command(['git', 'branch', '--show-current'])
    head = command(['git', 'rev-parse', 'HEAD'])
    remote = json.loads(command(['gh', 'api', f'repos/{repo}/git/ref/heads/{branch}']))['object']['sha']
    assert head == remote
    assert info['private'] is False
    local_tree = command(['git', 'ls-tree', '-r', '-z', 'HEAD']).split('\0')
    local = {line.split('\t', 1)[1]: line.split('\t', 1)[0].split()[2] for line in local_tree if line}
    tree = json.loads(command(['gh', 'api', f'repos/{repo}/git/trees/{remote}?recursive=1']))
    assert not tree.get('truncated')
    remote_files = {r['path']: r['sha'] for r in tree['tree'] if r['type'] == 'blob'}
    assert local == remote_files
    request = urllib.request.Request(info['html_url'], headers={'User-Agent': 'Mozilla/5.0'})
    with urllib.request.urlopen(request, timeout=30) as response:
        status = response.status
    assert status == 200
    assert 'README.md' in local and 'requirements.txt' in local and 'src/inference.py' in local
    assert 'report/实验报告_公开版.md' in local
    assert len([p for p in local if p.startswith('report/assets/screenshots/')]) == 4
    assert not any('ddxplus-raw' in p or '.venv/' in p or 'reference/' in p for p in local)
    record = {'verified_at_utc': datetime.now(timezone.utc).isoformat(), 'repository': info['html_url'],
              'public': not info['private'], 'anonymous_http_status': status,
              'branch': branch, 'local_head': head, 'remote_head': remote, 'heads_match': True,
              'blob_count': len(local), 'all_committed_blobs_match': True,
              'readme_report_source_dependencies_present': True, 'report_screenshots_present': 4,
              'large_original_data_and_environment_absent': True,
              'scope': '此文件记录被核对的已推送提交，不宣称自身文件已存在于该提交；最后一次核对另保存在忽略的local_final_remote.json'}
    dump_json(ROOT / args.output, record)
    print(json.dumps(record, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
