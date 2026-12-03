"""Exercise the relocated CLI and the provenance manifest end to end."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest
pytest.importorskip('sklearn')
from test_levi_detector import records
from csdetect.io import write_jsonl
from csdetect.levi.experiments import token_digest

ROOT = Path(__file__).resolve().parents[1]


def test_cli_all_configurations_records_executed_sources(tmp_path):
    train, dev = records('train', 'cli_train'), records('dev', 'cli_dev')
    write_jsonl(train, tmp_path / 'train.jsonl')
    write_jsonl(dev, tmp_path / 'dev.jsonl')
    cache = {'lm_id': 'synthetic-test-only', 'training_description': 'Invented scores; no trained LM',
             'records': {r['id']: {'token_sha256': token_digest(r['tokens']),
                         'surprisals': [float(i+1) for i in range(len(r['tokens']))]}
                         for r in train+dev}}
    (tmp_path / 'cache.json').write_text(json.dumps(cache))
    output = tmp_path / 'out'
    subprocess.run([sys.executable, str(ROOT / 'scripts/run_levi_experiments.py'),
                    '--train', str(tmp_path / 'train.jsonl'), '--dev', str(tmp_path / 'dev.jsonl'),
                    '--output', str(output), '--surprisals', str(tmp_path / 'cache.json'),
                    '--experiments', 'G1', 'G1+G2', 'G1+G2+G3', 'G3', 'length', 'format', 'english_share'],
                   cwd=tmp_path, check=True, capture_output=True, text=True)
    manifest = json.loads((output / 'manifest.json').read_text())
    hashes = manifest['code_sha256']
    expected = {'csdetect/levi/features.py', 'csdetect/levi/classifier.py',
                'csdetect/levi/experiments.py', 'scripts/run_levi_experiments.py',
                'csdetect/io.py', 'csdetect/schema.py', 'csdetect/codeswitch.py',
                'csdetect/lm/surprisal.py'}
    assert expected <= hashes.keys()
    assert not any(p.startswith('csdetect/detector/') for p in hashes)
    for path, digest in hashes.items():
        assert digest == hashlib.sha256((ROOT / path).read_bytes()).hexdigest()
    assert 'joblib' in manifest['versions']
    assert len((output / 'dev_scores.jsonl').read_text().splitlines()) == 7 * len(dev)
    assert manifest['status'] == 'development_only_not_final_results'
