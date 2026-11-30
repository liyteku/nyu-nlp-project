"""Run primary Block A train/dev ablations and shortcut probes; test is excluded."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import importlib.metadata
import joblib
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from csdetect.io import read_jsonl, write_jsonl
from csdetect.detector.experiments import run_experiments


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train', required=True, type=Path)
    parser.add_argument('--dev', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--experiments', nargs='+', default=['G1','length','format','english_share'])
    parser.add_argument('--surprisals', type=Path, help='JSON with lm_id, training_description, records')
    parser.add_argument('--l2', type=float, default=0.01)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Choose a new output directory; previous runs are not overwritten')
    try:
        cache = json.loads(args.surprisals.read_text()) if args.surprisals else None
        if cache is not None and not all(cache.get(k) for k in ['lm_id', 'training_description', 'records']):
            raise ValueError('Cache needs lm_id, training_description, records')
        scores, summary, models = run_experiments(read_jsonl(args.train), read_jsonl(args.dev),
            args.experiments, cache['records'] if cache else None, args.l2)
    except (ValueError, RuntimeError, OSError, KeyError) as exc:
        parser.error(str(exc))
    args.output.mkdir(parents=True)
    write_jsonl(scores, args.output/'dev_scores.jsonl')
    joblib.dump(models, args.output/'models.joblib')
    with (args.output/'dev_summary.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    paths = [args.train, args.dev] + ([args.surprisals] if args.surprisals else [])
    manifest = {'status': 'development_only_not_final_results', 'experiments': args.experiments,
                'l2': args.l2, 'input_sha256': {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
                'versions': {p: importlib.metadata.version(p) for p in ['numpy','scipy','scikit-learn']},
                'code_sha256': {str(p.relative_to(Path(__file__).resolve().parents[1])): hashlib.sha256(p.read_bytes()).hexdigest() for p in (Path(__file__).resolve().parents[1]/'csdetect'/'detector').glob('*.py')},
                'lm_id': cache['lm_id'] if cache else None,
                'lm_training_description': cache['training_description'] if cache else None}
    (args.output/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    print(f'Saved development scores and diagnostics to {args.output}. No test data evaluated.')


if __name__ == '__main__':
    main()
