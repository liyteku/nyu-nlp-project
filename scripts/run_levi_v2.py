"""Independent v2 development cross-check; no test scoring or main-output writes.

Uses the official balanced training IDs and in-domain dev population. L2 is fixed
in advance (default .01), unlike the main detector's dev-selected L2 grid.
"""
from pathlib import Path
import argparse
from collections import Counter
import gc
import hashlib
import importlib.metadata
import json
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import v2_lab as v2
from csdetect.codeswitch import script_tags
from csdetect.levi.classifier import MaxEntDetector
from csdetect.levi.experiments import ABLATIONS
from csdetect.levi.features import extract_features, probe_features, PROBES
from csdetect.lm.trigram import TrigramLM
from sklearn.metrics import roc_auc_score


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_development():
    # Do not retain test records in v2's global loader. Use its exact sampling
    # function after explicitly retaining only train/dev from the mixed files.
    paths = [v2.V2 / 'records.jsonl', *sorted(v2.V2.glob('ai_openrouter*.jsonl'))]
    if (v2.V2 / 'cred.jsonl').exists():
        paths.append(v2.V2 / 'cred.jsonl')
    rows = []
    for path in paths:
        with path.open(encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    if r['split'] in ('train', 'dev'):
                        rows.append(r)
    if len({r['id'] for r in rows}) != len(rows):
        raise ValueError('Duplicate train/dev IDs')
    v2._ALL[:] = rows
    train = v2.training_mix('balanced')
    dev = [r for r in v2.load('dev') if v2.platform(r) in v2.IN_DOMAIN]
    validate_selected(train, dev)
    return train, dev, paths


def validate_selected(train, dev):
    for rows, split in ((train, 'train'), (dev, 'dev')):
        if not rows or any(r['split'] != split for r in rows):
            raise ValueError('Only the intended train/dev splits are allowed')
        if {r['provenance'] for r in rows} != {'human', 'ai'}:
            raise ValueError('Both classes required')
        if any(not r.get('tokens') for r in rows):
            raise ValueError('Stored tokens required')
    for field in ('id', 'group_id', 'text'):
        if {r[field] for r in train} & {r[field] for r in dev}:
            raise ValueError(f'Train/dev overlap: {field}')
    if any(v2.family(r) in v2.HELD_OUT for r in train if r['provenance'] == 'ai'):
        raise ValueError('Held-out generator in training')


def auc(rows, scores):
    labels = [r['provenance'] == 'ai' for r in rows]
    return float(roc_auc_score(labels, scores)) if len(set(labels)) == 2 else None


def metrics(rows, scores):
    out = {'auroc': auc(rows, scores)}
    for field, getter in [('platform', v2.platform), ('condition', lambda r: r['condition'])]:
        out['auroc_by_' + field] = {}
        for val in sorted({getter(r) for r in rows}):
            ix = [i for i, r in enumerate(rows) if getter(r) == val]
            out['auroc_by_' + field][val] = auc([rows[i] for i in ix], scores[ix])
    families = sorted({v2.family(r) for r in rows if r['provenance'] == 'ai'})
    by_family = {}
    for fam in families:
        ix = [i for i, r in enumerate(rows) if r['provenance'] == 'human' or v2.family(r) == fam]
        by_family[fam] = auc([rows[i] for i in ix], scores[ix])
    out['auroc_by_family'] = by_family
    out['mean_family_auroc'] = float(np.mean([x for x in by_family.values() if x is not None]))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--l2', type=float, default=.01)
    args = ap.parse_args()
    if args.output.exists():
        ap.error('Use a fresh output directory')
    if not np.isfinite(args.l2) or args.l2 < 0:
        ap.error('L2 must be finite and nonnegative')
    train, dev, paths = load_development()
    args.output.mkdir(parents=True)
    configs = ['length', 'format', 'english_share', 'G3', 'G1', 'G1+G2', 'G1+G2+G3']
    source_paths = [Path(__file__), ROOT/'scripts/v2_lab.py', *sorted((ROOT/'csdetect').rglob('*.py'))]
    manifest = {'status': 'running_development_only', 'l2': args.l2,
                'l2_selection': 'fixed before development scores; no grid tuning',
                'train': v2.describe_mix(train), 'n_dev': len(dev),
                'dev_labels': dict(Counter(r['provenance'] for r in dev)),
                'input_sha256': {str(p.relative_to(ROOT)): sha(p) for p in paths + [v2.LM_PATH]},
                'code_sha256': {str(p.relative_to(ROOT)): sha(p) for p in source_paths},
                'versions': {p: importlib.metadata.version(p) for p in ['numpy', 'scipy', 'scikit-learn']},
                'configurations': configs}
    for name, rows in [('train', train), ('dev', dev)]:
        manifest[name + '_id_sha256'] = hashlib.sha256('\n'.join(sorted(r['id'] for r in rows)).encode()).hexdigest()
    def save():
        (args.output/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    save()
    rows = train + dev
    lm = None
    numeric = None
    summary = {}
    print(f'Selected {len(train)} train, {len(dev)} dev; L2={args.l2}', flush=True)
    for name in configs:
        t = time.time()
        if name in PROBES:
            feats = [probe_features(r['text'], r['tokens'], script_tags(r['tokens']), name) for r in rows]
        else:
            if name != 'G1' and numeric is None:
                lm = TrigramLM.load(v2.LM_PATH)
                numeric = []
                for i, r in enumerate(rows):
                    numeric.append(extract_features(r['text'], r['tokens'], lm, ('G2', 'G3')))
                    if i % 5000 == 0:
                        print(f'LM features {i}/{len(rows)}', flush=True)
                del lm
                gc.collect()
            groups = ABLATIONS[name]
            feats = []
            for i, r in enumerate(rows):
                f = extract_features(r['text'], r['tokens'], groups=('G1',)) if 'G1' in groups else {}
                if name != 'G1':
                    f.update({k: val for k, val in numeric[i].items() if k.split(':')[0] in groups})
                feats.append(f)
        print(f'Fitting {name}', flush=True)
        model = MaxEntDetector(l2=args.l2).fit(feats[:len(train)], [r['provenance'] for r in train])
        # Use logits for ranking to avoid ties from saturated sigmoid values.
        X = model._transform(feats[len(train):])
        scores = np.asarray(X @ model.theta_[:-1] + model.theta_[-1]).ravel()
        report = metrics(dev, scores)
        report.update({'l2': args.l2, 'iterations': model.n_iter_, 'loss': model.loss_,
                       'features': len(model.vectorizer_.vocabulary_), 'seconds': round(time.time()-t, 2)})
        summary[name] = report
        (args.output/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
        # No post text is written. IDs/scores stay in ignored local cache.
        with (args.output/(name.replace('+', '_')+'_dev_scores.jsonl')).open('w') as f:
            for r, score in zip(dev, scores):
                f.write(json.dumps({'id': r['id'], 'split': 'dev', 'score': float(score)})+'\n')
        print(f'{name}: AUROC={report["auroc"]:.6f}, family mean={report["mean_family_auroc"]:.6f}, {report["seconds"]}s', flush=True)
        del feats, model, X, scores
        gc.collect()
    manifest['status'] = 'complete_development_only_not_final_results'
    save()


if __name__ == '__main__':
    main()
