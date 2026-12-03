"""Produce aggregate-only v2 development report from the independent saved scores."""
from pathlib import Path
import argparse
import json
import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from run_levi_v2 import load_development, v2, ROOT, sha


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    if args.output.exists():
        ap.error('Choose a new aggregate output directory')
    manifest = json.loads((args.run/'manifest.json').read_text())
    if manifest['status'] != 'complete_development_only_not_final_results':
        ap.error('Training run is not complete')
    for path, digest in manifest['input_sha256'].items():
        if sha(ROOT / path) != digest:
            raise ValueError('Input file changed since training: ' + path)
    train, dev, _ = load_development()
    import hashlib
    for name, rows in [('train', train), ('dev', dev)]:
        digest = hashlib.sha256('\n'.join(sorted(r['id'] for r in rows)).encode()).hexdigest()
        if digest != manifest[name+'_id_sha256']:
            raise ValueError('Selected data differ from saved run')
    summary = json.loads((args.run/'summary.json').read_text())
    diagnostics = {}
    for name in manifest['configurations']:
        path = args.run/(name.replace('+','_')+'_dev_scores.jsonl')
        saved = [json.loads(line) for line in path.read_text().splitlines()]
        if len(saved) != len(dev) or any(r['split'] != 'dev' for r in saved):
            raise ValueError('Unexpected score population')
        scores = {r['id']:r['score'] for r in saved}
        if set(scores) != {r['id'] for r in dev}:
            raise ValueError('Score IDs differ from dev IDs')
        s = np.array([scores[r['id']] for r in dev])
        t = v2.balanced_threshold({p:np.array([s[i] for i,r in enumerate(dev)
                       if r['provenance']=='human' and v2.platform(r)==p]) for p in v2.IN_DOMAIN})
        y = np.array([r['provenance']=='ai' for r in dev])
        pred = s >= t
        precision, recall, f1, _ = precision_recall_fscore_support(y,pred,average='binary',zero_division=0)
        d = v2.in_domain(dev,s,t)
        d.update({'precision':float(precision),'recall':float(recall),'f1':float(f1),
                  'accuracy':float(accuracy_score(y,pred)),
                  'false_positives':int(np.sum(pred & ~y)), 'false_negatives':int(np.sum(~pred & y)),
                  'threshold_scope':'calibrated and evaluated on same dev; diagnostic only'})
        diagnostics[name]=d
    args.output.mkdir(parents=True)
    for file, value in [('manifest.json',manifest),('summary.json',summary),('dev_diagnostics.json',diagnostics)]:
        (args.output/file).write_text(json.dumps(value,indent=2)+'\n')
    print('Saved aggregate development report to', args.output)


if __name__ == '__main__':
    main()
