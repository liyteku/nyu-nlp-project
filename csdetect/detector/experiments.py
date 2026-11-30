"""Train/dev-only runner. No test evaluation or threshold tuning is performed here."""
from __future__ import annotations
import hashlib
import json
from csdetect.schema import validate_records, detector_input
from csdetect.codeswitch import script_tags
from csdetect.detector.features import extract_features, probe_features, PROBES
from csdetect.detector.classifier import MaxEntDetector
from sklearn.metrics import roc_auc_score

ABLATIONS = {'G1': ('G1',), 'G1+G2': ('G1','G2'),
             'G1+G2+G3': ('G1','G2','G3'), 'G3': ('G3',)}


def token_digest(tokens):
    return hashlib.sha256(json.dumps(tokens, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()


def prepare(train, dev):
    """Validate whole supplied splits before selecting primary Block A examples."""
    for rows, split in [(train, 'train'), (dev, 'dev')]:
        if not rows or any(r.get('split') != split for r in rows):
            raise ValueError(f'Expected only {split} records; never supply test data')
    problems = validate_records(train+dev, check_groups=True)
    if problems:
        raise ValueError('\n'.join(problems))
    if {r['group_id'] for r in train} & {r['group_id'] for r in dev}:
        raise ValueError('Group leakage between train and dev')
    if {r['text'] for r in train} & {r['text'] for r in dev}:
        raise ValueError('Exact text leakage between train and dev')
    selected = []
    for rows in [train, dev]:
        rows = [r for r in rows if r['block'] == 'A' and r['condition'] == 'cs'
                and r['pair'] == 'zh-en' and r['version'] in ('original', 'topic')]
        if {r['provenance'] for r in rows} != {'human', 'ai'}:
            raise ValueError('Each split needs primary Block A zh-en CS human and topic AI examples')
        if any(not r.get('tokens') for r in rows):
            raise ValueError('Freeze and store tokens for every record before running experiments')
        selected.append(rows)
    return selected


class CachedSurprisals:
    def __init__(self, tokens, item):
        if item.get('token_sha256') != token_digest(tokens):
            raise ValueError('Surprisal cache does not match frozen tokens')
        self.tokens, self.values = tokens, item['surprisals']

    def surprisals(self, tokens):
        if tokens != self.tokens:
            raise ValueError('Token mismatch')
        return self.values


def run_experiments(train, dev, names=('G1', 'length', 'format', 'english_share'),
                    cache=None, l2=0.01):
    train, dev = prepare(train, dev)
    if not names or len(set(names)) != len(names) or set(names)-set(ABLATIONS)-set(PROBES):
        raise ValueError('Unknown, duplicate, or empty experiments')
    all_rows = train+dev
    scores, summary, models = [], [], {}
    for name in names:
        features = []
        for r in all_rows:
            inputs = detector_input(r)
            text, tokens = inputs['text'], inputs['tokens']
            if name in PROBES:
                f = probe_features(text, tokens, script_tags(tokens), name)
            else:
                lm = None
                if name != 'G1':
                    if cache is None or r['id'] not in cache:
                        raise ValueError('Full G2/G3 require frozen LM surprisals for every record')
                    lm = CachedSurprisals(tokens, cache[r['id']])
                f = extract_features(text, tokens, lm, ABLATIONS[name])
            features.append(f)
        model = MaxEntDetector(l2=l2).fit(features[:len(train)], [r['provenance'] for r in train])
        values = model.score(features[len(train):])
        auc = float(roc_auc_score([r['provenance']=='ai' for r in dev], values))
        summary.append({'experiment': name, 'split': 'dev', 'n_train': len(train),
                        'n_dev': len(dev), 'auroc': auc,
                        'probe_review': name in PROBES and (auc > 0.6 or auc < 0.4),
                        'l2': l2, 'optimizer_iterations': model.n_iter_})
        scores.extend({'id': r['id'], 'group_id': r['group_id'], 'split': 'dev',
                       'experiment': name, 'provenance': r['provenance'], 'score': s}
                      for r, s in zip(dev, values))
        models[name] = model
    return scores, summary, models
