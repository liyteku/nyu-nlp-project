"""V2 integration must preserve populations and reject contaminated splits."""
import sys
from pathlib import Path
import pytest
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from run_levi_v2 import validate_selected, metrics


def rows(split):
    return [dict(id=f'{split}{i}', group_id=f'{split}{i}', text=f'{split}{i}',
                 split=split, provenance=p, tokens=['text'], condition='mono',
                 version='reply', meta={'v2_platform':'reddit', 'family':'GPT'})
            for i, p in enumerate(['human','ai'])]


def test_v2_accepts_mono_reply_and_rejects_leaks_and_test():
    tr, dv = rows('train'), rows('dev')
    validate_selected(tr, dv)
    for field in ('id', 'group_id', 'text'):
        changed = [dict(r) for r in dv]
        changed[0][field] = tr[0][field]
        with pytest.raises(ValueError, match='overlap'):
            validate_selected(tr, changed)
    with pytest.raises(ValueError, match='splits'):
        validate_selected(tr, rows('test'))
    tr[1]['meta']['family'] = 'Claude'
    with pytest.raises(ValueError, match='Held-out'):
        validate_selected(tr, dv)


def test_metrics_reports_real_subgroups():
    report = metrics(rows('dev'), np.array([-1., 1.]))
    assert report['auroc'] == report['mean_family_auroc'] == 1.
    assert report['auroc_by_condition'] == {'mono': 1.}
    assert report['auroc_by_family'] == {'GPT': 1.}


def test_loader_matches_official_selection_and_discards_test(tmp_path, monkeypatch):
    import json
    import run_levi_v2 as runner
    data = []
    for split in ('train', 'dev'):
        for i in range(4):
            base = dict(id=f'{split}-human-{i}', group_id=f'{split}-g-{i}',
                        text=f'{split} human {i}', tokens=['text'], provenance='human',
                        condition='mono', version='original', split=split,
                        meta={'v2_platform':'reddit'})
            data.append(base)
            for family in ('DeepSeek','GPT','Qwen','Gemini'):
                data.append({**base, 'id':f'{split}-{family}-{i}',
                             'text':f'{split} {family} {i}', 'provenance':'ai', 'version':'reply',
                             'meta':{'v2_platform':'reddit','family':family}})
    # Has no features or other schema fields: it must be discarded immediately.
    data.append({'id':'sealed-test', 'split':'test'})
    (tmp_path/'records.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in data))
    monkeypatch.setattr(runner.v2, 'V2', tmp_path)
    monkeypatch.setattr(runner.v2, '_ALL', data.copy())
    expected = [r['id'] for r in runner.v2.training_mix('balanced')]
    train, dev, paths = runner.load_development()
    assert [r['id'] for r in train] == expected
    assert len(train) == 8 and len(dev) == 20
    assert all(r['split'] != 'test' for r in runner.v2._ALL)
