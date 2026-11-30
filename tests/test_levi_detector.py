"""Tests of Levi Zhu's independent maxent implementation (csdetect/levi/). It needs scikit-learn,
an optional dependency (requirements-tested.txt): without it these tests are skipped."""
import copy
import numpy as np
import pytest
pytest.importorskip("sklearn")
from scipy import sparse
from scipy.optimize import check_grad
from csdetect.levi.features import (ngram_features, lm_features, codeswitch_features,
                                       probe_features, extract_features)
from csdetect.levi.classifier import MaxEntDetector, logistic_loss_gradient
from csdetect.levi.experiments import run_experiments, token_digest, prepare


def test_features_known_values():
    f = codeswitch_features(['我','love','this','!','工作'], ['zh','en','en','other','zh'], [1,5,3,9,7])
    assert f['G3:english_share'] == 0.5
    assert f['G3:cmi'] == 50
    assert f['G3:switch_count'] == 2
    assert f['G3:span_mean'] == 2
    assert f['G3:surprisal_gap'] == 4  # switches 5,7; others 1,3
    assert f['G3:first_switch_position'] == .2
    assert lm_features([1,3]) == {'G2:mean':2, 'G2:max':3, 'G2:variance':1}
    assert sum(ngram_features('aa', ['aa']).values()) == 4
    assert probe_features('a!! b', ['a','!!','b'], ['en','other','en'], 'format')['probe:format:repeated_characters'] == 1


def test_edges_and_missing_lm():
    assert codeswitch_features([], [])['G3:first_switch_position'] == -1
    assert codeswitch_features(['!'], ['other'])['G3:cmi'] == 0
    assert all(np.isfinite(v) for v in codeswitch_features([], [], []).values())
    assert codeswitch_features(['deadline이라서'], ['mixed'])['G3:mixed_count'] == 1
    with pytest.raises(ValueError):
        codeswitch_features(['x'], [])
    with pytest.raises(ValueError):
        lm_features([float('nan')])
    with pytest.raises(ValueError):
        extract_features('a', ['a'], groups=['G3'])


def test_gradient_matches_finite_difference():
    X = sparse.csr_matrix([[1.,2.],[0.,-1.],[3.,1.]])
    y = np.array([1.,0.,1.])
    theta = np.array([.3,-.8,.2])
    error = check_grad(lambda t: logistic_loss_gradient(t,X,y,.2)[0],
                       lambda t: logistic_loss_gradient(t,X,y,.2)[1], theta)
    assert error < 1e-6
    assert np.isfinite(logistic_loss_gradient(np.array([1000.,1000.,1000.]),X,y,.2)[0])


def test_model_learns_and_freezes_transform():
    rows = [{'G1:a':3., 'size':1.}, {'G1:a':2.,'size':2.},
            {'G1:b':3.,'size':8.}, {'G1:b':2.,'size':9.}]
    model = MaxEntDetector().fit(rows, ['human','human','ai','ai'])
    values = model.score(rows)
    assert max(values[:2]) < .5 < min(values[2:])
    vocab = copy.deepcopy(model.vectorizer_.vocabulary_)
    idf = model.tfidf_.idf_.copy()
    scale = model.scaler_.scale_.copy()
    model.score([{'G1:unseen':1e6, 'size':1e6}])
    assert model.vectorizer_.vocabulary_ == vocab
    np.testing.assert_array_equal(model.tfidf_.idf_, idf)
    np.testing.assert_array_equal(model.scaler_.scale_, scale)
    with pytest.raises(ValueError):
        model.fit(rows, ['human']*4)
    with pytest.raises(RuntimeError):
        MaxEntDetector().score(rows)


def records(split, prefix):
    rows = []
    for i in range(3):
        group = f'{prefix}-{i}'
        human = dict(id=group, group_id=group, block='A', pair='zh-en', source='synthetic',
                     provenance='human', condition='cs', version='original', date='2020-01-01',
                     split=split, text=f'我 {prefix} meeting {i}', tokens=['我',prefix,'meeting',str(i)])
        ai = dict(human, id=group+'.ai', provenance='ai', version='topic', date='2026-11-23',
                  generator='synthetic-fixture', text=f'今天 {prefix} meeting 很好 {i}',
                  tokens=['今天',prefix,'meeting','很好',str(i)])
        rows.extend([human,ai])
    return rows


def test_all_ablations_and_probes_without_test_data():
    train, dev = records('train','trainfixture'), records('dev','devfixture')
    cache = {r['id']: {'token_sha256':token_digest(r['tokens']),
                      'surprisals':[float(i+1) for i in range(len(r['tokens']))]} for r in train+dev}
    names = ['G1','G1+G2','G1+G2+G3','G3','length','format','english_share']
    scores, summary, _ = run_experiments(train,dev,names,cache)
    assert len(summary) == 7 and len(scores) == 7*len(dev)
    assert all(0 <= s['score'] <= 1 and s['split']=='dev' for s in scores)
    cache[train[0]['id']]['token_sha256'] = 'wrong'
    with pytest.raises(ValueError, match='frozen tokens'):
        run_experiments(train,dev,['G3'],cache)


def test_leakage_guards():
    train, dev = records('train','tr'), records('dev','dv')
    dev[0]['split'] = 'test'
    with pytest.raises(ValueError, match='never supply test'):
        prepare(train,dev)
    dev = records('dev','dv')
    dev[0]['text'] = train[0]['text']
    with pytest.raises(ValueError, match='text leakage'):
        prepare(train,dev)
    dev = records('dev','tr')
    with pytest.raises(ValueError):
        prepare(train,dev)
