"""Ensure audit counts do not become claims of validated labels or dataset splits."""
import csv
import runpy
from pathlib import Path

AUDIT = runpy.run_path(str(Path(__file__).resolve().parents[1]/'scripts/audit_raw_data.py'))


def test_diagnostic_dedup_and_format_sensitivity(tmp_path):
    folder=tmp_path/'weibo_senti_100k'
    folder.mkdir()
    with (folder/'weibo_senti_100k.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['label','review'])
        w.writerows([[1,'今天心情很好[good]'],[1,'今天心情很好[good]'],
                     [1,'今天需要meeting'],[1,'今天心情很好 //@someone: tomorrow'],
                     [1,'今天心情很好 https://example.com'],[1,'[deleted]']])
    report, candidates=AUDIT['summarize'](tmp_path,'weibo_senti_100k')
    c=report['counts']
    assert c['raw_rows']==6 and c['B_raw']==4 and c['B_unique']==3
    assert c['B_unique_after_brackets_and_repost_cut']==1
    assert c['empty_or_deleted']==1
    assert len(candidates)==3
    assert all('cs_level' not in row for row in candidates)
    assert '@someone' not in ''.join(row['text'] for row in candidates)


def test_quantiles_and_audit_key_are_deterministic():
    assert AUDIT['quantiles']([])=={}
    assert AUDIT['quantiles']([10,1,3])['0.5']==3
    assert AUDIT['audit_text']('我 @name  meeting https://a.com')=='我 meeting'
