"""Reproducible pre-split audit; does not normalize/freeze training data or label it.

Uses the existing B/C candidate rules unchanged. Writes aggregate counts and
blank, independently fillable screening sheets; raw-derived files stay ignored.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from csdetect.data.candidates import is_candidate, LATIN_WORD
from csdetect.data.normalize import URL, MENTION, anonymize


def audit_text(text):
    # Diagnostic dedup key only: not the project's still-pending normalize().
    return ' '.join(MENTION.sub(' ', URL.sub(' ', text)).split())


def quantiles(values):
    if not values:
        return {}
    values = sorted(values)
    return {str(q): values[round(q*(len(values)-1))] for q in [0,.1,.25,.5,.75,.9,.95,.99,1]}


def iter_source(root, source):
    if source == 'reddit_china_irl':
        for path in sorted((root/source).glob('*.jsonl')):
            with path.open() as f:
                for number, line in enumerate(f, 1):
                    row=json.loads(line)
                    yield f'reddit-{row["id"]}', row['body'], f'{path.name}:{number}'
    else:
        path=root/source/'weibo_senti_100k.csv'
        with path.open(encoding='utf-8-sig',newline='') as f:
            for number,row in enumerate(csv.DictReader(f),2):
                yield f'weibo-row-{number}',row['review'],f'{path.name}:{number}'


def summarize(root, source):
    counts=Counter(); seen=set(); candidates=[]; lengths=[]; top=Counter(); unique_ids=set()
    for rid,text,location in iter_source(root,source):
        counts['raw_rows']+=1
        counts['duplicate_ids']+=rid in unique_ids
        unique_ids.add(rid)
        counts['rows_with_url']+=bool(URL.search(text))
        counts['rows_with_mention']+=bool(MENTION.search(text))
        counts['repost_marker_rows']+='//@' in text
        clean=audit_text(text)
        if not clean or clean in ('[deleted]','[removed]'):
            counts['empty_or_deleted']+=1
            continue
        b=is_candidate(text,'zh-en'); c=is_candidate(text,'zh-en',strict=True)
        counts['B_raw']+=b;counts['C_raw']+=c;counts['C_not_B_raw']+=c and not b
        digest=hashlib.sha256(clean.encode()).hexdigest()
        if digest in seen:
            counts['duplicate_diagnostic_text']+=1
            continue
        seen.add(digest); counts['unique_diagnostic_text']+=1
        counts['no_ascii_latin_unique']+=not bool(re.search('[A-Za-z]',clean))
        counts['B_unique']+=b; counts['C_unique']+=c
        # Sensitivity only: not a change to the shared candidate rule.
        without_codes=re.sub(r'\[[^]\n]{1,40}\]', ' ',text)
        original_part=without_codes.split('//@',1)[0]
        cleaned_candidate=is_candidate(original_part,'zh-en')
        counts['B_unique_after_bracket_removal']+=is_candidate(without_codes,'zh-en')
        counts['B_unique_after_brackets_and_repost_cut']+=cleaned_candidate
        if b:
            counts['B_lost_after_brackets_and_repost_cut']+=not cleaned_candidate
        if b:
            lengths.append(len(clean));top.update(w.lower() for w in LATIN_WORD.findall(clean))
            counts['B_unique_20_to_500_chars']+=20<=len(clean)<=500
            candidates.append({'id':rid,'text':anonymize(text),'location':location,'digest':digest})
    return {'counts':dict(counts),'B_character_quantiles':quantiles(lengths),
            'B_top_latin_items':top.most_common(25)}, candidates


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--raw',type=Path,default=Path('data/raw'))
    p.add_argument('--output',type=Path,default=Path('cache/raw-audit-2026-11-29'))
    args=p.parse_args()
    if args.output.exists():p.error('Use a new output directory')
    report={'status':'pre_split_candidates_not_validated_code_switching',
            'seed':4692026,'dedup':'URLs/mentions removed, whitespace collapsed; case retained',
            'sources':{}}
    pools={}
    for source in ['reddit_china_irl','weibo_senti_100k']:
        report['sources'][source],pools[source]=summarize(args.raw,source)
    report['cross_source_B_exact_overlap']=len({x['digest'] for x in pools['reddit_china_irl']} & {x['digest'] for x in pools['weibo_senti_100k']})
    report['input_sha256']={str(p.relative_to(args.raw)):hashlib.sha256(p.read_bytes()).hexdigest()
        for s in pools for p in sorted((args.raw/s).iterdir()) if p.is_file()}
    args.output.mkdir(parents=True)
    (args.output/'summary.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    rng=random.Random(report['seed'])
    calibration=[];screening=[]
    for source,pool in pools.items():
        chosen=rng.sample(pool,min(175,len(pool)))
        calibration.extend(chosen[:25]);screening.extend(chosen[25:175])
    rng.shuffle(calibration);rng.shuffle(screening)
    for phase,rows in [('calibration',calibration),('screening',screening)]:
        for annotator in ['A','B']:
            with (args.output/f'{phase}_{annotator}.tsv').open('w',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=['id','text','cs_level','drop','note'],delimiter='\t')
                writer.writeheader()
                for r in rows:writer.writerow({'id':r['id'],'text':r['text']})
    (args.output/'sample_locations.json').write_text(json.dumps(
        {r['id']:r['location'] for r in calibration+screening},indent=2)+'\n')
    print(json.dumps({s:r for s,r in report['sources'].items()},ensure_ascii=False,indent=2))
    print('Cross-source exact B overlap:',report['cross_source_B_exact_overlap'])
    print('Saved blank sheets: 50 calibration + 300 separate screening posts, two annotators.')


if __name__=='__main__':
    main()
