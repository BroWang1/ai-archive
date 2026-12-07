"""Score both runs against frozen MINDS-14 recording IDs."""
import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path

def paired_outputs(rows, request, original, adapted):
    def read(path):
        out = {}
        for line in path.open():
            row = json.loads(line)
            key = row['id']
            if key in out:
                raise ValueError(f'Duplicate model output {key}')
            pred = row['response']['answers'][request['question_id']]
            ps = pred['probabilities']
            if list(ps) != list(request['criteria']) or pred['choice'] not in ps:
                raise ValueError(f'Unexpected class names or order for {key}')
            if not all(math.isfinite(p) and 0 <= p <= 1 for p in ps.values()) or abs(sum(ps.values())-1)>1e-4:
                raise ValueError(f'Invalid probability vector for {key}')
            if ps[pred['choice']] < max(ps.values()) - 1e-7:
                raise ValueError(f'Winning class does not match its score for {key}')
            out[key] = {'choice':pred['choice'],'probabilities':ps}
        return out
    before, after = read(original), read(adapted)
    keys = {r['id'] for r in rows}
    if keys != before.keys() or keys != after.keys():
        raise ValueError('Predictions and held-out IDs do not match')
    return [dict(id=r['id'],locale=r['locale'],target=r['target'],original=before[r['id']],adapted=after[r['id']]) for r in rows]

def metrics(rows, names, model):
    matrix = Counter((r['target'],r[model]['choice']) for r in rows)
    per_class = {}
    correct = 0
    for name in names:
        hits = matrix[name,name]
        n = sum(v for (target,_),v in matrix.items() if target==name)
        pred = sum(v for (_,winner),v in matrix.items() if winner==name)
        assert n>0
        correct += hits
        per_class[name] = {'support':n,'correct':hits,'recall':hits/n,'f1':2*hits/(n+pred)}
    # A true-label probability of zero means infinite negative log likelihood.
    ps=[r[model]['probabilities'][r['target']] for r in rows]
    return {'correct':correct,'n':len(rows),'accuracy':correct/len(rows),
            'macro_f1':sum(v['f1'] for v in per_class.values())/len(names),
            'mean_nll':(-sum(math.log(p) for p in ps)/len(ps)) if min(ps)>0 else 'infinity',
            'per_class':per_class}

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--directory',type=Path,default=Path('.'))
    args=parser.parse_args()
    d=args.directory
    req=json.loads((d/'request.json').read_text())
    with (d/'split-index.csv').open() as f: rows=[r for r in csv.DictReader(f) if r['split']=='test']
    assert len(rows)==len({r['id'] for r in rows})==1329
    paired=paired_outputs(rows,req,d/'original.jsonl',d/'adapted.jsonl')
    report={}
    for locale in ('en-US','en-GB','en-AU'):
        items=[r for r in paired if r['locale']==locale]
        correct=lambda row,model:row[model]['choice']==row['target']
        corrected=sum(not correct(x,'original') and correct(x,'adapted') for x in items)
        regressed=sum(correct(x,'original') and not correct(x,'adapted') for x in items)
        report[locale]={'original':metrics(items,req['criteria'],'original'),'adapted':metrics(items,req['criteria'],'adapted'),'corrected':corrected,'regressed':regressed}
        assert report[locale]['adapted']['correct']-report[locale]['original']['correct']==corrected-regressed
    (d/'metrics.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    with (d/'paired.jsonl').open('w') as out:
        for r in paired:out.write(json.dumps(r,allow_nan=False)+'\n')
    for l,v in report.items(): print(l,v['original']['correct'],v['adapted']['correct'],v['adapted']['n'],v['corrected'],v['regressed'])
if __name__=='__main__':main()
