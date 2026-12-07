"""Cross-check reported results from the public per-recording pairs."""
import json
from collections import Counter
from pathlib import Path
from math import isclose,log
d=Path(__file__).absolute().parent
pairs=[json.loads(l) for l in (d/'paired.jsonl').read_text().splitlines()]
metrics=json.loads((d/'metrics.json').read_text())
for locale,n in [('en-US',83),('en-GB',592),('en-AU',654)]:
    rows=[p for p in pairs if p['locale']==locale]
    assert len(rows)==n
    known=sorted(set(p['target'] for p in rows));assert len(known)==14
    for model in ['original','adapted']:
        t=[r['target'] for r in rows]
        h=[r[model]['choice'] for r in rows]
        tp=Counter(a for a,b in zip(t,h) if a==b)
        d1,d2=Counter(t),Counter(h)
        result=metrics[locale][model]
        assert sum(tp.values())==result['correct']
        assert isclose(sum(2*tp[k]/(d1[k]+d2[k]) for k in known)/len(known),result['macro_f1'])
        ps=[p[model]['probabilities'][p['target']] for p in rows]
        if all(ps):assert isclose(sum(-log(s) for s in ps)/n,result['mean_nll'])
        else:assert result['mean_nll']=='infinity'
        for k in known:
            assert result['per_class'][k]['correct']==tp[k] and result['per_class'][k]['support']==d1[k]
    buckets=Counter((p['original']['choice']==p['target'],p['adapted']['choice']==p['target']) for p in rows)
    assert buckets[False,True]==metrics[locale]['corrected'] and buckets[True,False]==metrics[locale]['regressed']
print('Verified 3 locales, all 14 classes, and both models')
