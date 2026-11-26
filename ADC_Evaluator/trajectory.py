"""Score trusted evaluator-created *pilot replay* checkpoints, in completion order."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from runner import M,FS,PINS,cases,cycles,measurements,approved,deck
from wave_adc import digest,psf,grid,logic


def integrate(events,budget):
    if type(budget)!=int or budget<=0:
        raise ValueError('invalid budget')
    spent=0
    area=best=upper_area=upper_best=0.
    unknown=False
    first=target=final=None
    last=None
    regressions=0
    for cost,q in events:
        if type(cost)!=int or cost<1 or spent+cost>budget:
            raise ValueError('bad budget accounting')
        area+=best*cost
        upper_area+=upper_best*cost
        spent+=cost
        final=q
        if q is None:
            upper_best=1.
            unknown=True
            last=None
            continue
        if not np.isfinite(q) or not 0<=q<=1:
            raise ValueError('bad quality')
        if first is None and q>0:
            first=spent
        if target is None and q==1:
            target=spent
        regressions+=int(last is not None and q<last)
        last=q
        best=max(best,q)
        upper_best=max(upper_best,q)
    lower=(area+(budget-spent)*best)/budget
    upper=(upper_area+(budget-spent)*upper_best)/budget
    return dict(status='MEASURED' if events and not unknown else 'UNVERIFIED',spent=spent,
                auc=lower if events and upper==lower else None,
                auc_bounds=[lower,upper] if events else None,final=final,best_observed=best,
                first_positive=first,first_target=target,target_censored=target is None,regressions=regressions)


def checkpoint(folder,reference):
    # Only a clean-run harness directory is admissible. JSON scores and candidate
    # statements of quality/cost are deliberately not read.
    snap=approved(reference)
    records=[json.loads(line) for line in (folder/'test_results.jsonl').read_text().splitlines()]
    if [r['id'] for r in records]!=cases():
        raise ValueError('public record manifest mismatch')
    fingerprint=hashlib.sha256()
    verified=[]
    for case,record in zip(cases(),records):
        d=folder/case
        contents=deck(snap,case)
        if (d/'tb.scs').read_bytes()!=contents:
            raise ValueError('changed public test or DUT')
        fingerprint.update(contents)
        for name in ('cells.va','encode.va'):
            if (d/name).read_bytes()!=snap[name]:
                raise ValueError('unrecoverable device models')
            fingerprint.update(snap[name])
        wavefile=d/'tran1.tran.tran'
        if digest(wavefile)!=record['files'].get(wavefile.name):
            raise ValueError('waveform changed after collection')
        data=psf(wavefile,PINS)
        idx=grid(data,cycles(case)/FS+M['strobe_ps']*1e-12)
        codes=sum(logic(data[p][idx])<<i for i,p in enumerate(PINS))
        tests=measurements(case,codes)['checks']
        verified.append(dict(id=case,passed=all(tests.values()),psf_sha256=digest(wavefile)))
    return dict(snapshot=fingerprint.hexdigest(),cases=verified,
                quality=sum(v['passed'] for v in verified)/len(verified))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('reference',type=Path)
    p.add_argument('runs',type=Path,nargs='+')
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    history=[checkpoint(path,a.reference) for path in a.runs]
    res=integrate([(len(v['cases']),v['quality']) for v in history],M['budget'])
    res.update(checkpoints=history,scope='evaluator replay only, public nominal functional quality; historical agent budget unknown')
    a.out.write_text(json.dumps(res,indent=2))

