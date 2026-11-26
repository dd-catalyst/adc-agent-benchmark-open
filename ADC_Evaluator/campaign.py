"""Trusted public-test collector. Charges per case, keeps snapshots/attempts on disk."""
import argparse
import json
from pathlib import Path
import time
from runner import M,run,cases,approved
from trajectory import integrate,checkpoint


def collect(out, designs):
    out.mkdir(parents=True,exist_ok=False)
    events=[]
    quality=[]
    budget=M['budget']
    cost=len(cases())
    for i, design in enumerate(designs):
        if (i+1)*cost>budget:
            break
        approved(design)  # Unsupported adapter is not a measured design.
        folder=out/('checkpoint_%03d'%i)
        started=time.monotonic()
        score=run(folder,design)
        item=dict(index=i,path=folder.name,budget_used=(i+1)*cost,
                  duration_s=time.monotonic()-started,quality=None)
        if score['tested_weight']==22:
            # Only successful complete captures are independently redecoded.
            try:
                item.update(checkpoint(folder,design))
            except ValueError as exc:
                item.update(error=str(exc))
        for row in (json.loads(x) for x in (folder/'test_results.jsonl').read_text().splitlines()):
            if row['status']=='UNVERIFIED':
                item.setdefault('errors',[]).append(dict(case=row['id'],reason=row['reason']))
        if item['quality'] is None and score['tested_weight']==22:
            rows=[json.loads(x) for x in (folder/'test_results.jsonl').read_text().splitlines()]
            if any(row.get('error_class')=='candidate_output' for row in rows):
                item['quality']=sum(all(row['checks'].values()) for row in rows)/cost
        quality.append((cost,item['quality']))
        events.append(item)
        with (out/'events.jsonl').open('a') as log:
            log.write(json.dumps(item,sort_keys=True)+'\n')
    summary=integrate(quality,budget)
    summary.update(scope='public nominal functional replay only',budget=budget,unit=M['budget_unit'],
                   accepted=len(events),deferred=len(designs)-len(events))
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    return summary


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('designs',type=Path,nargs='+')
    args=ap.parse_args()
    print(collect(args.out,args.designs))

