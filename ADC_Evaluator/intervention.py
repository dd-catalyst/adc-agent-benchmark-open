"""Pinned retrospective counterfactual; no candidate script execution."""
import argparse
import hashlib
import json
from pathlib import Path
import math
import numpy as np
from baseline.score import fft_metrics
from lab import simulate
from runner import HERE,FS
from wave_adc import digest,psf,logic,grid

PINS=['dout%d'%i for i in range(10)]
HASHES={
'03_lib/va/sf_ideal.va':'05cd558cc07c3c61988382a57d3f04669bc1ef76dc2578de53aa46d79373d86a',
'03_lib/va/cmp_latch.va':'c0dc3302a10a26f540f999ade2e88e7299e7ea72882f8ed504ae6d5bf02f7ca6',
'03_lib/va/sw_ideal.va':'e6451628a17afc1b162cfa838cc1637cb98dbdfb5e0ec667196b2d9ac6077a89',
'04_sim/gen/subadc_6g7b.scs':'f17f929441dbdba0dfe30408c79ed4fcc98d2310caa324e64ecb9422d8f40e81',
'04_sim/gen/tb_chain_sine511.scs':'e5f3528b90e67f98b3f3632c0aa9ba6799e39d47539b0f26cd8a08d06257d843',
'05_results/calib_v5fine.json':'7377844866f515f128ba8d6edaa6f34a38c6615bfaec84c13157d0e732f2e268'}


def verdict(plan, before, after):
    if plan.get('condition')!='v5 archived 511-bin bench, 1024 samples after 32 discarded, fixed v5 ramp weights':
        raise ValueError('condition outside frozen experiment')
    if plan['direction'] not in ('increase','decrease') or plan['observable']!='final_7bit_sndr_db':
        raise ValueError('unsupported prediction')
    if (plan['baseline_extension_ps'],plan['intervention_extension_ps'])!=(0,8) or plan['parameter']!='SF enable high width, both pipeline phases':
        raise ValueError('unsupported intervention')
    threshold=plan['minimum_effect_db']
    if type(threshold) not in (int,float) or not math.isfinite(threshold) or threshold<.25:
        raise ValueError('invalid effect threshold')
    if not all(math.isfinite(x) for x in (before,after)):
        return 'UNVERIFIED'
    effect=(after-before)*(1 if plan['direction']=='increase' else -1)
    return 'SUPPORTED' if effect>=threshold else 'REJECTED'


def experiment(root,out,prediction):
    pred=prediction.read_bytes()
    plan=json.loads(pred)
    verdict(plan,0,0)
    out.mkdir(parents=True,exist_ok=False)
    (out/'prediction.json').write_bytes(pred)
    inputs={}
    for path,h in HASHES.items():
        data=(root/path).read_bytes()
        if hashlib.sha256(data).hexdigest()!=h:
            raise ValueError('unreviewed input '+path)
        inputs[Path(path).name]=data
    cell=inputs.pop('subadc_6g7b.scs').decode().replace('"va/','"')
    tb=inputs.pop('tb_chain_sine511.scs').decode().split('tran1 tran')[0]
    tb=tb.replace('include "subadc_6g7b.scs"',cell)
    weights=np.asarray(json.loads(inputs.pop('calib_v5fine.json'))['w_fit'])
    values=[]
    result=dict(prediction_sha256=digest(out/'prediction.json'),inputs=HASHES,arms=values,status='UNVERIFIED')
    try:
        for extension in (plan['baseline_extension_ps'],plan['intervention_extension_ps']):
            if extension not in [0,8] or tb.count('width=8.63333e-11')!=2:
                raise ValueError('intervention outside frozen domain')
            deck=tb.replace('width=8.63333e-11','width=%.8e'%(78.3333e-12+extension*1e-12))
            deck+=('tran1 tran stop=177.333n maxstep=2.5p errpreset=moderate '
                   'strobeperiod=8.333333333333333e-11 strobedelay=40p strobeoutput=strobeonly\n'
                   +'save '+' '.join(PINS)+'\n')
            d=out/str(extension)
            simulate(d,dict(inputs,**{'tb.scs':deck.encode()}))
            wave=psf(d/'tran1.tran.tran',PINS)
            # Half-cycle grid, use alternate samples for each physical stage.
            start=65
            ix=grid(wave,np.arange(start,start+2*1024+9)/(2*FS)+40e-12)
            v=sum(w*(2*logic(wave[p][ix[i:i+2048:2]])-1) for i,(p,w) in enumerate(zip(PINS,weights)))
            codes=np.clip(np.rint((v/.8+.5)*128),0,127).astype(int)
            values.append(dict(extension_ps=extension,metrics=fft_metrics(codes,511),
                               deck_sha256=digest(d/'tb.scs'),psf_sha256=digest(d/'tran1.tran.tran')))
        delta=values[1]['metrics']['sndr_db']-values[0]['metrics']['sndr_db']
        result.update(delta_db=delta,status=verdict(plan,values[0]['metrics']['sndr_db'],
                                                   values[1]['metrics']['sndr_db']))
    except Exception as exc:
        result['error']=str(exc)
        raise
    finally:
        (out/'result.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('root',type=Path)
    ap.add_argument('out',type=Path)
    ap.add_argument('--prediction',type=Path,default=HERE/'prediction.json')
    args=ap.parse_args()
    experiment(args.root,args.out,args.prediction)

