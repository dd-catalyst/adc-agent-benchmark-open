"""Public analytic template backend for frozen Abstract PDK experiments."""
import argparse
import json
import math
from pathlib import Path
import numpy as np
from pdk import inventory,KB,FS,residue_weights
from runner import M,cases,cycles,measurements,score


def sampled_sine(t,dt,f,a):
    return a*np.sin(2*np.pi*f*(t+dt))


def noise(c,temp,z):
    return math.sqrt(KB*temp/c)*z


def convert(design,x):
    # Settled reference scale is fixed for each template. Evaluate charge
    # acquisition for a held input step each period, not a continuous RF model.
    inst=inventory(design)['instances']
    cap=inst['capacitor']['c_f']+inst['switch']['drain_cap_f']+inst['comparator']['input_cap_f']
    resistance=25+inst['sf']['rout_ohm']+inst['switch']['ron_ohm']
    alpha=math.exp(-70e-12/(resistance*cap))
    acquired=np.empty(len(x))
    last=0.
    for i,v in enumerate(x):
        last=v+(last-v)*alpha
        acquired[i]=last
    if design['topology']=='flash_7':
        return np.searchsorted((np.arange(1,128)/128-.5)*.8,acquired,side='right')
    # Nominal fully settled differential switched-cap residue, finite parasitic.
    cs=inst['capacitor']['c_f']
    cp=.15*inst['sf']['cgg_f']
    g=inst['sf']['gain']*2*(cs+cp)/(cs+2*cp)
    f=.4*(g-1)  # keeps reachable endpoints in range at the nominal gain
    weights=residue_weights(np.full(10,g),np.full(10,f))
    r=acquired.copy()
    estimate=np.zeros_like(r)
    for weight in weights:
        decision=np.where(r>=0,1.,-1.)
        estimate+=weight*decision
        r=g*r-decision*f
    return np.clip(np.floor((estimate/.8+.5)*128),0,127).astype(int)


def unique_object(pairs):
    obj={}
    for k,v in pairs:
        if k in obj:
            raise ValueError('duplicate key '+k)
        obj[k]=v
    return obj


def evaluate(path):
    design=json.loads(path.read_text(),object_pairs_hook=unique_object)
    cost=inventory(design)
    results=[]
    for case in cases():
        n=cycles(case)
        t=(n-1)/FS+76e-12
        if case=='ramp':
            x=-.408+.816*(t*FS-4)/M['ramp_samples']
        else:
            k=int(case.split('-')[1])
            x=sampled_sine(t,0.,k*FS/M['tone_samples'],M['amplitude_v_peak_diff'])
        results.append(dict(measurements(case,convert(design,x)),id=case,status='MEASURED'))
    return dict(mode='analytic_PDK_template_only',design=design,cost=cost,
                cases=results,pilot_score=score(results))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('design',type=Path)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    a.out.write_text(json.dumps(evaluate(a.design),indent=2))

