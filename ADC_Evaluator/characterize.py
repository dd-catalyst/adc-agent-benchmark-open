"""Independent Spectre characterization of one frozen linear SF primitive."""
import argparse
import json
from pathlib import Path
import math
import numpy as np
from lab import simulate
from pdk import primitive
from wave_adc import digest,psf


def step_deck(size,load_f):
    p=primitive('sf',size)
    if not math.isfinite(load_f) or not 1e-15<=load_f<=1e-12:
        raise ValueError('unsupported external capacitive load')
    # Norton equivalent with gain gm/(gm+gmb+gds). gm drives the load.
    return ("""simulator lang=spectre
global 0
Vin (in 0) vsource type=pwl wave=[0 0 5p 0 6p 0.1]
Vs (supply 0) vsource dc=1
Ib (supply 0) isource dc=%(static_w)s
Cin (in 0) capacitor c=%(cgg_f)s
G (0 out in 0) vccs gm=%(gm_s)s
R (out 0) resistor r=%(rout_ohm)s
Cl (out 0) capacitor c=%(load)s
save in out
tran1 tran stop=170p maxstep=0.2p strobeperiod=1p strobeoutput=strobeonly
"""%dict(p,load=load_f)).encode()


def measured_tau(wave,final_v):
    a,b=np.interp([12e-12,30e-12],wave['time'],wave['out'])
    if not 0<a<b<final_v or wave['time'][-1]<100e-12:
        raise ValueError('invalid step response')
    return 18e-12/math.log((final_v-a)/(final_v-b))


def run(out):
    out.mkdir(parents=True,exist_ok=False)
    ref=primitive('sf',4)
    rows=[]
    for load_ff in (40,80):
        d=out/str(load_ff)
        simulate(d,{'tb.scs':step_deck(4,load_ff*1e-15)})
        raw=d/'tran1.tran.tran'
        wave=psf(raw,['in','out'])
        observed=measured_tau(wave,.1*ref['gain'])
        predicted=ref['rout_ohm']*load_ff*1e-15
        rows.append(dict(load_ff=load_ff,measured_ps=observed*1e12,predicted_ps=predicted*1e12,
                         absolute_pass=abs(observed/predicted-1)<.02,psf_sha256=digest(raw)))
    ratio=rows[1]['measured_ps']/rows[0]['measured_ps']
    result=dict(test='SF linear RC, fixed sizing, load doubled',arms=rows,ratio=ratio,
                passed=bool(all(r['absolute_pass'] for r in rows) and abs(ratio-2)<.04))
    (out/'result.json').write_text(json.dumps(result,indent=2))
    return result


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('out',type=Path)
    print(run(ap.parse_args().out))

