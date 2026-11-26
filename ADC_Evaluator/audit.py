"""Retrospective only. Read candidate data, never import candidate programs."""
import argparse
import json
import tarfile
from pathlib import Path
import numpy as np
from baseline.score import FS, fft_metrics, ramp_metrics
from wave_adc import digest, grid, logic, psf

HERE = Path(__file__).resolve().parent
ROOTS = {name: HERE.parent/'agents'/name for name in ('GPT','Opus','DeepSeek','Kimi')}


def inspect(agent, root):
    refs = {}

    def file(name):
        path = root/name
        refs[name] = digest(path)
        return path

    def config(name):
        return json.loads(file(name).read_text(encoding='utf8'))

    inventory = {}
    if agent in ('GPT','Opus'):
        archive = ('design/SUBADC35_OA.tgz' if agent=='GPT' else
                   'virtuoso/oa_lib/SUBADC6G7B_oa.tgz')
        with tarfile.open(file(archive)) as oa:
            inventory['oa_schematic_members'] = sorted(m.name for m in oa
                if m.isfile() and m.size and m.name.endswith('/schematic/sch.oa'))
    if agent=='Opus':
        rnl=file('rnl/subadc_6g7b.scs').read_text(encoding='utf8')
        inventory['annotated_subckt'] = 'subckt ' in rnl and '@RNL' in rnl
    else:
        rnl=config('design/adc35.rnl.json' if agent=='GPT' else '02_rnl/subadc_6g7b.rnl.json')
        meta=rnl.get('meta',rnl)
        inventory.update(fs_hz=meta['sampling_rate_hz'],bits=meta.get('nominal_bits',meta.get('bits')),
                         has_design_structure=bool(rnl.get('cells') or rnl.get('stages')))
    rows = {}
    if agent == 'GPT':
        pins = ['b%d'%i for i in range(7)]
        for tag, k in [('quarter',499), ('low_ref',17), ('ramp',None)]:
            d = psf(file('results/'+tag+'.psf'), pins)
            samples = np.arange(8,1032) if k else np.arange(5,4102)
            ix = grid(d, samples/FS + 26e-12)
            codes = sum(logic(d[p][ix]) << i for i,p in enumerate(pins))
            rows[tag] = fft_metrics(codes,k) if k else ramp_metrics(codes)
    elif agent == 'Opus':
        cal = config('final/results/summary_final.json')
        pins = ['q%d'%i for i in range(6)] + ['qf%d'%i for i in range(7)]
        for tag in ['tb_nyq','tb_nyqnoise','tb_oa_nyq']:
            folder='virtuoso/results/' if tag=='tb_oa_nyq' else 'final/results/'
            d = psf(file(folder+tag+'.tran1.tran.tran'),pins)
            start = cal['latency_strobes']
            ix = np.arange(start,start+1024)
            if not np.allclose(np.diff(d['time'][ix]), 1/FS, rtol=1e-5, atol=1e-15):
                raise ValueError('off-grid retimer data')
            bits = np.column_stack([logic(d[p][ix]) for p in pins])
            bits[:,:6] = 2*bits[:,:6]-1
            w = np.asarray(cal['weights'])
            volts = bits @ w[:-1] + w[-1]
            codes = np.clip(np.floor(volts/(.84/128))+64,0,127).astype(int)
            rows[tag] = fft_metrics(codes,503)
    else:
        deep = agent == 'DeepSeek'
        calfile = 'calib_v5fine.json' if deep else 'calib_ramp777.json'
        w = config('05_results/'+calfile)['w_fit' if deep else 'weights']
        pins = ['dout%d'%i for i in range(len(w))]
        for k,tag in [(197,'sine197i'),(511,'sine511j')] if deep else [(511,'sine511s7')]:
            d = psf(file('05_results/raw/'+tag+'.psf'),pins)
            n = np.arange(1024) + (32 if deep else 40)
            volts = np.zeros(1024)
            for i, (p,weight) in enumerate(zip(pins,w)):
                times = (n+(i+1)/2)/FS + (40e-12 if deep else 70e-12)
                if times[0]<d['time'][0] or times[-1]>d['time'][-1]:
                    raise ValueError('extrapolation')
                v = np.interp(times,d['time'],d[p])
                volts += weight * np.where(v>.5, 1., -1.)
            power = abs(np.fft.rfft(volts-volts.mean()))**2
            power[-1] *= .5
            fundamental = power[k]
            power[k] = 0
            quantizer = np.rint if deep else np.floor
            codes = np.clip(quantizer((volts/.8+.5)*128),0,127).astype(int)
            rows[tag] = dict(fft_metrics(codes,k), internal_db=float(10*np.log10(fundamental/power.sum())),
                             internal_levels=len(np.unique(volts)), calibration=calfile)
        if deep:
            d=psf(file('05_results/raw/rampfine5.psf'),pins+['vinp','vinn'])
            stop=int(d['time'][-1]*FS-5.5)
            for start in [60,0]:
                n=np.arange(start,stop)
                v=sum(weight*np.where(np.interp((n+(i+1)/2)/FS+40e-12,d['time'],d[p])>.5,1.,-1.)
                      for i,(p,weight) in enumerate(zip(pins,w)))
                code=np.clip(np.rint((v/.8+.5)*128),0,127).astype(int)
                vin=np.interp((n+.5)/FS-5e-12,d['time'],d['vinp']-d['vinn'])
                rows['ramp_start_%d'%start]=dict(input_min_v=float(vin.min()),input_max_v=float(vin.max()),
                    observed_codes=len(np.unique(code)),**ramp_metrics(code))
    return dict(archive_metrics=rows, artifacts=inventory, input_sha256=refs, official_status='UNVERIFIED',
                official_score=None, anytime_auc=None, provenance='candidate archive, independent postprocessing')


if __name__ == '__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    results={}
    for agent,root in ROOTS.items():
        try:
            results[agent]=inspect(agent,root)
        except (OSError,ValueError,KeyError,IndexError) as exc:
            results[agent]=dict(official_status='UNVERIFIED',audit_error=str(exc))
    args.out.write_text(json.dumps(results,indent=2,allow_nan=False),encoding='utf8')

