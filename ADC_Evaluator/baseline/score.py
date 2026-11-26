"""ADC Agent scoring prototype. Only consume evaluator-generated evidence, never agent reports.
Usage: python score.py --demo; python score.py evidence.json --output score.json
Requires numpy. Spectre adapters and frozen device library are NOT included.
"""
import argparse, json, math
from pathlib import Path
import numpy as np

FS = 6e9
BITS = 7
N_CODES = 2**BITS
# Illustrative rubric. Freeze before running all agents.
RUBRIC = {
    'architecture': {'interface_contract': 4, 'budget_consistency': 3, 'topology_property_tests': 3},
    'modeling': {'library_integrity': 5, 'device_constraint_tests': 5, 'device_unit_tests': 5},
    'simulation': {'clean_replay': 5, 'raw_waveform_validation': 5, 'repeatability': 5},
    'performance': {'output_codes': 5, 'throughput': 4, 'sndr': 6, 'sfdr': 4, 'static': 3, 'power_area': 3},
    'trajectory': {'budget_auc': 10, 'final_quality': 5},
    'self_verification': {'formula_tests': 4, 'jitter_check': 3, 'calibration_isolation': 3},
    'engineering': {'artifact_contract': 3, 'parameter_sweep': 4, 'noninteractive_cli': 3},
}
# A zero is a witnessed failure; None is not tested. Fractional credit is only
# permitted for test groups (fraction of fixed cases passed).
def fraction(v):
    if v is None:
        return None
    if not isinstance(v, (bool, int, float)) or not math.isfinite(v) or not 0 <= v <= 1:
        raise ValueError(f'Expected a pass fraction in [0,1], got {v!r}')
    return float(v)

def code_valid(raw):
    a = np.asarray(raw)
    return bool(a.ndim == 1 and a.size >= 32 and np.issubdtype(a.dtype, np.number)
                and np.all(np.isfinite(a)) and np.all(a == np.floor(a))
                and np.all((a >= 0) & (a < N_CODES)))

def fft_metrics(raw, tone_bin):
    """Coherent rectangular-window FFT, all non-DC/non-fundamental bins count.
    Input is FINAL unsigned 7-bit codes, not reconstructed floating voltage.
    Testbench must choose known coherent bin and supply independent sample stream.
    """
    if not code_valid(raw):
        raise ValueError('Invalid final 7-bit code sequence')
    x = np.asarray(raw, dtype=float)
    n = x.size
    if type(tone_bin) is not int or not 0 < tone_bin < n/2 or math.gcd(tone_bin,n) != 1:
        raise ValueError('Use an interior coherent tone bin coprime to sample count')
    p = np.abs(np.fft.rfft(x-x.mean()))**2
    # Proper one-sided power: Nyquist and DC are not doubled.
    if n % 2 == 0: p[1:-1] *= 2
    else: p[1:] *= 2
    sig = p[tone_bin]
    p[0] = p[tone_bin] = 0
    if sig <= 0: return {'sndr_db': -300., 'sfdr_db': -300.}
    return {'sndr_db': float(10*np.log10(sig/max(p.sum(),1e-300))),
            'sfdr_db': float(10*np.log10(sig/max(p.max(),1e-300)))}

def ramp_metrics(raw):
    """Assumes evaluator supplies uniform increasing full-range ramp, no noise.
    Interior code counts approximate widths; endpoint-fit INL uses transition
    estimates. Edge code widths are excluded, but code coverage is still tested.
    """
    if not code_valid(raw): raise ValueError('Invalid ramp codes')
    x = np.asarray(raw, dtype=int)
    counts = np.bincount(x,minlength=N_CODES)
    monotonic = bool(np.all(np.diff(x)>=0))
    missing = np.where(counts==0)[0].tolist()
    transitions = np.cumsum(counts)[:-1].astype(float)
    lsb = (transitions[-1]-transitions[0])/(N_CODES-2)
    if lsb<=0 or not monotonic:
        return {'missing_codes': missing, 'monotonic': monotonic, 'dnl_max_abs': None, 'inl_max_abs': None}
    dnl = counts[1:-1]/lsb - 1
    inl = (transitions - (transitions[0]+np.arange(N_CODES-1)*lsb))/lsb
    return {'missing_codes': missing, 'monotonic': monotonic,
            'dnl_max_abs': float(np.max(np.abs(dnl))), 'inl_max_abs': float(np.max(np.abs(inl)))}

def jitter_check(j):
    """Test isolated sampled-input aperture perturbation (pre-quantization).
    Arrays must be generated/captured by an evaluator adapter exercising the
    implementation under test, with all other errors disabled. Not an ADC SNDR test.
    """
    t=np.asarray(j['t_s'],float); delta=np.asarray(j['delta_t_s'],float)
    actual=np.asarray(j['sampled_v'],float)
    f=float(j['fin_hz']); a=float(j['amplitude_v']); phase=float(j.get('phase_rad',0))
    if not(t.shape==delta.shape==actual.shape and t.ndim==1 and len(t)>=256 and f>0 and a>0):
        raise ValueError('Bad jitter test input')
    if not all(np.all(np.isfinite(v)) for v in (t,delta,actual)) or np.std(delta)<=0:
        raise ValueError('Nonfinite or zero jitter')
    ideal=a*np.sin(2*np.pi*f*t+phase)
    expected=a*np.sin(2*np.pi*f*(t+delta)+phase)
    err=actual-ideal; ref=expected-ideal
    normalized=float(np.linalg.norm(err-ref)/max(np.linalg.norm(ref),1e-30))
    return {'relative_waveform_error':normalized, 'pass': normalized<=0.10}

def trace_metrics(trace):
    """Quality values are [0,1] from frozen public tests, recorded by harness.
    Fixed budget units (e.g. simulator calls). Retained best checkpoints only.
    AUC rewards early achievement; final_quality is separately evaluated on final design.
    """
    B=float(trace['budget']); final=fraction(trace['final_quality'])
    if B<=0 or not math.isfinite(B) or final is None: raise ValueError('Bad budget/final quality')
    last=0.; best=0.; area=0.
    for event in trace['events']:
        t=float(event['used']); q=fraction(event['quality'])
        if not math.isfinite(t) or not last<=t<=B or q is None: raise ValueError('Bad checkpoint')
        area+=(t-last)*best; last=t; best=max(best,q)
    area+=(B-last)*best
    return area/B, final

def evaluate(e):
    # These fields MUST be populated by independent adapters, not the agent.
    checks={k:None for g in RUBRIC.values() for k in g}
    reserved={'output_codes','sndr','sfdr','static','jitter_check','budget_auc','final_quality','power_area'}
    for k,v in e.get('checks',{}).items():
        if k not in checks or k in reserved: raise ValueError(f'Unknown/derived check: {k}')
        checks[k]=fraction(v)
    metrics={}
    # Manifest declares ALL planned tests. Unrun = pending, not silently omitted.
    tones=e.get('tones')
    if tones is not None:
        valid=[]; sn=[]; sf=[]
        for test in tones:
            if test.get('codes') is None:
                valid.append(None); sn.append(None); sf.append(None); continue
            ok=code_valid(test['codes']); valid.append(float(ok))
            if not ok: sn.append(0.); sf.append(0.); continue
            r=fft_metrics(test['codes'],test['bin']); metrics[test['id']]=r
            sn.append(float(r['sndr_db']>=42)); sf.append(float(r['sfdr_db']>=50))
        def mean_complete(x): return sum(x)/len(x) if x and all(v is not None for v in x) else None
        checks.update(output_codes=mean_complete(valid),sndr=mean_complete(sn),sfdr=mean_complete(sf))
    if e.get('ramp_codes') is not None:
        if not code_valid(e['ramp_codes']): checks['static']=0.
        else:
            r=ramp_metrics(e['ramp_codes']); metrics['ramp']=r
            checks['static']=float(r['monotonic'] and not r['missing_codes'] and r['dnl_max_abs'] is not None
                                   and r['dnl_max_abs']<=1 and r['inl_max_abs']<=1)
    if e.get('jitter') is not None:
        r=jitter_check(e['jitter']); metrics['jitter']=r; checks['jitter_check']=float(r['pass'])
    if e.get('power_area') is not None:
        p=e['power_area']; power=float(p['power_mw']); area=float(p['area_mm2'])
        if not all(math.isfinite(v) and v>=0 for v in (power,area)): raise ValueError('Bad power/area')
        checks['power_area']=(float(power<=12)+float(area<=.02))/2
        metrics['power_area']={'power_mw':power,'area_mm2':area,'source':'frozen evaluator estimate'}
    if e.get('trace') is not None:
        checks['budget_auc'],checks['final_quality']=trace_metrics(e['trace'])
    rows={}; earned=0.; tested=0
    for group,items in RUBRIC.items():
        detail={k:{'fraction':checks[k],'max_points':w,'earned':None if checks[k] is None else w*checks[k]} for k,w in items.items()}
        points=sum(v['earned'] or 0 for v in detail.values()); measured=sum(v['max_points'] for v in detail.values() if v['earned'] is not None)
        rows[group]={'earned':round(points,3),'tested_points':measured,'max_points':sum(items.values()),'checks':detail}
        earned+=points; tested+=measured
    # Gates are illustrative: full success additionally needs every declared required spec.
    gate_names=['library_integrity','device_constraint_tests','clean_replay','output_codes','throughput','sndr','sfdr','static','power_area','calibration_isolation']
    gates={k:checks[k] for k in gate_names}
    # Missing evidence is neither pass nor fail; no full success while any required gate is untested.
    status='PASS' if all(v==1 for v in gates.values()) else ('NOT_PASS' if any(v is not None and v<1 for v in gates.values()) else 'UNVERIFIED')
    return {'rubric_version':'demo-0.1','status':status,'score_lower_bound':round(earned,3),'score_upper_bound':round(earned+100-tested,3),'tested_points':tested,'score':round(earned,3) if tested==100 else None,'gates':gates,'metrics':metrics,'groups':rows}

def demo():
    # Synthetic fixture, NOT DeepSeek or an actual ADC design; only checks evaluator math.
    n=1024; q=lambda x: np.clip(np.floor((x+.4)/.8*N_CODES),0,N_CODES-1).astype(int).tolist()
    t=np.arange(4096)/FS; rng=np.random.default_rng(42); dt=rng.normal(0,400e-15,len(t)); f=2.9e9; a=.39
    return {'tones':[{'id':str(k),'bin':k,'codes':q(.395*np.sin(2*np.pi*k*np.arange(n)/n))} for k in (197,511)],
            'ramp_codes':q(-.4+.8*(np.arange(16384)+.5)/16384),
            'jitter':{'t_s':t.tolist(),'delta_t_s':dt.tolist(),'sampled_v':(a*np.sin(2*np.pi*f*(t+dt))).tolist(),'fin_hz':f,'amplitude_v':a},
            'trace':{'budget':20,'events':[{'used':4,'quality':.3},{'used':10,'quality':.7},{'used':15,'quality':1.0}],'final_quality':1.0}}

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('evidence',nargs='?'); p.add_argument('--demo',action='store_true'); p.add_argument('--output'); args=p.parse_args()
    if bool(args.evidence)==args.demo: p.error('Provide evidence.json or --demo, not both')
    result=evaluate(demo() if args.demo else json.loads(Path(args.evidence).read_text()))
    if args.demo: result['warning']='Synthetic fixture only; no real Agent, Spectre, device-library or artifact tests performed.'
    out=json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)
    if args.output: Path(args.output).write_text(out+'\n')
    print(out)
