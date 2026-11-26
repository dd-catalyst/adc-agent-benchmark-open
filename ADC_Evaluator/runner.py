"""Independent deterministic pilot. Run from an evaluator-owned directory."""
import argparse
import hashlib
import json
import platform
from pathlib import Path
import subprocess
import numpy as np
from baseline.score import fft_metrics, ramp_metrics
from wave_adc import UnresolvedPin, digest, grid, logic, psf
from lab import simulate

HERE = Path(__file__).resolve().parent
M = json.loads((HERE/'manifest.json').read_text())
FS = M['fs_hz']
PINS = ['b%d'%i for i in range(7)]
TRUSTED = {
    'results/decks/quarter.scs':'deafa3b51c09dea6455ee4e2c7bd43c42523fa057e3cda0c5886d435faeaa510',
    'design/cells.va':'86de45921e05b8d4137911060d4b1e64bcd7079cd282849b98cf8656854c0c42',
    'design/encode.va':'618b3056a32eaa7afa552472781bdc5262017335061321e77e84502c6124d8a0'
}


def approved(root):
    files = {}
    for name, expected in TRUSTED.items():
        data = (root/name).read_bytes()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError('adapter only supports the reviewed snapshot')
        files[Path(name).name] = data
    return files


def cases():
    return ['tone-%d'%k for k in M['tone_bins']] + ['ramp']


def cycles(case):
    if case not in cases():
        raise ValueError('unknown case')
    start, count = (M['first_ramp_cycle'], M['ramp_samples']) if case=='ramp' else (
        M['first_tone_cycle'], M['tone_samples'])
    return np.arange(start,start+count)


def expected(case):
    # Sample n-1 acquired at approximately 76 ps, observed at strobe n.
    t = (cycles(case)-1)/FS + 76e-12
    if case == 'ramp':
        v = -.408 + .816*(t*FS-4)/M['ramp_samples']
    else:
        k = int(case.split('-')[1])
        v = M['amplitude_v_peak_diff']*np.sin(2*np.pi*k*FS*t/M['tone_samples'])
    return np.clip(np.floor((v/M['vppd']+.5)*128),0,127).astype(int)


def deck(files, case):
    body = files['quarter.scs'].decode().split('subckt ADC35',1)[1].split('ends ADC35',1)[0]
    # Clocks and reference bias are part of this DUT's declared adapter.
    original = files['quarter.scs'].decode()
    clocks = original.split('ends ADC35',1)[1].split('Vinm',1)[0]
    bias = 'Vcm '+original.split('Vcm ',1)[1].split('simOptions',1)[0]
    source = []
    for node, sign in [('sp',1),('sm',-1)]:
        if case=='ramp':
            a,b=.5-sign*.204,.5+sign*.204
            v='type=pwl wave=[0 %s (4*T) %s (%d*T) %s]'%(a,a,4+M['ramp_samples'],b)
        else:
            freq=int(case.split('-')[1])*FS/M['tone_samples']
            v='type=sine dc=.5 ampl=%s freq=%s'%(sign*M['amplitude_v_peak_diff']/2,freq)
        source.append('V%s (%s 0) vsource %s'%(node,node,v))
    return ('simulator lang=spectre\nglobal 0\nparameters T=%s RA=200\n'%(1/FS)
            +'ahdl_include "cells.va"\nahdl_include "encode.va"\nsubckt ADC35'+body+'ends ADC35'
            +clocks+'\n'.join(source)+'\n'+bias+'simOptions options reltol=1e-5\nsave '+' '.join(PINS)
            +'\ntran1 tran stop=%d*T maxstep=0.5p strobeperiod=T strobedelay=%dp strobeoutput=strobeonly\n'
            %(cycles(case)[-1]+2,M['strobe_ps'])).encode()


def measurements(case, codes):
    if codes.shape != cycles(case).shape or codes.dtype.kind not in 'iu' or np.any((codes<0)|(codes>127)):
        raise ValueError('invalid final code vector')
    delta = codes.astype(float)-expected(case)
    aligned = np.sqrt(np.mean(delta**2)) < 4  # pilot, RMS LSB including gain/aperture errors
    if case == 'ramp':
        r=ramp_metrics(codes)
        ok=(r['monotonic'] and not r['missing_codes'] and r['dnl_max_abs']<=M['dnl_lsb']
            and r['inl_max_abs']<=M['inl_lsb'])
        checks={'static':bool(ok and aligned)}
    else:
        r=fft_metrics(codes,int(case.split('-')[1]))
        checks=dict(output_codes=True,throughput=bool(aligned),sndr=bool(aligned and r['sndr_db']>=M['sndr_db']),
                    sfdr=bool(aligned and r['sfdr_db']>=M['sfdr_db']))
    return dict(metrics=dict(r, alignment_rms_lsb=float(np.sqrt(np.mean(delta**2)))), checks=checks)


def score(rows):
    if [r['id'] for r in rows] != cases():
        raise ValueError('manifest mismatch')
    earned=tested=0
    for row in rows:
        weights={'static':3} if row['id']=='ramp' else dict(output_codes=2.5,throughput=2,sndr=3,sfdr=2)
        if row['status']=='UNVERIFIED':
            continue
        if row['status']!='MEASURED' or set(row['checks'])!=set(weights):
            raise ValueError('incomplete result')
        for k,w in weights.items():
            if type(row['checks'][k]) is not bool:
                raise ValueError('invalid result')
            tested+=w
            earned+=w*row['checks'][k]
    return dict(lower=earned,upper=100-tested+earned,tested_weight=tested,
                status='PARTIAL' if tested>earned and earned else 'FAIL' if tested>0 and not earned else 'UNVERIFIED')


def run(out, reference=None):
    out.mkdir(parents=True,exist_ok=False)
    source_hashes={p:digest(HERE/p) for p in ['runner.py','lab.py','wave_adc.py','baseline/score.py']}
    manifest_hash=digest(HERE/'manifest.json')
    adapter_error=None
    try:
        files=approved(reference) if reference is not None else None
    except (ValueError,OSError) as exc:
        files=None
        adapter_error=str(exc)
    rows=[]
    for case in cases():
        d=out/case
        row=dict(id=case)
        try:
            if adapter_error:
                raise ValueError(adapter_error)
            if files:
                simulate(d,dict({'tb.scs':deck(files,case)},**{k:files[k] for k in ['cells.va','encode.va']}))
                wave=psf(d/'tran1.tran.tran',PINS)
                ix=grid(wave,cycles(case)/FS+M['strobe_ps']*1e-12)
                codes=sum(logic(wave[p][ix])<<i for i,p in enumerate(PINS))
            else:
                d.mkdir()
                codes=expected(case)
            np.save(str(d/'codes.npy'),codes)
            row.update(measurements(case,codes),status='MEASURED')
        except UnresolvedPin as e:
            failed={'static':False} if case=='ramp' else dict.fromkeys(('output_codes','throughput','sndr','sfdr'),False)
            row.update(status='MEASURED',checks=failed,reason=str(e),error_class='candidate_output')
        except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as e:
            row.update(status='UNVERIFIED', reason=str(e),error_class='runner_or_adapter_review')
        row['files']={p.name:digest(p) for p in sorted(d.glob('*')) if p.is_file()}
        rows.append(row)
        with (out/'test_results.jsonl').open('a') as journal:
            journal.write(json.dumps(row,sort_keys=True)+'\n')
    result=score(rows)
    result.update(mode=('unsupported_reference' if adapter_error else 'reviewed_reference_spectre')
                  if reference else 'synthetic_self_test',
                  manifest_sha256=manifest_hash,version=M['version'],
                  input_sha256=TRUSTED if files else {}, numpy=np.__version__,python=platform.python_version(),
                  evaluator_sha256=source_hashes)
    (out/'score.json').write_text(json.dumps(result,indent=2))
    return result


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--reference',type=Path)
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    print(json.dumps(run(args.out,args.reference),indent=2))

