"""Mutate trusted evaluator source in disposable copies, run named regression oracles."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE=Path(__file__).resolve().parent
# Each change must reach the named assertion. Import errors/timeouts are not kills.
CASES=[
 ('omit_feedback_parasitic','pdk.py','return 2*f/g*(cs+cp)/cs','return 2*f/g','test_feedback'),
 ('wrong_fft_denominator','baseline/score.py','max(p.sum(),1e-300)','max(p.max(),1e-300)','test_fft'),
 ('ignore_missing_code','runner.py',"and not r['missing_codes']","and True",'test_ramp'),
 ('bypass_sample_association','runner.py','< 4  # pilot','< 400  # pilot','test_alignment'),
 ('skip_manifest','runner.py',"if [r['id'] for r in rows] != cases():","if False:",'test_score'),
 ('charge_unrun','runner.py',"if row['status']=='UNVERIFIED':","if row['status']=='UNVERIFIED':\n            tested+=sum(weights.values())",'test_score'),
 ('free_sf_current','pdk.py','base.update(static_w=bias,gain=gain','base.update(static_w=50e-6,gain=gain','test_physics'),
 ('omit_clock_cost','pdk.py',"for p in parts.values()),","for k,p in parts.items() if k!='clock'),",'test_cost'),
 ('lost_aperture_jitter','public_model.py','f*(t+dt)','f*t','test_jitter'),
 ('variance_as_rms','public_model.py','math.sqrt(KB*temp/c)*z','(KB*temp/c)*z','test_thermal'),
 ('constant_radix','pdk.py','np.cumprod(gains)','gains[0]**np.arange(1,len(gains)+1)','test_residue'),
 ('reverse_direction','intervention.py',"if plan['direction']=='increase'","if plan['direction']=='decrease'",'test_hypothesis'),
 ('best_as_final','trajectory.py','final=final,best_observed','final=best,best_observed','test_budget'),
 ('accept_wrong_node','wave_adc.py','if key != expected:','if False:','test_psf'),
]


def sweep():
    records=[]
    for label,filename,old,new,test in CASES:
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for path in list(HERE.glob('*.py'))+[HERE/'prediction.json',HERE/'manifest.json']:
                shutil.copy2(str(path),str(root/path.name))
            (root/'baseline').mkdir()
            shutil.copy2(str(HERE/'baseline/score.py'),str(root/'baseline/score.py'))
            path=root/filename
            src=path.read_text(encoding='utf8')
            if src.count(old)!=1:
                raise ValueError('stale mutation '+label)
            path.write_text(src.replace(old,new),encoding='utf8')
            p=subprocess.run([sys.executable,'-B','-m','unittest','test_evaluator.Tests.'+test],
                             cwd=str(root),capture_output=True,text=True,timeout=30)
            killed=p.returncode==1 and 'FAIL: '+test in p.stderr and 'AssertionError' in p.stderr
            records.append(dict(id=label,oracle=test,killed=killed,
                                outcome='KILLED' if killed else 'SURVIVED' if p.returncode==0 else 'ERROR'))
    return records


if __name__=='__main__':
    rows=sweep()
    print(json.dumps(dict(killed=sum(r['killed'] for r in rows),total=len(rows),results=rows),indent=2))

