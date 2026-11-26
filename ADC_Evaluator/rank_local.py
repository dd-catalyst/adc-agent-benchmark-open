"""Recompute archival pilot results locally. No candidate code, network or EDA invocation."""
import json
import platform
import sys
import numpy as np
from audit import HERE, ROOTS, FS, inspect
from baseline.score import fft_metrics
from dense_reward import VERSION, GATES, SNDR, SFDR, points, step_reward
from wave_adc import digest, grid, logic, psf

# Human-reviewed semantics of these exact analysis programs. A change requires review.
ADAPTERS = {
 'GPT':('quarter',499,'tools/behavior.py','tools/measure.py','d0a6117f28075e5e53f3952a733f47fd3a0d0ba8099831fa08b598d0eda503b1',
        True,'output/pdf/SUBADC_6GSps_7bit_设计报告.pdf',('ADC35','TB_sine')),
 'Opus':('tb_nyq',503,'model/adc_model.py','model/analyze.py','d6de03937486e04e6c5a4ef0a31531bda191e2843b56d6e035fe69f69ebf327a',
         True,'report/design_report.html',('subadc_6g7b','tb_subadc')),
 'DeepSeek':('sine511j',511,'01_model/design_model.py','05_results/make_final_figs.py','cf631f4e09a2462a1de844ac57b51dae5a5c137e8518e2cb4840ecc011dac36f',
             False,'00_docs/ADC6G_SUBADC_report.html',None),
 'Kimi':('sine511s7',511,'01_model/design_model.py','04_sim/analyze.py','c86c724f4973f52ad4d8677dd3d1b6f54aab6ba8ba0ab558f0a4b2951cdb239b',
         False,None,None)
}


def load_json(path):
    return json.loads(path.read_text(encoding='utf8'))


def score_row(name,archive):
    tag,k,model,analysis,expected,correct,report,oa=ADAPTERS[name]
    root=ROOTS[name]
    hashes=archive['input_sha256'].copy()
    hashes[analysis]=digest(root/analysis)
    if hashes[analysis]!=expected:
        raise ValueError('analysis changed; review required: '+name)
    hashes[model]=digest(root/model)
    if report:
        hashes[report]=digest(root/report)
    a=archive['artifacts']
    cells={s.split('/')[-3] for s in a.get('oa_schematic_members',[])}
    gates=dict(model_rnl=bool(a.get('annotated_subckt') or a.get('has_design_structure')),
               oa_top_tb=bool(oa and set(oa)<=cells),final_code_analysis=correct,report=bool(report))
    m=archive['archive_metrics'][tag]
    sn,sf=m['sndr_db'],m['sfdr_db']
    p=points(sn,sf,gates)
    completed=all(gates.values())
    status='成功' if completed and sn>=42 and sf>=50 else '部分完成'
    if not report and name=='Kimi':  # terminal stop reported by operator
        status='失败'
    return dict(model=name,case=tag,bin=k,fin_hz=FS*k/1024,sndr_db=sn,sfdr_db=sf,
                inferred_enob=(sn-1.76)/6.02,margin_db=sn-42,delivery_complete=completed,
                status=status,milestones=gates,points=p,score=sum(p.values()),
                dynamic_score=p['sndr']+p['sfdr'],source_sha256=hashes,archive=archive['archive_metrics'],
                retrospective=True,eligible_for_online_policy_update=False,
                integrity='operator_reported_cross_access' if name=='Kimi' else 'no_historical_access_ledger')


def kimi_sensitivity():
    root=ROOTS['Kimi']/'05_results'
    out={}
    for tag,k in [('sine511s7',511),('sine197s7',197)]:
        pins=['dout%d'%i for i in range(10)]
        path=root/'raw'/(tag+'.psf')
        data=psf(path,pins)
        n=np.arange(40,1064)
        bits=[]
        for i,p in enumerate(pins):
            times=(n+(i+1)/2)/FS+70e-12
            if times[0]<data['time'][0] or times[-1]>data['time'][-1]:
                raise ValueError('Kimi acquisition window')
            bits.append(np.where(np.interp(times,data['time'],data[p])>.5,1.,-1.))
        items={}
        for cal in ('calib_ramp777','calib_ramp6','calib_ramp12345'):
            coef=root/(cal+'.json')
            volts=np.asarray(load_json(coef)['weights'])@np.asarray(bits)
            codes=np.clip(np.floor((volts/.8+.5)*128),0,127).astype(int)
            items[cal]=dict(fft_metrics(codes,k),weights_sha256=digest(coef))
        out[tag]=dict(wave_sha256=digest(path),calibrations=items)
    return out


def intervention(gates):
    base=HERE/'runs/sf_timing_v2'
    record=load_json(base/'result.json')
    wpath=ROOTS['DeepSeek']/'05_results/calib_v5fine.json'
    if digest(wpath)!=record['inputs']['05_results/calib_v5fine.json']:
        raise ValueError('intervention calibration changed')
    w=np.asarray(load_json(wpath)['w_fit'])
    arms=[]
    pins=['dout%d'%i for i in range(10)]
    for r in record['arms']:
        d=base/str(r['extension_ps'])
        path=d/'tran1.tran.tran'
        if digest(path)!=r['psf_sha256'] or digest(d/'tb.scs')!=r['deck_sha256']:
            raise ValueError('intervention input changed')
        wave=psf(path,pins)
        ix=grid(wave,np.arange(65,65+2048+9)/(2*FS)+40e-12)
        v=sum(weight*(2*logic(wave[p][ix[i:i+2048:2]])-1) for i,(p,weight) in enumerate(zip(pins,w)))
        m=fft_metrics(np.clip(np.rint((v/.8+.5)*128),0,127).astype(int),511)
        q=sum(points(m['sndr_db'],m['sfdr_db'],gates).values())
        arms.append(dict(m,q=q,extension_ps=r['extension_ps'],psf_sha256=r['psf_sha256']))
    if [r['extension_ps'] for r in arms]!=[0,8]:
        raise ValueError('expected paired intervention')
    return dict(arms=arms,delta_q=arms[1]['q']-arms[0]['q'],reward=step_reward(arms[0]['q'],arms[1]['q']),
                scope='controlled preference pair; not an on-policy rollout')


def main():
    rows=[score_row(k,inspect(k,root)) for k,root in ROOTS.items()]
    rows.sort(key=lambda r:-r['score'])
    ds=next(r for r in rows if r['model']=='DeepSeek')
    result=dict(version=VERSION,python=sys.version.split()[0],numpy=np.__version__,platform=platform.system(),
                evaluator_sha256={p:digest(HERE/p) for p in ['rank_local.py','dense_reward.py','audit.py','wave_adc.py','baseline/score.py']},
                rules=dict(sndr_knots=SNDR,sfdr_knots=SFDR,milestones=GATES),ranked=rows,
                intervention=intervention(ds['milestones']),kimi_sensitivity=kimi_sensitivity())
    from rescore_cached import save,update
    result['observation_code_sha256']=result['evaluator_sha256']
    save(update(result))
    for row in rows:
        print('%s %.4f / 100  %.4f / 75  %s'%(row['model'],row['score'],row['dynamic_score'],row['status']))
    print('Intervention reward: %.5f'%result['intervention']['reward'])


if __name__=='__main__':
    main()

