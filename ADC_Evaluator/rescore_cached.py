"""Apply current rubric solely to retained observations."""
import json
from pathlib import Path
from dense_reward import VERSION, GATES, SNDR, SFDR, TIER_FACTORS, evidence_tier, points, acceptance, step_reward
from wave_adc import digest

HERE=Path(__file__).resolve().parent


def update(data):
    for row in data['ranked']:
        gates=row['milestones']
        p=points(row['sndr_db'],row['sfdr_db'],gates)
        a=acceptance(row['sndr_db'],row['sfdr_db'],gates)
        tier=evidence_tier(gates)
        row.update(points=p,score=sum(p.values()),dynamic_score=p['sndr']+p['sfdr'],
                   evidence_tier=tier,dynamic_factor=TIER_FACTORS[tier],
                   performance_eligible=TIER_FACTORS[tier]>0,formal_eligible=tier=='final',acceptance=a)
        row['reasoning_effort']={'GPT':'High','Opus':'Medium','DeepSeek':'MAX','Kimi':'MAX'}[row['model']]
        if a['passed']==a['total']:
            row['status']='成功'
        elif row['status']!='失败':
            row['status']='部分完成'
    data['ranked'].sort(key=lambda r:-r['score'])
    experiment=data['intervention']
    gates=next(r['milestones'] for r in data['ranked'] if r['model']=='DeepSeek')
    for arm in experiment['arms']:
        arm['q']=sum(points(arm['sndr_db'],arm['sfdr_db'],gates).values())
    before,after=[arm['q'] for arm in experiment['arms']]
    experiment.update(delta_q=after-before,reward=step_reward(before,after))
    data.update(version=VERSION,rules=dict(sndr_knots=SNDR,sfdr_knots=SFDR,milestones=GATES,
                dynamic_factors=TIER_FACTORS,formal_gate='all four milestones',pass_rate_denominator=5),
                evaluator_sha256={p:digest(HERE/p) for p in ('dense_reward.py','rescore_cached.py')})
    return data


def save(data):
    (HERE/'runs/dense_scores.json').write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf8')


if __name__=='__main__':
    src=HERE/'runs/dense_scores_v1.json'
    data=json.loads(src.read_text(encoding='utf8'))
    data['cached_input']=dict(file=src.name,sha256=digest(src),version=data['version'],
                              observation_code_sha256=data['evaluator_sha256'])
    save(update(data))

