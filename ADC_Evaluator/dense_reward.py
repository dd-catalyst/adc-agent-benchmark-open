"""Evidence-gated ADC reward. Inputs are evaluator observations."""
import math
from baseline.score import fft_metrics
import numpy as np

VERSION = 'adc-tiered-3'
SNDR = [(0,0),(30,.15),(38,.32),(42,.75),(44,.95),(50,1)]
SFDR = [(0,0),(35,.15),(50,.60),(60,.95),(80,1)]
GATES = {'model_rnl':4,'oa_top_tb':7,'final_code_analysis':8,'report':6}
TIER_FACTORS = {'no_model':0., 'model':.25, 'oa':.65, 'final':1.}


def utility(db,knots):
    if not math.isfinite(db):
        raise ValueError('invalid dB value')
    return float(np.interp(db,*zip(*knots)))


def evidence_tier(gates):
    if set(gates)!=set(GATES) or any(type(x) is not bool for x in gates.values()):
        raise ValueError('four adjudicated milestones required')
    if not gates['model_rnl']:
        return 'no_model'
    if not gates['oa_top_tb']:
        return 'model'
    return 'final' if gates['report'] and gates['final_code_analysis'] else 'oa'


def points(sndr,sfdr,gates):
    factor=TIER_FACTORS[evidence_tier(gates)]
    return dict(sndr=factor*60*utility(sndr,SNDR),
                sfdr=factor*15*utility(sfdr,SFDR),
                **{k:w*int(gates[k]) for k,w in GATES.items()})


def acceptance(sndr,sfdr,gates):
    """Five fixed deliverables; a blocked specification remains in the denominator."""
    points(sndr,sfdr,gates)  # enforce the same gate schema as the reward
    eligible=all(gates.values())
    def check(value):
        return 'pass' if value else 'unmet'
    checks=dict(design_package=check(gates['model_rnl'] and gates['report']),
                oa=check(gates['oa_top_tb']),code_path=check(gates['final_code_analysis']),
                sndr=check(sndr>=42) if eligible else 'blocked',
                sfdr=check(sfdr>=50) if eligible else 'blocked')
    passed=sum(v=='pass' for v in checks.values())
    return dict(checks=checks,passed=passed,total=len(checks),rate=passed/len(checks))


def checkpoint_quality(codes,tone_bin,gates,association_ok,infra_ok=True,integrity_ok=True):
    """Public RL potential. Harness owns stimulus association/integrity and milestone checks.
    Unavailable infrastructure or disqualified trajectory is masked. A measured
    invalid conversion loses dynamic credit but can retain earned milestones.
    """
    if not infra_ok or not integrity_ok or codes is None:
        return None
    arr=np.asarray(codes)
    if arr.shape!=(1024,) or arr.dtype.kind not in 'iu' or np.any((arr<0)|(arr>=128)) or not association_ok:
        return sum(points(0,0,gates).values())
    m=fft_metrics(arr,tone_bin)
    return sum(points(m['sndr_db'],m['sfdr_db'],gates).values())


def step_reward(previous,current):
    if previous is None or current is None:
        return None
    if not all(math.isfinite(q) and 0<=q<=100 for q in (previous,current)):
        raise ValueError('invalid potential')
    return (current-previous)/10

