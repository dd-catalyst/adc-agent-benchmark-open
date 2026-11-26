"""Static mismatch across a channel, fresh differential thermal noise and jitter per aperture."""
from pathlib import Path
import json
import numpy as np
ROOT=Path(__file__).resolve().parents[1]; FS=6e9; LS=.8/128; N=8192

def fft_metrics(code,k):
    centered=code-code.mean(); power=np.abs(np.fft.rfft(centered))**2
    power[1:-1]*=2; sig=power[k];power[[0,k]]=0
    sndr=10*np.log10(sig/power.sum());sfdr=10*np.log10(sig/power.max())
    return dict(sndr_db=float(sndr),sfdr_dbc=float(sfdr),enob=float((sndr-1.76)/6.02))

def channel(seed,ro=200,k=3991,noisy=True):
    rng=np.random.default_rng(seed); n=np.arange(N+1); fin=k*FS/N
    jitter=rng.normal(0,70e-15,len(n)) if noisy else 0
    tau=(25+38)*(64+7*.55)*1e-15; w=2*np.pi*fin
    x=.4*10**(-1/20)/np.hypot(1,w*tau)*np.sin(w*(n/FS+76e-12+jitter)-np.arctan(w*tau))
    if noisy:x+=rng.normal(0,np.sqrt(2*1.380649e-23*300/64e-15),len(n))
    ladder=np.cumsum(1+(rng.normal(0,.003,32) if noisy else np.zeros(32))); taps=np.r_[-.4,-.4+.8*ladder/ladder[-1]]
    coarse=taps[4:32:4]+(rng.normal(0,.003,7) if noisy else 0)
    c=np.sum(x[:,None]+(rng.normal(0,.001,(len(n),7)) if noisy else 0)>=coarse,axis=1)
    dac=taps[4*c+2];gain=3.99*(1+(rng.normal(0,.004) if noisy else 0));target=gain*(x-dac)
    # At the DAC update the amplifier has followed the new input against the preceding tap.
    pre=np.clip(gain*(x-np.roll(dac,1)),-.44,.44)
    r=target+(pre-target)*np.exp(-61e-12/(ro*(20+31*.55)*1e-15))
    if noisy:r+=rng.normal(0,.00045*gain,len(n))
    thresholds=taps[1:32]+(rng.normal(0,.0018,31) if noisy else 0)
    f=np.sum(r[:,None]+(rng.normal(0,.0015,(len(n),31)) if noisy else 0)>=thresholds,axis=1)
    return fft_metrics(np.clip(16*c+f-8,0,127)[1:],k)

if __name__=='__main__':
    rows=[dict(seed=i,**channel(i)) for i in range(64)];out={'N':N,'bin':3991,'fs':FS,'trials':rows,'no_noise':{str(r):channel(0,r,noisy=False) for r in (200,450)},'percentiles':{key:np.percentile([r[key] for r in rows],[0,5,50,95,100]).tolist() for key in ('sndr_db','sfdr_dbc','enob')}}
    (ROOT/'results'/'behavior.json').write_text(json.dumps(out,indent=2));print(out['percentiles']);print(out['no_noise'])
