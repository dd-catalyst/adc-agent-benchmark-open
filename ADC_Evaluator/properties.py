"""Seeded generative checks with absolute and metamorphic oracles."""
import numpy as np
from baseline.score import fft_metrics,ramp_metrics
from public_model import sampled_sine,noise
from pdk import KB,residue_weights


def jitter_property(sample=sampled_sine):
    for seed in range(8):
        rng=np.random.default_rng(seed)
        t=np.arange(4096)/6e9
        f=rng.uniform(.7e9,2.95e9)
        d=rng.normal(0,rng.uniform(50e-15,300e-15),len(t))
        ref=.39*np.sin(2*np.pi*f*t)
        slope=.39*2*np.pi*f*np.cos(2*np.pi*f*t)
        err=sample(t,d,f,.39)-ref
        twice=sample(t,2*d,f,.39)-ref
        if np.linalg.norm(err-slope*d)>.02*np.linalg.norm(slope*d):
            return False
        if not np.isclose(np.mean(twice**2),4*np.mean(err**2),rtol=.015):
            return False
    return True


def thermal_property(sampler=noise):
    rng=np.random.default_rng(510)
    z=rng.normal(size=65536)
    for c in rng.uniform(2e-15,150e-15,12):
        v=np.var(sampler(c,300,z))
        if not (np.isclose(v,KB*300/c,rtol=.025,atol=0)
                and np.isclose(np.var(sampler(2*c,300,z)),v/2,rtol=.001,atol=0)
                and np.isclose(np.var(sampler(c,600,z)),2*v,rtol=.001,atol=0)):
            return False
    return True


def residue_property(weights=residue_weights):
    rng=np.random.default_rng(37)
    for n in rng.integers(2,13,80):
        g=rng.uniform(1.3,1.9,n)
        f=.4*(g-1)
        x=rng.uniform(-.4,.4)
        r=x
        d=[]
        for gain,feedback in zip(g,f):
            d.append(1 if r>=0 else -1)
            r=gain*r-feedback*d[-1]
            if abs(r)>.4+1e-12:
                return False
        if not np.isclose(np.dot(d,weights(g,f))+r/np.prod(g),x,atol=1e-12,rtol=0):
            return False
    return True


def fft_property():
    rng=np.random.default_rng(241)
    n=8192
    for k in rng.choice(np.arange(1,4000,2),12,replace=False):
        theta=2*np.pi*k*np.arange(n)/n
        v=.495*np.sin(theta+rng.uniform(0,6))+.5
        sn=[]
        for bits in (6,7):
            c=np.floor(v*(1<<bits)).astype(int)
            power=fft_metrics(c,int(k))['sndr_db']
            # Independent least-squares time-domain distortion oracle.
            mat=np.column_stack([np.ones(n),np.sin(theta),np.cos(theta)])
            fit=mat@np.linalg.lstsq(mat,c,rcond=None)[0]
            ref=10*np.log10(np.var(fit)/np.mean((c-fit)**2))
            shift=fft_metrics(np.roll(c,179),int(k))['sndr_db']
            if max(abs(power-ref),abs(power-shift))>1e-8:
                return False
            sn.append(power)
        if abs(sn[1]-sn[0]-6.02)>.65:
            return False
    return True


def ramp_property():
    rng=np.random.default_rng(5)
    for _ in range(40):
        widths=rng.integers(4,32,size=128)
        r=ramp_metrics(np.repeat(np.arange(128),widths))
        trans=np.cumsum(widths)[:-1]
        normalized=(trans-trans[0])/((trans[-1]-trans[0])/126)
        inl=normalized-np.arange(127)
        if not np.allclose([r['inl_max_abs'],r['dnl_max_abs']],
                           [max(abs(inl)),max(abs(np.diff(inl)))],atol=1e-10):
            return False
    return True

