"""Read Spectre PSF ASCII output; decode seven pins and check the sampling grid."""
from pathlib import Path
import argparse, json
import numpy as np
from behavior import fft_metrics, FS, LS, ROOT

def decode(path):
    data=path.read_text().split('\nVALUE\n',1)[1].split('\nEND',1)[0]; pairs=[s.split() for s in data.splitlines() if s.strip()]; samples=np.array([float(v) for _,v in pairs]).reshape(-1,8)
    assert all(k==('"time"' if i%8==0 else f'"b{i%8-1}"') for i,(k,_) in enumerate(pairs))
    t=samples[:,0]; n=np.rint((t-26e-12)*FS).astype(int);valid=np.abs(t-(n/FS+26e-12))<0.1e-12
    n=n[valid]; assert np.all(np.diff(n)==1)
    v=samples[valid,1:]; assert np.all((v<.1)|(v>.9)), 'uncertain output level at readout'
    code=(v>.5)@(1<<np.arange(7));return n,code

def analyze(name):
    n,code=decode(ROOT/'results'/f'{name}.psf');res={'samples':len(n)}
    if name=='ramp':
        keep=(n>=5)&(n<=4101); n=n[keep];code=code[keep];rv=-.408+.816*((n-1+72e-12*FS)-4)/4096
        assert np.all(np.diff(code)>=0); allcodes=np.unique(code);res['missing']=128-len(allcodes)
        trans=np.array([(rv[j]+rv[j-1])/2 for k in range(1,128) for j in [np.searchsorted(code,k)] ]); step=(trans[-1]-trans[0])/126
        inl=(trans-trans[0])/step-np.arange(127);dnl=np.diff(trans)/step-1
        np.savetxt(ROOT/'results'/'linearity.csv',np.c_[np.arange(1,128),trans,inl,np.r_[dnl,np.nan]],delimiter=',',header='transition_code,Vdiff_V,endpoint_INL_LSB,next_code_DNL_LSB',comments='');res.update(dnl=[min(dnl),max(dnl)],inl=[min(inl),max(inl)],first_last_V=[trans[0],trans[-1]],resolution_lsb=.816/4096/LS)
    else:
        code=code[(n>=8)&(n<1032)];assert len(code)==1024; k=17 if name in ('low','low_ref') else 499
        res.update(fft_metrics(code,k));res['fin_hz']=FS*k/1024+(FS if name in ('rf','rf_ref') else 0)
    return res
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('cases',nargs='*',default=['slow','nyq','low','ramp','tight','rf','half','quarter','slow_ref','low_ref','rf_ref']);args=ap.parse_args(); out={s:analyze(s) for s in args.cases};print(json.dumps(out,indent=2));(ROOT/'results'/'spectre.json').write_text(json.dumps(out,indent=2))
