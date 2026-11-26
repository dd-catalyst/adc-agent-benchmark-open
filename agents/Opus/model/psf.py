"""Minimal PSF-ASCII transient reader (spectre -format psfascii)."""
import numpy as np, re
def read_psf(fn):
    txt = open(fn, 'r', errors='replace').read()
    i_tr = txt.index('\nTRACE\n'); i_val = txt.index('\nVALUE\n')
    names = re.findall(r'^"([^"]+)" "[^"]*"', txt[i_tr:i_val], re.M)
    toks = txt[i_val + 7:].split()
    data = {n: [] for n in names}; t = []
    j = 0; cur = None
    while j < len(toks):
        k = toks[j].strip('"')
        if k == 'time': t.append(float(toks[j+1])); j += 2
        elif k in data: data[k].append(float(toks[j+1])); j += 2
        elif k == 'END': break
        else: j += 1
    return np.array(t), {k: np.array(v) for k, v in data.items()}
