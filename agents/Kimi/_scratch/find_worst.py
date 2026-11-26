# -*- coding: utf-8 -*-
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "04_sim"))
import analyze as A
import numpy as np
import json

d = A.read_psf(os.path.join(os.path.dirname(__file__), "..", "05_results", "raw", "sine197.psf"))
w = np.array(json.load(open(os.path.join(os.path.dirname(__file__), "..", "05_results", "calib_ramp5.json")))["weights"])
nfft = 1024
ns, D = A.extract_decisions(d, 40, 40 + nfft, read_delay=70e-12)
u = A.reconstruct(D, w)
n = np.arange(nfft)
s = np.sin(2 * np.pi * 197 * n / nfft); c = np.cos(2 * np.pi * 197 * n / nfft)
M = np.vstack([s, c]).T
coef, *_ = np.linalg.lstsq(M, u, rcond=None)
x_ref = M @ coef
err = u - x_ref
worst = np.argsort(-np.abs(err))[:12]
for i in worst:
    bits = "".join("1" if v > 0 else "0" for v in D[:, i])
    print("sample %4d x=%8.2fmV err=%8.2fmV D=%s" % (ns[i], 1e3 * x_ref[i], 1e3 * err[i], bits))
