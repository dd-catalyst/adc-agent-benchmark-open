# -*- coding: utf-8 -*-
"""Probe residue waveforms around the worst sine197 sample (n=1061)."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "04_sim"))
import analyze as A
import numpy as np

d = A.read_psf(os.path.join(os.path.dirname(__file__), "..", "05_results", "raw", "sine197dbg.psf"))
t = d["time"]

# sample n=1061: stage 0 samples at ph1 of cycle 1061 (t = 1061*T .. +78.33)
# stage 0 hold = ph2 of 1061; stage 1 hold = ph1 of 1062; stage 2 hold = ph2 of 1062
n = 1061
windows = [
    ("stage0 ph2(cyc1061)", n * A.T + 83.333e-12, "XADC.n0p", "XADC.n0n"),
    ("stage1 ph1(cyc1062)", (n + 1) * A.T, "XADC.n1p", "XADC.n1n"),
    ("stage2 ph2(cyc1062)", (n + 1) * A.T + 83.333e-12, "XADC.n2p", "XADC.n2n"),
    ("stage3 ph1(cyc1063)", (n + 2) * A.T, "XADC.n3p", "XADC.n3n"),
]
for title, t0, p, m in windows:
    print("=== %s ===" % title)
    idx = np.where((t > t0 - 5e-12) & (t < t0 + 82e-12))[0]
    for i in idx[::5]:
        print("  %8.1f ps  %9.2f mV" % ((t[i] - t0) * 1e12, 1e3 * (d[p][i] - d[m][i])))
