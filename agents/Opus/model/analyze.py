"""Post-processing of the transistor-free (ideal-device) Spectre simulations.

 - reads the retimed 13-bit raw word (D0..D5, flash thermometer F0..F6) at the strobe points
 - finds the pipeline latency
 - one-time foreground sine-fit LS calibration of the 13 weights (on the LF run), frozen after
 - reconstructs, re-quantizes to the 7-bit output word, computes SNDR/SFDR/ENOB
"""
import sys, json, os
import numpy as np
from psf import read_psf

FS_IN = 0.42          # input-referred differential full scale (+-), see report
FSAMP = 6e9
T = 1 / FSAMP
NB = 13
RES = os.environ.get('RESDIR', os.path.join(os.path.dirname(__file__), '..', 'netlist', 'results'))


def load_bits(tb):
    t, d = read_psf(os.path.join(RES, f'{tb}.tran1.tran.tran'))
    names = [f'q{k}' for k in range(6)] + [f'qf{j}' for j in range(7)]
    B = np.stack([d[n] for n in names], 1) > 0.5
    return t, B


def fin_of(tb):
    for line in open(os.path.join(RES, '..', f'{tb}.scs')):
        if line.startswith('parameters fin='):
            return float(line.split('fin=')[1].split()[0])


def feats(B):
    D = np.where(B[:, :6], 1.0, -1.0)
    return np.hstack([D, B[:, 6:].astype(float), np.ones((B.shape[0], 1))])


def ideal_w(G=1.75, Vd=0.2, g0=0.955):
    w = [Vd / G ** k / g0 for k in range(6)] + [0.1 / G ** 6 / g0] * 7 + [-0.35 / G ** 6 / g0]
    return np.array(w)


def sinefit3(y, f, tn):
    M = np.stack([np.sin(2 * np.pi * f * tn), np.cos(2 * np.pi * f * tn), np.ones_like(tn)], 1)
    c, *_ = np.linalg.lstsq(M, y, rcond=None)
    return c, M


def segment(B, n, L):
    return B[L:L + n]


def best_latency(B, n, f):
    best = None
    for L in range(0, B.shape[0] - n + 1):
        y = feats(segment(B, n, L)) @ ideal_w()
        tn = np.arange(n) * T
        c, M = sinefit3(y, f, tn)
        r = np.std(y - M @ c)
        if best is None or r < best[0]:
            best = (r, L)
    return best[1]


def calibrate(B, n, f, L):
    X = feats(segment(B, n, L))
    tn = np.arange(n) * T
    w = ideal_w()
    for _ in range(4):
        c, M = sinefit3(X @ w, f, tn)
        tgt = M[:, :2] @ c[:2]           # ideal sine with the fitted amplitude & phase
        w, *_ = np.linalg.lstsq(X, tgt, rcond=None)
    return w


def metrics(y, nh=7):
    n = y.size
    P = np.abs(np.fft.rfft(y - y.mean())) ** 2
    P[0] = 0
    k = int(np.argmax(P)); ps = P[k]
    sp = P.copy(); sp[k] = 0
    sndr = 10 * np.log10(ps / (P.sum() - ps))
    sfdr = 10 * np.log10(ps / sp.max())
    hb = []
    for h in range(2, nh + 1):
        b = (h * k) % n
        b = n - b if b > n // 2 else b
        hb.append(P[b])
    thd = 10 * np.log10(sum(hb) / ps)
    amp = 2 * np.sqrt(ps) / n
    return dict(sndr=float(sndr), sfdr=float(sfdr), thd=float(thd), enob=float((sndr - 1.76) / 6.02),
                amp=float(amp), dbfs=float(20 * np.log10(amp / FS_IN)), psd=10 * np.log10(P / ps + 1e-20))


def q7(y):
    lsb = 2 * FS_IN / 128
    c = np.clip(np.floor(y / lsb) + 64, 0, 127)
    return (c - 64 + 0.5) * lsb, c.astype(int)


def evaluate(tb, w, L, n):
    t, B = load_bits(tb)
    y = feats(segment(B, n, L)) @ w
    m_raw = metrics(y)
    y7, codes = q7(y)
    m7 = metrics(y7)
    return m_raw, m7, codes, y


if __name__ == '__main__':
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 512
    tag = sys.argv[2] if len(sys.argv) > 2 else ''
    tbs = sys.argv[3:] if len(sys.argv) > 3 else [f'tb_nyq{tag}']
    _, B = load_bits(f'tb_lf{tag}')
    f = fin_of(f'tb_lf{tag}')
    L = best_latency(B, n, f)
    w = calibrate(B, n, f, L)
    out = dict(latency_strobes=L, weights=list(map(float, w)), ideal=list(map(float, ideal_w())))
    for tb in [f'tb_lf{tag}'] + tbs:
        mr, m7, codes, y = evaluate(tb, w, L, n)
        wi = evaluate(tb, ideal_w(), L, n)[1]
        out[tb] = dict(raw={k: v for k, v in mr.items() if k != 'psd'}, out7={k: v for k, v in m7.items() if k != 'psd'},
                       nocal_out7_sndr=wi['sndr'], fin=fin_of(tb))
        print(f"{tb:16s} fin={fin_of(tb)/1e9:.4f}G  raw: SNDR {mr['sndr']:.2f} SFDR {mr['sfdr']:.1f} THD {mr['thd']:.1f} | "
              f"7b: SNDR {m7['sndr']:.2f} SFDR {m7['sfdr']:.1f} ENOB {m7['enob']:.2f} ({m7['dbfs']:.2f}dBFS) | no-cal 7b {wi['sndr']:.2f}")
        np.save(os.path.join(RES, f'{tb}_y.npy'), y)
    print('latency', L, 'weights/ideal', np.round(np.array(w) / ideal_w(), 3))
    json.dump(out, open(os.path.join(RES, f'summary{tag}.json'), 'w'), indent=1)
