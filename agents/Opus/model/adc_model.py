"""
Behavioral model of a 6 GS/s, 7 b sub-ADC for a multi-way time-interleaved ADC.

Architecture (see report): front-end bootstrapped THA (STG0, 1 comparator) followed by
N passive-gain 1-bit pipelined stages that use differential sampling (x2) + source-follower
buffer (net gain G < 2, sub-radix-2 redundancy) and *speculative quantization* (two
reference-embedded comparators per stage, selected by the previous decision), and a 3 b
back-end flash.  Decisions D0..D(N-1) (+-1) and the flash thermometer code are combined
with foreground-calibrated weights.

Signal recursion (differential voltages):
    U0      = THA held input
    D_k     = sign(U_k)                      (resolved *speculatively* from U_{k-1})
    U_{k+1} = G_k * (U_k - D_k * Vd)         (MDAC k+1, passive x2, SF buffer)
    flash   quantizes U_N
    U0 = sum_k D_k Vd / G^k + U_N / G^N
"""
from __future__ import annotations
import numpy as np
from dataclasses import dataclass, field, replace

KT = 1.380649e-23 * 300.0


@dataclass
class P:
    fs: float = 6e9
    a: float = 0.4            # differential full scale = +-a  (0.8 Vppd)
    G: float = 1.75           # nominal inter-stage gain
    Vd: float = 0.2           # DAC step (= a/2)
    N: int = 6                # number of MDAC stages (decisions D0..D(N-1))
    fbits: int = 3            # back-end flash bits
    # front-end THA
    CH: float = 150e-15       # hold cap per side
    tau_trk: float = 8e-12    # tracking time-constant (Ron*CH)
    trk_frac: float = 0.5     # tracking window fraction of T
    k_ron: float = 0.02       # residual signal-dependent Ron modulation (dR/R per V)
    hd3_tha: float = -62.0    # THA buffer HD3 at full scale [dBc]
    jitter: float = 50e-15    # rms aperture jitter
    # MDAC stages
    CS: float = 60e-15        # sampling cap per side
    sig_gain: float = 0.01    # random gain mismatch per stage (rel.)
    sig_vd: float = 0.005     # random DAC-level mismatch per stage (rel.)
    hd3_sf: float = -50.0     # SF HD3 at full residue swing [dBc]
    vn_sf: float = 0.25e-3    # SF output noise (rms, diff)
    tau_set: float = 12e-12   # residue settling time constant (SF + next CS)
    t_logic: float = 12e-12   # DAC drive logic delay after decision valid
    # comparators
    sig_os: float = 8e-3      # comparator offset sigma (uncalibrated)
    sig_th: float = 0.01      # level-shift-cap threshold error (rel. to Vd)
    vn_cmp: float = 1.5e-3    # comparator input noise (rms)
    t0_cmp: float = 15e-12    # comparator intrinsic delay
    tau_reg: float = 6e-12    # regeneration time constant
    VL: float = 0.5           # latch output swing for metastability model
    sig_os_flash: float = 8e-3
    seed: int = 1

    @property
    def T(self):
        return 1.0 / self.fs


def _cubic_coef(hd3_db, amp):
    """y = x + c3 x^3 ; HD3 = c3 amp^2 / 4  ->  c3."""
    if hd3_db is None:
        return 0.0
    return 4.0 * 10 ** (hd3_db / 20.0) / amp ** 2


class SubADC:
    def __init__(self, p: P, mc_seed=None):
        self.p = p
        rng = np.random.default_rng(p.seed if mc_seed is None else mc_seed)
        N = p.N
        # frozen (mismatch) parameters for one chip instance
        self.Gk = p.G * (1 + p.sig_gain * rng.standard_normal(N))
        self.Vdk = p.Vd * (1 + p.sig_vd * rng.standard_normal(N))
        self.os0 = p.sig_os * rng.standard_normal()
        self.os_p = p.sig_os * rng.standard_normal(N)       # comparator for D_{k-1}=+1 branch
        self.os_m = p.sig_os * rng.standard_normal(N)
        self.th_p = p.Vd * (1 + p.sig_th * rng.standard_normal(N))
        self.th_m = p.Vd * (1 + p.sig_th * rng.standard_normal(N))
        nf = 2 ** p.fbits - 1
        self.fth = p.a * (np.arange(nf) - (nf - 1) / 2) / ((nf + 1) / 2) \
            + p.sig_os_flash * rng.standard_normal(nf)
        self.rng = np.random.default_rng((mc_seed or p.seed) + 1000)

    # ---------------- front end ----------------
    def tha(self, A, f, n, phase=0.0):
        """Exact first-order RC tracking of a sine, with memory, jitter and noise."""
        p, rng = self.p, self.rng
        T = p.T
        w = 2 * np.pi * f
        tn = np.arange(n) * T + p.jitter * rng.standard_normal(n)
        H = 1.0 / (1 + 1j * w * p.tau_trk)
        ss = lambda t: A * np.abs(H) * np.sin(w * t + phase + np.angle(H))
        ttrk = p.trk_frac * T
        beta = np.exp(-ttrk / p.tau_trk)
        v = np.empty(n)
        prev = 0.0
        ss_end = ss(tn)
        ss_beg = ss(tn - ttrk)
        for i in range(n):
            v[i] = ss_end[i] + (prev - ss_beg[i]) * beta
            prev = v[i]
        # signal-dependent Ron (residual bootstrap error):  dv ~ -tau*k*v*dv/dt
        dvdt = A * np.abs(H) * w * np.cos(w * tn + phase + np.angle(H))
        v = v - p.tau_trk * p.k_ron * v * dvdt
        v += np.sqrt(2 * KT / p.CH) * rng.standard_normal(n)
        c3 = _cubic_coef(p.hd3_tha, p.a)
        v = v - c3 * v ** 3      # compressive THA buffer
        vin_ideal = A * np.sin(w * np.arange(n) * T + phase)
        return v, vin_ideal

    # ---------------- comparator ----------------
    def _cmp(self, vin):
        p, rng = self.p, self.rng
        v = vin + p.vn_cmp * rng.standard_normal(vin.shape)
        d = np.where(v >= 0, 1.0, -1.0)
        tdec = p.t0_cmp + p.tau_reg * np.log(p.VL / np.maximum(np.abs(v), 1e-12))
        tav = p.T / 2 - p.t_logic
        meta = tdec > tav
        d = np.where(meta, rng.choice([-1.0, 1.0], size=vin.shape), d)
        late = np.clip(tdec - tav, 0, p.T / 2)
        return d, late, meta

    # ---------------- conversion ----------------
    def convert(self, U0):
        p, rng = self.p, self.rng
        n = U0.size
        N = p.N
        D = np.zeros((n, N))
        U = U0.copy()
        c3 = _cubic_coef(p.hd3_sf, p.G * p.Vd)
        # D0 from STG0 comparator: whole half period available
        d, late, meta = self._cmp(U + self.os0)
        D[:, 0] = d
        nmeta = int(meta.sum())
        for k in range(N):
            dk = D[:, k]
            # --- speculative comparators of the *next* decision, operating on U_k
            if k + 1 < N:
                cp = U - self.th_p[k] + self.os_p[k]
                cm = U + self.th_m[k] + self.os_m[k]
                dp, lp, mp = self._cmp(cp)
                dm, lm, mm = self._cmp(cm)
                D[:, k + 1] = np.where(dk > 0, dp, dm)
                late_next = np.where(dk > 0, lp, lm)
                nmeta += int(np.where(dk > 0, mp, mm).sum())
            # --- MDAC k+1 : residue generation (passive x2 * SF), driven by D_k
            tgt = self.Gk[k] * (U - dk * self.Vdk[k])
            tgt = tgt - c3 * tgt ** 3
            tgt += np.sqrt(2 * KT / p.CS) * rng.standard_normal(n) + p.vn_sf * rng.standard_normal(n)
            ts = p.T / 2 - p.t_logic - late        # late = lateness of D_k
            beta = np.exp(-np.maximum(ts, 0) / p.tau_set)
            Un = np.empty(n)
            prev = 0.0
            for i in range(n):
                Un[i] = tgt[i] + (prev - tgt[i]) * beta[i]
                prev = Un[i]
            U = Un
            if k + 1 < N:
                late = late_next
        # back-end flash on U_N
        therm = (U[:, None] > self.fth[None, :]).astype(float)
        self.nmeta = nmeta
        return D, therm, U

    # ---------------- reconstruction ----------------
    def ideal_weights(self):
        p = self.p
        N = p.N
        w = np.array([p.Vd / p.G ** k for k in range(N)])
        lsb_f = 2 * p.a / 2 ** p.fbits
        wf = np.full(2 ** p.fbits - 1, lsb_f / p.G ** N)
        off = -(2 ** p.fbits - 1) / 2 * lsb_f / p.G ** N
        return np.concatenate([w, wf, [off]])


def features(D, therm):
    return np.hstack([D, therm, np.ones((D.shape[0], 1))])


def calibrate(adc: SubADC, ntrain=8192, ftrain=None, amp=None):
    """One-time foreground LS calibration (as in the reference designs)."""
    p = adc.p
    ftrain = ftrain or coherent_f(p.fs, ntrain, 0.05)
    amp = amp or 0.98 * p.a
    U0, vin = adc.tha(amp, ftrain, ntrain)
    D, th, _ = adc.convert(U0)
    X = features(D, th)
    w, *_ = np.linalg.lstsq(X, vin, rcond=None)
    return w


def coherent_f(fs, n, frac):
    m = int(round(frac * n))
    if m % 2 == 0:
        m += 1
    while np.gcd(m, n) != 1:
        m += 2
    return m * fs / n


def quantize7(v, a, bits=7):
    lsb = 2 * a / 2 ** bits
    c = np.clip(np.floor(v / lsb + 2 ** (bits - 1)), 0, 2 ** bits - 1)
    return (c - 2 ** (bits - 1) + 0.5) * lsb, c.astype(int)


def spectrum_metrics(x, fs, nharm=7):
    n = x.size
    X = np.fft.rfft(x - x.mean())
    P = np.abs(X) ** 2
    P[0] = 0
    k = int(np.argmax(P))
    ps = P[k]
    pn = P.sum() - ps
    sndr = 10 * np.log10(ps / pn)
    spurs = P.copy()
    spurs[k] = 0
    sfdr = 10 * np.log10(ps / spurs.max())
    harm = []
    for h in range(2, nharm + 1):
        b = (h * k) % n
        if b > n // 2:
            b = n - b
        harm.append(P[b])
    thd = 10 * np.log10(sum(harm) / ps)
    return dict(sndr=sndr, sfdr=sfdr, thd=thd, enob=(sndr - 1.76) / 6.02, bin=k,
                psd=10 * np.log10(P / ps + 1e-30))


def run(adc, w, fin, n=4096, amp=None, out7=True):
    p = adc.p
    amp = amp or 0.98 * p.a
    f = coherent_f(p.fs, n, fin / p.fs)
    U0, vin = adc.tha(amp, f, n, phase=0.3)
    D, th, _ = adc.convert(U0)
    v = features(D, th) @ w
    if out7:
        v, _ = quantize7(v, p.a)
    m = spectrum_metrics(v, p.fs)
    m['f'] = f
    m['v'] = v
    return m
