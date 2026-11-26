# -*- coding: utf-8 -*-
"""
Post-processing of Spectre PSF-ASCII transient results for the 6GS/s 7b SUB-ADC.

Usage:
  python analyze.py info <psf>
  python analyze.py ramp <psf> [--n0 100] [--out prefix]      # static + LS calibration
  python analyze.py sine <psf> --bin 197 [--nfft 1024] [--warmup 40] [--calib calib.json] [--out prefix]
  python analyze.py measure <psf>                             # estimate G and F from ramp LS weights
"""
import os
import sys
import json
import math
import argparse
import numpy as np

FS = 6.0e9
T = 1.0 / FS
XFS = 0.4
NBITS = 7
N = 10

# ----------------------------------------------------------------------
def read_psf(path):
    lines = open(path, "r", errors="replace").read().splitlines()
    i = next(k for k, l in enumerate(lines) if l.strip() == "TRACE")
    names = []
    j = i + 1
    while lines[j].strip() != "VALUE":
        s = lines[j].strip()
        if s.startswith('"'):
            names.append(s.split('"')[1])
        j += 1
    j += 1
    vals = []
    while j < len(lines):
        s = lines[j].strip()
        if s.startswith("END"):
            break
        parts = s.split()
        if len(parts) == 2 and parts[0].startswith('"'):
            try:
                vals.append(float(parts[1]))
            except ValueError:
                pass
        j += 1
    arr = np.array(vals)
    n = len(names) + 1
    arr = arr[: (len(arr) // n) * n].reshape(-1, n)
    data = {"time": arr[:, 0]}
    for k, nm in enumerate(names):
        data[nm] = arr[:, k + 1]
    return data


def fire_time(n, k):
    """Comparator-k firing instant for input sample n (fires at hold-phase start)."""
    if k % 2 == 0:
        return n * T + (k // 2) * T + 83.333e-12   # ph2 rising
    else:
        return n * T + ((k + 1) // 2) * T          # ph1 rising


def sample_instant(n):
    """stage-0 sampling edge (ph1 falling) of sample n."""
    return n * T + 78.333e-12


def extract_decisions(data, n0, n1, n_stage=N, read_delay=70e-12):
    """Return (ns, D[n_stage x len]) reading each comparator read_delay after firing."""
    ns = np.arange(n0, n1)
    D = np.zeros((n_stage, len(ns)))
    for k in range(n_stage):
        node = f"dout{k}"
        tt = np.array([fire_time(int(n), k) + read_delay for n in ns])
        v = np.interp(tt, data["time"], data[node])
        D[k, :] = np.where(v > 0.5, 1.0, -1.0)
    return ns, D


def reconstruct(D, w):
    return w @ D


def ls_weights(D, x_ref):
    A = D.T
    w, *_ = np.linalg.lstsq(A, x_ref, rcond=None)
    return w


# ----------------------------------------------------------------------
def fft_metrics(u, binidx, nfft):
    U = np.fft.rfft(u)
    mag = np.abs(U) / (nfft / 2)
    sig = mag[binidx] ** 2
    noise = mag.copy()
    noise[0:3] = 0
    noise[max(1, binidx - 2):binidx + 3] = 0
    nd = float(np.sum(noise ** 2))
    sndr = 10 * math.log10(sig / nd) if nd > 0 else 99.0
    spur = float(np.max(noise[1:]))
    sfdr = 10 * math.log10(sig / spur ** 2) if spur > 0 else 99.0
    return sndr, sfdr, (sndr - 1.76) / 6.02, mag


def cmd_info(args):
    d = read_psf(args.psf)
    print("t:", d["time"][0], "..", d["time"][-1], "pts:", len(d["time"]))
    print("signals:", [k for k in d if k != "time"])


def cmd_ramp(args):
    d = read_psf(args.psf)
    t_end = d["time"][-1]
    xmax = args.xmax
    n1 = int((t_end - 2 * T) / T)
    ns, D = extract_decisions(d, args.n0, n1)
    ts = np.array([sample_instant(int(n)) for n in ns])
    x_ref = -xmax + 2 * xmax * ts / t_end
    w = ls_weights(D, x_ref)
    u = reconstruct(D, w)
    err = u - x_ref
    # static metrics at 7b
    code = np.floor((u + XFS) / (2 * XFS) * 2 ** NBITS)
    code = np.clip(code, 0, 2 ** NBITS - 1).astype(int)
    # DNL/INL from code density (ramp)
    hist = np.bincount(code, minlength=2 ** NBITS)
    valid = hist[2:-2]
    dnl = valid / np.mean(valid) - 1.0
    inl = np.cumsum(dnl) - np.mean(np.cumsum(dnl))
    out = dict(
        weights=w.tolist(),
        err_rms_mV=float(1e3 * np.std(err)),
        err_max_mV=float(1e3 * np.max(np.abs(err))),
        err_rms_lsb=float(np.std(err) / (2 * XFS / 2 ** NBITS)),
        dnl_max=float(np.max(np.abs(dnl))),
        inl_max=float(np.max(np.abs(inl))),
        npts=len(ns),
    )
    # estimate G and F from weights: w_k ~ F/G^(k+1)
    g_est = float(np.mean([w[k] / w[k + 1] for k in range(len(w) - 1)]))
    f_est = float(w[0] * g_est)
    out["G_est"] = g_est
    out["F_est"] = f_est
    if args.out:
        with open(args.out + ".json", "w") as f:
            json.dump(out, f, indent=1)
        np.save(args.out + "_err.npy", np.vstack([x_ref, err]))
    print(json.dumps(out, indent=1))


def cmd_measure(args):
    cmd_ramp(args)


def cmd_sine(args):
    d = read_psf(args.psf)
    nfft = args.nfft
    binidx = args.bin
    w = np.array(json.load(open(args.calib))["weights"]) if args.calib else None
    n0 = args.warmup
    ns, D = extract_decisions(d, n0, n0 + nfft)
    if w is None:
        # self-calibrate on the sine itself (LS against ideal sine)
        n = np.arange(nfft)
        x_ref = 0.98 * XFS * np.sin(2 * np.pi * binidx * n / nfft)
        w = ls_weights(D, x_ref)
    u = reconstruct(D, w)
    sndr, sfdr, enob, mag = fft_metrics(u, binidx, nfft)
    freqs = np.fft.rfftfreq(nfft, 1 / FS)
    out = dict(sndr=sndr, sfdr=sfdr, enob=enob, bin=binidx, nfft=nfft,
               fin=binidx * FS / nfft)
    if args.out:
        with open(args.out + ".json", "w") as f:
            json.dump(out, f, indent=1)
        np.save(args.out + "_spec.npy", np.vstack([freqs, 20 * np.log10(mag + 1e-12)]))
    print(json.dumps(out, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("info"); p.add_argument("psf")
    p = sub.add_parser("ramp"); p.add_argument("psf")
    p.add_argument("--n0", type=int, default=100); p.add_argument("--xmax", type=float, default=0.395)
    p.add_argument("--out", default=None)
    p = sub.add_parser("measure"); p.add_argument("psf")
    p.add_argument("--n0", type=int, default=100); p.add_argument("--xmax", type=float, default=0.395)
    p.add_argument("--out", default=None)
    p = sub.add_parser("sine"); p.add_argument("psf")
    p.add_argument("--bin", type=int, required=True); p.add_argument("--nfft", type=int, default=1024)
    p.add_argument("--warmup", type=int, default=40); p.add_argument("--calib", default=None)
    p.add_argument("--out", default=None)
    args = ap.parse_args()
    dict(info=cmd_info, ramp=cmd_ramp, measure=cmd_measure, sine=cmd_sine)[args.cmd](args)


if __name__ == "__main__":
    main()
