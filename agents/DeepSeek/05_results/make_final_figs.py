# -*- coding: utf-8 -*-
"""Final figures for the design report from v5 Spectre results."""
import os
import sys
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "04_sim"))
import analyze as A

RES = os.path.join(ROOT, "05_results")
FIG = os.path.join(RES, "figs")
RAW = os.path.join(RES, "raw")
FS = 6.0e9
N = 10
plt.rcParams.update({"font.size": 9.5})


def load_calib():
    for fn in ["calib_v5fine.json", "calib_v4fine.json"]:
        p = os.path.join(RES, fn)
        if os.path.exists(p):
            return json.load(open(p))
    raise SystemExit("no calibration")


def spectrum(psf, fin, tag, w, G):
    d = A.read_psf(psf)
    ns, D = A.extract_decisions(d, N=N, n0=32, n1=32 + 1024)
    u = A.reconstruct(D, np.array(w))
    m = A.fft_metrics(u, fin)
    mag = m["mag"]
    f = np.arange(len(mag)) / len(mag) * (FS / 2) / 1e9
    p = 10 * np.log10(mag / mag.max() + 1e-30)
    fig, ax = plt.subplots(figsize=(7.6, 3.1), dpi=170)
    ax.plot(f, p, lw=0.7, color="#2b6cb0")
    ax.set_xlabel("Frequency (GHz)"); ax.set_ylabel("dBFS")
    ax.set_xlim(0, 3.0); ax.set_ylim(-108, 3)
    ax.grid(alpha=.3)
    ax.set_title(f"fs = 6 GS/s,  fin = {fin/1e9:.3f} GHz,  7b output  |  "
                 f"SNDR = {m['sndr_db']:.1f} dB,  SFDR = {m['sfdr_db']:.1f} dB,  ENOB = {m['enob']:.2f}",
                 fontsize=9)
    fig.tight_layout()
    out = os.path.join(FIG, f"spectrum_{tag}.png")
    fig.savefig(out); plt.close(fig)
    print("spectrum", out, m["sndr_db"], m["enob"])
    return dict(sndr=m["sndr_db"], sfdr=m["sfdr_db"], enob=m["enob"], fin=fin)


def ramp_metrics(psf, tag):
    d = A.read_psf(psf)
    ns, D = A.extract_decisions(d, N=N, n0=60)
    ts = np.array([A.sample_instant(n) for n in ns])
    x = A.interp_node(d, "vinp", ts) - A.interp_node(d, "vinn", ts)
    w, info = A.fit_weights(D, x)
    G = float(np.exp(np.mean(np.log(np.abs(w[:-1]) / np.abs(w[1:])))))
    u = A.reconstruct(D, w)
    err = u - x
    lsb = 0.8 / 128
    code = np.clip(np.round((u / 0.8 + 0.5) * 128), 0, 127).astype(int)
    resid = {}
    for c, e in zip(code, err):
        resid.setdefault(c, []).append(e)
    codes = sorted(resid.keys())
    mean_err = np.array([np.mean(resid[c]) for c in codes])
    # INL after best-fit line through code centres
    xfit = np.array([np.mean(x[code == c]) for c in codes])
    p = np.polyfit(xfit, mean_err, 1)
    inl = mean_err - np.polyval(p, xfit)
    # DNL from code width
    widths = []
    for c in codes:
        xs = x[code == c]
        if len(xs) > 0:
            widths.append((xs.max() - xs.min()) / lsb)
    dnl = np.array(widths) - 1.0
    out = dict(tag=tag, G=G, rms_err_mv=float(np.std(err) * 1e3),
               max_err_mv=float(np.max(np.abs(err)) * 1e3),
               dnl_max_lsb=float(np.max(np.abs(dnl))) if len(dnl) else 0.0,
               inl_max_lsb=float(np.max(np.abs(inl)) / lsb), n_codes=len(codes),
               w_fit=w.tolist())
    json.dump(out, open(os.path.join(RES, f"calib_{tag}.json"), "w"), indent=2)
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.0), dpi=170)
    axs[0].plot(x * 1e3, u * 1e3, ".", ms=1.2, color="#2b6cb0")
    axs[0].set_xlabel("input (mV)"); axs[0].set_ylabel("reconstructed (mV)")
    axs[0].set_title(f"static transfer (G = {G:.3f})"); axs[0].grid(alpha=.3)
    axs[1].plot(x * 1e3, err * 1e3, ".", ms=1.2, color="#c53030")
    axs[1].set_xlabel("input (mV)"); axs[1].set_ylabel("error (mV)")
    axs[1].set_title(f"rms = {out['rms_err_mv']:.2f} mV ({out['rms_err_mv']/lsb:.2f} LSB7)")
    axs[1].grid(alpha=.3)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, f"ramp_{tag}.png")); plt.close(fig)
    print("ramp", out)
    return out


def version_chart():
    vers = ["v1\nbaseline", "v2\nref retune", "v3\nfast SF", "v5\nSF enable timing"]
    sndr = [28.9, 29.5, 31.4, 44.37]
    enob = [4.50, 4.61, 4.93, 7.08]
    fig, ax = plt.subplots(figsize=(6.4, 3.2), dpi=170)
    bars = ax.bar(vers, sndr, color=["#a0aec0", "#90cdf4", "#63b3ed", "#2b6cb0"])
    for b, v, e in zip(bars, sndr, enob):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f} dB\nENOB {e:.2f}",
                ha="center", fontsize=8)
    ax.axhline(43.9, color="#c53030", ls="--", lw=1)
    ax.text(0.02, 44.4, "7-bit ideal SNDR 43.9 dB", color="#c53030", fontsize=8)
    ax.set_ylabel("SNDR (dB)"); ax.set_ylim(0, 52)
    ax.set_title("Design iterations: SNDR @ 6 GS/s, fin = 1.15 GHz")
    ax.grid(axis="y", alpha=.3)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "iterations.png")); plt.close(fig)
    print("iterations.png")


def main():
    cal = load_calib()
    w, G = cal["w_fit"], cal.get("G_fit", cal.get("G"))
    summary = {"ramp": None, "sine": {}}
    for tag, psf in [("v5fine", "rampfine5"), ("v4fine", "rampfine4")]:
        p = os.path.join(RAW, psf + ".psf")
        if os.path.exists(p):
            summary["ramp"] = ramp_metrics(p, tag)
            cal = json.load(open(os.path.join(RES, f"calib_{tag}.json")))
            w, G = cal["w_fit"], cal["G"]
            break
    for tag, psf, fin in [("1p15G", "sine197i", 197 / 1024 * FS),
                          ("2p99G", "sine511j", 511 / 1024 * FS)]:
        p = os.path.join(RAW, psf + ".psf")
        if os.path.exists(p):
            summary["sine"][tag] = spectrum(p, fin, tag, w, G)
    json.dump(summary, open(os.path.join(RES, "final_sim_summary.json"), "w"), indent=2)
    version_chart()
    # markdown summary
    lines = ["# 最终 Spectre 仿真结果 (v5, 6 GS/s, ideal-device RNL)\n"]
    if summary["ramp"]:
        r = summary["ramp"]
        lines.append(f"- 静态转移/前台标定: G = {r['G']:.4f}, 重构误差 rms = {r['rms_err_mv']:.2f} mV, "
                     f"max = {r['max_err_mv']:.2f} mV, DNL_max = {r['dnl_max_lsb']:.2f} LSB, "
                     f"INL_max = {r['inl_max_lsb']:.2f} LSB")
    for tag, s in summary["sine"].items():
        lines.append(f"- fin = {s['fin']/1e9:.3f} GHz: SNDR = {s['sndr']:.2f} dB, SFDR = {s['sfdr']:.1f} dB, "
                     f"ENOB = {s['enob']:.2f} bit")
    open(os.path.join(RES, "final_sim_summary.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
