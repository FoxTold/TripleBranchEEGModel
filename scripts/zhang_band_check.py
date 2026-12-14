"""Check what Zhang noise substitution actually swaps on BCI IV 2a.

For every subject (session T, 4 s window from cue) it reports:
  * share of trial power that the Zhang high-pass "noise" S_n carries, for
      - original setting : raw broadband data, 8th-order Butterworth HP @ 100 Hz
      - our old setting  : 4-40 Hz band-passed data, 8th-order HP @ 30 Hz
  * effective magnitude response of the zero-phase (sosfiltfilt) high-pass at a
    few frequencies -> how much of mu / beta is (partially) swapped
  * class information in the swapped band: mean Fisher score of log band power
    (C3, Cz, C4) for 8-13, 13-30, 25-30, 30-40, 100-125 Hz.

Usage:  python scripts/zhang_band_check.py [--subjects 1 2 ...]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt, sosfreqz, welch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from eegpipe import gdf  # noqa: E402
from eegpipe.preprocessing import bandpass  # noqa: E402

FS = gdf.FS
BANDS = {"mu 8-13": (8, 13), "beta 13-30": (13, 30), "hi-beta 25-30": (25, 30),
         "30-40": (30, 40), "40-100": (40, 100), "100-125": (100, 125)}


def hp(X, cutoff, order=8):
    sos = butter(order, cutoff, btype="high", fs=FS, output="sos")
    return sosfiltfilt(sos, X, axis=-1)


def fisher(feat, y):
    """Multi-class Fisher score per feature, averaged over features."""
    mu = feat.mean(0)
    num = sum((y == c).sum() * (feat[y == c].mean(0) - mu) ** 2 for c in np.unique(y))
    den = sum(((feat[y == c] - feat[y == c].mean(0)) ** 2).sum(0) for c in np.unique(y))
    return float(np.mean(num / (den + 1e-30)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--subjects", type=int, nargs="+", default=list(range(1, 10)))
    p.add_argument("--out", default="experiments/zhang_check/band_check.json")
    a = p.parse_args()

    # filter responses (zero-phase => |H|^2)
    resp = {}
    for cut in (100.0, 30.0):
        sos = butter(8, cut, btype="high", fs=FS, output="sos")
        f = np.array([8, 13, 20, 25, 28, 30, 35, 40, 90, 100, 110, 120])
        _, h = sosfreqz(sos, worN=f, fs=FS)
        resp[f"HP{cut:g}"] = {int(fi): round(float(abs(hi) ** 2), 4) for fi, hi in zip(f, h)}
    print("Zero-phase gain |H|^2 of the swapped 'noise' (1 = fully swapped):")
    for k, v in resp.items():
        print(f"  {k}: {v}")

    rows = []
    psd_sum = None
    for sid in a.subjects:
        X, y, art, ch, _ = gdf.read_session(str(ROOT / "BCICompetitionIVGDF"), sid, "T",
                                            labels_dir=str(ROOT / "BCICompetitionIVGDF/labels"))
        X = X.astype(np.float64)
        X = X - X.mean(-1, keepdims=True)
        tot_raw = (X ** 2).sum()
        n100 = hp(X, 100.0)
        Xbp = bandpass(X, 4.0, 40.0, FS).astype(np.float64)
        n30 = hp(Xbp, 30.0)
        n100_bp = hp(Xbp, 100.0)
        f, P = welch(X, fs=FS, nperseg=250, axis=-1)          # (n, C, F)
        psd = P.mean((0, 1))
        psd_sum = psd if psd_sum is None else psd_sum + psd

        idx = [ch.index(c) for c in ("C3", "Cz", "C4") if c in ch] or [7, 9, 11]
        fs_ = {}
        for name, (lo, hi_) in BANDS.items():
            m = (f >= lo) & (f <= hi_)
            bp_ = np.log(P[:, idx][:, :, m].mean(-1) + 1e-30)
            fs_[name] = round(fisher(bp_, y), 4)
        r = {"subject": sid,
             "raw_power_share_above100_%": round(100 * (n100 ** 2).sum() / tot_raw, 4),
             "bp4-40_power_share_HP30_%": round(100 * (n30 ** 2).sum() / (Xbp ** 2).sum(), 3),
             "bp4-40_power_share_HP100_%": round(100 * (n100_bp ** 2).sum() / (Xbp ** 2).sum(), 6),
             "noise_rms_HP100_uV": round(1e6 * float(np.sqrt((n100 ** 2).mean())), 3),
             "fisher_logbp_C3CzC4": fs_}
        rows.append(r)
        print(json.dumps(r))

    psd = psd_sum / len(a.subjects)
    spectrum = {int(fi): float(pi) for fi, pi in zip(f, psd)}
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"filter_gain": resp, "subjects": rows,
                               "mean_psd_V2_per_Hz": spectrum}, indent=1))
    print("mean PSD (V^2/Hz) at:", {k: f"{spectrum[k]:.2e}" for k in
                                    (10, 20, 30, 40, 50, 60, 80, 95, 100, 105, 110, 120, 125)})
    print("->", out)


if __name__ == "__main__":
    main()
