"""Yang et al. 2022 CC BY 4.0. First-harmonic instrument signals, not pressures."""
from pathlib import Path
import csv
import hashlib
import re
import numpy as np
from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parent
HZ = 100
CHANNELS = (6, 8, 3, 7)
DEPTH = (0, 6, 9, 15)


def read(path):
    wb = load_workbook(path, read_only=True, data_only=True)
    ws = wb.worksheets[0]
    # Some source XML files report A1:A1 despite containing thousands of rows.
    ws.reset_dimensions()
    rows = iter(ws.values)
    header = next(rows)
    y = np.array(list(rows), float)
    wb.close()
    assert all(header[ch-1].endswith(f"-{ch:02}[mV]") for ch in CHANNELS), header
    y = y[:,np.array(CHANNELS)-1]
    assert np.isfinite(y).all(), path
    return y


def harmonic(y, period):
    # Prespecify the middle ten periods so selection does not depend on depth.
    n = round(10*period*HZ)
    i = (len(y)-n)//2
    assert i >= 0
    t = np.arange(n)/HZ
    phi = 2*np.pi*t/period
    X = np.column_stack((np.ones(n), t-t.mean(), np.cos(phi), np.sin(phi)))
    segment = y[i:i+n]
    b = np.linalg.lstsq(X, segment, rcond=None)[0]
    den = np.sum((segment-segment.mean(axis=0))**2, axis=0)
    r2 = 1-np.sum((segment-X@b)**2, axis=0)/den
    return i, n, b[2]-1j*b[3], r2


def main():
    with (ROOT / "yang_files.csv").open(encoding="utf-8") as stream:
        manifest = list(csv.DictReader(stream))
    signals = {}
    for record in manifest:
        name = record["filename"]
        path = ROOT / "yang_2022" / name
        assert hashlib.sha256(path.read_bytes()).hexdigest() == record["sha256"]
        T, U = map(float, re.fullmatch(r"([0-9.]+)s0\.6m0\.1m([-0-9.]+)\.xlsx", name).groups())
        y = read(path)
        signals[T,U] = (name, len(y), *harmonic(y,T))
    assert len(signals) == len(manifest)
    rows = []
    for (T,U), (name,size,start,count,V,r2) in sorted(signals.items()):
        V0 = signals[T,0][4]
        for j in range(4):
            ratio = (V[j]/V[0])/(V0[j]/V0[0])
            rows.append((name, T, U, size, start, count, CHANNELS[j], DEPTH[j],
                         abs(V[j]), r2[j], abs(ratio), np.angle(ratio,deg=True)))
    with (ROOT / "yang_signals.csv").open("w",encoding="utf-8", newline="") as out:
        w = csv.writer(out)
        w.writerow(("filename","nominal_T_s","nominal_U_m_s","total_samples",
                    "first_sample_zero_based","window_samples","channel","depth_cm",
                    "amplitude_mV","fit_R2","relative_transfer_abs","relative_transfer_deg"))
        w.writerows(rows)
    r2 = np.array([r[9] for r in rows])
    print(len(signals), "records,", len(rows), "signals. Fit R2 min, median:", r2.min(),np.median(r2))


if __name__ == "__main__":
    main()
