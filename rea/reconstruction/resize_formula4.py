"""Brute-force a two-stage integer pipeline (intermediate precision p bits, weight bits wb, floor/round, pass order) against cv2.resize."""
import sys, itertools
import numpy as np, cv2
img = cv2.cvtColor(cv2.imread(sys.argv[1]), cv2.COLOR_BGR2RGB); H, W = img.shape[:2]; DW, DH = 1200, 800
ref = cv2.resize(img, (DW, DH), interpolation=cv2.INTER_LINEAR).astype(np.int64)
def c(d, s, wb):
    i = np.arange(d, dtype=np.float64); x = (i + .5) * (s / d) - .5; x0 = np.floor(x).astype(np.int64); f = x - x0
    n = x0 < 0; x0[n] = 0; f[n] = 0; h = x0 >= s - 1; x0[h] = s - 1; f[h] = 0
    wf = np.rint(f * (1 << wb)).astype(np.int64); return x0, np.minimum(x0 + 1, s - 1), (1 << wb) - wf, wf
src = img.astype(np.int64); out = []
for wb, p, hmode, order in itertools.product([6, 7, 8, 11, 14, 15], [0, 1, 2, 3, 4, 5, 6, 8], ["floor", "round"], ["hv", "vh"]):
    xa = c(DW, W, wb); ya = c(DH, H, wb)
    def hpass(a, axis_idx, w):
        i0, i1, w0, w1 = w
        t = np.take(a, i0, axis=axis_idx); u = np.take(a, i1, axis=axis_idx)
        shp = [1, 1, 1]; shp[axis_idx] = -1
        return t * w0.reshape(shp) + u * w1.reshape(shp)
    first, second = (xa, ya) if order == "hv" else (ya, xa); ax1, ax2 = (1, 0) if order == "hv" else (0, 1)
    h = hpass(src, ax1, first); sh = wb - p
    h = (h >> sh) if hmode == "floor" else ((h + (1 << (sh - 1))) >> sh) if sh > 0 else (h << -sh)
    v = hpass(h, ax2, second); tot = wb + p
    r = np.clip((v + (1 << (tot - 1))) >> tot, 0, 255); d = np.abs(r - ref)
    out.append(((d > 0).mean(), int(d.max()), wb, p, hmode, order))
out.sort()
for r in out[:8]: print(f"frac!=0={r[0]:.6f} maxdiff={r[1]} weightBits={r[2]} interBits={r[3]} interRound={r[4]} order={r[5]}")
