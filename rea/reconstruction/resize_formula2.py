"""Search for arithmetic reproducing cv2.resize (IPP build) exactly: float weights, rounding, pass order, coordinate precision, weight quantization."""
import sys, itertools
import numpy as np, cv2
img = cv2.cvtColor(cv2.imread(sys.argv[1]), cv2.COLOR_BGR2RGB); H, W = img.shape[:2]; DW, DH = 1200, 800
ref = cv2.resize(img, (DW, DH), interpolation=cv2.INTER_LINEAR).astype(np.int32)
def coords(d, s, dt, qbits):
    i = np.arange(d, dtype=dt); x = (i + dt(0.5)) * dt(s / d) - dt(0.5); x0 = np.floor(x).astype(np.int64); f = (x - x0).astype(dt)
    neg = x0 < 0; x0[neg] = 0; f[neg] = 0; hi = x0 >= s - 1; x0[hi] = s - 1; f[hi] = 0
    if qbits: f = (np.rint(f * dt(1 << qbits)) / dt(1 << qbits)).astype(dt)
    return x0, np.minimum(x0 + 1, s - 1), f
def rnd(v, mode): return np.floor(v + 0.5) if mode == "half_up" else (np.rint(v) if mode == "even" else np.floor(v))
res = []
for dt, qbits, order, mode in itertools.product([np.float32, np.float64], [0, 8, 11, 14, 15, 16], ["hv", "vh"], ["half_up", "even", "floor"]):
    x0, x1, fx = coords(DW, W, dt, qbits); y0, y1, fy = coords(DH, H, dt, qbits); s = img.astype(dt)
    if order == "hv":
        h = s[:, x0, :] * (dt(1) - fx)[None, :, None] + s[:, x1, :] * fx[None, :, None]
        v = h[y0] * (dt(1) - fy)[:, None, None] + h[y1] * fy[:, None, None]
    else:
        h = s[y0] * (dt(1) - fy)[:, None, None] + s[y1] * fy[:, None, None]
        v = h[:, x0, :] * (dt(1) - fx)[None, :, None] + h[:, x1, :] * fx[None, :, None]
    r = np.clip(rnd(v, mode), 0, 255).astype(np.int32); d = np.abs(r - ref)
    res.append(((d > 0).mean(), d.max(), dt.__name__, qbits, order, mode))
res.sort()
for r in res[:8]: print(f"frac!=0={r[0]:.6f} maxdiff={r[1]} dtype={r[2]} weightBits={r[3]} order={r[4]} round={r[5]}")
