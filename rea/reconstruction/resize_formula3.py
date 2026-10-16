"""Where does cv2's rounding threshold sit? Bin the ideal bilinear value's fractional part against whether cv2 rounded up or down."""
import sys
import numpy as np, cv2
img = cv2.cvtColor(cv2.imread(sys.argv[1]), cv2.COLOR_BGR2RGB); H, W = img.shape[:2]; DW, DH = 1200, 800
ref = cv2.resize(img, (DW, DH), interpolation=cv2.INTER_LINEAR).astype(np.int64)
def c(d, s):
    i = np.arange(d, dtype=np.float64); x = (i + .5) * (s / d) - .5; x0 = np.floor(x).astype(np.int64); f = x - x0
    n = x0 < 0; x0[n] = 0; f[n] = 0; h = x0 >= s - 1; x0[h] = s - 1; f[h] = 0; return x0, np.minimum(x0 + 1, s - 1), f
x0, x1, fx = c(DW, W); y0, y1, fy = c(DH, H); s = img.astype(np.float64)
h = s[:, x0, :] * (1 - fx)[None, :, None] + s[:, x1, :] * fx[None, :, None]
v = h[y0] * (1 - fy)[:, None, None] + h[y1] * fy[:, None, None]
fl = np.floor(v).astype(np.int64); frac = v - fl; up = (ref - fl)   # 0 -> rounded down, 1 -> up (can also be -1 or 2 if systematic)
print("ref-floor(v) values:", {int(k): int((up == k).sum()) for k in np.unique(up)})
bins = np.linspace(0, 1, 21)
for a, b in zip(bins[:-1], bins[1:]):
    m = (frac >= a) & (frac < b); print(f"frac[{a:.2f},{b:.2f}) n={m.sum():8d} roundedUp={np.mean(up[m] >= 1):.4f}")
