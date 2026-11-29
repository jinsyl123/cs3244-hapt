"""Our implementation of the documented HAPT 561-feature recipe (features_info.txt), for any window length.

Not the authors' code (none is published). Conventions that the documentation leaves open are module-level
options, chosen by validating against the official 2.56 s values (validate_561.py) on train subjects only.

Column order follows features.txt exactly:
  1-200    time, 3-axis: tBodyAcc, tGravityAcc, tBodyAccJerk, tBodyGyro, tBodyGyroJerk
           x 40 = mean, std, mad, max, min (3 each), sma (1), energy, iqr, entropy (3 each), arCoeff (4 x 3), correlation (3)
  201-265  time, magnitude: tBodyAccMag, tGravityAccMag, tBodyAccJerkMag, tBodyGyroMag, tBodyGyroJerkMag
           x 13 = mean, std, mad, max, min, sma, energy, iqr, entropy, arCoeff (4)
  266-502  frequency, 3-axis: fBodyAcc, fBodyAccJerk, fBodyGyro
           x 79 = mean, std, mad, max, min (3), sma (1), energy, iqr, entropy, maxInds, meanFreq (3 each),
                  skewness/kurtosis interleaved per axis (6), bandsEnergy (14 bands x 3 axes = 42)
  503-554  frequency, magnitude: fBodyAccMag, fBodyAccJerkMag, fBodyGyroMag, fBodyGyroJerkMag x 13
           = mean, std, mad, max, min, sma, energy, iqr, entropy, maxInds, meanFreq, skewness, kurtosis
  555-561  angles: (tBodyAccMean, gravityMean), (tBodyAccJerkMean, g), (tBodyGyroMean, g), (tBodyGyroJerkMean, g),
           (X, g), (Y, g), (Z, g)

Frequency positions are defined in Hz: bin k of an N-sample FFT sits at k * 50 / N Hz; band edges are the 2.56 s
layout's bin edges converted to Hz (bin width 50/128 Hz). Band energies and max/mean frequency are comparable across
N; statistics over the spectrum (mean, energy, entropy, ...) change scale with N, so use one window length per model.
"""
import numpy as np
from scipy.signal import butter, filtfilt, lfilter, medfilt
from scipy.stats import kurtosis as _kurt, skew as _skew

FS = 50
CFG = dict(filter='causal',      # 'causal' (lfilter) or 'zero' (filtfilt)
           gyro_hp=0.10,         # tBodyGyro = gyro minus its low-pass at this cutoff (Hz); fitted on train, 0 = off
           gyro_hp_order=2,      # Butterworth order of that low-pass (independent review: 2nd order, 0.10 Hz fits best)
           mad='mean',           # 'mean': mean absolute deviation (MATLAB mad() default, matches); 'median'
           fft_dc=False,         # False: spectrum bins 1..N/2 (DC dropped), as the official values match
           grav_mag_copy=True,   # official tGravityAccMag columns are exact copies of tBodyAccMag (dataset bug)
           jerk='diff',          # 'diff': (x[t] - x[t-1]) * FS, first sample repeated; 'gradient': np.gradient * FS
           ddof=0,               # std
           entropy='logenergy',  # see _entropy
           hist_bins=10,
           fft='abs',            # 'abs' |FFT| or 'power' |FFT|^2
           skew_kurt='spectrum', # computed over the magnitude spectrum values
           fisher=True)          # excess kurtosis
# 14 bands of the 2.56 s layout, in FFT bins 1..64 (1-based, inclusive)
BANDS_BINS = [(1, 8), (9, 16), (17, 24), (25, 32), (33, 40), (41, 48), (49, 56), (57, 64),
              (1, 16), (17, 32), (33, 48), (49, 64), (1, 24), (25, 48)]

_B20 = butter(3, 20, fs=FS)
_B03 = butter(3, 0.3, fs=FS)


def _filt(b, x):
    return (lfilter if CFG['filter'] == 'causal' else filtfilt)(*b, x, axis=0)


def _jerk(x):
    if CFG['jerk'] == 'gradient':
        return np.gradient(x, axis=0) * FS
    d = np.diff(x, axis=0) * FS
    return np.vstack([d[:1], d])


def signals(acc, gyro):
    """Whole-recording time signals, dict name -> (T, 3) or (T,)."""
    acc = _filt(_B20, medfilt(acc, (3, 1)))
    gyr = _filt(_B20, medfilt(gyro, (3, 1)))
    if CFG['gyro_hp']:
        gyr = gyr - _filt(butter(CFG['gyro_hp_order'], CFG['gyro_hp'], fs=FS), gyr)
    grav = _filt(_B03, acc)
    body = acc - grav
    s = {'tBodyAcc': body, 'tGravityAcc': grav, 'tBodyAccJerk': _jerk(body),
         'tBodyGyro': gyr, 'tBodyGyroJerk': _jerk(gyr)}
    for k in ['tBodyAcc', 'tGravityAcc', 'tBodyAccJerk', 'tBodyGyro', 'tBodyGyroJerk']:
        s[k + 'Mag'] = np.linalg.norm(s[k], axis=1)
    return s


# ---------------- statistics over windows: x is (n, N) ----------------
def _mad(x):
    if CFG['mad'] == 'mean':
        return np.abs(x - x.mean(1, keepdims=True)).mean(1)
    return np.median(np.abs(x - np.median(x, 1, keepdims=True)), 1)


def _iqr(x):
    q75, q25 = np.percentile(x, [75, 25], axis=1)
    return q75 - q25


def _entropy(x):
    """'logenergy': mean of log(x^2) (MATLAB wentropy 'log energy', per sample); matches the official values best.
    'hist': Shannon entropy of a histogram. 'norm': entropy of p = |x| / sum|x|."""
    if CFG['entropy'] == 'logenergy':
        return np.log(np.maximum(x ** 2, 1e-300)).mean(1)
    if CFG['entropy'] == 'norm':
        p = np.abs(x) / np.maximum(np.abs(x).sum(1, keepdims=True), 1e-12)
        return -(p * np.log(np.where(p > 0, p, 1))).sum(1)
    out = np.empty(len(x))
    for i, row in enumerate(x):
        h, _ = np.histogram(row, bins=CFG['hist_bins'])
        p = h[h > 0] / len(row)
        out[i] = -(p * np.log(p)).sum()
    return out


def burg(x, p=4):
    """Burg AR(p) coefficients a_1..a_p of x[t] + a_1 x[t-1] + ... + a_p x[t-p] = e[t], batch over rows. (n, p)."""
    x = np.asarray(x, float)
    n, N = x.shape
    a = np.zeros((n, p + 1))
    a[:, 0] = 1
    f, b = x.copy(), x.copy()
    for m in range(1, p + 1):
        ef, eb = f[:, m:].copy(), b[:, m - 1:N - 1].copy()
        den = (ef ** 2 + eb ** 2).sum(1)
        k = -2 * (ef * eb).sum(1) / np.where(den == 0, 1, den)
        a_prev = a.copy()
        for i in range(1, m + 1):
            a[:, i] = a_prev[:, i] + k * a_prev[:, m - i]
        f[:, m:] = ef + k[:, None] * eb
        b[:, m:] = eb + k[:, None] * ef
    return a[:, 1:]


def _corr(u, v):
    u = u - u.mean(1, keepdims=True)
    v = v - v.mean(1, keepdims=True)
    den = np.sqrt((u ** 2).sum(1) * (v ** 2).sum(1))
    return (u * v).sum(1) / np.where(den == 0, 1, den)


def _basic9(x):
    """mean, std, mad, max, min, energy, iqr, entropy for (n, N); sma handled by caller. Returns dict."""
    return {'mean': x.mean(1), 'std': x.std(1, ddof=CFG['ddof']), 'mad': _mad(x), 'max': x.max(1), 'min': x.min(1),
            'energy': (x ** 2).mean(1), 'iqr': _iqr(x), 'entropy': _entropy(x)}


def _spectrum(x):
    """(n, N) -> magnitude spectrum over bins 1 .. N/2 (or 0 .. N/2-1 with fft_dc) and their frequencies in Hz."""
    N = x.shape[1]
    k = np.arange(N // 2) + (0 if CFG['fft_dc'] else 1)
    X = np.abs(np.fft.fft(x, axis=1))[:, k] / N     # / N: a sinusoid's peak has the same height at every N
    if CFG['fft'] == 'power':
        X = X ** 2
    return X, k * FS / N


def _bands_energy(X, freqs):
    """14 band energies (sum of squared magnitudes). Band = 2.56 s bins lo..hi, i.e. frequencies in
    ((lo - 0.5) w, (hi + 0.5) w] with w = 50/128 Hz, so the band covers the same Hz range at every N. Bands starting at
    bin 1 also take everything above 0 Hz (at N > 128 the lowest bins sit below 0.5 w). Edges are compared in units of
    w with a 1e-9 margin, so a bin exactly on an edge (N = 256) goes to the lower band deterministically.
    With X = |FFT| / N, band energy is stable across N for both sinusoids and broadband noise."""
    w = FS / 128
    q = freqs / w
    out = []
    for lo, hi in BANDS_BINS:
        lower = 0.0 if lo == 1 else lo - 0.5
        m = (q > lower + 1e-9) & (q <= hi + 0.5 + 1e-9)
        out.append((X[:, m] ** 2).sum(1))
    return np.stack(out, 1)


# ---------------- feature blocks ----------------
def _time3(w):
    """w: (n, N, 3) -> 40 features in features.txt order."""
    st = [_basic9(w[:, :, a]) for a in range(3)]
    cols = []
    for k in ['mean', 'std', 'mad', 'max', 'min']:
        cols += [st[a][k] for a in range(3)]
    cols.append(np.abs(w).sum(2).mean(1))                                   # sma
    for k in ['energy', 'iqr', 'entropy']:
        cols += [st[a][k] for a in range(3)]
    for a in range(3):
        cols += list(burg(w[:, :, a]).T)                                     # arCoeff x1..4, y1..4, z1..4
    cols += [_corr(w[:, :, 0], w[:, :, 1]), _corr(w[:, :, 0], w[:, :, 2]), _corr(w[:, :, 1], w[:, :, 2])]
    return np.stack(cols, 1)


def _time_mag(m):
    st = _basic9(m)
    cols = [st[k] for k in ['mean', 'std', 'mad', 'max', 'min']] + [np.abs(m).mean(1)] + \
           [st[k] for k in ['energy', 'iqr', 'entropy']] + list(burg(m).T)
    return np.stack(cols, 1)


def _freq_stats(X, freqs):
    st = _basic9(X)
    flat = X.std(1) == 0                                    # e.g. constant signal: skew/kurt undefined (0/0) -> 0
    sk = np.where(flat, 0.0, _skew(np.where(flat[:, None], 1.0, X), axis=1))
    ku = np.where(flat, 0.0, _kurt(np.where(flat[:, None], 1.0, X), axis=1, fisher=CFG['fisher']))
    return st, freqs[X.argmax(1)], (X * freqs).sum(1) / np.maximum(X.sum(1), 1e-12), sk, ku


def _freq3(w):
    specs = [_spectrum(w[:, :, a]) for a in range(3)]
    parts = [_freq_stats(X, f) for X, f in specs]
    cols = []
    for k in ['mean', 'std', 'mad', 'max', 'min']:
        cols += [parts[a][0][k] for a in range(3)]
    cols.append(np.stack([X for X, _ in specs], 2).sum(2).mean(1))        # sma
    for k in ['energy', 'iqr', 'entropy']:
        cols += [parts[a][0][k] for a in range(3)]
    cols += [parts[a][1] for a in range(3)]                                 # maxInds (Hz)
    cols += [parts[a][2] for a in range(3)]                                 # meanFreq (Hz)
    for a in range(3):
        cols += [parts[a][3], parts[a][4]]                                  # skew, kurt per axis
    for a in range(3):
        cols += list(_bands_energy(*specs[a]).T)                            # 14 bands per axis
    return np.stack(cols, 1)


def _freq_mag(m):
    X, f = _spectrum(m)
    st, mi, mf, sk, ku = _freq_stats(X, f)
    cols = [st[k] for k in ['mean', 'std', 'mad', 'max', 'min']] + [X.mean(1)] + \
           [st[k] for k in ['energy', 'iqr', 'entropy']] + [mi, mf, sk, ku]
    return np.stack(cols, 1)


def _angle(u, v):
    cos = (u * v).sum(1) / np.maximum(np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1), 1e-12)
    return np.arccos(np.clip(cos, -1, 1))


def features_561(win):
    """win: dict signal name -> (n, N, 3) or (n, N) windows. Returns (n, 561) in features.txt order."""
    blocks = [_time3(win[k]) for k in ['tBodyAcc', 'tGravityAcc', 'tBodyAccJerk', 'tBodyGyro', 'tBodyGyroJerk']]
    blocks += [_time_mag(win[k + 'Mag']) for k in ['tBodyAcc', 'tGravityAcc', 'tBodyAccJerk', 'tBodyGyro', 'tBodyGyroJerk']]
    blocks += [_freq3(win[k]) for k in ['tBodyAcc', 'tBodyAccJerk', 'tBodyGyro']]
    blocks += [_freq_mag(win[k + 'Mag']) for k in ['tBodyAcc', 'tBodyAccJerk', 'tBodyGyro', 'tBodyGyroJerk']]
    g = win['tGravityAcc'].mean(1)
    ang = [_angle(win[k].mean(1), g) for k in ['tBodyAcc', 'tBodyAccJerk', 'tBodyGyro', 'tBodyGyroJerk']]
    ang += [_angle(np.eye(3)[a][None].repeat(len(g), 0), g) for a in range(3)]
    out = np.concatenate(blocks + [np.stack(ang, 1)], 1)
    if CFG['grav_mag_copy']:
        out[:, 213:226] = out[:, 200:213]   # reproduce the official file: tGravityAccMag (214-226) = tBodyAccMag (201-213)
    assert out.shape[1] == 561, out.shape
    return out


def windows(recs, anchors, N, shift=0):
    """Cut every signal around each anchor: [c - N/2 + shift, c + N/2 + shift), edge-padded. recs: (exp,user) -> signals."""
    names = list(next(iter(recs.values())).keys())
    out = {k: [] for k in names}
    for (e, u), idx in anchors.groupby(['exp', 'user'], sort=False).indices.items():
        c = anchors['centre'].to_numpy()[idx] + shift
        for k in names:
            s = recs[e, u][k]
            pad = ((N, N),) + ((0, 0),) * (s.ndim - 1)
            sp = np.pad(s, pad, mode='edge')
            out[k].append((idx, sp[(c - N // 2 + N)[:, None] + np.arange(N)]))
    res = {}
    for k, parts in out.items():
        shape = (len(anchors), N) + parts[0][1].shape[2:]
        arr = np.empty(shape)
        for idx, a in parts:
            arr[idx] = a
        res[k] = arr
    return res
