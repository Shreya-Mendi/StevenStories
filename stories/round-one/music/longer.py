"""Make a score longer by repeating a passage: jump back from time t to t - L, at the pair of moments that sound most alike."""
import subprocess, sys
import numpy as np
SR, HOP, WIN = 48000, 480, 8192
src, out, lo, hi = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4])
raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', src, '-f', 'f32le', '-ac', '2', '-ar', str(SR), '-'], capture_output=True, check=True).stdout
x = np.frombuffer(raw, np.float32).reshape(-1, 2).astype(np.float64); mono = x.mean(1)
pad = np.pad(mono, WIN // 2); n = len(mono) // HOP; w = np.hanning(WIN); f = np.fft.rfftfreq(WIN, 1 / SR)
keep = (f > 60) & (f < 5000); note = np.round(12 * np.log2(f[keep] / 440)).astype(int); note -= note.min()
F = np.zeros((n, note.max() + 1))
for i in range(n):
    m = np.abs(np.fft.rfft(pad[i * HOP:i * HOP + WIN] * w))[keep]
    F[i] = np.log1p(np.bincount(note, m, minlength=F.shape[1]))
G = F - F.mean(0); G /= np.linalg.norm(G, axis=1, keepdims=True) + 1e-9                  # one semitone vector per 10 ms
half = 150; rows = []                                                                     # compare 1.5 s each side of the join
for lag in range(int(lo * 100), int(hi * 100) + 1):
    s = np.concatenate([[0], np.cumsum((G[lag:] * G[:-lag]).sum(1))]); mean = (s[2 * half:] - s[:-2 * half]) / (2 * half)
    t = np.arange(len(mean)) + half + lag; ok = (t > 1500) & (t < 4300)                    # leave from 15 to 43 s: before the ending starts
    if ok.any(): j = np.argmax(np.where(ok, mean, -9)); rows.append((mean[j], t[j] / 100, lag / 100))
rows.sort(reverse=True); print('best joins (likeness, leave at s, jump back s):', [(round(a, 3), b, c) for a, b, c in rows[:4]])
allsim = np.concatenate([(G[l:] * G[:-l]).sum(1) for l in range(int(lo * 100), int(hi * 100), 25)]); print('typical likeness of two moments:', round(float(np.median(allsim)), 3))
like, t, lag = rows[0]; a, b = int(t * SR), int((t - lag) * SR)
seg = mono[a - 4800:a + 4800]; shifts = range(-1440, 1441, 4)                            # line the waves up to within 30 ms
corr = [np.dot(seg, mono[b + s - 4800:b + s + 4800]) / (np.linalg.norm(seg) * np.linalg.norm(mono[b + s - 4800:b + s + 4800]) + 1e-9) for s in shifts]
b += shifts[int(np.argmax(corr))]; r = max(corr); print('wave match at the join', round(r, 3))
X = int(0.12 * SR); u = np.linspace(0, np.pi / 2, X)[:, None]; go, come = np.cos(u), np.sin(u)
gain = 1 / np.sqrt(1 + 2 * max(r, 0) * go * come)                                         # constant loudness for this much correlation
mix = (x[a - X // 2:a + X // 2] * go + x[b - X // 2:b + X // 2] * come) * gain
y = np.concatenate([x[:a - X // 2], mix, x[b + X // 2:]])
db = lambda v: round(float(20 * np.log10(max(np.sqrt((v ** 2).mean()), 1e-9))), 1); m = y.mean(1)
print('new length', round(len(y) / SR, 2), 's | peak', round(float(abs(y).max()), 3))
print('around the join, per 0.25 s:', [db(m[a + k * 12000:a + (k + 1) * 12000]) for k in range(-6, 6)])
print('from 44 s, per second:', [db(m[k * SR:(k + 1) * SR]) for k in range(44, int(len(y) / SR))])
subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'f32le', '-ac', '2', '-ar', str(SR), '-i', '-', '-c:a', 'pcm_f32le', out], input=y.astype(np.float32).tobytes(), check=True)
