"""Breathing between phrases.

A speaker breathes in before most sentences and before a long phrase, and
the breath is part of what makes speech sound like a person: without it,
joined sentences sound like a machine that never runs out of air.
Chatterbox does not breathe on its own (its [inhale] token does nothing in
Turkish: tested, it only added noise at the end), so the breaths are put in
here: in the gaps between generated chunks and in the model's own pauses
at the punctuation inside them, where a speaker would take one.

The breaths are the voice's own when possible: find_breaths() takes the
inhalations out of the voice's recording ('add', 'train' and 'breaths'
keep them as ref/NAME.breaths.wav, at their real loudness next to the
speech). A voice without one uses breaths found in its 10 s clip, else
synthetic ones (noise shaped like an open-mouth inhale).
"""
import os
import re
import wave

import numpy as np

SR = 24000
HOP = 240            # 10 ms analysis frames
WIN = 960            # 40 ms window: two periods of a low male voice
TARGET_DB = -20.0    # speech level the breaths in a bank are stored against
LIMIT = 24           # breaths kept per voice
GAP = int(0.25 * SR)  # digital silence between the breaths in a bank file

START, INTERNAL, MID, SENTENCE, PARAGRAPH = "start", "internal", 0, 1, 2  # MID.. as in split_text


# ---------------------------------------------------------------- analysis

def features(x):
    """Per 10 ms frame: level (dB), voicing (0-1), spectral centroid (Hz),
    share of the energy under 300 Hz, and the level in 16 bands (dB)."""
    n = (len(x) - WIN) // HOP + 1
    if n < 1:
        z = np.zeros(0)
        return z, z, z, z, np.zeros((0, 16))
    win = np.hanning(WIN)
    rw = np.correlate(win, win, "full")[WIN - 1 :]  # autocorrelation of the window itself
    lo, hi = SR // 450, SR // 75  # 75-450 Hz pitch
    freqs = np.fft.rfftfreq(2048, 1 / SR)
    edges = np.geomspace(250, 7500, 17)
    band_of = [(freqs >= a) & (freqs < b) for a, b in zip(edges[:-1], edges[1:])]
    out = [np.empty(n) for _ in range(4)] + [np.empty((n, 16))]
    for s in range(0, n, 4000):
        k = min(n, s + 4000) - s
        idx = HOP * np.arange(s, s + k)[:, None] + np.arange(WIN)[None, :]
        fr = x[idx].astype(np.float64)
        out[0][s : s + k] = 10 * np.log10(np.maximum((fr ** 2).mean(axis=1), 1e-12))
        S = np.abs(np.fft.rfft(fr * win, n=2048, axis=1)) ** 2 + 1e-14
        ac = np.fft.irfft(S, axis=1)[:, : hi + 1]
        r = ac[:, lo : hi + 1] / np.maximum(ac[:, :1], 1e-14) / (rw[lo : hi + 1] / rw[0])
        out[1][s : s + k] = np.clip(r.max(axis=1), 0, 1)
        tot = S.sum(axis=1)
        out[2][s : s + k] = (S * freqs).sum(axis=1) / tot
        out[3][s : s + k] = S[:, (freqs >= 50) & (freqs < 300)].sum(axis=1) / tot
        out[4][s : s + k] = np.stack([10 * np.log10(S[:, m].mean(axis=1)) for m in band_of], 1)
    return tuple(out)


def runs(mask, merge: int = 0) -> list[list[int]]:
    """[start, end) of the runs of True, gaps up to `merge` frames closed."""
    out: list[list[int]] = []
    for i in np.flatnonzero(mask):
        if out and i - out[-1][1] <= merge:
            out[-1][1] = i + 1
        else:
            out.append([i, i + 1])
    return out


def speech_level(db, voi) -> float | None:
    """Loud end of the voiced frames (dB), or None without speech."""
    voiced = (voi > 0.55) & (db > -90)
    if voiced.sum() < 50:
        return None
    return float(np.percentile(db[voiced], 90))


def speech_rms(db) -> float:
    """Power mean of the loud frames, as voice_clone.speech_rms measures it."""
    alive = db[db > -90]
    if alive.size == 0:
        return 0.0
    loud = alive[alive > np.percentile(alive, 95) - 25]
    return float(np.sqrt(np.mean(10 ** (loud / 10))))


def find_breaths(x, limit: int = LIMIT) -> list:
    """The clearest inhalations in a speech recording, cleaned and scaled so
    that the recording's speech would be at TARGET_DB.

    An inhale sits in a pause and leads into the next phrase (within 0.7 s);
    it is 0.18-0.9 s of unvoiced, smooth noise 12-46 dB under the speech,
    centred at 0.6-4.2 kHz with little energy under 300 Hz. That leaves out
    the sounds around it: an "s" or "ş" at the end of a word (it touches
    the word, and an "s" is higher), hum and voiced sounds (low energy),
    clicks, knocks and keyboard noise (sudden jumps, high crest factor).
    When there are enough of them, breaths whose spectrum is far from the
    others are left out too: one person's breaths sound alike."""
    x = x[: 15 * 60 * SR]  # 15 minutes have breaths enough
    db, voi, cent, low, bands = features(x)
    n = len(db)
    L = speech_level(db, voi)
    if L is None or n < 300:
        return []
    alive = db > -90
    N = float(np.percentile(db[alive], 10)) if alive.any() else -120.0
    speech = ((voi > 0.55) & (db > L - 30)) | (db > L - 10)
    speech = np.convolve(speech, np.ones(5), "same") > 0  # +-20 ms around it
    thr = max(N + 8, L - 48)
    cands = []
    for p0, p1 in runs(~speech):
        if p0 == 0 or p1 >= n or p1 - p0 < 20:  # speech on both sides, 0.2 s or more
            continue
        act = (db[p0:p1] > thr) & (voi[p0:p1] < 0.5)
        for a, b in runs(act, merge=3):
            a, b = a + p0, b + p0
            d = (b - a) * HOP / SR
            gap_l, gap_r = (a - p0) * HOP / SR, (p1 - b) * HOP / SR
            if not 0.15 <= d <= 0.9 or gap_l < 0.04 or gap_r > 0.7:
                continue
            sm = np.convolve(db[a:b], np.ones(3) / 3, "valid") if b - a > 3 else db[a:b]
            rel = float(sm.max()) - L
            c, lw, v = float(np.median(cent[a:b])), float(low[a:b].mean()), float(voi[a:b].mean())
            jump = float(np.abs(np.diff(sm)).max()) if sm.size > 1 else 0.0
            seg = declick(x[a * HOP : b * HOP + WIN].astype(np.float64))
            crest = float(np.abs(seg).max() / max(np.sqrt((seg ** 2).mean()), 1e-9))
            if (not -46 <= rel <= -18 or not 600 <= c <= 4200 or lw > 0.35 or v > 0.42
                    or jump > 9 or crest > 6.5):
                continue
            prof = bands[a:b].mean(axis=0)
            cands.append({"a": a, "b": b, "d": d, "rel": rel, "jump": jump,
                          "prof": prof - prof.mean()})
    if not cands:
        return []
    if len(cands) >= 6:  # one person's breaths sound alike: drop the odd ones out
        med = np.median([c["prof"] for c in cands], axis=0)
        for c in cands:
            c["dist"] = float(np.sqrt(((c["prof"] - med) ** 2).mean()))
        cut = max(5.0, 1.6 * float(np.median([c["dist"] for c in cands])))
        cands = [c for c in cands if c["dist"] <= cut]
    for c in cands:
        c["score"] = ((1 - min(abs(c["d"] - 0.45) / 0.45, 1)) + (1 - min(abs(c["rel"] + 26) / 20, 1))
                      + (1 - c["jump"] / 9) + (1 - min(c.get("dist", 0) / 10, 1)))
    cands.sort(key=lambda c: -c["score"])
    noise = noise_spectrum(x, db, N) if N > -85 else None
    gain = 10 ** (TARGET_DB / 20) / max(speech_rms(db), 1e-9)
    out = []
    for c in sorted(cands[:limit], key=lambda c: c["a"]):
        s0 = max(0, c["a"] * HOP - int(0.03 * SR))
        s1 = min(len(x), c["b"] * HOP + WIN // 2 + int(0.03 * SR))
        clip = declick(x[s0:s1].astype(np.float64))
        if noise is not None:
            clip = denoise(clip, noise)
        out.append(shape_edges(clip * gain).astype(np.float32))
    return out


NFFT, NHOP = 1024, 256


def declick(y):
    """A mouth click, a lip smack or a tap inside a breath: 2 ms pieces over
    3x the level around them (50 ms median) are brought down to it."""
    from numpy.lib.stride_tricks import sliding_window_view

    n = 48
    k = len(y) // n
    if k < 30:
        return y
    e = np.sqrt((y[: k * n].reshape(k, n) ** 2).mean(axis=1)) + 1e-12
    local = np.median(sliding_window_view(np.pad(e, 12, mode="edge"), 25), axis=1)
    g = np.minimum(1.0, 2.0 * local / e)
    g = np.minimum(g, np.minimum(np.roll(g, 1), np.roll(g, -1)))  # and its neighbours
    y = y.copy()
    y[: k * n] *= np.repeat(g, n)
    return y


def noise_spectrum(x, db, floor):
    """Average power spectrum of the quietest frames (the recording's noise)."""
    quiet = np.flatnonzero((db > -90) & (db < floor + 3))
    if quiet.size < 20:
        return None
    pick = quiet[np.linspace(0, quiet.size - 1, min(400, quiet.size)).astype(int)]
    fr = np.stack([x[i * HOP : i * HOP + NFFT] for i in pick if i * HOP + NFFT <= len(x)])
    return (np.abs(np.fft.rfft(fr * np.hanning(NFFT), axis=1)) ** 2).mean(axis=0)


def denoise(y, noise):
    """Spectral subtraction of the recording's noise, so a breath does not
    bring the hiss of another room into the output."""
    if len(y) < NFFT:
        return y
    win = np.hanning(NFFT)
    pad = np.concatenate([np.zeros(NFFT), y, np.zeros(NFFT)])
    out, norm = np.zeros(len(pad)), np.zeros(len(pad))
    for i in range(0, len(pad) - NFFT + 1, NHOP):
        X = np.fft.rfft(pad[i : i + NFFT] * win)
        P = np.abs(X) ** 2
        g = np.sqrt(np.maximum(1 - 2.0 * noise / np.maximum(P, 1e-20), 0.05))
        out[i : i + NFFT] += np.fft.irfft(X * g, n=NFFT) * win
        norm[i : i + NFFT] += win ** 2
    return (out / np.maximum(norm, 1e-6))[NFFT : NFFT + len(y)]


def shape_edges(y, fade_in: float = 0.04, fade_out: float = 0.06):
    """Fade in and out (raised cosine) and take off any DC and rumble."""
    y = np.asarray(y, dtype=np.float64)
    if len(y) > 64:
        Y = np.fft.rfft(y)
        f = np.fft.rfftfreq(len(y), 1 / SR)
        y = np.fft.irfft(Y / np.sqrt(1 + (100 / np.maximum(f, 1)) ** 4), n=len(y))  # 100 Hz high-pass
    for k, n in ((0, int(SR * fade_in)), (1, int(SR * fade_out))):
        n = min(n, len(y) // 2)
        if n:
            ramp = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, n))
            if k == 0:
                y[:n] *= ramp
            else:
                y[-n:] *= ramp[::-1]
    return y


# ---------------------------------------------------------------- bank file

def save_bank(path: str, clips) -> None:
    """Breaths in one wav, 0.25 s of digital silence between them (a file
    to listen to; load_bank splits it there)."""
    parts = []
    for c in clips:
        parts += [np.asarray(c, dtype=np.float32), np.zeros(GAP, dtype=np.float32)]
    x = np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)
    pcm = (np.clip(x, -1.0, 1.0) * 32767).astype("<i2")
    tmp = path + ".tmp"
    with wave.open(tmp, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())
    os.replace(tmp, path)


def load_bank(path: str) -> list:
    try:
        with wave.open(path) as w:
            if w.getframerate() != SR or w.getnchannels() != 1 or w.getsampwidth() != 2:
                return []
            x = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768
    except (OSError, wave.Error, EOFError):
        return []
    zero = x == 0
    clips = []
    for a, b in runs(~zero, merge=int(0.1 * SR)):  # quantised fades have a few zeros
        clip = x[a:b]
        if len(clip) >= int(0.12 * SR):
            clips.append(clip.copy())
    return clips


# ---------------------------------------------------------------- synthetic

FORMANTS = ((650, 450), (1450, 650), (2550, 750), (3700, 1000))  # open mouth, neutral tongue


def synth_breath(seconds: float, rng):
    """An open-mouth inhale from noise: turbulence at the glottis shaped by a
    neutral vocal tract (whispered schwa formants, wide), little under
    350 Hz, falling above 6 kHz; a slow rise, a faster fall, a little
    flutter, the formants rising slightly toward the next sound. Scaled to
    27 dB under TARGET_DB speech."""
    n = int(seconds * SR)
    noise = rng.standard_normal(n + 2 * NFFT)
    win = np.hanning(NFFT)
    f = np.fft.rfftfreq(NFFT, 1 / SR)
    base = 0.07 + 0 * f
    base *= (np.maximum(f, 100) / 1000) ** -0.5          # gentle tilt
    base /= 1 + (350 / np.maximum(f, 1)) ** 4             # little energy at the bottom
    base /= 1 + (f / 6000) ** 6
    out, norm = np.zeros(len(noise)), np.zeros(len(noise))
    frames = (len(noise) - NFFT) // NHOP + 1
    for i in range(frames):
        t = i / max(frames - 1, 1)
        H = base.copy()
        for k, (fc, bw) in enumerate(FORMANTS):
            fc *= 1 + 0.06 * t
            H += (0.55 ** k) / (1 + ((f - fc) / (bw / 2)) ** 2) / (1 + (350 / np.maximum(f, 1)) ** 4)
        X = np.fft.rfft(noise[i * NHOP : i * NHOP + NFFT] * win)
        out[i * NHOP : i * NHOP + NFFT] += np.fft.irfft(X * H, n=NFFT) * win
        norm[i * NHOP : i * NHOP + NFFT] += win ** 2
    y = (out / np.maximum(norm, 1e-6))[NFFT : NFFT + n]
    t = np.linspace(0, 1, n)
    peak = 0.6
    env = np.where(t < peak, np.sin(np.pi / 2 * np.minimum(t / peak, 1)) ** 1.6,
                   np.cos(np.pi / 2 * np.clip((t - peak) / (1 - peak), 0, 1)) ** 1.2)
    env *= 1 + 0.12 * np.interp(t, np.linspace(0, 1, 9), rng.standard_normal(9))
    y = y * np.maximum(env, 0)
    loud = y[env > 0.5] if (env > 0.5).any() else y
    y *= 10 ** ((TARGET_DB - 27) / 20) / max(float(np.sqrt((loud ** 2).mean())), 1e-12)
    return shape_edges(y, 0.02, 0.03).astype(np.float32)


# ---------------------------------------------------------------- using them

def loud_rms(y) -> float:
    """RMS of the fuller half of a breath (its peak, not its fades)."""
    e = np.abs(y)
    k = max(len(y) // 2, 1)
    part = y[np.argsort(e)[-k:]] if len(y) else y
    return float(np.sqrt((part ** 2).mean())) if len(part) else 0.0


def stretch(y, factor: float, rng):
    """A breath made `factor` times longer: its spectrum over time is
    stretched and played with random phases, which suits a noise like a
    breath (no pitch to keep) and leaves its colour as it is."""
    n, hop = 512, 128
    win = np.hanning(n)
    pad = np.concatenate([np.zeros(n), y, np.zeros(n)])
    frames = (len(pad) - n) // hop + 1
    if frames < 4:
        return y
    mag = np.abs(np.stack([np.fft.rfft(pad[i * hop : i * hop + n] * win)
                           for i in range(frames)]))
    m = max(int(round(frames * factor)), frames)
    pos = np.linspace(0, frames - 1, m)
    k, f = np.floor(pos).astype(int), (pos - np.floor(pos))[:, None]
    mag = mag[k] * (1 - f) + mag[np.minimum(k + 1, frames - 1)] * f
    out, norm = np.zeros((m - 1) * hop + n), np.zeros((m - 1) * hop + n)
    for i in range(m):
        ph = np.exp(2j * np.pi * rng.random(mag.shape[1]))
        out[i * hop : i * hop + n] += np.fft.irfft(mag[i] * ph, n=n) * win
        norm[i * hop : i * hop + n] += win ** 2
    out = (out / np.maximum(norm, 1e-3))[int(n * factor) : int(n * factor) + int(len(y) * factor)]
    out *= loud_rms(y) / max(loud_rms(out), 1e-12)
    return shape_edges(out, 0.04, 0.06)


BREATH_DB = -26.0  # a breath at --breath 1: its fuller half this far under the speech


def rel_db(y) -> float:
    """Level of a breath in a bank against its speech (dB)."""
    return 20 * np.log10(max(loud_rms(y), 1e-9)) - TARGET_DB


class Breather:
    """Picks a breath of about the length wanted, not one of the last few
    again, and sets it BREATH_DB under the speech: a bank's louder and
    softer breaths stay up to 3 dB louder or softer, deeper ones are up to
    1.5 dB louder, and each one varies by 1.5 dB. Synthetic without clips."""

    def __init__(self, clips, rng, level: float = 1.0):
        self.clips, self.rng, self.level = list(clips), rng, level
        rels = [rel_db(c) for c in self.clips]
        self.mid = float(np.median(rels)) if rels else 0.0
        self.recent: list[int] = []

    def take(self, seconds: float, speech: float):
        """A breath of about `seconds`, for speech at RMS `speech`."""
        if not self.clips:
            y, spread = synth_breath(seconds, self.rng).astype(np.float64), 0.0
        else:
            lens = np.array([len(c) / SR for c in self.clips])
            w = np.exp(-((lens - seconds) / 0.15) ** 2) + 1e-3
            for i in self.recent:
                w[i] *= 0.02
            i = int(self.rng.choice(len(self.clips), p=w / w.sum()))
            self.recent = (self.recent + [i])[-min(3, len(self.clips) - 1) :] \
                if len(self.clips) > 1 else []
            y = self.clips[i].astype(np.float64)
            spread = float(np.clip(rel_db(y) - self.mid, -3, 3))
            if len(y) / SR > seconds + 0.12:  # keep the end: the fuller part, into the speech
                y = shape_edges(y[-int((seconds + 0.06) * SR) :], 0.06, 0.0)
            elif len(y) / SR < 0.85 * seconds:  # a deeper breath than any in the bank
                y = stretch(y, min(seconds * SR / len(y), 1.8), self.rng)
        want = (BREATH_DB + spread + 1.5 * float(np.clip((seconds - 0.4) / 0.3, -1, 1))
                + self.rng.uniform(-1.5, 1.5) + 20 * np.log10(max(self.level, 1e-3)))
        gain = 10 ** ((want - rel_db(y)) / 20) * speech / 10 ** (TARGET_DB / 20)
        return (y * gain).astype(np.float32)


SENTENCE_MARK = re.compile(r"[.!?…。！？]+[\"'”’»)]*\s")
PHRASE_MARK = re.compile(r"[,;:—–，、；：]")


def pauses_in(w, text: str = "") -> list[tuple[int, int, float, bool]]:
    """Pauses inside a generated chunk where a speaker can breathe in:
    (start, end, seconds of silence, ends a sentence). Only as many as the
    text has punctuation inside it, the longest ones (the model pauses
    longest at a sentence end, so the longest stand for the sentence ends),
    0.2 s or more: a doubled consonant ("kattı") is never taken for one.
    The model's pauses are not silent (a faint breath, lips, noise), so
    speech is what is within 25 dB of its loud parts or voiced; start and
    end keep 30 ms off it."""
    sentences, phrases = len(SENTENCE_MARK.findall(text)), len(PHRASE_MARK.findall(text))
    if sentences + phrases == 0:
        return []
    db, voi = features(w)[:2]
    if db.size < 30:
        return []
    top = float(np.percentile(db, 95))
    speech = (db > top - 25) | ((db > top - 38) & (voi > 0.5))
    loud = runs(speech, merge=5)
    found = []
    for (_, e0), (s1, _) in zip(loud, loud[1:]):
        silent = (s1 - e0) * HOP / SR
        a, b = (e0 - 1) * HOP + WIN + int(0.03 * SR), s1 * HOP - int(0.03 * SR)
        if silent >= 0.2 and e0 * HOP > 0.3 * SR and b - a > int(0.1 * SR):
            found.append([a, b, silent, False])
    found.sort(key=lambda p: -p[2])
    found = found[: sentences + phrases]
    for p in found[:sentences]:
        p[3] = True
    return sorted((tuple(p) for p in found), key=lambda p: p[0])


def wants_breath(kind, since: float, rng) -> bool:
    """Whether a speaker breathes here, after `since` seconds of speech
    without a breath: always at a paragraph, at most sentence ends (seldom
    after a short one), at a comma only when running short of air."""
    if kind == START or since >= 6.0:
        return True
    if kind == PARAGRAPH:
        p = 1.0 if since > 0.6 else 0.3
    elif kind == SENTENCE:
        p = (since - 1.0) / 2.0
    else:  # a comma, a broken-up long sentence
        p = (since - 3.0) / 2.0
    return rng.random() < min(max(p, 0.0), 1.0)


def breath_seconds(kind, ahead: float, since: float, rng) -> float:
    """Deeper before a longer stretch of speech and after a long one."""
    d = 0.27 + 0.035 * min(ahead, 8.0) + 0.015 * min(since, 6.0)
    if kind in (START, PARAGRAPH):
        d += 0.07
    return float(np.clip(d * rng.uniform(0.85, 1.15), 0.22, 0.75))


def assemble(pieces, kinds, gaps, breather, tone, speech, rng, texts=None):
    """Join generated chunks with gaps, breathing in where a speaker would.

    pieces: audio of each chunk; kinds: how each one ends (MID, SENTENCE,
    PARAGRAPH); gaps: planned silence after each chunk (s); tone(samples):
    room tone to fill a gap; speech: RMS of the speech; texts: what each
    chunk says. Chunks are also split at their own pauses at punctuation,
    so a group of sentences said in one go gets breaths inside it too.
    Returns (audio, start times of the breaths in seconds)."""
    # phrases, and before each one a join: (kind, the model's own pause or None, gap seconds)
    phrases, joins = [], [(START, None, 0.0)]
    for k, w in enumerate(pieces):
        cut = 0
        for a, b, silent, ends in pauses_in(w, texts[k] if texts else ""):
            phrases.append(w[cut:a])
            joins.append((SENTENCE if ends else INTERNAL, w[a:b], silent))
            cut = b
        phrases.append(w[cut:])
        if k < len(pieces) - 1:
            joins.append((kinds[k], None, gaps[k]))
    lengths = [len(p) / SR for p in phrases]
    out, since, marks, t = [], 0.0, [], 0
    for i, (phrase, (kind, own, gap)) in enumerate(zip(phrases, joins)):
        # what follows, up to the next sentence end: the breath is taken for it
        ahead = lengths[i]
        for j in range(i + 1, len(phrases)):
            if joins[j][0] in (SENTENCE, PARAGRAPH):
                break
            ahead += lengths[j]
        here = own
        if kind == START and sum(lengths) < 1.2:  # "Evet." needs no breath first
            pass
        elif wants_breath(kind, since, rng):
            y = breather.take(breath_seconds(kind, ahead, since, rng), speech)
            post = rng.uniform(0.05, 0.12)  # the breath ends just before the speech
            pre = rng.uniform(0.04, 0.1) if kind == START else 0.08
            room = len(own) / SR if own is not None else gap
            region = tone(int(max(room, pre + len(y) / SR + post) * SR)).astype(np.float32)
            at = len(region) - int(post * SR) - len(y)
            region[at : at + len(y)] += y
            if out:
                fade(out[-1], end=True)
            fade(phrase, end=False)
            here = region
            marks.append((t + at) / SR)
            since = 0.0
        elif own is None and kind != START:
            here = tone(int(max(gap, 0) * SR)).astype(np.float32)
        if here is not None:
            out.append(here)
            t += len(here)
        out.append(phrase)
        t += len(phrase)
        since += lengths[i]
    return (np.concatenate(out) if out else np.zeros(0, np.float32)), marks


def fade(x, end: bool, seconds: float = 0.015) -> None:
    """Fade the edge of a cut in place (cuts are in pauses: no click)."""
    n = min(int(seconds * SR), len(x) // 2)
    if n:
        ramp = np.linspace(0.0, 1.0, n, dtype=np.float32)
        if end:
            x[-n:] *= ramp[::-1]
        else:
            x[:n] *= ramp
