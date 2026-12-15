"""voice-clone train: fit the voice converter to one voice.

Chatterbox speaks in two steps. T3 turns text into speech tokens (what is
said, and how), then S3Gen turns the tokens into sound in the voice of the
reference recording. S3Gen sees only 10 s of that voice, so the timbre is
an approximation and the sound can turn thin or metallic ("robotic").

Training shows S3Gen minutes of the real voice instead: the speech is cut
into phrases, each one is turned into tokens, and the flow-matching decoder
learns to rebuild that voice's own mel spectrogram from them. The original
weights stay as they are: the training adds small low-rank (LoRA) layers,
and only the best step on held-out phrases is kept. The result is a few MB
next to the voice (ref/NAME.tune.pt); 'say' applies it automatically.

The same file also keeps the speaker embeddings averaged over every phrase
(T3 voice encoder and S3Gen x-vector), which are steadier than the ones
taken from a single 10 s clip.
"""
import math
import os
import random
import time

import numpy as np

SR = 24000          # S3Gen sample rate
TOKEN_SR = 16000    # speech tokenizer and speaker encoders
FRAME = 0.05        # 50 ms analysis frames for cutting phrases
MIN_SEG, MAX_SEG = 2.0, 10.0  # phrase length range in seconds
FORMAT = 1          # tune file version
RANK = 8            # LoRA rank: big enough to move the timbre, too small to memorize
LR = 1e-3            # measured: 5e-4 too slow in minutes, 2e-3 overshoots
VAL_FRAMES = 250    # held-out phrases are scored on their first 5 s
GATED = -11.0       # log-mel of digital silence is -11.5 (clamped at 1e-5)

MODEL_FILES = ["ve.pt", "t3_mtl23ls_v2.safetensors", "s3gen.pt",
               "grapheme_mtl_merged_expanded_v1.json", "conds.pt", "Cangjie5_TC.json"]


def tune_path(ref_wav: str) -> str:
    return os.path.splitext(ref_wav)[0] + ".tune.pt"


# ---------------------------------------------------------------- phrases

def frame_db(x, frame: float = FRAME):
    n = int(SR * frame)
    k = len(x) // n
    if k == 0:
        return np.array([-120.0])
    f = x[: k * n].reshape(k, n).astype(np.float64)
    return 20 * np.log10(np.maximum(np.sqrt((f ** 2).mean(axis=1)), 1e-6))


def phrases(x) -> list[tuple[int, int]]:
    """Sample ranges of 2-10 s of speech, each starting and ending in a pause.
    Phrases closer than 1 s are kept together (natural pauses inside); a
    longer pause, or the 10 s limit, starts a new one."""
    db = frame_db(x)
    quiet = (db < np.percentile(db, 95) - 25) | (db < -55)
    runs, cur = [], None
    for i, q in enumerate(quiet):
        if not q and cur is None:
            cur = [i, i]
        elif not q:
            if i - cur[1] > 5:  # a gap over 0.25 s ends the run
                runs.append(cur)
                cur = [i, i]
            else:
                cur[1] = i
    if cur:
        runs.append(cur)

    segs, seg = [], None
    max_f, gap_f = int(MAX_SEG / FRAME), int(1.0 / FRAME)
    for r0, r1 in runs:
        if seg and r0 - seg[1] <= gap_f and r1 - seg[0] <= max_f:
            seg[1] = r1
            continue
        if seg:
            segs.append(seg)
        seg = [r0, r1]
        while seg[1] - seg[0] > max_f:  # one run longer than 10 s: cut it
            segs.append([seg[0], seg[0] + max_f])
            seg = [seg[0] + max_f, seg[1]]
    if seg:
        segs.append(seg)
    n = int(SR * FRAME)
    out = []
    for s0, s1 in segs:
        a, b = max(0, (s0 - 2) * n), min(len(x), (s1 + 3) * n)  # 0.1 s of air
        if (b - a) / SR >= MIN_SEG:
            out.append((a, b))
    return out


def speech_rms(x) -> float:
    db = frame_db(x, 0.01)
    loud = db > np.percentile(db, 95) - 25
    return float(np.sqrt(np.mean(10 ** (db[loud] / 10)))) if loud.any() else 0.0


# ---------------------------------------------------------------- model parts

TRAIN_FILES = ["s3gen.pt", "ve.pt"]  # T3 (2 GB) is not needed to train


def checkpoint_dir() -> str:
    """The model folder; downloads only the two files training needs."""
    from huggingface_hub import snapshot_download

    try:
        return snapshot_download("ResembleAI/chatterbox", allow_patterns=TRAIN_FILES,
                                 local_files_only=True)
    except Exception:  # not there yet (LocalEntryNotFoundError and friends)
        print("downloading the model parts training needs (~1 GB, only once) ...", flush=True)
        return snapshot_download("ResembleAI/chatterbox", allow_patterns=TRAIN_FILES)


def load_parts(device="cpu"):
    """S3Gen and the voice encoder only: T3 (2 GB) is not needed to train."""
    import torch
    from chatterbox.models.s3gen import S3Gen
    from chatterbox.models.voice_encoder import VoiceEncoder

    ckpt = checkpoint_dir()
    s3gen = S3Gen()
    s3gen.load_state_dict(torch.load(os.path.join(ckpt, "s3gen.pt"), map_location=device,
                                     weights_only=True))
    s3gen.to(device).eval()
    ve = VoiceEncoder()
    ve.load_state_dict(torch.load(os.path.join(ckpt, "ve.pt"), map_location=device,
                                  weights_only=True))
    ve.to(device).eval()
    return s3gen, ve


def lora_targets(s3gen):
    """(name, nn.Linear) of the decoder's attention and feed-forward layers
    and the speaker projection: the parts that shape the timbre."""
    import torch.nn as nn

    est = s3gen.flow.decoder.estimator
    out = [(f"estimator.{n}", m) for n, m in est.named_modules()
           if isinstance(m, nn.Linear) and ("attn1" in n or ".ff." in n)]
    out.append(("spk_embed_affine_layer", s3gen.flow.spk_embed_affine_layer))
    return out


class LoRA:
    """Low-rank update W + scale * B @ A for every target layer, applied as a
    forward hook while training and merged into the weights for speaking."""

    def __init__(self, s3gen, rank=RANK, alpha=None, where=None):
        import torch

        self.rank, self.scale = rank, (alpha or rank) / rank
        self.layers, self.params, self.hooks = {}, {}, []
        g = torch.Generator().manual_seed(0)
        for name, lin in lora_targets(s3gen):
            if where is not None and not where(name):
                continue
            a = torch.nn.Parameter(torch.randn(rank, lin.in_features, generator=g)
                                   / math.sqrt(lin.in_features))
            b = torch.nn.Parameter(torch.zeros(lin.out_features, rank))
            self.layers[name], self.params[name] = lin, (a, b)

    def parameters(self):
        return [p for ab in self.params.values() for p in ab]

    def attach(self):
        for name, lin in self.layers.items():
            a, b = self.params[name]

            def hook(mod, inp, out, a=a, b=b):
                return out + (inp[0] @ a.t() @ b.t()) * self.scale
            self.hooks.append(lin.register_forward_hook(hook))

    def detach(self):
        for h in self.hooks:
            h.remove()
        self.hooks = []

    def state(self) -> dict:
        return {n: (a.detach().clone(), b.detach().clone()) for n, (a, b) in self.params.items()}

    def load(self, state: dict):
        import torch

        with torch.no_grad():
            for n, (a, b) in state.items():
                self.params[n][0].copy_(a)
                self.params[n][1].copy_(b)


def merge(s3gen, tune: dict) -> int:
    """Add a saved LoRA update into the S3Gen weights. Returns layers changed."""
    import torch

    layers = dict(lora_targets(s3gen))
    scale = tune["scale"]
    for name, (a, b) in tune["lora"].items():  # check all before changing any
        lin = layers.get(name)
        if lin is None or lin.weight.shape != (b.shape[0], a.shape[1]):
            raise ValueError(f"tune file does not fit this model ({name})")
    with torch.no_grad():
        for name, (a, b) in tune["lora"].items():
            layers[name].weight += scale * (b.float() @ a.float())
    return len(tune["lora"])


def load_tune(path: str) -> dict:
    import torch

    tune = torch.load(path, map_location="cpu", weights_only=True)
    if tune.get("format") != FORMAT:
        raise ValueError(f"{os.path.basename(path)} was made by another version; train again")
    return tune


def apply_tune(model, path: str) -> str:
    """Use a trained voice in a loaded ChatterboxMultilingualTTS (after
    prepare_conditionals): merged S3Gen update + averaged speaker embeddings.
    Returns a short note for the log."""
    import torch

    tune = load_tune(path)
    merge(model.s3gen, tune)
    dev = model.device
    model.conds.gen["embedding"] = tune["xvector"].float().to(dev)
    t3 = model.conds.t3
    t3.speaker_emb = tune["ve"].float().to(dev).reshape(t3.speaker_emb.shape)
    gain = tune.get("val_gain")
    return (f"trained voice ({tune['minutes']:.1f} min of speech"
            + (f", {gain:.0%} closer on held-out speech" if gain else "") + ")")


# ---------------------------------------------------------------- features

def to16k(x):
    import librosa

    return librosa.resample(x, orig_sr=SR, target_sr=TOKEN_SR)


def featurize(s3gen, clips):
    """Per clip: speech tokens (25/s), mel (50/s, 80 bins) and the frozen
    encoder output mu that the decoder is conditioned on."""
    import torch

    out = []
    with torch.inference_mode():
        for x in clips:
            x = x[: len(x) // 960 * 960]  # whole 40 ms token frames
            w16 = torch.from_numpy(to16k(x)).float()[None]
            tok, _ = s3gen.tokenizer(w16)
            mel = s3gen.mel_extractor(torch.from_numpy(x).float()[None])  # (1, 80, T)
            n = min(tok.shape[1], mel.shape[2] // 2)
            tok, mel = tok[:, :n], mel[:, :, : 2 * n]
            flow = s3gen.flow
            emb = flow.input_embedding(tok.long())
            h, _ = flow.encoder(emb, torch.tensor([n]))
            mu = flow.encoder_proj(h).transpose(1, 2)[:, :, : 2 * n]  # (1, 80, 2n)
            out.append({"mel": mel[0].clone(), "mu": mu[0].clone()})
    return out


def embeddings(s3gen, ve, clips):
    """Speaker embeddings per clip: S3Gen x-vector (CAMPPlus) and T3 voice
    encoder. Returns (xvecs (N,192), ves (N,256))."""
    import torch

    xs, vs = [], []
    with torch.inference_mode():
        for x in clips:
            w16 = to16k(x)
            xs.append(s3gen.speaker_encoder.inference(torch.from_numpy(w16).float()[None])[0])
            vs.append(torch.from_numpy(ve.embeds_from_wavs([w16], sample_rate=TOKEN_SR))[0])
    return torch.stack(xs), torch.stack(vs)


def cosine(a, b):
    import torch.nn.functional as F

    return F.cosine_similarity(a, b, dim=-1)


# ---------------------------------------------------------------- training

def flow_loss(s3gen, mel, mu, xvec, t, z, prompt, cfg_drop):
    """Conditional flow-matching loss of the decoder on (B, 80, T) mels.
    prompt: frames per item given as the in-context condition (not scored).
    Frames of digital silence are not scored either: many recordings pass a
    noise gate (16% exact zeros in a typical screen recording), and learning
    to cut the sound dead between words would make the voice choppier."""
    import torch
    import torch.nn.functional as F

    flow = s3gen.flow
    dec = flow.decoder
    B, _, T = mel.shape
    spks = flow.spk_embed_affine_layer(F.normalize(xvec, dim=1)).expand(B, -1)
    cond = torch.zeros_like(mel)
    score = (mel.amax(dim=1, keepdim=True) > GATED).float()
    for i, p in enumerate(prompt):
        cond[i, :, :p] = mel[i, :, :p]
        score[i, :, :p] = 0
    t3 = t.view(B, 1, 1)
    y = (1 - (1 - dec.sigma_min) * t3) * z + t3 * mel
    u = mel - (1 - dec.sigma_min) * z
    keep = (~cfg_drop).float()
    mask = torch.ones(B, 1, T)
    pred = dec.estimator(y, mask, mu * keep.view(B, 1, 1), t,
                         spks * keep.view(B, 1), cond * keep.view(B, 1, 1))
    err = ((pred - u) ** 2) * score
    return err.sum() / (score.sum().clamp(min=1) * mel.shape[1])


class Batches:
    """Random crops of the training phrases, in batches of similar size."""

    def __init__(self, feats, crop_frames=240, batch=4, seed=0):
        self.f, self.crop, self.batch = feats, crop_frames, batch
        self.rng = random.Random(seed)

    def next(self):
        import torch

        items = [self.rng.choice(self.f) for _ in range(self.batch)]
        T = min(self.crop, min(it["mel"].shape[1] for it in items))
        T -= T % 2
        mels, mus = [], []
        for it in items:
            s = self.rng.randrange(0, it["mel"].shape[1] - T + 1)
            mels.append(it["mel"][:, s : s + T])
            mus.append(it["mu"][:, s : s + T])
        B = len(items)
        t = torch.rand(B)
        t = 1 - torch.cos(t * 0.5 * math.pi)  # cosine schedule, as in pre-training
        prompt = [self.rng.randint(0, int(0.3 * T)) if self.rng.random() < 0.5 else 0
                  for _ in range(B)]
        drop = torch.rand(B) < 0.2  # keep the unconditional (CFG) branch trained
        return torch.stack(mels), torch.stack(mus), t, torch.randn(B, 80, T), prompt, drop


def held_out_loss(s3gen, val, xvec) -> float:
    """Fixed noise, times and prompts, so two evaluations compare exactly."""
    import torch

    g = torch.Generator().manual_seed(1234)
    total, n = 0.0, 0
    with torch.no_grad():
        for it in val:
            mel, mu = it["mel"][None, :, :VAL_FRAMES], it["mu"][None, :, :VAL_FRAMES]
            T = mel.shape[2]
            for tv in (0.2, 0.45, 0.7, 0.9):
                z = torch.randn(1, 80, T, generator=g)
                total += float(flow_loss(s3gen, mel, mu, xvec, torch.tensor([tv]), z,
                                         [int(0.2 * T)], torch.tensor([False])))
                n += 1
    return total / max(n, 1)


def prepare(ref_wav: str, sources: list, log=print) -> dict:
    """Phrases of the voice, filtered to its main speaker, as model features,
    split into training and held-out phrases."""
    import torch

    t_start = time.time()
    from voice_clone import decode  # same ffmpeg reader as 'add'
    ref = decode(ref_wav)
    target = speech_rms(ref) or 0.1
    clips, spans = [], []
    for si, x in enumerate(sources):
        for a, b in phrases(x):
            c = x[a:b].copy()
            if (np.abs(c) > 0.99).mean() > 0.001:
                continue  # distorted
            r = speech_rms(c)
            if r > 0:
                clips.append(np.clip(c * (target / r), -1, 1).astype(np.float32))
                spans.append((si, a, b))
    if len(clips) < 6:
        raise SystemExit(f"voice-clone: only {len(clips)} usable phrases of speech found; "
                         "at least a minute of clear speech is needed (2-10 minutes is best)")
    log(f"found {len(clips)} phrases, {sum(map(len, clips)) / SR / 60:.1f} min of speech")

    s3gen, ve = load_parts()
    log(f"model loaded ({time.time() - t_start:.0f} s)")

    # Keep the phrases of the main speaker: another voice, music or a TV in
    # the background gives an x-vector far from the rest.
    xvs, ves = embeddings(s3gen, ve, clips)
    centre = torch.nn.functional.normalize(xvs.mean(0), dim=0)
    sim = cosine(xvs, centre[None])
    keep = (sim > max(0.5, float(sim.median()) - 0.15)).tolist()
    dropped = len(clips) - sum(keep)
    clips = [c for c, k in zip(clips, keep) if k]
    spans = [s for s, k in zip(spans, keep) if k]
    xvs, ves = xvs[torch.tensor(keep)], ves[torch.tensor(keep)]
    if dropped:
        log(f"left out {dropped} phrase(s) that sound like another voice or noise")
    xvec = xvs.mean(0, keepdim=True)
    ve_mean = torch.nn.functional.normalize(ves.mean(0), dim=0)

    feats = featurize(s3gen, clips)
    every = max(len(feats) // 8, 3)  # ~12% held out, spread over the recording
    held = set(list(range(every // 2, len(feats), every))[:8])
    val = [f for i, f in enumerate(feats) if i in held]
    tr = [f for i, f in enumerate(feats) if i not in held]
    speech_min = sum(f["mel"].shape[1] for f in tr) / 50 / 60
    log(f"training on {len(tr)} phrases ({speech_min:.1f} min), checking on {len(val)}")
    return {"s3gen": s3gen, "tr": tr, "val": val, "xvec": xvec, "ve": ve_mean,
            "minutes": speech_min, "held_out": [spans[i] for i in sorted(held)],
            "t_start": t_start}


def fit(d: dict, minutes: float, lr: float = LR, where=None, crop=240, batch=4, log=print):
    """Train LoRA layers for about `minutes`; keep the step that does best
    on the held-out phrases. Returns (lora, best state, before, best, step)."""
    import torch

    s3gen, tr, val, xvec = d["s3gen"], d["tr"], d["val"], d["xvec"]
    torch.manual_seed(0)
    for p in s3gen.parameters():
        p.requires_grad_(False)
    lora = LoRA(s3gen, where=where)
    lora.attach()
    base = held_out_loss(s3gen, val, xvec)
    best, best_state, best_step = base, lora.state(), 0
    log(f"held-out loss before training: {base:.4f}")

    opt = torch.optim.AdamW(lora.parameters(), lr=lr, weight_decay=0.0)
    batches = Batches(tr, crop_frames=crop, batch=batch)
    budget = minutes * 60
    t_train = time.time()
    step, since_check, stale, run = 0, time.time(), 0, []
    check_every = max(60.0, budget / 6)  # a check costs ~10 s
    while time.time() - t_train < budget:
        step += 1
        warm = min(1.0, step / 5)
        for g in opt.param_groups:
            g["lr"] = lr * warm
        mel, mu, t, z, prompt, drop = batches.next()
        loss = flow_loss(s3gen, mel, mu, xvec, t, z, prompt, drop)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(lora.parameters(), 1.0)
        opt.step()
        run.append(float(loss))
        if time.time() - since_check >= check_every or time.time() - t_train >= budget:
            v = held_out_loss(s3gen, val, xvec)
            mark = ""
            if v < best:
                best, best_state, best_step, stale, mark = v, lora.state(), step, 0, "  (best)"
            else:
                stale += 1
            left = max(0, budget - (time.time() - t_train))
            log(f"step {step}: train {np.mean(run):.4f}, held-out {v:.4f}{mark}, "
                f"{left / 60:.1f} min left")
            run, since_check = [], time.time()
            if stale >= 3:
                log("held-out loss stopped improving; stopping early")
                break
    lora.detach()
    return lora, best_state, base, best, best_step


def train(ref_wav: str, sources: list, minutes: float = 5.0, threads: int = 0,
          lr: float = LR, log=print) -> dict:
    """Train on the speech in sources (24 kHz float arrays) for about
    `minutes` of wall time; save ref/NAME.tune.pt next to the voice."""
    import torch

    from voice_clone import THREADS
    torch.set_num_threads(threads or THREADS)
    d = prepare(ref_wav, sources, log)
    t_start = d["t_start"]
    lora, best_state, base, best, best_step = fit(d, minutes, lr, log=log)
    gain = (base - best) / base if base > 0 else 0.0
    tune = {
        "format": FORMAT, "rank": lora.rank, "scale": lora.scale,
        "lora": {n: (a.half(), b.half()) for n, (a, b) in best_state.items()} if best_step else {},
        "xvector": d["xvec"].float(), "ve": d["ve"].float(),
        "minutes": d["minutes"], "phrases": len(d["tr"]), "steps": best_step,
        "val_before": base, "val_after": best, "val_gain": gain if best_step else 0.0,
        "trained": time.strftime("%Y-%m-%d %H:%M"),
        "held_out": d["held_out"],  # (source, start, end) in samples, for checking
    }
    torch.save(tune, tune_path(ref_wav))
    if best_step:
        log(f"held-out loss {base:.4f} -> {best:.4f} ({gain:.1%} lower) at step {best_step}")
    else:
        log("training did not beat the original weights; only the averaged voice "
            "embeddings are kept")
    log(f"done in {(time.time() - t_start) / 60:.1f} min")
    return tune
