#!/usr/bin/env python3
"""voice-clone: speak any text in the voice of a reference recording (Chatterbox, CPU)."""
import argparse
import os
import re
import shutil
import subprocess
import sys
import time
import unicodedata
import wave
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
REF_DIR = os.path.join(HERE, "ref")
DEFAULT_FILE = os.path.join(REF_DIR, ".default")
SR = 24000
FRAME = 0.05  # seconds per analysis frame
COMMANDS = {"say", "add", "train", "breaths", "list", "ls", "remove", "rm", "default", "rename",
            "mv"}

def physical_cores() -> int:
    """CPU cores, not hyper-threads: two threads on one core only fight over
    it (i5-1145G7, 4 cores/8 threads: a sentence took 53 s with 4 threads,
    65 s with 6, 64 s with 8)."""
    try:
        with open("/proc/cpuinfo", encoding="ascii", errors="replace") as f:
            blocks = [dict((k.strip(), v.strip()) for k, v in
                           (ln.split(":", 1) for ln in b.splitlines() if ":" in ln))
                      for b in f.read().split("\n\n")]
        n = len({(b.get("physical id"), b.get("core id")) for b in blocks if "core id" in b})
    except OSError:
        n = 0
    return n or max(1, (os.cpu_count() or 2) // 2)


# PyTorch uses every thread by default; on hybrid Intel CPUs the slow low-power
# cores hold every step back (Core Ultra 7 255H: 38 s for a sentence with all
# 16 threads, 17 s with 6), and hyper-threads share a core (see above).
THREADS = int(os.environ.get("VOICE_CLONE_THREADS") or 0) or min(physical_cores(), 6)
TARGET_DB = -20.0  # output loudness: RMS of the voiced parts, dBFS
REF_SECONDS = 10.0  # the model only uses the first 10 s of a reference
FORMATS = {  # output extension -> ffmpeg encoder options
    ".wav": [],
    ".mp3": ["-c:a", "libmp3lame", "-q:a", "2"],
    # Opus, not Vorbis: WhatsApp and other messengers reject Ogg Vorbis files
    ".ogg": ["-c:a", "libopus", "-b:a", "96k"],
    ".opus": ["-c:a", "libopus", "-b:a", "96k"],
    ".flac": ["-c:a", "flac"],
    ".m4a": ["-c:a", "aac", "-b:a", "160k"],
}

# Chatterbox models (Resemble AI, MIT): name -> (Hugging Face repo, the files
# it loads, what it is). Each is ~3 GB, downloaded the first time it is used.
MODELS = {
    "multilingual": ("ResembleAI/chatterbox",
                     ["ve.pt", "t3_mtl23ls_v2.safetensors", "s3gen.pt",
                      "grapheme_mtl_merged_expanded_v1.json", "conds.pt", "Cangjie5_TC.json"],
                     "23 languages"),
    "v3": ("ResembleAI/chatterbox",
           ["ve.pt", "t3_mtl23ls_v3.safetensors", "s3gen.pt",
            "grapheme_mtl_merged_expanded_v1.json", "conds.pt", "Cangjie5_TC.json"],
           "23 languages, newer"),
    "english": ("ResembleAI/chatterbox",
                ["ve.safetensors", "t3_cfg.safetensors", "s3gen.safetensors", "tokenizer.json",
                 "conds.pt"],
                "English only: the original Chatterbox"),
    "turbo": ("ResembleAI/chatterbox-turbo",
              ["ve.safetensors", "t3_turbo_v1.safetensors", "s3gen_meanflow.safetensors",
               "added_tokens.json", "merges.txt", "special_tokens_map.json",
               "tokenizer_config.json", "vocab.json", "conds.pt"],
              "English only, fastest; reads [laugh] [sigh] ... tags"),
}
MULTILINGUAL = {"multilingual", "v3"}
ENGLISH_ONLY = {"english", "turbo"}
TURBO_MIN_REF = 5.1  # Turbo refuses a voice of 5 s or less


def model_dir(name: str = "multilingual") -> str | None:
    """Folder with all the files of a model in the Hugging Face cache, or None."""
    import glob

    hub = os.environ.get("HF_HUB_CACHE") or os.path.join(
        os.environ.get("HF_HOME") or os.path.join(
            os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache"), "huggingface"),
        "hub")
    repo, files, _ = MODELS[name]
    snaps = glob.glob(os.path.join(hub, "models--" + repo.replace("/", "--"), "snapshots", "*"))
    return next((snap for snap in sorted(snaps, key=os.path.getmtime, reverse=True)
                 if all(os.path.exists(os.path.join(snap, f)) for f in files)), None)


def model_cached(name: str = "multilingual") -> bool:
    return model_dir(name) is not None


def download_model(name: str) -> str:
    """Fetch only the files the model loads (the Turbo repo has 1 GB more)."""
    from huggingface_hub import hf_hub_download

    repo, files, _ = MODELS[name]
    return os.path.dirname([hf_hub_download(repo_id=repo, filename=f) for f in files][-1])


def load_model(name: str, path: str):
    if name == "english":
        from chatterbox.tts import ChatterboxTTS as Model
    elif name == "turbo":
        from chatterbox.tts_turbo import ChatterboxTurboTTS as Model
    else:
        import chatterbox.mtl_tts as mtl
        Model = mtl.ChatterboxMultilingualTTS
        if name == "v3":  # chatterbox-tts 0.1.7 is older than v3 and names the v2 file itself
            read = mtl.load_safetensors
            mtl.load_safetensors = lambda f: read(os.path.join(path, MODELS[name][1][1]))
            try:
                return Model.from_local(path, "cpu")
            finally:
                mtl.load_safetensors = read
    return Model.from_local(path, "cpu")


LANGS = {
    "ar": "Arabic", "da": "Danish", "de": "German", "el": "Greek", "en": "English",
    "es": "Spanish", "fi": "Finnish", "fr": "French", "he": "Hebrew", "hi": "Hindi",
    "it": "Italian", "ja": "Japanese", "ko": "Korean", "ms": "Malay", "nl": "Dutch",
    "no": "Norwegian", "pl": "Polish", "pt": "Portuguese", "ru": "Russian", "sv": "Swedish",
    "sw": "Swahili", "tr": "Turkish", "zh": "Chinese",
}


def tell(msg: str, stream=None) -> None:
    """print() that never stops the work: the terminal or window that started
    it may be gone (Ctrl+C while closing it) and the result still gets saved."""
    try:
        print(msg, file=stream or sys.stderr, flush=True)
    except OSError:
        pass


def fail(msg: str, code: int = 1) -> int:
    print(f"voice-clone: {msg}", file=sys.stderr)
    return code


# ---------------------------------------------------------------- voice library

def ref_path(name: str) -> str:
    return os.path.join(REF_DIR, name + ".wav")


def tune_file(name: str) -> str:
    """What 'train' learned about a saved voice (see tune.py)."""
    return os.path.join(REF_DIR, name + ".tune.pt")


def breaths_file(name: str) -> str:
    """Breaths taken out of a saved voice's recordings (see breath.py)."""
    return os.path.join(REF_DIR, name + ".breaths.wav")


def voice_files(name: str) -> list[str]:
    """What is kept next to a saved voice's clip."""
    return [tune_file(name), breaths_file(name)]


def saved_name(name: str) -> str:
    """A saved voice's name as typed ('anna' or 'anna.wav'); never a path
    out of the library."""
    name = name[:-4] if name.endswith(".wav") else name
    return name if name and "/" not in name and not name.startswith(".") else "\0"


def list_refs() -> list[str]:
    try:
        return sorted(f[:-4] for f in os.listdir(REF_DIR)
                      if f.endswith(".wav") and not f.endswith(".breaths.wav"))
    except FileNotFoundError:
        return []


def get_default() -> str | None:
    try:
        with open(DEFAULT_FILE, encoding="utf-8") as f:
            name = f.read().strip()
        if name and os.path.isfile(ref_path(name)):
            return name
    except FileNotFoundError:
        pass
    refs = list_refs()
    return refs[0] if refs else None


def set_default(name: str) -> None:
    os.makedirs(REF_DIR, exist_ok=True)
    with open(DEFAULT_FILE, "w", encoding="utf-8") as f:
        f.write(name + "\n")


def resolve_ref(ref: str) -> str | None:
    p = os.path.expanduser(ref)
    if os.path.isfile(p):
        return p
    name = ref[:-4] if ref.endswith(".wav") else ref
    return ref_path(name) if os.path.isfile(ref_path(name)) else None


def in_library(path: str) -> bool:
    return os.path.dirname(os.path.realpath(path)) == os.path.realpath(REF_DIR)


def wav_seconds(path: str) -> float:
    try:
        with wave.open(path) as w:
            return w.getnframes() / w.getframerate()
    except (wave.Error, EOFError, OSError):  # float or 24-bit wav copied in by hand, or gone
        try:
            r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                                "-of", "csv=p=0", path], capture_output=True, text=True)
            return float(r.stdout.strip())
        except (OSError, ValueError):
            return 0.0


def slugify(text: str) -> str:
    s = text.translate(str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU")).lower()
    return re.sub(r"[^a-z0-9]+", "-", s).strip("-") or "voice"


# ---------------------------------------------------------------- audio helpers

def decode(path: str):
    import numpy as np

    r = subprocess.run(  # absolute: "12:30 kayit.wav" is not an ffmpeg protocol
        ["ffmpeg", "-v", "error", "-nostdin", "-i", os.path.abspath(path), "-vn", "-ac", "1",
         "-ar", str(SR), "-f", "f32le", "-"],
        capture_output=True,
    )
    if r.returncode != 0 or not r.stdout:
        why = r.stderr.decode(errors="replace").strip().splitlines()
        raise SystemExit(f"voice-clone: cannot read audio from {path}"
                         + (f": {why[-1]}" if why else " (no audio stream)"))
    return np.frombuffer(r.stdout, dtype=np.float32).copy()


def frame_db(x, frame: float = FRAME):
    import numpy as np

    n = int(SR * frame)
    k = len(x) // n
    if k == 0:
        return np.array([-120.0])
    f = x[: k * n].reshape(k, n).astype(np.float64)
    return 20 * np.log10(np.maximum(np.sqrt((f ** 2).mean(axis=1)), 1e-6))


def pick_window(db, length: float, start: float | None) -> tuple[int, int]:
    """Frames [s, e) of the cleanest ~length seconds of speech, cut at pauses."""
    import numpy as np

    n = len(db)
    # pause: 25 dB under the loud parts of the speech (a noise floor counts too)
    quiet = db < (np.percentile(db, 95) - 25)
    L = int(round(length / FRAME))

    if start is not None:
        s = min(int(start / FRAME), max(n - 1, 0))
        e = min(n, s + L)
    elif n <= L + int(0.5 / FRAME):  # about the clip length already: keep all of it
        s, e = 0, n
    else:
        # candidate starts: pauses right before speech resumes (never mid-word)
        starts = [0] + [i for i in range(n - 1) if quiet[i] and not quiet[i + 1]]
        best = None
        for c in starts:
            if c + L > n:
                break
            # Speech rises and falls by 25+ dB from syllable to pause; steady
            # noise, hum or music under the voice keeps the level flat.
            w = db[c : c + L]
            spread = float(np.percentile(w, 90) - np.percentile(w, 10))
            score = (1.0 - quiet[c : c + L].mean()) * min(spread / 25.0, 1.0)
            if best is None or score > best[0] + 0.02:  # prefer earlier on near-ties
                best = (score, c)
        s = best[1] if best else n - L
        e = s + L
        # end inside a pause, at most at the target length (the model ignores more)
        lo, hi = max(s + int(5 / FRAME), e - int(2 / FRAME)), min(n, e + 1)
        pauses = [i for i in range(lo, hi) if quiet[i]]
        if pauses:
            e = min(pauses, key=lambda i: abs(i - (s + L))) + 1

    # trim silence at both edges, keep 0.1 s of air
    voiced = np.flatnonzero(~quiet[s:e])
    if voiced.size:
        e = min(e, s + voiced[-1] + 3)
        s = max(s, s + voiced[0] - 2)
    return s, e


def write_wav(path: str, x) -> None:
    import numpy as np

    fade = int(SR * 0.02)
    x = x.copy()
    if len(x) > 2 * fade:
        ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
        x[:fade] *= ramp
        x[-fade:] *= ramp[::-1]
    pcm = (np.clip(x, -1.0, 1.0) * 32767).astype("<i2")
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())


QUALITY = {  # flag -> (short label for 'list', note for 'add')
    "clean": ("clean", "clean"),
    "noise": ("some noise", "some background noise (usually fine)"),
    "noisy": ("noisy", "noisy: the clone may copy the noise; a cleaner recording works better"),
    "short": ("short", "short: 10+ seconds of speech gives a closer match"),
    "clipping": ("clipping", "distorted (clipping): the recording is too loud"),
}


def quality_flags(clip, db) -> list[str]:
    import numpy as np

    floor = float(np.percentile(db, 5))
    flags = ["clean" if floor < -55 else "noise" if floor < -35 else "noisy"]
    if len(clip) / SR < 6:
        flags.append("short")
    if (np.abs(clip) > 0.99).mean() > 0.001:
        flags.append("clipping")
    return flags


def quality_notes(clip, db) -> list[str]:
    return [QUALITY[f][1] for f in quality_flags(clip, db)]


# ---------------------------------------------------------------- commands

def cmd_add(a) -> int:
    src = os.path.expanduser(a.file)
    if not os.path.isfile(src):
        return fail(f"file not found: {a.file}")
    name = slugify(a.name or os.path.splitext(os.path.basename(src))[0])
    dest = ref_path(name)
    if os.path.exists(dest) and not a.force:
        return fail(f"a voice named '{name}' already exists. "
                    f"Give another name, or add --force to replace it.")

    x = decode(src)
    total = len(x) / SR
    if total < 3:
        return fail(f"recording is only {total:.1f} s; at least 3 s (ideally 10-15 s) is needed")
    db = frame_db(x)
    if a.length is not None and not a.length > 0:  # also catches nan
        return fail("--length must be a number of seconds (5-10)")
    length = min(max(a.length or REF_SECONDS, 5.0), REF_SECONDS)
    if a.start is not None and not 0 <= a.start <= total - 3:
        return fail(f"--start {a.start:g} leaves less than 3 s of the recording "
                    f"(it is {total:.1f} s long)")
    s, e = pick_window(db, length, a.start)
    clip = x[int(s * FRAME * SR) : int(e * FRAME * SR)]

    os.makedirs(REF_DIR, exist_ok=True)
    write_wav(dest, clip)
    for f in voice_files(name):  # learned from the voice this one replaces
        if os.path.exists(f):
            os.remove(f)
    if a.default:
        set_default(name)

    print(f"Added voice '{name}': {len(clip) / SR:.1f} s "
          f"(from {s * FRAME:.1f}-{e * FRAME:.1f} s of {total:.1f} s)")
    print("Quality: " + "; ".join(quality_notes(clip, db[s:e])))
    print(breaths_note(keep_breaths(name, [x])))
    if get_default() == name:
        print("This is the default voice.")
    print(f'Try it:  voice-clone -r {name} -p "Hello, this is my new voice."')
    return 0


def keep_breaths(name: str, sources: list, only_if_more: bool = False) -> int:
    """Find the voice's breaths in its recordings (decoded audio) and keep
    them as ref/NAME.breaths.wav -> how many. With only_if_more, breaths it
    already has are kept unless more are found."""
    from breath import LIMIT, find_breaths, load_bank, save_bank

    each = max(LIMIT // max(len(sources), 1), 6)
    found = [c for x in sources for c in find_breaths(x, each)][:LIMIT]
    path = breaths_file(name)
    have = len(load_bank(path)) if only_if_more else 0
    if have and len(found) <= have:
        return -have
    if found:
        save_bank(path, found)
    elif os.path.exists(path):
        os.remove(path)
    return len(found)


def breaths_note(n: int) -> str:
    if n > 0:
        return f"Breaths: {n} found in the recording, used between sentences"
    if n < 0:
        return f"Breaths: kept the {-n} it already had (not more found here)"
    return ("Breaths: none clear enough in the recording; synthetic ones are used "
            "(voice-clone breaths NAME FILE tries another recording)")


def cmd_breaths(a) -> int:
    name = saved_name(a.name)
    if not os.path.isfile(ref_path(name)):
        return fail(f"no voice named '{a.name}'. Saved voices: {', '.join(list_refs()) or '-'}")
    files = [os.path.expanduser(f) for f in a.files]
    for f in files:
        if not os.path.isfile(f):
            return fail(f"file not found: {f}")
    n = keep_breaths(name, [decode(f) for f in files])
    print(breaths_note(n))
    if n:
        print(f"Listen to them: {breaths_file(name).replace(os.path.expanduser('~'), '~', 1)}")
    return 0


def cmd_list(a) -> int:
    refs = list_refs()
    if not refs:
        print("No voices yet. Add one:  voice-clone add FILE")
        return 0
    default = get_default()
    rows = []
    for r in refs:
        try:
            x = decode(ref_path(r))
            label = ", ".join(QUALITY[f][0] for f in quality_flags(x, frame_db(x)))
            secs = len(x) / SR
        except (SystemExit, OSError):  # unreadable file, or no ffmpeg
            label, secs = "unreadable", wav_seconds(ref_path(r))
        if os.path.exists(tune_file(r)):
            label += ", trained"
        rows.append((r, secs, label))
    w = max(len(r) for r in refs)
    lw = max(len(label) for _, _, label in rows)
    for r, secs, label in rows:
        mark = "  (default)" if r == default else ""
        print(f"{r:<{w}}  {secs:5.1f} s  {label:<{lw}}{mark}".rstrip())
    return 0


def cmd_remove(a) -> int:
    rc = 0
    default = get_default()
    removed = []
    for typed in a.names:
        name = saved_name(typed)
        if not os.path.isfile(ref_path(name)):
            rc = fail(f"no voice named '{typed}'")
            continue
        os.remove(ref_path(name))
        for f in voice_files(name):
            if os.path.exists(f):
                os.remove(f)
        if name == default and os.path.exists(DEFAULT_FILE):
            os.remove(DEFAULT_FILE)
        removed.append(name)
        print(f"Removed '{name}'.")
    new_default = get_default()
    if default in removed and new_default:
        print(f"Default voice is now '{new_default}'.")
    return rc


def cmd_rename(a) -> int:
    old = saved_name(a.old)
    new = slugify(a.new[:-4] if a.new.endswith(".wav") else a.new)
    if not os.path.isfile(ref_path(old)):
        return fail(f"no voice named '{a.old}'. Saved voices: {', '.join(list_refs()) or '-'}")
    if new == old:
        print(f"'{old}' already has that name.")
        return 0
    if os.path.exists(ref_path(new)) and not a.force:
        return fail(f"a voice named '{new}' already exists. "
                    f"Give another name, or add --force to replace it.")
    was_default = get_default() == old
    os.replace(ref_path(old), ref_path(new))
    for f_old, f_new in zip(voice_files(old), voice_files(new)):
        if os.path.exists(f_old):
            os.replace(f_old, f_new)
        elif os.path.exists(f_new):  # --force over a trained voice
            os.remove(f_new)
    if was_default:
        set_default(new)
    print(f"Renamed '{old}' to '{new}'." + (" It is still the default voice." if was_default else ""))
    return 0


def cmd_default(a) -> int:
    if not a.name:
        d = get_default()
        print(d or "No voices yet. Add one:  voice-clone add FILE")
        return 0
    name = saved_name(a.name)
    if not os.path.isfile(ref_path(name)):
        return fail(f"no voice named '{a.name}'. Saved voices: {', '.join(list_refs()) or '-'}")
    set_default(name)
    print(f"Default voice is now '{name}'.")
    return 0


# ---------------------------------------------------------------- clean joins
#
# Chatterbox often keeps going after the sentence is over: a murmur, or a
# pause and then breath, hiss or babble (sometimes louder than the speech).
# Each sentence is generated on its own, and the model's text alignment
# says when it finished reading (measured: real speech ends within ~0.12 s
# of that point), so the tail is cut at the first lasting drop there.

CPS = 16.0         # typical characters per second of generated speech (Latin letters)
CF = 0.01          # 10 ms analysis frames
TAIL_GAP = 0.3     # silence that can precede a tail artifact
MAX_PAUSE = 0.6    # pauses inside a sentence longer than this ...
KEEP_PAUSE = 0.35  # ... are shortened to this


# Words that end with a period without ending the sentence (lower case).
ABBREVIATIONS = {
    "dr", "doç", "prof", "av", "sn", "sayın", "bkz", "vb", "vs", "vd", "yrd", "öğr", "gör",
    "örn", "mah", "cad", "sok", "apt", "bşk", "müd", "ltd", "şti", "a.ş", "yy",
    "mr", "mrs", "ms", "jr", "sr", "st", "vol", "fig", "e.g", "i.e", "inc", "co", "approx",
}
NUMBER_PREFIXES = {"no", "nr", "tel"}  # "No. 5", "Tel. 0212 ..."
# ... but these are also verbs/nouns ("Bekle ve gör.", "İçeri sok."): only
# the capitalized abbreviation ("Öğr. Gör.", "Sok.", "Av.") keeps a sentence open
CAPITAL_ONLY = {"gör", "sok", "av"}


def tr_lower(s: str) -> str:
    return s.replace("İ", "i").replace("I", "ı").lower()


def is_sentence_end(before: str, after: str) -> bool:
    """Does the period/!/? at the end of `before` end a sentence, given the
    word that follows (`after`)?"""
    nxt = after[:1]
    run = before[len(before.rstrip(".!?…")):]
    if ("…" in run or "..." in run) and nxt.islower():
        return False  # "Ve... sonra" continues
    if not before.endswith("."):
        return True  # ! ? always do
    if re.fullmatch(r"\s*\d+\.", before):
        return False  # a bare number can't be a sentence: "1. Dünya Savaşı"
    typed = (before.rstrip(".").rsplit(None, 1)[-1] if before.strip(". ") else "")
    typed = typed.lstrip("\"'([«“")
    word = tr_lower(typed)
    if word in ABBREVIATIONS and (word not in CAPITAL_ONLY or typed[:1].isupper()):
        return False
    if word in NUMBER_PREFIXES and nxt.isdigit():
        return False
    if len(word) == 1 and typed.isupper():  # initial: "M. Kemal" (not "Evet, o. Sonra")
        return False
    if word.isdigit() and nxt.islower():  # ordinal: "3. sınıf"
        return False
    return True


BULLET = re.compile(r"^[-*•·–—]\s+")
# a line that ends with one of these goes on in the next line, it is no heading
CONTINUES = {"ve", "ile", "ama", "fakat", "ancak", "veya", "ya", "de", "da", "ki", "için",
             "gibi", "kadar", "çok", "en", "daha", "her", "bu", "şu", "o",
             "and", "or", "but", "the", "a", "an", "of", "to", "in", "on", "with", "for"}
INVISIBLE = dict.fromkeys(map(ord, "\u00ad\u200b\u2060\ufeff"))  # soft hyphen, zero-width
ENGLISH = {"the", "and", "is", "are", "you", "your", "to", "of", "it", "this", "that",
           "with", "for", "have", "has", "was", "be", "will", "not", "my", "we", "on"}


def clean_input(text: str) -> str:
    """Text pasted from web pages or PDFs: invisible characters (the model has
    tokens for them, inside words) and words hyphenated at a line end."""
    import unicodedata

    text = unicodedata.normalize("NFC", text).translate(INVISIBLE)
    return re.sub(r"(?<=[^\W\d_])-[ \t]*\r?\n[ \t]*(?=[^\W\d_A-ZÇĞİÖŞÜ])", "", text)


def looks_english(text: str) -> bool:
    if re.search(r"[çğıöşüÇĞİÖŞÜ]", text):
        return False
    words = re.findall(r"[A-Za-z']+", text.lower())
    hits = sum(w in ENGLISH for w in words)
    return hits >= 2 and hits >= 0.2 * len(words)


def text_blocks(text: str) -> list[str]:
    """Parts of the text that must not run into each other: paragraphs
    (blank line), and a short line without end punctuation before a line
    that starts a new thought (a heading, a list item). The lines of a
    wrapped paragraph are joined."""
    lines = [BULLET.sub("", ln.strip()) for ln in text.splitlines()]
    starts_item = [bool(BULLET.match(ln.strip())) for ln in text.splitlines()]
    blocks, cur = [], []
    for i, ln in enumerate(lines):
        if not ln:
            if cur:
                blocks.append(" ".join(cur))
                cur = []
            continue
        cur.append(ln)
        nxt = lines[i + 1] if i + 1 < len(lines) else ""
        if not nxt:
            continue
        heading = (len(ln) < 60 and not ln.endswith((",", ";", "-", "("))
                   and not (ln.rsplit(None, 1)[-1].islower()
                            and ln.rsplit(None, 1)[-1] in CONTINUES)
                   and (nxt[0].isupper() or nxt[0].isdigit()))
        if heading or starts_item[i + 1]:
            blocks.append(" ".join(cur))
            cur = []
    if cur:
        blocks.append(" ".join(cur))
    return blocks


HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
KANA_HANGUL = re.compile(r"[\u3040-\u30ff\u1100-\u11ff\u3130-\u318f\uac00-\ud7af]")


def speech_len(text: str) -> int:
    """Characters weighted by how long they take to say, in Latin letters: a
    Chinese character is a syllable (~3 letters), kana and Hangul ~2 (measured)."""
    return len(text) + 2 * len(HAN.findall(text)) + len(KANA_HANGUL.findall(text))


MID, SENTENCE, PARAGRAPH = 0, 1, 2  # where a chunk ends (split_text)


def split_text(text: str, limit: int = 220) -> list[tuple[str, int]]:
    """Sentences generated one by one, each flagged with where it ends: MID
    (a long sentence broken up), SENTENCE, or PARAGRAPH (also a heading or
    list item); the flag is true for both sentence ends. Abbreviations,
    initials and ordinals don't end a sentence; very long sentences (over
    `limit`, in speech_len) are broken at a comma, else at a space, else hard."""
    sentences = []
    for block in text_blocks(text):
        block = re.sub(r"\s+", " ", block).strip()
        start = 0
        for m in re.finditer(r"[.!?…]+(?=\s)|[。！？]+", block):  # 。 needs no space
            if is_sentence_end(block[start : m.end()], block[m.end() :].lstrip()):
                sentences.append((block[start : m.end()], SENTENCE))
                start = m.end()
        sentences.append((block[start:], PARAGRAPH))

    chunks: list[tuple[str, int]] = []
    for p, end in ((s.strip(), e) for s, e in sentences):
        while speech_len(p) > limit:
            room, n = len(p), 0
            for i, ch in enumerate(p):  # the characters that fit in the limit
                n += speech_len(ch)
                if n > limit:
                    room = i
                    break
            cut = max(p.rfind(c, 0, room) for c in ",;，、；")
            if cut <= room // 5:
                cut = p.rfind(" ", 0, room)
            if cut <= 0:  # no comma or space at all (e.g. a long link)
                cut = room - 1
            chunks.append((p[: cut + 1].strip(), MID))
            p = p[cut + 1 :].strip()
        if p:
            chunks.append((p, end))
        elif end == PARAGRAPH and chunks:  # "...": the paragraph still ends here
            chunks[-1] = (chunks[-1][0], PARAGRAPH)
    # nothing to say in a chunk of only punctuation ("...", "!!")
    out = []
    for c, e in chunks:
        if any(ch.isalnum() for ch in c):
            out.append((c, e))
        elif out and e == PARAGRAPH:
            out[-1] = (out[-1][0], PARAGRAPH)
    return out


GROUP_LIMIT = 150  # speech_len of consecutive sentences said in one go


def group_sentences(chunks: list, limit: int = GROUP_LIMIT) -> list:
    """Consecutive sentences of one paragraph said in one generation, up to
    `limit`. A sentence generated on its own starts from the same neutral
    state every time: measured, the median pitch of generated sentences
    varied half as much as in real speech (0.26 vs 0.56 semitones) and every
    one fell the same way at its end, the sing-song of a machine reading
    sentence by sentence. Said together, the model links them the way a
    speaker does, pause included (Chatterbox-TTS-Extended batches sentences
    for the same reason). Pieces of a broken-up long sentence stay alone."""
    out: list = []
    for c, e in chunks:
        if (out and out[-1][1] == SENTENCE and e != MID
                and speech_len(out[-1][0]) + 1 + speech_len(c) <= limit):
            out[-1] = (out[-1][0] + " " + c, e)
        else:
            out.append((c, e))
    return out


def gap_after(chunk: str, end: int, pause: float, rng) -> float:
    """Silence after a chunk, from how it ends: half a pause inside a long
    sentence, longer after a question, an exclamation or trailing dots,
    almost two at a paragraph break. Every gap varies by up to 15% so the
    rhythm is not mechanical (rng: seeded per take, so --seed repeats it)."""
    tail = chunk.rstrip("\"'”’»)] ")
    if end == MID:
        k = 0.5
    elif end == PARAGRAPH:
        k = 1.8
    elif tail.endswith(("...", "…")):
        k = 1.4
    elif tail.endswith(("?", "!", "？", "！")):
        k = 1.15
    else:
        k = 1.0
    return pause * k * rng.uniform(0.85, 1.15)


def expected_seconds(chars: int) -> float:
    return max(chars / CPS, 0.4)


def duration_ok(seconds: float, chars: int) -> bool:
    e = expected_seconds(chars)
    return 0.5 * e - 0.2 <= seconds <= 1.8 * e + 0.5


def speech_segments(db, floor: float) -> list[list[int]]:
    """Runs of frames above floor (gaps under 120 ms merged)."""
    import numpy as np

    segs: list[list[int]] = []
    for j in np.flatnonzero(db > floor):
        if segs and j - segs[-1][1] <= 12:
            segs[-1][1] = j
        else:
            segs.append([j, j])
    return segs


def end_by_alignment(db, chars: int, text_done: float | None) -> int | None:
    """Frame where speech stops right after the model finished reading the
    text (alignment point): the first drop of >=50 ms (18 dB under the speech
    level) within -0.15 ... +0.6 s of that point, moved past what still
    belongs to the last word (last_piece) and its fade-out."""
    import numpy as np

    if text_done is None or text_done < 0.4 * expected_seconds(chars):
        return None  # no alignment, or it finished implausibly early
    done = int(text_done / CF)
    if done >= len(db):
        return None
    floor = max(float(np.percentile(db, 95)) - 35, -60)
    spoken = db[:done]
    spoken = spoken[spoken > floor]
    if spoken.size == 0:
        return None
    level = float(np.percentile(spoken, 90))
    quiet = db < level - 18

    def quiet_run(i: int, frames: int) -> bool:
        j = min(len(db), i + frames)
        return bool(quiet[i:j].all())

    def last_piece(i: int) -> int:
        """A weak sound at the very end can look like the drop: the s in
        'ye-sin' is quiet and 'in' comes after it (and can be as weak as a
        breath, so loudness can't tell them apart); a final k or t is a short
        burst after a closure. Up to two pieces of sound that come back within
        0.2 s and last at most 0.45 s belong to the last word when a real pause
        (150 ms) follows; after 100-150 ms of quiet a piece is kept and the next
        one looked at. A piece that runs into the end of the audio is kept (the
        model stopped right after the word: 'artık ye-ter'). Anything longer is
        the tail artifact; keeping a breath is better than cutting a syllable."""
        end = cur = i
        for _ in range(2):
            k = next((k for k in range(cur + 1, min(len(db), cur + 21))
                      if not quiet[k] and db[k] >= db[cur:k].min() + 10), None)
            if k is None or (k - done) * CF > 0.5:
                break
            m = k
            while m < len(db) and not quiet_run(m, 3):
                m += 1
            if (m - k) * CF > 0.45:
                break  # too long: the tail artifact
            if m + 15 > len(db):  # it runs into the end of the audio
                end = len(db)
                break
            if quiet_run(m, 15):
                end = m
                break
            if quiet_run(m, 10):
                end = m  # 'd' ... breath: keep the d, look on
            cur = m
        return end

    def fade_out(j: int) -> int:
        """Keep the last sound dying away (a nasal n, an s) instead of cutting it."""
        start = j
        while (j + 1 < len(db) and j - start < 25 and db[j + 1] <= db[j] + 1.5
               and db[j + 1] > level - 42):
            j += 1
        return j

    i, i1 = max(done - int(0.15 / CF), 0), min(len(db), done + int(0.6 / CF))
    while i < i1:
        if quiet[i] and quiet_run(i, 5):
            # Sound comes back while the model is still reading the text: a
            # pause between the last words ('çok ... güzel'), not the end.
            r = i
            while r < len(db) and quiet[r]:
                r += 1
            if r < done:
                i = r
                continue
            return fade_out(last_piece(i))
        i += 1
    return None


def end_by_pause(db, chars: int, not_before: float = 0.0) -> int | None:
    """Fallback without alignment: a pause after most of the expected speech
    (and not before `not_before` seconds), followed by something too long for
    what is left of the text or much quieter than the speech."""
    import numpy as np

    floor = max(float(np.percentile(db, 95)) - 35, -60)
    segs = speech_segments(db, floor)
    if len(segs) < 2:
        return None
    first, e = segs[0][0], expected_seconds(chars)
    for k in range(1, len(segs)):
        g0, g1 = segs[k - 1][1] + 1, segs[k][0]
        if (g1 - g0) * CF < TAIL_GAP:
            continue
        d = (g0 - first) * CF
        if d < 0.6 * e or g0 * CF < not_before:  # too early: a pause inside the sentence
            continue
        before, rest = db[first:g0], db[g1:]
        lvl_before = float(np.percentile(before[before > floor], 90))
        lvl_rest = float(np.percentile(rest[rest > floor], 90))
        too_long = len(rest) * CF > 2 * max(e - d, 0.3) + 0.3
        too_quiet = lvl_rest < lvl_before - 12
        if too_long or too_quiet:
            return g0
    return None


def find_tail(db, chars: int, text_done: float | None = None) -> int | None:
    """Frame where the tail artifact starts, or None if the ending is clean."""
    t = end_by_alignment(db, chars, text_done)
    if t is not None:
        return t
    return end_by_pause(db, chars, text_done or 0.0)  # not where it was still reading


def clean_chunk(w, chars: int, text_done: float | None = None):
    """Cut the tail artifact, trim the edges, shorten over-long pauses and
    fade every cut (no clicks). Returns (audio, seconds cut from the tail)."""
    import numpy as np

    n = int(SR * CF)
    db = frame_db(w, CF)
    tail = find_tail(db, chars, text_done)
    cut = 0.0
    if tail is not None:
        cut = (len(db) - tail) * CF
        db = db[:tail]
    floor = max(float(np.percentile(db, 95)) - 35, -60)
    segs = speech_segments(db, floor)
    if not segs:
        return w[:0], cut

    keep = [[max(0, segs[0][0] - 3), segs[0][1] + 1]]
    max_gap, half = int(MAX_PAUSE / CF), int(KEEP_PAUSE / CF / 2)
    for s0, s1 in segs[1:]:
        if s0 - keep[-1][1] > max_gap:
            keep[-1][1] += half
            keep.append([s0 - half, s1 + 1])
        else:
            keep[-1][1] = s1 + 1
    keep[-1][1] = min(len(db), keep[-1][1] + 8)

    parts = []
    fi, fo = int(SR * 0.005), int(SR * 0.03)
    for a, b in keep:
        p = w[a * n : b * n].copy()
        if len(p) > fi + fo:
            p[:fi] *= np.linspace(0, 1, fi, dtype=np.float32)
            p[-fo:] *= np.linspace(1, 0, fo, dtype=np.float32)
        parts.append(p)
    return np.concatenate(parts), cut


def background(waves):
    """Spectrum and level of the pauses the model left inside its own speech
    -> (spectrum, rms), or None when they are (nearly) digital silence.
    Gaps between sentences get the same background: a jump from that faint
    room sound to dead silence and back is what makes joined sentences sound
    gated and machine-made."""
    import numpy as np

    n, hop, frames = 512, int(SR * CF), []
    for w in waves:
        db = frame_db(w, CF)
        if db.size < 10:
            continue
        quiet = db < max(float(np.percentile(db, 95)) - 35, -60) - 6  # well under the voice
        for j in range(2, len(db) - 3):  # away from the edges of a sound
            if quiet[j - 2 : j + 3].all() and (j + 1) * hop + n - hop <= len(w):
                frames.append(w[j * hop : j * hop + n])
    if len(frames) < 20:  # under ~0.2 s of pauses: nothing reliable to copy
        return None
    f = np.stack(frames).astype(np.float64)
    rms = float(np.sqrt((f ** 2).mean()))
    if rms < 10 ** (-80 / 20):
        return None
    spec = np.sqrt((np.abs(np.fft.rfft(f * np.hanning(n), axis=1)) ** 2).mean(axis=0))
    return spec, rms


def room_tone(bg, samples: int, rng):
    """`samples` of noise with the spectrum and level of `bg` (see background),
    faded in and out over 20 ms."""
    import numpy as np

    if bg is None or samples <= 0:
        return np.zeros(max(samples, 0), dtype=np.float32)
    spec, rms = bg
    noise = rng.standard_normal(samples + 1024)
    x = np.fft.rfft(noise)
    x *= np.interp(np.linspace(0, 1, len(x)), np.linspace(0, 1, len(spec)), spec)
    y = np.fft.irfft(x, n=len(noise))[512 : 512 + samples]
    y *= rms / max(float(np.sqrt((y ** 2).mean())), 1e-12)
    fade = min(int(SR * 0.02), samples // 2)
    if fade:
        ramp = np.linspace(0.0, 1.0, fade)
        y[:fade] *= ramp
        y[-fade:] *= ramp[::-1]
    return y.astype(np.float32)


def speech_rms(w) -> float:
    import numpy as np

    db = frame_db(w, CF)
    loud = db > np.percentile(db, 95) - 25
    return float(np.sqrt(np.mean(10 ** (db[loud] / 10)))) if loud.any() else 0.0


def play(path: str) -> None:
    if path.lower().endswith(".wav") and shutil.which("paplay"):
        subprocess.run(["paplay", path])
    elif shutil.which("mpv"):
        subprocess.run(["mpv", "--no-video", "--really-quiet", path])
    elif shutil.which("ffplay"):
        subprocess.run(["ffplay", "-v", "error", "-nodisp", "-autoexit", path])


def change_speed(x, speed: float):
    """Faster or slower speech at the same pitch (ffmpeg atempo, made for
    speech). On failure the audio is kept as it is, with a note."""
    import numpy as np

    if abs(speed - 1.0) < 1e-3 or x.size == 0:
        return x
    try:
        r = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-f", "f32le", "-ar", str(SR),
                            "-ac", "1", "-i", "-", "-af", f"atempo={speed:.4f}", "-f", "f32le", "-"],
                           input=np.ascontiguousarray(x, dtype=np.float32).tobytes(),
                           capture_output=True)
        if r.returncode == 0 and r.stdout:
            return np.frombuffer(r.stdout, dtype=np.float32).copy()
        why = r.stderr.decode(errors="replace").strip().splitlines()
    except OSError as e:
        why = [str(e)]
    tell(f"note: could not change the speed ({why[-1] if why else 'ffmpeg failed'}); "
         "saved at normal speed")
    return x


def set_level(x):
    """Same loudness for every output: voiced parts at TARGET_DB, no clipping."""
    import numpy as np

    rms = speech_rms(x)
    peak = float(np.abs(x).max()) if x.size else 0.0
    if rms <= 0 or peak <= 0:
        return x
    return x * min(10 ** (TARGET_DB / 20) / rms, 0.98 / peak)


def save_audio(path: str, x) -> None:
    """Write x as wav, or encode it to the format of the file extension."""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".wav":
        write_wav(path, x)
        return
    import tempfile

    fd, tmp = tempfile.mkstemp(suffix=".wav", prefix="voice-clone-")
    os.close(fd)
    try:
        write_wav(tmp, x)
        try:
            r = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-y", "-i", tmp,
                                *FORMATS[ext], os.path.abspath(path)], capture_output=True)
            why = r.stderr.decode(errors="replace").strip().splitlines() if r.returncode else None
        except OSError as e:  # no ffmpeg
            why = [str(e)]
        if why is not None:
            if os.path.exists(path):  # half-written
                os.remove(path)
            base, keep, k = os.path.splitext(path)[0], os.path.splitext(path)[0] + ".wav", 2
            while os.path.exists(keep):  # never overwrite another file
                keep, k = f"{base}-{k}.wav", k + 1
            shutil.move(tmp, keep)
            raise SystemExit(f"voice-clone: could not encode {ext}"
                             + (f" ({why[-1]})" if why else "") + f"; saved as {keep}")
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def output_paths(a, takes: int) -> list[str] | str:
    """Output file(s), checked before minutes of generation; a str is an error."""
    if a.out:
        out = os.path.abspath(os.path.expanduser(a.out))
        if os.path.isdir(out):
            return f"output is a folder: {a.out}"
        stem, ext = os.path.splitext(out)
        if ext.lower() not in FORMATS:
            return (f"output must end in one of {', '.join(FORMATS)}: {a.out}")
        outs = [out] if takes == 1 else [f"{stem}_take{k}{ext}" for k in range(1, takes + 1)]
        taken = [p for p in outs if os.path.exists(p)]
        if taken and not a.force:
            return f"{taken[0]} already exists; add --force to overwrite it"
    else:
        stem = os.path.expanduser(f"~/Downloads/clone_{datetime.now():%Y%m%d_%H%M%S}")
        n = 1
        while True:  # never overwrite, e.g. two runs in the same second
            base = stem if n == 1 else f"{stem}_{n}"
            outs = ([base + ".wav"] if takes == 1
                    else [f"{base}_take{k}.wav" for k in range(1, takes + 1)])
            if not any(os.path.exists(p) for p in outs):
                break
            n += 1
    folder = os.path.dirname(outs[0])
    if not os.path.isdir(folder):
        return f"folder does not exist: {folder}"
    if not os.access(folder, os.W_OK):
        return f"cannot write to {folder}"
    return outs


LIMITS = [  # option, attribute, lowest, highest
    ("-e/--exaggeration", "exaggeration", 0.0, 2.0),
    ("-c/--cfg", "cfg", 0.0, 1.0),
    ("-t/--temperature", "temperature", 0.05, 2.0),
    ("--pause", "pause", 0.0, 5.0),
    ("--speed", "speed", 0.5, 2.0),
    ("--breath", "breath", 0.0, 3.0),
    ("-n/--takes", "takes", 1, 20),
    ("--retries", "retries", 0, 5),
]


def check_limits(a) -> str | None:
    for flag, attr, lo, hi in LIMITS:
        v = getattr(a, attr)
        if not lo <= v <= hi:  # also catches nan
            return f"{flag} must be between {lo:g} and {hi:g} (got {v:g})"
    return None


MAX_REPEAT = 8  # same speech token this many times in a row = stuck (see below)


def allow_held_sounds(max_repeat: int = MAX_REPEAT) -> None:
    """Chatterbox ends a sentence as soon as one speech token (40 ms) comes
    twice in a row, to stop loops. But real speech repeats tokens all the
    time: a held vowel, an "s", a pause (7% of the tokens of real Turkish
    speech; the longest run measured was 15), while generated speech had
    0.9%: the model could never hold a sound. Here only `max_repeat`
    identical tokens in a row count as stuck; the alignment checks for real
    loops (long tail, repeated text) stay as they are. Measured, this alone
    changes little while the repetition penalty (2.0) also pushes repeats
    away; lowering that to 1.2 brought repeats to 9% but pitch only 8%
    livelier and one squeak in 8 sentences, so the penalty is left alone."""
    import torch
    import chatterbox.models.t3.inference.alignment_stream_analyzer as asa

    cls = asa.AlignmentStreamAnalyzer
    if getattr(cls, "_held_sounds", False):
        return
    upstream = cls.step

    def step(self, logits, next_token=None):
        seen = self.__dict__.setdefault("_recent_tokens", [])
        if next_token is not None:
            t = next_token.reshape(-1)[0].item() if torch.is_tensor(next_token) else next_token
            seen.append(int(t))
            del seen[:-max_repeat]
        logits = upstream(self, logits, next_token=None)  # its own 2x check sees nothing
        if len(seen) >= max_repeat and len(set(seen)) == 1:
            logits = torch.full_like(logits, -(2 ** 15))
            logits[..., self.eos_idx] = 2 ** 15
        return logits

    cls.step = step
    cls._held_sounds = True


def model_env(name: str) -> str | None:
    """Set up the Hugging Face library -> the model's folder, None if it is
    still to be downloaded."""
    path = model_dir(name)
    if path:
        os.environ["HF_HUB_OFFLINE"] = "1"  # the model is here: never contact the Hub
        os.environ.setdefault("TQDM_DISABLE", "1")
    else:
        os.environ["HF_HUB_OFFLINE"] = "0"
        print(f"first run: downloading the {name} model (~3 GB, only once) ...",
              file=sys.stderr, flush=True)
    return path


def ref_clip(path: str) -> tuple[str, str]:
    """Cleanest ~10 s of any recording, as a temporary wav -> (path, note)."""
    import tempfile

    x = decode(path)
    total = len(x) / SR
    if total < 3:
        raise SystemExit(f"voice-clone: {path} has only {total:.1f} s of audio; "
                         f"at least 3 s (ideally 10) is needed")
    s, e = pick_window(frame_db(x), REF_SECONDS, None)
    fd, tmp = tempfile.mkstemp(suffix=".wav", prefix="voice-clone-ref-")
    os.close(fd)
    write_wav(tmp, x[int(s * FRAME * SR) : int(e * FRAME * SR)])
    return tmp, f"{(e - s) * FRAME:.1f} s from {s * FRAME:.1f}-{e * FRAME:.1f} s of {total:.1f} s"


def cmd_say(a) -> int:
    bad = check_limits(a)
    if bad:
        return fail(bad)
    if a.seed is not None and not 0 <= a.seed < 2 ** 63 - 100:
        return fail("--seed must be a whole number from 0 up")
    ref_name = a.ref or get_default()
    if ref_name is None:
        return fail("no voices yet. Add one first:  voice-clone add FILE")
    ref = resolve_ref(ref_name)
    if ref is None:
        return fail(f"no voice named '{ref_name}'. Saved voices: {', '.join(list_refs()) or '-'}")
    if a.lang is None:
        a.lang = "en" if a.model in ENGLISH_ONLY else "tr"
    elif a.model in ENGLISH_ONLY and a.lang != "en":
        return fail(f"the {a.model} model reads English only; "
                    f"use -m multilingual for {LANGS[a.lang]}")
    if a.model == "turbo" and in_library(ref) and wav_seconds(ref) < TURBO_MIN_REF:
        return fail(f"the turbo model needs a voice longer than 5 s; "
                    f"'{os.path.basename(ref)[:-4]}' is {wav_seconds(ref):.1f} s")

    if a.text == ["-"]:
        if sys.stdin.isatty():
            print("type the text, then Ctrl+D on a new line", file=sys.stderr)
        raw = sys.stdin.buffer.read()
        try:
            text = raw.decode("utf-8-sig")
        except UnicodeDecodeError:  # an old Windows Turkish text file
            text = raw.decode("cp1254", errors="replace")
    else:
        text = " ".join(a.text)
    text = clean_input(text)
    if a.lang == "tr" and looks_english(text):
        print("note: the text looks English but is read with a Turkish accent; "
              "add -l en for English", file=sys.stderr)
    if a.lang == "tr" and not a.literal:
        from tr_text import normalize
        text = normalize(text)  # 15 -> on beş, %20 -> yüzde yirmi, Dr. -> Doktor ...
    if not a.no_breaks:
        from phrasing import add_breaks
        text = add_breaks(text, a.lang)  # "... geldim çünkü" -> "... geldim, çünkü"
    chunks = group_sentences(split_text(text))
    if not chunks:
        return fail("text is empty")
    takes = a.takes
    outs = output_paths(a, takes)
    if isinstance(outs, str):
        return fail(outs)

    path = model_env(a.model)
    if a.model == "turbo" and (a.exaggeration != 0.5 or a.cfg != 0.5):
        print("note: the turbo model has no emotion or pacing control; -e and -c are ignored",
              file=sys.stderr)

    import contextlib
    import io
    import logging
    import math
    import random
    import warnings
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", message="pkg_resources is deprecated")  # Perth
    logging.getLogger("chatterbox").setLevel(logging.ERROR)  # internal notes, not errors
    logging.getLogger().setLevel(logging.ERROR)  # e.g. "Reference mel length is not equal ..."

    import numpy as np
    import torch

    torch.set_num_threads(THREADS)
    allow_held_sounds()
    seed0 = a.seed if a.seed is not None else random.randrange(1, 1_000_000)

    t0 = time.time()
    tmp_ref, voice = None, os.path.splitext(os.path.basename(ref))[0]
    try:
        cond = ref
        if not in_library(ref):  # any recording: use its cleanest 10 s, as 'add' does
            tmp_ref, note = ref_clip(ref)
            cond, voice = tmp_ref, f"{os.path.basename(ref)} ({note})"
            if a.model == "turbo" and wav_seconds(tmp_ref) < TURBO_MIN_REF:
                return fail(f"the turbo model needs a voice longer than 5 s; "
                            f"{os.path.basename(ref)} gives {wav_seconds(tmp_ref):.1f} s")
        if path is None:
            path = download_model(a.model)
            t0 = time.time()
        with contextlib.redirect_stdout(io.StringIO()):  # library load chatter
            model = load_model(a.model, path)
            if a.model == "turbo":  # its loudness step returns float64 under NumPy 2,
                level = model.norm_loudness  # which the speech tokenizer then rejects
                model.norm_loudness = lambda wav, sr, **kw: np.asarray(
                    level(wav, sr, **kw), dtype=np.float32)
            model.prepare_conditionals(cond, exaggeration=a.exaggeration)
    finally:
        if tmp_ref and os.path.exists(tmp_ref):
            os.remove(tmp_ref)
    tuned = tune_file(voice) if in_library(ref) else None
    if tuned and os.path.exists(tuned) and not a.untrained:
        if a.model == "turbo":  # the other two share one voice converter, Turbo has its own
            print(f"note: training of '{voice}' not used: it does not fit the turbo model",
                  file=sys.stderr)
        else:
            from tune import apply_tune
            try:
                voice += ", " + apply_tune(model, tuned)
            except (ValueError, KeyError, RuntimeError) as e:
                print(f"note: training of '{voice}' not used: {e}", file=sys.stderr)
    print(f"model loaded ({time.time() - t0:.0f} s), voice: {voice}"
          + ("" if a.model == "multilingual" else f", model: {a.model}"), file=sys.stderr)

    breaths = None  # the voice's own breaths, else synthetic ones (see breath.py)
    if not a.raw and a.breath > 0:
        import breath as br
        name = os.path.splitext(os.path.basename(ref))[0]
        clips = br.load_bank(breaths_file(name)) if in_library(ref) else []
        where = "from the voice's recording"
        if not clips:  # the voice's 10 s clip, or the whole recording given with -r
            clips, where = br.find_breaths(decode(ref)), "from its clip"
        print(f"breaths: {len(clips)} {where}" if clips else
              "breaths: synthetic (none found in the voice's recording)", file=sys.stderr)
        breaths = clips

    # Characters the model has no token for (emoji, arrows, ...) become an
    # unknown token and can garble the sentence: leave them out.
    known: dict[str, bool] = {}
    if a.model == "turbo":  # byte-level tokens: nothing is unknown, but emoji etc. are noise
        for ch in set("".join(c for c, _ in chunks)):
            known[ch] = ch.isascii() or unicodedata.category(ch) not in (
                "So", "Sm", "Sk", "Cs", "Co", "Cn")
    else:
        unk = model.tokenizer.tokenizer.token_to_id("[UNK]")
        for ch in set("".join(c for c, _ in chunks)):
            if not ch.isspace():
                ids = (model.tokenizer.text_to_tokens(ch, language_id=a.lang)
                       if a.model in MULTILINGUAL else model.tokenizer.text_to_tokens(ch))
                known[ch] = unk not in ids[0].tolist()
    dropped = sorted(ch for ch, ok in known.items() if not ok)
    if dropped:
        print("left out characters the model cannot read: " + " ".join(dropped),
              file=sys.stderr)
        cleaned = [(re.sub(r"\s+", " ", "".join(" " if ch in dropped else ch for ch in c)).strip(), e)
                   for c, e in chunks]
        chunks[:] = [(c, e) for c, e in cleaned if any(ch.isalnum() for ch in c)]
        if not chunks:
            return fail("nothing readable left in the text")

    def generate(chunk: str, ends_sentence: bool):
        """-> (audio, seconds of tail removed, whole text read?)"""
        said = chunk
        greek_q = a.lang == "el" and said.endswith(";")  # Greek ; is a question mark
        if ends_sentence and said[-1] in ",:;" and not greek_q:
            said = said[:-1] + "."  # "Malzemeler:" is said like the end of a sentence
        if a.exclaim:  # sentences said together in this chunk end in "!" too
            said = re.sub(r"(?<=[^\W\d_])\.(?=\s)", "!", said)
        if a.exclaim and ends_sentence:  # "." -> "!": higher, more forceful (measured)
            if unicodedata.category(said[-1])[0] in "LMN":  # no end mark (Hindi ends in a mark)
                said += "！" if HAN.search(said) or KANA_HANGUL.search(said) else "!"
            elif said.endswith("。"):
                said = said[:-1] + "！"
            elif said.endswith(".") and not said.endswith(".."):
                said = said[:-1] + "!"
        if a.lang == "tr":
            # The model lowercases text the English way (I -> i, İ -> i + dot),
            # so 'IŞIK' was read 'işik'. The leading space stops it from
            # capitalizing the first letter (ı -> I -> i).
            from tr_text import tr_lower
            said = " " + tr_lower(said)
        with contextlib.redirect_stdout(io.StringIO()):  # Turbo prints progress notes
            if a.model in MULTILINGUAL:
                w = model.generate(said, language_id=a.lang, exaggeration=a.exaggeration,
                                   cfg_weight=a.cfg, temperature=a.temperature,
                                   repetition_penalty=1.2 if a.model == "v3" else 2.0)
                if a.model == "v3":  # its last speech token (40 ms) is noise
                    w = w[..., : -SR // 25]
                # chatterbox hooks 3 attention layers on every generate() and never
                # unhooks them: sentence n ran 3n hooks per token (slower, more memory)
                for layer in model.t3.tfmr.layers:
                    layer.self_attn._forward_hooks.clear()
            elif a.model == "english":
                w = model.generate(said, exaggeration=a.exaggeration, cfg_weight=a.cfg,
                                   temperature=a.temperature)
            else:  # turbo: no emotion or pacing control
                w = model.generate(said, temperature=a.temperature)
        w = w.squeeze(0).cpu().numpy().astype(np.float32)
        # only the multilingual models track where in the text they are
        an = getattr(getattr(model.t3, "patched_model", None), "alignment_stream_analyzer", None)
        # The model's safety check stops generation as soon as one speech token
        # repeats, even mid-sentence; then the alignment never reaches the end.
        complete = an is None or bool(getattr(an, "complete", True))
        done = getattr(an, "completed_at", None)
        done = float(done) * 0.04 if done is not None else None  # 25 speech tokens per second
        if a.raw:
            return w, 0.0, True
        return (*clean_chunk(w, speech_len(chunk), done), complete)

    def speak(pieces: list) -> None:
        """Generate every chunk into pieces (filled as it goes, so a Ctrl+C
        keeps what is finished)."""
        for i, (chunk, ends_sentence) in enumerate(chunks, 1):
            print(f"[{i}/{len(chunks)}] {chunk[:70]}", file=sys.stderr, flush=True)
            t1 = time.time()
            best = None
            for attempt in range(1 if a.raw else 1 + max(a.retries, 0)):
                w, cut, complete = generate(chunk, ends_sentence)
                dur = len(w) / SR
                ok = a.raw or (complete and duration_ok(dur, speech_len(chunk)))
                off = abs(math.log(max(dur, 0.05) / expected_seconds(speech_len(chunk))))
                if best is None or (ok, complete, -off) > (best[0], best[1], -best[2]):
                    best = (ok, complete, off, w, cut)
                if ok or attempt == max(a.retries, 0):
                    break
                why = "model stopped before the end of the sentence" if not complete else \
                      f"{dur:.1f} s for {len(chunk)} characters looks garbled"
                print(f"      {why}, trying again", file=sys.stderr, flush=True)
            ok, complete, _, w, cut = best
            notes = [f"{time.time() - t1:.0f} s"]
            if cut >= 0.1:
                notes.append(f"removed {cut:.1f} s of noise at the end")
            if not ok:
                notes.append("may be cut short or garbled; try another --seed")
            pieces.append((w, ends_sentence))
            print("      " + ", ".join(notes), file=sys.stderr, flush=True)

    def assemble(pieces: list):
        if not a.raw and len(pieces) > 1:  # even out volume between chunks
            levels = [speech_rms(w) for w, _ in pieces]
            target = float(np.median([v for v in levels if v > 0] or [1.0]))
            pieces = [(w * float(np.clip(target / v, 0.6, 1.7)) if v > 0 else w, e)
                      for (w, e), v in zip(pieces, levels)]
        audio = []
        rng, noise = random.Random(seed), np.random.default_rng(seed)
        bg = None if a.raw else background([w for w, _ in pieces])
        gaps = []
        for k, ((w, ends), (chunk, _)) in enumerate(zip(pieces, chunks)):
            audio.append(w)
            if k < len(pieces) - 1:
                if a.raw:
                    gap = a.pause if ends else a.pause / 2
                else:
                    gap = gap_after(chunk, ends, a.pause, rng)
                gaps.append(gap)
                if breaths is None:
                    audio.append(room_tone(bg, int(SR * max(gap, 0)), noise))
        if breaths is not None:  # the same gaps, breathing in where a speaker would
            import breath as br
            brng = np.random.default_rng(seed + 1)
            level = float(np.median([v for v in (speech_rms(w) for w, _ in pieces) if v > 0]
                                    or [10 ** (TARGET_DB / 20)]))
            audio = [br.assemble([w for w, _ in pieces], [e for _, e in pieces], gaps,
                                 br.Breather(breaths, brng, a.breath),
                                 lambda k: room_tone(bg, k, noise), level, brng,
                                 [c for c, _ in chunks[: len(pieces)]])[0]]
        audio = change_speed(np.concatenate(audio), a.speed)
        if not a.raw:
            return set_level(audio)
        peak = float(np.abs(audio).max()) if audio.size else 0.0
        return audio * (0.98 / peak) if peak > 0.98 else audio

    saved, interrupted = [], False
    for k, out in enumerate(outs):
        seed = seed0 + k
        torch.manual_seed(seed)
        if takes > 1:
            print(f"--- take {k + 1}/{takes} (seed {seed})", file=sys.stderr, flush=True)
        pieces: list = []
        try:
            speak(pieces)
        except KeyboardInterrupt:
            interrupted = True
            if pieces:
                tell(f"\ninterrupted; saving the {len(pieces)} finished sentence(s) "
                     f"of {len(chunks)}")
            else:
                tell("\ninterrupted" + ("" if saved else "; nothing finished yet, nothing saved"))
        if pieces:
            save_audio(out, assemble(pieces))
            saved.append((out, seed))
            tell(out, sys.stdout)
        if interrupted:
            break

    if takes == 1 and saved and not interrupted:
        print(f"seed {seed0} (--seed {seed0} gives this take again)", file=sys.stderr)
    if a.play and not interrupted:
        for out, seed in saved:
            if takes > 1:
                print(f"playing take {saved.index((out, seed)) + 1} (seed {seed})",
                      file=sys.stderr, flush=True)
            play(out)
    return 130 if interrupted else 0


def cmd_train(a) -> int:
    if not 1 <= a.minutes <= 120:  # also catches nan
        return fail(f"--minutes must be between 1 and 120 (got {a.minutes:g})")
    files = [os.path.expanduser(f) for f in a.files]
    for f in files:
        if not os.path.isfile(f):
            return fail(f"file not found: {f}")
    name = slugify(a.name[:-4] if a.name.endswith(".wav") else a.name)
    if not os.path.isfile(ref_path(name)):
        # a new voice: save its 10 s reference from the first recording, as 'add' does
        rc = cmd_add(argparse.Namespace(file=files[0], name=name, start=None, length=None,
                                        default=False, force=False))
        if rc:
            return rc
        print()
    os.environ.setdefault("TQDM_DISABLE", "1")
    import warnings
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", message="pkg_resources is deprecated")
    import logging
    logging.getLogger().setLevel(logging.ERROR)
    from tune import train

    print(f"Training '{name}' for up to {a.minutes:g} min ...", file=sys.stderr)
    sources = [decode(f) for f in files]
    try:
        tune = train(ref_path(name), sources, minutes=a.minutes,
                     threads=THREADS,
                     log=lambda m: tell("  " + m))
    except KeyboardInterrupt:
        print("\ninterrupted; nothing saved", file=sys.stderr)
        return 130
    print(f"Trained '{name}': {tune['minutes']:.1f} min of speech, "
          f"saved as {tune_file(name).replace(os.path.expanduser('~'), '~', 1)}")
    print(breaths_note(keep_breaths(name, sources, only_if_more=True)))
    print(f'Try it:  voice-clone -r {name} -p "Merhaba, bu benim yeni sesim."')
    return 0


# ---------------------------------------------------------------- help text

def lang_table(cols: int = 4) -> str:
    items = [f"{k}  {v}" for k, v in LANGS.items()]
    return "\n".join(
        "  " + "".join(f"{it:<18}" for it in items[i : i + cols]).rstrip()
        for i in range(0, len(items), cols)
    )


def files_table() -> str:
    d = HERE.replace(os.path.expanduser("~"), "~", 1)
    rows = [(f"{d}/voice_clone.py", "this script"),
            (f"{d}/tr_text.py", "Turkish text expansion"),
            (f"{d}/tune.py", "training ('voice-clone train')"),
            (f"{d}/breath.py", "breathing between sentences"),
            (f"{d}/ref/", "saved voices (.default = default, NAME.tune.pt = trained,\n"
                          "NAME.breaths.wav = its breaths)"),
            (f"{d}/venv/", "Python environment (~1.8 GB)"),
            ("~/.cache/huggingface/", "model weights (~3 GB per model)")]
    w = max(len(p) for p, _ in rows) + 3
    return "\n".join(f"  {p:<{w}}" + what.replace("\n", "\n" + " " * (w + 2)) for p, what in rows)


USAGE = """\
voice-clone [options] "TEXT"       speak TEXT in a saved voice
       voice-clone add FILE [NAME]        save a voice from any recording
       voice-clone train NAME FILE...     learn the voice from minutes of speech
       voice-clone breaths NAME FILE...   take the voice's breaths from a recording
       voice-clone list | default NAME | rename OLD NEW | remove NAME"""

DESCRIPTION = """\
Speak any text in the voice of a reference recording.
Runs fully offline on the CPU; nothing is uploaded anywhere.
Models: Chatterbox Multilingual (23 languages), English and Turbo
(Resemble AI, MIT license)."""

EPILOG = f"""\
Run 'voice-clone say -h' or 'voice-clone add -h' for every option.

QUICK START
  1. Save a voice from any recording (mp3, wav, m4a, ogg, even an mp4 video):
       voice-clone add ~/Downloads/recording.mp3 john
     The best ~10 s of speech is picked, cut at pauses and saved as 'john'.
  2. Make it speak:
       voice-clone -r john -p "Hello, how are you?"
     Saved to ~/Downloads/clone_TIMESTAMP.wav; -p plays it when done.

SPEAKING
  voice-clone "Merhaba, nasılsın?"
      Default voice, Turkish (-l tr is the default language).
  voice-clone -l en "Notification received."
      English. A wrong -l reads the text with that language's accent.
  voice-clone -r john -o ~/Music/hi.wav "Hi."
      Choose the voice and the output file.
  voice-clone -r ~/Downloads/talk.mp3 "Merhaba."
      Any recording, without saving it: its cleanest 10 s is used.
  voice-clone -e 0.8 -c 0.3 "This is great news!"
      Livelier, more emphatic delivery.
  voice-clone -e 1.0 -c 0.3 --exclaim "Bunu sana kaç kere söyledim."
      Angry: every sentence is said as an exclamation, with strong emphasis.
      An angry reference recording makes it angrier still.
  voice-clone --speed 1.2 "Biraz daha hızlı."
      Faster (or 0.8: slower) speech; the pitch stays the same.
  voice-clone -n 3 -p "Hoş geldin."
      Three different takes (..._take1/2/3.wav), played in order; keep the best.
  voice-clone --seed 7 "Same take every time."
      Same seed + same text + same settings = same audio. Every run prints
      its seed, so a good take can be made again.
  voice-clone -m turbo "Oh no [laugh] that was close."
      English with the Turbo model: faster, and [laugh] [sigh] ... are acted.
  voice-clone -o ~/Music/hi.mp3 "Selam."
      mp3, ogg, opus, flac or m4a instead of wav: just name the file so.
  voice-clone - < script.txt
      Long text from a file; split into sentences and generated in order.

MANAGING VOICES
  voice-clone add "Video by someone.mp3"
      No name given: the file name is used (video-by-someone).
  voice-clone add talk.mp3 john -s 42
      Use the part that starts at 0:42 instead of the automatic pick.
  voice-clone add talk.mp3 john --force --default
      Replace 'john' and use it when -r is not given.
  voice-clone list
      Saved voices, their length, quality and which one is the default.
  voice-clone rename interview-2026-12-07-0-36 teacher
      Give a saved voice a shorter name.
  voice-clone default john
      Voice used when -r is not given.
  voice-clone remove john
      Delete a saved voice (the original recording is not touched).

TRAINING A VOICE (more natural, closer timbre)
  voice-clone train john interview.mp3
      Learn 'john' from minutes of speech instead of 10 seconds: the
      part of the model that gives speech its voice is fitted to it for
      about 5 minutes (-m 10: longer). Used automatically from then on;
      --untrained compares with the untrained voice. 2-10 minutes of clear
      speech of one person works best; other voices and music are left out.

A GOOD RECORDING
  * One speaker; no music, echo or background noise. 'add' reports the quality.
  * 10+ seconds of natural speech; the model uses 10 s of it.
  * The speaking style carries over (shouting in -> shouting out).

TURKISH TEXT (-l tr)
  Written forms are read the way they are spoken:
    15 / 1.250 / 3,5     on beş / bin iki yüz elli / üç virgül beş
    3. kat / XX. yüzyıl  üçüncü kat / yirminci yüzyıl
    %20'si / 14:30'da    yüzde yirmisi / on dört otuzda
    07.12.2026           yedi Aralık iki bin yirmi altı
    50 TL'ye / 5 kg      elli liraya / beş kilogram
    Dr. / Prof. / vb.    Doktor / Profesör / ve benzeri
  A period after an abbreviation or an ordinal does not end the sentence.
  Capital I and İ are read correctly (IŞIK, Irmak). --literal turns the
  expansion off. Each line [1/n] shows the text as it is spoken.

TUNING
  Doesn't sound like the reference  -> try -c 0.3, or a cleaner recording
  Thin, metallic or robotic voice   -> voice-clone train NAME RECORDING
  Flat / robotic delivery           -> -e 0.6 ... 0.8
  Over-acted / too fast             -> -e 0.3 and -c 0.5 ... 0.6
  Skips or repeats words            -> -t 0.6 or another --seed; shorten the sentence
  Every run sounds different        -> expected; lock a good take with --seed
  Pauses between sentences too long -> --pause 0.25 (default 0.4)
  Breaths too loud / too soft / off -> --breath 0.5 / 2 / 0

MODELS (-m)
  multilingual  23 languages, Turkish text expansion (default)
  v3            the newer multilingual model: made to sound closer to the
                voice, more natural, with fewer invented sounds
  english       the original Chatterbox, English only
  turbo         English only and the fastest; tags in the text are acted:
                [laugh] [chuckle] [sigh] [gasp] [cough] ... No -e or -c.
  Each model is downloaded (~3 GB) the first time it is used.

LANGUAGES (-l, multilingual models)
{lang_table()}

CLEAN-UP (automatic)
  Each sentence is generated on its own. Chatterbox often keeps going after
  a sentence ends (a pause, then breath, hiss or babble); that tail is cut
  off, edge silence is trimmed, over-long pauses are shortened, volume is
  matched between sentences, the whole output is set to the same loudness
  and every cut is faded (no clicks). A sentence that still comes out cut
  off or far too long is generated again. --raw turns all of this off.
  The voice breathes in where a speaker does: before the first sentence,
  at a paragraph, at most sentence ends and, after a long run without
  air, in a pause inside one. The breaths are the voice's own, taken from
  its recording ('voice-clone breaths -h'); deeper before a long sentence.
  Ctrl+C keeps the sentences that are already finished.

NOTES
  * Loading the model takes ~5-20 s, then a short sentence ~10-20 s on a
    recent laptop CPU. One thread per CPU core, at most 6 (more was slower
    on hybrid and hyper-threaded CPUs); VOICE_CLONE_THREADS=N overrides.
  * Each model (~3 GB) is downloaded the first time it is used; after that
    nothing is sent anywhere (Hugging Face offline mode).
  * Output is 24 kHz mono.
  * Chatterbox adds an inaudible watermark (Perth) to every output.
  * Use your own voice or a voice you have permission to use.

FILES
{files_table()}"""

ADD_DESCRIPTION = """\
Save a voice from any audio or video file ffmpeg can read.
Without --start, the cleanest ~10 s of speech is picked automatically:
the clip starts and ends in a pause (never mid-word), silence at the
edges is trimmed, and it is converted to the format the model expects.
A quality note (clean / background noise / clipping) is printed."""

ADD_EPILOG = """\
examples:
  voice-clone add ~/Downloads/recording.mp3 john
  voice-clone add "Video by someone.mp3"          name from the file: video-by-someone
  voice-clone add interview.mp4 anna -s 95         the part starting at 1:35
  voice-clone add new.wav john --force --default"""


TRAIN_DESCRIPTION = """\
Learn a voice from minutes of its speech instead of 10 seconds.
The recordings are cut into phrases; phrases of another voice, music or
noise are left out. The part of the model that gives the speech its
voice (S3Gen) is then fitted to these phrases for a few minutes, and
the step that does best on phrases it did not train on is kept. The
voice's speaker embeddings are also averaged over all of its speech.
The result (a few MB, ref/NAME.tune.pt) is used automatically when the
voice speaks with the multilingual, v3 or english model (turbo has a
different S3Gen); --untrained turns it off for one run."""

TRAIN_EPILOG = """\
examples:
  voice-clone train anna interview.mp3              train the saved voice 'anna'
  voice-clone train anna part1.m4a part2.m4a -m 10  two recordings, 10 minutes
  voice-clone train john talk.mp4                   new voice: also saves 'john'

  2-10 minutes of clear speech of one person works best."""


BREATHS_DESCRIPTION = """\
Take a saved voice's breaths from its recordings.
A speaker breathes in before most sentences, and the clone does too: the
breaths are the voice's own, taken from the pauses of its recording and
cleaned of the recording's noise. 'add' and 'train' do this by
themselves; use this for a voice added before, or to try a recording with
clearer breaths. They are kept as ref/NAME.breaths.wav (listen to it);
without one, the voice breathes synthetic breaths."""

BREATHS_EPILOG = """\
examples:
  voice-clone breaths anna interview.mp3
  voice-clone breaths john talk1.mp4 talk2.m4a"""


def build_parser() -> argparse.ArgumentParser:
    raw = argparse.RawDescriptionHelpFormatter
    ap = argparse.ArgumentParser(prog="voice-clone", usage=USAGE, description=DESCRIPTION,
                                 epilog=EPILOG, formatter_class=raw)
    sub = ap.add_subparsers(title="commands", metavar="COMMAND")

    sp = sub.add_parser("say", prog="voice-clone [say]", formatter_class=raw,
                        help="speak text in a saved voice (default; the word 'say' can be left out)",
                        description="Speak TEXT in a saved voice. 'say' can be left out:\n"
                                    '  voice-clone "Hello."  ==  voice-clone say "Hello."')
    sp.add_argument("text", nargs="+",
                    help="text to speak (quotes optional); '-' reads it from stdin")
    g = sp.add_argument_group("voice and output")
    g.add_argument("-r", "--ref", default=None, metavar="NAME|FILE",
                   help="voice: a saved name (see 'voice-clone list') or any audio/video "
                        "file, whose cleanest 10 s is used (default: the default voice)")
    g.add_argument("-m", "--model", default="multilingual", choices=MODELS, metavar="MODEL",
                   help="multilingual (23 languages, default), v3 (the newer multilingual "
                        "model), english, or turbo (English, fastest, [laugh] tags); see "
                        "'voice-clone -h'")
    g.add_argument("-l", "--lang", default=None, choices=LANGS, metavar="LANG",
                   help="language of the text, ISO code (default: tr; en with the English "
                        "models); see 'voice-clone -h'")
    g.add_argument("-o", "--out", default=None, metavar="FILE",
                   help="output file: .wav .mp3 .ogg .opus .flac or .m4a "
                        "(default: ~/Downloads/clone_YYYYMMDD_HHMMSS.wav)")
    g.add_argument("-f", "--force", action="store_true",
                   help="overwrite the -o file if it already exists")
    g.add_argument("-n", "--takes", type=int, default=1, metavar="N",
                   help="make N different takes of the text (FILE_take1 ... FILE_takeN) "
                        "to pick the best by ear; with -p they are played in order")
    g.add_argument("-p", "--play", action="store_true", help="play the result when done")
    g.add_argument("--pause", type=float, default=0.4, metavar="SEC",
                   help="silence between sentences in seconds (default: 0.4)")
    g.add_argument("--speed", type=float, default=1.0, metavar="0.5-2.0",
                   help="speaking speed of the saved audio, pitch unchanged: 0.8 is slower, "
                        "1.25 faster (default: 1.0); pauses scale with it")
    d = sp.add_argument_group("delivery")
    d.add_argument("-e", "--exaggeration", type=float, default=0.5, metavar="0.25-1.0",
                   help="emotion/emphasis; higher is livelier and faster (default: 0.5)")
    d.add_argument("-c", "--cfg", type=float, default=0.5, metavar="0.0-1.0",
                   help="adherence to the reference and pacing; lower is slower, calmer "
                        "(default: 0.5)")
    d.add_argument("-t", "--temperature", type=float, default=0.8, metavar="0.3-1.2",
                   help="randomness; lower is steadier but flatter, higher is livelier but "
                        "error-prone (default: 0.8)")
    d.add_argument("--breath", type=float, default=1.0, metavar="0-3",
                   help="how audible the breaths are that are taken before sentences and in "
                        "long pauses, as a speaker breathes: 0 turns them off, 0.5 is softer, "
                        "2 louder (default: 1)")
    d.add_argument("--exclaim", action="store_true",
                   help="say every sentence as an exclamation (. is read as !): louder and "
                        "more forceful; with -e 1.0 -c 0.3 it sounds angry")
    d.add_argument("--seed", type=int, default=None, metavar="N",
                   help="fixed seed; reproduces the same audio with the same settings "
                        "(every run prints the seed it used)")
    q = sp.add_argument_group("clean-up (on by default)")
    q.add_argument("--retries", type=int, default=1, metavar="N",
                   help="regenerate a chunk up to N times when it comes out cut off or "
                        "garbled (default: 1)")
    q.add_argument("--raw", action="store_true",
                   help="keep the model output as is: no trimming, pause fixing, volume "
                        "matching or retries")
    q.add_argument("--literal", action="store_true",
                   help="Turkish: read the text exactly as written (no number, date or "
                        "abbreviation expansion)")
    q.add_argument("--no-breaks", action="store_true",
                   help="pause only at punctuation (by default long sentences also get short "
                        "pauses where a speaker would take a breath: before 'çünkü', after "
                        "'gelince' ...; Turkish and English)")
    q.add_argument("--untrained", action="store_true",
                   help="ignore what 'voice-clone train' learned for this voice")
    sp.set_defaults(func=cmd_say)

    tr = sub.add_parser("train", prog="voice-clone train", formatter_class=raw,
                        help="learn a voice from minutes of its speech (more natural sound)",
                        description=TRAIN_DESCRIPTION, epilog=TRAIN_EPILOG)
    tr.add_argument("name", metavar="NAME",
                    help="saved voice to train; a new name is added from the first FILE")
    tr.add_argument("files", nargs="+", metavar="FILE",
                    help="recordings of that voice (any audio or video ffmpeg reads)")
    tr.add_argument("-m", "--minutes", type=float, default=5.0, metavar="MIN",
                    help="training time in minutes (default: 5); it stops earlier when "
                         "it stops getting better")
    tr.set_defaults(func=cmd_train)

    bp = sub.add_parser("breaths", prog="voice-clone breaths", formatter_class=raw,
                        help="take a voice's breaths from its recordings",
                        description=BREATHS_DESCRIPTION, epilog=BREATHS_EPILOG)
    bp.add_argument("name", metavar="NAME", help="saved voice")
    bp.add_argument("files", nargs="+", metavar="FILE",
                    help="recordings of that voice (any audio or video ffmpeg reads)")
    bp.set_defaults(func=cmd_breaths)

    ad = sub.add_parser("add", prog="voice-clone add", formatter_class=raw, help="save a voice from any recording",
                        description=ADD_DESCRIPTION, epilog=ADD_EPILOG)
    ad.add_argument("file", help="audio or video file (mp3, wav, m4a, ogg, opus, flac, mp4, ...)")
    ad.add_argument("name", nargs="?",
                    help="name to save it as (default: from the file name)")
    ad.add_argument("-s", "--start", type=float, default=None, metavar="SEC",
                    help="use the part starting at this second instead of the automatic pick")
    ad.add_argument("-L", "--length", type=float, default=None, metavar="SEC",
                    help="clip length in seconds, 5-10 (default: 10; the model uses at most 10 s)")
    ad.add_argument("-d", "--default", action="store_true",
                    help="also make it the default voice")
    ad.add_argument("-f", "--force", action="store_true",
                    help="replace a saved voice with the same name")
    ad.set_defaults(func=cmd_add)

    ls = sub.add_parser("list", prog="voice-clone list", aliases=["ls"], help="list saved voices",
                        description="List saved voices, their length and the default one.")
    ls.set_defaults(func=cmd_list)

    df = sub.add_parser("default", prog="voice-clone default", help="show or set the default voice",
                        description="Show the default voice, or set it to NAME.")
    df.add_argument("name", nargs="?", help="saved voice to use when -r is not given")
    df.set_defaults(func=cmd_default)

    mv = sub.add_parser("rename", prog="voice-clone rename", aliases=["mv"],
                        help="rename a saved voice", description="Give a saved voice a new name.")
    mv.add_argument("old", metavar="OLD")
    mv.add_argument("new", metavar="NEW")
    mv.add_argument("-f", "--force", action="store_true",
                    help="replace a saved voice that already has the new name")
    mv.set_defaults(func=cmd_rename)

    rm = sub.add_parser("remove", prog="voice-clone remove", aliases=["rm"], help="delete saved voices",
                        description="Delete saved voices. The original recordings are not touched.")
    rm.add_argument("names", nargs="+", metavar="NAME")
    rm.set_defaults(func=cmd_remove)
    return ap


def main() -> int:
    ap = build_parser()
    argv = sys.argv[1:]
    if not argv:
        ap.print_help()
        return 0
    if argv == ["--refs"]:  # old spelling
        argv = ["list"]
    if argv[0] not in COMMANDS and argv[0] not in ("-h", "--help"):
        argv = ["say"] + argv
    a = ap.parse_args(argv)
    try:
        return a.func(a)
    except KeyboardInterrupt:  # e.g. while the model is loading
        print("\ninterrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
