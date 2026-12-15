"""Pauses where people pause without a comma.

A speaker does not read a long sentence in one breath. Without any comma
in the text, they still break it into phrases: before a conjunction
("... yorgundum ama bitirdim"), after a subordinate clause ("eve gelince
...", "geldikten sonra ...", "koşarak ...", "geç kalmayayım diye ...").
Chatterbox only pauses at punctuation, so a long comma-less sentence comes
out in one flat run, one of the things that makes it sound read by a
machine. add_breaks() marks those boundaries with a comma (the only pause
cue the model knows), but only inside long stretches without one, so
short sentences and written commas are left as they are.
"""
import re

# a new phrase starts with these (a speaker pauses before them)
BEFORE = {
    "tr": {"çünkü", "ama", "fakat", "ancak", "lakin", "oysa", "oysaki", "halbuki", "yoksa",
           "yani", "ayrıca", "üstelik", "hatta", "dolayısıyla", "sonuçta", "aslında",
           "bu yüzden", "bu nedenle", "o yüzden", "o nedenle", "bu arada", "ya da"},
    "en": {"because", "but", "although", "though", "whereas", "which", "so that",
           "unless", "while", "however"},
}
WEAK_BEFORE = {  # only in long runs: often said in one breath
    "tr": {"ve", "veya", "sonra", "sonrasında", "daha sonra"},
    "en": {"and", "or", "so", "when", "if", "where", "that"},
}
# a phrase ends after these words (postpositions closing an adverbial clause)
AFTER = {
    "tr": {"diye", "rağmen", "dolayı", "beri", "itibaren", "halde", "sürece", "takdirde",
           "zaman", "için", "ki"},
    "en": set(),
}
# Turkish converbs and clause endings: a phrase ends after a word ending so
TR_SUFFIX = re.compile(
    r"(?:[ıiuü]?y?[ıiuü]nca|[ıiuü]?y?[ıiuü]nce|[ıiuü]?y?unca|[ıiuü]?y?ünce"  # gelince
    r"|(?:r|z|yor|y)ken"                                                    # gelirken
    r"|[dt][ıiuü][ğg][ıiuü]nda|[dt][ıiuü][ğg][ıiuü]nde"                     # geldiğinde
    r"|[dt][ıiuü]kta|[dt][ıiuü]kte"                                         # bitirdikte
    r"|(?:y?arak|y?erek)"                                                   # koşarak
    r"|(?:ma|me)dan|(?:ma|me)den"                                           # bakmadan
    r"|(?:r|z)sa(?:m|n|k|nız)?|(?:r|z)se(?:m|n|k|niz)?|y?sayd[ıi]"           # gelirse
    r"|(?:ma|me)k\s?üzere)$")
# ... except these ordinary words that end the same way
TR_NOT = {"erken", "gerek", "yürek", "kürek", "direk", "olarak", "derken", "ancak",
          "sadece", "hemen", "beden", "neden", "kaden", "maden", "meden", "yemeden",
          "kendi", "nerede", "tarak", "durak", "kırk", "orada", "burada", "şurada",
          "ilk", "boyunca", "kese", "masa", "kasa", "pasa", "tersa", "verse", "inse", "kurse"}
# "geldikten sonra", "bakmadan önce", "olduğu için": the pause comes after the pair
TR_PAIR = re.compile(r"(?:[dt][ıiuü]kt[ae]n|(?:ma|me)dan|(?:ma|me)den|[dt][ıiuü]ğ[ıiuü]"
                     r"|[dt][ıiuü]ğ[ıiuü]m|[dt][ıiuü]ğ[ıiuü]n|[dt][ıiuü]ğ[ıiuü]m[ıiuü]z"
                     r"|mak|mek|ması|mesi)$")
TR_PAIR_NEXT = {"sonra", "önce", "için", "gibi", "kadar", "beri"}
ABLATIVE = re.compile(r"\w{2,}(?:[dt][ae]n)$")  # "okuldan sonra", "yemekten önce"

MIN_RUN = 7        # words without a comma before anything is added
STRONG_SIDES = 3   # words at least on both sides of an added pause
WEAK_SIDES = 5


def _plain(w: str) -> str:
    return w.strip("\"'“”‘’«»()[]").lower()


def _break_after(words: list[str], i: int, lang: str) -> int:
    """Strength of a phrase break after word i: 3 before a conjunction,
    2 after a clause ending, 1 weak, 0 none."""
    w = _plain(words[i])
    nxt = _plain(words[i + 1]) if i + 1 < len(words) else ""
    nxt2 = f"{nxt} {_plain(words[i + 2])}" if i + 2 < len(words) else nxt
    if nxt in BEFORE.get(lang, ()) or nxt2 in BEFORE.get(lang, ()):
        return 3
    if lang == "tr":
        prev = _plain(words[i - 1]) if i > 0 else ""
        if (TR_PAIR.search(w) or ABLATIVE.search(w)) and nxt in TR_PAIR_NEXT:
            return 0  # the pause comes one word later, after the pair
        if w in TR_PAIR_NEXT and (TR_PAIR.search(prev) or (w in ("sonra", "önce")
                                                          and ABLATIVE.search(prev))):
            return 2  # "geldikten sonra |", "okuldan sonra |"
        if w in AFTER["tr"] and (w != "için" or (i > 0 and TR_PAIR.search(_plain(words[i - 1])))):
            return 2 if w != "zaman" else 1
        if len(w) >= 6 and w not in TR_NOT and TR_SUFFIX.search(w):
            return 2
    if nxt in WEAK_BEFORE.get(lang, ()) or nxt2 in WEAK_BEFORE.get(lang, ()):
        return 1
    return 0


def _break_run(words: list[str], lang: str) -> set[int]:
    """Indexes of words to put a comma after, in one run without commas."""
    n = len(words)
    if n < MIN_RUN:
        return set()
    cands = [(i, s) for i in range(n - 1) if (s := _break_after(words, i, lang))]
    # strongest first, then nearest the middle of the run
    cands.sort(key=lambda c: (-c[1], abs(c[0] - (n - 1) / 2)))
    out: set[int] = set()
    for i, s in cands:
        sides = STRONG_SIDES if s >= 2 else WEAK_SIDES
        left = max((j for j in out if j < i), default=-1)
        right = min((j for j in out if j > i), default=n - 1)
        if i - left >= sides and right - i >= sides:
            out.add(i)
    return out


def add_breaks(text: str, lang: str) -> str:
    """Text with commas at the phrase boundaries of long comma-less runs."""
    if lang not in BEFORE:
        return text
    out = []
    # runs between existing punctuation are handled one by one
    for part in re.split(r"([,;:.!?…—–()\"\n]+)", text):
        words = part.split(" ")
        idx = [k for k, w in enumerate(words) if w]
        if len(idx) < MIN_RUN or not any(c.isalpha() for c in part):
            out.append(part)
            continue
        real = [words[k] for k in idx]
        marks = _break_run(real, lang)
        for j in marks:
            k = idx[j]
            if not re.search(r"[\w)]$", words[k]):
                continue
            words[k] += ","
        out.append(" ".join(words))
    return "".join(out)
