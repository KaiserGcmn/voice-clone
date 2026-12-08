"""Turkish text normalization for TTS: numbers, ordinals, percentages, times,
dates, currencies, units and common abbreviations become the words a Turkish
speaker would say; capital I/İ are lowercased the Turkish way.

    >>> normalize("Dr. Ayşe 3. katta, %20 indirimle 1.250 TL ödedi.")
    'Doktor Ayşe üçüncü katta, yüzde yirmi indirimle bin iki yüz elli lira ödedi.'
"""
import re

ONES = ["", "bir", "iki", "üç", "dört", "beş", "altı", "yedi", "sekiz", "dokuz"]
TENS = ["", "on", "yirmi", "otuz", "kırk", "elli", "altmış", "yetmiş", "seksen", "doksan"]
SCALES = [(10 ** 18, "kentilyon"), (10 ** 15, "katrilyon"), (10 ** 12, "trilyon"),
          (10 ** 9, "milyar"), (10 ** 6, "milyon"), (1000, "bin")]
ORDINAL = {
    "sıfır": "sıfırıncı", "bir": "birinci", "iki": "ikinci", "üç": "üçüncü",
    "dört": "dördüncü", "beş": "beşinci", "altı": "altıncı", "yedi": "yedinci",
    "sekiz": "sekizinci", "dokuz": "dokuzuncu", "on": "onuncu", "yirmi": "yirminci",
    "otuz": "otuzuncu", "kırk": "kırkıncı", "elli": "ellinci", "altmış": "altmışıncı",
    "yetmiş": "yetmişinci", "seksen": "sekseninci", "doksan": "doksanıncı",
    "yüz": "yüzüncü", "bin": "bininci", "milyon": "milyonuncu", "milyar": "milyarıncı",
    "trilyon": "trilyonuncu", "katrilyon": "katrilyonuncu", "kentilyon": "kentilyonuncu",
}
MONTHS = ["Ocak", "Şubat", "Mart", "Nisan", "Mayıs", "Haziran", "Temmuz", "Ağustos",
          "Eylül", "Ekim", "Kasım", "Aralık"]

# after a number only
SUBUNIT = {"lira": "kuruş", "dolar": "sent", "avro": "sent", "sterlin": "peni"}
CURRENCY = {"tl": "lira", "₺": "lira", "try": "lira", "usd": "dolar", "$": "dolar",
            "eur": "avro", "€": "avro", "£": "sterlin", "gbp": "sterlin"}
UNITS = {
    "km/sa": "kilometre", "km/h": "kilometre", "km": "kilometre", "m": "metre",
    "cm": "santimetre", "mm": "milimetre", "kg": "kilogram", "gr": "gram", "g": "gram",
    "mg": "miligram", "lt": "litre", "l": "litre", "ml": "mililitre", "sn": "saniye",
    "dk": "dakika", "sa": "saat", "°c": "derece", "°": "derece", "kb": "kilobayt",
    "mb": "megabayt", "gb": "gigabayt", "tb": "terabayt", "mhz": "megahertz",
    "ghz": "gigahertz", "kw": "kilovat", "w": "vat", "v": "volt",
}

SINGLE_LETTER_UNITS = {"m", "g", "l", "L", "W", "V", "°", "$", "€", "£", "₺"}

# Abbreviation -> spoken form. "end" ones can close a sentence ("..., armut vb."):
# their period is kept when the next word starts a new sentence.
ABBR = [
    # (regex, spoken, can end a sentence)
    (r"Ltd\.\s*Şti\.", "limited şirketi", True),
    (r"A\.Ş\.", "anonim şirketi", True),
    (r"Şti\.", "şirketi", True),
    (r"Ltd\.", "limited", True),
    (r"Öğr\.\s*Gör\.", "Öğretim Görevlisi", False),
    (r"Yrd\.\s*Doç\.", "Yardımcı Doçent", False),
    (r"Prof\.", "Profesör", False),
    (r"Doç\.", "Doçent", False),
    (r"Dr\.", "Doktor", False),
    (r"Av\.", "Avukat", False),
    (r"Sn\.", "Sayın", False),
    (r"Op\.", "Operatör", False),
    (r"Uzm\.", "Uzman", False),
    (r"Bşk\.", "Başkanı", False),
    (r"Müd\.", "Müdürlüğü", False),
    (r"Mah\.", "Mahallesi", False),
    (r"Cad\.", "Caddesi", False),
    (r"Sok\.|Sk\.", "Sokak", False),
    (r"Bulv?\.", "Bulvarı", False),
    (r"Apt\.", "Apartmanı", False),
    (r"[Bb]kz\.", "bakınız", False),
    (r"[Öö]rn\.", "örneğin", False),
    (r"vb\.", "ve benzeri", True),
    (r"vs\.", "vesaire", True),
    (r"vd\.", "ve diğerleri", True),
    (r"yy\.", "yüzyıl", True),
    (r"M\.Ö\.|MÖ\b", "milattan önce", True),
    (r"M\.S\.", "milattan sonra", True),
    (r"[Nn]o\.(?=\s*\d)|\b[Nn]o:(?=\s*\d)", "numara", False),
    (r"Tel[.:](?=\s*[\d+(])", "telefon", False),
]

ROMAN = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}
BACK, FRONT = set("aıou"), set("eiöü")
HARD = set("fstkçşhp")  # fıstıkçı şahap: a suffix d becomes t after these


def tr_lower(s: str) -> str:
    return s.replace("I", "ı").replace("İ", "i").lower()


def tr_cap(s: str) -> str:
    return {"i": "İ", "ı": "I"}.get(s[:1], s[:1].upper()) + s[1:]


def at_sentence_start(text: str, i: int) -> bool:
    return re.search(r"(?:^|[.!?…]\s+)$", text[:i]) is not None


def spoken(m, words: str, group: int = 0) -> str:
    """Capitalize words that replace text at the start of a sentence."""
    return tr_cap(words) if at_sentence_start(m.string, m.start(group)) else words


def last_vowel(word: str) -> str:
    for ch in reversed(word):
        if ch in BACK or ch in FRONT:
            return ch
    return "e"


def say_int(n: int) -> str:
    if n == 0:
        return "sıfır"
    words = []
    for value, name in SCALES:
        if n >= value:
            q, n = divmod(n, value)
            if not (value == 1000 and q == 1):  # "bin", never "bir bin"
                words.append(say_int(q))
            words.append(name)
    h, n = divmod(n, 100)
    if h:
        words += ([] if h == 1 else [ONES[h]]) + ["yüz"]  # "yüz", never "bir yüz"
    t, o = divmod(n, 10)
    words += [w for w in (TENS[t], ONES[o]) if w]
    return " ".join(words)


def say_digits(s: str) -> str:
    """'0212' -> 'sıfır iki yüz on iki'; very long strings digit by digit."""
    if len(s) > 15:
        return " ".join(say_int(int(d)) for d in s)
    zeros = len(s) - len(s.lstrip("0"))
    rest = s.lstrip("0")
    parts = ["sıfır"] * (zeros if rest else max(zeros, 1))
    if rest:
        parts.append(say_int(int(rest)))
    return " ".join(parts)


def ordinal(words: str) -> str:
    head, _, last = words.rpartition(" ")
    return (head + " " if head else "") + ORDINAL.get(last, last)


def join_suffix(words: str, suffix: str) -> str:
    """Attach an apostrophe suffix to spoken words: '5'te' -> 'beşte'."""
    if not suffix:
        return words
    suffix = tr_lower(suffix)  # 5'TE
    if words.endswith("dört") and suffix[0] in "aeıioöuü":
        words = words[:-1] + "d"  # dördü, dörde
    return words + suffix


FOUR = {"a": "ı", "ı": "ı", "e": "i", "i": "i", "o": "u", "u": "u", "ö": "ü", "ü": "ü"}


def harmonize(word: str, suffix: str) -> str:
    """Attach a suffix written for an abbreviation to the word that is
    actually spoken: TL'ye -> liraya, kg'dan -> kilogramdan, kg'ı -> kilogramı."""
    if not suffix:
        return word
    suffix, keep = tr_lower(suffix), ""  # TL'YE
    if suffix.endswith("ken"):  # -ken never changes: kg'ken, TL'yken
        suffix, keep = suffix[:-3], "ken"
    vowels = "aeıioöuü"
    if word.endswith("dört") and suffix[:1] in vowels and suffix:
        word = word[:-1] + "d"  # dördü
    ends_vowel = word[-1] in vowels
    # buffer letters only follow a vowel: kg'yle -> kilogramla, kg'sı -> kilogramı,
    # but kg'sa, kg'sız keep their s
    if not ends_vowel and suffix[:1] == "y":
        suffix = suffix[1:]
    elif not ends_vowel and suffix[:1] == "n" and suffix[1:2] in set(vowels):
        suffix = suffix[1:]
    elif (not ends_vowel and suffix[:1] == "s" and suffix[1:2] in set("ıiuü")
          and not re.match(r"s[ıiuü]z", suffix)):
        suffix = suffix[1:]
    elif ends_vowel and (suffix[:1] in set(vowels) or (keep and not suffix)):
        suffix = "y" + suffix
    if suffix[:1] in ("d", "t"):
        suffix = ("t" if word[-1] in HARD else "d") + suffix[1:]
    out, prev = [], last_vowel(word)
    for ch in suffix:
        if ch in "ae":
            ch = "a" if prev in BACK else "e"
        elif ch in "ıiuü":
            ch = FOUR[prev]
        if ch in vowels:
            prev = ch
        out.append(ch)
    return word + "".join(out) + keep


def roman_value(s: str) -> int | None:
    if not re.fullmatch(r"M{0,3}(CM|CD|D?C{0,3})(XC|XL|L?X{0,3})(IX|IV|V?I{0,3})", s):
        return None
    total = 0
    for a, b in zip(s, s[1:] + " "):
        v = ROMAN[a]
        total += -v if b != " " and ROMAN[b] > v else v
    return total or None


SUFFIX = r"(?:['’]([a-zçğıöşü]+))?"


SQUARE = {"m": "metre", "km": "kilometre", "cm": "santimetre", "mm": "milimetre"}


def say_date(d: int, mo: int, y: str) -> str | None:
    if not (1 <= d <= 31 and 1 <= mo <= 12):
        return None
    return f"{say_int(d)} {MONTHS[mo - 1]} {say_digits(y) if len(y) == 4 else say_int(int(y))}"


def normalize(text: str) -> str:
    """Line by line: line breaks are kept (they can end a heading)."""
    return "\n".join(normalize_line(line) for line in text.split("\n"))


def normalize_line(text: str) -> str:
    t = text

    # --- abbreviations (before anything reads their periods)
    for pat, said, can_end in ABBR:
        def repl(m, said=said, can_end=can_end):
            if m.group("suf"):
                return spoken(m, harmonize(said, m.group("suf")))
            after = m.string[m.end():]
            ends = can_end and re.match(r"\s*$|\s+[A-ZÇĞİÖŞÜ]", after) is not None
            gap = " " if after[:1].isalpha() else ""  # "Prof.Dr." has no space
            return spoken(m, said) + ("." if ends else "") + gap
        t = re.sub(r"(?<!\w)(?:" + pat + r")(?:['’](?P<suf>[a-zçğıöşü]+))?", repl, t)

    # --- dates: 07.12.2026, 7/12/2026 -> 7 Aralık 2026
    def date(m):  # day.month.year
        words = say_date(int(m.group(1)), int(m.group(2)), m.group(3))
        return spoken(m, harmonize(words, m.group(4) or "")) if words else m.group(0)

    def iso_date(m):  # year-month-day
        words = say_date(int(m.group(3)), int(m.group(2)), m.group(1))
        return spoken(m, harmonize(words, m.group(4) or "")) if words else m.group(0)
    # (not inside a longer dotted number: 10.10.10.10 is an address)
    t = re.sub(r"(?<![\d.])(\d{1,2})[./](\d{1,2})[./](\d{4})\b(?!\.\d)" + SUFFIX, date, t)
    t = re.sub(r"(?<![\d.])(\d{2})[./](\d{2})[./](\d{2})\b(?!\.\d)" + SUFFIX, date, t)  # 07.12.26
    t = re.sub(r"(?<![\d-])(\d{1,2})-(\d{1,2})-(\d{4})\b(?!-\d)" + SUFFIX, date, t)  # 07-12-2026
    t = re.sub(r"\b(\d{4})-(\d{2})-(\d{2})\b" + SUFFIX, iso_date, t)

    # --- versions and addresses: 3.10.12, 192.168.1.1 -> "üç nokta on nokta on iki"
    def dotted(m):
        parts = m.group(1).split(".")
        if len(parts[0]) <= 3 and all(len(p) == 3 for p in parts[1:]):
            return m.group(0)  # 1.250.000: thousands
        gap = " " if m.start() and m.string[m.start() - 1].isalpha() else ""  # v2.0.1
        words = " nokta ".join(say_digits(p) for p in parts)
        return gap + spoken(m, join_suffix(words, m.group(2) or ""))
    t = re.sub(r"(?<![\d.])(\d+(?:\.\d+){2,})(?!\.?\d)" + SUFFIX, dotted, t)

    # --- times: 14:30, 09:05, saat 14.30
    def clock(m):
        h, mi, suf = int(m.group(1)), m.group(2), m.group(3) or ""
        if h > 24 or int(mi) > 59:
            return m.group(0)
        words = say_int(h) + (" " + say_digits(mi) if mi != "00" else "")
        return spoken(m, join_suffix(words, suf))
    t = re.sub(r"\b(\d{1,2}):(\d{2})\b" + SUFFIX, clock, t)
    t = re.sub(r"(?<=\b[Ss]aat )(\d{1,2})\.(\d{2})\b" + SUFFIX, clock, t)
    def period_clock(m):  # 14.30'da, 09.00'a; not $4.50'den, %12.50'de, Ubuntu 22.04'te
        return clock(m) if int(m.group(2)) % 5 == 0 else m.group(0)
    t = re.sub(r"(?<![%$€£₺\d.])(?<![%$€£₺] )\b(\d{1,2})\.(\d{2})['’]([dt][ae]n?(?:ki)?|y?[ae])\b",
               period_clock, t)

    # --- Roman ordinals: XX. yüzyıl, II. Mehmet, I. Dünya Savaşı (I-XXXIX only:
    #     CV., CD., XL. are abbreviations far more often than numbers)
    def roman(m):
        v = roman_value(m.group(1))
        return spoken(m, ordinal(say_int(v))) if v else m.group(0)
    t = re.sub(r"\b([IVX]+)\.(?=\s+\w)", roman, t)

    # --- Arabic ordinals: "3. sınıf", "1. Dünya Savaşı" (at the start of a sentence)
    def arabic_ordinal(m):
        return m.group(1) + spoken(m, ordinal(say_digits(m.group(2))), 2)
    t = re.sub(r"(^|\s|\()(\d+)\.(?=\s+[a-zçğıöşü])", arabic_ordinal, t)
    t = re.sub(r"(^\s*|[.!…]\s+)(\d+)\.(?=\s+[A-ZÇĞİÖŞÜ])", arabic_ordinal, t)

    # --- negative numbers and ranges
    t = re.sub(r"(?<=\d) ?[-–—] ?(?=\d)", " ", t)  # 3-4 kişi -> üç dört kişi
    t = re.sub(r"(^|[\s(])[-−](?=\d)", r"\1eksi ", t)
    t = re.sub(r"(?<=\d) ?\+ ?(?=\d)", " artı ", t)  # 5+3
    t = re.sub(r"(^|[\s(])\+(?=\d)", r"\1artı ", t)  # +90 532 ...

    # --- area and volume: 120 m2, 3 m³ -> metrekare, metreküp
    def area(m):
        word = SQUARE[m.group(1)] + ("kare" if m.group(2) in "²2" else "küp")
        return " " + harmonize(word, m.group(3) or "")
    t = re.sub(r"(?<=\d) ?(km|cm|mm|m)([²³23])(?!\w)" + SUFFIX, area, t)

    # --- codes: A4, MP3, COVID-19, 5G -> "A dört", "MP üç", "COVID on dokuz", "beş G"
    t = re.sub(r"(?<=[^\W\d_])-?(?=\d)", " ", t)
    t = re.sub(r"(?<=\d)(?=[^\W\d_])", " ", t)

    # --- numbers: 1.250.000 / 3,5 / 3.5 / 0212 / 1990'larda, with %, currency and units
    num = r"(\d{1,3}(?:\.\d{3})+(?:,\d+)?(?!\d)|\d+(?:[.,]\d+)?)"

    def number(m):
        pct, cur_pre, raw, unit, suf = m.group(1), m.group(2), m.group(3), m.group(4), m.group(5)
        grouped = re.fullmatch(r"(\d{1,3}(?:\.\d{3})+)(?:,(\d+))?", raw)
        if grouped:  # 1.250 / 1.250,50: thousands are grouped with periods
            whole, frac, sep = grouped.group(1).replace(".", ""), grouped.group(2), ","
            words = say_int(int(whole))
        elif "," in raw or "." in raw:
            sep = "," if "," in raw else "."
            whole, frac = raw.split(sep)
            words = say_digits(whole)
        else:
            whole, frac, sep = raw, None, None
            words = say_digits(raw)
        money = CURRENCY.get((cur_pre or (unit or "").strip()).lower())
        if money and frac and len(frac) <= 2 and not pct:
            # 12,50 TL -> on iki lira elli kuruş; $4.99 -> dört dolar doksan dokuz sent
            cents = int(frac.ljust(2, "0"))
            if cents:
                last = SUBUNIT[money]
                lira = f"{say_int(int(whole))} {money} " if int(whole) else ""
                return spoken(m, f"{lira}{say_int(cents)} " + harmonize(last, suf or ""))
            return spoken(m, f"{say_int(int(whole))} " + harmonize(money, suf or ""))
        if frac is not None:
            words += f" {'virgül' if sep == ',' else 'nokta'} {say_digits(frac)}"
        if pct:
            words = "yüzde " + words
        word = ""
        if cur_pre:
            word = CURRENCY[cur_pre.lower()]
        elif unit:
            u = unit.strip()
            if len(u) == 1 and u not in SINGLE_LETTER_UNITS:  # 5G, 4K: not grams
                return spoken(m, words) + " " + u + ("'" + suf if suf else "")
            u = u.lower()
            if u == "%":
                words, u = "yüzde " + words, ""
            word = CURRENCY.get(u) or UNITS.get(u, "")
        if word:
            return spoken(m, words + " " + harmonize(word, suf or ""))
        return spoken(m, join_suffix(words, suf or ""))

    units = "|".join(sorted((re.escape(u) for u in list(UNITS) + list(CURRENCY)),
                            key=len, reverse=True))
    t = re.sub(
        r"(%\s?)?([₺$€£])?" + num
        + r"(\s?%|\s?(?:" + units + r")(?![\wçğıöşü]))?" + SUFFIX,
        number, t, flags=re.IGNORECASE)

    # --- symbols
    t = re.sub(r"\s&\s", " ve ", t)
    return re.sub(r"[ \t]+", " ", t).strip()
