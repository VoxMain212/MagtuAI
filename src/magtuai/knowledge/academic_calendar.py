"""Route academic calendar questions without mixing unverified group dates."""
import re
import unicodedata

CATALOG = "u2_academic_calendar_2026_catalog"
DATES = "u2_academic_calendar_2026_ieias"
_GROUP = re.compile(r"(?<!\w)([а-яa-z]{2,12})\s*-\s*(\d{2})\s*-\s*(\d{1,2})(?!\w)")
_YEARS = re.compile(r"\b20\d{2}\b")
_YEAR_PAIRS = re.compile(r"\b(20\d{2})\s*[/\-]\s*(20\d{2}|\d{2})\b")
_DATE_INTENT = re.compile(r"\b(?:когда|срок\w*|дат[ыаыуе]|период\w*|"
                          r"нач\w*|заканч\w*|законч\w*|ч[ие]сл\w*|д[её]нь|дни|продолжа\w*)\b")
_OTHER = re.compile(r"\b(?:апелляц\w*|консультаци\w*|пересда\w*|"
                    r"экзамен\w*|практик\w*|досроч\w*|аудитори\w*|пенси\w*|браузер\w*)\b")
_GROUPS_WITH_DATES = {
    ("апиб", "24", "1"): "apib24", ("апиб", "24", "2"): "apib24",
    ("apib", "24", "1"): "apib24", ("apib", "24", "2"): "apib24",
    ("авб", "24", "2"): "avb24", ("авб", "24", "3"): "avb24",
    ("avb", "24", "2"): "avb24", ("avb", "24", "3"): "avb24",
}


def academic_calendar_lookup(question: str) -> tuple[str, ...] | None:
    q = unicodedata.normalize("NFKC", question).casefold().replace("ё", "е")
    q = q.translate(str.maketrans("‐‑‒–—−", "------"))
    vacations = re.search(r"\bканикул\w*\b", q)
    session = re.search(r"\bсесси\w*\b", q)
    graph = re.search(r"\bкалендарн\w*\s+учебн\w*\s+график\w*\b", q)
    if not graph and not ((vacations or session) and _DATE_INTENT.search(q)):
        return None
    if _OTHER.search(q):
        return None
    fallback = (CATALOG + "_lookup", CATALOG + "_appendices")
    groups = set(_GROUP.findall(q))
    years = set(_YEARS.findall(q))
    wrong_year = bool(years - {"2026", "2027"}) or any(
        start != "2026" or end not in {"27", "2027"}
        for start, end in _YEAR_PAIRS.findall(q)
    )
    not_winter = re.search(r"\b(?:летн\w*|весенн\w*|осенн\w*|июн\w*|июл\w*|август\w*)\b", q)
    if len(groups) != 1 or wrong_year or not_winter:
        return fallback
    key = _GROUPS_WITH_DATES.get(next(iter(groups)))
    if not key or (key == "avb24" and session):
        return fallback
    return (DATES + "_" + key, *fallback)
