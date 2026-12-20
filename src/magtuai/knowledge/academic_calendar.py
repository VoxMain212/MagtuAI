"""Route academic calendar questions without mixing unverified group dates."""
import re
import unicodedata

CATALOG = "u2_academic_calendar_2026_catalog"
DATES = "u2_academic_calendar_2026_ieias"
_GROUP = re.compile(r"(?<!\w)([а-яa-z]{2,12})\s*-\s*(\d{2})\s*-\s*(\d{1,2})(?!\w)")
_YEARS = re.compile(r"\b20\d{2}\b")
_YEAR_PAIRS = re.compile(r"\b(20\d{2})\s*[/\-]\s*(20\d{2}|\d{2})\b")
_CLAUSE_BREAK = re.compile(
    r"(?:[?!;,.]+\s*(?:(?:и|а|но|также)\s+)?|\s+(?:и|а|но|затем|также)\s+)(?:также\s+)?"
    r"(?=(?:когда|где|куда|как|какая|какой|какое|какие|кто|сколько|что|"
    r"можно\s+ли|подскажите)\b)", re.I
)
_EXAM_QUALIFIER = re.compile(r"\bпосле\s+(?:(?:зимн|последн)\w*\s+)?экзамен\w*\b")
_PERIOD = r"(?:сесси|каникул)\w*"
_TIME_REFERENCE = re.compile(
    rf"\b(?:до|после|перед|к)\s+(?:начал\w*|конц\w*|завершени\w*|окончани\w*|"
    rf"первого\s+дня)\s+(?:(?:зимн|летн|осенн|весенн)\w*\s+)?{_PERIOD}\b"
)
_DATE_CUE = (r"(?:когда|срок\w*|дат\w*|период\w*|начал\w*|конец|конца|"
             r"начина\w*|заканч\w*|законч\w*|длится|продолжа\w*|числ\w*|день|дни)")
_DATE_INTENT = re.compile(
    rf"\b{_DATE_CUE}(?:\s+(?:у\s+меня|у\s+нас|начина\w*|начн\w*|заканч\w*|"
    rf"законч\w*|длится|идет|буд\w*|пройдет|продолжа\w*|зимн\w*|летн\w*|"
    rf"осенн\w*|весенн\w*|сессия\s+и|первая|первый|последний|следующ\w*))*\s+{_PERIOD}\b"
    rf"|\b{_PERIOD}(?:\s+(?:у\s+меня|у\s+нас|у|групп\w*|[а-яa-z]+\s*-\s*\d{{2}}\s*-\s*\d{{1,2}}))*"
    rf"\s+{_DATE_CUE}\b"
)
_OTHER = re.compile(r"\b(?:апелляц\w*|консультаци\w*|пересда\w*|"
                    r"экзамен\w*|практик\w*|досроч\w*|аудитори\w*|пенси\w*|браузер\w*)\b")
_GROUPS_WITH_DATES = {
    ("апиб", "24", "1"): "apib24", ("апиб", "24", "2"): "apib24",
    ("apib", "24", "1"): "apib24", ("apib", "24", "2"): "apib24",
    ("авб", "24", "2"): "avb24", ("авб", "24", "3"): "avb24",
    ("avb", "24", "2"): "avb24", ("avb", "24", "3"): "avb24",
}


def calendar_and_other_clauses(question: str) -> tuple[tuple[str, ...], tuple[str, ...]] | None:
    """Split only independently phrased questions when the calendar is one of them."""
    parts = [part.strip(" ,") for part in _CLAUSE_BREAK.split(question) if part.strip(" ,")]
    if len(parts) < 2:
        return None
    calendar, other = [], []
    for part in parts:
        (calendar if academic_calendar_lookup(part) else other).append(part)
    return (tuple(calendar), tuple(other)) if calendar and other else None


def academic_calendar_lookup(question: str) -> tuple[str, ...] | None:
    q = unicodedata.normalize("NFKC", question).casefold().replace("ё", "е")
    q = q.translate(str.maketrans("‐‑‒–—−", "------"))
    vacations = re.search(r"\bканикул\w*\b", q)
    session = re.search(r"\bсесси\w*\b", q)
    graph = re.search(r"\bкалендарн\w*\s+учебн\w*\s+график\w*\b", q)
    # A group can separate the question word from the period ("Когда у АПИб-24-1 сессия?").
    intent = re.sub(r"\b(?:у|для|в)\s+(?:групп\w*\s+)?" + _GROUP.pattern, " ", q)
    if not graph and not _DATE_INTENT.search(_TIME_REFERENCE.sub("", intent)):
        return None
    # An exam can mark the start of a vacation without being the subject.
    other_intent = _EXAM_QUALIFIER.sub("", q) if vacations else q
    if _OTHER.search(other_intent):
        return None
    fallback = (CATALOG + "_lookup", CATALOG + "_appendices")
    groups = set(_GROUP.findall(q))
    # A standalone year refers to the January dates, not the academic year's start.
    years = set(_YEARS.findall(_YEAR_PAIRS.sub("", q)))
    wrong_year = bool(years - {"2027"}) or any(
        start != "2026" or end not in {"27", "2027"}
        for start, end in _YEAR_PAIRS.findall(q)
    )
    not_winter = re.search(r"\b(?:летн\w*|весенн\w*|осенн\w*|новогодн\w*|новый\s+год|март\w*|апрел\w*|ма[йея]|июн\w*|июл\w*|август\w*|сентябр\w*|октябр\w*|ноябр\w*)\b", q)
    if len(groups) != 1 or wrong_year or not_winter or re.search(r"\b(?:феврал|декабр)\w*", q):
        return fallback
    key = _GROUPS_WITH_DATES.get(next(iter(groups)))
    if not key or (key == "avb24" and session):
        return fallback
    return (DATES + "_" + key, *fallback)
