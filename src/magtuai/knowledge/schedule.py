"""Exact lookup of a verified recurring timetable grid, not a calendar feed."""
import re
import unicodedata

PORTAL = "u2_timetable_search"
GROUP_PREFIX = "u2_timetable_group_"
_GROUP = re.compile(r"(?<!\w)([а-яa-z]{2,12})\s*-\s*(\d{2})\s*-\s*(\d{1,2})(?!\w)")
_DAY = re.compile(r"\b(понедельник|вторник|сред[ау]|четверг|пятниц[ау]|суббот[ау]|воскресенье)\w*\b")
_DAYS = ("понедельник", "вторник", "сред", "четверг", "пятниц", "суббот", "воскресенье")
_WEEK = re.compile(r"\b(не)?четн\w*\b")
_SUBGROUP = re.compile(r"\b([1-9])\s*(?:-\s*(?:я|ю|й|ой)\s+)?подгр\w*\b|\bподгрупп\w*\s*([1-9])\b")
_INTENT = re.compile(r"\b(?:расписани\w*|пар[ыауе]?|заняти\w*|урок\w*)\b")
_NOT_GRID = re.compile(
    r"\b(?:сегодня|завтра|послезавтра|ближайш\w*|следующ\w*|замен\w*|перенос\w*|"
    r"эта|этот|эту|экзамен\w*|зачет\w*|сесси\w*|апелляц\w*)\b|\b\d{1,2}[./]\d{1,2}\b"
)
_MONTH = re.compile(r"\b(?:январ|феврал|март|апрел|ма[йяе]|июн|июл|август|сентябр|октябр|ноябр|декабр)\w*\b")


def schedule_lookup(question: str) -> tuple[str, ...] | None:
    """Return exact day chunk IDs and portal fallback; None means regular search."""
    q = unicodedata.normalize("NFKC", question).casefold().replace("ё", "е")
    q = q.translate(str.maketrans("‐‑‒–—−", "------"))
    if changes_request(question):
        return (PORTAL,)
    groups = set(_GROUP.findall(q))
    if not groups or not _INTENT.search(q) or re.search(r"\b(?:экзамен\w*|зачет\w*|сесси\w*|апелляц\w*)\b", q):
        return None
    if groups not in ({("апиб", "24", "1")}, {("apib", "24", "1")}) or _NOT_GRID.search(q) or _MONTH.search(q):
        return (PORTAL,)
    days = {i for m in _DAY.finditer(q) for i, d in enumerate(_DAYS, 1) if m[1].startswith(d)}
    weeks = {"odd" if m[1] else "even" for m in _WEEK.finditer(q)}
    subs = {m[1] or m[2] for m in _SUBGROUP.finditer(q)}
    if not days and not weeks:
        return ("u2_timetable_group_overview", PORTAL)
    if len(days) != 1 or 7 in days or len(weeks) != 1 or len(subs) > 1 or subs - {"1", "2"}:
        return (PORTAL,)
    selected = sorted(subs or {"1", "2"})
    return (*(f"{GROUP_PREFIX}apib_24_1_{s}_{next(iter(weeks))}_{next(iter(days))}" for s in selected), PORTAL)


def changes_request(question: str) -> str | None:
    """Distinguish a request for changes alone from one for both services."""
    q = unicodedata.normalize("NFKC", question).casefold().replace("ё", "е")
    if not re.search(r"\b(?:расписани\w*|пар[ыауе]?|заняти\w*|урок\w*)\b", q):
        return None
    if re.search(r"\b(?:экзамен\w*|зачет\w*|сесси\w*|консультаци\w*|апелляц\w*)\b", q):
        return None
    changes = re.search(r"\b(?:замен(?:[аыуе]|ами|ах|ой|ам)?|перенос(?:ы|ах|е|ов|ами|а)?|изменени(?:я|ях|й|ями|е|и))\b", q)
    if not changes:
        return None
    schedule = re.search(r"\bрасписани\w*\b", q)
    if schedule:
        left, right = sorted((schedule, changes), key=lambda m: m.start())
        if re.search(r"\b(?:и|а|также|плюс)\b|[?,;/+]", q[left.end():right.start()]):
            return "both"
    return "changes"
