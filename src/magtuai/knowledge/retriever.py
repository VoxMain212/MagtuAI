"""Read-only, deterministic BM25 retrieval for one fixed SQLite snapshot."""

from contextlib import closing
from datetime import date
import json
from pathlib import Path
import re
import sqlite3
from threading import RLock
import unicodedata

from ..types import IndexUnavailable, RetrievedChunk
from .academic_calendar import (
    CATALOG as CALENDAR_CATALOG,
    DATES as CALENDAR_DATES,
    academic_calendar_lookup,
    calendar_and_other_clauses,
)
from .schedule import GROUP_PREFIX, schedule_lookup

INDEX_VERSION = 1
_STOP = frozenset("""
а без был была были было бы в вам вас весь вы где да для до его ее если есть
еще же за зачем и из или их к как какая какие какой кем когда кого кому которая
который кто куда ли мне можно мы на над найти нам нас наш не нет но о об один
он она они оно от по под пожалуйста подробнее после почему при про пусть с
свой себе себя со там то того тогда тут ты у уж чем через что чтобы эта это
эти этот я
""".split())
_WORD = re.compile(r"[^\W_]+", re.UNICODE)
_RUSSIAN = re.compile("[а-я]+")
_VOWEL = re.compile("[аеиоуыэюя]")

# A conservative Russian inflection pass on RV (the part after the first vowel).
# Do not stem codes, acronyms mixed with digits, or Latin words.
_SUFFIXES = re.compile(
    r"(?:иями|ями|ами|ыми|ими|его|ого|ему|ому|ией|иям|иях|"
    r"ьях|ев|ов|ей|ий|ям|ях|ем|ом|ам|ах|ью|ия|ья|ии|ию|"
    r"ые|ие|ая|яя|ое|ее|ою|ею|ую|юю|ым|им|"
    r"а|я|ы|и|у|ю|е|о|ь)$"
)
_DIGEST = re.compile(r"[0-9a-f]{64}")


def _bachelor_base_rate(question: str) -> bool:
    """Keep grade-dependent, personal, social and mixed requests on the usual path."""
    words = set(_WORD.findall(question))
    return (
        any(w.startswith("бакалавр") for w in words)
        # "Сколько стипендий" asks for a count, not the value of one award.
        and bool(words & {"стипендия", "стипендию", "стипендии"})
        and bool(words & {"сколько", "какая", "какой", "какую", "размер", "сумма"})
        and all(
            w in {"сколько", "какая", "какой", "какую", "размер", "сумма", "платят",
                  "составляет", "у", "на", "для", "в", "мгту", "подскажите", "пожалуйста",
                  "стипендия", "стипендию", "стипендии", "получают", "получает", "бюджете"}
            or w.startswith(("бакалавр", "академическ", "базов", "обычн"))
            for w in words
        )
    )


def _personal_scholarship(question: str) -> bool:
    """A public rate cannot establish the amount paid to an individual."""
    if not re.search(r"\bстипенди[яиюей]\w*\b", question):
        return False
    if not re.search(r"\b(?:у меня|моя|мою|моей|мне|сво[яю]|своей|личн\w*)\b", question):
        return False
    if re.search(r"\b(?:если|оценк\w*|пятерк\w*|четверк\w*|балл\w*|будет|"
                 r"магистр\w*|аспирант\w*|бакалавр\w*|социальн\w*|конкурс\w*|"
                 r"повышенн\w*|оформ\w*|потеря\w*|лиш\w*|списк\w*|место|когда|почему)\b", question):
        return False
    return bool(re.search(r"\b(?:какая|какую|какой|сколько|размер\w*|сумм\w*|"
                          r"начисл\w*|узнать|посмотреть|проверить)\b", question))


def _stem(token: str) -> str:
    first_vowel = _VOWEL.search(token)
    if len(token) < 4 or not first_vowel or not _RUSSIAN.fullmatch(token):
        return token
    start = first_vowel.end()
    rv = token[start:]
    shortened = token[:start] + _SUFFIXES.sub("", rv, count=1)
    # e.g. «преподаватель» and «преподаватели».
    return shortened if len(shortened) >= 3 else token


def tokens(text: str) -> list[str]:
    """Apply the same normalization to both indexed text and queries."""
    words = _WORD.findall(unicodedata.normalize("NFKC", text).casefold().replace("ё", "е"))
    return [_stem(word) for word in words if word not in _STOP and (len(word) > 1 or word.isdecimal())]


class SQLiteRetriever:
    def __init__(self, path: Path) -> None:
        self._lock = RLock()
        self._connection: sqlite3.Connection | None = None
        connection: sqlite3.Connection | None = None
        try:
            uri = path.resolve().as_uri() + "?mode=ro&immutable=1"
            connection = sqlite3.connect(uri, uri=True, check_same_thread=False)
            with closing(connection.cursor()) as cursor:
                version = cursor.execute("PRAGMA user_version").fetchone()[0]
                if version != INDEX_VERSION:
                    raise ValueError(f"unsupported index format: {version}")
                if cursor.execute("PRAGMA quick_check(1)").fetchone() != ("ok",):
                    raise ValueError("SQLite integrity check failed")
                metadata = dict(cursor.execute("SELECT key, value FROM metadata"))
                digest = metadata.get("knowledge_digest")
                if not isinstance(digest, str) or not _DIGEST.fullmatch(digest):
                    raise ValueError("missing or invalid knowledge digest")
                date.fromisoformat(metadata["as_of"])
                cursor.execute("SELECT c.record, s.record FROM chunks c JOIN sources s USING(source_id) LIMIT 0")
                cursor.execute("SELECT chunk_id FROM entries WHERE entries MATCH ? LIMIT 0", ('"check"',))
            self._digest = digest
            self._connection = connection
        except (OSError, sqlite3.Error, KeyError, ValueError) as exc:
            if connection is not None:
                connection.close()
            raise IndexUnavailable(f"{path}: {exc}") from exc

    @property
    def knowledge_digest(self) -> str:
        return self._digest

    def close(self) -> None:
        with self._lock:
            if self._connection is not None:
                self._connection.close()
                self._connection = None

    def search(self, question: str, *, k: int) -> list[RetrievedChunk]:
        if k <= 0:
            return []
        mixed = calendar_and_other_clauses(question)
        if not mixed:
            return self._search(question, k=k)
        calendar, other = mixed
        # Keep regular topics first; reserve one result for calendar evidence.
        # A single slot cannot represent both, so retain the existing topic.
        if k == 1:
            return self._search(" ".join(other), k=1, calendar_enabled=False)
        regular = self._search(" ".join(other), k=k - 1, calendar_enabled=False)
        dates = self._search(" и ".join(calendar), k=k - len(regular))
        ranked = [*regular[:1], *dates[:1], *regular[1:], *dates[1:]]
        unique = {}
        for hit in ranked:
            unique.setdefault(hit["context"]["chunk"]["chunk_id"], hit)
        return [{**hit, "rank": index} for index, hit in enumerate(unique.values(), start=1)]

    def _search(self, question: str, *, k: int, calendar_enabled: bool = True) -> list[RetrievedChunk]:
        # Correct only the scholarship noun, before both BM25 and intent checks.
        question = re.sub(r"\bстепенди(?=я(?:м|ми|х)?\b|[июей]\b)", "стипенди", question, flags=re.I)
        terms = list(dict.fromkeys(tokens(question)))[:128]
        if not terms or k <= 0:
            return []
        expression = " OR ".join(f'"{term}"' for term in terms)
        with self._lock:
            if self._connection is None:
                raise IndexUnavailable("knowledge index is closed")
            try:
                with closing(self._connection.cursor()) as cursor:
                    calendar = academic_calendar_lookup(question) if calendar_enabled else None
                    if calendar:
                        ranked_calendar = self._selected_rows(cursor, calendar, k)
                        if ranked_calendar:
                            return ranked_calendar
                    selected = schedule_lookup(question)
                    if selected:
                        if len(selected) == 3 and k == 1:
                            selected = selected[-1:]
                        return self._selected_rows(cursor, selected, k)
                    words = question.casefold().replace("ё", "е")
                    if _personal_scholarship(words):
                        return self._selected_rows(cursor, ("u2_how_to_get_scholarship_personal",), k)
                    if _bachelor_base_rate(words):
                        # The public HE base rate is distinct from postgraduate rates
                        # and the calculator for specific combinations of grades.
                        rate = self._selected_rows(cursor, ("u2_grants_01",), k)
                        if rate:
                            return rate
                    master_only = (
                        re.search(r"\bмагистр\w*", words)
                        and re.search(r"\b(?:стипенди\w*|пгас|гас|гсс)\b", words)
                        and not re.search(r"\b(?:бакалавр\w*|аспирант\w*|специалитет\w*)", words)
                    )
                    # Rates confirmed only for bachelors, and separate PhD rates,
                    # must not be passed to the generator for a master's-only question.
                    rows = cursor.execute("""
                        SELECT c.record, s.record, bm25(entries) AS cost
                        FROM entries
                        JOIN chunks c ON c.chunk_id = entries.chunk_id
                        JOIN sources s ON s.source_id = c.source_id
                        WHERE entries MATCH ? AND substr(c.source_id, 1, ?) <> ?
                          AND c.source_id NOT IN (?, ?)
                          AND (NOT ? OR (
                              c.source_id <> 'u2_profcom_scholarship_calc'
                              AND c.chunk_id NOT IN ('u2_grants_06', 'u2_grants_07')
                          ))
                        ORDER BY cost, c.chunk_id COLLATE BINARY
                        LIMIT ?
                    """, (expression, len(GROUP_PREFIX), GROUP_PREFIX, CALENDAR_DATES, CALENDAR_CATALOG,
                          bool(master_only), k))
                    return [
                        {"context": {"chunk": json.loads(chunk), "source": json.loads(source)},
                         "rank": rank, "score": -cost}
                        for rank, (chunk, source, cost) in enumerate(rows, start=1)
                    ]
            except (sqlite3.Error, ValueError) as exc:
                raise IndexUnavailable(f"knowledge index read failed: {exc}") from exc

    @staticmethod
    def _selected_rows(cursor: sqlite3.Cursor, selected: tuple[str, ...], k: int) -> list[RetrievedChunk]:
        rows = []
        for rank, chunk_id in enumerate(selected[:k], start=1):
            row = cursor.execute("""
                SELECT c.record, s.record FROM chunks c JOIN sources s USING(source_id)
                WHERE c.chunk_id = ?
            """, (chunk_id,)).fetchone()
            if row:
                rows.append({"context": {"chunk": json.loads(row[0]), "source": json.loads(row[1])},
                             "rank": len(rows) + 1, "score": 1.0 / rank})
        if not rows and len(selected) > k:
            return SQLiteRetriever._selected_rows(cursor, selected[-1:], k)
        return rows
