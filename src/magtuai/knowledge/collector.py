"""Bounded public collection into a review directory, never the approved corpus."""

import argparse
from dataclasses import dataclass, field
from datetime import date
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urljoin, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener
from urllib.robotparser import RobotFileParser

HOSTS = {"magtu.ru", "www.magtu.ru", "timetable.magtu.ru"}
TOPICS = {"structure", "staff", "navigation", "schedule", "academic_process",
          "documents", "financial_support", "career", "services", "student_life"}
BOT = "MagtuAI-Knowledge"
MAX_BYTES = 5 * 1024 * 1024
MAX_SOURCES = 80
MAX_CHUNKS = 120
MIN_INTERVAL = 2
ID_PATTERN = re.compile(r"[a-z][a-z0-9_-]{1,42}\Z")
SKIP = {"script", "style", "nav", "aside", "footer", "noscript", "form", "iframe", "template"}
VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param",
        "source", "track", "wbr"}
BLOCKS = {"p", "li", "tr", "dt", "dd", "blockquote", "pre", "address"}
HEADINGS = {"h1", "h2", "h3", "h4", "h5", "h6"}
META_DATES = {"article:published_time": "published_on", "datepublished": "published_on",
              "article:modified_time": "updated_on", "datemodified": "updated_on"}


class ReviewRequired(ValueError):
    """Collection needs a human-approved public export or source review."""


def checked_url(url):
    try:
        p = urlsplit(url)
        if (p.scheme != "https" or p.netloc not in HOSTS or p.query or p.fragment
                or "%" in p.path or "\\" in p.path or any(ord(c) < 33 for c in url)
                or any(x in (".", "..") for x in p.path.split("/"))):
            raise ValueError
        return p
    except (AttributeError, TypeError, ValueError):
        raise ReviewRequired("URL вне списка допустимых HTTPS-адресов") from None


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


class Fetcher:
    def __init__(self):
        # Omit cookies and credentials; inspect every redirect before requesting its target.
        self.opener = build_opener(NoRedirect())
        self.rules = {}
        self.last = {}
        self.deferred = set()

    def _request(self, url, *, limit):
        host = checked_url(url).hostname
        if host in self.deferred:
            raise ReviewRequired("запросы к домену отложены после ограничения HTTP")
        for attempt in range(2):
            time.sleep(max(0, MIN_INTERVAL - (time.monotonic() - self.last.get(host, 0))))
            self.last[host] = time.monotonic()
            try:
                with self.opener.open(Request(url, headers={"User-Agent": BOT,
                        "Accept": "text/html, application/pdf, text/plain", "Accept-Encoding": "identity"}),
                        timeout=12) as res:
                    if res.headers.get("Content-Encoding", "").lower() not in ("", "identity"):
                        raise ReviewRequired("неподдерживаемая кодировка HTTP")
                    size = res.headers.get("Content-Length")
                    if size and int(size) > limit:
                        raise ReviewRequired("превышен лимит размера")
                    data = res.read(limit + 1)
                    if len(data) > limit:
                        raise ReviewRequired("превышен лимит размера")
                    return data, res.headers
            except HTTPError as exc:
                code = exc.code
                target = exc.headers.get("Location")
                retry_after = exc.headers.get("Retry-After")
                exc.close()
                if code in {301, 302, 303, 307, 308} and target:
                    return None, urljoin(url, target)
                if code in {502, 503, 504} and retry_after is None and not attempt:
                    continue
                # A 429 or explicit server wait defers this run; never retry around a rate limit.
                if code == 429 or retry_after is not None:
                    self.deferred.add(host)
                raise ReviewRequired(f"HTTP {code}; автоматический сбор пропущен") from None
            except (TimeoutError, URLError, OSError):
                raise ReviewRequired("ошибка сети или таймаут") from None

    def _robots(self, host):
        if host not in self.rules:
            self.rules[host] = None  # failed retrieval stays closed for the whole run
            robots_url = f"https://{host}/robots.txt"
            data, headers = self._request(robots_url, limit=256_000)
            if data is None or headers.get_content_type() != "text/plain":
                raise ReviewRequired("правила robots.txt не подтверждены")
            lines = data.decode("utf-8-sig").splitlines()
            if not any(re.match(r"(?i)^\s*user-agent\s*:", line) for line in lines):
                raise ReviewRequired("robots.txt без подтверждённых правил")
            rp = RobotFileParser(robots_url)
            rp.parse(lines)
            # RobotFileParser doesn't implement wildcards or terminal anchors.
            # For these files, use conservative blocking for wildcard rules
            # while allowing explicit more-specific exact rules.
            self.rules[host] = (rp, lines)
        if self.rules[host] is None:
            raise ReviewRequired("правила robots.txt не подтверждены")
        return self.rules[host]

    def _allowed(self, url):
        p = checked_url(url)
        rp, lines = self._robots(p.hostname)
        path = p.path or "/"
        # Include matching groups; use maximum rule specificity, allow wins ties.
        groups, agents, rules = [], [], []
        for raw in lines:
            key, _, val = raw.partition("#")[0].partition(":")
            key, val = key.strip().lower(), val.strip()
            if key == "user-agent" and val:
                if rules:
                    groups.append((agents, rules))
                    agents, rules = [], []
                agents.append(val.lower())
            elif key in ("allow", "disallow") and agents and val:
                rules.append((key, val))
        if agents:
            groups.append((agents, rules))
        token = BOT.lower()
        specific = [len(a) for aa, _ in groups for a in aa if a != "*" and a in token]
        agent_len = max(specific, default=0)
        matches = []
        for aa, rr in groups:
            if not any((a != "*" and a in token and len(a) == agent_len)
                       if agent_len else a == "*" for a in aa):
                continue
            for key, pattern in rr:
                anchored = pattern.endswith("$")
                body = pattern[:-1] if anchored else pattern
                regex = re.escape(body).replace(r"\*", ".*") + ("$" if anchored else "")
                if re.match(regex, path):
                    matches.append((len(body.replace("*", "")), key == "allow"))
        if matches and not max(matches)[1]:
            return False
        # Avoid pretending the local throttling satisfies a stricter requested pace.
        delay = rp.crawl_delay(BOT)
        rate = rp.request_rate(BOT)
        if delay and delay > MIN_INTERVAL or rate and rate.seconds / max(rate.requests, 1) > MIN_INTERVAL:
            raise ReviewRequired("robots.txt требует более редких запросов; нужен ручной импорт")
        return True

    def fetch(self, url):
        seen = set()
        for _ in range(4):
            if url in seen or not self._allowed(url):
                raise ReviewRequired("переход запрещён robots.txt или образует цикл")
            seen.add(url)
            data, headers = self._request(url, limit=MAX_BYTES)
            if data is not None:
                return url, data, headers.get_content_type(), headers.get_content_charset()
            url = headers
        raise ReviewRequired("превышен лимит перенаправлений")


@dataclass
class Node:
    tag: str
    attrs: dict = field(default_factory=dict)
    children: list = field(default_factory=list)

    def walk(self):
        yield self
        for child in self.children:
            if isinstance(child, Node):
                yield from child.walk()

    def text(self):
        if invisible(self):
            return ""
        glue = " | " if self.tag == "tr" else ""
        return glue.join(c.text() if isinstance(c, Node) else c for c in self.children
                         if not glue or isinstance(c, Node) and c.tag in {"th", "td"})


def invisible(node):
    classes = set(node.attrs.get("class", "").split())
    return (node.tag in SKIP or "hidden" in node.attrs or node.attrs.get("aria-hidden") == "true"
            or bool(classes & {"breadcrumbs", "breadcrumb", "pagination", "article-info", "visually-hidden"}))


class Document(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.root = Node("")
        self.stack = [self.root]

    def handle_starttag(self, tag, attrs):
        if len(self.stack) > 160:
            raise ReviewRequired("слишком глубокая HTML-разметка")
        if tag in {"p", "li", "tr", "td", "th"} and self.stack[-1].tag == tag:
            self.stack.pop()
        node = Node(tag, {k: v or "" for k, v in attrs})
        self.stack[-1].children.append(node)
        if tag not in VOID:
            self.stack.append(node)
        elif tag in {"br", "hr"}:
            node.children.append(" ")

    def handle_startendtag(self, tag, attrs):
        self.handle_starttag(tag, attrs)
        if tag not in VOID:
            self.handle_endtag(tag)

    def handle_endtag(self, tag):
        for i in range(len(self.stack) - 1, 0, -1):
            if self.stack[i].tag == tag:
                del self.stack[i:]
                return

    def handle_data(self, data):
        self.stack[-1].children.append(data)


def clean(text):
    return " ".join(text.split())


def visible_walk(node):
    if not invisible(node):
        yield node
        for c in node.children:
            if isinstance(c, Node):
                yield from visible_walk(c)


def parse_html(data, charset=None):
    doc = Document()
    doc.feed(data.decode(charset or "utf-8-sig"))
    doc.close()
    nodes = list(visible_walk(doc.root))
    main = next((n for n in nodes if n.attrs.get("itemprop") == "articleBody"), None)
    if main is None:
        main = next((n for n in nodes if n.tag in {"main", "article"}
                     or n.attrs.get("role") == "main" or n.attrs.get("id") in {"content", "maincontent"}), None)
    if main is None:
        raise ReviewRequired("не найден надёжный контейнер основного текста")
    heading = next((clean(n.text()) for n in nodes if n.tag == "h1" and clean(n.text())), "")
    title = heading or next((clean(n.text()) for n in nodes if n.tag == "title"), "")
    if not title or re.search(r"captcha|just a moment|проверка браузера|вход в систему", title, re.I):
        raise ReviewRequired("нет заголовка или обнаружена страница проверки/входа")
    dates = {}
    for n in nodes:
        key = META_DATES.get(n.attrs.get("property", n.attrs.get("itemprop", "")).lower())
        raw = n.attrs.get("content", n.attrs.get("datetime", ""))
        if key and re.match(r"^\d{4}-\d{2}-\d{2}(?:$|[T ])", raw):
            try:
                dates.setdefault(key, date.fromisoformat(raw[:10]).isoformat())
            except ValueError:
                pass
    sections = []
    section, locator = title, "Основной текст"
    buf = []

    def flush():
        if buf:
            sections.append((section, locator, "\n".join(buf)))
            buf.clear()

    def visit(node):
        nonlocal section, locator
        if invisible(node):
            return
        if node.tag in HEADINGS:
            new_heading = clean(node.text())
            if new_heading:
                flush()
                section = new_heading
                locator = "#" + node.attrs["id"] if node.attrs.get("id") else new_heading
        elif node.tag in BLOCKS:
            value = clean(node.text())
            if value and value not in buf:
                buf.append(value)
        else:
            for c in node.children:
                if isinstance(c, Node):
                    visit(c)
                elif clean(c):
                    buf.append(clean(c))

    visit(main)
    flush()
    if not sections:
        raise ReviewRequired("нет извлекаемого основного текста")
    return title, dates, sections


def parse_pdf(data, title):
    if not data.startswith(b"%PDF-") or not shutil.which("pdftotext"):
        raise ReviewRequired("PDF требует ручной проверки (нет текста или pdftotext)")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "document.pdf"
        out = Path(tmp) / "document.txt"
        path.write_bytes(data)
        subprocess.run(["pdftotext", "-f", "1", "-l", "60", "-layout", "-enc", "UTF-8",
                        str(path), str(out)], check=True, timeout=20, capture_output=True)
        if out.stat().st_size > MAX_BYTES:
            raise ReviewRequired("превышен лимит извлечённого текста PDF")
        pages = out.read_text(encoding="utf-8").split("\f")
    if pages and not pages[-1].strip():
        pages.pop()
    if not pages or len(pages) >= 60 or any(len(clean(p)) < 30 for p in pages):
        raise ReviewRequired("неполное извлечение из PDF; проверьте страницы и реквизиты вручную")
    return title, {}, [(title, f"PDF, с. {i}", p.strip()) for i, p in enumerate(pages, 1)]


def chunk_text(text):
    while len(text) > 850:
        pos = max(text.rfind(sep, 500, 851) + len(sep) for sep in ("\n", ". ", " "))
        if pos < 500:
            pos = text.rfind(" ", 850, 951) if len(text) > 950 else len(text)
        if pos <= 0:
            raise ReviewRequired("фрагмент без безопасной границы разбиения")
        yield text[:pos].strip()
        text = text[pos:].strip()
    if text.strip():
        yield text.strip()


def make_draft(entry, result, as_of):
    url, data, kind, charset = result
    if kind == "text/html":
        title, dates, sections = parse_html(data, charset)
    elif kind == "application/pdf":
        if not entry.get("title"):
            raise ReviewRequired("для PDF нужен вручную проверенный заголовок")
        title, dates, sections = parse_pdf(data, entry["title"])
    else:
        raise ReviewRequired("тип документа требует ручного импорта")
    base = entry["source_id"]
    source = {"source_id": base, "url": url, "title": title, "topic": entry["topic"],
              "checked_on": as_of.isoformat(), "published_on": dates.get("published_on"),
              "updated_on": dates.get("updated_on"), "effective_from": None, "effective_until": None,
              "review_by": as_of.isoformat(), "state": "archived"}
    chunks = {}
    for section, locator, body in sections:
        for t in chunk_text(body):
            digest = hashlib.sha256("\0".join((section, locator, t)).encode()).hexdigest()[:20]
            cid = f"{base}_{digest}"
            chunks[cid] = {"chunk_id": cid, "source_id": base, "section": section,
                           "locator": locator, "text": t}
            if len(chunks) > MAX_CHUNKS:
                raise ReviewRequired("превышен лимит фрагментов; нужен выбор разделов")
    if not chunks:
        raise ReviewRequired("не удалось выделить фрагменты")
    return {"review_required": True, "source": source, "chunks": [chunks[k] for k in sorted(chunks)]}


def write_json(path, payload):
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as f:
            tmp = Path(f.name)
            json.dump(payload, f, ensure_ascii=False, indent=2)
            f.write("\n")
        tmp.replace(path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def collect(entries, output, *, as_of, fetcher=None):
    if (not isinstance(entries, list) or not 1 <= len(entries) <= MAX_SOURCES
            or any(not isinstance(e, dict) for e in entries)):
        raise ValueError(f"ожидается массив из 1–{MAX_SOURCES} источников")
    ids = set()
    for entry in entries:
        base = entry.get("source_id", "")
        if (not isinstance(base, str) or not ID_PATTERN.fullmatch(base) or base == "report"
                or base in ids or entry.get("topic") not in TOPICS or not isinstance(entry.get("url"), str)):
            raise ValueError("проверьте уникальные source_id, тему и URL входов")
        ids.add(base)
    output.mkdir(parents=True, exist_ok=True)
    fetcher = fetcher or Fetcher()
    report = []
    for entry in entries:
        base = entry["source_id"]
        path = output / f"{base}.json"
        try:
            if entry.get("manual_only"):
                raise ReviewRequired("выбран ручной импорт")
            result = fetcher.fetch(entry["url"])
            draft = make_draft(entry, result, as_of)
            previous = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
            info = {"source_id": base, "url": draft["source"]["url"], "status": "needs_review",
                    "chunks": len(draft["chunks"]), "content_changed": previous is None
                    or previous["chunks"] != draft["chunks"]}
            write_json(path, draft)
        except (ValueError, LookupError, OSError, subprocess.SubprocessError) as exc:
            info = {"source_id": base, "url": entry["url"], "status": "skipped",
                    "reason": str(exc) if isinstance(exc, ReviewRequired) else type(exc).__name__,
                    "previous_draft_retained": path.exists()}
        report.append(info)
    write_json(output / "report.json", {"as_of": as_of.isoformat(), "sources": report})
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("var/knowledge-drafts"))
    parser.add_argument("--as-of", type=date.fromisoformat, required=True)
    args = parser.parse_args()
    entries = json.loads(args.inputs.read_text(encoding="utf-8"))
    report = collect(entries, args.output, as_of=args.as_of)
    print(json.dumps({"drafts": sum(r["status"] == "needs_review" for r in report),
                      "skipped": sum(r["status"] == "skipped" for r in report),
                      "report": str(args.output / "report.json")}, ensure_ascii=False))
    return 0 if all(r["status"] == "needs_review" for r in report) else 1


if __name__ == "__main__":
    raise SystemExit(main())
