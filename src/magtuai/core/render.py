"""Render one RAG answer for CLI, HTTP and VK."""

from collections.abc import Sequence

from ..grounding import GROUP_URLS
from ..types import Answer, ContextChunk

# Allow only destinations explicitly listed in the cited directory.
# Neither model output nor a matching domain alone authorizes a link.
_DIRECTORY = "https://magtu.ru/sveden/objects/purposeeios.html"
_SERVICES = {
    _DIRECTORY: {
        "https://timetable.magtu.ru/": "Расписание занятий",
        "https://newlms.magtu.ru/report/magtu_timetable_exams/": "Расписание экзаменов",
    },
    "https://magtu.ru/servisy-sajta/generator-kvitantsij.html": {
        "https://newlms.magtu.ru/report/magtu_bill_quittance_for_student/": "Квитанция в NewLMS",
    },
    "https://timetable.magtu.ru/": {
        url: f"АПИб-24-1, подгруппа {i}" for i, url in enumerate(GROUP_URLS, 1)
    },
}


def _service_links(answer: Answer, context: Sequence[ContextChunk]) -> list[str]:
    if answer["status"] != "answered":
        return []
    cited = {(c["url"], c["source_id"], e["chunk_id"]) for c in answer["citations"]
             if c["url"] in _SERVICES for e in c.get("evidence", ())}
    seen = {c["url"] for c in answer["citations"]}
    links = []
    for item in context:
        source, chunk = item["source"], item["chunk"]
        if (source["url"], source["source_id"], chunk["chunk_id"]) not in cited:
            continue
        tokens = {word.removesuffix(".") for word in chunk["text"].split()}
        for url, label in _SERVICES[source["url"]].items():
            if url in tokens and url not in seen:
                links.append(f"{label} — {url}")
                seen.add(url)
    return links


def render_answer(answer: Answer, context: Sequence[ContextChunk] = ()) -> str:
    citations = answer["citations"]
    text = answer["text"]
    links = _service_links(answer, context)
    if links:
        text += "\n\n" + "\n".join(links)
    if not citations:
        return text
    if len(citations) == 1:
        citation = citations[0]
        return f'{text}\n\nИсточник: {citation["title"]} — {citation["url"]}'
    sources = "\n".join(f'• {citation["title"]} — {citation["url"]}' for citation in citations)
    return f'{text}\n\nИсточники:\n{sources}'
