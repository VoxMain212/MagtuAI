"""Render one RAG answer for CLI, HTTP and VK."""

from collections.abc import Sequence

from ..grounding import COMMUNITIES, GROUP_URLS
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
    cited = {}
    for citation in answer["citations"]:
        for evidence in citation.get("evidence", ()):
            key = (citation["url"], citation["source_id"], evidence["chunk_id"])
            cited.setdefault(key, []).append(evidence.get("quote", ""))
    seen = {c["url"] for c in answer["citations"]}
    links = []
    for item in context:
        source, chunk = item["source"], item["chunk"]
        quotes = cited.get((source["url"], source["source_id"], chunk["chunk_id"]))
        if not quotes:
            continue
        tokens = {word.removesuffix(".") for word in chunk["text"].split()}
        community = COMMUNITIES.get(chunk["chunk_id"])
        if community and source["url"] == community[0]:
            _, url, label = community
            intro = chunk["text"].partition(url)[0].rstrip(": ")
            # A description alone does not refer to the contact information.
            if url in tokens and url not in seen and any(
                q and intro.endswith(q.rstrip(": ")) for q in quotes
            ):
                links.append(f"{label} — {url}")
                seen.add(url)
        if chunk["chunk_id"] == "u2_eios_classes" and any(
            q and q + " https://timetable.magtu.ru/," in chunk["text"] for q in quotes
        ):
            tokens.update(word.removesuffix(",") for word in chunk["text"].split())
        for url, label in _SERVICES.get(source["url"], {}).items():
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
