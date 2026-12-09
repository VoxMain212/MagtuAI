"""Render one RAG answer for CLI, HTTP and VK."""

from ..types import Answer


def render_answer(answer: Answer) -> str:
    citations = answer["citations"]
    if not citations:
        return answer["text"]
    if len(citations) == 1:
        citation = citations[0]
        return f'{answer["text"]}\n\nИсточник: {citation["title"]} — {citation["url"]}'
    sources = "\n".join(f'• {citation["title"]} — {citation["url"]}' for citation in citations)
    return f'{answer["text"]}\n\nИсточники:\n{sources}'
