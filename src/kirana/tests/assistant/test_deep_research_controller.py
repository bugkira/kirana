from __future__ import annotations

from uuid import uuid4

import pytest
from langchain_core.messages import AIMessage

from kirana.assistant.deep_research.nodes.research_controller import decide_next_research_step
from kirana.assistant.deep_research.schemas import PatternHit, ResearchNotebookEntry, ResearchState


class _FakeControllerLLM:
    def __init__(self, content: str) -> None:
        self.content = content

    async def ainvoke(self, _messages: object) -> AIMessage:
        return AIMessage(content=self.content)


@pytest.mark.asyncio()
async def test_research_controller_generates_new_patterns_from_notebook() -> None:
    cid = uuid4()
    state = ResearchState(
        user_query="Кто такие дэймосы?",
        pattern_hits=[PatternHit(pattern="дэймосы", chunk_id=cid)],
        research_notebook=[
            ResearchNotebookEntry(
                entry_id="cluster_1",
                title="Pattern cluster",
                patterns=["дэймосы"],
                chunk_ids=[cid],
                text_excerpt="Дэймосы связаны с Киндрэт и упоминаются рядом с Каином.",
            ),
        ],
    )
    llm = _FakeControllerLLM(
        """
        {
          "understanding": "Первичные упоминания прочитаны.",
          "known_facts": ["Дэймосы связаны с Киндрэт."],
          "open_questions": ["Проверить связь с Каином."],
          "next_patterns": ["Каин", "дэймосы"],
          "read_cluster_ids": ["cluster_1"],
          "is_sufficient": false,
          "stop_reason": null
        }
        """,
    )

    decision = await decide_next_research_step(state=state, llm=llm, round_index=1)

    assert decision.round_index == 1
    assert decision.next_patterns[0] == "Каин"
    assert "дэймосы" not in decision.next_patterns
    assert not decision.is_sufficient


@pytest.mark.asyncio()
async def test_research_controller_falls_back_without_llm() -> None:
    cid = uuid4()
    state = ResearchState(
        user_query="Расскажи о Дрейке",
        pattern_hits=[PatternHit(pattern="Дрейк", chunk_id=cid)],
        research_notebook=[
            ResearchNotebookEntry(
                entry_id="cluster_1",
                title="Pattern cluster",
                patterns=["Дрейк"],
                chunk_ids=[cid],
                text_excerpt="Дрейк говорит с Кэт и вспоминает Матильду.",
            ),
        ],
    )

    decision = await decide_next_research_step(state=state, llm=None, round_index=0)

    assert decision.round_index == 0
    assert "Кэт" in decision.next_patterns or "Матильда" in decision.next_patterns
