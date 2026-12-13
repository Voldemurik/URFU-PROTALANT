from techdoc_assistant.config import AnswerConfig, Config, RetrievalConfig
from techdoc_assistant.prompts import NO_ANSWER_MARKER, STRICT_SYSTEM_PROMPT


class ReverseScorer:
    def __init__(self):
        self.calls = []

    def score(self, query, texts):
        self.calls.append((query, texts))
        return list(range(len(texts)))


def test_cross_encoder_reranks_only_candidate_window(offline_pipeline):
    before = offline_pipeline.retrieve("перегрев шпинделя", top_k=5)
    offline_pipeline.config.retrieval.reranker_model = "test-cross-encoder"
    offline_pipeline.config.retrieval.reranker_candidates = 3
    scorer = ReverseScorer()
    offline_pipeline.retriever.set_reranker(scorer)
    after = offline_pipeline.retrieve("перегрев шпинделя", top_k=5)
    assert [h.chunk.chunk_id for h in after[:3]] == [
        h.chunk.chunk_id for h in reversed(before[:3])
    ]
    assert "rrf" in after[0].details and "reranker" in after[0].details
    assert len(scorer.calls[0][1]) == 3


def test_reranker_is_disabled_by_default(offline_pipeline):
    hits = offline_pipeline.retrieve("перегрев шпинделя")
    assert hits and all("reranker" not in hit.details for hit in hits)


def test_reranker_config_is_loaded():
    cfg = Config.from_dict(
        {
            "retrieval": {
                "reranker_model": "BAAI/bge-reranker-v2-m3",
                "reranker_candidates": 12,
            }
        }
    )
    assert cfg.retrieval.reranker_model == "BAAI/bge-reranker-v2-m3"
    assert cfg.retrieval.reranker_candidates == 12


def test_strict_prompt_and_second_pass_reject_unsupported_answer(offline_pipeline, fake_llm):
    fake_llm.responder = lambda system, user: (
        "REJECT" if "Проверяемый ответ:" in user else "Выдуманное значение 42 [1]."
    )
    offline_pipeline.config.answer = AnswerConfig(prompt_profile="strict", verification=True)
    answer = offline_pipeline.ask("Какой пароль администратора?")
    assert answer.text == NO_ANSWER_MARKER
    assert answer.refused
    assert answer.citations == []
    assert fake_llm.calls[0][0] == STRICT_SYSTEM_PROMPT
    assert len(fake_llm.calls) == 2


def test_second_pass_keeps_supported_answer(offline_pipeline, fake_llm):
    fake_llm.responder = lambda system, user: (
        "SUPPORTED" if "Проверяемый ответ:" in user else "Код E12 [1]."
    )
    offline_pipeline.config.answer = AnswerConfig(prompt_profile="strict", verification=True)
    answer = offline_pipeline.ask("Какой код ошибки означает перегрев шпинделя?")
    assert answer.text == "Код E12 [1]."
    assert not answer.refused
    assert answer.citations


def test_answer_config_validation():
    import pytest

    with pytest.raises(ValueError, match="prompt_profile"):
        AnswerConfig(prompt_profile="unknown")
    with pytest.raises(ValueError, match="положительными"):
        RetrievalConfig(reranker_candidates=0)
