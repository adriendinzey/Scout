"""Settings behave, and the footguns the spec warns about are caught at startup."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from scout.config import Settings


def test_defaults_do_not_spend_money() -> None:
    """An unconfigured checkout must not be able to call a paid API."""
    settings = Settings(_env_file=None)
    assert settings.llm_backend == "fake"


def test_candidate_pool_above_ef_search_is_rejected() -> None:
    """Brindle returns at most ef_search rows from a ranked scan.

    Asking for more does not error at the database — it quietly returns fewer
    rows, which the agent would misread as a genuinely thin result.
    """
    with pytest.raises(ValidationError, match="exceeds ef_search"):
        Settings(_env_file=None, ef_search=64, candidate_pool=100)


def test_candidate_pool_equal_to_ef_search_is_allowed() -> None:
    settings = Settings(_env_file=None, ef_search=100, candidate_pool=100)
    assert settings.candidate_pool == 100


def test_missing_api_key_explains_itself() -> None:
    settings = Settings(_env_file=None, llm_backend="anthropic", anthropic_api_key=None)
    with pytest.raises(RuntimeError, match="SCOUT_LLM_BACKEND=fake"):
        settings.require_anthropic_key()


def test_a_blank_api_key_counts_as_missing() -> None:
    """`ANTHROPIC_API_KEY=` in a .env is unset, not a key.

    An empty string satisfies `is None` checks while being unusable, so the
    failure would land as an authentication error on the first billed call
    instead of at startup where it can be explained.
    """
    for blank in ("", "   ", "\t\n"):
        settings = Settings(_env_file=None, llm_backend="anthropic", anthropic_api_key=blank)
        assert settings.anthropic_api_key is None
        with pytest.raises(RuntimeError, match="ANTHROPIC_API_KEY is not set"):
            settings.require_anthropic_key()


def test_a_real_api_key_is_kept_verbatim() -> None:
    settings = Settings(_env_file=None, llm_backend="anthropic", anthropic_api_key="sk-ant-xyz")
    assert settings.require_anthropic_key().get_secret_value() == "sk-ant-xyz"


def test_ef_search_is_bounded_by_what_both_indexes_accept() -> None:
    """brindle.ef_search takes 1..10000, hnsw.ef_search 1..1000; both are set to it."""
    with pytest.raises(ValidationError):
        Settings(_env_file=None, ef_search=0)
    with pytest.raises(ValidationError):
        Settings(_env_file=None, ef_search=1_001)
    assert Settings(_env_file=None, ef_search=1_000, candidate_pool=100).ef_search == 1_000


def test_every_model_defaults_to_haiku_5_5(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # `_env_file=None` still reads exported variables; this is about the defaults.
    for name in ("SCOUT_MODEL_PARSE", "SCOUT_MODEL_AGENT", "SCOUT_MODEL_ANSWER"):
        monkeypatch.delenv(name, raising=False)
    settings = Settings(_env_file=None)

    assert settings.model_parse == "claude-haiku-5-5"
    assert settings.model_agent == "claude-haiku-5-5"
    assert settings.model_answer == "claude-haiku-5-5"


@pytest.mark.parametrize(
    "chosen",
    [
        {"query_timeout_s": 60.0, "answer_timeout_s": 60.0},
        {"query_timeout_s": 60.0, "answer_timeout_s": 75.0},
        # The answer's own default is held to it as well.
        {"query_timeout_s": 10.0},
    ],
)
def test_an_answer_that_would_use_the_whole_query_is_refused(chosen: dict[str, float]) -> None:
    """It would leave no time to search, and every run would report nothing found."""
    with pytest.raises(ValidationError, match="leaves no time to search"):
        Settings(_env_file=None, **chosen)


def test_the_time_to_search_is_the_query_s_less_the_answer_s() -> None:
    settings = Settings(_env_file=None, query_timeout_s=60.0, answer_timeout_s=15.0)
    assert settings.search_timeout_s == 45.0
