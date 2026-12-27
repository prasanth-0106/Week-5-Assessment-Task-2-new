import asyncio

import openai
import pytest

import main


@pytest.fixture(autouse=True)
def waits(monkeypatch):
    recorded = []

    async def fake_sleep(seconds):
        recorded.append(seconds)

    monkeypatch.setattr(main.call_with_retry.retry, "sleep", fake_sleep)
    return recorded


def test_retries_twice_then_succeeds(waits):
    mock = main.make_mock(429, 2)
    assert asyncio.run(main.call_with_retry(mock)) == "ok"
    assert mock.calls == 3 and waits == [1, 2]


def test_401_is_not_retried(waits):
    mock = main.make_mock(401, 5)
    with pytest.raises(openai.AuthenticationError):
        asyncio.run(main.call_with_retry(mock))
    assert mock.calls == 1 and waits == []


def test_one_failure_keeps_the_others():
    results, _ = asyncio.run(main.run_parallel(main.make_ask(True), main.QUESTIONS))
    assert sum(isinstance(r, Exception) for r in results) == 1
    assert len(results) == 10
