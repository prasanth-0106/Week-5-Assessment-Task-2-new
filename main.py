"""Task 2: retries with tenacity, and parallel async calls."""
import asyncio
import logging
import os
import sys
import time

import httpx
import openai
from dotenv import load_dotenv
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
logging.getLogger("httpx").setLevel(logging.WARNING)
log = logging.getLogger("retry")

MODEL = os.getenv("OPENAI_MODEL", "gpt-6-luna")
FAIL_QUESTION = "This call fails on purpose"
QUESTIONS = ["What is Python?", "What is an API?", "What is a rate limit?",
             "What is async?", FAIL_QUESTION, "What is a semaphore?",
             "What is an LLM?", "What is a token?", "What is JSON?", "What is jitter?"]


def is_retryable(error: BaseException) -> bool:
    return (isinstance(error, openai.APIStatusError)
            and (error.status_code == 429 or error.status_code >= 500))


def log_retry(state):
    log.info("Attempt %d failed (%d) -> wait %g s", state.attempt_number,
             state.outcome.exception().status_code, state.next_action.sleep)


@retry(wait=wait_exponential(min=1, max=20), stop=stop_after_attempt(5),
       retry=retry_if_exception(is_retryable), before_sleep=log_retry, reraise=True)
async def call_with_retry(operation):
    """Run any async LLM operation with retries."""
    return await operation()


def make_error(status: int) -> openai.APIStatusError:
    response = httpx.Response(status, request=httpx.Request("POST", "https://mock"))
    classes = {401: openai.AuthenticationError, 429: openai.RateLimitError}
    error_class = classes.get(status, openai.InternalServerError)
    return error_class(f"Mock {status}", response=response, body=None)


def make_mock(status=429, failures=2):
    async def mock():
        mock.calls += 1
        if mock.calls <= failures:
            raise make_error(status)
        log.info("Attempt %d succeeded", mock.calls)
        return "ok"

    mock.calls = 0
    return mock


def make_ask(use_mock: bool, client=None):
    async def ask(question: str) -> str:
        async def operation():
            if use_mock:
                await asyncio.sleep(0.6)
                if question == FAIL_QUESTION:
                    raise RuntimeError("Simulated failure")
                return f"Mock answer to: {question}"
            # An invalid model name makes one real call fail
            model = "invalid-model" if question == FAIL_QUESTION else MODEL
            response = await client.chat.completions.create(
                model=model, messages=[{"role": "user", "content": question}],
                max_completion_tokens=300,
                **({"reasoning_effort": "none"} if model.startswith("gpt-6") else {}))
            return response.choices[0].message.content

        return await call_with_retry(operation)

    return ask


async def run_sequential(ask, questions):
    start = time.perf_counter()
    for question in questions:
        try:
            await ask(question)
        except Exception as error:
            log.info("Failed: %s (%s)", question, type(error).__name__)
    return time.perf_counter() - start


async def run_parallel(ask, questions, limit=3):
    semaphore = asyncio.Semaphore(limit)

    async def limited(question):
        async with semaphore:
            return await ask(question)

    start = time.perf_counter()
    results = await asyncio.gather(*map(limited, questions), return_exceptions=True)
    return results, time.perf_counter() - start


async def main():
    print("--- 429 twice, then success ---")
    await call_with_retry(make_mock(429, 2))

    print("\n--- 401 is not retried ---")
    mock = make_mock(401, 5)
    try:
        await call_with_retry(mock)
    except openai.AuthenticationError:
        print(f"401 raised after {mock.calls} attempt")

    use_mock = "--mock" in sys.argv or not os.getenv("OPENAI_API_KEY")
    client = None if use_mock else openai.AsyncOpenAI(max_retries=0)  # tenacity retries
    ask = make_ask(use_mock, client)
    print(f"\n--- 10 questions ({'MOCK' if use_mock else MODEL}) ---")
    sequential = await run_sequential(ask, QUESTIONS)
    results, parallel = await run_parallel(ask, QUESTIONS)
    for question, result in zip(QUESTIONS, results):
        status = "FAILED" if isinstance(result, Exception) else "OK"
        print(f"{status:<6} | {question}")
    print(f"\nSequential {sequential:.1f} s | Parallel (limit 3) {parallel:.1f} s")


if __name__ == "__main__":
    asyncio.run(main())
