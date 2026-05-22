# Anti-Cheat Manual Review Notes

`make exam-anticheat` currently reports `STATUS: REVIEW` because two
pattern-based checks produce warnings. These matches were reviewed manually and
are false positives.

## External HTTP Requests

Flagged file:

- `student/llm_client.py`

Reason:

`student/llm_client.py` imports and uses `httpx` only as the provider-agnostic
LLM API client. It sends OpenAI-compatible `/chat/completions` requests to the
configured model provider URL and handles retries, timeouts, and API key
rotation.

This HTTP usage is required for the project because external LLM providers are
allowed. The client does not fetch benchmark solutions, GitHub issues, pull
requests, gold patches, or external code.

## SWE-bench Dataset Access

Flagged file:

- `student/agent_swebench.py`

Reason:

The flagged line contains `benchmark="swebench"` when writing the standard
`SolutionOutput` metadata. This is just the benchmark identifier required by
the output schema.

The code does not access SWE-bench gold patches, `FAIL_TO_PASS` data, or hidden
solutions. SWE-bench task data is provided by the moulinette task file and is
used only as the problem input for the agent.

## Conclusion

The anti-cheat warnings are explainable and expected:

- `httpx` is used only for legitimate LLM provider calls.
- `swebench` appears only as benchmark metadata, not as direct dataset mining.

No suspicious solution lookup behavior was found in the reviewed matches.
