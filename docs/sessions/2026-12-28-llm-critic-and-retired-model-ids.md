# Session 2026-12-27/28 -- Harness documentation, LLM critic flag, retired model IDs

**Repo:** `branes-ai/embodied-ai-architect`
**Landed on `main`:** PR #253 (feat, released as 1.18.0), PR #254 (fix)

## Harness documentation

- Wrote a Claude Doc, "Embodied AI Architect — LLM harness loops". It covers the
  five places the code calls Claude: the chat agent loop, the unified design loop's
  critic, the legacy optimization loop, the SoC runner's planner, and the codebase
  analyzer. Each comes with its settings, a flow diagram for the chat and design
  loops, and a table of 11 gaps.
- The most important gap was that `branes session iterate` never set
  `llm_available`, so the design loop's Claude critic could not be reached.

## LLM critic in `session iterate` (PR #253)

- Added `--use-llm/--no-llm`, off by default because each iteration costs money.
  It sets `llm_available` on every run, and exits 1 without `ANTHROPIC_API_KEY`.
- A failed critic call used to fall back to the heuristic without a word.
  `CriticVerdict` now records `source` and `fallback_reason`, `critic_node` writes
  them as `critic_source`/`critic_fallback_reason`, and the trace shows
  `critic=<source>`.
- The trace prints through rich, which would read a `[llm]` label as markup, so
  the label is `critic=llm`.
- `/architect-loop` documents the flag and asks the agent to report fallbacks.
- The channel-audit test (`test_design_state_channels.py`) caught the two new
  state fields; its table was updated.
- CodeRabbit: no findings. Merged on the first review.

## Retired model IDs (PR #254)

- Anthropic reported 36 failed requests on 2026-12-26 to the retired
  `claude-sonnet-4-20250514`. Their timing fits the period before PR #251 switched
  the default (merged 2026-12-27).
- Checked every source of a model ID: `src/` and `tests/`, the `branes chat
  --model` default, environment and config overrides, and other installs on this
  machine.
  - Left to fix: the `soc_optimizer` experiment, four docs, a stale `build/lib`
    copy, and a dead `~/.local/bin/branes` launcher (its `/usr/bin/python3.12` is
    gone).
- The experiment needed more than the rename: on Sonnet 5.6, `.content` is a list
  of blocks.
  - CodeRabbit raised two findings, both valid and both fixed: `AIMessage.text`
    is not a string before langchain-core 1.0, and a response truncated at
    `max_tokens` was reported as "no valid RTL".
  - Fixing the second also meant routing the architect's ABORT to `END`.
  - Added `tests/test_soc_optimizer_architect.py`.
- Outside the repo (not in git): deleted `build/` and `~/.local/bin/branes`. A
  bare `branes` is no longer on PATH; use `.venv/bin/branes`.

## Open

- The experiment does not send the refusal `fallbacks` that `LLMClient` sends.
  Wiring it through ChatAnthropic needs a live check.
- `~/.local/lib/python3.12/site-packages/embodied_ai_architect-0.5.3.dist-info`
  is left over from the old install. It is harmless and was not touched.
- The other gaps in the harness doc are open, among them: tool errors are not sent
  with `is_error`, there is no prompt caching or usage tracking, and the chat loop
  does not record refusals in its history.
- The CodeRabbit CLI is not installed here, so no local review ran before a push.

## Harness gaps (PRs #256, #257)

The harness doc listed 11 gaps. #253 had already fixed the critic flag. Of the other
ten, nine are fixed and one was declined.

- **#256, the chat loop:**
  - Automatic prompt caching, on for the agent only. A one-off call would pay
    the cache write for nothing.
  - `is_error` on failed tool results.
  - A closing reply at the turn limit. It uses `tool_choice: none`, because
    removing the tools would 400 while history holds `tool_use` blocks.
  - Streaming in `branes chat`.
  - Usage per call-site label.
  - Sanitizing the content after a mid-stream fallback.
  - Precision and power-mode notes in the system prompt. The listed hardware
    names were all valid.
  - CodeRabbit raised two findings, both valid:
    - Executors return most failures as text, so a `ToolFailure` string subclass
      now marks them. A follow-up caught the multi-line returns too.
    - Usage now sums `usage.iterations`, so declined fallback attempts are
      counted.
- **#257, the JSON nodes:**
  - Structured-output schemas for the critic, the planner and the analyzer.
  - The planner falls back to `DEFAULT_PLAN`.
  - The stale "DRAFT" docstrings are rewritten.
  - The critic's per-kind `change` payload has open-ended keys, so its schema
    uses one flat object, and `_normalize_change` maps it back.
  - CodeRabbit raised two findings, both valid: keep a null relaxation `to`, and
    make the analyzer test require all three schemas.
  - `supports_structured_outputs()` checks the class, because `hasattr` on a
    bare `MagicMock` is always true.
- **Declined: running tools in parallel.**
  - The slow tools trace models with `torch._dynamo`, which isn't thread-safe.
    Thread safety was not tested here.
  - The 84 s hardware listing is graphs' uncached YAML parsing, so graphs#467 is
    the fix for that.
- **Process:**
  - #257 was built in a separate worktree while #256's suite ran. It then
    needed a merge of `main`, because #256 was squash-merged.
  - CodeRabbit hit its hourly limit once. The included review was due in 23
    minutes, so it was used instead of the $2 on-demand one.

### Open

- Live check after the merge (`claude-sonnet-5-6`, about $0.08): each of the five
  schemas went through its real node once, and the API accepted all five the first
  time.
  - The critic answered with `source=llm` and four deltas that passed their payload
    checks.
  - The planner returned a 7-task plan, with no fallback.
  - The analyzer found 4 kernels in the `cpp_drone` fixture.
  - None of the calls was cached, as expected for one-off calls.
- The legacy `reason_node`, the research decomposer and the SoC architect node
  still parse JSON from text.
