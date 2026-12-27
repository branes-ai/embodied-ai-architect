# Session 2026-12-26/27 -- Drone readiness, prompt audit, Sonnet 5.6 migration, tool fixes

**Repo:** `branes-ai/embodied-ai-architect`
**Landed on `main`:** PR #250 (docs), PR #251 (fix, released as 1.17.2)
**Filed:** epics #243–#249; graphs issues branes-ai/graphs#466 and #467

## Drone design-readiness assessment and epics

- Assessed what the repo needs before it can carry a drone design end to end, and
  wrote it up as a Claude Doc ("Embodied AI Architect — drone design readiness
  assessment and epic roadmap").
- Filed seven sprint epics, #243 (E0 Foundation: make graphs and
  embodied-schemas real dependencies) through #249 (E6).
- The offer to tidy older issues (close #182, fold #194 into #181, move the
  cloud-API issues, add milestones) got no answer, so nothing was changed.

## Prompt audit of the Claude Code config (PR #250)

- The architect commands now call `.venv/bin/branes`, and present-tense wording
  replaces wording written relative to past migrations.
- `CLAUDE.md` now lists all 30 CLI groups.
- A follow-up commit restored the graphs line: `graphs.estimation` is the live
  module, and `graphs.analysis`/`graphs.ir` are deprecated shims.
- Outside this repo: the user-level `complete-pr`, `resolve-pr-reviews` and `wrapup`
  commands were deleted in favour of the `pr-workflow` plugin. The dotfiles repo
  lost an old `resolve-issue` skill, and `cpp-model-invariant` was tightened.
- The audit's first pass missed the skills under `~/.claude/skills` because
  `find` does not follow that symlink. They were audited afterwards.

## Environment

- `.venv` had been built on Python 3.12, which is no longer installed. It was
  rebuilt on 3.14 with all extras, plus `onnxscript`, which the new torch ONNX
  exporter needs.
- graphs 0.8.0, branes-silicon and embodied-ai-schemas 0.76.0 are installed
  editable from `../graphs`.

## Model migration and tool fixes (PR #251)

- **Model.** `claude-sonnet-4-20250514` was retired (404). The client now defaults
  to `claude-sonnet-5-6` with:
  - effort `medium`;
  - `max_tokens` 16000, since thinking now counts toward it;
  - server-side refusal fallbacks;
  - `refusal` handling.

  The agent sends content blocks back unchanged, so thinking blocks survive the
  model's history check.
- **Live tests.** 14 of 18 passed after graphs was installed; before that, 15
  failed because the verdict tools were not registered. The four failures traced
  to:
  - **`full_analysis_basic` timeouts (two cases).** The model sweeps batch sizes,
    and graphs' shape propagation runs a real CPU forward pass: 18 s at batch 1,
    122 s at batch 8, more than 4 min at batch 64. Filed as graphs#466 (use fake
    tensors).
  - **`power_fail_tight` and `latency_fail_tight`.** The tool and the model were
    both right; the test scored any "PASS" in the reply as the verdict. Fixed: the
    first whole-word verdict counts, and text matching ignores whitespace.
- **`@profile` hardware names.** The tool schemas advertise
  `Jetson-Orin-AGX-64GB@15W`, but `UnifiedAnalyzer` rejected it. `_analyze_model`
  now splits the profile off into `thermal_profile`.

  Side effect: the AGX at 15W estimates 5.0 W, a PASS against 5 W, so the
  `power_fail_tight` answer is now debatable. It passed when rerun.
- **Slow hardware listing.** `list_available_hardware` with aliases took about
  82 s, because every mapper build re-parses about 141 embodied-schemas YAML files
  with no cache and the pure-Python loader. This also slows every analysis call.
  Filed as graphs#467.
- **Live API gate.** The live tests ran whenever `ANTHROPIC_API_KEY` was set, and
  one local run spent money before it was stopped. They now need `--live-api` too:
  the `requires_api` marker, enforced in `conftest.py`.
- **Failures only with graphs installed.** Three tests failed once graphs was
  present:
  - **`hw_explorer` gave no verdict when data was missing** (32 of 48 registry
    entries have no price). `architecture_composer` could therefore pick an
    unpriced part as if it met the cost cap. Main's #242 fixed the same bug
    independently, and its version (0 counts as a known value) was kept.
  - **TPU-v4 has no FP32 path,** so the test now asks for BF16.

## Merge with #242

The user's merge of main kept the branch's `_filter_by_constraints` but main's
tests, which disagree on zero, and it left two unused imports that failed Lint.
Commit b1ad991 took main's implementation and tests, adding one assertion on top,
rather than force-pushing a redone merge.

## Decisions

- graphs does not go in `requirements.txt`. The planned home is a `[graphs]` extra
  served from a private index (E0 #243), because the package publishes to PyPI
  and cannot depend on a git URL.
- Performance fixes for analysis go to graphs (#466, #467) rather than into
  workarounds here.
- When the tool reports an unsupported precision, its error is returned as it is,
  because it names the precisions that work. The model recovers from it.

## Open

- graphs#466 (batch-size tracing cost) and graphs#467 (catalogue re-parsing, slow
  `list_all_skus`). graphs#467 also proposes that the analyzer resolve `@profile`
  names itself.
- E0 #243: a `[graphs]` extra, and moving `llm/graphs_tools.py` off the deprecated
  `graphs.analysis`/`graphs.ir` imports.
- `full_analysis_basic` keeps timing out until graphs#466 lands.
