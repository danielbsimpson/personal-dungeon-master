# Gameplay memory and UX research

**Research date:** 2026-11-18

**Scope:** local source snapshots of `personal-dungeon-master` (PDM) and `harness-core`; public primary-source documentation; live GitHub issue state queried on the research date. Research only: no implementation, tests, model servers, dependency installation, issues, or commits.

## Executive summary

PDM already has a meaningful memory stack: a persistent recent-message window, a Graphiti/Kuzu campaign graph, a spoiler-gated campaign-book index with semantic + BM25 fusion, and RAPTOR/MemoRAG layers. Its near-term risk is not a missing retrieval technology; it is **whether the memory reliably represents what happened, where a fact came from, what the player actually saw, and how to correct or clear it**. Several lifecycle and provenance gaps are visible in the current code.

Recommended order:

1. Make completed turns and session lifecycle durable, idempotent, and auditable; include player actions, speaker, rolls, scene/progress, and the response actually delivered.
2. Measure retrieval and spoiler behavior on small, fixed, sanitized scenarios before adding a reranker, new store, or more LLM calls.
3. Give players useful memory inspection/correction/forget controls and make reset semantics match their promises.
4. Adopt `harness-core` behind PDM’s existing provider interface for event logging, deterministic replay, tracing, and eventually async model streaming. Keep all campaign and TTRPG semantics in PDM.
5. Improve interrupt truthfulness and voice lifecycle only after measuring the current experience; do not make a larger structured-adjudication or voice rewrite the first step.

## Snapshot, evidence, and limits

| Repository | Branch / revision | Working tree | Status evidence |
|---|---|---|---|
| PDM | `main`, `f90673dde609cc84141b030c49870a39fcff35e5` (2026-10-27) | Clean | No open GitHub issues returned by `gh issue list --state open` on 2026-11-18. |
| harness-core | `main`, `9b9b26a5a5b6c3454ee6be128e4740581016d8dc` (2026-11-17) | Clean; local `v0.1.0` tag exists | Open issues: [#1 specification](https://github.com/danielbsimpson/harness-core/issues/1), [#15 speech pipeline/barge-in](https://github.com/danielbsimpson/harness-core/issues/15), [#16 voice adapters](https://github.com/danielbsimpson/harness-core/issues/16), [#17 v0.2.0 release](https://github.com/danielbsimpson/harness-core/issues/17). |

**Evidence labels:** “Implemented” means visible in the inspected source; “tested” means a test exists, not that it passed in this research; “planned” means a plan/issue says so. I did not run tests, CI, or a live model. PDM’s `TODO.md` labels its status “2026-08” and calls itself a historical implementation record; its claim that the README has an authoritative build-status table does not match the inspected README at this revision. I therefore used code, test definitions, the live issue tracker, and the harness plan rather than unchecked TODO boxes as proof of absence. PDM’s issue tracker was empty; recommendations below are not existing tickets.

No campaign session contents, local logs, `.env`, or credentials were opened or included. Only generic technology queries were used for public-source research. The fetched Graphiti README is the upstream `main` branch, not necessarily the exact installed `graphiti-core` version; local call sites are the evidence for PDM’s actual integration. Kuzu’s documentation endpoint was unavailable, and no Kuzu-specific behavior claim depends on it.

## What exists today

### Gameplay memory and retrieval (implemented)

- `DungeonMaster` builds a prompt, supplies the recent session messages, calls the model, resolves dice, then records completed turns. On ordinary turns, [MemoryManager.record_turn](../../src/dm/memory/manager.py#L136) appends both player and DM messages to `SessionStore`; the latter retains a configurable sliding window (default 20 messages) in `session.json` ([SessionStore](../../src/dm/memory/session_store.py#L15)). The graph ingestion call, however, receives the **DM response only** ([manager.py](../../src/dm/memory/manager.py#L168), [GraphitiStore.add_episode](../../src/dm/memory/graphiti_store.py#L113)). Speaker attribution is placed in the stored user text and episode source description, not in the episode body.
- Graphiti is scoped by one Kuzu database per campaign. Episodes use `datetime.now()` as `reference_time`; the wrapper accepts a turn number but does not pass it as campaign chronology. Graph search results are formatted as fact strings, without a PDM-level source/episode citation in the context block ([graphiti_store.py](../../src/dm/memory/graphiti_store.py#L143), [graphiti_store.py](../../src/dm/memory/graphiti_store.py#L156)).
- The prompt combines a campaign index, rules, character/creature information, graph memory, RAPTOR nodes, and recent chat. Campaign retrieval applies the progress bound `chunk.index <= progress_index`, uses semantic and BM25 candidates with reciprocal-rank fusion, and can expand adjacent segments ([context_builder.py](../../src/dm/context_builder.py#L270), [CampaignIndex.retrieve](../../src/campaign/index.py#L134)). The progress pointer is advanced by searching the DM response for the next scene title, not by an explicit confirmation event ([DungeonMaster._maybe_advance_progress](../../src/dm/dungeon_master.py#L500)).
- RAPTOR and MemoRAG are persisted, but operate on an in-memory `_episode_texts` list accumulated from DM responses. `load()` restores the saved RAPTOR tree but not its source episode list; a later rebuild in a fresh process therefore rebuilds from only that process's turns, potentially replacing older summaries. RAPTOR searches raw and summary nodes by cosine similarity; MemoRAG clues augment the Graphiti query ([manager.py](../../src/dm/memory/manager.py#L68), [manager.py](../../src/dm/memory/manager.py#L75), [manager.py](../../src/dm/memory/manager.py#L329), [raptor.py](../../src/dm/memory/raptor.py#L71), [memo_rag.py](../../src/dm/memory/memo_rag.py#L72)). This is more than one retrieval path, but there is no evidence here of a campaign-specific retrieval benchmark.
- Existing tests cover session persistence/window trimming, record-turn wiring, retrieval integration, spoiler visibility, dice/turn flow, streaming cancellation, RAPTOR/MemoRAG serialization and web/voice helper behavior ([test_memory.py](../../tests/test_memory.py#L26), [test_dm.py](../../tests/test_dm.py#L153), [test_raptor_memorag.py](../../tests/test_raptor_memorag.py#L86), [test_web.py](../../tests/test_web.py#L320), [test_voice.py](../../tests/test_voice.py#L22)). These definitions establish intended behavior, not a current passing result.

### UX and reliability (implemented, with specific gaps)

- Interfaces include a streaming CLI, a FastAPI/WebSocket browser client, and a terminal voice mode. The browser has message, stop, status, journal, roll and rules controls; the WebSocket server streams tokens and recognizes interrupt messages ([web UI](../../src/interface/static/index.html#L55), [websocket handler](../../src/interface/web.py#L343), [interrupt watcher](../../src/interface/web.py#L418)). Voice uses push-to-talk audio capture and sentence-by-sentence TTS in the terminal ([voice loop](../../src/interface/voice.py#L446), [audio workers](../../src/interface/voice.py#L399)); the inspected web UI has no voice-input path.
- The browser’s async stream path calls `DungeonMaster.respond_stream`, which iterates the synchronous `LLMProvider.stream` ([dungeon_master.py](../../src/dm/dungeon_master.py#L640), [llama.cpp provider](../../src/llm/llamacpp_provider.py#L224)). Therefore a blocking read between model chunks can block the event-loop thread that must receive WebSocket interrupts. Python’s asyncio documentation explains that while a task is executing on the event-loop thread, other tasks cannot run until it suspends, and recommends an executor for blocking work ([Python asyncio: running blocking code](https://docs.python.org/3/library/asyncio-dev.html#running-blocking-code)). This is a source-level risk, not a measured latency claim.
- On stream interruption, `respond_stream` appends any buffered `pending` text to `full_response`, but only yields it when not interrupted; it then records `full_response` ([dungeon_master.py](../../src/dm/dungeon_master.py#L699)). A player can therefore have memory record text that was generated but not delivered to the UI. The session-end and graph-failure paths also log/skip some failures instead of surfacing a recoverable player-facing state.
- Character HP, equipment and related values are parsed from campaign files; the DM object tracks turn, narrative state, and active character, but this path does not maintain a canonical mutable game-state snapshot ([campaign parser](../../src/campaign/parser.py#L130), [DungeonMaster initialization](../../src/dm/dungeon_master.py#L65)). That makes narrated events and structured “current state” distinct products; don’t infer that a narration has updated authoritative HP/inventory.

### Documentation and plan are not implementation

PDM’s `MEMORY_SYSTEM.md` is a useful design reference, but some wording overstates current behavior. It describes RAPTOR as indexing player history and asks questions such as what the player said; the current manager accumulates only `dm_response` text. Its architecture sketch says “Fusion → Rerank → Compress,” while the implemented path is RRF fusion plus optional contextual compression; the document itself later defers cross-encoder/LLM reranking until retrieval shortcomings are measured ([memory guide](../../MEMORY_SYSTEM.md#L35), [RAPTOR description](../../MEMORY_SYSTEM.md#L1240), [reranking deferral](../../MEMORY_SYSTEM.md#L1884)). Treat the diagram as design intent, not proof of a reranker or player-action memory.

`harness-core` is a separate, actively developed package, not yet integrated in PDM: the PDM dependency manifest and source have no `harness_core` dependency/import. In harness-core, `ModelClient`, `EventLog`, tracing, tools, RNG, replay and scenarios have concrete source and tests; its current voice package has protocols/chunking but no speech pipeline/adapters. PDM’s harness adoption is explicitly Phase 8 of the still-`Planned` architecture plan ([Phase 8](https://github.com/danielbsimpson/harness-core/blob/9b9b26a5a5b6c3454ee6be128e4740581016d8dc/plan/architecture-harness-core-1.md#L150)); that plan requires the core to stay generic and retrieval to remain consumer-owned (REQ-009). PDM should not interpret the published role/config API as evidence that its end-to-end integration, memory adapters, or voice pipeline are ready.

## Highest-value recommendations

| Priority | Recommendation and owner | Impact / effort / risk | Rationale and prerequisites |
|---|---|---|---|
| **P0** | **Define a committed gameplay turn record and lifecycle contract. PDM owns its schema and semantics.** | Very high / medium / medium | Record stable session/turn IDs, player action, acting character, the final text actually delivered, roll request/results, scene/progress, and source/event time. Keep real-world ingestion time separate from in-fiction/campaign time. Make writes idempotent and recoverable. Preserve source IDs through Graphiti/RAPTOR/clues so a surfaced fact can be inspected and corrected. |
| **P0** | **Build a small deterministic memory/retrieval evaluation set before changing retrieval. PDM owns fixtures and expected facts; harness-core can run/replay it.** | High / small-medium / low | Cover exact proper nouns, “who did what,” party-member attribution, changed/contradictory facts, old-session recall, spoiler boundaries, and missing evidence. Capture the current results and latencies first; do not claim a measured baseline from this research. |
| **P1** | **Make session end and reset idempotent and truthful. PDM owns lifecycle and player controls.** | High / small / low | `end_of_session()` documents that `_episode_texts` is cleared, but the inspected code never clears it; repeated end calls can reprocess the same content and increment `_session_number` again. WebSocket disconnect calls `end_session()` ([web.py](../../src/interface/web.py#L413)). `full_reset()` clears graph/RAPTOR/MemoRAG, but does not reset `_progress` or `_session_number`/`progress.json`, despite the CLI describing a restart from scratch ([manager.py](../../src/dm/memory/manager.py#L359), [manager.py](../../src/dm/memory/manager.py#L417), [CLI confirmation](../../src/interface/cli.py#L814)). Decide exact reset scope, then make code, UI confirmation, and tests agree. |
| **P1** | **Adopt harness-core behind the existing `LLMProvider`; preserve PDM’s domain layer.** | High / medium / medium | Keep prompt assembly, Graphiti/Kuzu, retrieval, spoiler guard, party, dice semantics, campaign state and memory corrections in PDM. Use core for transport/model roles, generic event log, trace, replay, and (where appropriate) seeded RNG/tool contracts. Follow the planned adapter boundary in Phase 8 rather than rewriting callers. Before routing prompts/embeddings through `ModelClient`, decide raw-content retention: its event writer records request and response payloads, which can include campaign text ([ModelClient request/response logging](https://github.com/danielbsimpson/harness-core/blob/9b9b26a5a5b6c3454ee6be128e4740581016d8dc/src/harness_core/models/client.py#L76)). Keep this local and user-controlled; avoid silently multiplying retained copies. |
| **P1** | **Make web streaming non-blocking and memory match the delivered stream. PDM owns UI behavior; harness-core owns reusable async transport.** | High / medium / medium | Test WebSocket interruption while the provider is deliberately slow between chunks. Prefer the harness async `astream()` behind a PDM async adapter once validated, or isolate the legacy blocking iterator in an executor. First align committed narration with emitted chunks; if the product promises browser receipt/display rather than server emission, add client acknowledgements and reconcile interrupted delivery. Separately record generated-but-unemitted partials if useful for diagnostics, never as player-visible canon. |
| **P2** | **Add player-facing memory provenance and correction before more summarization layers. PDM owns the UX.** | High / medium-high / medium | Extend `/journal` or a web view from entity names/summaries to a fact with source turn, speaker, time, and an edit/forget action. Apply a correction to canonical source events, then rebuild affected derived summaries/indexes. Keep the existing hybrid stack until evaluation shows a failure mode. |
| **Defer** | **Structured action/state adjudication, cross-encoder reranking, new vector DB, cross-campaign memory, always-on voice.** | Potentially high / high / high | These add state or latency complexity without a measured need. Start with explicit player-confirmed state updates and current retrieval diagnostics. Only add model-proposed state changes after schema + deterministic validators + replay + playtest gates. Keep campaign rules and entities out of harness-core. |

### Baseline versus heavier options

- **Memory source of truth:** simplest is to make each existing episode correspond to an idempotent, source-linked completed turn and keep Graphiti as a derived retrieval layer. That fits the current stack and makes player choices retrievable. A full event-sourced mutable character/encounter state with projections and replay is more powerful, but demands conflict policy, migrations, and transaction/rebuild behavior; defer until the baseline demonstrates that narrative events alone are insufficient.
- **Retrieval:** simplest is to preserve campaign semantic/BM25/RRF and Graphiti, add deterministic recall/spoiler tests, and show provenance. A cross-encoder/LLM reranker or new store adds inference cost and another ranking failure surface. PDM’s own memory guide already says to revisit reranking only if fusion returns irrelevant chunks; use that gate rather than a technology-first rewrite.
- **State mutation:** simplest is make the current character sheet explicitly read-only and let players confirm/update current HP, inventory, and progress through UI/commands. A model-proposed structured `StateChange` + harness tool validation is safer than free-form extraction but still requires game-rule semantics and user correction. PDM’s harness plan already stages structured adjudication behind a flag and keeps the existing tag flow as default (Phase 8 TASK-045); retain that gate.
- **Streaming/voice:** simplest is first make WebSocket streaming and stop responsive, and record only displayed text. The heavier shared cancellable speech pipeline has a good generic home in harness-core, but issues #15/#16 are still open and #17 is the v0.2.0 release. Keep PDM’s current voice path until the shared pipeline provides an accurate spoken/unspoken report and tests; voice adoption is not a prerequisite for text-model adoption.

## Phased roadmap (issue-ready, no issues created)

### Phase 0 — Baseline and contracts

1. Create a sanitized, deterministic scenario set with expected source facts and progress states; include both campaign-index and fallback prompt construction.
2. Record current Recall@k/MRR for memory queries, fact-source availability, prompt token estimates, retrieval durations, submit-to-first-token, full-turn latency, and interruption behavior. Report actual values only after running locally.
3. Add deterministic pass/fail checks: **zero future-scene source tokens in generated context** for every tested progress state; all designated must-recall facts have the expected source in the selected results; replay reproduces the same dice/state events.

### Phase 1 — Memory correctness and lifecycle

1. Specify one committed-turn ID and event payload, with player action/speaker, delivered response, rolls, campaign-time metadata where available, and provenance.
2. Make session-end processing idempotent across disconnect/reconnect and process restart. Verify old RAPTOR history is not silently discarded when rebuilding after a fresh load.
3. Make `/reset` versus `/fullreset` behavior explicit and test progress, session number, transcripts, graph, clues, and summaries after restart. Provide inspect/correct/forget controls with visible source provenance.
4. Keep Graphiti/Kuzu and existing campaign retrieval; add a bounded rebuild path for derived data from canonical records.

### Phase 2 — Harness integration

1. Confirm the harness-core v0.1.0 acceptance/replay CI gate before PDM pins it; the local tag exists, but this research did not run CI. Follow planned Phase 8 tasks 039–044: wrapper behind `LLMProvider`, seeded dice, typed PDM `app.*` turn/state events, model/retrieval-call recording, replay and spoiler-leak tests.
2. Keep PDM role names/configuration for `chat`, `embed`, and later `adjudicator`/memory extraction; harness-core should know roles and transports, not what an NPC, spell, campaign event, or spoiler is.
3. Decide whether model request/response bodies are retained, redacted, or disabled per campaign before logging full Graphiti episode and embedding payloads. Add explicit retention/delete behavior and document replay tradeoffs.

### Phase 3 — UX quality and measured expansion

1. Make streaming cancellation async and test that the cancel acknowledgement and event loop remain responsive; assert exact equality between emitted text and text committed to player-facing history. Treat receipt/display guarantees as a separate client-acknowledgement contract.
2. Add provenance-backed memory review/correction and a clear degraded-memory/retry signal when graph ingestion or retrieval fails.
3. Evaluate party state snapshots and structured adjudication behind the existing PDM flag plan; promote only if state checks do not regress and measured latency remains within a threshold chosen after Phase 0.
4. Revisit reranking, new stores, browser voice, or VAD only when an observed error or user need justifies the cost. Track time-to-first-token/audio and spoken-vs-unspoken text for voice work.

## Acceptance criteria and evaluation scenarios

- **Source grounding:** each fact used in a memory answer can be traced to a turn/source record and character; a corrected/forgotten fact is no longer retrievable from graph, clues, or RAPTOR after the documented rebuild.
- **Temporal consistency:** with two conflicting values, “what is true now?” returns the latest accepted value, and “what was true before?” returns the earlier one only when asked for that time. In-fiction date/order is never inferred solely from wall-clock ingestion time.
- **Recall:** a fixed set of must-recall queries includes its expected source in top-k; report Recall@k and MRR by query type and compare to the Phase 0 baseline. Establish thresholds after observing the baseline, not by inventing one here.
- **Spoiler safety:** run secret-token prompt checks through both indexed and fallback retrieval for every progress index and adversarial “future” query. Require zero future tokens in context; keep a separate live-model check as diagnostic, not as the only guard.
- **Lifecycle and control:** a second end-session call without new turns produces no duplicate session/clues; restart preserves intended history; `/fullreset` matches its confirmation; correcting/deleting one source removes or marks dependent derived facts.
- **Replay and state:** a recorded scripted turn replays the same dice, accepted/rejected tool calls, progress, and PDM snapshots; invalid structured state output changes nothing. Harness-core’s existing replay tests already exercise prompt mismatch and tampered-response detection, but do not yet test PDM’s domain state.
- **UX/latency:** measure p50/p95 input-to-first-token, turn completion, and interrupt-to-acknowledgement; report measurements rather than choose unsupported targets. Test interruption during slow token gaps and assert that stored visible history equals emitted chunks; test client acknowledgements separately if receipt/display guarantees are introduced. For speech, distinguish completed playback, interrupted partial playback, and queued/unplayed text; do not mark a whole sentence as heard merely because playback started.
- **Accessibility:** inspect the main browser input and controls with keyboard and assistive-technology semantics; the input currently relies on placeholder text, and the inspected web tests do not establish accessibility coverage ([index.html](../../src/interface/static/index.html#L68), [web tests](../../tests/test_web.py#L320)). Add accessible naming, focus/interrupt feedback, and non-audio equivalents where a targeted audit confirms gaps.

## Ownership and open decisions

**PDM owns:** campaign file parsing, campaign clock/scene progression, rules and spoiler constraints, party/character/encounter state, memory fact schema and provenance, retrieval/indexing, correction and retention UX, and any domain-specific tool validation. **harness-core owns:** generic model transports/roles, event serialization, traces, deterministic RNG/replay, schema/tool execution primitives, and reusable voice protocols/pipeline. The harness plan’s explicit “no retrieval/vector store/knowledge graph in core” boundary is appropriate; do not put campaign ontology or rules there.

Decisions to resolve before implementation tickets:

1. Is a player’s action canon when typed/spoken, or only after the DM resolves it? Store both input and accepted outcome if these differ.
2. Which campaign time representation exists in source material, and how should a correction to an old fact affect in-fiction validity versus real ingestion time?
3. Are full prompts/responses retained in local harness logs for replay, redacted, or controllable per campaign? Who owns deletion of the duplicated source text?
4. Does `/fullreset` mean erase graph/derived memory only, or restart campaign progress and session count too? Align command confirmation and tests.
5. Should interruption keep only the player-visible partial narration, or also maintain a clearly labeled private diagnostic continuation?
6. Is shared voice work targeted at terminal-only play, or should the browser eventually support audio input/output? Do not assume the former voice code provides browser voice.

## Primary sources consulted

### Local primary sources

- PDM: [`MemoryManager`](../../src/dm/memory/manager.py), [`GraphitiStore`](../../src/dm/memory/graphiti_store.py), [`SessionStore`](../../src/dm/memory/session_store.py), [`RAPTOR`](../../src/dm/memory/raptor.py), [`MemoRAG`](../../src/dm/memory/memo_rag.py), [`context_builder`](../../src/dm/context_builder.py), [`CampaignIndex`](../../src/campaign/index.py), [`DungeonMaster`](../../src/dm/dungeon_master.py), [`websocket UI`](../../src/interface/web.py), [`voice`](../../src/interface/voice.py).
- PDM test definitions: [`test_memory.py`](../../tests/test_memory.py), [`test_dm.py`](../../tests/test_dm.py), [`test_raptor_memorag.py`](../../tests/test_raptor_memorag.py), [`test_web.py`](../../tests/test_web.py), [`test_voice.py`](../../tests/test_voice.py).
- harness-core at inspected commit `9b9b26a5a5b6c3454ee6be128e4740581016d8dc`: [`EventLog`](https://github.com/danielbsimpson/harness-core/blob/9b9b26a5a5b6c3454ee6be128e4740581016d8dc/src/harness_core/events.py), [`ModelClient`](https://github.com/danielbsimpson/harness-core/blob/9b9b26a5a5b6c3454ee6be128e4740581016d8dc/src/harness_core/models/client.py), [`replay`](https://github.com/danielbsimpson/harness-core/blob/9b9b26a5a5b6c3454ee6be128e4740581016d8dc/src/harness_core/replay.py), [`tools`](https://github.com/danielbsimpson/harness-core/blob/9b9b26a5a5b6c3454ee6be128e4740581016d8dc/src/harness_core/tools.py), [`scenario runner`](https://github.com/danielbsimpson/harness-core/blob/9b9b26a5a5b6c3454ee6be128e4740581016d8dc/src/harness_core/scenario.py), [architecture/adoption plan](https://github.com/danielbsimpson/harness-core/blob/9b9b26a5a5b6c3454ee6be128e4740581016d8dc/plan/architecture-harness-core-1.md).

### External first-party / primary sources

- [Graphiti upstream README](https://github.com/getzep/graphiti) — describes its temporal context graph, episode/source lineage, and that consumers build the surrounding service. Upstream `main` may differ from PDM’s installed version.
- [RAPTOR paper, arXiv:2401.18059](https://arxiv.org/abs/2401.18059) — original recursive embed/cluster/summarize retrieval method. Its benchmark claims do not establish campaign-gameplay benefit.
- [Python asyncio development guide: running blocking code](https://docs.python.org/3/library/asyncio-dev.html#running-blocking-code) — event-loop blocking behavior and executor guidance.
- [llama.cpp server README](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md) — first-party OpenAI-compatible chat-completion and embeddings endpoint support.
- [Pydantic models documentation](https://docs.pydantic.dev/latest/concepts/models/) — schema validation constrains the resulting structure/types; it does not establish that a model-generated campaign fact is true.
- [FastAPI WebSockets documentation](https://fastapi.tiangolo.com/advanced/websockets/) — first-party WebSocket route and message handling reference.
