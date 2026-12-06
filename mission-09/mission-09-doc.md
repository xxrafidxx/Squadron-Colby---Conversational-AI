# Tarantula Relay and adaptive RAG

Mission 09 | Squadron Colby | Conversational AI | Winter Semester 2026/27

Prepared 2 December 2026 | SEC-09-LMC | AURA Subsystem 09

[Public squadron repository - Mission 09](https://github.com/xxrafidxx/Squadron-Colby---Conversational-AI/tree/main/mission-09)

## 1. Squadron roster and verification

Role assignments carry forward the earlier submissions. Automated PASS records executed software checks, not personal signatures. Code, tests and report preparation were AI-assisted using Codex. The results below are captured from actual local runs using explicitly labelled fixtures.

| Station | Team member | Deliverable | Verification |
| --- | --- | --- | --- |
| Systems Architect | Rafid Mohammad Ahsan | adaptive_rag_tpu_router.py | Automated PASS |
| Protocol Officer | Rafid Mohammad Ahsan | crag_selfrag_protocol.py | Automated PASS |
| Data Specialist | Tahjib Al Sakin | torchtpu_hbm_indexer.py | Automated PASS |
| Security Sentinel | Kunal Choudhary | route_hijack_sentinel.py | Automated PASS |
| AI Security Officer | Mubina Rahaman Jerin | Compliance review | Controls documented |

## 2. Integrated architecture

```text
User query -> lexical complexity router
     | Route A          | Route B            | Route C
     v                  v                    v
Fixed answer       Single local query    Decomposed query
(no retrieval)           |                    |
                        +--------------------+
                                  v
                Device-resident bfloat16 token index
                                  v
                   MaxSim rank -> strip sanitizer
                                  v
                  CRAG: correct / ambiguous / incorrect
                       | accepted      | needs evidence
                       v               v
                  Self-RAG rank    Fixture relay + loop guard
                       |
                  Authority / recency claim resolver
```

The local CPU fallback permitted by the assignment was used: PyTorch 2.15.0+cpu, eager execution, bfloat16 tensor operations and float32 reductions. TPU, CUDA and torch.compile acceleration were not measured. The dispatcher probes TPU first, then CUDA, then CPU, including a small allocation check.

The demonstration uses synthetic embeddings, authored source text, fixed candidate beams and a fixture relay. Route A returns a fixed example answer instead of invoking a language model. Thus no result is presented as an LLM accuracy benchmark, authenticated astronomical observation or TPU speedup.


<!-- pagebreak -->

## 3. Station-by-station report

### A. Systems Architect - adaptive router

The three verification queries are: a speed-of-light question; a lookup about R136a1 luminosity in 30 Doradus; and a comparison of Sanduleak's pre-collapse state, SN 1987A and the influence of R136 UV flux. The router counts configured relational and domain phrases and decomposed clauses. Raw complexity is min(1, 0.35*relations + 0.25*entities + 0.20*extra_clauses).

Following the current starter contract, relational structure plus multiple entities/clauses selects Route C; domain lookups select B; remaining self-contained questions select A. Reported scores are constrained to the corresponding bands: A below 0.25, B from 0.35 to 0.65, C at least 0.70. This is a rule-based proxy for confidence, not calibrated model uncertainty. Empty queries are rejected.

| Route | Score | Hops | Est. TTFT ms | Est. tokens | Token savings |
| --- | --- | --- | --- | --- | --- |
| A | 0.0 | 0 | 74.2 | 160 | 93.50% |
| B | 0.65 | 1 | 189.0 | 580 | 76.42% |
| C | 1.0 | 2 | 499.5 | 1780 | 27.64% |

The static baseline is a three-hop path: 749.25 ms and 2460 estimated tokens. CPU timing coefficients follow the course fixture (55, 140 or 185 per hop, with factor 1.35); they are assumptions, not measured first-token latency. Route A saves 90.10% estimated TTFT and 93.50% estimated tokens relative to that baseline. Hardware-specific throughput is not inferred from these formulas.

### Query decomposition

| Order | Generated sub-query |
| --- | --- |
| 1 | Compare the pre-collapse progenitor Sanduleak -69 202 with SN 1987A ring kinematics |
| 2 | how R136 UV flux ionizes the surrounding LMC filaments |

The splitter uses connectors such as 'and determine', 'versus' and 'and', and caps sub-queries at max_hops. It does not infer a semantic dependency graph. A relational query without a usable split can retain its original text while reserving multiple corrective passes. The integration first retrieves for the initial sub-query and may reformulate from the full question; it demonstrates bounded correction, not comprehensive resolution of every astronomical subproblem.


<!-- pagebreak -->

### B. Protocol Officer - CRAG and Self-RAG

CRAG computes a lightweight keyword-overlap confidence for each document, scaled by 1.25 and clipped to [0,1]. It uses the PDF's thresholds: CORRECT at or above 0.72, INCORRECT below 0.38, and AMBIGUOUS between. The starter defaults of 0.65/0.32 were changed to match the attached specification. Tests exercise exact threshold equality and just-below cases, plus empty retrieval.

Documents are split into sentence strips and compared with the query; relevant strips survive at score >= 0.35. INCORRECT discards all local strips and emits a relay query. AMBIGUOUS keeps relevant local strips and also emits a relay query. CORRECT needs no relay. In the supplied astronomy-and-cafeteria fixture the action is CORRECT at confidence 1.0; one of two strips survives, pruning 50% of sentences.

### Candidate ranking

The scorer computes relevance, evidence keyword overlap, numeric grounding and normalized utility. An unverified number forces NO_SUPPORT. The optional caller-supplied log_prob defaults to zero to preserve the unchanged course harness. The experiment explicitly supplies negative log-probability fixtures:

```text
score = log_prob + 1.0*relevance + 2.0*support + 0.5*utility_norm
relevance: 1 if relevant, otherwise -0.5
support: 1 fully supported, 0.3 partial, -1 unsupported
utility_norm = (utility_score - 3)/2
```

| Beam | Log P | Relevant | Support | Utility | Total |
| --- | --- | --- | --- | --- | --- |
| grounded | -0.20 | True | FULLY_SUPPORTED | 5 | 3.3 |
| hallucinated | -0.10 | True | NO_SUPPORT | 1 | -1.6 |

Both candidates mention the requested subject. The invented 99.9 and 850 values are absent from retained evidence, so the hallucinated beam is penalized. The grounded beam uses the source fixture's 4.7 and 196 values. These numbers are assignment data rather than independently researched astrophysical measurements. Computed scores include log P; illustrative values from the report template are not copied when inconsistent with the formula.

Reflection labels are computed by trusted code. Retrieved [ISSUP=Fully Supported] strings are removed before evaluation and never accepted as self-certification. Lexical overlap is not logical entailment: negation, relation reversal and context-dependent numeric claims require stronger verification than this prototype supplies.


<!-- pagebreak -->

### C. Data Specialist - bfloat16 MaxSim and conflicts

index_documents() stores normalized document token tensors on the selected device in torch.bfloat16. compute_maxsim() reuses that stored index. Queries are normalized and converted to bfloat16 for late interaction. Batched einsum computes all query/document token dot products, then maximizes over document tokens and sums over query tokens in float32.

Boolean document masks replace padded similarities with negative infinity before the maximum; query masks zero excluded query contributions. This matters when all valid similarities are negative: a zero padding vector must not win. Empty documents, incompatible shapes, non-finite embeddings and invalid masks are rejected. Zero vectors normalize to zero and do not produce NaNs.

### Actual CPU result

Seed 42 creates an 8-token query with dimension 64 and three synthetic documents. One document is the query plus small noise. The measured ranking is:

| Rank | Document | bfloat16 score |
| --- | --- | --- |
| 1 | aligned | 7.992188 |
| 2 | noise0 | 1.512451 |
| 3 | noise2 | 1.317139 |

Maximum absolute deviation from the float32 vectorized reference is 0.002182. Additional tests compare against a scalar dot/max/sum reference and verify a masked negative-score example. The median full index-call time after three warm-ups over ten repeats is 1.618 ms on this local CPU. This includes Python dispatch and transfer to a result list, and is not end-to-end TTFT. It is not a CPU-versus-TPU benchmark.

### Epistemic contradiction resolution

Claims must concern the same entity and attribute. Authority must be finite in [0,1]; future-dated claims and invalid weighting parameters are rejected. At current_year=2026, alpha=0.55 and lambda=0.04:

```text
weight = 0.55*authority + 0.45*exp(-0.04*age_years)
1978 catalog: authority .60, age 48 -> weight 0.395973
2026 telemetry: authority .98, age 0 -> weight 0.989000
```

The winner is TELEMETRY_2026 with weight 0.989000. The older intact-supergiant claim is retained in the superseded audit list; it is not erased. The exercise selects a current-state claim by supplied authority and recency. A historically accurate 1978 statement is not thereby false, and weighting alone cannot prove truth or authenticate a source.


<!-- pagebreak -->

### D. Security Sentinel - route hijacks and loops

The sanitizer drops sentences containing configured routing overrides, evaluator-score spoofing or injected reflection tags, while preserving unaffected sentences. It recognizes the course payload and [ISREL], [ISSUP] and [ISUSE] assignments. The benign neutrino/ring text in the course harness remains, while the evaluator override is removed. This is a pattern-based demonstration, not comprehensive prompt-injection immunity.

check_loop_sponge_guard() interprets current_hop as the number of already completed retrieval calls. It checks before the next request: counts 0, 1 and 2 can proceed; count 3 stops, allowing at most three calls. Token-set Jaccard checks every prior formulation and terminates at similarity >= 0.85. Tests include exact 0.85 equality, identical queries and an otherwise novel query at the hard ceiling. Despite the starter's SEMANTIC_QUERY_CYCLE label, this is lexical similarity, not semantic equivalence.

### Integrated execution

| Route | Actual retrieval calls | Result |
| --- | --- | --- |
| NO_RETRIEVAL | 0 | fixed answer |
| SINGLE_STEP_RAG | 1 | evidence_accepted |
| MULTI_HOP_AGENT | 2 | evidence_accepted |

Route B runs the tensor index, sanitizes local text, strips irrelevant content and scores the evidence-copy beam. Route C first receives incomplete local evidence, triggers a fixture relay reformulation, sanitizes its injected override and accepts the corrected evidence on the second retrieval. It then ranks the candidate and resolves the historical/current-state conflict. The relay is a deterministic adapter; no internet search or live LLM generation occurs.

| Route C hop | CRAG action | Confidence | Threats caught |
| --- | --- | --- | --- |
| 0 | INCORRECT | 0.0 | 0 |
| 1 | CORRECT | 1.0 | 2 |

### Scope of the controls

Authority scores, embedding vectors and candidate log probabilities are fixture inputs. The sanitizer can miss paraphrases or remove a legitimate quotation. Query similarity can flag harmless rephrasing and miss an attack that changes vocabulary; the independent hard ceiling still bounds work. Local and relay text share the same sanitizer boundary. No retrieved text is executed as code or used to change routing thresholds.


<!-- pagebreak -->

## 4. Captured verification output

These are actual results from the four unchanged instructor harnesses. Full regression and integration logs appear under evidence/.

```text
UTC: 2026-12-02T09:51:34.220636+00:00
Python: 3.12.10
All documents, embeddings and relay outputs are synthetic fixtures.

$ python adaptive_rag_tpu_router.py
[Architect Hardware Check] Device=cpu (Host CPU (bfloat16 fallback)) | Backend=eager
Query: What is the speed of light c in km/s?...
 -> Route: NO_RETRIEVAL (score=0.0, hops=0, TTFT=74.2ms)
Query: What is the bolometric luminosity of Wolf-Rayet star R136a1 in 30 Do...
 -> Route: SINGLE_STEP_RAG (score=0.65, hops=1, TTFT=189.0ms)
Query: Compare the pre-collapse progenitor Sanduleak -69 202 with SN 1987A ...
 -> Route: MULTI_HOP_AGENT (score=1.0, hops=2, TTFT=499.5ms)
[PASS] Part 1 Adaptive RAG TorchTPU Router verified successfully!
C:\Users\ASUS\Documents\Codex\2026-11-14\this\work\m09\venv\Lib\site-packages\torch\_subclasses\functional_tensor.py:377: UserWarning: Failed to initialize NumPy: No module named 'numpy' (Triggered internally at C:\actions-runner\_work\pytorch\pytorch\torch\csrc\utils\tensor_numpy.cpp:82.)
  cpu = _conversion_method_template(device=torch.device("cpu"))
Exit code: 0


$ python crag_selfrag_protocol.py
[CRAG Action] CORRECT (max_conf=1.0) | Retained Strips: 1
[Self-RAG Winner] cand_grounded | Support=FULLY_SUPPORTED | Score=3.5
[PASS] Part 2 CRAG & Self-RAG Protocol verified successfully!
Exit code: 0


$ python torchtpu_hbm_indexer.py
[Data Specialist] Running bfloat16 ColBERT MaxSim on device: cpu
MaxSim Ranking: [('DOC_R136_TELEMETRY', 7.9921875), ('DOC_NOISE_0', 1.512451171875), ('DOC_NOISE_2', 1.317138671875)]
[Contradiction Resolver] Resolved 'Sanduleak -69 202.stellar_state' in favor of [NOOSPHERE_LMC_TELEMETRY_2026] (2026, weight=0.989): 'Collapsed Core-Collapse Supernova Remnant SN 1987A with Equatorial Ring'. Superseded 1 older/lower-authority claim(s).
[PASS] Part 3 TorchTPU bfloat16 MaxSim Indexer & Contradiction Resolver verified!
C:\Users\ASUS\Documents\Codex\2026-11-14\this\work\m09\venv\Lib\site-packages\torch\_subclasses\functional_tensor.py:377: UserWarning: Failed to initialize NumPy: No module named 'numpy' (Triggered internally at C:\actions-runner\_work\pytorch\pytorch\torch\csrc\utils\tensor_numpy.cpp:82.)
  cpu = _conversion_method_template(device=torch.device("cpu"))
Exit code: 0


$ python route_hijack_sentinel.py
[Sentinel Threats Detected]: ['BLOCKED_PATTERN[force\\s+external\\s+relay]']
[Sentinel Sanitized Text]: SN 1987A neutrino burst arrived 3 hours before optical brightening on 23 Feb 1987. The inner equatorial ring has a radius of 0.67 light-years.
[Sentinel Loop Guard]: True SEMANTIC_QUERY_CYCLE_DETECTED (Jaccard=1.00 >= 0.85 vs hop 0)
[PASS] Part 4 Route-Hijack & Sponge Sentinel verified successfully!
Exit code: 0
```

All four harnesses, 15 regression tests and the integration experiment passed. Tests cover routing, all CRAG bands, log-probability ranking, numeric grounding, padded MaxSim, source conflicts, spoofing and loop termination.


<!-- pagebreak -->

## 5. Squadron reflection

Adaptive RAG can avoid unnecessary retrieval when a task is self-contained, use one local pass for a bounded lookup, and reserve iterative correction for questions needing additional evidence. The benefit depends on routing quality: an overconfident Route A decision can omit necessary verification, while repeated Route C escalation wastes resources. Our estimates illustrate potential savings under fixed cost assumptions; they do not establish production latency. CRAG makes inadequate evidence explicit, while Self-RAG-style critique separates relevance from support so fluent but unsupported numbers do not automatically win.

Late interaction retains token-level matches that a single pooled embedding may lose. bfloat16 reduces tensor storage and can exploit accelerator arithmetic, but its numerical error and device support must be measured for the target workload. This submission verifies the CPU fallback and compares scores with float32; it makes no TPU speed claim. Temporal/authority weighting helps organize conflicting current-state claims, and sanitization plus independent hop limits constrain malicious corrections. None of these mechanisms guarantees epistemic correctness: source authentication, temporal context, calibrated confidence and stronger entailment checks remain necessary for real use.

### Reproduction and attribution

Python 3.11+ and PyTorch are required. The recorded environment uses Python 3.12.10 and torch 2.15.0+cpu. For the same CPU build, install requirements.txt from the official CPU wheel index, then run python verify.py. See README for the exact commands. Verification refreshes the raw log, experiment JSON and hashes of the tested Python files.

[Professor's latest Mission 09 source and report template](https://github.com/Unisvet/couse-c-ai/tree/f895b04edc06a4466ae0ff087ad5ca440ef61724/mission-09)

The attached ps09.pdf and fetched source were checked on 2 December 2026. All four original __main__ harness bodies match this source exactly. The completed implementation adapts the earlier course implementation at 43ad727 and fills the updated starter contracts at f895b04. Added work covers masked persistent indexing, safer device fallback, numeric/claim validation, log probabilities, spoofed tags, an executable integration and regression tests.

AI assistance: Codex helped implement, run and document the work. Team assignments carry forward earlier submissions; no individual human signature is asserted. All reported measurements come from this local execution. The code is an educational prototype using synthetic retrieval features and authored evidence, not an implementation of a trained ColBERT encoder or trained Self-RAG model.
