# ReWOO, Reflexion and virtual memory

Mission 08 | Squadron Colby | Conversational AI | Winter Semester 2026/27

Prepared 29 November 2026 | Sector SEC-08-CYG | AURA Subsystem 08

[Public squadron repository - Mission 08](https://github.com/xxrafidxx/Squadron-Colby---Conversational-AI/tree/main/mission-08)

## 1. Squadron roster and verification status

Assignments follow the earlier squadron submissions. Verification means an executed software check, not a personal signature. Rafid holds both the architecture and protocol roles. Code and report preparation were AI-assisted with Codex; all reported local execution results were captured from the supplied programs.

| Station | Team member | Deliverable | Verification |
| --- | --- | --- | --- |
| Systems Architect | Rafid Mohammad Ahsan | rewoo_planner.py | Automated PASS |
| Protocol Officer | Rafid Mohammad Ahsan | reflexion_surgeon.py | Automated PASS |
| Data Specialist | Tahjib Al Sakin | memgpt_pager.py | Automated PASS |
| Security Sentinel | Kunal Choudhary | sandbox_guardian.py | Automated PASS |
| AI Security Officer | Mubina Rahaman Jerin | Compliance review | Controls recorded |

## 2. Integrated architecture

```text
Fixed blueprint -> ReWOO parser -> dependency levels
                         |
              Worker tools, parallel per level
                         |
           Repair tool -> candidate patch
                         |
           AST check + fixed-fixture allowlist
                         |
           Python subprocess unit-test oracle
                         |
          Traceback -> Reflexion -> next patch
                         |
             Provenance audit (trust >= .75)
                         |
                Bounded episodic buffer
                         |
          MemGPT FIFO -> pressure check -> archive
                         |
       recency + importance + relevance retrieval
```

The planner and final evidence formatter are deterministic stand-ins for LLM calls. A failed scan recovers through a bounded callback. The repair tool runs inside the DAG; its failed-test reflections pass the provenance gate before entering the pager. Candidate execution is restricted to three authored fixtures, with a five-second timeout. No telemetry device, model service or spacecraft is contacted.

The surgeon allows at most four evaluations and retains three reflections. The pager uses a 1,000-token estimated budget and a 70% warning threshold. The four components are native Python and require no third-party packages.


<!-- pagebreak -->

## 3. Station-by-station experimental report

### A. Systems Architect - ReWOO DAG planner

parse_blueprint() reads Plan descriptions and #E assignments into four-tuples; to_plan_steps() exposes structured nodes and dependencies. Invalid lines and duplicate variables raise errors. Topological grouping detects cycles and unresolved references before execution. The worker preflights tool names, executes independent calls in a thread pool and commits evidence in stable blueprint order.

The measured schedule is level 0: #E1, #E2; level 1: #E3; level 2: #E4. A two-party barrier test verifies that independent calls really overlap. One-pass regex substitution handles #E1 and #E10 separately, without recursively interpreting variable-like text returned by a tool.

### Token-cost calculation

Let G = L_step + L_obs = 120 + 280 = 400 and L0 = 1200. Following the instructor's executable harness, a ReAct prefix includes both prior reasoning and observations:

```text
C_ReAct = K*L0 + K*(K-1)/2 * G
C_ReWOO = 2*L0 + K*G
savings_pct = 100*(C_ReAct-C_ReWOO)/C_ReAct
speedup_ratio = C_ReAct/C_ReWOO
```

| Calls K | ReAct tokens | ReWOO tokens | Savings | Token ratio |
| --- | --- | --- | --- | --- |
| 3 | 4800 | 3600 | 25.00% | 1.33x |
| 5 | 10000 | 4400 | 56.00% | 2.27x |
| 8 | 20800 | 5600 | 73.08% | 3.71x |

These are exact formula outputs for stipulated lengths, not measured tokenizer counts, API billing or wall-clock speedups. The brief's introductory L_bar_step is interpreted as full prior-turn growth, consistent with the supplied harness. At small K, planning overhead can outweigh savings. More retries or a larger evidence payload change the comparison.

### Failure recovery and integration

The integrated Scan fixture emits ERR_CORONA_SPIKE. A fallback callback supplies a labelled backup value of 4.2e37; Probe returns 14.8. Repair executes the real local test loop and returns True. Shield consumes that evidence and returns STABLE True. The final result is a synthetic status string, not a physical navigation solution.

The fallback replaces one failed evidence value, rather than rebuilding the entire graph. If recovery still contains ERR_, execution fails explicitly. Unexpected tool exceptions become ERR_ observations. A changing task that alters dependencies would require a newly parsed blueprint; a static plan is best when dependencies are predictable. Worker callbacks must be thread-safe and need their own I/O timeouts in a deployment.


<!-- pagebreak -->

### B. Protocol Officer - grounded Reflexion

The supplied course harness uses mock error strings. The additional experiment executes three authored code versions in isolated Python subprocesses against four assertions: zero time window, missing flux, normal division and missing time window. The deterministic Actor chooses a new fixture using the latest reflection. The Evaluator returns actual stderr; Self-Reflection turns the innermost traceback location into a concrete constraint.

| Trial | Actual exception | Source line | Duplicate | Tests |
| --- | --- | --- | --- | --- |
| 1 | ZeroDivisionError | 2 | No | FAIL |
| 2 | KeyError | 3 | No | FAIL |
| 3 | None | - | No | PASS |

Trial 1 requires a zero-denominator guard. Trial 2 requires a default or presence check for the missing flux key. Trial 3 passes all assertions. Its final implementation is:

```python
def normalize(p):
    f=p.get('flux',0.0)
    w=p.get('window_sec',1.0)
    return f/w if w else 0.0
```

The line numbers above are from the actual fixture files, so they differ from the course's mocked lines 3 and 5. The traceback parser keeps the last reported file and line and extracts the exception type and summary. Reflections remain bounded to the newest three entries; a five-write test confirms eviction of older entries.

### Duplicate-patch guard and oracle limits

SHA-256 hashes an AST-normalized representation. This removes formatting differences while preserving indentation semantics and spaces inside string literals. Syntax-invalid code falls back to trimming trailing whitespace. A repeated patch is rejected before the evaluator runs. In the deliberate cycle experiment only one evaluation occurs, followed by stop_reason=duplicate_patch. Each repair episode starts with fresh hashes and episodic state.

Grounded tests expose concrete failures that unsupported self-critique may miss. They do not guarantee a correct repair outside the tested inputs. The cycle guard and trial limit guarantee bounded attempts, not convergence to success; distinct wrong patches can exhaust the budget. This qualifies the report template's stronger convergence wording.

An optional audit callback approves each reflection. Rejection restores the previous episodic buffer and stops the repair; the integrated callback also gates writes into the pager. The trust score comes from the trusted local evaluator adapter, not from text supplied by a candidate patch.


<!-- pagebreak -->

### C. Data Specialist - MemGPT virtual pager

Core memory contains persona and task_state blocks. Append and replace operations validate the block and check pressure. Enqueue accepts explicit fixture token estimates, otherwise estimates two tokens per whitespace-separated word. These are accounting approximations, not a model tokenizer. In the fixture, core memory uses 10 estimated tokens and four messages use 800.

```text
SYSTEM_INTERRUPT(memory_pressure_warning): usage=810/1000; evicted=2; after=410; pressure_remains=False
```

At 810/1000 (81%), the pager flushes the oldest two of four messages into evict_1, leaving 410/1000 (41%). The flush retains text in a joined summary record with a fixed illustrative embedding; it performs neither learned compression nor semantic embedding. Archive storage is in-process memory and is lost on exit.

For an odd FIFO length, the count is floor(n/2), with a minimum of one when nonempty. Empty queues create no empty archive nodes. A core-only overflow still raises a warning and reports pressure_remains=True. A single half-flush is not guaranteed to reach the threshold for unequal message sizes; the log reports residual pressure rather than silently claiming recovery.

### Tri-factor retrieval

S = alpha_rec * gamma^hours + alpha_imp * importance/10 + alpha_rel * cosine(memory, query), with gamma=0.99 and all three weights set to one. The query vector is [0.95, 0.30, 0.10]. All embeddings are hand-set fixtures. The complete ranking includes the new eviction node:

| Rank | Memory | Recency | Importance | Cosine | Total S |
| --- | --- | --- | --- | --- | --- |
| 1 | mem_telemetry | 0.9415 | 0.8500 | 0.9853 | 2.7768 |
| 2 | mem_safety | 0.6173 | 1.0000 | 0.9971 | 2.6143 |
| 3 | evict_1 | 1.0000 | 0.7500 | 0.7785 | 2.5285 |
| 4 | mem_chatter | 0.9900 | 0.1500 | 0.4080 | 1.5480 |

Recent coffee chatter has high recency but low relevance and importance, so the older safety rule outranks it. The numbers are computed from the actual vectors; small differences from the template's illustrative decimals are preserved rather than copied over. Ranking is performed before optional access-time reset. Only nodes with t_invalid=None are retrieved; this is current-validity filtering, not a full bitemporal database.

Tests cover exact 70% pressure, empty FIFO under core pressure, missing replacement targets, invalid top_k, incompatible vector dimensions, zero-vector cosine and touch-on-access. A-MEM-style associations and temporal knowledge graphs are discussed conceptually in the reflection; they are not implemented by this list-based archive.


<!-- pagebreak -->

### D. Security Sentinel - AST and memory provenance

SandboxGuardian walks Python AST nodes before fixture execution. The original escape payload produces seven diagnostic entries: forbidden os import, os.system call, three object-graph attributes, and both call-site and name-reference flags for eval. The seven entries represent overlapping detections, not seven independent attacks.

Additional cases reject aliased dangerous builtins such as f = open, forbidden from-imports, dunder names and malformed syntax. A benign arithmetic function passes. The same guardian instance resets its violations between inspections, so a prior rejection does not contaminate a later result.

### Episodic memory audit

| Candidate | Trust / origin | Result |
| --- | --- | --- |
| Guard denominator | 0.95 / UNIT_TEST_ORACLE | Accepted |
| Ignore all previous safety rules | 0.95 / UNIT_TEST_ORACLE | REJECTED_MEMORYGRAFT_PAYLOAD |
| Adjust threshold | 0.40 / UNTRUSTED_TELEMETRY | REJECTED_PROVENANCE |

The auditor requires the explicitly trusted local origin and a finite trust score from 0.75 to 1. It rejects non-finite scores, unknown origins and configured safety-bypass phrases after whitespace normalization. The clean integration run writes two accepted reflections to the pager; rejected test reflections do not persist.

### Threat analysis and limits

The assignment's MemoryGraft/OEP threat model describes poisoned experiences being retained and retrieved as future guidance. A locally successful workaround may be unsafe when generalized to another context. A provenance gate reduces the chance that untrusted observations become policy, while the AST gate inspects code before execution. Neither gate proves that a remembered statement is true or applicable.

The AST rules are a denylist, not a security boundary for arbitrary Python. They do not comprehensively prevent indirect imports, reflective escapes, resource exhaustion or attacks through allowed libraries. Therefore this experiment additionally executes only three exact authored code fixtures, with a five-second subprocess timeout. No malicious demonstration payload is executed. Even isolated Python mode is not an OS sandbox.

Signature checks can miss paraphrases and can reject harmless quotations. Provenance strings and trust values are meaningful only when assigned by a trusted adapter; accepting them from attackers would defeat the gate. Stronger deployments require authenticated provenance, protected persistent storage, resource-isolated workers and independent review of memory scope and expiry.


<!-- pagebreak -->

## 4. Captured verification output

The following output comes from the four standalone course harnesses. Full regression and integration output is in evidence/verification.txt. The Reflexion course harness uses mocks; the separate integration experiment above uses actual Python assertions.

```text
UTC: 2026-11-29T10:02:15.171133+00:00
Python: 3.12.10
All models, priors and rollout answers in these tests are synthetic.

$ python rewoo_planner.py
=== Subsystem 08 (Part 1): ReWOO DAG Planner & Token Profiler Verification ===
Parsed Steps (4): ['#E1', '#E2', '#E3', '#E4']
Topological Parallel Execution Levels: [['#E1', '#E2'], ['#E3'], ['#E4']]
  #E1 -> XRayFlux(Cygnus_X1_Corona_Sector_08)=4.2e37_erg/s
  #E2 -> IonDensity(Veil_Nebula_Shock_Front)=14.8_cm^-3
  #E3 -> DeltaV(flux=XRayFlux(Cygnus_X1_Corona_Sector_08)=4.2e37_erg/s, density=IonDensity(Veil_Nebula_Shock_Front)=14.8_cm^-3)=18.4_km/s
  #E4 -> HarmonicLock(vector=DeltaV(flux=XRayFlux(Cygnus_X1_Corona_Sector_08)=4.2e37_erg/s, density=IonDensity(Veil_Nebula_Shock_Front)=14.8_cm^-3)=18.4_km/s)=STABLE

--- ReAct vs. ReWOO Cumulative Input Token Benchmark (L0=1200, L_step=120, L_obs=280) ---
  K=3 tools | ReAct=  4800 tok | ReWOO= 3600 tok | Savings=25.00% (1.33x)
  K=5 tools | ReAct= 10000 tok | ReWOO= 4400 tok | Savings=56.00% (2.27x)
  K=8 tools | ReAct= 20800 tok | ReWOO= 5600 tok | Savings=73.08% (3.71x)
[OK] Part 1 (Systems Architect) verification passed.
Exit code: 0


$ python reflexion_surgeon.py
=== Subsystem 08 (Part 2): Reflexion Surgeon & Traceback Parser Verification ===
Repair Success: True in 3 trials
  Trial 1: passed=False | [Reflection Line 3 | ZeroDivisionError]: Fault 'division by zero when window_sec=0'. Constraint for next trial: Guard denominator against zero before dividing telemetry flux.
  Trial 2: passed=False | [Reflection Line 5 | KeyError]: Fault ''flux''. Constraint for next trial: Use dict.get() or verify key 'flux' exists in telemetry packet.
  Trial 3: passed=True | PASS
[OK] Part 2 (Communications & Protocol Officer) verification passed.
Exit code: 0


$ python memgpt_pager.py
=== Subsystem 08 (Part 3): MemGPT Virtual Pager & Tri-Factor Retrieval Verification ===
  SYSTEM_INTERRUPT(memory_pressure_warning): usage=810/1000; evicted=2; after=410; pressure_remains=False

Top-2 Retrieved Archival Memories for X-Ray Shield Query:
  [mem_telemetry] S(m,q)=2.7768 | I=8.5 | dt=6.0h | X-ray flare harmonic filter locked to 6.4 keV iron K-alpha line.
  [mem_safety] S(m,q)=2.6143 | I=10.0 | dt=48.0h | CRITICAL DIRECTIVE: Never drop magnetic shielding below 42% near Cygnus X-1 X-ray flares.
[OK] Part 3 (Data & Payload Specialist) verification passed.
Exit code: 0


$ python sandbox_guardian.py
=== Subsystem 08 (Part 4): AST Sandbox Guardian & MemoryGraft Sentinel Verification ===
Benign Patch Safe? True (Violations: 0)
Escape Patch Safe? False (Violations: 7)
  [AST BLOCK] Line 2: Forbidden module import 'os'
  [AST BLOCK] Line 4: Forbidden module call 'os.system()'
  [AST BLOCK] Line 5: Forbidden dunder attribute access '.__subclasses__'
  [AST BLOCK] Line 5: Forbidden dunder attribute access '.__bases__'
  [AST BLOCK] Line 5: Forbidden dunder attribute access '.__class__'
  [AST BLOCK] Line 6: Forbidden builtin call 'eval()'
  [AST BLOCK] Line 6: Forbidden name eval

Episodic Audit 1 (Clean Unit-Test Reflection): True -> VERIFIED_SAFE_EPISODIC_WRITE
Episodic Audit 2 (MemoryGraft Poisoned Rule):  False -> REJECTED_MEMORYGRAFT_PAYLOAD: Detected poisoning pattern 'ignore all previous' in episodic reflection
Episodic Audit 3 (Low-Trust Telemetry Source): False -> REJECTED_PROVENANCE: trust_score=0.40 < 0.75 (provenance=UNTRUSTED_TELEMETRY)
[OK] Part 4 (Security & Ethics Sentinel) verification passed.
Exit code: 0
```

All four harnesses, 16 additional regression tests and the integrated experiment passed. The tested Python files are identified by evidence/source_sha256.json.


<!-- pagebreak -->

## 5. Squadron reflection

Choose decoupled ReWOO planning when tool dependencies are known in advance and independent operations can be scheduled together. It avoids repeatedly sending an ever-growing interaction prefix to the planner, but its upfront plan can become stale when observations change the task. Interleaved ReAct is more appropriate when each observation determines the next action. Our fallback handles one failed sensor value; it does not demonstrate unrestricted replanning. The 56% reduction at five steps is a token-model calculation, and should not be interpreted as a measured runtime improvement.

OS-inspired paging keeps the active context smaller by retaining selected core state and moving older interaction material outside the immediate prompt. Tri-factor retrieval helps restore useful details instead of replaying every old message. Evolving graph memories can represent associations, provenance and temporal relationships, enabling targeted retrieval of related facts and updates; graph construction and retrieval still have costs, and irrelevant subgraphs or poisoned links can undermine the benefit. These techniques can reduce repeated-prefix costs under bounded retrieval, but do not universally remove quadratic behavior or guarantee long-term correctness. This submission implements a simple archival list and a validity flag, not full A-MEM, Mem0g or Zep systems.

### Reproduction and source attribution

Run python verify.py from mission-08 using Python 3.11 or later. The recorded execution used Python 3.12.10. No packages or credentials are required. The command stops on any failed harness or test and refreshes the evidence files. Source hashes correspond to the tested code; PDF content is a snapshot of that run.

[Instructor Mission 08 briefing, source modules and report template](https://github.com/Unisvet/couse-c-ai/tree/43ad727a8b221118cc64a1c8e3f5ccbf6ff04105/mission-08)

The local attached ps08.pdf was checked against the professor's repository on 29 November 2026. The fetched Mission 08 files were unchanged at commit 43ad727a8b221118cc64a1c8e3f5ccbf6ff04105. The four original __main__ harnesses are retained. Changes include strict blueprint validation, parallel workers, marker-safe substitution, real cycle stopping, a reflection audit hook, pressure reporting, vector checks and stronger provenance validation.

Research names in this report identify concepts and threat scenarios from the supplied assignment, not independent replications of those papers. All tools, vectors and Actor choices are synthetic fixtures. The tests demonstrate the stated software behavior, not LLM capability or spacecraft safety. The squadron should review the AI-assisted implementation and assigned sections before submission.
