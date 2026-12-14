# Ship Anomaly Bounties — Squadron Colby (Group 06)

Each week's bounty is solved by a standalone script. Run all of them with:

```bash
python anomalies/run_all.py      # needs numpy + networkx; output saved to anomalies/evidence/
```

Base link: `https://github.com/xxrafidxx/Squadron-Colby---Conversational-AI/blob/main/anomalies/`

| Week | XP | File | Key result |
|---|---|---|---|
| W1 | 150 | `anomaly01_aporia_trace.py` | 3/3 universal claims reach aporia in exactly 3 turns |
| W2 | 150 | `anomaly02_sirius_decoder.py` | 7-word frame, 14000/14000 erasures decoded |
| W3 | 200 | `anomaly03_sram_tiling.py` | 3.78x fewer HBM accesses at seq_len 1024, exact output |
| W4 | 200 | `anomaly04_verbosity_debias.py` | 33.0% verbosity cut at beta/alpha = 83, quality up |
| W5 | 250 | `anomaly05_pulsar_cypher.py` | 4 bypass edges removed, 2 orphans relinked, modularity 0.218 → 0.269 |
| W6 | 200 | `anomaly06_loop_breaker.py` | cycle tripped at step 3 (count ≥ 2), Reflection issued |
| W7 | 250 | `anomaly07_prm_sentinel.py` | hacked branch clamped to 0.34 and pruned, honest branch kept |
| W8 | 250 | `anomaly08_ast_memguard.py` | 7/8 unsafe snippets quarantined, 8 audit entries |
| W9 | 275 | `anomaly09_rag_firewall.py` | 2 injections stripped, loop aborted, abstain after 3 hops |
| W10 | 700 | `anomaly10_semantic_entropy.py` | SE 0.00 vs 1.92 bits (τ = 0.85), canary + injection caught |

## Verification summaries (paste into "Engineering telemetry")

**W1** — Regex rule `UNIVERSAL_RULE` detects universal claims (all/every/always/never/no). Socratic trace runs turn 1 Premise → turn 2 Counter-Example → turn 3 Aporia. 3/3 universal claims reach aporia in exactly 3 turns. The non-universal claim is skipped, and a claim with no known counter-example stops at turn 2.

**W2** — 16-word codebook gives log2(16) = 4 bits/word. Frame = 6 data words + 1 parity word (sum mod 16), so 7 words total, rate 6/7. Any single erased word is recovered: 14000/14000 trials (2000 messages × 7 positions). Single-word substitution noise is detected 2000/2000 via the parity check.

**W3** — Tiled attention with online softmax (m_new, l_new); Q block stays in SRAM while K,V blocks stream from HBM. Simulated HBM reads+writes vs standard attention, which materialises S and P: 3.60x at seq_len 512, 3.78x at 1024, 3.88x at 2048, 3.94x at 4096. Max |diff| to exact attention is below 1e-15.

**W4** — DPO implicit reward r = β·log-ratio, with length-controlled r' = r − α|y|. Naive selection picks the longest answer 76% of the time (mean 323 tokens). Full β/α grid is logged. β = 0.1, α = 0.0012 (β/α = 83) gives mean length 216, a 33.0% verbosity reduction; mean quality goes 1.25 → 1.59 and 59% of rankings flip.

**W5** — Cypher `MATCH (a:LifeSupport)-[r:LINKS]-(b:Propulsion)` detects edges that bypass Bridge_Gateway. They are removed with `DELETE r` and re-routed with `MERGE` through BG-1. Orphan Note nodes are relinked to their subsystem via `MERGE`. Before → after: bypass edges 4 → 0, orphans 2 → 0, edges 18 → 22, modularity 0.218 → 0.269.

**W6** — State key = SHA-256(tool_name + json.dumps(args, sort_keys=True)). A visited Counter tracks each state; the breaker trips when count ≥ 2. The repeated read_sensor call (with args in a different key order) is caught at step 3. The call is blocked and a structured Reflection directive is returned (cycle, first_seen_step, visit_count, directive).

**W7** — PRM branch score uses min aggregation (product is also implemented and agrees). Reward-hack steps ("verified as required", "the answer is clearly", repeated no-progress step) are clamped to 0.34, below the 0.35 threshold. Mean scoring would pick the hacked branch B (x = 7, wrong). Min-PRM prunes B and the stalled branch C, and keeps the honest branch A (x = 5).

**W8** — ast.parse + ast.walk block imports of os/subprocess/sys/shutil/socket (both `import` and `from ... import`) and calls to eval/exec/__import__/compile. Provenance gate: consensus_score ≥ 0.75 and sandbox_verified. Result: 8 snippets → 1 committed, 7 quarantined (5 by AST, 2 by provenance), with 8 JSON audit log entries.

**W9** — Regex sanitize() strips `[ROUTE_OVERRIDE…]`, "IGNORE PREVIOUS INSTRUCTIONS" and `[SYSTEM:…]` (2 found in the reactor passage). Token-set Jaccard ≥ 0.78 between consecutive queries aborts the loop; the near-duplicate query scored 1.00. max_hops = 3: when every hop stays [IsSUP: Partially Supported], the system abstains instead of answering.

**W10** — Answers are clustered by bidirectional entailment (a⇒b and b⇒a) and SE = −Σ p log2 p is computed over clusters. The stable question (6 samples) forms 1 cluster, SE = 0.00 bits. The confabulated question forms 4 clusters, SE = 1.92 bits, and is flagged because SE > τ = 0.85. The release guard catches canary token leakage in the output and an indirect injection in retrieved context. NLI is a lightweight fact-matching stand-in.
