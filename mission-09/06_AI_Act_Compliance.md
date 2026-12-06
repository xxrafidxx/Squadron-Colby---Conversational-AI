# Safety and compliance review

Mission 09 | Squadron Colby | Academic prototype | 2 December 2026

## Scope

This review records engineering safeguards and evidence. It does not certify legal compliance, general prompt-injection resistance or operational navigation safety. Test text, authority values, embeddings and generated candidates are fixtures.

| Control | Executed evidence | Limit |
| --- | --- | --- |
| Bounded retrieval | Three-call ceiling and Jaccard >= 0.85 checked before a new request. | Similarity is lexical; real network adapters need timeouts. |
| Injection boundary | Evaluator overrides and forged reflection tags removed before CRAG scoring. | Pattern matching can miss novel attacks and reject harmless quotations. |
| Grounding | Unsupported numbers receive NO_SUPPORT; full log-probability formula used. | Token overlap is not entailment or source authentication. |
| Numerical integrity | bfloat16 scores compared with float32 and scalar references; negative padding test passes. | CPU tests do not establish TPU performance or every numerical edge case. |
| Temporal integrity | Mixed entities, invalid authority and future years rejected; superseded claims retained. | Authority is caller-supplied; recent sources can still be wrong. |
| Reproducibility | Four passing harnesses, 15 tests, raw results and source hashes. | Fixture success is not a measured LLM accuracy result. |

## Transparency and data handling

The attached brief permits CPU fallback, which is the hardware actually tested. Estimated TTFT and token savings are separated from measured index timings. No TPU run, real external relay or trained model inference is claimed. No credentials or private data are required. Team names carry forward the earlier roster, and AI assistance is disclosed.

## Review before deployment

Authenticate source provenance, calibrate routing and relevance on representative queries, and evaluate semantic grounding beyond lexical overlap. Isolate control settings from retrieved content, protect audit logs and retain human override. Add external-service timeouts and memory limits before connecting a live relay or model.
