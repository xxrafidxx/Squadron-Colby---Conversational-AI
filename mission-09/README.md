# Mission 09 - Tarantula Relay and adaptive RAG

Squadron Colby | Conversational AI | Winter 2026/27

## Run (tested CPU fallback)

Python 3.11+; tested with Python 3.12.10 and torch 2.15.0+cpu.

```sh
python -m venv .venv
# Windows PowerShell
.venv/Scripts/python -m pip install -r requirements.txt --index-url https://download.pytorch.org/whl/cpu
.venv/Scripts/python verify.py
```

On Linux/macOS use `.venv/bin/python` instead. Optional TPU/CUDA environments require compatible backend installations; CPU verification does not test those accelerators. No LLM API key is needed.

## Deliverables

[Completed report](mission-09-doc.md) | [Required Moodle PDF](mission-09-doc.pdf) | [Deliverables overview](Deliverables.md) | [Team roles](00_Team_Roles.md) | [Compliance](06_AI_Act_Compliance.md)

- adaptive_rag_tpu_router.py: three routes and TPU/CUDA/CPU allocation probing.
- crag_selfrag_protocol.py: CRAG tri-band filtering and Self-RAG-style beam scoring.
- torchtpu_hbm_indexer.py: persistent bfloat16 token index, padding masks and claim resolution.
- route_hijack_sentinel.py: strip sanitization and bounded retrieval.
- run_experiments.py: reproducible synthetic benchmarks and all three integrated paths.
- test_mission09.py and verify.py: four original harnesses plus 15 regression tests.
- evidence/: captured output, results and tested-source hashes.

All verification passed. The CPU score experiment uses synthetic vectors; the relay and candidate beams are fixtures. TTFT/token figures are estimates, separate from measured CPU index-call latency. This is not a trained ColBERT or Self-RAG model. The inherited public interfaces are retained; the PDF's thresholds and log-probability term are implemented explicitly.

Source: [professor's pinned Mission 09 files](https://github.com/Unisvet/couse-c-ai/tree/f895b04edc06a4466ae0ff087ad5ca440ef61724/mission-09). Four original __main__ harnesses are unchanged. Implementation adapts earlier course code and extends it as documented in the report. AI assistance is disclosed.

## Upload manually

Upload this complete mission-09 directory alongside earlier missions. Exclude __pycache__ and virtual environments. Moodle: mission-09-doc.pdf, Team_Roles.pdf and Compliance.pdf. Course portal Week 9 / 4. Transmit Solution: https://github.com/xxrafidxx/Squadron-Colby---Conversational-AI/tree/main/mission-09
