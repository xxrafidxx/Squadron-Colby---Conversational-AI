# Mission 08 - ReWOO, Reflexion and MemGPT

Squadron Colby | Conversational AI | Winter 2026/27

## Run

Python 3.11+; standard library only. From this folder:

```sh
python verify.py
```

All four original course harnesses and 16 additional tests passed on Python 3.12.10. The integrated repair executes authored code against real assertions and succeeds in three trials. The pager reduces estimated usage from 810 to 410. Token savings at K=5 are 56% under the stated cost model, not a timing benchmark.

## Files

[Deliverables](Deliverables.md) | [Completed report](mission-08-doc.md) | [Report PDF](mission-08-doc.pdf) | [Team roles](00_Team_Roles.md) | [Compliance](06_AI_Act_Compliance.md)

The four part modules retain their individual verification harnesses. run_experiments.py connects the DAG repair tool, AST gate, real test oracle, reflection audit and pager. test_mission08.py covers boundaries, concurrent calls, duplicates and attacks. evidence/ contains results.json, verification.txt and source_sha256.json.

## Scope and provenance

Adapted from the [course source at commit 43ad727](https://github.com/Unisvet/couse-c-ai/tree/43ad727a8b221118cc64a1c8e3f5ccbf6ff04105/mission-08). Original harnesses are retained; implementation changes are documented in the report. Tests and documents are AI-assisted. Tool outputs, memory embeddings and Actor patch choices are fixtures, not LLM measurements. The AST denylist is not a secure execution sandbox; the experiment executes only three exact authored code fixtures. Archive storage is in memory.

## Submit manually

Upload this complete mission-08 folder at the repository root alongside earlier missions. Moodle requires mission-08-doc.pdf; the separate package also supplies Team_Roles.pdf and Compliance.pdf. Put [this folder link](https://github.com/xxrafidxx/Squadron-Colby---Conversational-AI/tree/main/mission-08) in Week 8 / 4. Transmit Solution in the course portal. No notebook is required by this brief.
