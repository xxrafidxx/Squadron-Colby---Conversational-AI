"""Anomaly 02 - Sirius Decoder (Squadron Colby, Group 06).

Encode a message into a frame of exactly 7 words that survives the erasure of ANY one word.

Math:
  * Codebook of q = 16 words -> each word carries log2(16) = 4 bits (max Shannon entropy
    for a uniform source over the codebook).
  * Frame = 6 data words + 1 parity word, parity = sum(data indices) mod 16.
    This is a single-parity-check MDS code over Z_16: rate 6/7, redundancy 1/7.
  * One erasure at a known position is solved exactly:  missing = parity - sum(others) mod 16.
  * A single substituted word (noise, position unknown) is DETECTED by the parity check.
Run:  python anomaly02_sirius_decoder.py
"""
import math
import random
from collections import Counter

CODEBOOK = ["alpha", "bravo", "comet", "delta", "ember", "flare", "gamma", "helix",
            "ion", "jovian", "kepler", "lumen", "meteor", "nova", "orbit", "pulsar"]
Q = len(CODEBOOK)
IDX = {w: i for i, w in enumerate(CODEBOOK)}
FRAME_LEN = 7
DATA_LEN = FRAME_LEN - 1
ERASED = None


def shannon_entropy(symbols):
    """Empirical Shannon entropy H = -sum p log2 p (bits per word)."""
    n = len(symbols)
    return -sum((c / n) * math.log2(c / n) for c in Counter(symbols).values())


def encode(data_words):
    """6 data words -> 7-word frame (append parity word)."""
    assert len(data_words) == DATA_LEN
    parity = sum(IDX[w] for w in data_words) % Q
    frame = list(data_words) + [CODEBOOK[parity]]
    assert len(frame) <= 7
    return frame


def erase(frame, pos):
    f = list(frame)
    f[pos] = ERASED
    return f


def decode(frame):
    """Recover the 6 data words from a frame with at most one erasure."""
    missing = [i for i, w in enumerate(frame) if w is ERASED]
    if len(missing) > 1:
        raise ValueError("more than one erasure - beyond the code's capacity")
    f = list(frame)
    if missing:
        i = missing[0]
        known = sum(IDX[w] for j, w in enumerate(f) if j != i and j != DATA_LEN)
        if i == DATA_LEN:                                  # parity itself was erased
            f[i] = CODEBOOK[known % Q]
        else:
            f[i] = CODEBOOK[(IDX[f[DATA_LEN]] - known) % Q]
    if sum(IDX[w] for w in f[:DATA_LEN]) % Q != IDX[f[DATA_LEN]]:
        raise ValueError("parity check failed - substitution noise detected")
    return f[:DATA_LEN]


if __name__ == "__main__":
    rng = random.Random(6)
    bits_per_word = math.log2(Q)
    print(f"codebook q={Q}, max entropy = log2({Q}) = {bits_per_word:.2f} bits/word")
    print(f"frame = {FRAME_LEN} words, payload = {DATA_LEN * bits_per_word:.0f} bits, "
          f"rate = {DATA_LEN}/{FRAME_LEN} = {DATA_LEN / FRAME_LEN:.3f}, redundancy = {1 / FRAME_LEN:.3f}")

    msg = ["nova", "orbit", "delta", "helix", "pulsar", "comet"]
    frame = encode(msg)
    print("encoded frame:", " ".join(frame))
    print(f"empirical entropy of this frame: {shannon_entropy(frame):.3f} bits/word")

    # Exhaustive erasure test: every position, 2000 random messages
    trials = ok = 0
    for _ in range(2000):
        m = [rng.choice(CODEBOOK) for _ in range(DATA_LEN)]
        f = encode(m)
        for pos in range(FRAME_LEN):
            trials += 1
            ok += decode(erase(f, pos)) == m
    print(f"1-word erasure recovery: {ok}/{trials} = {ok / trials:.1%}")
    assert ok == trials

    # Substitution noise: random wrong word at random position -> must be detected
    detected = 0
    for _ in range(2000):
        m = [rng.choice(CODEBOOK) for _ in range(DATA_LEN)]
        f = encode(m)
        pos = rng.randrange(FRAME_LEN)
        f[pos] = rng.choice([w for w in CODEBOOK if w != f[pos]])
        try:
            decode(f)
        except ValueError:
            detected += 1
    print(f"single-substitution noise detected: {detected}/2000 = {detected / 2000:.1%}")
    assert detected == 2000
    print("RESULT: 7-word frame, 100% decoding after any 1-word erasure, 100% noise detection.")
