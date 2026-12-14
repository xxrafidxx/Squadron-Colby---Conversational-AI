"""Anomaly 04 - Verbosity Debias (Squadron Colby, Group 06).

DPO implicit reward with a length penalty.
    naive DPO reward      r(x,y)  = beta * (log pi_theta(y|x) - log pi_ref(y|x))
    length-controlled     r'(x,y) = r(x,y) - alpha * |y|

Simulation: for each prompt we have 4 candidate answers. The policy was trained on
length-biased preferences, so its log-ratio grows with length on top of true quality:
    log-ratio = quality + bias * |y| + noise
The naive ranking therefore prefers the longest answer. We sweep beta and alpha, log every
beta/alpha, and report the verbosity reduction of the selected answers and the quality kept.
Run:  python anomaly04_verbosity_debias.py
"""
import random

N_PROMPTS = 200
BIAS = 0.012           # spurious log-ratio gained per token (the verbosity bias)


def make_dataset(seed=4):
    rng = random.Random(seed)
    data = []
    for _ in range(N_PROMPTS):
        cands = []
        for _ in range(4):
            length = rng.randint(40, 400)
            quality = rng.gauss(1.0, 0.6)
            log_ratio = quality + BIAS * length + rng.gauss(0, 0.2)
            cands.append({"length": length, "quality": quality, "log_ratio": log_ratio})
        data.append(cands)
    return data


def dpo_reward(c, beta, alpha=0.0):
    """Implicit DPO reward, optionally with length penalty alpha*|y|."""
    return beta * c["log_ratio"] - alpha * c["length"]


def select(data, beta, alpha):
    return [max(cands, key=lambda c: dpo_reward(c, beta, alpha)) for cands in data]


def mean(xs):
    return sum(xs) / len(xs)


if __name__ == "__main__":
    data = make_dataset()
    naive = select(data, beta=0.1, alpha=0.0)
    L0, Q0 = mean([c["length"] for c in naive]), mean([c["quality"] for c in naive])
    longest_rate = mean([c is max(cs, key=lambda x: x["length"]) for c, cs in zip(naive, data)])
    print(f"naive DPO: mean length {L0:.0f} tokens, mean quality {Q0:.2f}, "
          f"picks the longest answer {longest_rate:.0%} of the time")

    print(f"\n{'beta':>5} {'alpha':>8} {'beta/alpha':>10} {'mean len':>9} {'verbosity -%':>12} {'quality':>8} {'ranking flips':>13}")
    best = None
    for beta in (0.05, 0.1, 0.2):
        for alpha in (0.0005, 0.001, 0.0012, 0.002):
            sel = select(data, beta, alpha)
            L, Qy = mean([c["length"] for c in sel]), mean([c["quality"] for c in sel])
            red = 1 - L / L0
            flips = mean([a is not b for a, b in zip(sel, naive)])
            print(f"{beta:>5} {alpha:>8} {beta / alpha:>10.1f} {L:>9.0f} {red:>11.1%} {Qy:>8.2f} {flips:>12.0%}")
            if red >= 0.30 and Qy >= Q0 and (best is None or Qy > best[3]):
                best = (beta, alpha, red, Qy)
    assert best is not None
    b, a, red, Qy = best
    print(f"\nRESULT: beta={b}, alpha={a} (beta/alpha={b / a:.0f}) cuts verbosity by {red:.1%} "
          f"(>=30%) while mean quality rises {Q0:.2f} -> {Qy:.2f}; the length-biased ranking is flipped.")
