#!/usr/bin/env python3
"""Recompute SWE-OPD v1 Appendix B.3; no model training.

Standard library suffices for arithmetic and results.json.
Pass --plot with matplotlib installed to regenerate support-escape.svg.
"""
import argparse
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "swe-opd"
SOURCE = "https://arxiv.org/html/2611.21020v1#A2"


def softmax(logits):
    exps = [math.exp(z - max(logits)) for z in logits]
    return [v / sum(exps) for v in exps]


def kl(p, q):
    return sum(a * math.log(a / b) for a, b in zip(p, q))


def truncated(p, q, support, frozen_z=None):
    z = sum(p[v] for v in support) if frozen_z is None else frozen_z
    return sum(p[v] / z * math.log(p[v] / q[v]) for v in support)


def rkl_grad(p, q, support):
    z = sum(p[v] for v in support)
    terms = {v: p[v] / z * (math.log(p[v] / q[v]) + 1) for v in support}
    total = sum(terms.values())
    return [terms.get(j, 0) - a * total for j, a in enumerate(p)]


def st_expected_grad(p, q):
    divergence = kl(p, q)
    return [a * (math.log(a / b) - divergence) for a, b in zip(p, q)]


def check_grad(p, q, support):
    """Differentiate through full softmax, keeping support and normalizer fixed."""
    logits = [math.log(v) for v in p]
    z = sum(p[v] for v in support)
    numeric = []
    for j in range(len(p)):
        plus, minus = list(logits), list(logits)
        plus[j] += 1e-5
        minus[j] -= 1e-5
        numeric.append((truncated(softmax(plus), q, support, z) -
                        truncated(softmax(minus), q, support, z)) / 2e-5)
    error = max(abs(a - b) for a, b in zip(numeric, rkl_grad(p, q, support)))
    if error >= 1e-8:
        raise AssertionError(f"Detached-normalizer gradient error: {error}")
    return error


def trace(p, q, objective):
    logits = [math.log(v) for v in p]
    result = []
    for step in range(41):
        p = softmax(logits)
        if sorted(range(len(p)), key=lambda j: p[j], reverse=True)[:2] != [0, 1]:
            raise AssertionError("The paper's two tokens must remain top-2")
        result.append({"step": step, "tail_mass": sum(p[2:]),
                       "full_kl": kl(p, q), "rkl_surrogate": truncated(p, q, [0, 1])})
        grad = rkl_grad(p, q, [0, 1]) if objective == "rkl" else st_expected_grad(p, q)
        logits = [z - .25 * g for z, g in zip(logits, grad)]
    return result


def plot(results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                         "svg.fonttype": "path", "svg.hashsalt": "swe-opd-v1"})
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.4), constrained_layout=True)
    fig.set_facecolor("#faf9f2")
    panels = [("tail_mass", "Outside-support probability", "Probability mass"),
              ("full_kl", "Full-vocabulary reverse KL", "KL (nats)"),
              ("rkl_surrogate", "Truncated RKL surrogate", "Surrogate value")]
    for ax, (key, title, ylabel) in zip(axes, panels):
        ax.set_facecolor("#faf9f2")
        for name, color, label in [("rkl", "#b75937", "Top-2 RKL"),
                                    ("st", "#276e61", "Expected ST")]:
            rows = results[name]
            ax.plot([r["step"] for r in rows], [r[key] for r in rows],
                    color=color, linewidth=2.5, label=label)
        ax.set(title=title, xlabel="Independent-logit update step", ylabel=ylabel, xlim=(0, 40))
        ax.grid(alpha=.18)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].axhline(.1, color="#60726b", linestyle="--", label="Teacher tail: 10%")
    axes[0].yaxis.set_major_formatter(PercentFormatter(1))
    axes[0].legend(frameon=False, fontsize=9)
    fig.suptitle("Lower surrogate loss can accompany worse teacher alignment", fontsize=16)
    fig.supxlabel("102 tokens | fixed top-2 | 40 steps | learning rate 0.25 | SWE-OPD v1 Appendix B.3", fontsize=10)
    fig.savefig(OUT / "support-escape.svg", metadata={"Date": None, "Creator": "SideInn; matplotlib"})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot", action="store_true", help="Regenerate SVG with matplotlib")
    args = parser.parse_args()
    # Original teaching example: p=q is not stationary under truncated RKL.
    p0 = [.6, .3, .1]
    g = rkl_grad(p0, p0, [0, 1])
    after = softmax([math.log(p) - v for p, v in zip(p0, g)])
    if max(abs(v) for v in st_expected_grad(p0, p0)) > 1e-12 or after[2] <= .1:
        raise AssertionError("Agreement-point diagnostic failed")
    error = check_grad(p0, p0, [0, 1])
    tail_p = [k ** -.8 for k in range(1, 101)]
    tail_q = [k ** -1 for k in range(1, 101)]
    p = [.55, .25] + [.2 * v / sum(tail_p) for v in tail_p]
    q = [.6, .3] + [.1 * v / sum(tail_q) for v in tail_q]
    error = max(error, check_grad(p, q, [0, 1]))
    # Section 2 uses the same four-token prefix for RKL and ST hand calculations.
    demo_p, demo_q = [.5, .3, .15, .05], [.6, .2, .1, .1]
    demo_z = sum(demo_p[:2])
    contributions = [demo_p[v] / demo_z * math.log(demo_p[v] / demo_q[v])
                     for v in [0, 1]]
    advantages = [math.log(demo_q[v] / demo_p[v]) for v in [0, 1]]
    hand_calculation = {"student": demo_p, "teacher": demo_q,
                        "support": ["A", "B"], "support_mass": demo_z,
                        "rkl_weights": [v / demo_z for v in demo_p[:2]],
                        "rkl_contributions": contributions,
                        "rkl_loss": truncated(demo_p, demo_q, [0, 1]),
                        "st_advantages_A_B": advantages,
                        "st_loss_B_when_ratio_is_one": -advantages[1]}
    results = {"source": SOURCE, "scope": "Independent logits; ST exact expectation; no clipping or neural training",
               "steps": 40, "learning_rate": .25,
               "four_token_hand_calculation": hand_calculation,
               "agreement_example": {"p_equals_q": p0, "gradient": g, "after_one_step_lr1": after},
               "finite_difference_max_error": error,
               "rkl": trace(p, q, "rkl"), "st": trace(p, q, "st")}
    # Compare to paper's rounded endpoints; these are not new benchmark results.
    expected = [(results["rkl"][-1]["tail_mass"], .4562),
                (results["st"][-1]["tail_mass"], .1402),
                (results["rkl"][-1]["full_kl"], .4297),
                (results["st"][-1]["full_kl"], .0145)]
    if any(abs(a - b) > .00005 for a, b in expected):
        raise AssertionError("Constructed example differs from the paper's rounded values")
    OUT.mkdir(exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n")
    if args.plot:
        plot(results)
    print(json.dumps({"agreement_after_step": after, "gradient_max_error": error,
                      "four_token_hand_calculation": hand_calculation,
                      "rkl_final": results["rkl"][-1], "st_final": results["st"][-1]}, indent=2))


if __name__ == "__main__":
    main()
