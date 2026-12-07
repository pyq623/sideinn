#!/usr/bin/env python3
"""Exact small-vocabulary arithmetic and frozen-surrogate gradient checks."""
import math


def close(a, b, label):
    assert max(abs(x - y) for x, y in zip(a, b)) < 1e-8, label


def softmax(z):
    e = [math.exp(x - max(z)) for x in z]
    return [x / sum(e) for x in e]


def update(p, q, a, w=None, centered=False):
    w = w or [1.0] * len(p)
    weighted = [qv * wv for qv, wv in zip(q, w)]
    m = [v - sum(weighted) * pv for v, pv in zip(weighted, p)]
    result = [0.0] * len(p)
    for token in range(len(p)):
        for v in range(len(p)):
            score = float(v == token) - p[v]
            value = w[token] * score - (m[v] if centered else 0.0)
            result[v] += q[token] * a[token] * value
    return result


p, q, a = [.5, .3, .2], [.7, .2, .1], [1., 0., -1.]
close(update(p, q, a), [.4, -.18, -.22], "naive arithmetic")
close(update(p, q, a, centered=True), [.28, -.12, -.16], "SC arithmetic")
isw = [pv / qv for pv, qv in zip(p, q)]
close(update(p, q, a, isw), [.35, -.09, -.26], "IS arithmetic")
for weights in ([1.] * 3, isw, [min(w, 1.2) for w in isw]):
    close(update(p, q, a, weights, True),
          update(p, q, [x + 5 for x in a], weights, True), "shift invariance")
    close(update(p, q, [2.] * 3, weights, True), [0.] * 3, "constant reward")
close(update(p, p, a), update(p, p, a, centered=True), "on-policy")

# Freeze q, advantage and TIS weights at the base point for finite differences.
weights = [min(w, 1.2) for w in isw]
mass = [qv * w for qv, w in zip(q, weights)]
token, advantage = 0, 1.3
z = [math.log(pv) for pv in p]


def loss(logits):
    lp = [math.log(v) for v in softmax(logits)]
    return -advantage * (weights[token] * lp[token] -
                         sum(v * l for v, l in zip(mass, lp)))


analytic = [-advantage * (weights[token] * (float(v == token) - p[v]) -
                          (mass[v] - sum(mass) * p[v])) for v in range(3)]
numeric = []
for v in range(3):
    plus, minus = list(z), list(z)
    plus[v] += 1e-5
    minus[v] -= 1e-5
    numeric.append((loss(plus) - loss(minus)) / 2e-5)
close(analytic, numeric, "frozen weighted loss gradient")

# H={0}: model sampler tail with trainer conditional tail, preserving its mass.
rho = (1 - q[0]) / (1 - p[0])
qhat = [q[0], rho * p[1], rho * p[2]]
residual = q[0] - rho * p[0]
head_center = [residual * (float(v == 0) - p[v]) for v in range(3)]
close(head_center, [qh - pv for qh, pv in zip(qhat, p)], "top-k residual")
close([h - (qv - pv) for h, qv, pv in zip(head_center, q, p)],
      [qh - qv for qh, qv in zip(qhat, q)], "tail shape error")
assert abs(sum(qhat) - 1) < 1e-12
print("PASS: hand calculation, baseline invariance, constant reward, on-policy,")
print("      frozen-weight finite differences, top-k residual and tail shape error.")
print("Three-token ascent updates: naive=(0.40,-0.18,-0.22),")
print("SC=(0.28,-0.12,-0.16), IS=(0.35,-0.09,-0.26).")
