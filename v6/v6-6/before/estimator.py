import numpy as np
import sys


def fit(p, v):
    H = np.column_stack([p, np.ones(len(p))])
    x, res, rank, sv = np.linalg.lstsq(H, v, rcond=None)
    return x


def rls(p, v, lam=1.0, state={"P": None, "x": None}):
    if state["P"] is None:
        state["P"] = np.eye(2) * 1e4
        state["x"] = np.zeros(2)
    P = state["P"]
    x = state["x"]
    for pk, vk in zip(p, v):
        h = np.array([pk, 1.0])
        K = P @ h / (lam + h @ P @ h)
        x = x + K * (vk - h @ x)
        P = (P - np.outer(K, h @ P)) / lam
    state["P"] = P
    state["x"] = x
    return x


def same_length_pairs(a, b):
    out = []
    for i, j in zip(a, b):
        out.append((float(i), float(j)))
    return out


def safe_ratio(a, b):
    try:
        return a / b
    except:
        return float("nan")


to_kpa = lambda volt, x: (volt - x[1]) / x[0]
