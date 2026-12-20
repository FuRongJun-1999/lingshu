"""Causal V6.3 readout. Neither tracking state nor proposal selection is changed."""

import hashlib
from functools import lru_cache
from pathlib import Path

import numpy as np


def features(frame, seed, l, r, b, p, j):
    # Read the colour contrast across each edge of the current proposal.
    w, h = b[2:]
    q = np.maximum(b[2:], 2.0)
    u = b[:2] + 0.5 * q
    mat = np.array(
        [
            [q[0] / 32, 0, u[0] - q[0] * 0.984375],
            [0, q[1] / 32, u[1] - q[1] * 0.984375],
        ],
        "f4",
    )
    import cv2

    im = cv2.warpAffine(
        frame,
        mat,
        (64, 64),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE,
    ).astype("f4")
    stripes = []
    for d in (im, im.transpose(1, 0, 2)):
        t = d[:, 17:47, :]
        g = np.abs(t[2:] - t[:-2]).mean((1, 2))
        g = (g[0:62:2] + g[1:62:2]) / (g.mean() + 3)
        stripes.extend([g[2:14], g[17:29][::-1]])

    def relative(a):
        return np.r_[
            (a[:2] + a[2:4] * 0.5 - u) / q, np.log(np.maximum(a[2:4], 1) / q)
        ].clip(-1, 1)

    return np.concatenate(
        [
            l[4:],
            r[4:],
            relative(l),
            relative(r),
            np.log(q / np.maximum(seed[2:], 2)).clip(-2, 2),
            [
                np.log(w / h),
                np.log(w * h) / 10,
                p,
                float(j == 0),
                float(j == 1),
                float(j == 2),
            ],
            *stripes,
        ]
    ).astype("f4")


@lru_cache(maxsize=1)
def params():
    path = Path(__file__).parent / "assets" / "kd63.npz"
    if hashlib.sha256(path.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Unexpected distillation weights")
    with np.load(path, allow_pickle=False) as z:
        return (
            z["mu"],
            z["sd"],
            z["cfg"],
            [
                (z["w" + str(i)].astype("f4") * z["q" + str(i)], z["b" + str(i)])
                for i in range(3)
            ],
        )


def apply(frame, seed, l, r, b, p, j):
    return correct(features(frame, seed, l, r, b, p, j), b, p)


def correct(data, b, p):
    mu, sd, cfg, net = params()
    x = ((data - mu) / sd).clip(-5, 5)
    for i, (w, bias) in enumerate(net):
        x = w @ x + bias
        if i != 2:
            x = np.maximum(x, 0.0)
    if not np.isfinite(x).all():
        return b, p
    d = x[:4].clip(-1.5, 1.5) * cfg[:4]
    if (cfg[0] or cfg[2]) and (len(cfg) < 6 or data[84] >= cfg[5]):
        q = b[2:]
        wh = np.maximum(q * np.exp(d[2:]), 1.0)
        b = np.r_[b[:2] + q * (0.5 + d[:2]) - 0.5 * wh, wh].astype("f4")
    if cfg[4]:
        p = float(p + cfg[4] * (1.0 / (1.0 + np.exp(-float(x[4].clip(-12, 12)))) - p))
    return b, p


DIGEST = "b61cc6987c2175a562dc5ebf12293ec0022323aeb2cd2af170d10c53bbe352ed"
