"""AVX-512 version of binary_vs_simd_search_google_single_figure: 256 bins, 16 lanes.

Run: python3 make_avx512_search_figure.py -> binary_vs_avx512_search_google_single_figure.{tex,svg}
Counts: instruction_count/ (Avx512UpperBoundIndex256 inside HistogramBinner::Index, 488406-488445, plus its call site).
"""
import pathlib
import random
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import make_binning_search_style_options as b  # noqa: E402
from make_binning_search_style_options import (GE, GLOSS_SCALAR, LT, MINUS, NEUT, SCALAR_GROUPS, SCALAR_ITER, SCALAR_OVERHEAD,  # noqa: E402
                                               TIMES, Fig, code, join, lane_style, shifted, squares, tally_footer)

C, W, N = b.PAL_GOOGLE, 16, 256
X = 117                                     # integer example, so 16 lanes stay readable
rng = random.Random(8)
T = [3]
while len(T) < N:
    T.append(T[-1] + rng.choice((1, 1, 2)))
MAXIMA = [T[W * g + W - 1] for g in range(W)]
K = sum(X >= m for m in MAXIMA)
GROUP = T[W * K:W * K + W]
J = sum(X >= t for t in GROUP)
BIN = W * K + J - 1
AVX512_ROWS = ["o", "", "c", "o", "oo", "ob", "o", "c", "o", "o", "ooo"]   # both loads fold into the compares
AVX512_OVERHEAD = "oooo" + "obob" + "oo" + "ob"      # call site 4, kernel dispatch 4, vzeroupper + ret 2, index check 2


def upper_bound():
    """std::upper_bound: probes (index, x >= T) and the candidate bins [lo, hi) before each probe and at the end."""
    start, count, probes, cand = 0, N, [], []
    while count > 0:
        cand.append((max(start - 1, 0), start + count))
        step = count // 2
        ge = X >= T[start + step]
        probes.append((start + step, ge))
        start, count = (start + step + 1, count - step - 1) if ge else (start, step)
    assert start - 1 == BIN
    return probes, cand + [(BIN, BIN + 1)]


PROBES, CAND = upper_bound()


def scalar(footer_y):
    f, yh, n = Fig(), -1.0, len(PROBES)
    RH = (yh - 0.55 - 0.5 - footer_y) / (n + 0.5)
    cols = {"n": 0.2, "bar": 0.5, "num": 1.97, "val": 2.88, "ok": 3.58, "cnt": 4.28}
    TW, BW = 4.62, 0.85
    u = BW / N
    f.title("Binary search", f"{n} probes, one after another")
    for key, s in [("n", (r"\#", "#")), ("num", "bin number"), ("val", "value"), ("ok", join("x ", GE, " T ?")), ("cnt", "instr.")]:
        f.text(cols[key], yh, s, "c", "g700", "xs", True)
    f.text(cols["bar"], yh, "bins", "w", "g700", "xs", True)
    f.line([(0, yh + 0.22), (TW, yh + 0.22)], "ink", 0.7)
    f.line([(0, yh - 0.22), (TW, yh - 0.22)], "ink", 0.4)
    for k in range(n + 1):
        y = yh - 0.55 - RH * k
        if k % 2 == 0:
            f.rect(0, y - RH / 2, TW, RH, "g100", None, 0.5, 0)
        lo, hi = CAND[k]
        f.rect(cols["bar"], y - 0.06, BW, 0.12, "g300", None, 0.5, 0.5)
        f.rect(cols["bar"] + lo * u, y - 0.1, max((hi - lo) * u, 0.015), 0.2, C["bar"] if k < n else C["bar_end"], None, 0.5, 0.2)
        if k == n:
            f.lane((cols["num"] + cols["ok"]) / 2 + 0.1, y, 1.75, 0.36, C["result"], f"bin {BIN}", "s", True)
            f.text(cols["cnt"], y, str(len(SCALAR_OVERHEAD)), "c", "ink", "s", True)
            break
        i, ge = PROBES[k]
        f.line([(cols["bar"] + i * u, y - 0.16), (cols["bar"] + i * u, y + 0.16)], "ink", 0.8)
        f.text(cols["n"], y, str(k + 1), "c", "ink", "s", True)
        f.text(cols["num"], y, str(i), "c", "ink", "s")
        f.text(cols["val"], y, str(T[i]), "c", "ink", "s")
        f.lane(cols["ok"], y, 0.6, 0.3, C["yes"] if ge else C["no"], "yes" if ge else "no", "xs", True)
        f.text(cols["cnt"], y, str(len(SCALAR_ITER[ge])), "c", "ink", "s", True)
    yb = yh - 0.55 - RH * n - RH / 2
    f.line([(0, yb), (TW, yb)], "ink", 0.7)
    x0, x1, top, gap = TW + 0.3, TW + 3.45, yh + 0.22, 0.08
    lp, y = (top - yb - 2 * gap) / 14, top
    for g, ins in SCALAR_GROUPS:
        cond = g == "go right"
        f.rect(x0, y - lp * (len(ins) + 1), x1 - x0, lp * (len(ins) + 1), "green50" if cond else "g100", None, 0.5, 2)
        cap = join("only if x ", GE, " T: +", str(len(ins))) if cond else f"every probe: {len(ins)}"
        f.text(x0 + 0.1, y - lp / 2, cap, "w", "green700" if cond else "g700", "xs", True)
        for j, (name, k) in enumerate(ins):
            yy = y - lp * (j + 1.5)
            f.text(x0 + 1.28, yy, name, "e", "ink", "xs", False, True)
            f.text(x0 + 1.38, yy, GLOSS_SCALAR[name], "w", "g700", "xs")
            squares(f, x1 - 0.28, yy, k, C)
        y -= lp * (len(ins) + 1) + gap
    left, right = sum(not ge for _, ge in PROBES), sum(ge for _, ge in PROBES)
    kinds = "".join(SCALAR_ITER[ge] for _, ge in PROBES) + SCALAR_OVERHEAD
    tally_footer(f, footer_y, kinds, join(f"instructions = {left} ", TIMES, f" 7 + {right} ", TIMES, " 11 + 15 outside the loop"), C)
    return f


def simd():
    f, X0, P, LW, H, RP = Fig(), 2.2, 0.45, 0.425, 0.38, 0.51
    xc = [X0 + P * i + LW / 2 for i in range(W)]
    xr = X0 + (W - 1) * P + LW
    xs = xr + 0.85
    f.text(0, 0, "Two-level SIMD search (AVX-512)", "w", "g900", "m", True)
    rows = [("broadcast x", "x"), ("load maxima", "coarse"), ("compare with x", "mask"), ("mask to bits", "bits"), ("count ones", "K"),
            (join("K ", LT, f" {W} ?"), "check"), ("load group K", "fine"), ("compare with x", "mask"), ("mask to bits", "bits"),
            ("count ones", "j"), (join(f"{W}K + j ", MINUS, " 1"), "bin")]
    y, ys = -1.05, []
    for _, kind in rows:
        y -= 0.12 if kind in ("fine", "bin") else 0
        ys.append(y)
        y -= RP
    for col, a, e in ((C["bands"][0], 1, 6), (C["bands"][1], 6, 10)):
        top, bot = ys[a] + RP / 2, ys[e] + 0.12 + RP / 2
        f.rect(-0.1, bot, xs + 0.8, top - bot, col, None, 0.5, 3)
    f.text(xs + 0.55, ys[0] + 0.4, "instructions", "e", "g700", "xs", True)
    n_pass = K
    for (name, kind), y, k in zip(rows, ys, AVX512_ROWS):
        n_pass = J if kind == "fine" else n_pass
        f.text(X0 - 0.15, y, name, "e", "ink", "s")
        squares(f, xs, y, k, C)
        if kind in ("coarse", "fine"):
            f.badge(0.135, y, 1 if kind == "coarse" else 2, C["badge"])
        for i in range(W):
            if kind == "x":
                f.lane(xc[i], y, LW, H, C["query"], str(X), "xs")
            elif kind in ("coarse", "fine"):
                f.lane(xc[i], y, LW, H, lane_style(i, n_pass, C["lane_pass"], C["lane_stop"], NEUT), str((MAXIMA if kind == "coarse" else GROUP)[i]), "xs")
            elif kind == "mask":
                f.lane(xc[i], y, LW, H, C["on"] if i < n_pass else C["off"], "1" if i < n_pass else "0", "s", True)
        if kind == "bits":
            f.lane((xc[8] + xc[15]) / 2, y, 7 * P + LW, H, NEUT, "0b" + format((1 << n_pass) - 1, "016b"), "s")
        elif kind == "check":
            f.lane((xc[14] + xc[15]) / 2, y, P + LW, 0.32, C["yes"], "yes", "xs", True)
        elif kind in ("K", "j", "bin"):
            f.lane((xc[14] + xc[15]) / 2, y, P + LW, H, C["result"] if kind == "bin" else C["cnt"], str({"K": K, "j": J, "bin": BIN}[kind]), "s", True)
            f.text(xr + 0.12, y, f"= {kind}", "w", "ink", "s", True)
    f.footer_y = ys[-1] - H / 2 - 0.5
    inner = sum(map(len, AVX512_ROWS))
    tally_footer(f, f.footer_y, "".join(AVX512_ROWS) + AVX512_OVERHEAD,
                 f"instructions = {inner} in the rows above + {len(AVX512_OVERHEAD)} (call, kernel dispatch, index check)", C)
    return f


def header(f, width):
    """x and the 256 boundaries as a strip. Only the 16 group maxima fit as numbers."""
    cw, y0, h = width / N, 0.75, 0.42
    step1, step2 = C["bands"]
    yl = y0 + h + 0.36
    f.lane(width / 2, yl + 0.52, 1.15, 0.42, C["query"], f"x = {X}", "s", True)
    f.text(0, yl, code(f"T[0..{N - 1}]"), "w", "ink", "xs", False, True)
    f.text(1.4, yl, "256 sorted bin boundaries", "w", "g700", "xs")
    f.rect(0, y0, width, h, "white", "g300", 0.3, 0)
    f.rect(W * K * cw, y0, W * cw, h, step2, None, 0.3, 0)
    for i in range(N):
        if i % W == W - 1:
            f.rect(i * cw, y0, cw, h, "blue", None, 0.3, 0)
            f.text(i * cw - 0.06, y0 + h / 2, str(T[i]), "e", "ink", "xs")
        elif i % W:
            f.line([(i * cw, y0), (i * cw, y0 + 0.09)], "g300", 0.3)
    for g in range(W + 1):
        f.line([(g * W * cw, y0 - 0.05), (g * W * cw, y0 + h + 0.05)], "g700", 0.6)
    f.rect(BIN * cw - 0.01, y0 - 0.03, cw + 0.02, h + 0.06, "yellow", None, 1.2, 0)
    # probe badges, spread apart, each with a leader to its boundary
    order = sorted(range(len(PROBES)), key=lambda k: PROBES[k][0])
    want = [(PROBES[k][0] + 0.5) * cw for k in order]
    pos, gap = list(want), 0.27
    for _ in range(400):
        for a in range(len(pos) - 1):
            d = gap - (pos[a + 1] - pos[a])
            if d > 0:
                pos[a] -= d / 2
                pos[a + 1] += d / 2
    for k, xt, xb in zip(order, want, pos):
        ge = PROBES[k][1]
        f.line([(xt, y0 + h), (xb, yl - 0.1)], "green" if ge else "red", 0.5)
        f.badge(xb, yl, k + 1, "green" if ge else "red", 0.115, "t")
    xr = width
    for label, col in [("SIMD step 2", step2), ("SIMD step 1", "blue")]:
        f.text(xr, yl, label, "e", "g700", "xs")
        xr -= 0.1 * len(label) + 0.12
        f.rect(xr - 0.16, yl - 0.08, 0.16, 0.16, col, "g300", 0.3, 0.4)
        xr -= 0.45
    f.text(xr, yl, f"circles 1 to {len(PROBES)}: binary search probes", "e", "g700", "xs")


def figure(gap=0.5):
    s = simd()
    f = scalar(s.footer_y)
    right = max(it[1] + it[3] for it in f.items if it[0] == "rect")
    f.line([(right + gap / 2 + 0.1, 0.15), (right + gap / 2 + 0.1, s.footer_y - 0.6)], "g300", 0.5)
    f.items += shifted(s, right + gap + 0.2)
    header(f, max(it[1] + it[3] for it in f.items if it[0] == "rect"))
    return f


if __name__ == "__main__":
    fig, name = figure(), "binary_vs_avx512_search_google_single_figure"
    note = f"Scalar and AVX-512 bin search, 256 bins. x = {X} lands in bin {BIN}."
    (HERE / f"{name}.tex").write_text(fig.tikz(note).replace("make_binning_search_style_options.py", "make_avx512_search_figure.py"))
    (HERE / f"{name}.svg").write_text(fig.svg())
    kinds = "".join(SCALAR_ITER[ge] for _, ge in PROBES) + SCALAR_OVERHEAD
    simd_kinds = "".join(AVX512_ROWS) + AVX512_OVERHEAD
    print("probes", PROBES, "K", K, "J", J, "bin", BIN, "| scalar", len(kinds), "simd", len(simd_kinds))
