"""Five style options for fig:vectorization-illustration (scalar vs SIMD bin search), TikZ + SVG.

Run: python3 make_binning_search_style_options.py  -> <style>_{scalar,simd}.{tex,svg} next to this file.
"""
import math
import pathlib
import re

HERE = pathlib.Path(__file__).resolve().parent
COL = {
    # Google
    "blue": "4285F4", "blue50": "E8F0FE", "blue700": "1967D2", "red": "EA4335", "red50": "FCE8E6", "red700": "C5221F",
    "green": "34A853", "green50": "E6F4EA", "green700": "188038", "yellow": "FBBC04", "yellow50": "FEF7E0",
    # greys and ink
    "g900": "202124", "g700": "5F6368", "g500": "9AA0A6", "g400": "BDC1C6", "g300": "DADCE0", "g100": "F1F3F4",
    "white": "FFFFFF", "ink": "222222",
    # paper palette (matches the paper's other TikZ figures)
    "pamber": "FDE68A", "pamberd": "B8860B", "pambert": "6B4E00", "pblue": "CFE2F8", "pblues": "4A90D9",
    "pbluet": "1F5A9E", "pgreen": "B8E6C8", "pgreens": "3D8B5E", "pgreent": "1E5C3A",
    # Okabe-Ito
    "okorange": "E69F00", "oksky": "56B4E9", "okgreen": "009E73", "okverm": "D55E00", "okblue": "0072B2", "oktint": "FCF1D9",
    # blue ramp + orange
    "b1": "E3EEF9", "b2": "BBD3EF", "b3": "8FB8E4", "b4": "5F97D3", "b5": "3A78BF", "b6": "1F5A9E", "b7": "123E73",
    "orange": "F28E2B", "oranged": "B85F00",
    # purple
    "p50": "F1E9F7", "p300": "C9A9E0", "p600": "7B3FA0", "p800": "4A2466",
}
PT = {"t": 5, "xs": 6, "s": 7, "m": 8, "l": 11}   # font sizes in pt
PX = 40.0                                # SVG px per cm
PT2PX = PX * 2.54 / 72.27
IDLE = ("g100", "g300", "g500")

# Example: x = 11.7 over 64 sorted boundaries T. Group maxima T[8g+7], group 3 = T[24..31].
LAST = ["4.8", "7.5", "9.9", "12.6", "15.0", "17.7", "20.2", "23.1"]
FINE = ["10.2", "10.9", "11.4", "11.9", "12.1", "12.2", "12.4", "12.6"]
T = [2.5, 2.8, 3.1, 3.5, 3.8, 4.1, 4.5, 4.8, 5.1, 5.4, 5.8, 6.1, 6.5, 6.8, 7.2, 7.5,
     7.8, 8.1, 8.4, 8.7, 9.0, 9.3, 9.6, 9.9, 10.2, 10.9, 11.4, 11.9, 12.1, 12.2, 12.4, 12.6,
     12.7, 13.0, 13.4, 13.7, 14.0, 14.4, 14.7, 15.0, 15.3, 15.6, 16.0, 16.3, 16.7, 17.0, 17.4, 17.7,
     18.0, 18.3, 18.6, 18.9, 19.3, 19.6, 19.9, 20.2, 20.5, 20.9, 21.2, 21.6, 22.0, 22.3, 22.7, 23.1]
# std::upper_bound probes: (index, x >= T[index]); candidate bins before each probe as [lo, hi).
PROBES = [(32, False), (16, True), (24, True), (28, False), (26, True), (27, False)]
CAND = [(0, 64), (0, 32), (16, 32), (24, 32), (24, 28), (26, 28), (26, 27)]


def sub(base, idx):
    """Subscripted symbol as (tikz, svg)."""
    return (rf"{base}\textsubscript{{{idx}}}", f'{base}<tspan baseline-shift="sub" font-size="70%">{idx}</tspan>')


def join(*parts):
    """Concatenate str / (tikz, svg) parts into one (tikz, svg) pair."""
    return ("".join(p[0] if isinstance(p, tuple) else p for p in parts),
            "".join(p[1] if isinstance(p, tuple) else p for p in parts))


GE, LT, MINUS = (r"$\geq$", "≥"), (r"$<$", "&lt;"), (r"$-$", "−")
RARR, LARR = (r"$\rightarrow$", "→"), (r"$\leftarrow$", "←")


def code(s):
    """Monospace code string as (tikz, svg)."""
    return (s.replace("_", r"\_"), s)


def decision(i, ge):
    return join("x ", GE if ge else LT, " ", sub("T", i))


class Fig:
    def __init__(self):
        self.items = []

    def rect(self, x, y, w, h, fill, stroke=None, lw=0.5, r=1.2):
        self.items.append(("rect", x, y, w, h, fill, stroke, lw, r))

    def circle(self, x, y, r, fill, stroke=None, lw=0.5):
        self.items.append(("circle", x, y, r, fill, stroke, lw))

    def poly(self, pts, fill):
        self.items.append(("poly", pts, fill))

    def line(self, pts, color, lw=0.5):
        self.items.append(("line", pts, color, lw))

    def bezier(self, p0, c1, c2, p3, color, lw=0.5):
        self.items.append(("bezier", [p0, c1, c2, p3], color, lw))

    def text(self, x, y, s, anchor="c", color="g900", size="s", bold=False, mono=False, rot=0):
        tk, sv = s if isinstance(s, tuple) else (s, s)
        self.items.append(("text", x, y, tk, sv, anchor, color, size, bold, mono, rot))

    def lane(self, xc, yc, w, h, style, label=None, size="s", bold=False, lw=0.5, mono=False):
        fill, stroke, tc = style
        self.rect(xc - w / 2, yc - h / 2, w, h, fill, stroke, lw)
        if label is not None:
            self.text(xc, yc, label, "c", tc, size, bold, mono)

    def badge(self, x, y, n, fill="blue", r=0.135, size="xs"):
        self.circle(x, y, r, fill)
        self.text(x, y, str(n), "c", "white", size, True)

    def title(self, head, tail):
        self.text(0, 0, head, "w", "g900", "m", True)
        self.text(0, -0.38, tail, "w", "g700", "xs")

    def arc(self, x1, x2, y, color, lw=0.7):
        """Hop from (x1, y) to (x2, y) over the top, with a small head at the landing point."""
        h = min(0.8, max(0.3, 0.55 * abs(x2 - x1)))
        self.bezier((x1, y), (x1, y + h), (x2, y + h), (x2, y + 0.07), color, lw)
        self.poly([(x2 - 0.045, y + 0.09), (x2 + 0.045, y + 0.09), (x2, y)], color)

    def ruler(self, x0, y, n, u, major, color="ink"):
        self.line([(x0, y), (x0 + n * u, y)], color, 0.6)
        for i in range(n + 1):
            big = i % major == 0
            self.line([(x0 + i * u, y - (0.1 if big else 0.05)), (x0 + i * u, y + (0.1 if big else 0.05))],
                      color if big else "g500", 0.5 if big else 0.3)

    def tikz(self, note):
        out = [f"% {note}", "% Generated by make_binning_search_style_options.py, do not hand-edit."]
        out += [rf"\definecolor{{{k}}}{{HTML}}{{{v}}}%" for k, v in COL.items()]  # % stops each line leaking a space
        out.append(r"\begin{tikzpicture}[x=1cm, y=1cm, line cap=round, line join=round]")
        anc = {"c": "center", "w": "west", "e": "east"}
        P = lambda pts: " -- ".join(f"({x:.3f},{y:.3f})" for x, y in pts)
        for it in self.items:
            k = it[0]
            if k == "rect":
                _, x, y, w, h, f, s, lw, r = it
                d = f"draw={s}, line width={lw}pt" if s else "draw=none"
                out.append(rf"  \path[fill={f}, {d}, rounded corners={r}pt] ({x:.3f},{y:.3f}) rectangle ({x + w:.3f},{y + h:.3f});")
            elif k == "circle":
                _, x, y, r, f, s, lw = it
                d = f"draw={s}, line width={lw}pt" if s else "draw=none"
                out.append(rf"  \path[fill={f}, {d}] ({x:.3f},{y:.3f}) circle[radius={r:.3f}];")
            elif k == "poly":
                out.append(rf"  \path[fill={it[2]}] {P(it[1])} -- cycle;")
            elif k == "line":
                out.append(rf"  \draw[{it[2]}, line width={it[3]}pt] {P(it[1])};")
            elif k == "bezier":
                (a, b, c, d) = [f"({x:.3f},{y:.3f})" for x, y in it[1]]
                out.append(rf"  \draw[{it[2]}, line width={it[3]}pt] {a} .. controls {b} and {c} .. {d};")
            else:
                _, x, y, tk, _, a, c, sz, b, mono, rot = it
                font = (r"\ttfamily" if mono else r"\sffamily") + rf"\fontsize{{{PT[sz]}}}{{{PT[sz] + 1}}}\selectfont" + (r"\bfseries" if b else "")
                rt = f", rotate={rot}" if rot else ""
                out.append(rf"  \node[anchor={anc[a]}, inner sep=0pt, font={font}, text={c}{rt}] at ({x:.3f},{y:.3f}) {{{tk}}};")
        out.append(r"\end{tikzpicture}")
        return "\n".join(out) + "\n"

    def svg(self):
        xs, ys = [], []
        for it in self.items:
            k = it[0]
            if k == "rect":
                xs += [it[1], it[1] + it[3]]; ys += [it[2], it[2] + it[4]]
            elif k == "circle":
                xs += [it[1] - it[3], it[1] + it[3]]; ys += [it[2] - it[3], it[2] + it[3]]
            elif k in ("poly", "line", "bezier"):
                xs += [p[0] for p in it[1]]; ys += [p[1] for p in it[1]]
            else:
                n = len(re.sub(r"<[^>]+>|&[a-z]+;", "", it[4])) * PT[it[7]] * PT2PX * (0.62 if it[9] else 0.56) / PX
                a = it[5]
                if it[10]:  # rotated labels are west-anchored and run up and to the right
                    xs += [it[1], it[1] + n * math.cos(math.radians(it[10]))]
                    ys += [it[2] - 0.1, it[2] + n * math.sin(math.radians(it[10])) + 0.1]
                    continue
                xs += [it[1] - (n if a == "e" else n / 2 if a == "c" else 0), it[1] + (n if a == "w" else n / 2 if a == "c" else 0)]
                ys += [it[2] - 0.15, it[2] + 0.15]
        pad = 0.15
        x0, x1, y0, y1 = min(xs) - pad, max(xs) + pad, min(ys) - pad, max(ys) + pad
        X = lambda x: (x - x0) * PX
        Y = lambda y: (y1 - y) * PX
        W, H = (x1 - x0) * PX, (y1 - y0) * PX
        out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W:.1f} {H:.1f}" width="{W:.0f}" height="{H:.0f}">',
               '<g font-family="Google Sans, Roboto, Helvetica Neue, Arial, sans-serif" stroke-linecap="round" stroke-linejoin="round">']
        anc = {"c": "middle", "w": "start", "e": "end"}
        for it in self.items:
            k = it[0]
            if k == "rect":
                _, x, y, w, h, f, s, lw, r = it
                st = f' stroke="#{COL[s]}" stroke-width="{lw * PT2PX:.2f}"' if s else ""
                out.append(f'<rect x="{X(x):.1f}" y="{Y(y + h):.1f}" width="{w * PX:.1f}" height="{h * PX:.1f}" rx="{r * PT2PX:.1f}" fill="#{COL[f]}"{st}/>')
            elif k == "circle":
                _, x, y, r, f, s, lw = it
                st = f' stroke="#{COL[s]}" stroke-width="{lw * PT2PX:.2f}"' if s else ""
                out.append(f'<circle cx="{X(x):.1f}" cy="{Y(y):.1f}" r="{r * PX:.1f}" fill="#{COL[f]}"{st}/>')
            elif k == "poly":
                out.append(f'<polygon points="{" ".join(f"{X(x):.1f},{Y(y):.1f}" for x, y in it[1])}" fill="#{COL[it[2]]}"/>')
            elif k == "line":
                d = " ".join(f"{'M' if i == 0 else 'L'}{X(x):.1f},{Y(y):.1f}" for i, (x, y) in enumerate(it[1]))
                out.append(f'<path d="{d}" fill="none" stroke="#{COL[it[2]]}" stroke-width="{it[3] * PT2PX:.2f}"/>')
            elif k == "bezier":
                p = [f"{X(x):.1f},{Y(y):.1f}" for x, y in it[1]]
                out.append(f'<path d="M{p[0]} C{p[1]} {p[2]} {p[3]}" fill="none" stroke="#{COL[it[2]]}" stroke-width="{it[3] * PT2PX:.2f}"/>')
            else:
                _, x, y, _, sv, a, c, sz, b, mono, rot = it
                fw = ' font-weight="700"' if b else ""
                if rot:
                    fw += f' transform="rotate({-rot} {X(x):.1f} {Y(y):.1f})"'
                ff = ' font-family="Roboto Mono, Menlo, monospace"' if mono else ""
                out.append(f'<text x="{X(x):.1f}" y="{Y(y):.1f}" text-anchor="{anc[a]}" dominant-baseline="central" '
                           f'font-size="{PT[sz] * PT2PX:.1f}" fill="#{COL[c]}"{fw}{ff}>{sv}</text>')
        out.append("</g></svg>")
        return "\n".join(out) + "\n"


def lane_style(i, n_pass, pass_, stop, idle=IDLE):
    return pass_ if i < n_pass else (stop if i == n_pass else idle)


# ---------------------------------------------------------------- 1. tree + register rows, Google palette
G_PASS, G_STOP = ("green50", "green", "green700"), ("red50", "red", "red700")
G_QUERY, G_RESULT = ("blue50", "blue", "blue700"), ("yellow", "yellow", "g900")


def tree_google():
    f, W, H, GW = Fig(), 0.86, 0.42, 0.46
    f.title("Binary search", "6 compares, one after another")
    xs = [3.30, 1.90, 2.85, 3.60, 3.00, 3.50]
    ghosts = [None, (48, 4.70), (8, 0.95), (20, 2.10), (30, 4.20), (25, 2.50)]
    ys = [-1.72 - 0.68 * d for d in range(6)]
    yq, xl, yl = -1.0, 3.15, ys[-1] - 0.68
    for d in range(1, 6):
        f.line([(xs[d - 1], ys[d - 1] - H / 2), (ghosts[d][1], ys[d] + H / 2 - 0.05)], "g300", 0.5)
    f.line([(xs[0], yq - H / 2), (xs[0], ys[0] + H / 2)], "blue", 0.9)
    for d in range(1, 6):
        f.line([(xs[d - 1], ys[d - 1] - H / 2), (xs[d], ys[d] + H / 2)], "blue", 0.9)
    f.line([(xs[5], ys[5] - H / 2), (xl, yl + H / 2)], "blue", 0.9)
    f.lane(xs[0], yq, 1.15, H, G_QUERY, "x = 11.7", "s", True)
    for d, (i, ge) in enumerate(PROBES):
        if ghosts[d]:
            f.lane(ghosts[d][1], ys[d], GW, H - 0.1, IDLE, sub("T", ghosts[d][0]), "xs")
        f.lane(xs[d], ys[d], W, H, G_PASS if ge else G_STOP, f"{T[i]:.1f}", "s", True)
        f.badge(0.135, ys[d], d + 1)
        f.text(5.15, ys[d], decision(i, ge), "w", "green700" if ge else "red700", "s")
    f.lane(xl, yl, 0.95, H, G_RESULT, "bin 26", "s", True)
    return f


def registers_google():
    f, X0, P, W, H = Fig(), 1.85, 0.82, 0.78, 0.42
    xc = [X0 + P * i + W / 2 for i in range(8)]
    yx, yc, ym, ys, yf, ym2, yr = -1.05, -1.80, -2.30, -3.02, -4.45, -4.95, -5.80
    f.title("Two-level SIMD search (AVX2)", "2 compares, 8 lanes each")
    xr, yb = X0 + 7 * P + W, yf + H / 2 + 0.34
    f.poly([(X0 + 3 * P, ys - 0.15), (X0 + 3 * P + W, ys - 0.15), (xr, yb), (xr, yf + H / 2), (X0, yf + H / 2), (X0, yb)], "yellow50")
    for y, s in [(yx, "broadcast x"), (yc, "group maxima"), (ym, join("mask: x ", GE, " T")),
                 (ys, join(sub("T", 0), " … ", sub("T", 63))), (yf, "group K"), (ym2, join("mask: x ", GE, " T"))]:
        f.text(X0 - 0.15, y, s, "e", "g700", "xs")
    f.badge(0.135, yc, 1)
    f.badge(0.135, yf, 2)
    for i in range(8):
        f.lane(xc[i], yx, W, H, G_QUERY, "11.7", "s")
        xs = X0 + P * i + W - W / 16
        f.line([(xs, ys + 0.15), (xs, yc - H / 2)], "g300", 0.4)
        f.text(xc[i], yc + H / 2 + 0.17, sub("T", 8 * i + 7), "c", "g700", "xs")
        f.lane(xc[i], yc, W, H, lane_style(i, 3, G_PASS, G_STOP), LAST[i], "s", i <= 3)
        sel = i == 3
        f.rect(X0 + P * i, ys - 0.15, W, 0.3, "yellow50" if sel else "g100", "yellow" if sel else "g300", 0.9 if sel else 0.5)
        f.rect(X0 + P * i + W * 7 / 8, ys - 0.15, W / 8, 0.3, "g700", None, 0.5, 0.6)
        for j in range(1, 8):
            xj = X0 + P * i + W * j / 8
            f.line([(xj, ys - 0.13), (xj, ys + 0.13)], "yellow" if sel else "g300", 0.3)
        f.text(xc[i], yf + H / 2 + 0.17, sub("T", 24 + i), "c", "g700", "xs")
        f.lane(xc[i], yf, W, H, lane_style(i, 3, G_PASS, G_STOP), FINE[i], "s", i <= 3)
        if i == 2:
            f.rect(xc[i] - W / 2 - 0.03, yf - H / 2 - 0.03, W + 0.06, H + 0.06, "yellow", None)
            f.lane(xc[i], yf, W - 0.06, H - 0.06, ("green50", None, "green700"), FINE[i], "s", True)
        for y in (ym, ym2):
            f.lane(xc[i], y, 0.3, 0.26, ("green", None, "white") if i < 3 else IDLE, "1" if i < 3 else "0", "xs", i < 3)
    f.text(xr + 0.15, ym, "popcnt: K = 3", "w", "g900", "s", True)
    f.text(xr + 0.15, ym2, "popcnt: c = 3", "w", "g900", "s", True)
    f.rect(X0, yr - 0.23, 4 * P + W, 0.46, "yellow", None)
    f.text(X0 + (4 * P + W) / 2, yr, join("bin = 8K + c ", MINUS, " 1 = 26"), "c", "g900", "m", True)
    return f


# ---------------------------------------------------------------- 2. circle tree + 8x8 grid, paper palette
P_PASS, P_STOP, P_RES = ("pblue", "pblues", "pbluet"), ("pamber", "pamberd", "pambert"), ("pgreen", "pgreens", "pgreent")


def circle_tree_paper():
    f, R = Fig(), 0.33
    f.title("Binary search", "6 compares, one after another")
    xs = [3.30, 1.90, 2.85, 3.60, 3.00, 3.50]
    ghosts = [None, 4.70, 0.95, 2.10, 4.20, 2.50]
    ys = [-1.78 - 0.74 * d for d in range(6)]
    yq, xl, yl = -1.0, 3.10, ys[-1] - 0.76
    for d in range(1, 6):
        f.line([(xs[d - 1], ys[d - 1]), (ghosts[d], ys[d])], "g300", 0.5)
    pts = [(xs[0], yq)] + list(zip(xs, ys)) + [(xl, yl)]
    f.line(pts, "pamberd", 1.0)
    f.lane(xs[0], yq, 1.15, 0.42, ("white", "ink", "ink"), "x = 11.7", "s", True)
    for d, (i, ge) in enumerate(PROBES):
        if ghosts[d]:
            f.circle(ghosts[d], ys[d], 0.17, "g100", "g300")
        f.circle(xs[d], ys[d], R, "pamber", "pamberd", 0.7)
        f.text(xs[d], ys[d], f"{T[i]:.1f}", "c", "pambert", "s", True)
        f.text(0.0, ys[d], sub("T", i), "w", "g700", "s")
        nx, ny = (xs[d + 1], ys[d + 1]) if d < 5 else (xl, yl)
        dx, dy = nx - xs[d], ny - ys[d]
        ln, sg = (dx * dx + dy * dy) ** 0.5, (1 if dx < 0 else -1)
        f.text((xs[d] + nx) / 2 + sg * dy / ln * 0.19, (ys[d] + ny) / 2 - sg * dx / ln * 0.19, LT if dx < 0 else GE, "c", "pbluet", "s", True)
    f.lane(xl, yl, 0.95, 0.42, P_RES, "bin 26", "s", True)
    return f


def grid_paper():
    f, X0, Y0, PXc, PYc, W, H = Fig(), 0.75, -1.60, 0.76, 0.48, 0.72, 0.42
    f.title("Two-level SIMD search (AVX2)", "2 compares: last column, then row K")
    f.lane(6.75, -0.19, 1.15, 0.42, ("white", "ink", "ink"), "x = 11.7", "s", True)
    f.text(X0 - 0.15, Y0 + 0.37, "group", "e", "g700", "xs")
    xm = X0 + 8 * PXc + 0.2
    for c in range(8):
        f.text(X0 + c * PXc + W / 2, Y0 + 0.37, str(c), "c", "g700", "xs")
    for r in range(8):
        yc = Y0 - r * PYc
        f.text(X0 - 0.15, yc, str(r), "e", "g700", "xs")
        for c in range(8):
            xc = X0 + c * PXc + W / 2
            v = f"{T[8 * r + c]:.1f}"
            if c == 7:
                f.lane(xc, yc, W, H, lane_style(r, 3, P_PASS, P_STOP, ("g100", "g300", "g700")), v, "s", r <= 3)
            elif r == 3:
                st = P_RES if c == 2 else lane_style(c, 3, P_PASS, P_STOP, ("g100", "g300", "g700"))
                f.lane(xc, yc, W, H, st, v, "s", c <= 3, 1.0 if c == 2 else 0.5)
            else:
                f.lane(xc, yc, W, H, ("white", "g300", "g400"), v, "xs", False, 0.3)
        f.lane(xm, yc, 0.3, 0.26, ("pblues", None, "white") if r < 3 else IDLE, "1" if r < 3 else "0", "xs", r < 3)
    yb = Y0 - 7 * PYc - H / 2 - 0.3
    for c in range(8):
        f.lane(X0 + c * PXc + W / 2, yb, 0.3, 0.26, ("pblues", None, "white") if c < 3 else IDLE, "1" if c < 3 else "0", "xs", c < 3)
    f.badge(X0 + 7 * PXc + W / 2, Y0 + 0.78, 1, "pblues")
    f.badge(0.135, Y0 - 3 * PYc, 2, "pblues")
    f.text(xm + 0.3, Y0 - 3 * PYc, join(LARR, " K = 3"), "w", "ink", "s", True)
    f.text(xm + 0.3, Y0 - 3 * PYc + 0.3, "popcnt", "w", "g700", "xs")
    f.text(xm - 0.15, yb, "c = 3", "w", "ink", "s", True)
    f.lane(X0 + 1.75, yb - 0.6, 3.5, 0.46, P_RES, join("bin = 8K + c ", MINUS, " 1 = 26"), "m", True)
    return f


# ---------------------------------------------------------------- 3. rulers with hop arcs, Okabe-Ito palette
def ok_color(ge):
    return "okgreen" if ge else "okverm"


def rulers_scalar_ok():
    f, X0, U, V = Fig(), 0.3, 5.6 / 64, 0.7
    y1, y2 = -2.25, -4.45
    f.title("Binary search", "6 probes, each jump waits for the last")
    f.text(5.9, -0.19, "x = 11.7", "e", "okblue", "s", True)
    f.circle(4.84, -0.19, 0.055, "okblue")
    f.text(X0, y1 - 0.27, sub("T", 0), "c", "g700", "xs")
    f.text(X0 + 64 * U, y1 - 0.27, sub("T", 64), "c", "g700", "xs")
    f.poly([(X0 + 24 * U, y1 - 0.45), (X0 + 32 * U, y1 - 0.45), (X0 + 8 * V, y2 + 0.95), (X0, y2 + 0.95)], "oktint")
    f.ruler(X0, y1, 64, U, 8)
    f.ruler(X0, y2, 8, V, 1)
    f.line([(X0 + 2 * V, y2), (X0 + 3 * V, y2)], "okorange", 2.8)
    top = PROBES[:4]
    for k, (i, ge) in enumerate(top):
        x = X0 + i * U
        f.circle(x, y1, 0.065, ok_color(ge))
        f.badge(x, y1 + 0.28, k + 1, "ink", 0.12, "t")
        if i != 28:
            f.text(x, y1 - 0.27, sub("T", i), "c", ok_color(ge), "xs", True)
        if k:
            f.arc(X0 + top[k - 1][0] * U, x, y1 + 0.42, "g700")
    for j in range(9):
        f.text(X0 + j * V, y2 - 0.27, sub("T", 24 + j), "c", "g700", "xs")
        f.text(X0 + j * V, y2 - 0.52, f"{T[24 + j]:.1f}", "c", "ink", "xs")
    low = [(4, PROBES[3][1], 4), (2, PROBES[4][1], 5), (3, PROBES[5][1], 6)]
    for k, (j, ge, n) in enumerate(low):
        x = X0 + j * V
        f.circle(x, y2, 0.065, ok_color(ge))
        f.badge(x, y2 + 0.28, n, "ink", 0.12, "t")
        if k:
            f.arc(X0 + low[k - 1][0] * V, x, y2 + 0.42, "g700")
    f.circle(X0 + 2.6 * V, y2, 0.055, "okblue", "white", 0.5)
    f.lane(X0 + 2.5 * V, y2 - 0.95, 0.95, 0.42, ("okorange", None, "ink"), "bin 26", "s", True)
    return f


def rulers_simd_ok():
    f, X0, U, V = Fig(), 0.55, 0.125, 1.0
    y1, y2 = -2.0, -4.45
    f.title("Two-level SIMD search (AVX2)", "2 probes, 8 boundaries each, no jumps")
    f.text(9.3, -0.19, "x = 11.7", "e", "okblue", "s", True)
    f.circle(8.24, -0.19, 0.055, "okblue")
    f.poly([(X0 + 24 * U, y1 - 0.55), (X0 + 32 * U, y1 - 0.55), (X0 + 8 * V, y2 + 0.78), (X0, y2 + 0.78)], "oktint")
    f.ruler(X0, y1, 64, U, 8)
    f.ruler(X0, y2, 8, V, 1)
    f.line([(X0 + 2 * V, y2), (X0 + 3 * V, y2)], "okorange", 2.8)
    f.badge(0.135, y1, 1, "ink")
    f.badge(0.135, y2, 2, "ink")
    for g in range(8):
        ge = g < 3
        col = ok_color(ge) if g <= 3 else "g500"
        for x, y, idx, val in [(X0 + (8 * g + 7) * U, y1, 8 * g + 7, LAST[g]), (X0 + g * V, y2, 24 + g, FINE[g])]:
            f.circle(x, y, 0.065, col)
            f.text(x, y + 0.52, sub("T", idx), "c", "g700", "xs")
            f.text(x, y + 0.27, val, "c", col if g <= 3 else "g700", "s", g <= 3)
            f.lane(x, y - 0.32, 0.3, 0.26, ("okgreen", None, "white") if ge else IDLE, "1" if ge else "0", "xs", ge)
    f.text(X0 + 8.15, y1 - 0.32, "K = 3", "w", "ink", "s", True)
    f.text(X0 + 8.15, y2 - 0.32, "c = 3", "w", "ink", "s", True)
    f.circle(X0 + 2.6 * V, y2, 0.055, "okblue", "white", 0.5)
    f.lane(X0 + 2.5 * V, y2 - 0.95, 3.4, 0.46, ("okorange", None, "ink"), join("bin = 8K + c ", MINUS, " 1 = 26"), "m", True)
    return f


# ---------------------------------------------------------------- 4. shrinking candidate interval, blue ramp + orange
RAMP = ["b2", "b3", "b4", "b5", "b6", "b7"]
B_PASS, B_STOP = ("b5", None, "white"), ("orange", None, "white")


def funnel_scalar_blue():
    f, X0, W, H = Fig(), 0.5, 3.6, 0.26
    u = W / 64
    ys = [-1.4 - 0.7 * k for k in range(7)]
    f.title("Binary search", "each compare halves the candidate bins")
    f.text(5.6, -0.95, "bins left", "c", "g700", "xs")
    for k in range(7):
        lo, hi = CAND[k]
        if k:
            f.poly([(X0 + lo * u, ys[k - 1] - H / 2), (X0 + hi * u, ys[k - 1] - H / 2),
                    (X0 + hi * u, ys[k] + H / 2), (X0 + lo * u, ys[k] + H / 2)], "b1")
    for k in range(7):
        lo, hi = CAND[k]
        f.rect(X0, ys[k] - H / 2, W, H, "g100", None, 0.5, 0.8)
        f.rect(X0 + lo * u, ys[k] - H / 2, (hi - lo) * u, H, RAMP[k] if k < 6 else "orange", None, 0.5, 0.4)
        f.text(5.6, ys[k], str(hi - lo), "c", "ink", "s", True)
        if k < 6:
            i, ge = PROBES[k]
            f.line([(X0 + i * u, ys[k] - H / 2 - 0.07), (X0 + i * u, ys[k] + H / 2 + 0.07)], "orange", 1.1)
            f.badge(0.135, ys[k], k + 1, "b6")
            f.text(4.3, ys[k], decision(i, ge), "w", "ink", "s")
    f.text(4.3, ys[6], "bin 26", "w", "oranged", "s", True)
    return f


def funnel_simd_blue():
    f, X0, W, H = Fig(), 0.5, 3.6, 0.26
    u = W / 64
    ys = [-1.4, -1.4 - 0.7 * 3, -1.4 - 0.7 * 6]
    cand = [(0, 64), (23, 31), (26, 27)]
    f.title("Two-level SIMD search (AVX2)", "each compare divides the candidate bins by 8")
    for k in (1, 2):
        lo, hi = cand[k]
        f.poly([(X0 + lo * u, ys[k - 1] - H / 2), (X0 + hi * u, ys[k - 1] - H / 2),
                (X0 + hi * u, ys[k] + H / 2), (X0 + lo * u, ys[k] + H / 2)], "b1")
    LX, LP, LW = 4.5, 0.56, 0.53
    for k in range(3):
        lo, hi = cand[k]
        f.rect(X0, ys[k] - H / 2, W, H, "g100", None, 0.5, 0.8)
        f.rect(X0 + lo * u, ys[k] - H / 2, (hi - lo) * u, H, ["b2", "b5", "orange"][k], None, 0.5, 0.4)
        f.text(X0, ys[k] - 0.32, ["64 candidate bins", "8 candidate bins", "1 bin"][k], "w", "g700", "xs")
        f.line([(X0 + W + 0.08, ys[k]), (LX - 0.1, ys[k])], "g400", 0.4)
        if k == 2:
            break
        f.badge(0.135, ys[k], k + 1, "b6")
        ticks = [8 * g + 7 for g in range(8)] if k == 0 else list(range(24, 32))
        vals = LAST if k == 0 else FINE
        for g, i in enumerate(ticks):
            f.line([(X0 + i * u, ys[k] - H / 2 - 0.07), (X0 + i * u, ys[k] + H / 2 + 0.07)], "orange" if k == 0 else "white", 0.9 if k == 0 else 0.3)
            xc = LX + LP * g + LW / 2
            f.text(xc, ys[k] + 0.37, sub("T", i), "c", "g700", "t")
            f.lane(xc, ys[k], LW, 0.4, lane_style(g, 3, B_PASS, B_STOP, ("g100", None, "g700")), vals[g], "xs", g <= 3)
        f.text(LX, ys[k] + 0.68, ["compare x with the 8 group maxima", "compare x with the 8 boundaries of group K"][k], "w", "ink", "xs")
        f.text(LX + 8 * LP + 0.1, ys[k], ["K = 3", "c = 3"][k], "w", "ink", "s", True)
        f.text(LX, ys[k] - 0.36, join("3 lanes pass (x ", GE, " T)"), "w", "g700", "xs")
    f.lane(LX + 1.75, ys[2], 3.5, 0.46, ("orange", None, "white"), join("bin = 8K + c ", MINUS, " 1 = 26"), "m", True)
    return f


# ---------------------------------------------------------------- 5. trace table + instruction datapath, two palettes
NEUT = ("white", "g400", "ink")
PAL_PURPLE = dict(bar="p600", bar_end="p800", yes=("p600", None, "white"), no=("white", "p300", "p600"),
                  result=("p800", None, "white"), query=("p50", "p300", "p800"), on=("p600", None, "white"),
                  off=("white", "p300", "p300"), cnt=("p50", "p600", "p800"), badge="p600", lane_pass=NEUT, lane_stop=NEUT)
PAL_GOOGLE = dict(bar="blue", bar_end="yellow", yes=("green", None, "white"), no=("red50", "red", "red700"),
                  result=("yellow", None, "g900"), query=("blue50", "blue", "blue700"), on=("green", None, "white"),
                  off=("g100", "g300", "g500"), cnt=("white", "yellow", "g900"), badge="blue", bands=("blue50", "yellow50"), show_x=True, friendly=True,
                  lane_pass=("green50", "green", "green700"), lane_stop=("red50", "red", "red700"), tally=("blue", "red"))


# Executed instructions per lookup for x = 11.7, by kind: o = other, c = boundary compare, b = conditional branch.
# Source: instruction_count/README.md (disassembly of the benchmark binary, origin/main 779d30dd, icpx 2025.2.1).
# One scalar probe, in execution order: (group, [(mnemonic, kind)]). "go right" runs only when x >= T.
SCALAR_GROUPS = [("compare", [("shr", "o"), ("vmovss", "o"), ("vucomiss", "c"), ("ja", "b")]),
                 ("go right", [("lea", "o"), ("not", "o"), ("add", "o"), ("jmp", "o")]),
                 ("loop", [("mov", "o"), ("test", "o"), ("jle", "b")])]
SCALAR_ITER = {ge: "".join(k for g, ins in SCALAR_GROUPS for _, k in ins if ge or g != "go right")
               for ge in (False, True)}                  # go left 7 / go right 11
SCALAR_OVERHEAD = "ob" + "oobooo" + "ooboobo"            # type dispatch 2, setup 6, index check 7
AVX2_ROWS = ["o", "", "c", "o", "oo", "ob", "oo", "c", "o", "o", "ooo"]   # both loads fold into the compares
AVX2_OVERHEAD = "oooo" + "obobob" + "oo" + "ob"          # call site 4, kernel dispatch 6, vzeroupper + ret 2, index check 2
TIMES = (r"$\times$", "×")
SQ, SQP, MP = 0.16, 0.19, 0.24   # square size, pitch in a strip, pitch in the instruction matrix


def squares(f, x, y, kinds, c, count=False):
    cmp_col, br_col = c["tally"]
    for j, k in enumerate(kinds):
        f.rect(x + SQP * j, y - SQ / 2, SQ, SQ, {"o": "g400", "c": cmp_col, "b": br_col}[k], None, 0.5, 0.4)
    if not kinds:
        f.text(x, y, "0", "w", "g500", "xs")
    if count:
        f.text(x + SQP * len(kinds) + 0.05, y, str(len(kinds)), "w", "g700", "xs")


def instr_matrix(f, x0, yh, rows, c):
    """Scalar loop as a matrix: one column per instruction (named once, on top), one row per probe."""
    cmp_col, br_col = c["tally"]
    col = {"o": "g400", "c": cmp_col, "b": br_col}
    x = x0
    for g, ins in SCALAR_GROUPS:
        f.text(x + MP * len(ins) / 2 - (MP - SQ) / 2, yh, g, "c", "g700", "xs", True)
        for name, k in ins:
            f.text(x + SQ / 2, yh + 0.3, name, "w", "g700" if k == "o" else col[k], "xs", k != "o", False, 90)
            for y, ge in rows:
                if ge or g != "go right":
                    f.rect(x, y - SQ / 2, SQ, SQ, col[k], None, 0.5, 0.4)
                else:
                    f.rect(x, y - SQ / 2, SQ, SQ, "white", "g300", 0.4, 0.4)
            x += MP
        x += 0.1
    for y, ge in rows:
        f.text(x - 0.1 + 0.02, y, str(len(SCALAR_ITER[ge])), "w", "g700", "xs")


def tally_footer(f, y, kinds, formula, c):
    f.text(0, y, str(len(kinds)), "w", "g900", "l", True)
    f.text(0.62, y - 0.03, formula, "w", "g700", "s")
    for xs, k, one, many in [(0.0, "c", "compare", "compares"), (1.5, "b", "conditional branch", "conditional branches"),
                             (4.3, "o", "other", "other")]:
        if k == "o" and c.get("search_only"):             # paper figure: only the total, compares and branches
            continue
        n = kinds.count(k)
        label = f"{n} {one if n == 1 else many}"
        squares(f, xs, y - 0.45, k, c)
        f.text(xs + 0.25, y - 0.45, (rf"\vphantom{{bp}}{label}", label), "w", "g700", "xs")


def trace_table(c, footer_y=None):
    f, RH, tally = Fig(), 0.56, c.get("tally")
    if footer_y is not None:  # stretch the rows so the tally lands on the given line
        RH = (-1.0 - 0.55 - 0.5 - footer_y) / 6.5
    f.title("Binary search", "one row per compare")
    if c.get("show_x"):
        f.lane(3.2, -0.19, 1.15, 0.42, c["query"], "x = 11.7", "s", True)
    cols = {"n": 0.2, "bar": 0.55, "probe": 3.0, "val": 3.75, "ok": 4.6, "go": 5.45}
    if tally:
        cols.update(probe=2.3, val=2.95, ok=3.65, sq=4.2)
    TW, yh = (7.45 if tally else 5.9), -1.0
    heads = [("n", (r"\#", "#")), ("probe", "probe"), ("val", "value"), ("ok", join("x ", GE, " T ?"))] + ([] if tally else [("go", "go")])
    for key, s in heads:
        f.text(cols[key], yh, s, "c", "g700", "xs", True)
    f.text(cols["bar"], yh, "candidates" if tally else "candidate bins", "w", "g700", "xs", True)
    f.line([(0, yh + 0.22), (TW, yh + 0.22)], "ink", 0.7)
    f.line([(0, yh - 0.22), (TW, yh - 0.22)], "ink", 0.4)
    BW = 1.4 if tally else 2.0
    u = BW / 64
    for k in range(7):
        y = yh - 0.55 - RH * k
        if k % 2 == 0:
            f.rect(0, y - RH / 2, TW, RH, "g100", None, 0.5, 0)
        lo, hi = CAND[k]
        f.rect(cols["bar"], y - 0.06, BW, 0.12, "g300", None, 0.5, 0.5)
        f.rect(cols["bar"] + lo * u, y - 0.1, (hi - lo) * u, 0.2, c["bar"] if k < 6 else c["bar_end"], None, 0.5, 0.4)
        if k == 6:
            if tally:
                f.lane((cols["probe"] + cols["ok"]) / 2 + 0.1, y, 1.75, 0.4, c["result"], "bin 26", "s", True)
                squares(f, cols["sq"], y, SCALAR_OVERHEAD, c, True)
            else:
                f.lane((cols["probe"] + cols["go"]) / 2, y, 2.9, 0.4, c["result"], "bin 26", "s", True)
            break
        i, ge = PROBES[k]
        f.line([(cols["bar"] + i * u, y - 0.16), (cols["bar"] + i * u, y + 0.16)], "ink", 0.8)
        f.text(cols["n"], y, str(k + 1), "c", "ink", "s", True)
        f.text(cols["probe"], y, sub("T", i), "c", "ink", "s")
        f.text(cols["val"], y, f"{T[i]:.1f}", "c", "ink", "s")
        f.lane(cols["ok"], y, 0.6, 0.32, c["yes"] if ge else c["no"], "yes" if ge else "no", "xs", True)
        if not tally:
            f.text(cols["go"], y, join("right ", RARR) if ge else join(LARR, " left"), "c", "g700", "xs")
    yb = yh - 0.55 - RH * 6 - RH / 2
    f.line([(0, yb), (TW, yb)], "ink", 0.7)
    if tally:
        instr_matrix(f, cols["sq"], yh, [(yh - 0.55 - RH * k, ge) for k, (_, ge) in enumerate(PROBES)], c)
        kinds = "".join(SCALAR_ITER[ge] for _, ge in PROBES) + SCALAR_OVERHEAD
        tally_footer(f, yb - 0.5, kinds, join("instructions = 3 ", TIMES, " 7 + 3 ", TIMES, " 11 + 15 (dispatch, setup, index check)"), c)
    return f


# Plain operation names for the SIMD rows, with the intrinsic from the paper's AVX2 listing underneath.
FRIENDLY = {"T": "boundaries T", "x": "broadcast x", "coarse": "load maxima", "mask": "compare with x",
            "bits": "mask to bits", "K": "count ones", "j": "count ones", "check": join("K ", LT, " 8 ?"),
            "fine": "load group K", "bin": join("8K + j ", MINUS, " 1")}
INTRINSIC = {"x": "_mm256_set1_ps", "coarse": "_mm256_load_ps", "mask": "_mm256_cmp_ps", "bits": "_mm256_movemask_ps",
             "K": "_mm_popcnt_u32", "fine": "_mm256_load_ps", "j": "_mm_popcnt_u32"}


def datapath(c):
    f, X0, P, W, H, RP, tally = Fig(), 2.4, 0.76, 0.72, 0.38, 0.56 if c.get("friendly") else 0.51, c.get("tally")
    xc = [X0 + P * i + W / 2 for i in range(8)]
    xr = X0 + 7 * P + W
    f.text(0, 0, "Two-pass SIMD search (AVX2)", "w", "g900", "m", True)
    if not c.get("friendly"):
        f.text(0, -0.38, "register contents after each instruction" + (" (C: the 8 group maxima)" if tally else ""), "w", "g700", "xs")
    show_x = c.get("show_x")
    if show_x:
        f.lane(xr + 0.55, -0.19, 1.15, 0.42, c["query"], "x = 11.7", "s", True)
    instr = ([""] if show_x else []) + AVX2_ROWS
    rows = ([("T[0..63]", "T")] if show_x else []) + ([("set1_ps(x)", "x"), ("load_ps(C)", "coarse"), ("cmp_ps(GE)", "mask"), ("movemask_ps", "bits"), ("popcnt", "K")]
            + ([("if (K < 8)", "check")] if tally else [])
            + [("load_ps(T+8K)", "fine"), ("cmp_ps(GE)", "mask"), ("movemask_ps", "bits"), ("popcnt", "j"), ("8K + j - 1", "bin")])
    y, xs, bands = -0.75 if c.get("friendly") else -1.05, xr + 0.95, c.get("bands")
    if bands:  # one pastel band per step: rows from the load up to the row before the next group
        yy, tops = y, {}
        for name, kind in rows:
            yy -= 0.12 if kind in ("fine", "bin") else 0
            tops[kind] = tops.get(kind, yy)
            yy -= RP
        for col, (a, b) in zip(bands, (("coarse", "fine"), ("fine", "bin"))):
            top, bot = tops[a] + RP / 2, tops[b] + 0.12 + RP / 2
            f.rect(-0.1, bot, (xs + 0.7 if tally else xr + 1.5) + 0.1, top - bot, col, None, 0.5, 3)
    if tally:
        f.text(xs + 0.55, y + 0.4, "instructions", "e", "g700", "xs", True)
    for r, (name, kind) in enumerate(rows):
        if kind in ("fine", "bin"):
            if not bands:
                f.line([(0, y + RP / 2 - 0.06), (xs + 0.55 if tally else xr, y + RP / 2 - 0.06)], "g300", 0.4)
            y -= 0.12
        if c.get("friendly"):
            real = INTRINSIC.get(kind)
            f.text(X0 - 0.15, y + (0.1 if real else 0), FRIENDLY[kind], "e", "ink", "s")
            if real:
                f.text(X0 - 0.15, y - 0.14, code(real), "e", "g700", "t", False, True)
        else:
            f.text(X0 - 0.15, y, code(name), "e", "ink", "xs", False, True)
        if tally and kind != "T":
            squares(f, xs, y, instr[r], c)
        if kind == "T":  # the histogram's 64 boundaries: 8 groups, last cell of each = group maximum, group K tinted
            f.text(xr + 0.15, y, "64 bins", "w", "g700", "xs")
            for i in range(8):
                x0, sel = xc[i] - W / 2, i == 3
                f.rect(x0, y - 0.13, W, 0.26, "yellow50" if sel else "g100", "yellow" if sel else "g300", 0.9 if sel else 0.5)
                f.rect(x0 + W * 7 / 8, y - 0.13, W / 8, 0.26, "g700", None, 0.5, 0.6)
                for j in range(1, 8):
                    f.line([(x0 + W * j / 8, y - 0.11), (x0 + W * j / 8, y + 0.11)], "yellow" if sel else "g300", 0.3)
        if kind in ("coarse", "fine"):
            f.badge(0.135, y, 1 if kind == "coarse" else 2, c["badge"])
            if not tally:
                f.text(xr + 0.15, y, "group maxima" if kind == "coarse" else "group K", "w", "g700", "xs")
        for i in range(8):
            if kind == "x":
                f.lane(xc[i], y, W, H, c["query"], "11.7", "s")
            elif kind in ("coarse", "fine"):
                f.lane(xc[i], y, W, H, lane_style(i, 3, c["lane_pass"], c["lane_stop"], NEUT), (LAST if kind == "coarse" else FINE)[i], "s")
            elif kind == "mask":
                f.lane(xc[i], y, W, H, c["on"] if i < 3 else c["off"], "1" if i < 3 else "0", "s", True)
        if kind == "bits":
            f.lane((xc[5] + xc[7]) / 2, y, 2 * P + W, H, NEUT, "0b00000111", "s")
        elif kind == "check":
            f.lane(xc[7], y, W, 0.32, c["yes"], "yes", "xs", True)
        elif kind in ("K", "j", "bin"):
            f.lane(xc[7], y, W, H, c["result"] if kind == "bin" else c["cnt"], "26" if kind == "bin" else "3", "s", True)
            f.text(xr + 0.15, y, f"= {kind}", "w", "ink", "s", True)
        y -= RP
    if tally:
        search_only = c.get("search_only")            # leave out call, dispatch and index check, here and in the scalar panel
        kinds = "".join(AVX2_ROWS) + ("" if search_only else AVX2_OVERHEAD)
        f.footer_y = y + RP - H / 2 - 0.5
        tally_footer(f, f.footer_y, kinds, "instructions = 1 broadcast + 6 in pass 1 + 5 in pass 2 + 3 for the bin" if search_only else
                     "instructions = 15 in the rows above + 14 (call, kernel dispatch, index check)", c)
    return f


GLOSS_SCALAR = {"shr": "halve range", "vmovss": "load boundary", "vucomiss": "compare with x", "ja": "branch",
                "lea": "move start", "not": "negate step", "add": "shrink count", "jmp": "jump back",
                "mov": "save count", "test": "any left?", "jle": "exit if none"}


def trace_and_instructions(c, footer_y):
    """Scalar panel: the six probes as a table (left), and what one probe executes (right)."""
    f, yh = Fig(), -0.7
    RH = (yh - 0.22 - 0.5 - footer_y) / 7            # rows stretch so the tally lands on footer_y
    cols = {"n": 0.2, "bar": 0.5, "num": 1.97, "val": 2.88, "ok": 3.58, "cnt": 4.28}
    TW, BW = 4.62, 0.85
    u = BW / 64
    f.text(0, 0, "Binary search", "w", "g900", "m", True)
    for key, s in [("n", (r"\#", "#")), ("num", "bin number"), ("val", "value"), ("ok", join("x ", GE, " T ?")), ("cnt", "instr.")]:
        f.text(cols[key], yh, s, "c", "g700", "xs", True)
    f.text(cols["bar"], yh, "bins", "w", "g700", "xs", True)
    f.line([(0, yh + 0.22), (TW, yh + 0.22)], "ink", 0.7)
    for k in range(7):
        y = yh - 0.22 - RH * (k + 0.5)
        if k % 2 == 0:
            f.rect(0, y - RH / 2, TW, RH, "g100", None, 0.5, 0)
        lo, hi = CAND[k]
        f.rect(cols["bar"], y - 0.06, BW, 0.12, "g300", None, 0.5, 0.5)
        f.rect(cols["bar"] + lo * u, y - 0.1, (hi - lo) * u, 0.2, c["bar"] if k < 6 else c["bar_end"], None, 0.5, 0.4)
        if k == 6:
            f.lane((cols["num"] + cols["ok"]) / 2 + 0.1, y, 1.75, 0.4, c["result"], "bin 26", "s", True)
            break
        i, ge = PROBES[k]
        f.line([(cols["bar"] + i * u, y - 0.16), (cols["bar"] + i * u, y + 0.16)], "ink", 0.8)
        f.text(cols["n"], y, str(k + 1), "c", "ink", "s", True)
        f.text(cols["num"], y, str(i), "c", "ink", "s")
        f.text(cols["val"], y, f"{T[i]:.1f}", "c", "ink", "s")
        f.lane(cols["ok"], y, 0.6, 0.32, c["yes"] if ge else c["no"], "yes" if ge else "no", "xs", True)
        f.text(cols["cnt"], y, str(len(SCALAR_ITER[ge])), "c", "ink", "s", True)
    yb = yh - 0.22 - RH * 7
    f.line([(0, yb), (TW, yb)], "ink", 0.7)
    f.line([(0, yh - 0.22), (TW, yh - 0.22)], "ink", 0.4)   # after the rows, so their fill does not cover it
    # right: the instructions of one probe, grouped by when they run
    x0, x1, top, gap = TW + 0.3, TW + 3.95, yh + 0.22, 0.08
    lp = (top - yb - 2 * gap) / 14                    # 11 instructions + 3 captions
    y = top
    for g, ins in SCALAR_GROUPS:
        cond = g == "go right"
        f.rect(x0, y - lp * (len(ins) + 1), x1 - x0, lp * (len(ins) + 1), "green50" if cond else "g100", None, 0.5, 2)
        cap = {"compare": f"for every compare: {len(ins)} initial instr.", "go right": join("only if x ", GE, f" T: {len(ins)} more instr."),
               "loop": f"then {len(ins)} final instructions"}[g]
        f.text(x0 + 0.1, y - lp / 2, cap, "w", "green700" if cond else "g700", "xs", True)
        for j, (name, k) in enumerate(ins):
            yy = y - lp * (j + 1.5)
            f.text(x0 + 1.75, yy, GLOSS_SCALAR[name], "e", "ink", "xs")
            squares(f, x0 + 1.88, yy, k, c)
            f.text(x0 + 2.17, yy, name, "w", "g700", "xs", False, True)
        y -= lp * (len(ins) + 1) + gap
    kinds = "".join(SCALAR_ITER[ge] for _, ge in PROBES)
    tally_footer(f, footer_y, kinds, join("instructions = 3 ", TIMES, " 7 + 3 ", TIMES, " 11"), c)
    return f


def shared_header(f, width, c):
    """Top centre: x, then the bin boundaries, marked with what each search reads.

    Upright values do not fit 64 cells: groups without a hit show first, dots, last. All probes stay visible."""
    y0, h, dots = 0.95, 0.4, 0.55                     # dots = width of a "..." cell relative to a value cell
    cells = [i for g in range(8) for i in (range(8 * g, 8 * g + 8) if g == 3 else (8 * g, None, 8 * g + 7))]
    cw = width / sum(dots if i is None else 1 for i in cells)
    step1, step2 = c["bands"]
    f.lane(width / 2, y0 + h + 0.8, 2.6, 0.42, c["query"], "Search for x = 11.7", "s", True)
    x, mid, edges = 0, {}, [0]
    for i in cells:
        w = cw * (dots if i is None else 1)
        fill = "white" if i is None else step1 if i % 8 == 7 else step2 if 24 <= i < 32 else "white"
        f.rect(x, y0, w, h, fill, "g300", 0.3, 0)
        if i is None:
            f.text(x + w / 2, y0 + h / 2, (r"\ldots", "…"), "c", "g700", "s")
        else:
            mid[i] = x + w / 2
            if i != 26:
                f.text(mid[i], y0 + h / 2, f"{T[i]:.1f}", "c", "ink" if fill != "white" else "g700", "s")
        x += w
        if i is not None and i % 8 == 7:
            edges.append(x)
    for e in edges:
        f.line([(e, y0 - 0.05), (e, y0 + h + 0.05)], "g700", 0.6)
    f.rect(mid[26] - cw / 2, y0, cw, h, step2, "yellow", 1.2, 0)
    f.text(mid[26], y0 + h / 2, f"{T[26]:.1f}", "c", "ink", "s", True)
    yl, yc = y0 + h + 0.24, y0 - 0.24
    f.text(0, yl, join("64 sorted bin boundaries ", (rf"\ {{\ttfamily\fontsize{{{PT['xs']}}}{{{PT['s']}}}\selectfont T[0..63]}}",
           f' <tspan font-family="Roboto Mono, Menlo, monospace" font-size="{PT["xs"] * PT2PX:.1f}">T[0..63]</tspan>')), "w", "ink", "s")
    for k, (i, ge) in enumerate(PROBES):
        f.badge(mid[i], yc, k + 1, c["yes"][0] if ge else "red", 0.125, "t")
    f.text(mid[16] - 0.35, yc, "Binary search compares:", "e", "ink", "s")   # ends just before the leftmost circle
    xr = width
    for label, col in [("SIMD pass 2", step2), ("SIMD pass 1", step1)]:
        f.text(xr, yl, label, "e", "g700", "xs")
        xr -= 0.1 * len(label) + 0.12
        f.rect(xr - 0.16, yl - 0.08, 0.16, 0.16, col, "g300", 0.3, 0.4)
        xr -= 0.45


def shifted(fig, dx):
    """Copy of fig's items moved right by dx."""
    out = []
    for it in fig.items:
        if it[0] in ("poly", "line", "bezier"):
            out.append((it[0], [(x + dx, y) for x, y in it[1]]) + it[2:])
        else:
            out.append((it[0], it[1] + dx) + it[2:])
    return out


def combined(c, gap=0.5):
    """Both panels as one two-column figure: shared x and bin vector on top, tallies on one line."""
    pal = dict(c, show_x=False, search_only=True)
    simd = datapath(pal)
    f = trace_and_instructions(pal, simd.footer_y)
    right = max(it[1] + it[3] for it in f.items if it[0] == "rect")
    f.line([(right + gap / 2 + 0.1, 0.15), (right + gap / 2 + 0.1, simd.footer_y - 0.6)], "g300", 0.5)
    f.items += shifted(simd, right + gap + 0.2)
    shared_header(f, max(it[1] + it[3] for it in f.items if it[0] == "rect"), pal)
    return f


STYLES = [
    ("tree_registers_google", tree_google, registers_google),
    ("circle_tree_grid_paper_palette", circle_tree_paper, grid_paper),
    ("rulers_arcs_okabe_ito", rulers_scalar_ok, rulers_simd_ok),
    ("interval_funnel_blue_orange", funnel_scalar_blue, funnel_simd_blue),
    ("trace_table_datapath_purple", lambda: trace_table(PAL_PURPLE), lambda: datapath(PAL_PURPLE)),
    ("trace_table_datapath_google", lambda: trace_table(PAL_GOOGLE), lambda: datapath(PAL_GOOGLE)),
]

if __name__ == "__main__":
    for name, scalar, simd in STYLES:
        for part, fn in (("scalar", scalar), ("simd", simd)):
            fig = fn()
            (HERE / f"{name}_{part}.tex").write_text(fig.tikz(f"{name}, {part} panel. x = 11.7 lands in bin 26."))
            (HERE / f"{name}_{part}.svg").write_text(fig.svg())
        print("wrote", name)
    fig = combined(PAL_GOOGLE)
    (HERE / "binary_vs_simd_search_google_single_figure.tex").write_text(fig.tikz("Scalar and SIMD bin search as one two-column figure. x = 11.7 lands in bin 26."))
    (HERE / "binary_vs_simd_search_google_single_figure.svg").write_text(fig.svg())
    print("wrote binary_vs_simd_search_google_single_figure")
