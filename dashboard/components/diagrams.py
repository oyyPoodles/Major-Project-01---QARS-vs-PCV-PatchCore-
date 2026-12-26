"""Technical vector diagrams (inline SVG): grid-aligned nodes of one size, orthogonal arrows, groups, legend.

Layout is declarative: every node sits on a (col, row) grid cell, so elements are aligned by
construction. All nodes in a diagram share one size, computed from the longest wrapped text so
nothing is clipped. Edges are routed orthogonally:

* same row    -> straight horizontal arrow between facing sides
* same column -> straight vertical arrow between facing sides
* otherwise   -> "hvh" (out sideways, vertical in the gap next to the target, in sideways) or
                 "vhv" (down/up, horizontal in the channel between rows, down/up into the target)

`sp` / `dp` shift the source / target attachment point (px) so parallel arrows never overlap.
Node states: implemented, data, proposed, undefined, excluded, emphasis.
"""

from __future__ import annotations

import itertools
from html import escape
from typing import Optional, Sequence

import streamlit as st

from dashboard.components import theme as T

GAP_X, GAP_Y, PAD = 48, 60, 18
LABEL_PX, SUB_PX = 15, 12.5
LABEL_CW, SUB_CW = 8.5, 6.9          # conservative average glyph widths (Inter / Segoe UI)
LABEL_LH, SUB_LH = 19, 16
_uid = itertools.count()

STATES = {
    #            fill        stroke        dash    text       sub
    "implemented": (T.SURFACE, T.DARK, "", T.TEXT, T.TEXT_2),
    "data": (T.FILL, T.TEXT_3, "", T.TEXT, T.TEXT_2),
    "emphasis": (T.DARK, T.DARK, "", "#FFFFFF", "#C9C9C9"),
    "proposed": (T.SURFACE, T.DARK, "5 3", T.TEXT, T.TEXT_2),
    "undefined": ("url(#hatch)", T.TEXT_3, "2 3", T.TEXT, T.TEXT_2),
    "excluded": (T.SURFACE, T.AXIS, "3 3", T.TEXT_3, T.TEXT_3),
}
LEGEND = {
    "implemented": "Implemented (used for reported results)",
    "data": "Data / artefact",
    "emphasis": "Key component",
    "proposed": "Proposed, not implemented",
    "undefined": "Undefined (no design decided)",
    "excluded": "Excluded from evaluation",
}


def _wrap(text: str, max_chars: int) -> list[str]:
    words, lines, cur = str(text).split(), [], ""
    for w in words:
        if len(w) > max_chars:                      # hard-break very long tokens
            if cur:
                lines.append(cur)
                cur = ""
            while len(w) > max_chars:
                lines.append(w[:max_chars - 1] + "-")
                w = w[max_chars - 1:]
        cand = f"{cur} {w}".strip()
        if len(cand) <= max_chars:
            cur = cand
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines or [""]


def _legend_swatch(state: str) -> str:
    fill, stroke, dash, *_ = STATES[state]
    bg = "repeating-linear-gradient(45deg,#E2E2E2 0 2px,#FFFFFF 2px 5px)" if fill.startswith("url") else fill
    style = "dashed" if dash else "solid"
    return f"<span><i style='background:{bg};border:1.4px {style} {stroke}'></i>{escape(LEGEND[state])}</span>"


def svg(nodes: Sequence[dict], edges: Sequence, groups: Sequence[dict] = (), node_w: int = 196) -> tuple[str, set]:
    """Return (svg_markup, states_used). node = {id, label, sub?, col, row, state?};
    edge = (src, dst) or {src, dst, label?, dashed?, route?, sp?, dp?}; group = {label, members}."""
    uid = f"qd{next(_uid)}"
    lab_chars = int((node_w - 20) / LABEL_CW)
    sub_chars = int((node_w - 18) / SUB_CW)
    wrapped = {}
    need_h = 0
    for n in nodes:
        ll = _wrap(n["label"], lab_chars)
        sl = _wrap(n["sub"], sub_chars) if n.get("sub") else []
        wrapped[n["id"]] = (ll, sl)
        need_h = max(need_h, len(ll) * LABEL_LH + len(sl) * SUB_LH + (4 if sl else 0) + 22)
    H = max(60, need_h)
    W = node_w
    gtop = 26 if groups else 0
    gy = GAP_Y + (30 if groups else 0)
    ox, oy = PAD + (14 if groups else 0), PAD + gtop
    ncols = max(n["col"] for n in nodes) + 1
    nrows = max(n["row"] for n in nodes) + 1
    width = ox * 2 + ncols * W + (ncols - 1) * GAP_X
    height = oy + nrows * H + (nrows - 1) * gy + PAD + (14 if groups else 0)

    box = {}
    for n in nodes:
        x = ox + n["col"] * (W + GAP_X)
        y = oy + n["row"] * (H + gy)
        box[n["id"]] = dict(x=x, y=y, cx=x + W / 2, cy=y + H / 2, r=x + W, b=y + H, col=n["col"], row=n["row"])

    out = [f"<svg viewBox='0 0 {width:.0f} {height:.0f}' xmlns='http://www.w3.org/2000/svg' role='img' "
           f"font-family='{escape(T.FONT)}'>",
           f"<defs><marker id='{uid}a' viewBox='0 0 10 10' refX='9' refY='5' markerWidth='7' markerHeight='7' "
           f"orient='auto-start-reverse'><path d='M0,0 L10,5 L0,10 z' fill='{T.DARK_2}'/></marker>"
           f"<pattern id='{uid}h' width='6' height='6' patternUnits='userSpaceOnUse' patternTransform='rotate(45)'>"
           f"<rect width='6' height='6' fill='#FFFFFF'/><line x1='0' y1='0' x2='0' y2='6' stroke='#E2E2E2' "
           f"stroke-width='2'/></pattern></defs>"]

    # groups (behind everything)
    for g in groups:
        mem = [box[m] for m in g["members"] if m in box]
        if not mem:
            continue
        x0 = min(b["x"] for b in mem) - 14
        y0 = min(b["y"] for b in mem) - 26
        x1 = max(b["r"] for b in mem) + 14
        y1 = max(b["b"] for b in mem) + 14
        out.append(f"<rect x='{x0}' y='{y0}' width='{x1 - x0}' height='{y1 - y0}' rx='3' fill='{T.SURFACE_2}' "
                   f"stroke='{T.BORDER_STRONG}' stroke-width='1' stroke-dasharray='1 0'/>")
        out.append(f"<text x='{x0 + 10}' y='{y0 + 17}' font-size='11' font-weight='600' letter-spacing='1.1' "
                   f"fill='{T.TEXT_3}'>{escape(g['label'].upper())}</text>")

    # edges
    labels = []
    for e in edges:
        e = {"src": e[0], "dst": e[1]} if isinstance(e, (tuple, list)) else dict(e)
        a, b = box[e["src"]], box[e["dst"]]
        sp, dp = e.get("sp", 0), e.get("dp", 0)
        if a["row"] == b["row"]:
            y1, y2 = a["cy"] + sp, b["cy"] + dp
            x1, x2 = (a["r"], b["x"]) if b["x"] > a["x"] else (a["x"], b["r"])
            pts = [(x1, y1), (x2, y2)] if y1 == y2 else [(x1, y1), ((x1 + x2) / 2, y1), ((x1 + x2) / 2, y2), (x2, y2)]
        elif a["col"] == b["col"]:
            x1, x2 = a["cx"] + sp, b["cx"] + dp
            y1, y2 = (a["b"], b["y"]) if b["y"] > a["y"] else (a["y"], b["b"])
            pts = [(x1, y1), (x2, y2)] if x1 == x2 else [(x1, y1), (x1, (y1 + y2) / 2), (x2, (y1 + y2) / 2), (x2, y2)]
        elif e.get("route", "hvh") == "vhv":
            down = b["y"] > a["y"]
            x1, x2 = a["cx"] + sp, b["cx"] + dp
            y1 = a["b"] if down else a["y"]
            y2 = b["y"] if down else b["b"]
            ym = (y1 + gy / 2 + e.get("ch", 0)) if down else (y1 - gy / 2 - e.get("ch", 0))
            pts = [(x1, y1), (x1, ym), (x2, ym), (x2, y2)]
        else:
            right = b["x"] > a["x"]
            y1, y2 = a["cy"] + sp, b["cy"] + dp
            x1 = a["r"] if right else a["x"]
            x2 = b["x"] if right else b["r"]
            xm = (x2 - GAP_X / 2) if right else (x2 + GAP_X / 2)
            xm += e.get("ch", 0)
            pts = [(x1, y1), (xm, y1), (xm, y2), (x2, y2)]
        d = " ".join(f"{'M' if i == 0 else 'L'}{x:.1f},{y:.1f}" for i, (x, y) in enumerate(pts))
        dash = " stroke-dasharray='5 3'" if e.get("dashed") else ""
        out.append(f"<path d='{d}' fill='none' stroke='{T.DARK_2}' stroke-width='1.3'{dash} "
                   f"marker-end='url(#{uid}a)'/>")
        if e.get("label"):
            segs = list(zip(pts, pts[1:]))
            (p, q) = max(segs, key=lambda s: abs(s[0][0] - s[1][0]) + abs(s[0][1] - s[1][1]))
            f = e.get("label_pos", 0.5)
            labels.append((p[0] + (q[0] - p[0]) * f, p[1] + (q[1] - p[1]) * f, e["label"], p[0] == q[0],
                           e.get("label_side", "right")))

    # nodes
    used = set()
    for n in nodes:
        st_ = n.get("state", "implemented")
        used.add(st_)
        fill, stroke, dash, tc, sc = STATES[st_]
        fill = f"url(#{uid}h)" if fill.startswith("url") else fill
        b = box[n["id"]]
        da = f" stroke-dasharray='{dash}'" if dash else ""
        out.append(f"<rect x='{b['x']}' y='{b['y']}' width='{W}' height='{H}' rx='3' fill='{fill}' "
                   f"stroke='{stroke}' stroke-width='1.4'{da}/>")
        ll, sl = wrapped[n["id"]]
        block = len(ll) * LABEL_LH + len(sl) * SUB_LH + (4 if sl else 0)
        y = b["cy"] - block / 2 + LABEL_LH - 4
        for line in ll:
            out.append(f"<text x='{b['cx']}' y='{y:.1f}' text-anchor='middle' font-size='{LABEL_PX}' "
                       f"font-weight='600' fill='{tc}'>{escape(line)}</text>")
            y += LABEL_LH
        y += 4 - (LABEL_LH - SUB_LH)
        for line in sl:
            out.append(f"<text x='{b['cx']}' y='{y:.1f}' text-anchor='middle' font-size='{SUB_PX}' "
                       f"fill='{sc}'>{escape(line)}</text>")
            y += SUB_LH

    # edge labels last (on top), with a white plate so they never collide with lines
    max_x = width
    for x, y, text, vertical, side in labels:
        w = len(text) * 6.3 + 10
        if vertical:
            tx, ty = (x + 6, y) if side == "right" else (x - 6 - w, y)
        else:
            tx, ty = (x - w / 2, y - 10)
        anchor_x = tx + 5
        max_x = max(max_x, tx + w + PAD / 2)
        out.append(f"<rect x='{tx:.1f}' y='{ty - 9:.1f}' width='{w:.1f}' height='17' fill='#FFFFFF' "
                   f"stroke='{T.BORDER}' rx='2'/>")
        out.append(f"<text x='{anchor_x:.1f}' y='{ty + 3.5:.1f}' font-size='11' fill='{T.TEXT_2}'>{escape(text)}</text>")
    out.append("</svg>")
    if max_x > width:                       # widen the canvas so edge labels are never clipped
        out[0] = out[0].replace(f"viewBox='0 0 {width:.0f} ", f"viewBox='0 0 {max_x:.0f} ", 1)
    return "".join(out), used


def render(nodes: Sequence[dict], edges: Sequence, title: str, groups: Sequence[dict] = (),
           tag: Optional[str] = None, note: str = "", node_w: int = 196) -> None:
    """Draw a diagram in a bordered container with title, status tag and an automatic legend."""
    markup, used = svg(nodes, edges, groups, node_w)
    tag_html = f"<span class='q-tag{' dashed' if tag and 'roposed' in tag else ''}'>{escape(tag)}</span>" if tag else ""
    order = ["implemented", "emphasis", "data", "proposed", "undefined", "excluded"]
    legend = "".join(_legend_swatch(s) for s in order if s in used)
    note_html = f"<span style='margin-left:auto'>{escape(note)}</span>" if note else ""
    st.markdown(f"<div class='q-diagram'><div class='q-diagram-head'><span class='q-diagram-title'>{escape(title)}"
                f"</span>{tag_html}</div>{markup}<div class='q-legend'>{legend}{note_html}</div></div>",
                unsafe_allow_html=True)
