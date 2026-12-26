"""Status indicators: a restrained colour is always paired with an icon and a text label (never colour alone)."""

from __future__ import annotations

from html import escape

from dashboard.components import theme as T

ICONS = {"Completed": "&#10003;", "Running": "&#9679;", "Failed": "&#10005;", "Interrupted": "&#9632;",
         "Unverified": "?", "Pending": "&#9675;", "done": "&#10003;", "in progress": "&#9679;",
         "planned": "&#9675;", "definition missing": "!", "Implemented": "&#10003;",
         "Planned (placeholder)": "&#9675;", "Not defined": "!", "Missing": "&#10005;", "Unreadable": "&#10005;"}
ORDER = ["Completed", "Running", "Unverified", "Interrupted", "Failed", "Pending"]


def color_of(label: str) -> str:
    return T.STATUS_COLORS.get(label) or T.STATE_COLORS.get(label) or T.NEUTRAL


def badge(label: str, color: str | None = None) -> str:
    c = color or color_of(label)
    icon = ICONS.get(label, "&#8226;")
    return (f"<span class='q-badge'><span class='q-badge-dot' style='color:{c}'>{icon}</span>"
            f"{escape(str(label))}</span>")


def status_strip(rows: list[tuple[str, str]]) -> str:
    """Grid of category tiles, each labelled with its name and status."""
    tiles = []
    for name, st_ in rows:
        c = color_of(st_)
        tiles.append(f"<div class='q-tile' style='border-left:3px solid {c}'>"
                     f"<div class='q-tile-name'>{escape(name)}</div>"
                     f"<div class='q-tile-status'><span style='color:{c}'>{ICONS.get(st_, '')}</span> "
                     f"{escape(st_)}</div></div>")
    return "<div class='q-strip'>" + "".join(tiles) + "</div>"


def progress(counts: dict[str, int], total: int) -> str:
    """Segmented progress bar by status with a text legend (counts, not colour, carry the meaning)."""
    if total <= 0:
        return ""
    segs, legend = [], []
    for s in ORDER:
        n = counts.get(s, 0)
        if not n:
            continue
        segs.append(f"<span style='width:{n / total * 100:.2f}%;background:{color_of(s)}' title='{s}: {n}'></span>")
        legend.append(f"<span><span style='color:{color_of(s)}'>{ICONS.get(s, '')}</span> {escape(s)} <b>{n}</b></span>")
    return f"<div class='q-progress'>{''.join(segs)}</div><div class='q-progress-legend'>{''.join(legend)}</div>"


def notice(text: str, kind: str = "info") -> str:
    colors = {"info": T.DARK, "warn": T.WARN, "planned": T.TEXT_3, "critical": T.BAD}
    c = colors.get(kind, T.DARK)
    return f"<div class='q-notice' style='border-left:3px solid {c}'>{text}</div>"
