"""Status badges: colour always paired with a text label (never colour alone)."""

from __future__ import annotations

from html import escape

from dashboard.components import theme as T

ICONS = {"Completed": "&#10003;", "Running": "&#9654;", "Failed": "&#10005;", "Interrupted": "&#8856;",
         "Unverified": "?", "Pending": "&#9675;", "done": "&#10003;", "in progress": "&#9654;",
         "planned": "&#9675;", "definition missing": "!", "Implemented": "&#10003;",
         "Planned (placeholder)": "&#9675;", "Not defined": "!", "Missing": "&#10005;"}


def badge(label: str, color: str | None = None) -> str:
    c = color or T.STATUS_COLORS.get(label) or T.STATE_COLORS.get(label) or T.TEXT_3
    icon = ICONS.get(label, "&#8226;")
    return (f"<span class='q-badge' style='border-color:{c}55;color:{T.TEXT}'>"
            f"<span class='q-badge-dot' style='color:{c}'>{icon}</span>{escape(str(label))}</span>")


def status_strip(rows: list[tuple[str, str]]) -> str:
    """Grid of category tiles, each labelled with its name and status."""
    tiles = []
    for name, status in rows:
        c = T.STATUS_COLORS.get(status, T.TEXT_3)
        tiles.append(f"<div class='q-tile' style='border-top:3px solid {c}'>"
                     f"<div class='q-tile-name'>{escape(name)}</div>"
                     f"<div class='q-tile-status' style='color:{T.TEXT_2}'>"
                     f"<span style='color:{c}'>{ICONS.get(status, '')}</span> {escape(status)}</div></div>")
    return "<div class='q-strip'>" + "".join(tiles) + "</div>"


def notice(text: str, kind: str = "info") -> str:
    colors = {"info": T.ACCENT, "warn": "#fbb315", "planned": T.ACCENT_2, "critical": "#dc3c3d"}
    c = colors.get(kind, T.ACCENT)
    return f"<div class='q-notice' style='border-left:3px solid {c}'>{text}</div>"
