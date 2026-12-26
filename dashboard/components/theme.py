"""Colour tokens shared by CSS, Plotly and status badges.

Categorical slots are the validated dark steps of the dataviz reference palette, checked with
validate_palette.js against the chart surface below (all checks pass for the first three slots).
Status colours are reserved for state and always shown with a text label.
"""

PAGE = "#0a0f1e"
SURFACE = "#111a2e"          # chart / card surface (validator surface)
SURFACE_2 = "#16213a"
BORDER = "rgba(255,255,255,0.08)"
GRID = "#223052"
AXIS = "#3a4a6b"
TEXT = "#e6e9f2"
TEXT_2 = "#9aa4bf"
TEXT_3 = "#6b7694"
ACCENT = "#5b8cff"
ACCENT_2 = "#9887ef"         # violet accent (UI chrome only)

SERIES = ["#338ced", "#e76624", "#00a888"]   # blue, orange, aqua (validated, dark)
MUTED_MARK = "#3a4a6b"

SEQ_BLUE = ["#0e3d7e", "#1757ac", "#2370cd", "#338ced", "#6aabf1", "#9dc8f7", "#cce3fd"]

STATUS_COLORS = {
    "Completed": "#0aac23",
    "Running": "#338ced",
    "Unverified": "#fbb315",
    "Interrupted": "#f18a59",
    "Failed": "#dc3c3d",
    "Pending": "#5a6480",
}
STATE_COLORS = {
    "done": "#0aac23",
    "in progress": "#338ced",
    "planned": "#5a6480",
    "definition missing": "#f18a59",
    "Implemented": "#0aac23",
    "Planned (placeholder)": "#5a6480",
    "Not defined": "#f18a59",
    "Missing": "#dc3c3d",
    "Unreadable": "#dc3c3d",
}
