"""Design tokens shared by CSS, Plotly, SVG diagrams and status badges (monochrome research theme).

Identity is strictly black / white / gray. Colour appears only where it carries meaning:
restrained semantic status colours (always paired with an icon and a text label).
Keep in sync with styles/custom.css (:root variables).
"""

PAGE = "#F5F5F5"            # app background
SURFACE = "#FFFFFF"         # cards, charts, diagrams
SURFACE_2 = "#FAFAFA"       # subtle fill (table headers, data nodes)
FILL = "#F0F0F0"            # restrained gray fill
BORDER = "#E5E5E5"
BORDER_STRONG = "#CFCFCF"
GRID = "#EAEAEA"
AXIS = "#BDBDBD"
TEXT = "#111111"
TEXT_2 = "#666666"
TEXT_3 = "#8C8C8C"
DARK = "#111111"            # dark panels
DARK_2 = "#252525"
ACCENT = "#111111"          # the "accent" of a monochrome UI is black

FONT = 'Inter, "IBM Plex Sans", "Segoe UI", system-ui, -apple-system, sans-serif'
MONO = '"IBM Plex Mono", "JetBrains Mono", Consolas, monospace'

# Data series: black first, then grays that stay distinguishable (lightness steps), max 3 per chart.
SERIES = ["#111111", "#8C8C8C", "#C7C7C7"]
MUTED_MARK = "#D4D4D4"      # non-highlighted marks when a highlight is active

# Sequential (magnitude): single neutral ramp, light -> dark.
SEQ_GRAY = ["#F4F4F4", "#DCDCDC", "#BFBFBF", "#9C9C9C", "#777777", "#4F4F4F", "#262626"]

# Restrained semantic colours.
GOOD = "#2F7D4F"
WARN = "#B07D1A"
BAD = "#B23A3A"
NEUTRAL = "#8C8C8C"

STATUS_COLORS = {
    "Completed": GOOD,
    "Running": DARK,
    "Unverified": WARN,
    "Interrupted": WARN,
    "Failed": BAD,
    "Pending": "#B5B5B5",
}
STATE_COLORS = {
    "done": GOOD,
    "in progress": DARK,
    "planned": "#B5B5B5",
    "definition missing": WARN,
    "Implemented": GOOD,
    "Planned (placeholder)": "#B5B5B5",
    "Not defined": WARN,
    "Missing": BAD,
    "Unreadable": BAD,
}
