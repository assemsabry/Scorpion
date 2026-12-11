"""Startup banner for Scorpion."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from rich.console import Console

# Each glyph uses a seven-row, six-column grid. The extra height gives the
# wordmark cleaner letterforms while keeping the complete logo within 80 columns.
_FONT: dict[str, tuple[str, ...]] = {
    "S": (
        " █████",
        "█     ",
        "█     ",
        " ████ ",
        "     █",
        "     █",
        "█████ ",
    ),
    "C": (
        " █████",
        "█     ",
        "█     ",
        "█     ",
        "█     ",
        "█     ",
        " █████",
    ),
    "P": (
        "█████ ",
        "█    █",
        "█    █",
        "█████ ",
        "█     ",
        "█     ",
        "█     ",
    ),
    "I": (
        "██████",
        "  ██  ",
        "  ██  ",
        "  ██  ",
        "  ██  ",
        "  ██  ",
        "██████",
    ),
    "N": (
        "█    █",
        "██   █",
        "█ █  █",
        "█  █ █",
        "█   ██",
        "█    █",
        "█    █",
    ),
    "E": (
        "██████",
        "█     ",
        "█     ",
        "█████ ",
        "█     ",
        "█     ",
        "██████",
    ),
    "U": (
        "█    █",
        "█    █",
        "█    █",
        "█    █",
        "█    █",
        "█    █",
        " ████ ",
    ),
    "R": (
        "█████ ",
        "█    █",
        "█    █",
        "█████ ",
        "█  █  ",
        "█   █ ",
        "█    █",
    ),
    "O": (
        " ████ ",
        "█    █",
        "█    █",
        "█    █",
        "█    █",
        "█    █",
        " ████ ",
    ),
    "T": (
        "██████",
        "  ██  ",
        "  ██  ",
        "  ██  ",
        "  ██  ",
        "  ██  ",
        "  ██  ",
    ),
    "W": (
        "█    █",
        "█    █",
        "█    █",
        "█ ██ █",
        "█ ██ █",
        "██  ██",
        "█    █",
    ),
    "A": (
        " ████ ",
        "█    █",
        "█    █",
        "██████",
        "█    █",
        "█    █",
        "█    █",
    ),
    "K": (
        "█    █",
        "█   █ ",
        "█  █  ",
        "███   ",
        "█  █  ",
        "█   █ ",
        "█    █",
    ),
    " ": (
        "      ",
        "      ",
        "      ",
        "      ",
        "      ",
        "      ",
        "      ",
    ),
}

_BANNER_TEXT = "SCORPION"
_DEFAULT_COLOR = "#D96B2D"

# Compact monochrome half-block mask sampled from the official icon in
# docs/assets/scorpion-tail.png. It stays narrow enough to sit beside the name
# in a standard 80-column terminal.
_TAIL_ICON = (
    "                    ",
    "      ▄███████▄     ",
    "    ▄████▀█████     ",
    "    ███▀    ▀▀██    ",
    "   ████       █     ",
    "   ████▄            ",
    "   ███████▄         ",
    "    ▀███████▄▄      ",
    "      ▀▀▀▀▀▀        ",
    "                    ",
)
_TAIL_ICON_ASCII = (
    "                    ",
    "      #########     ",
    "    ###### #####     ",
    "    ######    ###    ",
    "   ######       #    ",
    "   #####             ",
    "   ########          ",
    "    ##########       ",
    "      ######         ",
    "                    ",
)


def render_banner_text(text: str = _BANNER_TEXT) -> list[str]:
    """Return the seven-row wordmark as a list of terminal lines."""
    glyph_rows: list[list[str]] = [[] for _ in range(7)]
    for index, character in enumerate(text.upper()):
        glyph = _FONT[character]
        for row in range(7):
            glyph_rows[row].append(glyph[row])
            if index < len(text) - 1:
                glyph_rows[row].append(" ")
    return ["".join(rows).rstrip() for rows in glyph_rows]


def banner_color() -> str:
    """Resolve the banner color, defaulting to a non-blue terminal color."""
    return os.environ.get("SCORPION_BANNER_COLOR", _DEFAULT_COLOR)


def print_banner(console: "Console | None" = None) -> None:
    """Print the official tail silhouette beside the Scorpion wordmark."""
    from rich.console import Console
    from rich.text import Text

    console = console or Console()
    color = banner_color()
    wordmark = render_banner_text()
    icon = _TAIL_ICON
    encoding = getattr(getattr(console, "file", None), "encoding", None)
    if encoding:
        try:
            "".join(icon + tuple(wordmark)).encode(encoding)
        except (LookupError, UnicodeEncodeError):
            icon = _TAIL_ICON_ASCII
            wordmark = [line.replace("█", "#") for line in wordmark]
    wordmark_top = (len(icon) - len(wordmark)) // 2
    icon_width = max(map(len, icon))
    for row, icon_line in enumerate(icon):
        text_row = row - wordmark_top
        word_line = wordmark[text_row] if 0 <= text_row < len(wordmark) else ""
        line = f"{icon_line.ljust(icon_width)}   {word_line}".rstrip()
        console.print(Text(line, style=f"bold {color}"))
