"""Convert captured ANSI terminal output into HTML for the demo recording.

The demo video replays output that was really produced by the tool inside a
Linux container, rather than mock-ups typed into a slide. That means the
recording pipeline has to understand what `rich` actually emits: SGR sequences
with truecolor (38;2;r;g;b), 256-colour (38;5;n), and the intensity/italic
attributes it uses for dim captions and table rules.

Anything it does not recognise is dropped rather than printed, because a stray
escape sequence rendered as literal text in a demo video looks like a bug in
the tool being demonstrated.
"""

from __future__ import annotations

import html
import re

CSI = re.compile(r"\x1b\[([0-9;]*)m")
# Everything that is *not* an SGR sequence: cursor moves, erases, OSC titles,
# carriage returns. The final byte must not be `m`, or this strips the colour
# codes before the parser above ever sees them - which it did, silently
# producing a correct-looking but entirely monochrome transcript.
OTHER_ESCAPES = re.compile(r"\x1b\[[0-9;?]*[^0-9;?m]|\x1b\][^\x07]*\x07|\r")

# xterm's first 16 colours, tuned slightly for contrast on the dark panel used
# in the recording.
BASE16 = [
    "#2b3440", "#f2686c", "#35d29a", "#f2b544", "#59a5f5", "#a98bf5", "#4fd6d2", "#c9d3dc",
    "#5b6b7c", "#ff8a8e", "#5fe3b4", "#ffcd6b", "#84bdff", "#c3aaff", "#79eae6", "#ffffff",
]


def _xterm256(index: int) -> str:
    if index < 16:
        return BASE16[index]
    if index < 232:
        index -= 16
        r, g, b = index // 36, (index % 36) // 6, index % 6
        scale = [0, 95, 135, 175, 215, 255]
        return f"#{scale[r]:02x}{scale[g]:02x}{scale[b]:02x}"
    level = 8 + (index - 232) * 10
    return f"#{level:02x}{level:02x}{level:02x}"


class _State:
    __slots__ = ("fg", "bg", "bold", "dim", "italic", "underline")

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.fg = self.bg = None
        self.bold = self.dim = self.italic = self.underline = False

    def style(self) -> str:
        parts = []
        if self.fg:
            parts.append(f"color:{self.fg}")
        if self.bg:
            parts.append(f"background:{self.bg}")
        if self.bold:
            parts.append("font-weight:700")
        if self.dim:
            parts.append("opacity:.62")
        if self.italic:
            parts.append("font-style:italic")
        if self.underline:
            parts.append("text-decoration:underline")
        return ";".join(parts)


def _apply(state: _State, codes: list[int]) -> None:
    index = 0
    while index < len(codes):
        code = codes[index]
        if code == 0:
            state.reset()
        elif code == 1:
            state.bold = True
        elif code == 2:
            state.dim = True
        elif code == 3:
            state.italic = True
        elif code == 4:
            state.underline = True
        elif code == 22:
            state.bold = state.dim = False
        elif code == 23:
            state.italic = False
        elif code == 24:
            state.underline = False
        elif 30 <= code <= 37:
            state.fg = BASE16[code - 30]
        elif 90 <= code <= 97:
            state.fg = BASE16[code - 90 + 8]
        elif 40 <= code <= 47:
            state.bg = BASE16[code - 40]
        elif code == 39:
            state.fg = None
        elif code == 49:
            state.bg = None
        elif code in (38, 48):
            target = "fg" if code == 38 else "bg"
            if index + 1 < len(codes) and codes[index + 1] == 5:
                setattr(state, target, _xterm256(codes[index + 2]))
                index += 2
            elif index + 1 < len(codes) and codes[index + 1] == 2:
                r, g, b = codes[index + 2], codes[index + 3], codes[index + 4]
                setattr(state, target, f"#{r:02x}{g:02x}{b:02x}")
                index += 4
        index += 1


def ansi_to_html(text: str) -> list[str]:
    """Render ANSI text to one HTML string per line."""
    text = OTHER_ESCAPES.sub("", text)
    state = _State()
    lines: list[str] = []

    for raw_line in text.split("\n"):
        out: list[str] = []
        position = 0
        # Style carries across lines, which is how rich paints multi-line panels.
        open_span = False

        def close() -> None:
            nonlocal open_span
            if open_span:
                out.append("</span>")
                open_span = False

        def emit(chunk: str) -> None:
            nonlocal open_span
            if not chunk:
                return
            style = state.style()
            if style:
                out.append(f'<span style="{style}">{html.escape(chunk)}</span>')
            else:
                out.append(html.escape(chunk))

        for match in CSI.finditer(raw_line):
            emit(raw_line[position:match.start()])
            body = match.group(1)
            codes = [int(p) if p else 0 for p in body.split(";")] if body else [0]
            _apply(state, codes)
            position = match.end()
        emit(raw_line[position:])
        close()
        lines.append("".join(out))

    while lines and not lines[-1].strip():
        lines.pop()
    return lines


def load(path: str) -> list[str]:
    with open(path, "r", encoding="utf-8", errors="replace") as handle:
        return ansi_to_html(handle.read())
