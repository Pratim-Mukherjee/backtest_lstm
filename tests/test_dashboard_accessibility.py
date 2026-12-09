import re
from pathlib import Path


ROOT = Path(__file__).parents[1]


def _luminance(color):
    channels = [int(color[index:index + 2], 16) / 255 for index in (1, 3, 5)]
    linear = [
        value / 12.92 if value <= 0.04045 else ((value + 0.055) / 1.055) ** 2.4
        for value in channels
    ]
    return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]


def _contrast(foreground, background):
    high, low = sorted((_luminance(foreground), _luminance(background)), reverse=True)
    return (high + 0.05) / (low + 0.05)


def test_small_text_palette_meets_wcag_aa_contrast():
    css = (ROOT / "static" / "theme.css").read_text(encoding="utf-8")
    variables = dict(re.findall(r"(--[\w-]+):\s*(#[0-9a-fA-F]{6})", css))

    assert _contrast(variables["--muted"], variables["--background"]) >= 4.5
    assert _contrast(variables["--muted"], variables["--surface"]) >= 4.5
    assert _contrast(variables["--accent"], variables["--surface"]) >= 4.5
    assert _contrast(variables["--warning"], variables["--warning-soft"]) >= 4.5
