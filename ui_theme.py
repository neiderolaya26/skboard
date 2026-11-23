"""Light and dark palettes for skboard, and the logic that follows Streamlit's active theme.

Three layers stay in sync:
- `.streamlit/config.toml` ([theme.light] / [theme.dark]) styles Streamlit's own widgets.
- `theme.css` uses CSS `light-dark()`, which resolves from the `color-scheme` Streamlit sets on the app
  root, so the skin flips the instant the theme changes (no rerun needed).
- Plotly figures are coloured in Python with `palette()`. Streamlit does not rerun the script when the
  theme changes, so a tiny watcher component reports the change and triggers that rerun.
"""

from __future__ import annotations

import streamlit as st

# Same hues in both modes; the dark steps are tuned for a dark surface (validated categorical palette).
PALETTES: dict[str, dict] = {
    "light": {
        "name": "claro",
        "bg": "#fbfbfa", "rail": "#f3f3f0", "surface": "#ffffff", "border": "#e4e3de",
        "text": "#1b1b19", "muted": "#5e5d58", "accent": "#1f66c1", "accent_ink": "#1f66c1",
        "series": ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"],
        "chart_ink": "#45443f", "chart_grid": "#ecebe7", "chart_axis": "#c9c8c2", "reference": "#8a8984",
        "hover_bg": "#ffffff", "hover_border": "#d2d1cb",
        "good": "#0ca30c", "warning": "#fab219", "critical": "#d03b3b",
        # Sequential blue for the confusion matrix: every step keeps >= 4.5:1 with heat_ink.
        "heat": ["#e6f0fd", "#6ba4ea"], "heat_ink": "#06203f",
        "status_ink": {"Ok": "#0a7a0a", "Vigilar": "#a35a00", "Sobreajuste": "#c0392b", "Mejor": "#1f66c1"},
    },
    "dark": {
        "name": "oscuro",
        "bg": "#121211", "rail": "#191918", "surface": "#1a1a19", "border": "#2e2e2b",
        "text": "#ecece8", "muted": "#a5a49d", "accent": "#2f74d6", "accent_ink": "#7ab0f5",
        "series": ["#3987e5", "#d95926", "#199e70", "#c98500", "#d55181", "#0ca30c"],
        "chart_ink": "#c9c8c2", "chart_grid": "#2b2b28", "chart_axis": "#4a4944", "reference": "#8f8e88",
        "hover_bg": "#262624", "hover_border": "#45443f",
        "good": "#0ca30c", "warning": "#fab219", "critical": "#d03b3b",
        "heat": ["#16263b", "#2a6cc9"], "heat_ink": "#f2f6fc",
        "status_ink": {"Ok": "#4cc24c", "Vigilar": "#f0b03a", "Sobreajuste": "#f2837a", "Mejor": "#7ab0f5"},
    },
}

# Reads the scheme Streamlit applied to the app root, mirrors it on <html> (so popovers rendered outside
# the app root resolve light-dark() the same way) and reports a change so the charts are redrawn.
_WATCH_JS = """
export default function (component) {
  const { data, setStateValue } = component;
  const app = document.querySelector('[data-testid="stApp"]');
  if (!app) return;
  const root = document.documentElement;
  if (window.__skScheme === undefined) window.__skScheme = data && data.assumed;
  const sync = () => {
    const now = getComputedStyle(app).colorScheme.includes('dark') ? 'dark' : 'light';
    root.style.colorScheme = now;
    root.dataset.skTheme = now;
    if (now !== window.__skScheme) {
      window.__skScheme = now;
      setStateValue('scheme', now);
    }
  };
  sync();
  const later = () => requestAnimationFrame(sync);
  const observer = new MutationObserver(later);
  observer.observe(app, { attributes: true, attributeFilter: ['class', 'style'] });
  const media = window.matchMedia('(prefers-color-scheme: dark)');
  media.addEventListener('change', later);
  return () => {
    observer.disconnect();
    media.removeEventListener('change', later);
  };
}
"""

try:
    _watch = st.components.v2.component("skboard_theme_watch", js=_WATCH_JS)
except Exception:  # the watcher is an enhancement; without it the theme is read from st.context
    _watch = None


def _context_scheme() -> str | None:
    try:
        kind = st.context.theme.type
    except Exception:
        return None
    return kind if kind in PALETTES else None


def active_scheme() -> str:
    """'light' or 'dark' for this run. Call once per run, inside the sidebar (mounts the hidden watcher)."""
    scheme = _context_scheme() or "light"
    if _watch is not None:
        try:
            with st.container(key="sk_theme_watch"):
                seen = getattr(_watch(key="sk_theme_watch_c", data={"assumed": scheme},
                                      on_scheme_change=lambda: None), "scheme", None)
        except Exception:
            seen = None
        if seen in PALETTES:
            scheme = seen
    return scheme


def palette(scheme: str) -> dict:
    return PALETTES[scheme]


def rgba(hex_color: str, alpha: float) -> str:
    h_ = hex_color.lstrip("#")
    r, g, b = (int(h_[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"
