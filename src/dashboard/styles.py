"""Dark intelligence-console styling shared across Streamlit pages."""

import streamlit as st

from src.dashboard.config import COLORS


GLOBAL_CSS = f"""
<style>
:root {{
  --cy-bg: {COLORS["background"]};
  --cy-surface: {COLORS["surface"]};
  --cy-raised: {COLORS["surface_raised"]};
  --cy-border: {COLORS["border"]};
  --cy-text: {COLORS["text"]};
  --cy-muted: {COLORS["muted"]};
  --cy-blue: {COLORS["blue"]};
  --cy-cyan: {COLORS["cyan"]};
  --cy-focus: {COLORS["focus"]};
  --cy-radius-card: 0.8rem;
  --cy-radius-control: 0.55rem;
  color-scheme: dark;
}}

.stApp {{
  background:
    radial-gradient(ellipse at 75% -20%, rgba(45, 114, 178, 0.13), transparent 44%),
    var(--cy-bg);
  color: var(--cy-text);
  font-family: 'Segoe UI', 'Arial', sans-serif;
}}

[data-testid="stHeader"] {{
  background: rgba(8, 15, 28, 0.82);
  border-bottom: 1px solid rgba(30, 48, 70, 0.55);
}}

[data-testid="stSidebar"] {{
  background: #091321;
  border-right: 1px solid var(--cy-border);
}}

[data-testid="stSidebar"] > div:first-child {{
  padding-top: 1.1rem;
}}

.block-container {{
  box-sizing: border-box;
  max-width: 1480px;
  padding-top: 2rem;
  padding-bottom: 3rem;
}}

[data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {{
  min-width: 0;
}}

h1, h2, h3, p, label {{
  font-family: 'Segoe UI', 'Arial', sans-serif;
}}

.cy-brand {{
  padding: 0.8rem 0.85rem 1.15rem;
  margin-bottom: 1.2rem;
  border-bottom: 1px solid var(--cy-border);
}}

.cy-brand-mark {{
  color: var(--cy-cyan);
  font-size: 0.68rem;
  font-weight: 800;
  letter-spacing: 0.2em;
}}

.cy-brand-title {{
  color: var(--cy-text);
  font-size: 1.13rem;
  font-weight: 800;
  letter-spacing: 0.04em;
  margin-top: 0.4rem;
}}

.cy-brand-subtitle {{
  color: var(--cy-muted);
  font-size: 0.69rem;
  line-height: 1.45;
  margin-top: 0.3rem;
}}

[data-testid="stSidebar"] [data-testid="stRadio"] label {{
  border: 1px solid transparent;
  border-radius: 0.55rem;
  color: #a9bacd;
  min-height: 2.45rem;
  padding: 0.45rem 0.65rem;
  transition: background-color 140ms ease, border-color 140ms ease, color 140ms ease;
}}

[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {{
  background: rgba(75, 159, 255, 0.08);
  border-color: rgba(75, 159, 255, 0.24);
  color: var(--cy-text);
}}

[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) {{
  background: rgba(75, 159, 255, 0.13);
  border-color: rgba(75, 159, 255, 0.42);
  color: #eaf5ff;
}}

[data-testid="stSidebar"] [data-testid="stRadio"] [data-testid="stMarkdownContainer"] p {{
  font-size: 0.83rem;
  font-weight: 600;
}}

@media (min-width: 761px) and (max-width: 1024px) {{
  [data-testid="stSidebar"] {{
    width: 16rem !important;
    min-width: 16rem !important;
    max-width: 16rem !important;
  }}
}}

@media (min-width: 761px) and (max-width: 900px) {{
  [data-testid="stHorizontalBlock"] {{
    flex-wrap: wrap !important;
  }}
  [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {{
    flex: 0 0 calc(50% - 1rem) !important;
    width: calc(50% - 1rem) !important;
    max-width: calc(50% - 1rem) !important;
  }}
}}

.cy-eyebrow {{
  color: var(--cy-cyan);
  font-size: 0.69rem;
  font-weight: 800;
  letter-spacing: 0.17em;
  text-transform: uppercase;
}}

.cy-hero {{
  background: linear-gradient(110deg, rgba(17, 31, 49, 0.96), rgba(11, 24, 39, 0.88));
  border: 1px solid var(--cy-border);
  border-radius: calc(var(--cy-radius-card) + 0.2rem);
  margin: 0.7rem 0 1.35rem;
  overflow: hidden;
  padding: 1.6rem 1.8rem;
  position: relative;
}}

.cy-hero:after {{
  background: linear-gradient(180deg, transparent, rgba(56, 217, 210, 0.8), transparent);
  content: '';
  height: 75%;
  opacity: 0.62;
  position: absolute;
  right: 0;
  top: 12%;
  width: 2px;
}}

.cy-hero h1 {{
  color: var(--cy-text);
  font-size: clamp(1.7rem, 3.2vw, 2.45rem);
  font-weight: 800;
  letter-spacing: -0.035em;
  line-height: 1.12;
  margin: 0.55rem 0 0.45rem;
}}

.cy-hero p {{
  color: #a9bbce;
  font-size: 0.95rem;
  margin: 0;
  max-width: 850px;
}}

.cy-metric {{
  background: linear-gradient(145deg, rgba(17, 31, 49, 0.96), rgba(12, 23, 37, 0.98));
  border: 1px solid var(--cy-border);
  border-radius: var(--cy-radius-card);
  min-height: 122px;
  padding: 1rem 1.1rem;
  transition: transform 150ms ease, border-color 150ms ease, box-shadow 150ms ease;
}}

.cy-metric:hover {{
  border-color: rgba(75, 159, 255, 0.58);
  box-shadow: 0 10px 24px rgba(0, 0, 0, 0.18);
  transform: translateY(-2px);
}}

.cy-metric-label {{
  color: var(--cy-muted);
  font-size: 0.72rem;
  font-weight: 700;
  letter-spacing: 0.08em;
  text-transform: uppercase;
}}

.cy-metric-value {{
  color: var(--cy-text);
  font-family: 'Cascadia Code', 'Consolas', monospace;
  font-size: clamp(1.35rem, 2.4vw, 1.9rem);
  font-weight: 500;
  letter-spacing: -0.035em;
  line-height: 1.35;
  margin-top: 0.48rem;
  overflow-wrap: anywhere;
}}

.cy-metric-context {{
  color: #8095ad;
  font-size: 0.72rem;
  line-height: 1.45;
  margin-top: 0.32rem;
}}

.cy-section {{
  margin: 1.8rem 0 0.8rem;
}}

.cy-section h2 {{
  color: var(--cy-text);
  font-size: 1.14rem;
  font-weight: 750;
  letter-spacing: -0.02em;
  margin: 0.22rem 0 0.2rem;
}}

.cy-section p {{
  color: var(--cy-muted);
  font-size: 0.81rem;
  margin: 0;
}}

.cy-source-note {{
  border-left: 2px solid var(--cy-cyan);
  color: #8fa4ba;
  font-size: 0.73rem;
  line-height: 1.55;
  margin: 0.4rem 0 0.8rem;
  padding: 0.15rem 0 0.15rem 0.65rem;
}}

.cy-source-note a {{
  color: #75b7ff;
  text-decoration: none;
}}

.cy-source-note a:hover {{
  text-decoration: underline;
}}

.cy-source-card {{
  background: rgba(13, 23, 38, 0.78);
  border: 1px solid var(--cy-border);
  border-radius: 0.75rem;
  height: 100%;
  padding: 1rem;
}}

.cy-source-card h3 {{
  color: var(--cy-text);
  font-size: 0.88rem;
  margin: 0 0 0.45rem;
}}

.cy-source-card p {{
  color: var(--cy-muted);
  font-size: 0.76rem;
  line-height: 1.55;
  margin: 0;
}}

.cy-sidebar-foot {{
  border-top: 1px solid var(--cy-border);
  color: #778ba2;
  font-size: 0.68rem;
  line-height: 1.55;
  margin-top: 1.5rem;
  padding: 0.9rem 0.85rem;
}}

.stAlert {{
  border-radius: 0.7rem;
}}

[data-testid="stTextInput"] input,
[data-testid="stTextArea"] textarea,
[data-testid="stNumberInput"] input,
[data-testid="stDateInput"] input {{
  border-radius: var(--cy-radius-control);
}}

a:focus-visible,
button:focus-visible,
input:focus-visible,
textarea:focus-visible,
[role="radio"]:focus-visible,
[role="tab"]:focus-visible,
[data-baseweb="select"]:focus-within {{
  outline: 3px solid var(--cy-focus) !important;
  outline-offset: 2px !important;
}}

@media (max-width: 760px) {{
  .block-container {{
    padding-left: 1rem;
    padding-right: 1rem;
    padding-top: 1.2rem;
  }}
  .cy-hero {{
    padding: 1.25rem 1.1rem;
  }}
  .cy-metric {{
    min-height: 108px;
  }}
  [data-testid="stHorizontalBlock"] {{
    flex-wrap: wrap !important;
  }}
  [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {{
    flex: 0 0 100% !important;
    width: 100% !important;
    max-width: 100% !important;
  }}
}}

@media (max-width: 420px) {{
  .block-container {{
    padding-left: 0.75rem;
    padding-right: 0.75rem;
  }}
  .cy-hero {{
    padding: 1rem 0.9rem;
  }}
  .cy-hero h1 {{
    font-size: clamp(1.55rem, 7vw, 1.8rem);
  }}
  .cy-metric {{
    min-height: 0;
    padding: 0.85rem 0.9rem;
  }}
  .cy-section {{
    margin-top: 1.4rem;
  }}
}}

@media (prefers-reduced-motion: reduce) {{
  *,
  *::before,
  *::after {{
    scroll-behavior: auto !important;
    transition-duration: 0.01ms !important;
    animation-duration: 0.01ms !important;
    animation-iteration-count: 1 !important;
  }}
}}
</style>
"""


def inject_global_styles() -> None:
    """Apply the shared dark intelligence-console theme."""
    st.markdown(GLOBAL_CSS, unsafe_allow_html=True)
