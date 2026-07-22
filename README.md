# Legoding: Web Component Generator

A small Streamlit app that uses Google Gemini (`google-generativeai`) to generate and refine HTML/CSS/JavaScript snippets for web components, with a live preview and export helpers.

Demo: [Legoding](https://legoding-kgp7sktgn45urr92ndp3mf.streamlit.app/)

## Features

- Generate HTML/CSS/JS from a prompt (Gemini)
- Refine an existing snippet with additional instructions
- Live preview (optionally runs JS)
- Save/load prompt presets locally
- Export to:
  - Single HTML file
  - React component
  - Vue SFC
  - Svelte component

## Requirements

- Python 3.10+ (recommended: 3.11+)
- A Google Gemini API key

## Install

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
# source .venv/bin/activate

pip install -U pip
pip install streamlit google-generativeai
```

## Run

```bash
streamlit run app.py
```

Then open the URL Streamlit prints in your terminal and paste your Gemini API key in the sidebar.

## Data storage (local)

The app stores its local state in `./.codex_data/`:

- `config.json` (optionally stores your API key if you enable “remember”)
- `presets.json` (saved presets)

If you plan to commit this repo, keep `/.codex_data/` out of version control (see `.gitignore`).

## Notes

- If you enable “Run JavaScript in preview”, the generated JS executes inside the embedded preview.
- Exports other than “Single HTML file” are produced by Gemini; verify and adjust output before using in production.

