from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone

import google.generativeai as genai
import streamlit as st
import streamlit.components.v1 as components
from streamlit_local_storage import LocalStorage


FENCE_RE = re.compile(
    r"(?P<fence>`{3,}|~{3,})\s*(?P<lang>[a-zA-Z0-9_-]+)?\s*\n(?P<code>.*?)(?:\n)?(?P=fence)",
    re.DOTALL,
)

LS_PREFIX = "legoding:"
LS_CONFIG_KEY = f"{LS_PREFIX}config"
LS_PRESETS_KEY = f"{LS_PREFIX}presets"


@dataclass
class Snippet:
    prompt: str
    html: str
    css: str
    js: str
    raw: str = ""


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _ls() -> LocalStorage:
    return LocalStorage()


def _safe_json_load(value, default):
    if value in (None, "", "null"):
        return default
    if isinstance(value, (dict, list)):
        return value
    try:
        return json.loads(value)
    except Exception:
        return default


def _storage_get_json(key: str, default):
    local_storage = _ls()
    value = local_storage.getItem(key)
    return _safe_json_load(value, default)


def _storage_set_json(key: str, value) -> None:
    local_storage = _ls()
    local_storage.setItem(key, json.dumps(value, ensure_ascii=False))


def _storage_remove(key: str) -> None:
    local_storage = _ls()
    try:
        local_storage.deleteItem(key)
    except Exception:
        local_storage.setItem(key, "")


def _load_config() -> dict:
    data = _storage_get_json(LS_CONFIG_KEY, {})
    return data if isinstance(data, dict) else {}


def _save_config(*, api_key: str, remember_api_key: bool, model_name: str) -> None:
    data: dict[str, object] = {
        "remember_api_key": bool(remember_api_key),
        "model_name": model_name,
        "updated_at": _now_iso(),
    }
    if remember_api_key and api_key:
        data["api_key"] = api_key
    _storage_set_json(LS_CONFIG_KEY, data)


def _clear_saved_api_key() -> None:
    cfg = _load_config()
    cfg.pop("api_key", None)
    cfg["remember_api_key"] = False
    cfg["updated_at"] = _now_iso()
    _storage_set_json(LS_CONFIG_KEY, cfg)


def _load_presets() -> list[dict]:
    data = _storage_get_json(LS_PRESETS_KEY, {"presets": []})
    presets = data.get("presets", []) if isinstance(data, dict) else []
    return presets if isinstance(presets, list) else []


def _save_presets(presets: list[dict]) -> None:
    _storage_set_json(LS_PRESETS_KEY, {"presets": presets, "updated_at": _now_iso()})


@st.cache_data(ttl=3600, show_spinner=False)
def _list_models(api_key: str) -> list[str]:
    genai.configure(api_key=api_key)
    models = [
        m.name
        for m in genai.list_models()
        if "generateContent" in (m.supported_generation_methods or [])
    ]
    return models


def _extract_fenced_blocks(text: str) -> dict[str, list[str]]:
    blocks: dict[str, list[str]] = {}
    for match in FENCE_RE.finditer(text or ""):
        lang = (match.group("lang") or "").strip().lower()
        code = (match.group("code") or "").strip()
        blocks.setdefault(lang, []).append(code)
    return blocks


def _first_block(blocks: dict[str, list[str]], *langs: str) -> str | None:
    for lang in langs:
        items = blocks.get(lang, [])
        if items:
            return items[0]
    return None


def _maybe_unescape_newlines(code: str) -> str:
    if "\n" not in code and "\\n" in code:
        return code.replace("\\n", "\n").replace("\\t", "\t")
    return code


def _gemini_generate_snippet(*, api_key: str, model_name: str, prompt: str) -> Snippet:
    genai.configure(api_key=api_key)
    model = genai.GenerativeModel(model_name)
    response = model.generate_content(
        f"""Generate HTML/CSS/JavaScript for:
{prompt!r}

Return ONLY these fenced blocks (no extra text):

```html
[html only]
```

```css
[css only, can be empty]
```

```javascript
[js only, can be empty]
```"""
    )
    raw = response.text or ""
    blocks = _extract_fenced_blocks(raw)

    html_code = _first_block(blocks, "html") or ""
    css_code = _first_block(blocks, "css") or ""
    js_code = _first_block(blocks, "javascript", "js") or ""

    html_code = _maybe_unescape_newlines(html_code).strip()
    css_code = _maybe_unescape_newlines(css_code).strip()
    js_code = _maybe_unescape_newlines(js_code).strip()

    return Snippet(prompt=prompt, html=html_code, css=css_code, js=js_code, raw=raw)


def _gemini_refine_snippet(
    *,
    api_key: str,
    model_name: str,
    original_prompt: str,
    instructions: str,
    html_code: str,
    css_code: str,
    js_code: str,
) -> Snippet:
    genai.configure(api_key=api_key)
    model = genai.GenerativeModel(model_name)

    response = model.generate_content(
        f"""You are a frontend copilot. Refine the snippet according to INSTRUCTIONS while preserving the intent of ORIGINAL_PROMPT.

ORIGINAL_PROMPT:
{original_prompt}

INSTRUCTIONS:
{instructions}

CURRENT_SNIPPET:
```html
{html_code}
```

```css
{css_code}
```

```javascript
{js_code}
```

Return ONLY these fenced blocks (no extra text), keeping each language in its block:

```html
[refined html]
```

```css
[refined css]
```

```javascript
[refined js]
```"""
    )

    raw = response.text or ""
    blocks = _extract_fenced_blocks(raw)

    new_html = _first_block(blocks, "html") or html_code
    new_css = _first_block(blocks, "css") or css_code
    new_js = _first_block(blocks, "javascript", "js") or js_code

    return Snippet(
        prompt=original_prompt,
        html=_maybe_unescape_newlines(new_html).strip(),
        css=_maybe_unescape_newlines(new_css).strip(),
        js=_maybe_unescape_newlines(new_js).strip(),
        raw=raw,
    )


def _combined_html_doc(*, html_code: str, css_code: str, js_code: str, run_js: bool) -> str:
    js_section = f"<script>\n{js_code}\n</script>" if (run_js and js_code.strip()) else ""
    css_section = f"<style>\n{css_code}\n</style>" if css_code.strip() else ""
    return f"""<!doctype html>
<html>
  <head>
    <meta charset="utf-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1" />
    {css_section}
  </head>
  <body>
    {html_code}
    {js_section}
  </body>
</html>
"""


def _init_state() -> None:
    cfg = _load_config()

    remember = bool(cfg.get("remember_api_key", False))
    saved_api_key = str(cfg.get("api_key", "")) if remember else ""
    saved_model_name = str(cfg.get("model_name", ""))

    st.session_state.setdefault("remember_api_key", remember)
    st.session_state.setdefault("api_key", saved_api_key)
    st.session_state.setdefault("model_name", saved_model_name)

    st.session_state.setdefault("base_prompt", "")
    st.session_state.setdefault("refine_instructions", "")

    st.session_state.setdefault("code_html", "")
    st.session_state.setdefault("code_css", "")
    st.session_state.setdefault("code_js", "")

    st.session_state.setdefault("last_raw", "")
    st.session_state.setdefault("export_target", "Single HTML file")
    st.session_state.setdefault("export_code", "")

    st.session_state.setdefault("preset_selected_id", "")
    st.session_state.setdefault("preset_name_value", "")


def _sidebar_settings() -> tuple[str, str] | None:
    st.sidebar.header("Settings")

    st.sidebar.text_input("Gemini API key", type="password", key="api_key")
    st.sidebar.checkbox(
        "Remember API key in this browser",
        key="remember_api_key",
        help="Stores the key in your browser localStorage. Use only on a trusted device/browser profile.",
    )

    api_key = (st.session_state.api_key or "").strip()
    if not api_key:
        st.sidebar.info("Enter an API key to load models and generate code.")
        return None

    try:
        with st.sidebar.spinner("Loading models..."):
            models = _list_models(api_key)
    except Exception as e:
        st.sidebar.error(f"Failed to load models: {e}")
        return None

    if not models:
        st.sidebar.error("No models found for this API key.")
        return None

    if st.session_state.model_name not in models:
        st.session_state.model_name = models[0]

    st.sidebar.selectbox("Model", models, key="model_name")

    c1, c2 = st.sidebar.columns(2)
    with c1:
        if st.button("Save settings"):
            _save_config(
                api_key=api_key,
                remember_api_key=bool(st.session_state.remember_api_key),
                model_name=st.session_state.model_name,
            )
            st.sidebar.success("Saved in browser.")
    with c2:
        if st.button("Forget key"):
            _clear_saved_api_key()
            st.session_state.api_key = ""
            st.session_state.remember_api_key = False
            st.sidebar.success("Removed from browser storage.")
            st.rerun()

    st.sidebar.caption("Storage: browser localStorage")
    return api_key, st.session_state.model_name


def _sidebar_presets() -> dict | None:
    st.sidebar.header("Presets")
    presets = _load_presets()

    options = {p.get("id", ""): p for p in presets if isinstance(p, dict) and p.get("id")}
    labels = {pid: (options[pid].get("name") or pid) for pid in options}

    if not options:
        st.sidebar.caption("No presets saved yet.")
        return None

    ordered_ids = sorted(options.keys(), key=lambda pid: labels[pid].lower())
    selected_id = st.sidebar.selectbox(
        "Saved items",
        ordered_ids,
        format_func=lambda pid: labels.get(pid, pid),
        key="preset_selected_id",
    )
    preset = options.get(selected_id)
    if not preset:
        return None

    c1, c2 = st.sidebar.columns(2)
    with c1:
        if st.button("Load preset"):
            st.session_state.base_prompt = preset.get("prompt", "")
            st.session_state.code_html = preset.get("html", "")
            st.session_state.code_css = preset.get("css", "")
            st.session_state.code_js = preset.get("js", "")
            st.toast(f"Loaded preset: {preset.get('name', selected_id)}")
            st.rerun()
    with c2:
        if st.button("Delete preset"):
            remaining = [p for p in presets if p.get("id") != selected_id]
            _save_presets(remaining)
            st.toast("Deleted preset.")
            st.session_state.preset_selected_id = ""
            st.rerun()

    return preset


def _save_current_as_preset() -> None:
    name = (st.session_state.get("preset_name_value") or "").strip()
    if not name:
        st.warning("Enter a preset name first.")
        return
    if not (st.session_state.code_html or st.session_state.code_css or st.session_state.code_js):
        st.warning("Generate or paste some code first.")
        return

    presets = _load_presets()
    preset = {
        "id": str(uuid.uuid4()),
        "name": name,
        "prompt": st.session_state.base_prompt,
        "html": st.session_state.code_html,
        "css": st.session_state.code_css,
        "js": st.session_state.code_js,
        "created_at": _now_iso(),
    }
    presets.append(preset)
    _save_presets(presets)
    st.toast("Preset saved in browser.")


def main() -> None:
    st.set_page_config(
        page_title="Legoding: Web Component Generator",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.markdown(
        """
        <style>
        .stApp { background-color: #121212; color: #ffffff; }
        .stTextInput > div > div > input { background-color: #1e1e1e; color: #ffffff; border: 1px solid #333; }
        .stSelectbox > div > div > select { background-color: #1e1e1e; color: #ffffff; border: 1px solid #333; }
        .stTextArea > div > div > textarea { background-color: #1e1e1e; color: #ffffff; border: 1px solid #333; }
        .stButton > button { background-color: #bb86fc; color: #000; border-radius: 8px; font-weight: bold; }
        .stButton > button:hover { background-color: #a57bf7; }
        h1 { color: #bb86fc !important; text-align: center; margin-bottom: 1rem; }
        </style>
        """,
        unsafe_allow_html=True,
    )

    _init_state()

    st.title("🤖 Gemini HTML Generator")
    st.caption("Generate → edit → refine by prompt → preview → save as presets → export.")

    settings = _sidebar_settings()
    _sidebar_presets()
    if not settings:
        st.stop()
    api_key, model_name = settings

    with st.form("generate_form", clear_on_submit=False):
        st.text_area(
            "Prompt",
            key="base_prompt",
            placeholder="e.g., Create a dark-themed button with hover glow and a click animation",
            height=110,
        )
        submitted = st.form_submit_button("Generate")

    if submitted:
        if not st.session_state.base_prompt.strip():
            st.warning("Enter a prompt first.")
        else:
            try:
                with st.spinner("Generating..."):
                    snippet = _gemini_generate_snippet(
                        api_key=api_key,
                        model_name=model_name,
                        prompt=st.session_state.base_prompt.strip(),
                    )
                st.session_state.code_html = snippet.html
                st.session_state.code_css = snippet.css
                st.session_state.code_js = snippet.js
                st.session_state.last_raw = snippet.raw
                st.toast("Generated.")
            except Exception as e:
                st.error(f"Generation failed: {e}")

    with st.form("refine_form", clear_on_submit=False):
        st.text_area(
            "Refinement instructions",
            key="refine_instructions",
            placeholder="e.g., make it dark themed, keep the same layout, add subtle hover animation",
            height=90,
        )
        refine_submitted = st.form_submit_button("Regenerate with edits")

    if refine_submitted:
        if not st.session_state.base_prompt.strip():
            st.warning("Generate something first (the original prompt is used for context).")
        elif not st.session_state.refine_instructions.strip():
            st.warning("Enter refinement instructions.")
        else:
            try:
                with st.spinner("Refining..."):
                    snippet = _gemini_refine_snippet(
                        api_key=api_key,
                        model_name=model_name,
                        original_prompt=st.session_state.base_prompt.strip(),
                        instructions=st.session_state.refine_instructions.strip(),
                        html_code=st.session_state.code_html,
                        css_code=st.session_state.code_css,
                        js_code=st.session_state.code_js,
                    )
                st.session_state.code_html = snippet.html
                st.session_state.code_css = snippet.css
                st.session_state.code_js = snippet.js
                st.session_state.last_raw = snippet.raw
                st.toast("Refined.")
            except Exception as e:
                st.error(f"Refinement failed: {e}")

    st.divider()

    left, right = st.columns([1, 1])

    with left:
        st.subheader("Editor")
        tabs = st.tabs(["HTML", "CSS", "JavaScript"])

        with tabs[0]:
            st.text_area("HTML", key="code_html", height=260)
            c1, c2 = st.columns(2)
            with c1:
                st.download_button("Download HTML", st.session_state.code_html, file_name="snippet.html")
            with c2:
                with st.expander("Copy-friendly view", expanded=False):
                    st.code(st.session_state.code_html, language="html")

        with tabs[1]:
            st.text_area("CSS", key="code_css", height=260)
            c1, c2 = st.columns(2)
            with c1:
                st.download_button("Download CSS", st.session_state.code_css, file_name="styles.css")
            with c2:
                with st.expander("Copy-friendly view", expanded=False):
                    st.code(st.session_state.code_css, language="css")

        with tabs[2]:
            st.text_area("JavaScript", key="code_js", height=260)
            c1, c2 = st.columns(2)
            with c1:
                st.download_button("Download JS", st.session_state.code_js, file_name="script.js")
            with c2:
                with st.expander("Copy-friendly view", expanded=False):
                    st.code(st.session_state.code_js, language="javascript")

        st.subheader("Presets")
        with st.form("preset_save_form", clear_on_submit=True):
            preset_name_value = st.text_input("Preset name", placeholder="e.g., Primary button v2")
            preset_saved = st.form_submit_button("Save current as preset")
        if preset_saved:
            st.session_state.preset_name_value = preset_name_value
            _save_current_as_preset()

    with right:
        st.subheader("Live Preview")
        preview_height = st.slider("Preview height", min_value=200, max_value=900, value=420, step=20)
        run_js = st.checkbox("Run JavaScript in preview", value=True)
        preview_doc = _combined_html_doc(
            html_code=st.session_state.code_html,
            css_code=st.session_state.code_css,
            js_code=st.session_state.code_js,
            run_js=run_js,
        )
        components.html(preview_doc, height=preview_height, scrolling=True)

        st.subheader("Export")
        st.selectbox(
            "Target",
            ["Single HTML file", "React component", "Vue SFC", "Svelte component"],
            key="export_target",
        )

        if st.button("Generate export"):
            if st.session_state.export_target == "Single HTML file":
                st.session_state.export_code = preview_doc
            else:
                try:
                    with st.spinner("Converting..."):
                        genai.configure(api_key=api_key)
                        model = genai.GenerativeModel(model_name)
                        target = st.session_state.export_target
                        response = model.generate_content(
                            f"""Convert this HTML/CSS/JS snippet into {target}.

Input snippet:
```html
{st.session_state.code_html}
```

```css
{st.session_state.code_css}
```

```javascript
{st.session_state.code_js}
```

Return ONLY ONE fenced code block for the target (no extra text)."""
                        )
                        st.session_state.export_code = (response.text or "").strip()
                except Exception as e:
                    st.error(f"Export conversion failed: {e}")

        if st.session_state.export_code:
            with st.expander("Export output", expanded=True):
                export_target = st.session_state.export_target
                export_lang = (
                    "html"
                    if export_target == "Single HTML file"
                    else "jsx"
                    if export_target == "React component"
                    else "vue"
                    if export_target == "Vue SFC"
                    else "svelte"
                    if export_target == "Svelte component"
                    else None
                )
                export_filename = (
                    "index.html"
                    if export_target == "Single HTML file"
                    else "Component.jsx"
                    if export_target == "React component"
                    else "Component.vue"
                    if export_target == "Vue SFC"
                    else "Component.svelte"
                    if export_target == "Svelte component"
                    else "export.txt"
                )

                st.code(st.session_state.export_code, language=export_lang)
                st.download_button(
                    "Download export",
                    st.session_state.export_code,
                    file_name=export_filename,
                )


if __name__ == "__main__":
    main()
