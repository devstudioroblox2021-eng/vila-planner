#!/usr/bin/env python3
"""Rebuild the standalone playable index.html from src/template.html, src/styles.css, and src/app.js."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
template = (ROOT / "src" / "template.html").read_text(encoding="utf-8")
css = (ROOT / "src" / "styles.css").read_text(encoding="utf-8").strip("\n")
js = (ROOT / "src" / "app.js").read_text(encoding="utf-8").strip("\n")

out = template.replace("/*__STYLES__*/", css, 1).replace("/*__SCRIPT__*/", js, 1)
(ROOT / "index.html").write_text(out, encoding="utf-8")
print(f"Built {ROOT / 'index.html'} ({len(out.encode('utf-8'))} bytes)")
