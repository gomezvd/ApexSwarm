"""Zero-dependency-first document text extractor for ApexSwarm Chat Studio.

Extracts clean UTF-8 text from user & developer documents attached in chat
(macOS SwiftUI + Windows/Web UI) without requiring `python-multipart` or heavy
native dependencies:
  - PDF (.pdf): pypdf / PyPDF2 / PyMuPDF / pdfplumber -> pdftotext -> macOS PDFKit (JXA) -> pure-Python zlib fallback
  - Word (.docx): stdlib zipfile + XML (paragraphs, tables as Markdown, headers/footers/footnotes)
  - Excel (.xlsx, .xlsm): stdlib zipfile + XML (multi-sheet workbook, sharedStrings, inlineStr, cell alignment)
  - PowerPoint (.pptx): stdlib zipfile + XML (numerically ordered slides, tables, speaker notes)
  - OpenDocument (.odt, .ods, .odp): stdlib zipfile + XML (content.xml)
  - RTF / Legacy Word (.rtf, .doc): macOS textutil + cross-platform pure-Python RTF stripper
  - Plain text, Markdown, CSV/TSV, JSON/YAML/XML/HTML, and source code files
"""

from __future__ import annotations

import base64
import csv
import io
import json
import os
from pathlib import Path
import posixpath
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Any
import xml.etree.ElementTree as ET
import zipfile
import zlib

MAX_DOCUMENT_RAW_BYTES = 25 * 1024 * 1024  # 25 MB
DEFAULT_MAX_EXTRACTED_CHARS = 120_000
DEFAULT_PREVIEW_CHARS = 320

ATTACHED_DOCS_OPEN = "<attached_documents>"
ATTACHED_DOCS_CLOSE = "</attached_documents>"

_ATTACHED_DOCS_BLOCK_RE = re.compile(
    r"<attached_documents>[\s\S]*?</attached_documents>|<attached_document\b[^>]*>[\s\S]*?</attached_document>",
    re.I,
)

TEXT_EXTENSIONS: frozenset[str] = frozenset({
    "txt", "md", "markdown", "rst", "csv", "tsv", "json", "jsonl", "ndjson",
    "yaml", "yml", "xml", "xsl", "xsd", "html", "htm", "xhtml", "svg",
    "css", "scss", "sass", "less",
    "js", "mjs", "cjs", "jsx", "ts", "mts", "cts", "tsx",
    "py", "pyw", "pyi", "ipynb",
    "java", "kt", "kts", "scala", "groovy", "gradle",
    "cs", "fs", "vb", "go", "rs", "c", "h", "cc", "cpp", "cxx", "hpp", "hh",
    "swift", "m", "mm", "rb", "php", "pl", "pm", "lua", "r", "rmd", "jl", "dart", "ex", "exs", "erl", "zig",
    "sh", "bash", "zsh", "fish", "ps1", "psm1", "psd1", "bat", "cmd",
    "sql", "graphql", "gql", "proto", "thrift", "avsc",
    "toml", "ini", "cfg", "conf", "properties", "env", "dotenv", "editorconfig", "gitignore", "dockerignore",
    "dockerfile", "makefile", "cmake", "mk", "nix", "tf", "tfvars", "hcl",
    "log", "out", "err", "diff", "patch", "tex", "bib", "eml", "ics", "vcf", "srt", "vtt",
})

TEXT_FILENAMES: frozenset[str] = frozenset({
    "dockerfile", "makefile", "gnumakefile", "cmakelists.txt", "jenkinsfile",
    "vagrantfile", "procfile", "gemfile", "rakefile", "brewfile", "podfile",
    "readme", "license", "licence", "changelog", "authors", "notice", "todo",
    ".gitignore", ".gitattributes", ".editorconfig", ".env", ".env.example", ".npmrc",
})

OFFICE_EXTENSIONS: frozenset[str] = frozenset({
    "pdf", "docx", "doc", "xlsx", "xlsm", "xls", "pptx", "ppt", "odt", "ods", "odp", "rtf", "epub",
})

BINARY_REJECT_EXTENSIONS: frozenset[str] = frozenset({
    "exe", "dll", "so", "dylib", "bin", "dmg", "pkg", "iso", "img", "msi", "cab",
    "zip", "tar", "gz", "tgz", "bz2", "xz", "7z", "rar",
    "mp3", "wav", "flac", "aac", "ogg", "m4a",
    "mp4", "mov", "avi", "mkv", "webm", "wmv", "flv",
    "woff", "woff2", "ttf", "otf", "eot",
    "sqlite", "db", "pyc", "pyo", "class", "o", "a", "wasm", "pdb",
})

IMAGE_EXTENSIONS: frozenset[str] = frozenset({
    "png", "jpg", "jpeg", "webp", "gif", "heic", "heif", "bmp", "tif", "tiff", "ico",
})

_CODE_EXTENSIONS: frozenset[str] = frozenset({
    "py", "pyw", "pyi", "js", "mjs", "cjs", "jsx", "ts", "mts", "cts", "tsx",
    "java", "kt", "kts", "scala", "cs", "go", "rs", "c", "h", "cc", "cpp", "hpp",
    "swift", "m", "mm", "rb", "php", "sh", "bash", "zsh", "ps1", "bat", "cmd",
    "sql", "html", "htm", "css", "scss", "xml", "json", "jsonl", "yaml", "yml",
    "toml", "ini", "cfg", "tf", "hcl", "graphql", "proto", "diff", "patch", "ipynb",
})


def strip_attached_documents(text: str) -> str:
    """Remove `<attached_documents>...</attached_documents>` blocks so intent routers classify only the user's request."""
    if not text or ("<attached_document" not in text and "<attached_documents" not in text):
        return text or ""
    cleaned = _ATTACHED_DOCS_BLOCK_RE.sub("", text)
    return re.sub(r"\n{3,}", "\n\n", cleaned).strip()


def has_attached_documents(text: str) -> bool:
    return bool(text and ("<attached_documents>" in text or "<attached_document " in text))


def format_attached_documents_block(documents: list[dict[str, Any]], *, per_doc_max_chars: int = DEFAULT_MAX_EXTRACTED_CHARS) -> str:
    """Build the canonical `<attached_documents>` prompt appendix for LLM messages."""
    parts: list[str] = []
    for doc in documents or []:
        if not isinstance(doc, dict):
            continue
        name = str(doc.get("filename") or doc.get("name") or "document.txt").strip().replace('"', "'")
        ext = str(doc.get("ext") or doc.get("fileExtension") or Path(name).suffix.lstrip(".") or "txt").lower()
        kind = str(doc.get("kind") or _classify_kind(ext)).lower()
        body = str(doc.get("text") or doc.get("extractedText") or "").strip()
        warn = str(doc.get("warning") or "").strip()
        ws_rel = str(doc.get("workspacePath") or doc.get("workspace_path") or "").strip()
        attrs = [f'name="{name}"', f'type="{kind}"']
        if doc.get("page_count") or doc.get("pageCount"):
            attrs.append(f'pages="{int(doc.get("page_count") or doc.get("pageCount"))}"')
        if doc.get("sheet_count") or doc.get("sheetCount"):
            attrs.append(f'sheets="{int(doc.get("sheet_count") or doc.get("sheetCount"))}"')
        if doc.get("slide_count") or doc.get("slideCount"):
            attrs.append(f'slides="{int(doc.get("slide_count") or doc.get("slideCount"))}"')
        if ws_rel:
            attrs.append(f'workspace_path="{ws_rel}"')
        if per_doc_max_chars > 0 and len(body) > per_doc_max_chars:
            body = body[:per_doc_max_chars].rstrip() + f"\n\n[... contenido recortado a {per_doc_max_chars} caracteres ...]"
        if not body and warn:
            body = f"[{warn}]"
        parts.append(f"<attached_document {' '.join(attrs)}>\n{body}\n</attached_document>")
    if not parts:
        return ""
    return f"{ATTACHED_DOCS_OPEN}\n" + "\n\n".join(parts) + f"\n{ATTACHED_DOCS_CLOSE}"


def _classify_kind(ext: str) -> str:
    e = (ext or "").lower().lstrip(".")
    if e == "pdf":
        return "pdf"
    if e in ("docx", "doc", "odt", "rtf", "epub"):
        return "word"
    if e in ("xlsx", "xlsm", "xls", "ods", "csv", "tsv"):
        return "spreadsheet"
    if e in ("pptx", "ppt", "odp"):
        return "presentation"
    if e in _CODE_EXTENSIONS:
        return "code"
    if e in ("md", "markdown", "rst", "tex"):
        return "markdown"
    return "text"


def _normalize_whitespace(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    lines = [ln.rstrip() for ln in text.split("\n")]
    out = "\n".join(lines)
    out = re.sub(r"\n{4,}", "\n\n\n", out)
    return out.strip()


def _decode_text_bytes(raw: bytes) -> str:
    if not raw:
        return ""
    # Check UTF-16 BOM explicitly first
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        try:
            return raw.decode("utf-16")
        except UnicodeDecodeError:
            pass
    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def _looks_binary(raw: bytes) -> bool:
    if not raw:
        return False
    sample = raw[:8192]
    if sample.startswith((b"\xff\xfe", b"\xfe\xff")):
        return False
    if b"\x00" in sample:
        return True
    non_text = sum(1 for b in sample if b < 9 or (13 < b < 32))
    return (non_text / max(1, len(sample))) > 0.18


def _safe_local_tag(tag: str) -> str:
    if "}" in tag:
        return tag.rsplit("}", 1)[-1]
    return tag


def _format_markdown_table(rows: list[list[str]]) -> str:
    if not rows:
        return ""
    max_cols = max((len(r) for r in rows), default=0)
    if max_cols == 0:
        return ""
    norm = [
        [re.sub(r"\s+", " ", (c or "")).replace("|", "\\|").strip() for c in (r + [""] * (max_cols - len(r)))]
        for r in rows
    ]
    header = "| " + " | ".join(norm[0]) + " |"
    sep = "| " + " | ".join(["---"] * max_cols) + " |"
    body = ["| " + " | ".join(r) + " |" for r in norm[1:]]
    return "\n".join([header, sep] + body)


def _extract_docx_bytes(raw: bytes) -> tuple[str, dict[str, Any]]:
    """Extract paragraphs, tables, headers, footers, and footnotes from .docx using stdlib zipfile + XML."""
    sections: list[str] = []
    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        names = set(zf.namelist())

        def _extract_xml_body(xml_bytes: bytes) -> str:
            root = ET.fromstring(xml_bytes)
            body = root
            for child in root:
                if _safe_local_tag(child.tag) == "body":
                    body = child
                    break
            chunks: list[str] = []
            for el in body:
                lt = _safe_local_tag(el.tag)
                if lt == "p":
                    texts = [t.text for t in el.iter() if _safe_local_tag(t.tag) == "t" and t.text]
                    # Preserve tabs/breaks inside paragraphs
                    if not texts:
                        continue
                    line_parts: list[str] = []
                    for node in el.iter():
                        nt = _safe_local_tag(node.tag)
                        if nt == "t" and node.text:
                            line_parts.append(node.text)
                        elif nt == "tab":
                            line_parts.append("\t")
                        elif nt in ("br", "cr"):
                            line_parts.append("\n")
                    para = "".join(line_parts).strip()
                    if para:
                        chunks.append(para)
                elif lt == "tbl":
                    tbl_rows: list[list[str]] = []
                    for tr in el:
                        if _safe_local_tag(tr.tag) != "tr":
                            continue
                        row_cells: list[str] = []
                        for tc in tr:
                            if _safe_local_tag(tc.tag) != "tc":
                                continue
                            cell_paras: list[str] = []
                            for p in tc:
                                if _safe_local_tag(p.tag) == "p":
                                    pt = "".join(
                                        n.text for n in p.iter() if _safe_local_tag(n.tag) == "t" and n.text
                                    ).strip()
                                    if pt:
                                        cell_paras.append(pt)
                            row_cells.append(" / ".join(cell_paras))
                        if any(c.strip() for c in row_cells):
                            tbl_rows.append(row_cells)
                    if tbl_rows:
                        chunks.append(_format_markdown_table(tbl_rows))
            return "\n\n".join(chunks)

        if "word/document.xml" in names:
            main_txt = _extract_xml_body(zf.read("word/document.xml"))
            if main_txt:
                sections.append(main_txt)
        for extra_prefix, label in (
            ("word/header", "Encabezado"),
            ("word/footer", "Pie de página"),
            ("word/footnotes.xml", "Notas al pie"),
            ("word/comments.xml", "Comentarios"),
        ):
            matched = sorted(
                n for n in names
                if (n == extra_prefix if extra_prefix.endswith(".xml") else (n.startswith(extra_prefix) and n.endswith(".xml")))
            )
            for m in matched:
                try:
                    et = _extract_xml_body(zf.read(m))
                    if et and et not in sections:
                        sections.append(f"[{label}]\n{et}")
                except Exception:
                    continue

    return _normalize_whitespace("\n\n".join(sections)), {"extractor": "stdlib_docx"}


def _col_letters_to_index(ref: str) -> int:
    letters = "".join(ch for ch in ref if ch.isalpha()).upper()
    if not letters:
        return -1
    idx = 0
    for ch in letters:
        idx = idx * 26 + (ord(ch) - ord("A") + 1)
    return idx - 1


def _extract_xlsx_bytes(raw: bytes) -> tuple[str, dict[str, Any]]:
    """Extract all worksheets from .xlsx/.xlsm using stdlib zipfile + XML."""
    sheet_outputs: list[str] = []
    sheet_count = 0
    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        names = set(zf.namelist())

        # 1) Shared strings table
        shared_strings: list[str] = []
        if "xl/sharedStrings.xml" in names:
            try:
                ss_root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
                for si in ss_root:
                    if _safe_local_tag(si.tag) != "si":
                        continue
                    txt = "".join(n.text for n in si.iter() if _safe_local_tag(n.tag) == "t" and n.text)
                    shared_strings.append(txt)
            except Exception:
                pass

        # 2) Map rId -> target path from workbook.xml.rels
        rid_to_target: dict[str, str] = {}
        if "xl/_rels/workbook.xml.rels" in names:
            try:
                rel_root = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
                for rel in rel_root:
                    rid = rel.attrib.get("Id") or ""
                    target = rel.attrib.get("Target") or ""
                    if rid and target:
                        target_clean = posixpath.normpath(posixpath.join("xl", target.lstrip("/")))
                        if target_clean.startswith("xl/xl/"):
                            target_clean = target_clean[3:]
                        rid_to_target[rid] = target_clean
            except Exception:
                pass

        # 3) Discover ordered sheets from xl/workbook.xml
        sheet_specs: list[tuple[str, str]] = []
        if "xl/workbook.xml" in names:
            try:
                wb_root = ET.fromstring(zf.read("xl/workbook.xml"))
                for sh in wb_root.iter():
                    if _safe_local_tag(sh.tag) != "sheet":
                        continue
                    sname = sh.attrib.get("name") or f"Sheet {len(sheet_specs) + 1}"
                    rid = ""
                    for k, v in sh.attrib.items():
                        if k.endswith("}id") or k == "r:id" or k == "id":
                            rid = v
                            break
                    target = rid_to_target.get(rid, "")
                    if target and target in names:
                        sheet_specs.append((sname, target))
            except Exception:
                pass

        if not sheet_specs:
            ws_files = sorted(
                (n for n in names if re.match(r"^xl/worksheets/sheet\d+\.xml$", n)),
                key=lambda s: int(re.search(r"(\d+)", Path(s).stem).group(1)),
            )
            sheet_specs = [(Path(wf).stem, wf) for wf in ws_files]

        sheet_count = len(sheet_specs)
        for sname, spath in sheet_specs:
            try:
                ws_root = ET.fromstring(zf.read(spath))
            except Exception:
                continue
            rows: list[list[str]] = []
            for row_el in ws_root.iter():
                if _safe_local_tag(row_el.tag) != "row":
                    continue
                row_vals: list[str] = []
                for c_el in row_el:
                    if _safe_local_tag(c_el.tag) != "c":
                        continue
                    ref = c_el.attrib.get("r") or ""
                    col_idx = _col_letters_to_index(ref)
                    ctype = c_el.attrib.get("t") or ""
                    val = ""
                    if ctype == "s":
                        v_el = next((ch for ch in c_el if _safe_local_tag(ch.tag) == "v"), None)
                        if v_el is not None and v_el.text is not None:
                            try:
                                val = shared_strings[int(v_el.text.strip())]
                            except Exception:
                                val = v_el.text.strip()
                    elif ctype == "inlineStr":
                        val = "".join(n.text for n in c_el.iter() if _safe_local_tag(n.tag) == "t" and n.text)
                    elif ctype == "b":
                        v_el = next((ch for ch in c_el if _safe_local_tag(ch.tag) == "v"), None)
                        val = "TRUE" if (v_el is not None and v_el.text == "1") else "FALSE"
                    else:
                        v_el = next((ch for ch in c_el if _safe_local_tag(ch.tag) == "v"), None)
                        if v_el is not None and v_el.text is not None:
                            val = v_el.text.strip()
                    if col_idx >= 0:
                        if col_idx >= len(row_vals):
                            row_vals.extend([""] * (col_idx - len(row_vals) + 1))
                        row_vals[col_idx] = val
                    else:
                        row_vals.append(val)
                # Trim trailing empty cells
                while row_vals and row_vals[-1] == "":
                    row_vals.pop()
                if any(v.strip() for v in row_vals):
                    rows.append(row_vals)
            if not rows:
                continue
            max_cols = max(len(r) for r in rows)
            if max_cols <= 10 and len(rows) <= 200:
                rendered = _format_markdown_table(rows)
            else:
                buf = io.StringIO()
                writer = csv.writer(buf, lineterminator="\n")
                for r in rows:
                    writer.writerow(r)
                rendered = buf.getvalue().strip()
            sheet_outputs.append(f"### Hoja: {sname} ({len(rows)} filas)\n{rendered}")

    return _normalize_whitespace("\n\n".join(sheet_outputs)), {
        "extractor": "stdlib_xlsx",
        "sheet_count": sheet_count,
    }


def _scratch_parent_dir() -> str | None:
    if sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support" / "ApexSwarm" / ".doc_tmp"
        try:
            base.mkdir(parents=True, exist_ok=True)
            return str(base)
        except Exception:
            return None
    return None


def _extract_pptx_bytes(raw: bytes) -> tuple[str, dict[str, Any]]:
    """Extract numerically ordered slides + tables + speaker notes from .pptx using stdlib zipfile + XML."""
    slide_outputs: list[str] = []
    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        names = set(zf.namelist())
        slide_files = sorted(
            (n for n in names if re.match(r"^ppt/slides/slide\d+\.xml$", n)),
            key=lambda s: int(re.search(r"(\d+)", Path(s).stem).group(1)),
        )

        def _extract_drawing_text(xml_bytes: bytes) -> str:
            root = ET.fromstring(xml_bytes)
            table_blocks: list[str] = []
            table_paras: set[int] = set()
            for node in root.iter():
                if _safe_local_tag(node.tag) != "tbl":
                    continue
                for sub in node.iter():
                    if _safe_local_tag(sub.tag) == "p":
                        table_paras.add(id(sub))
                tbl_rows: list[list[str]] = []
                for tr in node:
                    if _safe_local_tag(tr.tag) != "tr":
                        continue
                    cells: list[str] = []
                    for tc in tr:
                        if _safe_local_tag(tc.tag) != "tc":
                            continue
                        ct = " ".join(
                            n.text.strip() for n in tc.iter() if _safe_local_tag(n.tag) == "t" and n.text and n.text.strip()
                        )
                        cells.append(ct)
                    if any(c for c in cells):
                        tbl_rows.append(cells)
                if tbl_rows:
                    table_blocks.append(_format_markdown_table(tbl_rows))
            para_lines: list[str] = []
            for p in root.iter():
                if _safe_local_tag(p.tag) != "p" or id(p) in table_paras:
                    continue
                line = "".join(n.text for n in p.iter() if _safe_local_tag(n.tag) == "t" and n.text).strip()
                if line:
                    para_lines.append(line)
            if para_lines and not table_blocks:
                return "\n".join(para_lines)
            if para_lines and table_blocks:
                return "\n".join(para_lines) + "\n\n" + "\n\n".join(table_blocks)
            return "\n\n".join(table_blocks)

        for idx, sf in enumerate(slide_files, start=1):
            slide_num = int(re.search(r"(\d+)", Path(sf).stem).group(1))
            try:
                stxt = _extract_drawing_text(zf.read(sf))
            except Exception:
                stxt = ""
            notes_path = f"ppt/notesSlides/notesSlide{slide_num}.xml"
            ntxt = ""
            if notes_path in names:
                try:
                    ntxt = _extract_drawing_text(zf.read(notes_path))
                except Exception:
                    ntxt = ""
            block = f"--- Diapositiva {idx} ---"
            if stxt:
                block += "\n" + stxt
            if ntxt:
                block += f"\n[Notas del ponente]\n{ntxt}"
            if stxt or ntxt:
                slide_outputs.append(block)

    return _normalize_whitespace("\n\n".join(slide_outputs)), {
        "extractor": "stdlib_pptx",
        "slide_count": len(slide_files),
    }


def _extract_odf_bytes(raw: bytes) -> tuple[str, dict[str, Any]]:
    """Extract text from OpenDocument (.odt, .ods, .odp) via content.xml."""
    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        if "content.xml" not in zf.namelist():
            return "", {"extractor": "stdlib_odf"}
        root = ET.fromstring(zf.read("content.xml"))
    lines: list[str] = []
    for el in root.iter():
        lt = _safe_local_tag(el.tag)
        if lt in ("p", "h"):
            txt = "".join(el.itertext()).strip()
            if txt:
                lines.append(txt)
    return _normalize_whitespace("\n".join(lines)), {"extractor": "stdlib_odf"}


def _extract_epub_bytes(raw: bytes) -> tuple[str, dict[str, Any]]:
    """Extract plain text chapters from .epub ZIP archive."""
    chapters: list[str] = []
    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        html_files = sorted(n for n in zf.namelist() if n.lower().endswith((".xhtml", ".html", ".htm")))
        for hf in html_files:
            try:
                html_txt = _decode_text_bytes(zf.read(hf))
                stripped = re.sub(r"<(?:script|style)\b[^>]*>[\s\S]*?</(?:script|style)>", " ", html_txt, flags=re.I)
                stripped = re.sub(r"<[^>]+>", " ", stripped)
                stripped = re.sub(r"[ \t]+", " ", stripped).strip()
                if stripped:
                    chapters.append(stripped)
            except Exception:
                continue
    return _normalize_whitespace("\n\n".join(chapters)), {"extractor": "stdlib_epub"}


def _strip_rtf_pure_python(raw_text: str) -> str:
    """Lightweight cross-platform RTF -> plain text converter."""
    # Remove binary/non-text destination groups
    destinations = {
        "fonttbl", "colortbl", "stylesheet", "info", "pict", "object",
        "header", "footer", "headerl", "headerr", "headerf", "footerl", "footerr", "footerf",
        "themedata", "colorschememapping", "latentstyles", "datastore", "xmlnstbl", "listtable", "listoverridetable",
    }
    out: list[str] = []
    stack: list[tuple[int, bool]] = []
    uc_skip = 1
    ignorable = False
    skip_chars = 0
    i = 0
    n = len(raw_text)
    while i < n:
        ch = raw_text[i]
        if ch == "{":
            stack.append((uc_skip, ignorable))
            i += 1
        elif ch == "}":
            if stack:
                uc_skip, ignorable = stack.pop()
            i += 1
        elif ch == "\\":
            i += 1
            if i >= n:
                break
            nxt = raw_text[i]
            if nxt in ("\\", "{", "}"):
                if not ignorable:
                    out.append(nxt)
                i += 1
            elif nxt == "*":
                ignorable = True
                i += 1
            elif nxt == "'":
                hex_part = raw_text[i + 1 : i + 3]
                if len(hex_part) == 2 and re.fullmatch(r"[0-9a-fA-F]{2}", hex_part):
                    if not ignorable:
                        out.append(bytes([int(hex_part, 16)]).decode("cp1252", errors="replace"))
                    i += 3
                else:
                    i += 1
            elif nxt in ("\r", "\n"):
                if not ignorable:
                    out.append("\n")
                i += 1
            elif nxt == "~":
                if not ignorable:
                    out.append(" ")
                i += 1
            elif nxt == "_":
                if not ignorable:
                    out.append("-")
                i += 1
            else:
                m = re.match(r"([a-zA-Z]+)(-?\d+)? ?", raw_text[i:])
                if m:
                    word = m.group(1)
                    arg = m.group(2)
                    i += len(m.group(0))
                    if word in destinations:
                        ignorable = True
                    elif word == "uc" and arg is not None:
                        uc_skip = max(0, int(arg))
                    elif word == "u" and arg is not None:
                        code = int(arg)
                        if code < 0:
                            code += 65536
                        if not ignorable:
                            out.append(chr(code))
                        skip_chars = uc_skip
                    elif not ignorable:
                        if word in ("par", "line"):
                            out.append("\n")
                        elif word == "tab":
                            out.append("\t")
                else:
                    i += 1
        elif ch in ("\r", "\n"):
            i += 1
        else:
            if skip_chars > 0:
                skip_chars -= 1
            elif not ignorable:
                out.append(ch)
            i += 1
    return _normalize_whitespace("".join(out))


def _extract_via_macos_textutil(raw: bytes, ext: str) -> str | None:
    if sys.platform != "darwin":
        return None
    textutil = shutil.which("textutil") or ("/usr/bin/textutil" if Path("/usr/bin/textutil").is_file() else None)
    if not textutil:
        return None
    try:
        with tempfile.TemporaryDirectory(prefix="apex_doc_", dir=_scratch_parent_dir()) as td:
            in_path = Path(td) / f"input.{ext}"
            in_path.write_bytes(raw)
            proc = subprocess.run(
                [textutil, "-convert", "txt", "-stdout", str(in_path)],
                capture_output=True,
                timeout=15,
            )
            if proc.returncode == 0 and proc.stdout:
                return _normalize_whitespace(_decode_text_bytes(proc.stdout))
    except Exception:
        return None
    return None


def _extract_pdf_via_macos_pdfkit(raw: bytes) -> tuple[str, int] | None:
    """Native macOS PDFKit text extraction via osascript JXA (0 external dependencies)."""
    if sys.platform != "darwin":
        return None
    osascript = shutil.which("osascript") or ("/usr/bin/osascript" if Path("/usr/bin/osascript").is_file() else None)
    if not osascript:
        return None
    jxa = r"""
ObjC.import("PDFKit");
ObjC.import("Foundation");
function run(argv) {
  var path = argv[0];
  var url = $.NSURL.fileURLWithPath(path);
  var doc = $.PDFDocument.alloc.initWithURL(url);
  if (!doc || doc.isNil()) {
    return JSON.stringify({ ok: false, pages: 0, text: "" });
  }
  var count = Number(doc.pageCount);
  var parts = [];
  for (var i = 0; i < count; i++) {
    var page = doc.pageAtIndex(i);
    var s = page ? ObjC.unwrap(page.string) : "";
    if (s && String(s).trim().length > 0) {
      parts.push("--- Página " + (i + 1) + " ---\n" + String(s).trim());
    }
  }
  return JSON.stringify({ ok: true, pages: count, text: parts.join("\n\n") });
}
"""
    try:
        with tempfile.TemporaryDirectory(prefix="apex_pdf_", dir=_scratch_parent_dir()) as td:
            pdf_path = Path(td) / "input.pdf"
            pdf_path.write_bytes(raw)
            proc = subprocess.run(
                [osascript, "-l", "JavaScript", "-e", jxa, str(pdf_path)],
                capture_output=True,
                text=True,
                timeout=25,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                data = json.loads(proc.stdout.strip())
                if data.get("ok"):
                    return _normalize_whitespace(str(data.get("text") or "")), int(data.get("pages") or 0)
    except Exception:
        return None
    return None


def _unescape_pdf_literal(s: bytes) -> str:
    out = bytearray()
    i = 0
    n = len(s)
    while i < n:
        b = s[i]
        if b == 0x5C and i + 1 < n:  # backslash
            nxt = s[i + 1]
            if nxt == ord("n"):
                out.append(0x0A); i += 2
            elif nxt == ord("r"):
                out.append(0x0D); i += 2
            elif nxt == ord("t"):
                out.append(0x09); i += 2
            elif nxt in (ord("("), ord(")"), 0x5C):
                out.append(nxt); i += 2
            elif 48 <= nxt <= 55:
                oct_digits = s[i + 1 : i + 4]
                m = re.match(rb"[0-7]{1,3}", oct_digits)
                if m:
                    out.append(int(m.group(0), 8) & 0xFF)
                    i += 1 + len(m.group(0))
                else:
                    i += 2
            else:
                out.append(nxt); i += 2
        else:
            out.append(b); i += 1
    try:
        return out.decode("utf-8")
    except UnicodeDecodeError:
        return out.decode("cp1252", errors="replace")


def _extract_pdf_pure_python(raw: bytes) -> tuple[str, int]:
    """Zero-dependency pure-Python PDF text fallback (handles uncompressed & FlateDecode content streams)."""
    page_count = len(re.findall(rb"/Type\s*/Page\b(?!s)", raw))
    chunks: list[str] = []

    def _scan_stream(data: bytes) -> None:
        # Extract literal strings from Tj / TJ operators inside BT..ET text blocks
        for bt in re.findall(rb"BT\b[\s\S]*?\bET\b", data):
            line_parts: list[str] = []
            for m in re.finditer(rb"\((?:\\.|[^\\()])*\)\s*Tj|\[([\s\S]*?)\]\s*TJ", bt):
                if m.group(1) is not None:
                    for lit in re.findall(rb"\((?:\\.|[^\\()])*\)", m.group(1)):
                        line_parts.append(_unescape_pdf_literal(lit[1:-1]))
                else:
                    lit = m.group(0)
                    rpar = lit.rfind(b")")
                    if rpar > 0:
                        line_parts.append(_unescape_pdf_literal(lit[1:rpar]))
            joined = "".join(line_parts).strip()
            if joined:
                chunks.append(joined)

    for sm in re.finditer(rb"stream\r?\n([\s\S]*?)\r?\nendstream", raw):
        sbytes = sm.group(1)
        decompressed: bytes | None = None
        for wbits in (zlib.MAX_WBITS, -zlib.MAX_WBITS):
            try:
                decompressed = zlib.decompress(sbytes, wbits)
                break
            except Exception:
                continue
        _scan_stream(decompressed if decompressed is not None else sbytes)

    return _normalize_whitespace("\n".join(chunks)), page_count


def _extract_pdf_bytes(raw: bytes) -> tuple[str, dict[str, Any]]:
    # 1) pypdf / PyPDF2
    for mod_name in ("pypdf", "PyPDF2"):
        try:
            mod = __import__(mod_name)
            reader = mod.PdfReader(io.BytesIO(raw))
            pages = len(reader.pages)
            parts: list[str] = []
            for idx, page in enumerate(reader.pages, start=1):
                txt = (page.extract_text() or "").strip()
                if txt:
                    parts.append(f"--- Página {idx} ---\n{txt}")
            return _normalize_whitespace("\n\n".join(parts)), {"extractor": mod_name, "page_count": pages}
        except ImportError:
            continue
        except Exception:
            break

    # 2) PyMuPDF (fitz)
    try:
        import fitz  # type: ignore
        doc = fitz.open(stream=raw, filetype="pdf")
        pages = len(doc)
        parts = []
        for idx, page in enumerate(doc, start=1):
            txt = (page.get_text("text") or "").strip()
            if txt:
                parts.append(f"--- Página {idx} ---\n{txt}")
        doc.close()
        return _normalize_whitespace("\n\n".join(parts)), {"extractor": "pymupdf", "page_count": pages}
    except Exception:
        pass

    # 3) pdfplumber
    try:
        import pdfplumber  # type: ignore
        with pdfplumber.open(io.BytesIO(raw)) as pdf:
            pages = len(pdf.pages)
            parts = []
            for idx, page in enumerate(pdf.pages, start=1):
                txt = (page.extract_text() or "").strip()
                if txt:
                    parts.append(f"--- Página {idx} ---\n{txt}")
            return _normalize_whitespace("\n\n".join(parts)), {"extractor": "pdfplumber", "page_count": pages}
    except Exception:
        pass

    # 4) pdftotext CLI if installed
    pdftotext = shutil.which("pdftotext")
    if pdftotext:
        try:
            with tempfile.TemporaryDirectory(prefix="apex_pdf_", dir=_scratch_parent_dir()) as td:
                in_p = Path(td) / "in.pdf"
                in_p.write_bytes(raw)
                proc = subprocess.run([pdftotext, "-layout", str(in_p), "-"], capture_output=True, timeout=20)
                if proc.returncode == 0:
                    pages = len(re.findall(rb"/Type\s*/Page\b(?!s)", raw))
                    return _normalize_whitespace(_decode_text_bytes(proc.stdout)), {
                        "extractor": "pdftotext",
                        "page_count": pages,
                    }
        except Exception:
            pass

    # 5) macOS native PDFKit via JXA (zero external Python deps)
    pdfkit_res = _extract_pdf_via_macos_pdfkit(raw)
    if pdfkit_res is not None:
        return pdfkit_res[0], {"extractor": "macos_pdfkit", "page_count": pdfkit_res[1]}

    # 6) Pure-Python fallback
    txt, pages = _extract_pdf_pure_python(raw)
    return txt, {"extractor": "pure_python_pdf", "page_count": pages}


def _extract_ipynb_bytes(raw: bytes) -> tuple[str, dict[str, Any]]:
    try:
        nb = json.loads(_decode_text_bytes(raw))
        cells = nb.get("cells") or []
        parts: list[str] = []
        for idx, cell in enumerate(cells, start=1):
            ctype = str(cell.get("cell_type") or "code")
            src = cell.get("source") or ""
            if isinstance(src, list):
                src = "".join(str(x) for x in src)
            src = str(src).strip()
            if not src:
                continue
            if ctype == "code":
                parts.append(f"### Cell {idx} (code)\n```python\n{src}\n```")
            else:
                parts.append(f"### Cell {idx} ({ctype})\n{src}")
        return _normalize_whitespace("\n\n".join(parts)), {"extractor": "stdlib_ipynb"}
    except Exception:
        return _normalize_whitespace(_decode_text_bytes(raw)), {"extractor": "plain_text"}


def extract_document_bytes(
    raw: bytes,
    filename: str,
    *,
    mime_type: str = "",
    max_chars: int = DEFAULT_MAX_EXTRACTED_CHARS,
) -> dict[str, Any]:
    """Extract structured UTF-8 text + metadata from raw document bytes."""
    clean_name = Path(filename or "documento.txt").name.strip() or "documento.txt"
    size_bytes = len(raw)
    ext = Path(clean_name).suffix.lstrip(".").lower()
    lower_name = clean_name.lower()

    if size_bytes == 0:
        return {"ok": False, "filename": clean_name, "error": "El archivo está vacío (0 bytes)."}
    if size_bytes > MAX_DOCUMENT_RAW_BYTES:
        mb = round(size_bytes / (1024 * 1024), 1)
        return {
            "ok": False,
            "filename": clean_name,
            "error": f"El documento supera el límite de 25 MB ({mb} MB).",
        }
    if ext in BINARY_REJECT_EXTENSIONS:
        return {
            "ok": False,
            "filename": clean_name,
            "error": f"Formato binario no soportado (.{ext}). Adjunta PDF, Word, Excel, PowerPoint, texto, CSV o código.",
        }

    text = ""
    meta: dict[str, Any] = {}
    warning = ""

    try:
        if ext == "pdf" or mime_type.lower() == "application/pdf":
            text, meta = _extract_pdf_bytes(raw)
            if not text:
                warning = (
                    "No se detectó capa de texto seleccionable en este PDF (posible documento escaneado). "
                    "Puedes adjuntar capturas de página como imagen para analizarlo con visión."
                )
        elif ext == "docx":
            text, meta = _extract_docx_bytes(raw)
        elif ext in ("xlsx", "xlsm"):
            text, meta = _extract_xlsx_bytes(raw)
        elif ext == "pptx":
            text, meta = _extract_pptx_bytes(raw)
        elif ext in ("odt", "ods", "odp"):
            text, meta = _extract_odf_bytes(raw)
        elif ext == "epub":
            text, meta = _extract_epub_bytes(raw)
        elif ext == "rtf":
            tu = _extract_via_macos_textutil(raw, "rtf")
            if tu is not None:
                text, meta = tu, {"extractor": "macos_textutil"}
            else:
                text, meta = _strip_rtf_pure_python(_decode_text_bytes(raw)), {"extractor": "pure_python_rtf"}
        elif ext == "doc":
            tu = _extract_via_macos_textutil(raw, "doc")
            if tu is not None:
                text, meta = tu, {"extractor": "macos_textutil"}
            else:
                return {
                    "ok": False,
                    "filename": clean_name,
                    "error": "Formato heredado .doc no soportado en esta plataforma. Guárdalo como .docx o .pdf.",
                }
        elif ext in ("xls", "ppt"):
            if ext == "xls":
                try:
                    import pandas as pd  # type: ignore
                    xls_sheets = pd.read_excel(io.BytesIO(raw), sheet_name=None)
                    parts = [f"### Hoja: {sname}\n{df.to_csv(index=False)}" for sname, df in xls_sheets.items()]
                    text = _normalize_whitespace("\n\n".join(parts))
                    meta = {"extractor": "pandas_xls", "sheet_count": len(xls_sheets)}
                except Exception:
                    return {
                        "ok": False,
                        "filename": clean_name,
                        "error": "Formato heredado .xls requiere conversión. Guárdalo como .xlsx o .csv.",
                    }
            else:
                return {
                    "ok": False,
                    "filename": clean_name,
                    "error": "Formato heredado .ppt no soportado directamente. Guárdalo como .pptx o .pdf.",
                }
        elif ext == "ipynb":
            text, meta = _extract_ipynb_bytes(raw)
        elif ext in TEXT_EXTENSIONS or lower_name in TEXT_FILENAMES or mime_type.lower().startswith("text/"):
            text = _normalize_whitespace(_decode_text_bytes(raw))
            meta = {"extractor": "plain_text"}
        else:
            if _looks_binary(raw):
                return {
                    "ok": False,
                    "filename": clean_name,
                    "error": f"Archivo binario no legible como texto ({clean_name}). Adjunta PDF, DOCX, XLSX, PPTX, TXT, CSV o código.",
                }
            text = _normalize_whitespace(_decode_text_bytes(raw))
            meta = {"extractor": "plain_text_fallback"}
    except zipfile.BadZipFile:
        return {
            "ok": False,
            "filename": clean_name,
            "error": f"El archivo {clean_name} parece dañado o protegido con contraseña (ZIP/OOXML inválido).",
        }
    except Exception as exc:
        return {
            "ok": False,
            "filename": clean_name,
            "error": f"No se pudo extraer texto de {clean_name}: {type(exc).__name__}: {exc}",
        }

    original_char_count = len(text)
    truncated = False
    if max_chars > 0 and original_char_count > max_chars:
        truncated = True
        head_n = int(max_chars * 0.85)
        tail_n = max_chars - head_n
        omitted = original_char_count - max_chars
        text = (
            text[:head_n].rstrip()
            + f"\n\n[... {omitted:,} caracteres intermedios omitidos para ajustar al contexto ...]\n\n"
            + text[-tail_n:].lstrip()
        )
        trunc_note = f"Documento extenso: recortado a {max_chars:,} de {original_char_count:,} caracteres."
        warning = f"{warning} {trunc_note}".strip() if warning else trunc_note

    if not text and not warning:
        warning = "El documento no contiene texto extraíble."

    preview = text[:DEFAULT_PREVIEW_CHARS].strip()
    return {
        "ok": True,
        "filename": clean_name,
        "ext": ext or "txt",
        "kind": _classify_kind(ext),
        "mime_type": mime_type or "",
        "size_bytes": size_bytes,
        "char_count": len(text),
        "original_char_count": original_char_count,
        "truncated": truncated,
        "page_count": int(meta.get("page_count") or 0),
        "sheet_count": int(meta.get("sheet_count") or 0),
        "slide_count": int(meta.get("slide_count") or 0),
        "extractor": str(meta.get("extractor") or "plain_text"),
        "text": text,
        "preview": preview,
        "warning": warning,
    }


def extract_document_base64(
    data_base64: str,
    filename: str,
    *,
    mime_type: str = "",
    max_chars: int = DEFAULT_MAX_EXTRACTED_CHARS,
) -> dict[str, Any]:
    """Decode base64 (or data: URL) payload and extract document text."""
    b64 = (data_base64 or "").strip()
    if b64.startswith("data:") and "," in b64:
        header, b64 = b64.split(",", 1)
        if not mime_type and ";" in header:
            mime_type = header[5:].split(";", 1)[0].strip()
    if not b64:
        return {"ok": False, "filename": filename or "documento", "error": "Contenido base64 vacío."}
    # Quick upper-bound check before allocating huge buffers (~4/3 expansion)
    if len(b64) > int(MAX_DOCUMENT_RAW_BYTES * 1.45):
        return {"ok": False, "filename": filename or "documento", "error": "El documento supera el límite máximo de 25 MB."}
    try:
        raw = base64.b64decode(b64, validate=False)
    except Exception as exc:
        return {"ok": False, "filename": filename or "documento", "error": f"Base64 inválido: {exc}"}
    return extract_document_bytes(raw, filename, mime_type=mime_type, max_chars=max_chars)
