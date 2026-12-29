from __future__ import annotations

import ast
import difflib
import math
import os
import re
from pathlib import Path
from typing import Tuple

from app.models import FileProposal

IGNORED_DIRS = {
    ".git",
    ".svn",
    ".hg",
    "node_modules",
    ".venv",
    "venv",
    "env",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "dist",
    "build",
    "target",
    ".next",
    ".nuxt",
    ".cache",
    "coverage",
    ".idea",
    ".vscode",
}

BINARY_EXTENSIONS = {
    ".png", ".jpg", ".jpeg", ".gif", ".webp", ".ico", ".bmp", ".svg",
    ".pdf", ".zip", ".tar", ".gz", ".7z", ".rar",
    ".mp3", ".mp4", ".wav", ".ogg", ".mov", ".avi",
    ".woff", ".woff2", ".ttf", ".eot", ".otf",
    ".exe", ".dll", ".so", ".dylib", ".bin", ".pyc", ".o", ".a",
    ".sqlite", ".db", ".gguf", ".safetensors", ".pt", ".onnx",
}

IGNORED_AUDIT_FILENAMES = {
    "package-lock.json",
    "pnpm-lock.yaml",
    "yarn.lock",
    "uv.lock",
    "poetry.lock",
    "Cargo.lock",
    "composer.lock",
    "Gemfile.lock",
}


def estimate_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, math.ceil(len(text) / 3.8))


def safe_resolve(workspace_path: str, rel_path: str) -> Path:
    root = Path(workspace_path).expanduser().resolve()
    clean_rel = rel_path.strip().lstrip("/").lstrip("./")
    target = (root / clean_rel).resolve()
    try:
        target.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"Ruta fuera del workspace no permitida: {rel_path}") from exc
    return target


def scan_workspace_tree(workspace_path: str, max_files: int = 250) -> dict:
    root = Path(workspace_path).expanduser().resolve()
    if not root.exists():
        return {
            "exists": False,
            "root": str(root),
            "files": [],
            "tree_text": "(El directorio aún no existe; se creará al aplicar archivos)",
            "truncated": False,
        }

    files: list[str] = []
    truncated = False

    for path in sorted(root.rglob("*")):
        rel_parts = path.relative_to(root).parts
        if any(part in IGNORED_DIRS for part in rel_parts):
            continue
        if path.is_file():
            if path.suffix.lower() in BINARY_EXTENSIONS:
                continue
            files.append(path.relative_to(root).as_posix())
            if len(files) >= max_files:
                truncated = True
                break

    if not files:
        tree_text = "(Directorio vacío)"
    else:
        tree_text = "\n".join(f"- {f}" for f in files)
        if truncated:
            tree_text += f"\n... (truncado a {max_files} archivos)"

    return {
        "exists": True,
        "root": str(root),
        "files": files,
        "tree_text": tree_text,
        "truncated": truncated,
    }


def read_workspace_codebase(
    workspace_path: str,
    max_files: int = 120,
    max_total_chars: int = 350_000,
    max_chars_per_file: int = 25_000,
) -> dict:
    """Empaqueta el código fuente existente del workspace para que Gemini lo audite."""
    tree = scan_workspace_tree(workspace_path, max_files=max_files * 2)
    if not tree["exists"] or not tree["files"]:
        return {
            "bundle_text": "",
            "files_included": 0,
            "files_skipped": 0,
            "estimated_tokens": 0,
            "truncated": False,
        }

    chunks: list[str] = []
    total_chars = 0
    files_included = 0
    files_skipped = 0
    truncated = False

    for rel_path in tree["files"]:
        name = Path(rel_path).name
        lower_name = name.lower()
        if (
            name in IGNORED_AUDIT_FILENAMES
            or lower_name.endswith(".min.js")
            or lower_name.endswith(".min.css")
            or lower_name.endswith(".map")
        ):
            files_skipped += 1
            continue

        if files_included >= max_files:
            truncated = True
            files_skipped += 1
            continue

        try:
            full_path = safe_resolve(workspace_path, rel_path)
            content = full_path.read_text(encoding="utf-8", errors="replace")
        except Exception:
            files_skipped += 1
            continue

        if len(content) > max_chars_per_file:
            content = content[:max_chars_per_file] + "\n... [archivo truncado en auditoría]"

        block = f"<<<EXISTING_FILE: {rel_path}>>>\n{content}\n<<<END_EXISTING_FILE>>>"
        if total_chars + len(block) > max_total_chars:
            truncated = True
            files_skipped += 1
            continue

        chunks.append(block)
        total_chars += len(block)
        files_included += 1

    bundle_text = "\n\n".join(chunks)
    return {
        "bundle_text": bundle_text,
        "files_included": files_included,
        "files_skipped": files_skipped,
        "estimated_tokens": estimate_tokens(bundle_text),
        "truncated": truncated,
    }


def extract_file_contract(rel_path: str, content: str) -> tuple[str, bool]:
    """
    Extrae un contrato compacto (solo imports, clases, tipos y firmas de funciones/métodos)
    para archivos de contexto de solo lectura. Soporta Python, Java/C#/C/C++/JS/TS/Go/Rust y ASM.
    Retorna (texto_resultante, fue_comprimido).
    """
    lines = content.splitlines()
    ext = Path(rel_path).suffix.lower()
    if ext in (".ron", ".json", ".toml", ".yaml", ".yml") and len(lines) <= 150:
        return content, False
    if len(lines) < 35 or len(content) < 1100:
        return content, False

    out: list[str] = []

    if ext == ".py":
        in_class = False
        class_indent = 0
        for line in lines:
            stripped = line.strip()
            indent = len(line) - len(line.lstrip(" "))
            if not stripped or stripped.startswith("#"):
                continue
            if indent <= class_indent and not stripped.startswith(("class ", "@")):
                in_class = False

            if stripped.startswith(("import ", "from ", "@")) and indent <= 4:
                out.append(line)
            elif indent <= 4 and stripped.startswith("class "):
                in_class = True
                class_indent = indent
                out.append(line)
            elif indent <= 4 and stripped.startswith(("def ", "async def ")):
                out.append(line)
                if stripped.endswith(":"):
                    out.append(" " * (indent + 4) + "...")
            elif in_class and indent == class_indent + 4:
                # Atributos de clases ORM (SQLAlchemy Column / Mapped / relationship) y modelos Pydantic (campo: Tipo)
                if (
                    re.match(r"^[a-zA-Z_][a-zA-Z0-9_]*\s*:\s*[^=]+(?:=.*)?$", stripped)
                    or re.match(
                        r"^(?:__tablename__|model_config|[a-zA-Z_][a-zA-Z0-9_]*)\s*=\s*(?:Column|mapped_column|relationship|Field|ConfigDict|['\"])",
                        stripped,
                    )
                ):
                    if len(stripped) <= 130:
                        out.append(line)
            elif indent == 0 and re.match(r"^[A-Z][A-Z0-9_]*\s*[:=]", stripped):
                out.append(line)
    elif ext in (".asm", ".s"):
        prev_comment = ""
        for line in lines:
            stripped = line.strip()
            if not stripped:
                prev_comment = ""
                continue
            if stripped.startswith(";"):
                prev_comment = line
                continue
            if re.match(r"^(bits|section|global|extern|%define|%include)\b", stripped, re.IGNORECASE):
                out.append(line)
                prev_comment = ""
            elif re.match(r"^[A-Za-z_][A-Za-z0-9_]*:", stripped):
                if prev_comment:
                    out.append(prev_comment)
                out.append(line + "  ; ...")
                prev_comment = ""
            elif re.search(r"\b(equ|db|dw|dd|dq|resb|resw|resd|resq)\b", stripped, re.IGNORECASE):
                if len(stripped) <= 90:
                    out.append(line)
                prev_comment = ""
            else:
                prev_comment = ""
    elif ext in (".java", ".cs", ".c", ".h", ".cpp", ".hpp", ".js", ".jsx", ".ts", ".tsx", ".go", ".rs", ".kt"):
        brace_depth = 0
        for line in lines:
            stripped = line.strip()
            opens = line.count("{")
            closes = line.count("}")
            if not stripped:
                brace_depth = max(0, brace_depth + opens - closes)
                continue

            is_top_or_member = brace_depth <= 1
            if is_top_or_member:
                if (
                    stripped.startswith(("package ", "import ", "using ", "#include", "#define", "use ", "export ", "pub ", "@", "type ", "interface ", "struct ", "enum ", "trait ", "record ", "class ", "public ", "private ", "protected ", "func ", "fn ", "async ", "function ", "const ", "let "))
                    or (brace_depth == 1 and stripped.endswith(";") and not stripped.startswith(("return ", "throw ", "if ", "for ", "while ")))
                    or (brace_depth == 1 and opens > 0 and "(" in stripped and not stripped.startswith(("if ", "if(", "for ", "for(", "while ", "while(", "switch ", "catch ", "try")))
                ):
                    if opens > closes and "(" in stripped and not re.search(r"\b(class|interface|enum|struct|trait|record|impl)\b", stripped):
                        out.append(re.sub(r"\{.*$", "{ /* ... */ }", line))
                    else:
                        out.append(line)
            elif brace_depth == 1 and stripped == "}":
                out.append(line)

            brace_depth = max(0, brace_depth + opens - closes)
            if brace_depth == 0 and stripped == "}":
                out.append("}")
    else:
        return content, False

    compressed = "\n".join(out).strip()
    # Solo aplicar compresión si realmente ahorra al menos 25% y no quedó vacío
    if not compressed or len(compressed) >= len(content) * 0.75:
        return content, False
    return f"// [CONTRATO COMPACTO — SOLO FIRMAS DE {rel_path}]\n{compressed}", True


def _summarize_python_file_symbols(rel_path: str, content: str) -> str:
    """Resume con AST las clases (con sus columnas/campos) y funciones top-level de un archivo .py."""
    try:
        tree = ast.parse(content)
    except Exception:
        return ""

    items: list[str] = []
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            fields: list[str] = []
            methods: list[str] = []
            for sub in node.body:
                if isinstance(sub, ast.AnnAssign) and isinstance(sub.target, ast.Name):
                    if not sub.target.id.startswith("_"):
                        fields.append(sub.target.id)
                elif isinstance(sub, ast.Assign):
                    for t in sub.targets:
                        if isinstance(t, ast.Name) and not t.id.startswith("_"):
                            fields.append(t.id)
                elif isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    if not sub.name.startswith("_") or sub.name == "__init__":
                        methods.append(f"{sub.name}()")
            parts: list[str] = []
            if fields:
                parts.append("campos=[" + ", ".join(fields[:12]) + "]")
            if methods:
                parts.append("métodos=[" + ", ".join(methods[:6]) + "]")
            detail = f" ({'; '.join(parts)})" if parts else ""
            items.append(f"class {node.name}{detail}")
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if not node.name.startswith("_"):
                args = [a.arg for a in node.args.args[:5] if a.arg not in ("self", "cls")]
                prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
                items.append(f"{prefix} {node.name}({', '.join(args)})")
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id in ("app", "router", "settings", "Base", "engine", "event_bus", "get_db"):
                    items.append(t.id)
    if not items:
        return ""
    return f"- `{rel_path}`: " + " | ".join(items[:10])


def build_workspace_symbol_map(
    workspace_path: str,
    exclude_files: list[str] | None = None,
    max_chars: int = 2400,
) -> str:
    """
    Construye un Mapa Vivo de Contratos ultra compacto (~200-500 tokens) con los símbolos
    reales (clases, columnas ORM, campos Pydantic, funciones/endpoints) del código ya
    construido en el workspace. Se inyecta en cada tarea para prevenir desajustes entre etapas.
    """
    root = Path(workspace_path).expanduser().resolve()
    if not root.exists():
        return ""

    excluded = {f.replace("\\", "/").lstrip("./") for f in (exclude_files or [])}
    code_exts = {".py", ".ts", ".tsx", ".js", ".jsx", ".java", ".go", ".rs", ".cs"}
    lines: list[str] = []

    # Incluir dependencias ya instaladas del proyecto (package.json / requirements.txt) para evitar imports inventados
    pkg_json = root / "package.json"
    if pkg_json.is_file():
        try:
            import json as _json
            pkg_data = _json.loads(pkg_json.read_text(encoding="utf-8", errors="ignore"))
            deps = sorted(list((pkg_data.get("dependencies") or {}).keys()))
            if deps:
                lines.append(f"- `package.json` (dependencias instaladas): {', '.join(deps[:25])}")
        except Exception:
            pass
    req_txt = root / "requirements.txt"
    if req_txt.is_file():
        try:
            reqs = [
                re.split(r"[>=<!~\[\s]", ln.strip())[0]
                for ln in req_txt.read_text(encoding="utf-8", errors="ignore").splitlines()
                if ln.strip() and not ln.strip().startswith("#")
            ]
            reqs = [r for r in dict.fromkeys(reqs) if r]
            if reqs:
                lines.append(f"- `requirements.txt` (dependencias instaladas): {', '.join(reqs[:25])}")
        except Exception:
            pass

    candidates: list[tuple[int, str, Path]] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(
            d for d in dirnames
            if d not in IGNORED_DIRS and not d.startswith(".") and d != "tests"
        )
        for fname in sorted(filenames):
            fpath = Path(dirpath) / fname
            if fpath.suffix.lower() not in code_exts:
                continue
            rel = fpath.relative_to(root).as_posix()
            if rel in excluded or rel.startswith("tests/"):
                continue
            prio = 0 if any(k in rel.lower() for k in ("models", "schemas", "config", "database", "auth", "core")) else 1
            candidates.append((prio, rel, fpath))

    candidates.sort(key=lambda x: (x[0], x[1]))
    total_chars = 0
    for _, rel, fpath in candidates[:25]:
        try:
            content = fpath.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        if fpath.suffix.lower() == ".py":
            summary = _summarize_python_file_symbols(rel, content)
        elif fpath.suffix.lower() in (".ts", ".tsx", ".js", ".jsx"):
            ts_items: list[str] = []
            # Interfaces y clases con sus campos y tipos exactos
            for m_if in re.finditer(
                r"(?:export\s+)?(?:interface|class)\s+([A-Za-z_][A-Za-z0-9_]*)[^{]*\{([^}]{0,1000})\}",
                content,
                re.DOTALL,
            ):
                cname = m_if.group(1)
                body = m_if.group(2)
                typed_fields: list[str] = []
                for m_f in re.finditer(
                    r"^\s*(?:readonly\s+|public\s+|private\s+)?([a-zA-Z_][a-zA-Z0-9_]*\??)\s*:\s*([^;\n{=]{1,36})",
                    body,
                    re.MULTILINE,
                ):
                    fname = m_f.group(1).strip()
                    ftype = m_f.group(2).strip().rstrip(",")
                    typed_fields.append(f"{fname}:{ftype}")
                typed_fields = list(dict.fromkeys(typed_fields))[:10]
                detail = f" ({', '.join(typed_fields)})" if typed_fields else ""
                ts_items.append(f"{cname}{detail}")
            # Funciones exportadas con firma de parámetros
            for m_fn in re.finditer(
                r"^\s*export\s+(?:async\s+)?function\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(([^)\n]{0,80})\)",
                content,
                re.MULTILINE,
            ):
                fn = m_fn.group(1)
                params = re.sub(r"\s+", " ", m_fn.group(2)).strip()
                ts_items.append(f"{fn}({params})")
            # Constantes y tipos exportados
            for m_ct in re.finditer(
                r"^\s*export\s+(?:const|type|enum)\s+([A-Za-z_][A-Za-z0-9_]*)",
                content,
                re.MULTILINE,
            ):
                ct = m_ct.group(1)
                if not any(it.startswith(ct + "(") or it.startswith(ct + " ") or it == ct for it in ts_items):
                    ts_items.append(ct)
            ts_items = ts_items[:12]
            summary = f"- `{rel}`: " + " | ".join(ts_items) if ts_items else ""
        elif fpath.suffix.lower() == ".rs":
            rs_items: list[str] = []
            # pub struct Name { pub field: Type, ... }
            for m_st in re.finditer(
                r"^\s*pub\s+struct\s+([A-Za-z_][A-Za-z0-9_]*)(?:\s*\{([^}]{0,500})\})?",
                content,
                re.MULTILINE,
            ):
                sname = m_st.group(1)
                body = m_st.group(2) or ""
                fields = [
                    f"{mf.group(1)}:{mf.group(2).strip().rstrip(',')}"
                    for mf in re.finditer(r"pub\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*:\s*([^,\n]+)", body)
                ][:8]
                detail = f" ({', '.join(fields)})" if fields else ""
                rs_items.append(f"struct {sname}{detail}")
            # pub enum Name { Variant1, Variant2, ... }
            for m_en in re.finditer(
                r"^\s*pub\s+enum\s+([A-Za-z_][A-Za-z0-9_]*)\s*\{([^}]{0,400})\}",
                content,
                re.MULTILINE,
            ):
                ename, body = m_en.group(1), m_en.group(2)
                variants = [
                    mv.group(1)
                    for mv in re.finditer(r"(?m)^\s*(?:#\[[^\]]+\]\s*)*([A-Z][A-Za-z0-9_]*)", body)
                ][:10]
                detail = f" ({'|'.join(variants)})" if variants else ""
                rs_items.append(f"enum {ename}{detail}")
            # pub fn name(...)
            for m_fn in re.finditer(
                r"^\s*pub\s+(?:async\s+)?fn\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*\(([^)\n]{0,70})\)",
                content,
                re.MULTILINE,
            ):
                fn_name = m_fn.group(1)
                params = re.sub(r"\s+", " ", m_fn.group(2)).strip()
                rs_items.append(f"fn {fn_name}({params})")
            rs_items = rs_items[:14]
            summary = f"- `{rel}`: " + " | ".join(rs_items) if rs_items else ""
        elif fpath.suffix.lower() == ".go":
            go_items: list[str] = []
            for m_gt in re.finditer(r"^\s*type\s+([A-Z][A-Za-z0-9_]*)\s+(struct|interface)\b", content, re.MULTILINE):
                go_items.append(f"{m_gt.group(2)} {m_gt.group(1)}")
            for m_gf in re.finditer(r"^\s*func\s+(?:\([^)]+\)\s+)?([A-Z][A-Za-z0-9_]*)\s*\(([^)\n]{0,60})\)", content, re.MULTILINE):
                go_items.append(f"func {m_gf.group(1)}({re.sub(r'\s+', ' ', m_gf.group(2)).strip()})")
            go_items = list(dict.fromkeys(go_items))[:14]
            summary = f"- `{rel}`: " + " | ".join(go_items) if go_items else ""
        else:
            decls = re.findall(
                r"^\s*(?:export\s+|public\s+|pub\s+)?(?:class|interface|struct|type|func|fn|function)\s+([A-Za-z_][A-Za-z0-9_]*)",
                content,
                re.MULTILINE,
            )
            decls = list(dict.fromkeys(decls))[:10]
            summary = f"- `{rel}`: {', '.join(decls)}" if decls else ""

        if summary:
            if total_chars + len(summary) + 1 > max_chars:
                break
            lines.append(summary)
            total_chars += len(summary) + 1

    return "\n".join(lines)


def build_relative_import_guide(
    workspace_path: str,
    target_files: list[str],
    context_files: list[str],
) -> str:
    """
    Pre-calcula las rutas de import exactas desde cada target_file hacia los archivos
    de contexto existentes del workspace (evita errores de conteo `../` en TS/JS y
    módulos mal escritos en Python/Java para modelos locales 1.5B-7B).
    """
    if not target_files:
        return ""
    root = Path(workspace_path).expanduser().resolve()
    if not root.exists():
        return ""

    primary_target = target_files[0].replace("\\", "/").lstrip("./")
    t_ext = Path(primary_target).suffix.lower()
    t_dir = (root / primary_target).parent

    # Recolectar archivos de contexto existentes + módulos clave del proyecto
    candidates: list[str] = []
    for f in context_files or []:
        norm = f.replace("\\", "/").lstrip("./")
        if norm and norm != primary_target and (root / norm).is_file() and norm not in candidates:
            candidates.append(norm)

    if t_ext in (".ts", ".tsx", ".js", ".jsx"):
        for extra in ("shared/types.ts", "backend/src/store.ts", "backend/src/auth.ts", "backend/src/app.ts", "backend/src/config.ts", "frontend/src/api.ts"):
            if extra != primary_target and (root / extra).is_file() and extra not in candidates:
                candidates.append(extra)
        if not candidates:
            return ""
        pairs: list[str] = []
        for c in candidates[:10]:
            c_ext = Path(c).suffix.lower()
            if c_ext not in (".ts", ".tsx", ".js", ".jsx"):
                continue
            rel = os.path.relpath(root / c, t_dir).replace("\\", "/")
            rel_no_ext = re.sub(r"\.(?:tsx?|jsx?)$", "", rel)
            if not rel_no_ext.startswith("."):
                rel_no_ext = "./" + rel_no_ext
            pairs.append(f"`{c}` -> `'{rel_no_ext}'`")
        if pairs:
            return f"RUTAS DE IMPORT RELATIVAS EXACTAS desde `{primary_target}`: " + " | ".join(pairs)

    elif t_ext == ".py":
        if not candidates:
            return ""
        mods: list[str] = []
        for c in candidates[:10]:
            if c.endswith(".py") and not c.startswith("tests/"):
                mod = c[:-3].replace("/", ".")
                if mod.endswith(".__init__"):
                    mod = mod[: -len(".__init__")]
                mods.append(f"`{c}` -> `from {mod} import ...`")
        if mods:
            return f"IMPORTS DE MÓDULOS PYTHON desde `{primary_target}`: " + " | ".join(mods)

    return ""


def get_language_strict_rules(workspace_path: str, target_files: list[str]) -> str:
    """Devuelve una mini-guía compacta (~45-65 tokens) con reglas estrictas del lenguaje objetivo."""
    root = Path(workspace_path).expanduser().resolve()
    exts = {Path(f).suffix.lower() for f in (target_files or [])}

    if exts & {".ts", ".tsx"} or (root / "tsconfig.json").exists():
        return (
            "REGLAS ESTRICTAS TYPESCRIPT (`strict: true`): "
            "1) Usa las rutas de import relativas exactas indicadas arriba (no inventes niveles `../`); "
            "2) `zod` se importa como `import { z } from 'zod'` (nunca `body`/`check`); "
            "3) En `catch (err)`, usa `err instanceof Error ? err.message : String(err)` (evita TS18046); "
            "4) Tipa todos los parámetros de callbacks (evita TS7006 implicit any); "
            "5) Usa solo librerías listadas en `package.json`."
        )
    if ".py" in exts:
        return (
            "REGLAS ESTRICTAS PYTHON: "
            "1) Importa explícitamente TODOS los símbolos que uses dentro de funciones (evita NameError); "
            "2) En Pydantic v2 usa `from pydantic_settings import BaseSettings` y `ConfigDict(from_attributes=True)`; "
            "3) En SQLAlchemy async usa `lazy='selectin'` en `relationship(...)`; "
            "4) Usa solo paquetes instalados en `requirements.txt`."
        )
    if ".go" in exts or (root / "go.mod").exists():
        return (
            "REGLAS ESTRICTAS GO: "
            "1) No dejes ningún import ni variable local sin usar (`go build` falla); "
            "2) Verifica todos los errores (`if err != nil`) y respeta exactamente las firmas/tipos exportados."
        )
    if ".rs" in exts or ".ron" in exts or (root / "Cargo.toml").exists():
        cargo_txt = ""
        if (root / "Cargo.toml").is_file():
            try:
                cargo_txt = (root / "Cargo.toml").read_text(encoding="utf-8", errors="ignore").lower()
            except Exception:
                cargo_txt = ""
        bevy_hint = ""
        if "bevy" in cargo_txt:
            bevy_hint = (
                " 5) CHEATSHEET BEVY 0.15 (OBLIGATORIO): usa `Button`+`Node` (NUNCA `ButtonBundle`/`Style`), "
                "`Text::new(...)` (NUNCA `TextBundle`), `Mesh3d`+`MeshMaterial3d` (NUNCA `PbrBundle`), "
                "`Camera3d::default()` (NUNCA `Camera3dBundle`), `iter_combinations_mut()` con `while let Some([a, b]) = iter.fetch_next()` (NO `for`), "
                "`StandardMaterial.base_color_texture` (NO `texture`), `Condition::or(...)` (NO `.or_else`), "
                "y en tests headless `MinimalPlugins` + `bevy::state::app::StatesPlugin` + `NextState<AppState>`."
            )
        return (
            "REGLAS ESTRICTAS RUST/RON: "
            "1) Incluye todos los `use` necesarios y `#[derive(Debug, Clone, ...)]` cuando corresponda; "
            "2) Evita préstamos mutables simultáneos y alinea tipos `Result<T, E>` antes de usar `?`; "
            "3) Reutiliza EXACTAMENTE las variantes de `enum` y campos de `struct` listados en el Mapa de Contratos; "
            "4) En RON 0.8 (`ron::from_str`): `Vec<T>` usa `[...]`, arrays fijos `[f32; N]` y tuplas usan `(...)` (NO `[...]`), y structs usan `(campo: valor, ...)`."
            + bevy_hint
        )
    if ".java" in exts:
        return (
            "REGLAS ESTRICTAS JAVA: "
            "1) Declara el `package` exacto de la carpeta e importa explícitamente todas las clases/anotaciones; "
            "2) Respeta `jakarta.*` vs `javax.*` según las dependencias existentes del proyecto."
        )
    return ""


def read_context_files(
    workspace_path: str,
    rel_paths: list[str],
    max_chars_per_file: int = 12000,
    target_files: list[str] | None = None,
    compress_readonly: bool = True,
) -> Tuple[str, list[dict]]:
    chunks: list[str] = []
    meta: list[dict] = []
    target_set = {t.strip().lstrip("./") for t in (target_files or []) if t.strip()}

    for rel in rel_paths:
        rel_clean = rel.strip()
        if not rel_clean:
            continue
        try:
            full_path = safe_resolve(workspace_path, rel_clean)
        except ValueError:
            continue

        if not full_path.exists() or not full_path.is_file():
            meta.append({"path": rel_clean, "exists": False, "tokens": 0, "compressed": False, "saved_tokens": 0})
            continue

        try:
            content = full_path.read_text(encoding="utf-8", errors="replace")
        except Exception:
            continue

        orig_tokens = estimate_tokens(content)
        is_target = rel_clean.lstrip("./") in target_set
        compressed = False
        saved_tokens = 0

        if compress_readonly and not is_target:
            compact, did_compress = extract_file_contract(rel_clean, content)
            if did_compress:
                content = compact
                compressed = True
                saved_tokens = max(0, orig_tokens - estimate_tokens(content))

        truncated = False
        if len(content) > max_chars_per_file:
            content = content[:max_chars_per_file] + "\n... [archivo truncado para proteger la VRAM]"
            truncated = True

        tokens = estimate_tokens(content)
        meta.append(
            {
                "path": rel_clean,
                "exists": True,
                "tokens": tokens,
                "truncated": truncated,
                "compressed": compressed,
                "saved_tokens": saved_tokens,
            }
        )
        chunks.append(f"<<<CONTEXT_FILE: {rel_clean}>>>\n{content}\n<<<END_CONTEXT_FILE>>>")

    return "\n\n".join(chunks), meta


def make_unified_diff(workspace_path: str, rel_path: str, new_content: str) -> Tuple[str, bool]:
    full_path = safe_resolve(workspace_path, rel_path)
    is_new = not full_path.exists()
    old_lines: list[str] = []
    if not is_new:
        old_text = full_path.read_text(encoding="utf-8", errors="replace")
        old_lines = old_text.splitlines(keepends=True)

    new_lines = new_content.splitlines(keepends=True)
    if new_lines and not new_lines[-1].endswith("\n"):
        new_lines[-1] += "\n"
    if old_lines and not old_lines[-1].endswith("\n"):
        old_lines[-1] += "\n"

    diff_lines = list(
        difflib.unified_diff(
            old_lines,
            new_lines,
            fromfile=f"a/{rel_path}" if not is_new else "/dev/null",
            tofile=f"b/{rel_path}",
            n=3,
        )
    )
    return "".join(diff_lines), is_new


def extract_file_proposals(
    raw_output: str,
    workspace_path: str,
    default_target_files: list[str] | None = None,
) -> list[FileProposal]:
    """Extrae bloques de archivo del texto generado por Ollama o Gemini."""
    extracted: dict[str, str] = {}

    # 1) Formato preferido: <<<FILE: ruta>>> ... <<<END_FILE>>> (tolera 2 o 3 </>, <<<END_CONTEXT_FILE>>> o <<<END>>>)
    pattern_strict = re.compile(
        r"<{2,3}(?:FILE|CONTEXT_FILE):\s*([^\n>]+?)\s*>{2,3}\s*\n(.*?)\n?(?:<{2,3}END(?:_(?:FILE|CONTEXT_FILE))?>{1,3}|(?=<{2,3}(?:FILE|CONTEXT_FILE):)|\Z)",
        re.DOTALL,
    )
    for match in pattern_strict.finditer(raw_output):
        rel_path = match.group(1).strip().strip("`\"'")
        content = match.group(2).strip("\r")
        is_markdown = rel_path.lower().endswith((".md", ".mdx", ".markdown"))
        if content.lstrip().startswith("```"):
            content = re.sub(r"^\s*```[a-zA-Z0-9_+-]*\n", "", content)
        # Limpiar cualquier marcador de cierre mal formado que el modelo haya dejado al final
        content = re.sub(r"\n?\s*<{2,3}\s*END[A-Z_]*\s*>{1,3}\s*$", "", content, flags=re.IGNORECASE)
        # Limpiar posible resumen final si el modelo olvidó la etiqueta de cierre
        content = re.sub(r"\n+(?:Resumen|Summary):[\s\S]*$", "", content, flags=re.IGNORECASE).rstrip()
        # En archivos de código (no Markdown), eliminar cercas ``` huérfanas al final
        if not is_markdown:
            content = re.sub(r"(?:\n\s*```[a-zA-Z0-9_+-]*\s*)+$", "", content).rstrip()
        if rel_path and content:
            extracted[rel_path] = content

    # 2) Fallback: bloques ```lang:ruta o encabezado con ruta justo antes del ```
    if not extracted:
        pattern_fence_path = re.compile(
            r"(?:(?:#{1,4}\s*`?([a-zA-Z0-9_./-]+\.[a-zA-Z0-9]+)`?|"
            r"\*\*`?([a-zA-Z0-9_./-]+\.[a-zA-Z0-9]+)`?\*\*|"
            r"(?:Archivo|File):\s*`?([a-zA-Z0-9_./-]+\.[a-zA-Z0-9]+)`?)\s*\n+)?"
            r"```([a-zA-Z0-9_+-]*)(?::([^\n`]+))?\n(.*?)```",
            re.DOTALL,
        )
        unnamed_blocks: list[str] = []
        for match in pattern_fence_path.finditer(raw_output):
            path_candidate = (
                match.group(5)
                or match.group(1)
                or match.group(2)
                or match.group(3)
            )
            code = match.group(6)
            if path_candidate:
                rel_path = path_candidate.strip().strip("`\"'")
                extracted[rel_path] = code
            else:
                # Revisar primera línea por comentario tipo `# path/to/file.py` o `// path/to/file.js`
                first_line = code.splitlines()[0].strip() if code.splitlines() else ""
                m_comment = re.match(
                    r"^(?:#|//|<!--)\s*(?:file:\s*)?([a-zA-Z0-9_./-]+\.[a-zA-Z0-9]+)\s*(?:-->)?$",
                    first_line,
                    re.IGNORECASE,
                )
                if m_comment:
                    extracted[m_comment.group(1).strip()] = code
                else:
                    unnamed_blocks.append(code)

        # Si el modelo devolvió un solo bloque sin nombre y la tarea tiene exactamente 1 target_file
        if not extracted and len(unnamed_blocks) == 1 and default_target_files and len(default_target_files) == 1:
            extracted[default_target_files[0]] = unnamed_blocks[0]

    proposals: list[FileProposal] = []
    for rel_path, content in extracted.items():
        try:
            diff_text, is_new = make_unified_diff(workspace_path, rel_path, content)
            proposals.append(
                FileProposal(
                    path=rel_path,
                    content=content,
                    diff=diff_text,
                    is_new=is_new,
                )
            )
        except ValueError:
            continue

    return proposals


def snapshot_files(workspace_path: str, rel_paths: list[str]) -> dict[str, str | None]:
    """Guarda el estado previo de archivos antes de aplicar cambios (None = no existía)."""
    snap: dict[str, str | None] = {}
    for rel in rel_paths:
        try:
            target = safe_resolve(workspace_path, rel)
            if target.exists() and target.is_file():
                snap[rel] = target.read_text(encoding="utf-8", errors="replace")
            else:
                snap[rel] = None
        except ValueError:
            continue
    return snap


def restore_files(workspace_path: str, snapshot: dict[str, str | None]) -> None:
    """Revierte archivos a su estado previo si la compilación/pruebas fallan."""
    for rel, old_content in snapshot.items():
        try:
            target = safe_resolve(workspace_path, rel)
            if old_content is None:
                if target.exists():
                    target.unlink()
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(old_content, encoding="utf-8")
        except Exception:
            continue


def apply_file_proposals(workspace_path: str, proposals: list[FileProposal]) -> list[str]:
    root = Path(workspace_path).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    written: list[str] = []

    for prop in proposals:
        target = safe_resolve(workspace_path, prop.path)
        target.parent.mkdir(parents=True, exist_ok=True)
        text = prop.content
        if text and not text.endswith("\n"):
            text += "\n"
        target.write_text(text, encoding="utf-8")
        written.append(prop.path)

    return written
