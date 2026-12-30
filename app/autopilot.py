from __future__ import annotations

import ast
import asyncio
import builtins
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

from app.activity_log import activity_log
from app.gemini_planner import LOCAL_WORKER_SYSTEM_PROMPT, GeminiPlanner
from app.github_scrum import (
    append_closes_issue_to_commit,
    claim_github_issue,
    release_github_issue,
)
from app.git_verifier import (
    ai_verify_and_generate_commit,
    detect_toolchain_health,
    execute_git_commit,
    get_git_diff_summary,
    get_git_status,
    run_verify_command,
)
from app.models import Project, Task, utc_now_iso
from app.ollama_client import OllamaClient, compute_effective_num_ctx
from app.storage import Storage
from app.workspace import (
    apply_file_proposals,
    build_workspace_symbol_map,
    extract_file_proposals,
    restore_files,
    snapshot_files,
)


@dataclass
class AutopilotState:
    project_id: str
    running: bool = False
    stop_requested: bool = False
    current_task_id: str = ""
    current_task_title: str = ""
    completed_in_run: int = 0
    total_to_run: int = 0
    last_message: str = ""
    live_output: str = ""
    task_handle: Optional[asyncio.Task] = field(default=None, repr=False)

    def to_dict(self) -> dict:
        return {
            "project_id": self.project_id,
            "running": self.running,
            "stop_requested": self.stop_requested,
            "current_task_id": self.current_task_id,
            "current_task_title": self.current_task_title,
            "completed_in_run": self.completed_in_run,
            "total_to_run": self.total_to_run,
            "last_message": self.last_message,
            "live_output": self.live_output[-12000:] if self.live_output else "",
        }


def _find_symbol_file_by_ext(workspace_path: str, symbol: str, exts: tuple[str, ...], pattern_tpl: str) -> Optional[str]:
    """Busca en el workspace un archivo con las extensiones dadas que defina un símbolo/tipo."""
    ws = Path(workspace_path).expanduser().resolve()
    ignore_dirs = {".git", "node_modules", "dist", "target", ".venv", "__pycache__", "tests"}
    pat = re.compile(pattern_tpl.format(sym=re.escape(symbol)))
    for ext in exts:
        for path in ws.rglob(ext):
            if any(part in ignore_dirs for part in path.relative_to(ws).parts):
                continue
            try:
                txt = path.read_text(encoding="utf-8", errors="ignore")
            except Exception:
                continue
            if pat.search(txt):
                return path.relative_to(ws).as_posix()
    return None


def _find_ts_exported_func_file(workspace_path: str, func_name: str) -> Optional[str]:
    """Busca en el workspace qué archivo .ts/.tsx exporta `function <func_name>` o `const <func_name>`."""
    ws = Path(workspace_path).expanduser().resolve()
    ignore_dirs = {".git", "node_modules", "dist", ".venv", "__pycache__", "tests"}
    pat = re.compile(rf"export\s+(?:async\s+)?(?:function|const)\s+{re.escape(func_name)}\b")
    for ext in ("*.ts", "*.tsx"):
        for path in ws.rglob(ext):
            if any(part in ignore_dirs for part in path.relative_to(ws).parts):
                continue
            try:
                txt = path.read_text(encoding="utf-8", errors="ignore")
            except Exception:
                continue
            if pat.search(txt):
                return path.relative_to(ws).as_posix()
    return None


def _find_ts_type_file(workspace_path: str, type_name: str) -> Optional[str]:
    """Busca en el workspace qué archivo .ts/.tsx define `interface|type|class <type_name>`."""
    ws = Path(workspace_path).expanduser().resolve()
    ignore_dirs = {".git", "node_modules", "dist", ".venv", "__pycache__", "tests"}
    pat = re.compile(rf"\b(?:interface|type|class)\s+{re.escape(type_name)}\b")
    candidates: list[str] = []
    for ext in ("*.ts", "*.tsx"):
        for path in ws.rglob(ext):
            if any(part in ignore_dirs for part in path.relative_to(ws).parts):
                continue
            try:
                txt = path.read_text(encoding="utf-8", errors="ignore")
            except Exception:
                continue
            if pat.search(txt):
                candidates.append(path.relative_to(ws).as_posix())
    if not candidates:
        return None
    candidates.sort(key=lambda r: (0 if ("types" in r or "shared" in r or "models" in r) else 1, len(r)))
    return candidates[0]


def _find_python_table_file(workspace_path: str, table_name: str) -> Optional[str]:
    """Busca en el workspace qué archivo .py define `__tablename__ = '<table_name>'`."""
    ws = Path(workspace_path).expanduser().resolve()
    ignore_dirs = {".git", ".venv", "venv", "__pycache__", "node_modules", ".pytest_cache", "tests"}
    tbl_re = re.compile(rf"__tablename__\s*=\s*['\"]{re.escape(table_name)}['\"]")
    for path in ws.rglob("*.py"):
        if any(part in ignore_dirs for part in path.relative_to(ws).parts):
            continue
        try:
            txt = path.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        if tbl_re.search(txt):
            return path.relative_to(ws).as_posix()
    return None


def _find_python_class_file(workspace_path: str, class_name: str) -> Optional[str]:
    """Busca en el workspace qué archivo .py (fuera de tests/.venv) define `class <class_name>`."""
    ws = Path(workspace_path).expanduser().resolve()
    ignore_dirs = {".git", ".venv", "venv", "__pycache__", "node_modules", ".pytest_cache", "tests"}
    class_re = re.compile(rf"^\s*class\s+{re.escape(class_name)}\b", re.MULTILINE)
    candidates: list[str] = []
    for path in ws.rglob("*.py"):
        if any(part in ignore_dirs for part in path.relative_to(ws).parts):
            continue
        try:
            txt = path.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        if class_re.search(txt):
            rel = path.relative_to(ws).as_posix()
            candidates.append(rel)
    if not candidates:
        return None
    candidates.sort(key=lambda r: (0 if ("models" in r or "schemas" in r) else 1, len(r)))
    return candidates[0]


def _extract_consumer_file_from_traceback(error_output: str, workspace_path: str, exclude_rel: str) -> Optional[str]:
    """Identifica el archivo del workspace que consumió el símbolo roto en el traceback."""
    ws = Path(workspace_path).expanduser().resolve()
    text = error_output or ""
    matches: list[str] = []
    for m in re.finditer(r"(?:^|\n)\s*([a-zA-Z0-9_./-]+\.py):\d+:", text):
        rel = m.group(1).strip().lstrip("./")
        if rel != exclude_rel and (ws / rel).is_file():
            matches.append(rel)
    for m in re.finditer(r'File\s+"([^"]+\.py)"', text):
        p = Path(m.group(1))
        try:
            rel = p.resolve().relative_to(ws).as_posix()
            if rel != exclude_rel and not rel.startswith(".venv/"):
                matches.append(rel)
        except Exception:
            pass
    for rel in reversed(matches):
        if not rel.startswith("tests/"):
            return rel
    return matches[-1] if matches else None


def _detect_cross_file_mismatch(
    error_output: str,
    workspace_path: str,
    target_files: list[str],
    project_spec: str = "",
) -> Optional[dict]:
    """
    Detecta desajustes de contrato entre archivos del mismo workspace cuando el archivo origen
    (ej. app/models.py o app/schemas.py) NO está dentro de `target_files` de la tarea actual.
    Soporta AttributeError, TypeError de kwargs ORM/Pydantic e ImportError entre módulos internos.
    """
    text = error_output or ""
    targets_norm = {t.replace("\\", "/").lstrip("./") for t in (target_files or [])}
    ws = Path(workspace_path).expanduser().resolve()

    # 1) AttributeError: type object 'User' has no attribute 'email' / 'User' object has no attribute 'email'
    m_attr = re.search(
        r"AttributeError:\s+(?:type object\s+)?['\"]([A-Za-z_][A-Za-z0-9_]*)['\"]\s+(?:object\s+)?has no attribute\s+['\"]([A-Za-z_][A-Za-z0-9_]*)['\"]",
        text,
    )
    if m_attr:
        cls_name, attr_name = m_attr.group(1), m_attr.group(2)
        src_rel = _find_python_class_file(workspace_path, cls_name)
        if src_rel and src_rel not in targets_norm:
            consumer_rel = _extract_consumer_file_from_traceback(text, workspace_path, src_rel)
            return {
                "kind": "missing_attribute",
                "source_file": src_rel,
                "consumer_file": consumer_rel or "",
                "symbol": cls_name,
                "missing_member": attr_name,
            }

    # 2) TypeError: 'hashed_password' is an invalid keyword argument for User (SQLAlchemy)
    #    o User() got an unexpected keyword argument 'hashed_password'
    m_kw1 = re.search(
        r"TypeError:\s+['\"]([A-Za-z_][A-Za-z0-9_]*)['\"]\s+is an invalid keyword argument for\s+([A-Za-z_][A-Za-z0-9_]*)",
        text,
    )
    m_kw2 = re.search(
        r"TypeError:\s+([A-Za-z_][A-Za-z0-9_]*)\(\)\s+got an unexpected keyword argument\s+['\"]([A-Za-z_][A-Za-z0-9_]*)['\"]",
        text,
    )
    if m_kw1 or m_kw2:
        if m_kw1:
            attr_name, cls_name = m_kw1.group(1), m_kw1.group(2)
        else:
            cls_name, attr_name = m_kw2.group(1), m_kw2.group(2)
        src_rel = _find_python_class_file(workspace_path, cls_name)
        if src_rel and src_rel not in targets_norm:
            consumer_rel = _extract_consumer_file_from_traceback(text, workspace_path, src_rel)
            return {
                "kind": "invalid_kwarg",
                "source_file": src_rel,
                "consumer_file": consumer_rel or "",
                "symbol": cls_name,
                "missing_member": attr_name,
            }

    # 3) ImportError: cannot import name 'X' from 'app.Y' (/abs/path/app/Y.py)
    m_imp = re.search(
        r"ImportError:\s+cannot import name\s+['\"]([^'\"]+)['\"]\s+from\s+['\"]([^'\"]+)['\"](?:\s*\(([^)]+)\))?",
        text,
    )
    if m_imp:
        sym, mod_name, fpath = m_imp.group(1), m_imp.group(2), m_imp.group(3)
        src_path = Path(fpath).resolve() if (fpath and Path(fpath).exists()) else (ws / (mod_name.replace(".", "/") + ".py"))
        if src_path.exists():
            try:
                src_rel = src_path.resolve().relative_to(ws).as_posix()
            except ValueError:
                src_rel = ""
            if src_rel and src_rel not in targets_norm and not src_rel.startswith(".venv/"):
                consumer_rel = _extract_consumer_file_from_traceback(text, workspace_path, src_rel)
                if (consumer_rel and consumer_rel not in targets_norm) or any(k in src_rel for k in ("models.py", "schemas.py")):
                    return {
                        "kind": "missing_import",
                        "source_file": src_rel,
                        "consumer_file": consumer_rel or "",
                        "symbol": mod_name,
                        "missing_member": sym,
                    }

    # 4) SQLAlchemy InvalidRequestError: Mapper 'Mapper[Monitor(monitors)]' has no property 'incidents'
    m_sqla = re.search(
        r"InvalidRequestError:\s+Mapper\s+['\"]Mapper\[([A-Za-z_][A-Za-z0-9_]*)\([^)]*\)\]['\"]\s+has no property\s+['\"]([A-Za-z_][A-Za-z0-9_]*)['\"]",
        text,
    )
    if m_sqla:
        cls_name, prop_name = m_sqla.group(1), m_sqla.group(2)
        src_rel = _find_python_class_file(workspace_path, cls_name)
        if src_rel and src_rel not in targets_norm:
            consumer_rel = _extract_consumer_file_from_traceback(text, workspace_path, src_rel)
            return {
                "kind": "orm_mapper_property",
                "source_file": src_rel,
                "consumer_file": consumer_rel or "",
                "symbol": cls_name,
                "missing_member": prop_name,
            }

    # 5) Error de esquema SQL o aislamiento en tests (ProgrammingError / OperationalError en Postgres o SQLite/aiosqlite)
    if (
        re.search(r"(?:ProgrammingError|OperationalError|UndefinedColumn|no such column|no such table)", text)
        and ("[SQL:" in text or "psycopg" in text or "sqlite" in text.lower())
    ):
        conftest_rel = "tests/conftest.py"
        if conftest_rel not in targets_norm and (ws / conftest_rel).is_file():
            consumer_rel = _extract_consumer_file_from_traceback(text, workspace_path, conftest_rel)
            is_sqlite_err = ("aiosqlite" in text.lower() or "sqlite" in text.lower()) and "psycopg" not in text.lower()
            if is_sqlite_err:
                hint_msg = (
                    "OperationalError en SQLite/aiosqlite (`no such table`): un servicio (ej. `app.services.checker`) "
                    "usa `AsyncSessionLocal` o `SessionLocal` ligado al `engine` antiguo sin `StaticPool`, abriendo una "
                    "BD `:memory:` vacía distinta. Solución obligatoria en `tests/conftest.py`: "
                    "1) Además de parchear `db_module.engine`, `checker_module.engine` y `main_module.engine`, "
                    "parchea TAMBIÉN `db_module.AsyncSessionLocal = TestingSessionLocal` y "
                    "`checker_module.AsyncSessionLocal = TestingSessionLocal` (y cualquier módulo en `sys.modules` que tenga `AsyncSessionLocal` o `SessionLocal`); "
                    "2) Mantén `client` en `scope='function'` y `Base.metadata.create_all` antes de cada test."
                )
            else:
                hint_msg = (
                    "BD aislada 100% en memoria sin tocar PostgreSQL/MySQL real: "
                    "1) Fija `os.environ['DATABASE_URL'] = 'sqlite+aiosqlite:///:memory:'` ANTES de importar cualquier módulo `app.*`; "
                    "2) Crea el async engine con `StaticPool` y sobreescribe `app.database.engine = engine`, `app.main.engine = engine` "
                    "(referencia usada por lifespan(app)) y cualquier servicio que importe `engine` (ej. `app.services.checker.engine = engine`); "
                    "3) Registra `app.dependency_overrides[get_db] = override_get_db` y ejecuta `drop_all`/`create_all`."
                )
            return {
                "kind": "test_db_schema",
                "source_file": conftest_rel,
                "consumer_file": consumer_rel or "",
                "symbol": "conftest.py",
                "missing_member": hint_msg,
            }

    # 6) Error al cargar tests/conftest.py (NameError, ImportError, SyntaxError dentro de conftest.py)
    if "conftest.py" in text:
        conftest_rel = "tests/conftest.py"
        if conftest_rel not in targets_norm and (ws / conftest_rel).is_file():
            m_err = re.search(r"((?:NameError|ImportError|AttributeError|SyntaxError|TypeError):[^\n]+)", text)
            detail = m_err.group(1).strip() if m_err else "error al cargar tests/conftest.py"
            return {
                "kind": "conftest_error",
                "source_file": conftest_rel,
                "consumer_file": "",
                "symbol": "conftest.py",
                "missing_member": detail,
            }

    # 7) IntegrityError por restricción NOT NULL en SQLite o PostgreSQL (ej. users.username)
    if "IntegrityError" in text:
        m_nn1 = re.search(r"([a-zA-Z_][a-zA-Z0-9_]*)\.([a-zA-Z_][a-zA-Z0-9_]*)\s*\n\s*E\s+\[SQL:\s*INSERT INTO", text)
        m_nn2 = re.search(r"NOT NULL constraint failed:\s*([a-zA-Z_][a-zA-Z0-9_]*)\.([a-zA-Z_][a-zA-Z0-9_]*)", text)
        m_nn3 = re.search(r'null value in column\s+"([^"]+)"\s+of relation\s+"([^"]+)"', text)
        tbl_name, col_name = "", ""
        if m_nn2:
            tbl_name, col_name = m_nn2.group(1), m_nn2.group(2)
        elif m_nn3:
            col_name, tbl_name = m_nn3.group(1), m_nn3.group(2)
        elif m_nn1:
            tbl_name, col_name = m_nn1.group(1), m_nn1.group(2)
        if tbl_name and col_name:
            src_rel = _find_python_table_file(workspace_path, tbl_name)
            if src_rel and src_rel not in targets_norm:
                consumer_rel = _extract_consumer_file_from_traceback(text, workspace_path, src_rel)
                return {
                    "kind": "orm_not_null_constraint",
                    "source_file": src_rel,
                    "consumer_file": consumer_rel or "",
                    "symbol": tbl_name,
                    "missing_member": f"columna `{col_name}` debe permitir NULL (nullable=True) o tener default",
                }

    # 8) FastAPI ResponseValidationError / SQLAlchemy Async MissingGreenlet (xd2s) en relaciones lazy
    if "ResponseValidationError" in text or "MissingGreenlet" in text or "sqlalche.me/e/21/xd2s" in text:
        consumer_rel = _extract_consumer_file_from_traceback(text, workspace_path, "app/models.py")
        if "xd2s" in text or "MissingGreenlet" in text:
            models_rel = "app/models.py"
            if models_rel not in targets_norm and (ws / models_rel).is_file():
                return {
                    "kind": "sqlalchemy_async_lazy",
                    "source_file": models_rel,
                    "consumer_file": consumer_rel or "",
                    "symbol": "relationship",
                    "missing_member": "lazy='selectin' en todas las relationship(...) para evitar MissingGreenlet (xd2s) en FastAPI async",
                }
        elif consumer_rel and consumer_rel not in targets_norm:
            return {
                "kind": "response_validation_error",
                "source_file": consumer_rel,
                "consumer_file": "",
                "symbol": consumer_rel,
                "missing_member": "formato de respuesta compatible con response_model (ResponseValidationError)",
            }

    # 9) Error de runtime genérico (NameError / UnboundLocalError) en un archivo de aplicación fuera de target_files
    m_rt = re.search(r"((?:NameError|UnboundLocalError):\s*[^\n]+)", text)
    if m_rt:
        culprit_rel = _extract_consumer_file_from_traceback(text, workspace_path, "")
        if (
            culprit_rel
            and culprit_rel not in targets_norm
            and not culprit_rel.startswith("tests/")
            and (ws / culprit_rel).is_file()
        ):
            return {
                "kind": "runtime_app_error",
                "source_file": culprit_rel,
                "consumer_file": "",
                "symbol": culprit_rel,
                "missing_member": m_rt.group(1).strip(),
            }

    # 10) TypeScript TS2305 / TS2614: Module '"..."' has no exported member 'X'
    m_ts_exp = re.search(
        r"([a-zA-Z0-9_./-]+\.tsx?)\(\d+,\d+\):\s*error\s+TS(?:2305|2614):\s*Module\s+['\"]([^'\"]+)['\"]\s+has no exported member\s+['\"]([A-Za-z_][A-Za-z0-9_]*)['\"]",
        text,
    )
    if m_ts_exp:
        consumer_rel, mod_spec, missing_sym = m_ts_exp.group(1).lstrip("./"), m_ts_exp.group(2).strip("'\""), m_ts_exp.group(3)
        if mod_spec.startswith("."):
            base_dir = (ws / consumer_rel).parent
            for suffix in (".ts", ".tsx", "/index.ts", "/index.tsx", ""):
                cand = (base_dir / (mod_spec.removesuffix(".js") + suffix)).resolve()
                if cand.is_file():
                    try:
                        src_rel = cand.relative_to(ws).as_posix()
                    except ValueError:
                        src_rel = ""
                    if src_rel and src_rel not in targets_norm:
                        return {
                            "kind": "ts_missing_export",
                            "source_file": src_rel,
                            "consumer_file": consumer_rel,
                            "symbol": src_rel,
                            "missing_member": f"exportar `{missing_sym}` (TS2305)",
                        }
                    break

    # 11) TypeScript TS2339: Property 'X' does not exist on type 'Y'
    m_ts_prop = re.search(
        r"([a-zA-Z0-9_./-]+\.tsx?)\(\d+,\d+\):\s*error\s+TS2339:\s*Property\s+['\"]([A-Za-z_][A-Za-z0-9_]*)['\"]\s+does not exist on type\s+['\"]([A-Za-z_][A-Za-z0-9_]*)['\"]",
        text,
    )
    if m_ts_prop:
        consumer_rel, prop_name, type_name = m_ts_prop.group(1).lstrip("./"), m_ts_prop.group(2), m_ts_prop.group(3)
        src_rel = _find_ts_type_file(workspace_path, type_name)
        if src_rel and src_rel not in targets_norm:
            return {
                "kind": "ts_missing_property",
                "source_file": src_rel,
                "consumer_file": consumer_rel,
                "symbol": type_name,
                "missing_member": f"propiedad `{prop_name}` en tipo `{type_name}` (TS2339)",
            }

    # 12) TypeScript TS2345: Argument of type 'X' is not assignable to parameter of type 'Y'
    m_ts_arg = re.search(
        r"([a-zA-Z0-9_./-]+\.tsx?)\((\d+),\d+\):\s*error\s+TS2345:\s*Argument of type\s+['\"]([^'\"]+)['\"]\s+is not assignable to parameter of type\s+['\"]([^'\"]+)['\"]",
        text,
    )
    if m_ts_arg:
        consumer_rel, line_no_s, given_t, expected_t = (
            m_ts_arg.group(1).lstrip("./"),
            m_ts_arg.group(2),
            m_ts_arg.group(3),
            m_ts_arg.group(4),
        )
        cons_path = ws / consumer_rel
        if cons_path.is_file():
            try:
                lines = cons_path.read_text(encoding="utf-8", errors="ignore").splitlines()
                line_idx = max(0, int(line_no_s) - 1)
                src_line = lines[line_idx] if line_idx < len(lines) else ""
                for fn_call in re.findall(r"\b([a-zA-Z_][a-zA-Z0-9_]*)\s*\(", src_line):
                    src_rel = _find_ts_exported_func_file(workspace_path, fn_call)
                    if src_rel and src_rel not in targets_norm:
                        return {
                            "kind": "ts_arg_type_mismatch",
                            "source_file": src_rel,
                            "consumer_file": consumer_rel,
                            "symbol": fn_call,
                            "missing_member": f"aceptar parámetro de tipo `{given_t}` (en vez de `{expected_t}`) acorde a shared/types.ts (TS2345)",
                        }
            except Exception:
                pass

    # 13) TypeScript TS2307: Cannot find module './ruta/local' (módulo relativo del workspace que falta crear)
    m_ts_mod = re.search(
        r"([a-zA-Z0-9_./-]+\.tsx?)\(\d+,\d+\):\s*error\s+TS2307:\s*Cannot find module\s+['\"](\.[^'\"]+)['\"]",
        text,
    )
    if m_ts_mod:
        consumer_rel, rel_spec = m_ts_mod.group(1).lstrip("./"), m_ts_mod.group(2).strip()
        base_dir = (ws / consumer_rel).parent
        clean_spec = rel_spec.removesuffix(".js").removesuffix(".ts").removesuffix(".tsx")
        base_name = Path(clean_spec).name
        # Respetar .tsx para componentes React importados desde archivos .tsx
        preferred_ext = ".tsx" if (consumer_rel.endswith(".tsx") and base_name[:1].isupper()) else ".ts"
        cand = (base_dir / (clean_spec + preferred_ext)).resolve()
        try:
            src_rel = cand.relative_to(ws).as_posix()
        except ValueError:
            src_rel = ""
        if src_rel and src_rel not in targets_norm and not cand.exists():
            # Anti-alucinación: solo auto-crear un módulo local si fue pedido en la especificación
            spec_lower = (project_spec or "").lower()
            stem_hint = clean_spec.lstrip("./").lower()
            if src_rel.lower() in spec_lower or (len(stem_hint) >= 4 and stem_hint in spec_lower):
                return {
                    "kind": "ts_missing_local_module",
                    "source_file": src_rel,
                    "consumer_file": consumer_rel,
                    "symbol": src_rel,
                    "missing_member": f"crear módulo local faltante `{src_rel}` importado por `{consumer_rel}` (TS2307)",
                    "allow_create": True,
                }

    # 14) Go: type X has no field or method Y
    m_go = re.search(
        r"([a-zA-Z0-9_./-]+\.go):\d+:\d+:\s*[^\n]*undefined\s*\(type\s+\*?([A-Za-z_][A-Za-z0-9_]*)\s+has no field or method\s+([A-Za-z_][A-Za-z0-9_]*)\)",
        text,
    )
    if m_go:
        consumer_rel, struct_name, member_name = m_go.group(1).lstrip("./"), m_go.group(2), m_go.group(3)
        src_rel = _find_symbol_file_by_ext(workspace_path, struct_name, ("*.go",), r"\btype\s+{sym}\s+struct\b")
        if src_rel and src_rel not in targets_norm:
            return {
                "kind": "go_missing_member",
                "source_file": src_rel,
                "consumer_file": consumer_rel,
                "symbol": struct_name,
                "missing_member": f"campo o método `{member_name}` en struct `{struct_name}` (Go)",
            }

    # 15) Rust: error[E0609] no field / error[E0599] no method on struct
    m_rs = re.search(
        r"error\[E(?:0609|0599)\]:\s*no (?:field|method named)\s+`([A-Za-z_][A-Za-z0-9_]*)`\s+(?:on type|found for struct)\s+`(?:&mut\s+|&\s*)?([A-Za-z_][A-Za-z0-9_]*)",
        text,
    )
    if m_rs:
        member_name, struct_name = m_rs.group(1), m_rs.group(2)
        src_rel = _find_symbol_file_by_ext(workspace_path, struct_name, ("*.rs",), r"\bstruct\s+{sym}\b")
        if src_rel and src_rel not in targets_norm:
            return {
                "kind": "rust_missing_member",
                "source_file": src_rel,
                "consumer_file": "",
                "symbol": struct_name,
                "missing_member": f"campo o método `{member_name}` en struct `{struct_name}` (Rust)",
            }

    # 16) Rust/Cargo: error al parsear o resolver targets en un Cargo.toml del workspace
    m_cargo_parse = re.search(
        r"error:\s*failed to parse manifest at `([^`]+Cargo\.toml)`",
        text,
    )
    if not m_cargo_parse:
        m_cargo_parse = re.search(
            r"error:\s*can't find (?:bin|lib|example|test|bench)\s+`[^`]+`[^\n]*\n\s*-->\s*([^\s]+Cargo\.toml)",
            text,
        )
    if m_cargo_parse:
        raw_manifest = Path(m_cargo_parse.group(1)).expanduser()
        try:
            rel_manifest = raw_manifest.resolve().relative_to(ws).as_posix()
        except Exception:
            rel_manifest = "Cargo.toml"
        if rel_manifest not in targets_norm:
            caused_m = re.search(r"Caused by:\s*\n\s*(.+)", text)
            if caused_m:
                cause_detail = caused_m.group(1).strip()
            else:
                first_err_m = re.search(r"error:\s*(.+)", text)
                cause_detail = first_err_m.group(1).strip() if first_err_m else "manifest Cargo.toml inválido"
            return {
                "kind": "cargo_manifest_error",
                "source_file": rel_manifest,
                "consumer_file": "",
                "symbol": rel_manifest,
                "missing_member": cause_detail,
            }

    # 17) Rust/Cargo: workspace member faltante (`failed to load manifest for workspace member`)
    m_cargo_member = re.search(
        r"failed to load manifest for workspace member `([^`]+)`",
        text,
    )
    if m_cargo_member:
        raw_member = Path(m_cargo_member.group(1)).expanduser()
        try:
            rel_member = raw_member.resolve().relative_to(ws).as_posix().rstrip("/")
        except Exception:
            rel_member = ""
        member_cargo = f"{rel_member}/Cargo.toml" if rel_member else ""
        member_active = bool(
            rel_member
            and (
                any(t.startswith(rel_member + "/") for t in targets_norm)
                or (ws / rel_member / "src").is_dir()
            )
        )
        if member_active and member_cargo and member_cargo not in targets_norm:
            return {
                "kind": "cargo_missing_member_manifest",
                "source_file": member_cargo,
                "consumer_file": "Cargo.toml",
                "symbol": rel_member,
                "missing_member": f"manifiesto [package] para el crate miembro `{rel_member}`",
                "allow_create": True,
            }
        if "Cargo.toml" not in targets_norm and (ws / "Cargo.toml").is_file():
            return {
                "kind": "cargo_workspace_members",
                "source_file": "Cargo.toml",
                "consumer_file": "",
                "symbol": "Cargo.toml",
                "missing_member": f"eliminar `{rel_member}` de [workspace].members porque aún no existe en disco",
            }

    # 18) Rust/Cargo: dependencia o feature inexistente en crates.io (`no matching package named` / `does not have feature`)
    m_cargo_dep = re.search(
        r"(?:no matching package named `([^`]+)` found|does not have feature `([^`]+)`|failed to select a version for (?:the requirement )?`([^`]+)`)",
        text,
    )
    if m_cargo_dep:
        bad_token = next((g for g in m_cargo_dep.groups() if g), "")
        if bad_token:
            dep_key = bad_token.split()[0].strip()
            candidate_manifests = [ws / "Cargo.toml", *sorted(ws.glob("crates/*/Cargo.toml"))]
            for mf in candidate_manifests:
                if mf.is_file():
                    try:
                        mf_txt = mf.read_text(encoding="utf-8", errors="ignore")
                    except Exception:
                        continue
                    if dep_key in mf_txt:
                        rel_mf = mf.relative_to(ws).as_posix()
                        if rel_mf not in targets_norm:
                            return {
                                "kind": "cargo_dependency_error",
                                "source_file": rel_mf,
                                "consumer_file": "",
                                "symbol": rel_mf,
                                "missing_member": f"corregir o eliminar dependencia/feature inválida `{bad_token}`",
                            }

    # 19) Rust: error[E0432]/E0433 import(s) no resuelto(s) desde otro crate del workspace
    m_rs_imp = re.search(
        r"error\[E043[23]\]:\s*(?:unresolved imports?|failed to resolve: could not find)\s+`([a-zA-Z_][a-zA-Z0-9_]*)::([A-Za-z_][A-Za-z0-9_]*)`",
        text,
    )
    if m_rs_imp:
        crate_mod, missing_item = m_rs_imp.group(1), m_rs_imp.group(2)
        # Detectar primero qué crate consumidor falló (`--> crates/<consumer>/src/...`)
        m_cons_rs = re.search(r"-->\s*(crates/[A-Za-z0-9_-]+)/src/[^\s:]+", text)
        consumer_crate_dir = m_cons_rs.group(1) if m_cons_rs else ""
        for cand_dir in (crate_mod, crate_mod.replace("_", "-"), crate_mod.removeprefix("metal_")):
            cand_lib = ws / "crates" / cand_dir / "src" / "lib.rs"
            if cand_lib.is_file():
                # Si el crate consumidor tiene Cargo.toml pero NO declara dependencia sobre `crate_mod`,
                # el problema está en el Cargo.toml del consumidor, no en `cand_lib`!
                if consumer_crate_dir and consumer_crate_dir != f"crates/{cand_dir}":
                    cons_cargo = ws / consumer_crate_dir / "Cargo.toml"
                    if cons_cargo.is_file():
                        cons_cargo_txt = cons_cargo.read_text(encoding="utf-8", errors="ignore")
                        if not re.search(rf"(?m)^\s*{re.escape(crate_mod)}\s*=", cons_cargo_txt) and f"{crate_mod}.workspace" not in cons_cargo_txt:
                            rel_cons_cargo = f"{consumer_crate_dir}/Cargo.toml"
                            if rel_cons_cargo not in targets_norm:
                                return {
                                    "kind": "cargo_dependency_error",
                                    "source_file": rel_cons_cargo,
                                    "consumer_file": "",
                                    "symbol": rel_cons_cargo,
                                    "missing_member": f"agregar dependencia `{crate_mod} = {{ path = \"../{cand_dir}\" }}` (o `{crate_mod}.workspace = true`) en `[dependencies]` y usar `.workspace = true` para alinear versiones con el root `Cargo.toml`",
                                }
                rel_lib = cand_lib.relative_to(ws).as_posix()
                if rel_lib not in targets_norm:
                    return {
                        "kind": "rust_missing_export",
                        "source_file": rel_lib,
                        "consumer_file": "",
                        "symbol": crate_mod,
                        "missing_member": f"exportar `pub` `{missing_item}` desde `{rel_lib}`",
                    }
                break

    # 20) Rust/RON/JSON: desajuste de esquema entre archivo de datos (.ron/.json) y su parser en `target_files`
    if re.search(r"SpannedError\s*\{|ron::error|Error::Expected|missing field `[^`]+`", text):
        for t_rel in targets_norm:
            t_path = ws / t_rel
            if t_path.is_file():
                try:
                    t_txt = t_path.read_text(encoding="utf-8", errors="ignore")
                except Exception:
                    continue
                for m_asset in re.finditer(r"([A-Za-z0-9_./-]+\.(?:ron|json|ya?ml))", t_txt):
                    cand_asset = m_asset.group(1).lstrip("./")
                    # Resolver rutas relativas como "../../assets/data/arena01.ron" o "assets/data/arena01.ron"
                    while cand_asset.startswith("../"):
                        cand_asset = cand_asset[3:]
                    if (ws / cand_asset).is_file() and cand_asset not in targets_norm:
                        return {
                            "kind": "data_schema_mismatch",
                            "source_file": cand_asset,
                            "consumer_file": t_rel,
                            "symbol": cand_asset,
                            "missing_member": f"alinear el formato/esquema de `{cand_asset}` con los structs `Deserialize` definidos en `{t_rel}`",
                        }

    # 21) Rust: error[E0277] trait no implementado (ej. `the trait Deserialize<'_> is not implemented for Vehicle`)
    m_rs_trait = re.search(
        r"the trait `([A-Za-z_][A-Za-z0-9_]*)(?:<[^>]*>)?` is not implemented for `([A-Za-z_][A-Za-z0-9_]*)`",
        text,
    )
    if m_rs_trait:
        trait_name, type_name = m_rs_trait.group(1), m_rs_trait.group(2)
        src_rel = _find_symbol_file_by_ext(workspace_path, type_name, ("*.rs",), r"\b(?:struct|enum)\s+{sym}\b")
        if src_rel and src_rel not in targets_norm:
            return {
                "kind": "rust_missing_trait",
                "source_file": src_rel,
                "consumer_file": "",
                "symbol": type_name,
                "missing_member": f"agregar `#[derive(..., {trait_name})]` (y `Serialize, Deserialize` si aplica) en `{type_name}` y sus tipos hijos en `{src_rel}`",
            }

    # 22) Rust genérico: cualquier error de compilación cuya ubicación `--> ruta.rs:linea:col`
    # apunta a otro archivo `.rs` del workspace fuera de `target_files` (ej. un módulo hermano recién importado con `mod visuals;`).
    for m_rs_err in re.finditer(
        r"error(?:\[E\d+\])?:\s*([^\n]+)\n\s*-->\s*([^\s:]+\.rs):\d+:\d+",
        text,
    ):
        err_msg, rel_rs = m_rs_err.group(1).strip(), m_rs_err.group(2).replace("\\", "/").lstrip("./")
        if (ws / rel_rs).is_file() and rel_rs not in targets_norm:
            return {
                "kind": "rust_sibling_compile_error",
                "source_file": rel_rs,
                "consumer_file": next(iter(targets_norm), ""),
                "symbol": rel_rs,
                "missing_member": f"corregir error de compilación Rust en `{rel_rs}`: {err_msg}",
            }
    if "error: could not compile" in text or "error[E" in text:
        # Solo usar fallback de puntero si NO apunta a un warning (`warning: ... --> archivo.rs`)
        # ni ya hay un error explícito dentro de `targets_norm`.
        has_error_in_target = any(
            re.search(rf"error(?:\[E\d+\])?:[^\n]*\n\s*-->\s*{re.escape(t)}:\d+:\d+", text)
            for t in targets_norm
        )
        if not has_error_in_target:
            for m_rs_ptr in re.finditer(r"-->\s*([^\s:]+\.rs):\d+:\d+", text):
                prefix = text[max(0, m_rs_ptr.start() - 180):m_rs_ptr.start()]
                if "warning:" in prefix and "error" not in prefix.split("warning:")[-1]:
                    continue
                rel_rs = m_rs_ptr.group(1).replace("\\", "/").lstrip("./")
                if (ws / rel_rs).is_file() and rel_rs not in targets_norm:
                    return {
                        "kind": "rust_sibling_compile_error",
                        "source_file": rel_rs,
                        "consumer_file": next(iter(targets_norm), ""),
                        "symbol": rel_rs,
                        "missing_member": f"corregir errores de compilación Rust reportados en `{rel_rs}`",
                    }

    return None


def _verify_cargo_toml_file(workspace_path: str, rel_path: str) -> dict:
    """Valida sintaxis TOML y reglas estructurales básicas de un Cargo.toml (virtual workspace vs crate miembro)."""
    import tomllib

    ws = Path(workspace_path).expanduser().resolve()
    target = ws / rel_path
    if not target.is_file():
        return {"ok": False, "command": f"toml-check {rel_path}", "output": f"No existe {rel_path}"}
    try:
        data = tomllib.loads(target.read_text(encoding="utf-8", errors="replace"))
    except Exception as exc:
        return {"ok": False, "command": f"toml-check {rel_path}", "output": f"TOML inválido en {rel_path}: {exc}"}

    norm = rel_path.replace("\\", "/").lstrip("./")
    if norm == "Cargo.toml" and "workspace" in data:
        # Si no hay src/ en la raíz del proyecto, DEBE ser un virtual workspace puro (sin [package], [[bin]], [lib], [dependencies])
        if not (ws / "src").is_dir():
            illegal = [k for k in ("package", "bin", "lib", "dependencies", "dev-dependencies", "build-dependencies") if k in data]
            if illegal:
                return {
                    "ok": False,
                    "command": f"toml-check {rel_path}",
                    "output": f"Manifest virtual `Cargo.toml` (sin carpeta `src/` raíz) no puede contener secciones {illegal}. Usa SOLO `[workspace]`, `[workspace.package]`, `[workspace.dependencies]` y `[profile.*]`.",
                }
        members = (data.get("workspace") or {}).get("members") or []
        missing_members = [m for m in members if isinstance(m, str) and "*" not in m and not (ws / m / "Cargo.toml").is_file()]
        if missing_members:
            return {
                "ok": False,
                "command": f"toml-check {rel_path}",
                "output": f"[workspace].members lista crates que no existen en disco todavía: {missing_members}. Incluye SOLO crates con Cargo.toml existente.",
            }
    elif norm != "Cargo.toml":
        if "workspace" in data:
            return {
                "ok": False,
                "command": f"toml-check {rel_path}",
                "output": f"Crate miembro `{rel_path}` no debe declarar `[workspace]`; debe declarar `[package]`.",
            }
        if "package" not in data:
            return {
                "ok": False,
                "command": f"toml-check {rel_path}",
                "output": f"Crate miembro `{rel_path}` debe declarar `[package]` con `name`, `version` y `edition`.",
            }

    return {"ok": True, "command": f"toml-check {rel_path}", "output": ""}


def _extract_import_contract_hint(error_output: str, workspace_path: str) -> tuple[str, Optional[str]]:
    """
    Si el error es un `ImportError: cannot import name 'X' from 'mod' (/ruta/al/archivo.py)`
    dentro del workspace, extrae con AST los símbolos reales exportados por ese archivo
    para inyectarlos al feedback del reintento y que Ollama se autocorrija solo.
    """
    text = error_output or ""
    ws = Path(workspace_path).expanduser().resolve()

    m = re.search(
        r"cannot import name ['\"]([^'\"]+)['\"] from ['\"]([^'\"]+)['\"](?:\s*\(([^)]+)\))?",
        text,
    )
    if not m:
        return "", None

    missing_sym, mod_name, file_path_str = m.group(1), m.group(2), m.group(3)
    target_file: Optional[Path] = None
    if file_path_str:
        p = Path(file_path_str).expanduser()
        if p.exists():
            target_file = p.resolve()
    if target_file is None:
        candidate = ws / (mod_name.replace(".", "/") + ".py")
        if candidate.exists():
            target_file = candidate.resolve()

    if not target_file:
        return "", None
    try:
        rel_path = target_file.relative_to(ws).as_posix()
    except ValueError:
        return "", None

    if target_file.suffix.lower() != ".py":
        return "", rel_path

    try:
        src = target_file.read_text(encoding="utf-8", errors="ignore")
        tree = ast.parse(src)
        exports: list[str] = []
        for node in tree.body:
            if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                if not node.name.startswith("_"):
                    exports.append(node.name)
            elif isinstance(node, ast.Assign):
                for t in node.targets:
                    if isinstance(t, ast.Name) and not t.id.startswith("_"):
                        exports.append(t.id)
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                if not node.target.id.startswith("_"):
                    exports.append(node.target.id)
        exports = list(dict.fromkeys(exports))
        if not exports:
            return "", rel_path
        hint = (
            f"\n⚠️ CONTRATO REAL DE `{rel_path}` (módulo `{mod_name}`):\n"
            f"- El símbolo `{missing_sym}` NO EXISTE en `{rel_path}`.\n"
            f"- Símbolos REALES que SÍ puedes importar de `{mod_name}`: {', '.join(exports)}\n"
            f"- Usa EXCLUSIVAMENTE los símbolos existentes arriba o define cualquier esquema/modelo auxiliar dentro de tu propio archivo objetivo.\n"
        )
        return hint, rel_path
    except Exception:
        return "", rel_path


def _detect_missing_dependency(error_output: str, workspace_path: str) -> Optional[dict]:
    """
    Detecta si un fallo de compilación/importación se debe a una dependencia externa o
    herramienta CLI faltante (NO a imports internos del proyecto como app.* o src.*).
    """
    text = (error_output or "").strip()
    if not text:
        return None

    ws = Path(workspace_path)
    venv_pip = ws / ".venv" / "bin" / "pip"
    pip_cmd = ".venv/bin/pip install" if venv_pip.exists() else "pip install"

    # 1) Sugerencia explícita de pip install dentro del mensaje de error (ej. SQLAlchemy greenlet, FastAPI python-multipart, Pydantic email-validator)
    m_pip_hint = re.search(r"pip install\s+['\"]?([a-zA-Z0-9_.\-\[\]]+)['\"]?", text)
    m_py_mod = re.search(r"ModuleNotFoundError:\s*No module named ['\"]([^'\"]+)['\"]", text)
    if m_py_mod:
        mod_raw = m_py_mod.group(1).strip()
        root_mod = mod_raw.split(".")[0]
        # Ignorar módulos locales del propio proyecto
        if root_mod not in ("app", "src", "tests", "test", "backend", "frontend", "core", "api"):
            if not (ws / root_mod).exists() and not (ws / f"{root_mod}.py").exists():
                pkg = m_pip_hint.group(1) if m_pip_hint else root_mod
                return {
                    "ecosystem": "Python",
                    "package": pkg,
                    "install_command": f"cd {workspace_path} && {pip_cmd} {pkg}",
                    "hint": f"Falta el paquete de Python '{pkg}' en el entorno del proyecto.",
                    "error": text[-1800:],
                }
    elif m_pip_hint:
        pkg = m_pip_hint.group(1).strip()
        return {
            "ecosystem": "Python",
            "package": pkg,
            "install_command": f"cd {workspace_path} && {pip_cmd} {pkg}",
            "hint": f"Una librería requiere instalar el paquete de Python '{pkg}'.",
            "error": text[-1800:],
        }

    # 2) Node / JavaScript / TypeScript (detecta pnpm vs npm automáticamente)
    m_node = re.search(r"Cannot find (?:module|package) ['\"]([^'./][^'\"]*)['\"]", text)
    if m_node:
        pkg = m_node.group(1).strip()
        if not pkg.startswith("@/"):
            use_pnpm = (ws / "pnpm-lock.yaml").exists() or (shutil.which("pnpm") and not shutil.which("npm"))
            node_install = f"pnpm add --ignore-scripts {pkg}" if use_pnpm else f"npm install {pkg}"
            return {
                "ecosystem": "Node.js",
                "package": pkg,
                "install_command": f"cd {workspace_path} && {node_install}",
                "hint": f"Falta el paquete '{pkg}' en node_modules.",
                "error": text[-1800:],
            }

    # 3) Go
    m_go = re.search(r"package\s+([^\s]+)\s+is not in\s+(?:GOROOT|std)", text)
    if m_go:
        pkg = m_go.group(1).strip()
        return {
            "ecosystem": "Go",
            "package": pkg,
            "install_command": f"cd {workspace_path} && go get {pkg}",
            "hint": f"Falta el módulo de Go '{pkg}'.",
            "error": text[-1800:],
        }

    # 4) Binario / comando del sistema faltante
    m_cmd = re.search(r"(?:^|\n)[^\n:]*:\s*([a-zA-Z0-9_.-]+):\s*(?:command not found|orden no encontrada|No such file or directory)", text)
    if m_cmd:
        tool = m_cmd.group(1).strip()
        return {
            "ecosystem": "Sistema / Toolchain",
            "package": tool,
            "install_command": f"sudo pacman -S {tool}",
            "hint": f"No se encontró el comando '{tool}' en el sistema.",
            "error": text[-1800:],
        }

    return None


_PY_BUILTINS = set(dir(builtins)) | {"__name__", "__file__", "__doc__", "__package__", "__spec__"}


def _collect_target_names(node: ast.AST, out: set[str]) -> None:
    if isinstance(node, ast.Name):
        out.add(node.id)
    elif isinstance(node, (ast.Tuple, ast.List)):
        for elt in node.elts:
            _collect_target_names(elt, out)
    elif isinstance(node, ast.Starred):
        _collect_target_names(node.value, out)


def _find_undefined_python_names(source_code: str) -> list[str]:
    """
    Analiza el AST de un archivo Python y devuelve nombres usados (Load) que nunca
    fueron importados ni definidos en ningún scope visible (atrapa NameError dormidos).
    """
    try:
        tree = ast.parse(source_code)
    except Exception:
        return []

    def _bound_in_block(stmts: list[ast.stmt]) -> set[str]:
        names: set[str] = set()
        for st in stmts:
            if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                names.add(st.name)
            elif isinstance(st, ast.Import):
                for alias in st.names:
                    names.add(alias.asname or alias.name.split(".")[0])
            elif isinstance(st, ast.ImportFrom):
                for alias in st.names:
                    if alias.name != "*":
                        names.add(alias.asname or alias.name)
            elif isinstance(st, ast.Assign):
                for t in st.targets:
                    _collect_target_names(t, names)
            elif isinstance(st, ast.AnnAssign) and isinstance(st.target, ast.Name):
                names.add(st.target.id)
            elif isinstance(st, ast.AugAssign) and isinstance(st.target, ast.Name):
                names.add(st.target.id)
            elif isinstance(st, (ast.For, ast.AsyncFor)):
                _collect_target_names(st.target, names)
                names |= _bound_in_block(st.body) | _bound_in_block(st.orelse)
            elif isinstance(st, (ast.With, ast.AsyncWith)):
                for item in st.items:
                    if item.optional_vars is not None:
                        _collect_target_names(item.optional_vars, names)
                names |= _bound_in_block(st.body)
            elif isinstance(st, ast.If):
                names |= _bound_in_block(st.body) | _bound_in_block(st.orelse)
            elif isinstance(st, ast.While):
                names |= _bound_in_block(st.body) | _bound_in_block(st.orelse)
            elif isinstance(st, ast.Try):
                names |= _bound_in_block(st.body) | _bound_in_block(st.orelse) | _bound_in_block(st.finalbody)
                for h in st.handlers:
                    if h.name:
                        names.add(h.name)
                    names |= _bound_in_block(h.body)
        return names

    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and any(a.name == "*" for a in node.names):
            return []

    undefined: list[str] = []
    seen_undef: set[str] = set()

    def _visit(node: ast.AST, scope: set[str], in_annotation: bool = False) -> None:
        if isinstance(node, ast.Module):
            mod_scope = scope | _bound_in_block(node.body)
            for st in node.body:
                _visit(st, mod_scope, False)
            return

        if isinstance(node, ast.ClassDef):
            for dec in node.decorator_list:
                _visit(dec, scope, False)
            for base in node.bases:
                _visit(base, scope, False)
            cls_scope = scope | _bound_in_block(node.body)
            for st in node.body:
                _visit(st, cls_scope, False)
            return

        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for dec in node.decorator_list:
                _visit(dec, scope, False)
            for d in node.args.defaults + [x for x in node.args.kw_defaults if x is not None]:
                _visit(d, scope, False)
            fn_scope = set(scope)
            for arg in (
                node.args.posonlyargs
                + node.args.args
                + node.args.kwonlyargs
                + ([node.args.vararg] if node.args.vararg else [])
                + ([node.args.kwarg] if node.args.kwarg else [])
            ):
                fn_scope.add(arg.arg)
            fn_scope |= _bound_in_block(node.body)
            for st in node.body:
                _visit(st, fn_scope, False)
            return

        if isinstance(node, ast.Lambda):
            l_scope = set(scope)
            for arg in node.args.posonlyargs + node.args.args + node.args.kwonlyargs:
                l_scope.add(arg.arg)
            if node.args.vararg:
                l_scope.add(node.args.vararg.arg)
            if node.args.kwarg:
                l_scope.add(node.args.kwarg.arg)
            _visit(node.body, l_scope, False)
            return

        if isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
            c_scope = set(scope)
            for gen in node.generators:
                _visit(gen.iter, c_scope, False)
                _collect_target_names(gen.target, c_scope)
                for cond in gen.ifs:
                    _visit(cond, c_scope, False)
            if isinstance(node, ast.DictComp):
                _visit(node.key, c_scope, False)
                _visit(node.value, c_scope, False)
            else:
                _visit(node.elt, c_scope, False)
            return

        if isinstance(node, ast.AnnAssign):
            if node.value is not None:
                _visit(node.value, scope, False)
            return

        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and not in_annotation:
            if node.id not in scope and node.id not in _PY_BUILTINS and node.id not in seen_undef:
                seen_undef.add(node.id)
                undefined.append(node.id)
            return

        for child in ast.iter_child_nodes(node):
            _visit(child, scope, in_annotation)

    _visit(tree, set())
    return undefined


def _verify_ts_single_file(workspace_path: str, rel_path: str) -> dict:
    """Valida que un archivo .ts/.tsx reparado no tenga errores propios en tsc --noEmit."""
    if not rel_path.endswith((".ts", ".tsx")):
        return {"ok": True, "output": ""}
    ws = Path(workspace_path).expanduser().resolve()
    tsc_bin = ws / "node_modules" / ".bin" / "tsc"
    if not tsc_bin.exists():
        return {"ok": True, "output": ""}
    try:
        res = subprocess.run(
            [str(tsc_bin), "--noEmit"],
            cwd=str(ws),
            capture_output=True,
            text=True,
            timeout=30,
        )
        if res.returncode == 0:
            return {"ok": True, "output": ""}
        combined = ((res.stdout or "") + "\n" + (res.stderr or "")).splitlines()
        norm_prefix = rel_path.replace("\\", "/").lstrip("./") + "("
        own_errors = [ln for ln in combined if ln.strip().startswith(norm_prefix)]
        if own_errors:
            return {
                "ok": False,
                "command": f"tsc --noEmit ({rel_path})",
                "output": "\n".join(own_errors[:12]),
            }
    except Exception:
        pass
    return {"ok": True, "output": ""}


def _verify_python_written_files(workspace_path: str, written: list[str]) -> dict:
    """
    Valida sintaxis (py_compile) e importación real de los archivos .py recién escritos.
    Atrapa de inmediato errores como imports inválidos o NameError antes de que queden
    ocultos cuando pytest aún no tiene tests que importen el módulo.
    """
    py_files = [w for w in written if w.endswith(".py")]
    if not py_files:
        return {"ok": True, "output": ""}

    ws = Path(workspace_path)
    venv_py = ws / ".venv" / "bin" / "python"
    py_bin = str(venv_py) if venv_py.exists() else (shutil.which("python3") or sys.executable)

    # 1) Chequeo de sintaxis de todos los .py modificados
    compile_cmd = [py_bin, "-m", "py_compile", *py_files]
    try:
        res = subprocess.run(
            compile_cmd,
            cwd=workspace_path,
            capture_output=True,
            text=True,
            timeout=15,
        )
        if res.returncode != 0:
            err = (res.stderr or res.stdout or "Error de sintaxis Python").strip()
            return {"ok": False, "command": "py_compile", "output": err}
    except Exception as exc:
        return {"ok": False, "command": "py_compile", "output": str(exc)}

    # 1.5) Chequeo estático AST de nombres sin definir dentro de funciones (atrapa NameError dormidos)
    for rel in py_files:
        fpath = ws / rel
        if fpath.is_file():
            undef = _find_undefined_python_names(fpath.read_text(encoding="utf-8", errors="ignore"))
            if undef:
                return {
                    "ok": False,
                    "command": f"ast undefined-names ({rel})",
                    "output": (
                        f"NameError estático en `{rel}`: los siguientes símbolos se usan pero nunca fueron "
                        f"importados ni definidos: {', '.join(undef[:15])}."
                    ),
                }

    # 2) Chequeo de importación real para módulos de aplicación (y tests/conftest.py)
    modules: list[str] = []
    for rel in py_files:
        norm = rel.replace("\\", "/").lstrip("./")
        is_conftest = norm == "tests/conftest.py"
        if not is_conftest and (norm.startswith("tests/") or norm.startswith("test_") or "/tests/" in norm):
            continue
        if norm.endswith("/__init__.py"):
            mod = norm[: -len("/__init__.py")].replace("/", ".")
        else:
            mod = norm[:-3].replace("/", ".")
        if mod and all(part.isidentifier() for part in mod.split(".")):
            modules.append(mod)

    if not modules:
        return {"ok": True, "output": ""}

    check_code = (
        "import importlib, sys\n"
        "sys.path.insert(0, '.')\n"
        "for m in sys.argv[1:]:\n"
        "    importlib.import_module(m)\n"
    )
    try:
        res = subprocess.run(
            [py_bin, "-c", check_code, *modules],
            cwd=workspace_path,
            capture_output=True,
            text=True,
            timeout=15,
        )
        if res.returncode != 0:
            err = (res.stderr or res.stdout or "Error importando módulo Python").strip()
            return {
                "ok": False,
                "command": f"import {', '.join(modules)}",
                "output": err,
            }
    except subprocess.TimeoutExpired:
        return {
            "ok": False,
            "command": f"import {', '.join(modules)}",
            "output": "Timeout (15s) al importar módulo Python: evita ejecutar servidores o conexiones bloqueantes al importar.",
        }
    except Exception as exc:
        return {"ok": False, "command": "python import check", "output": str(exc)}

    return {"ok": True, "output": ""}


class AutopilotManager:
    def __init__(self, storage: Storage, prompt_builder: Callable) -> None:
        self.storage = storage
        self.prompt_builder = prompt_builder
        self._runs: dict[str, AutopilotState] = {}

    def get_state(self, project_id: str) -> dict:
        st = self._runs.get(project_id)
        if not st:
            return AutopilotState(project_id=project_id).to_dict()
        return st.to_dict()

    def start(
        self,
        project_id: str,
        *,
        escalate_on_fail: bool = True,
        stop_on_error: bool = True,
        auto_split_heavy: bool = True,
    ) -> dict:
        existing = self._runs.get(project_id)
        if existing and existing.running:
            return existing.to_dict()

        proj = self.storage.get_project(project_id)
        if not proj:
            raise ValueError("Proyecto no encontrado")

        pending = [t for t in proj.tasks if t.status != "done"]
        if not pending:
            raise ValueError("Todas las tareas del proyecto ya están completadas.")

        st = AutopilotState(
            project_id=project_id,
            running=True,
            stop_requested=False,
            total_to_run=len(pending),
            last_message=f"Iniciando ejecución secuencial de {len(pending)} tareas...",
        )
        self._runs[project_id] = st
        st.task_handle = asyncio.create_task(
            self._run_loop(
                st,
                escalate_on_fail=escalate_on_fail,
                stop_on_error=stop_on_error,
                auto_split_heavy=auto_split_heavy,
            )
        )
        return st.to_dict()

    def stop(self, project_id: str) -> dict:
        st = self._runs.get(project_id)
        if not st or not st.running:
            return self.get_state(project_id)
        st.stop_requested = True
        st.last_message = "Deteniendo ejecución secuencial al terminar el paso actual..."
        activity_log.emit(
            "Solicitud de pausa recibida: el ejecutor secuencial se detendrá al terminar el paso actual.",
            source="system",
            level="warn",
        )
        return st.to_dict()

    async def _run_ollama_once(
        self,
        ollama_base_url: str,
        model_name: str,
        user_prompt: str,
        num_ctx: int,
        st: Optional[AutopilotState] = None,
    ) -> tuple[str, dict]:
        ollama = OllamaClient(ollama_base_url)
        chunks: list[str] = []
        stats: dict = {}
        if st is not None:
            st.live_output = ""
        async for ev in ollama.stream_chat(
            model=model_name,
            system_prompt=LOCAL_WORKER_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            num_ctx=num_ctx,
            temperature=0.15,
        ):
            if ev["type"] == "delta":
                chunks.append(ev["text"])
                if st is not None:
                    st.live_output += ev["text"]
            elif ev["type"] == "stats":
                stats = ev
        return "".join(chunks), stats

    async def _run_gemini_once(
        self,
        api_key: str,
        project: Project,
        user_prompt: str,
        default_model: str,
    ) -> tuple[str, str, str]:
        planner = GeminiPlanner(api_key, project.gemini_model or default_model)
        inter, used_model, iid, _ = await asyncio.to_thread(
            planner._create_interaction_with_fallback,
            system_instruction=LOCAL_WORKER_SYSTEM_PROMPT,
            prompt=user_prompt,
            preferred_model=project.gemini_model or default_model,
            sticky_model=project.active_gemini_model or None,
            previous_interaction_id=project.gemini_interaction_id or None,
            timeout_sec=110.0,
        )
        return (getattr(inter, "output_text", "") or ""), used_model, iid

    def _build_attempt_ladder(
        self,
        task: Task,
        *,
        has_gemini_key: bool,
        escalate_on_fail: bool,
        upgrade_local_model: str = "",
    ) -> list[tuple[str, str]]:
        """
        Devuelve la escalera de intentos para una tarea:
        Ej: (ollama, 3b) -> (ollama, 7b en gpu_ram) -> (gemini, sticky) x3
        """
        ladder: list[tuple[str, str]] = []
        primary = task.active_model or "qwen2.5-coder:3b"

        if primary == "gemini":
            if has_gemini_key:
                ladder.append(("gemini", "gemini"))
                ladder.append(("gemini", "gemini"))
                ladder.append(("gemini", "gemini"))
            else:
                ladder.append(("ollama", "qwen2.5-coder:3b"))
            return ladder

        ladder.append(("ollama", primary))
        second_local = (
            upgrade_local_model
            if (upgrade_local_model and upgrade_local_model != primary)
            else ("qwen2.5-coder:3b" if "1.5b" in primary else primary)
        )
        # Dar 2 reintentos locales adicionales (3 intentos en Ollama en total) para maximizar resolución 100% local
        # antes de recurrir a Gemini solo como último recurso.
        ladder.append(("ollama", second_local))
        ladder.append(("ollama", second_local))

        if escalate_on_fail and has_gemini_key:
            ladder.append(("gemini", "gemini"))
            ladder.append(("gemini", "gemini"))

        return ladder

    def _split_multi_file_task_locally(
        self,
        project: Project,
        task: Task,
        st: AutopilotState,
    ) -> bool:
        """
        Divide deterministamente (0 tokens API) una tarea multi-archivo (>= 3 archivos)
        en 1 micro-tarea atómica por archivo para que los modelos locales de Ollama
        generen 1 archivo completo por turno sin truncar ni omitir archivos.
        """
        targets = [t.strip() for t in (task.target_files or []) if t.strip()]
        if len(targets) < 2:
            return False

        idx = next((i for i, t in enumerate(project.tasks) if t.id == task.id), -1)
        if idx < 0:
            return False

        base_ctx = [c.strip() for c in (task.context_files or []) if c.strip()]
        replacement: list[Task] = []
        created_so_far: list[str] = []

        for tf in targets:
            # Pasar hasta 2 archivos creados en subtareas previas como contexto (ej. routers -> main.py)
            sub_ctx = list(dict.fromkeys([*base_ctx, *created_so_far[-2:]]))
            sub_ctx = [c for c in sub_ctx if c != tf]
            fname = Path(tf).name
            sub_model = task.selected_model or task.recommended_model
            # README.md puede conservar modelo de doc si existiera, el resto conserva el coder local
            sub_instr = (
                f"ENFÓCATE EXCLUSIVAMENTE en implementar el archivo `{tf}` (entrega únicamente ese archivo en un bloque `<<<FILE: {tf}>>> ... <<<END_FILE>>>`).\n"
                f"No omitas código ni uses placeholders.\n\n"
                f"Especificación original de la tarea:\n{task.instructions}"
            )
            replacement.append(
                Task(
                    epic_title=task.epic_title or "General",
                    title=f"{task.title} ({fname})",
                    description=f"Subtarea atómica enfocada en `{tf}`. {task.description}".strip(),
                    instructions=sub_instr,
                    recommended_model=sub_model,
                    selected_model=task.selected_model,
                    target_files=[tf],
                    context_files=sub_ctx,
                    acceptance_criteria=f"`{tf}` creado/actualizado sin errores de sintaxis ni importación. {task.acceptance_criteria}".strip(),
                    num_ctx=task.num_ctx,
                    split_depth=task.split_depth + 1,
                )
            )
            created_so_far.append(tf)

        project.tasks[idx : idx + 1] = replacement
        for i, t in enumerate(project.tasks):
            t.order = i
        self.storage.save_project(project)

        st.total_to_run += len(replacement) - 1
        activity_log.emit(
            f"✂ Tarea #{task.order + 1} tenía {len(targets)} archivos objetivo; dividida automáticamente en "
            f"{len(replacement)} micro-tareas (1 archivo por turno) para Ollama local (0 tokens API).",
            source="system",
            level="ok",
        )
        return True

    async def _maybe_auto_split_heavy_task(
        self,
        project: Project,
        task: Task,
        st: AutopilotState,
    ) -> bool:
        """
        Antes de ejecutar una tarea en Ollama:
        1) Si pide >= 3 archivos objetivo a la vez, la divide localmente (0 tokens API) en 1 archivo por turno.
        2) Si supera el 75% de su ventana de contexto y aún no fue dividida, usa Gemini para partirla.
        """
        if task.split_depth >= 1 or task.active_model == "gemini":
            return False

        if len(task.target_files or []) >= 2:
            return self._split_multi_file_task_locally(project, task, st)

        _, budget = self.prompt_builder(project, task, "")
        if budget.get("usage_pct", 0) < 75:
            return False

        settings = self.storage.load_settings()
        if not settings.gemini_api_key.strip():
            return False

        activity_log.emit(
            f"✂ Tarea #{task.order + 1} '{task.title}' es pesada para 3GB VRAM "
            f"(~{budget['total_input_tokens']:,}/{budget['num_ctx']:,} tok, {budget['usage_pct']}%). "
            "Dividiendo automáticamente con Gemini en sub-tareas atómicas...",
            source="gemini",
            level="warn",
        )
        st.last_message = f"Dividiendo tarea pesada #{task.order + 1} con Gemini..."

        try:
            ollama = OllamaClient(settings.ollama_base_url)
            ollama_status = await ollama.get_status()
            planner = GeminiPlanner(
                api_key=settings.gemini_api_key,
                default_model=project.active_gemini_model or project.gemini_model or settings.gemini_default_model,
            )
            split, used_model, iid, _ = await asyncio.to_thread(
                planner.split_task,
                task,
                project.project_memory,
                ollama_status.get("models", []),
                project.gemini_model,
                project.active_gemini_model or None,
                project.gemini_interaction_id or None,
            )
            if not split.subtasks or len(split.subtasks) < 2:
                return False

            idx = next((i for i, t in enumerate(project.tasks) if t.id == task.id), -1)
            if idx < 0:
                return False

            replacement = [
                Task(
                    epic_title=item.epic_title or task.epic_title or "General",
                    title=item.title,
                    description=item.description,
                    instructions=item.instructions,
                    recommended_model=item.recommended_model,
                    target_files=item.target_files,
                    context_files=item.context_files,
                    acceptance_criteria=item.acceptance_criteria,
                    num_ctx=item.num_ctx if item.num_ctx in (2048, 4096, 6144, 8192, 16384) else 4096,
                    split_depth=task.split_depth + 1,
                )
                for item in split.subtasks
            ]
            project.tasks[idx : idx + 1] = replacement
            for i, t in enumerate(project.tasks):
                t.order = i

            project.active_gemini_model = used_model
            project.gemini_model = used_model
            if iid:
                project.gemini_interaction_id = iid
            self.storage.save_project(project)

            # Ajustar contador total del autopilot (+N-1 sub-tareas)
            st.total_to_run += len(replacement) - 1
            activity_log.emit(
                f"✂ Tarea dividida automáticamente en {len(replacement)} sub-tareas más ligeras.",
                source="gemini",
                level="ok",
            )
            return True
        except Exception as exc:
            activity_log.emit(
                f"No se pudo auto-dividir la tarea #{task.order + 1} ({exc}); continuando ejecución normal.",
                source="gemini",
                level="warn",
            )
            return False

    async def _run_loop(
        self,
        st: AutopilotState,
        *,
        escalate_on_fail: bool,
        stop_on_error: bool,
        auto_split_heavy: bool = True,
    ) -> None:
        activity_log.emit(
            f"▶ Ejecutor secuencial iniciado ({st.total_to_run} tareas pendientes).",
            source="system",
            level="info",
        )
        init_proj = self.storage.get_project(st.project_id)
        if init_proj:
            tc = await asyncio.to_thread(
                detect_toolchain_health, init_proj.workspace_path, init_proj.verify_command
            )
            if not tc.get("ready"):
                hint = f" Instala con: {tc['install_hint']}" if tc.get("install_hint") else ""
                activity_log.emit(
                    f"⚠ {tc.get('warning', 'Sin verificador de compilación activo.')}{hint}",
                    source="git",
                    level="warn",
                )
            else:
                activity_log.emit(
                    f"Verificador activo ({tc['stack']}): {tc['command']}",
                    source="git",
                    level="ok",
                )
        try:
            while not st.stop_requested:
                project = self.storage.get_project(st.project_id)
                if not project:
                    break

                next_task = next(
                    (t for t in project.tasks if t.status not in ("done", "in_progress")),
                    None,
                )
                if not next_task:
                    st.last_message = "¡Todas las tareas disponibles fueron completadas y verificadas!"
                    activity_log.emit(st.last_message, source="system", level="ok")
                    break

                st.current_task_id = next_task.id
                st.current_task_title = next_task.title

                if auto_split_heavy:
                    was_split = await self._maybe_auto_split_heavy_task(project, next_task, st)
                    if was_split:
                        continue

                st.last_message = f"Ejecutando #{next_task.order + 1}: {next_task.title}"

                ok = await self._execute_single_task(
                    project,
                    next_task,
                    st,
                    escalate_on_fail=escalate_on_fail,
                )
                if ok:
                    st.completed_in_run += 1
                else:
                    if stop_on_error:
                        st.last_message = (
                            f"Detenido en #{next_task.order + 1} ({next_task.title}): no pasó la verificación."
                        )
                        activity_log.emit(st.last_message, source="system", level="error")
                        break
        except Exception as exc:
            st.last_message = f"Error inesperado en ejecutor secuencial: {exc}"
            activity_log.emit(st.last_message, source="system", level="error")
        finally:
            st.running = False
            st.current_task_id = ""
            st.current_task_title = ""
            if st.stop_requested:
                st.last_message = f"Ejecución pausada por el usuario ({st.completed_in_run}/{st.total_to_run} completadas)."
                activity_log.emit(st.last_message, source="system", level="warn")

    async def _attempt_cross_file_repair(
        self,
        project: Project,
        task: Task,
        mismatch: dict,
        err_tail: str,
        settings,
        st: AutopilotState,
        parent_snapshot: Optional[dict] = None,
        repeat_count: int = 0,
    ) -> bool:
        """
        Ejecuta una auto-reparación cruzada usando EXCLUSIVAMENTE Ollama local sobre un archivo
        origen del workspace que NO pertenece a `task.target_files` (ej. app/models.py o app/schemas.py)
        cuando falla un test o import por desajuste de contrato.
        """
        source_rel = mismatch["source_file"]
        consumer_rel = mismatch.get("consumer_file") or ""
        symbol = mismatch.get("symbol") or ""
        missing_member = mismatch.get("missing_member") or ""

        ws = Path(project.workspace_path).expanduser().resolve()
        src_path = ws / source_rel
        allow_create = bool(mismatch.get("allow_create"))
        if not src_path.is_file() and not allow_create:
            return False

        src_line_count = len(src_path.read_text(encoding="utf-8", errors="ignore").splitlines()) if src_path.is_file() else 0
        repair_model = task.active_model if (task.active_model and task.active_model != "gemini") else ""
        # Si el archivo a reparar es grande (>80 líneas) o ya falló un intento previo sobre el mismo archivo (`repeat_count >= 1`)
        # en modo `gpu_ram`, subir al coder local más capaz (ej. 7b).
        if not repair_model or (project.compute_mode == "gpu_ram" and (src_line_count > 80 or repeat_count >= 1) and "7b" not in repair_model):
            ollama = OllamaClient(settings.ollama_base_url)
            ost = await ollama.get_status()
            models = ost.get("models", [])
            coders = [m for m in models if "coder" in m["name"].lower() or "code" in m["name"].lower()]
            if coders:
                coders.sort(key=lambda x: x["size_gb"], reverse=True)
                repair_model = coders[0]["name"]
            elif models and not repair_model:
                repair_model = models[0]["name"]
            elif not repair_model:
                repair_model = "qwen2.5-coder:3b"

        activity_log.emit(
            f"🔧 Auto-reparación cruzada en Ollama local ({repair_model}): corrigiendo `{source_rel}` "
            f"(faltaba `{symbol}.{missing_member}` requerido por `{consumer_rel or 'el proyecto'}`)...",
            source="ollama",
            level="warn",
        )
        st.last_message = f"Auto-reparando contrato en {source_rel} con {repair_model}..."

        src_content = (
            src_path.read_text(encoding="utf-8", errors="ignore")
            if src_path.is_file()
            else "// (Este archivo aún no existe en el workspace — créalo completo desde cero respetando los contratos del proyecto)"
        )
        ext = Path(source_rel).suffix.lower()
        code_lang = {
            ".py": "python",
            ".rs": "rust",
            ".toml": "toml",
            ".ts": "typescript",
            ".tsx": "tsx",
            ".js": "javascript",
            ".go": "go",
            ".java": "java",
            ".json": "json",
        }.get(ext, "")

        extra_sections: list[str] = []
        if source_rel.endswith(".ron"):
            extra_sections.append(
                "REGLAS ESTRICTAS DE SINTAXIS RON 0.8 (`ron::from_str`):\n"
                "- `Vec<T>` SIEMPRE va entre corchetes `[ ... ]`.\n"
                "- Arrays de tamaño fijo `[f32; 2]`, `[f32; 3]` y tuplas SIEMPRE van entre paréntesis `(64.0, 64.0)` (NUNCA `[64.0, 64.0]`).\n"
                "- Structs con campos nombrados van como `(campo1: valor1, campo2: valor2)` (o `NombreStruct(campo1: valor1)`).\n"
                "- Alinea TODOS los nombres de campos y tipos con el struct `#[derive(Deserialize)]` del archivo consumidor."
            )
        if source_rel.endswith("Cargo.toml"):
            existing_crates = sorted(
                p.parent.relative_to(ws).as_posix()
                for p in ws.glob("crates/*/Cargo.toml")
                if p.is_file()
            )
            existing_src_crates = sorted(
                p.parent.relative_to(ws).as_posix()
                for p in ws.glob("crates/*/src")
                if p.is_dir()
            )
            if source_rel == "Cargo.toml":
                extra_sections.append(
                    "REGLAS ESTRICTAS DE CARGO WORKSPACE VIRTUAL (`Cargo.toml` raíz):\n"
                    f"- Crates existentes con `Cargo.toml` en disco AHORA: {existing_crates or ['(ninguno aún)']}\n"
                    f"- Crates con carpeta `src/` en disco AHORA: {existing_src_crates or ['(ninguno aún)']}\n"
                    "- `[workspace]` debe tener `resolver = \"2\"` y `members = [...]` listando ÚNICAMENTE los crates que YA tienen `Cargo.toml` en disco.\n"
                    "- PROHIBIDO incluir `[package]`, `[dependencies]` o `[[bin]]` en un `Cargo.toml` virtual de workspace (usa `[workspace.dependencies]` si compartes dependencias).\n"
                    "- Usa SOLO crates reales de crates.io (NUNCA paquetes de Python como `pydantic`)."
                )
            else:
                crate_name = Path(source_rel).parent.name
                root_cargo_txt = ""
                if (ws / "Cargo.toml").is_file():
                    root_cargo_txt = (ws / "Cargo.toml").read_text(encoding="utf-8", errors="ignore")[:1800]
                extra_sections.append(
                    f"REGLAS ESTRICTAS DE CRATE MIEMBRO (`{source_rel}`):\n"
                    f"- Debe tener `[package]` con `name = \"{crate_name}\"`, `version = \"0.1.0\"`, `edition = \"2021\"`.\n"
                    "- PROHIBIDO incluir `[workspace]` en un crate miembro.\n"
                    "- En `[dependencies]`, HEREDA SIEMPRE las versiones del root `Cargo.toml` usando `dep.workspace = true` (ej. `bevy.workspace = true`, `serde.workspace = true`, `ron.workspace = true`, `core.workspace = true`) o `{ path = \"../<crate>\" }` para crates locales. NUNCA pongas una versión distinta de `bevy`/`ron`/`serde` a la del root `Cargo.toml`.\n"
                    "- Incluye en `[dependencies]` TODOS los crates locales o externos importados con `use ...` en este crate."
                    + (f"\n\nROOT `Cargo.toml` ACTUAL (referencia de `[workspace.dependencies]`):\n```toml\n{root_cargo_txt}\n```" if root_cargo_txt else "")
                )
            if project.specification:
                extra_sections.append(
                    f"STACK DEL PROYECTO (extracto de especificación):\n{project.specification[:1200]}"
                )
        undef_in_src = _find_undefined_python_names(src_content) if (source_rel.endswith(".py") and src_path.is_file()) else []
        if undef_in_src:
            extra_sections.append(
                f"⚠️ TODOS LOS SÍMBOLOS SIN DEFINIR/IMPORTAR EN `{source_rel}` (detectados por AST):\n"
                f"{', '.join(undef_in_src[:20])}\n"
                "Corrige e importa TODOS estos símbolos de una sola vez en esta entrega."
            )
        sym_map = build_workspace_symbol_map(project.workspace_path, exclude_files=[source_rel], max_chars=1800)
        if sym_map:
            extra_sections.append(f"MAPA VIVO DE CONTRATOS DEL WORKSPACE (para saber de dónde importar cada símbolo):\n{sym_map}")
        if consumer_rel and (ws / consumer_rel).is_file():
            cons_txt = (ws / consumer_rel).read_text(encoding="utf-8", errors="ignore")[:4500]
            cons_lang = "toml" if consumer_rel.endswith(".toml") else ("rust" if consumer_rel.endswith(".rs") else code_lang)
            extra_sections.append(f"ARCHIVO CONSUMIDOR QUE FALLÓ (`{consumer_rel}`):\n```{cons_lang}\n{cons_txt}\n```")

        sibling = "app/schemas.py" if source_rel.endswith("models.py") else ("app/models.py" if source_rel.endswith("schemas.py") else "")
        if sibling and sibling != consumer_rel and (ws / sibling).is_file():
            sib_txt = (ws / sibling).read_text(encoding="utf-8", errors="ignore")[:3000]
            extra_sections.append(f"CONTRATO COMPLEMENTARIO (`{sibling}`):\n```python\n{sib_txt}\n```")

        repair_prompt = (
            f"PROYECTO: {project.name}\n\n"
            f"TAREA DE AUTO-REPARACIÓN DE CONTRATO EN `{source_rel}`:\n"
            f"Al ejecutar las pruebas de la tarea `{task.title}`, ocurrió un desajuste de contrato "
            f"en `{source_rel}`: `{symbol}` -> {missing_member}.\n\n"
            f"ERROR EXACTO:\n{err_tail[-1200:]}\n\n"
            f"CONTENIDO ACTUAL DE `{source_rel}`:\n```{code_lang}\n{src_content}\n```\n\n"
            + ("\n\n".join(extra_sections) + "\n\n" if extra_sections else "")
            + f"INSTRUCCIONES:\n"
            f"1. Corrige `{source_rel}` resolviendo el error exacto reportado arriba y manteniendo compatibilidad con el resto del proyecto.\n"
            f"2. Devuelve ÚNICAMENTE el archivo `{source_rel}` COMPLETO en un bloque:\n"
            f"<<<FILE: {source_rel}>>>\n...código completo...\n<<<END_FILE>>>"
        )

        repair_ctx = max(task.num_ctx, 6144) if project.compute_mode == "gpu_ram" else task.num_ctx
        repair_feedback = ""
        has_gemini = bool((settings.gemini_api_key or "").strip())
        if repeat_count >= 2 and has_gemini:
            # Si ya fallaron 2 reparaciones locales sobre el mismo archivo, ir directo a Gemini
            repair_ladder: list[tuple[str, str]] = [
                ("gemini", project.active_gemini_model or project.gemini_model or settings.gemini_default_model)
            ]
        else:
            repair_ladder = [("ollama", repair_model), ("ollama", repair_model)]
            if has_gemini:
                repair_ladder.append(("gemini", project.active_gemini_model or project.gemini_model or settings.gemini_default_model))

        for rep_try, (rep_provider, rep_model) in enumerate(repair_ladder, start=1):
            prompt_to_send = repair_prompt + (
                f"\n\nCORRECCIÓN DEL INTENTO ANTERIOR ({rep_try - 1}/{len(repair_ladder)}):\n{repair_feedback}"
                if repair_feedback
                else ""
            )
            try:
                if rep_provider == "ollama":
                    output_text, _ = await self._run_ollama_once(
                        settings.ollama_base_url,
                        rep_model,
                        prompt_to_send,
                        repair_ctx,
                        st=st,
                    )
                else:
                    activity_log.emit(
                        f"🔧 Escalando auto-reparación cruzada de `{source_rel}` a Gemini ({rep_model}) tras 2 intentos locales...",
                        source="gemini",
                        level="warn",
                    )
                    output_text, used_g, iid = await self._run_gemini_once(
                        settings.gemini_api_key,
                        project,
                        prompt_to_send,
                        rep_model,
                    )
                    rep_model = used_g
                    if used_g:
                        project.active_gemini_model = used_g
                        project.gemini_model = used_g
                    if iid:
                        project.gemini_interaction_id = iid
            except Exception as exc:
                activity_log.emit(
                    f"Auto-reparación cruzada en `{source_rel}` (intento {rep_try}/{len(repair_ladder)}) falló al invocar {rep_provider}: {exc}",
                    source=rep_provider,
                    level="warn",
                )
                continue

            proposals = extract_file_proposals(output_text, project.workspace_path, default_target_files=[source_rel])
            target_props = [p for p in proposals if p.path.replace("\\", "/").lstrip("./") == source_rel and p.diff.strip()]
            if not target_props:
                repair_feedback = f"No devolviste un bloque válido `<<<FILE: {source_rel}>>> ... <<<END_FILE>>>` con cambios."
                activity_log.emit(
                    f"Auto-reparación cruzada en `{source_rel}` (intento {rep_try}/{len(repair_ladder)}) no produjo cambios válidos.",
                    source=rep_provider,
                    level="warn",
                )
                continue

            rep_snapshot = snapshot_files(project.workspace_path, [source_rel])
            apply_file_proposals(project.workspace_path, target_props)
            py_chk = await asyncio.to_thread(_verify_python_written_files, project.workspace_path, [source_rel])
            if py_chk.get("ok", True) and source_rel.endswith((".ts", ".tsx")):
                py_chk = await asyncio.to_thread(_verify_ts_single_file, project.workspace_path, source_rel)
            if py_chk.get("ok", True) and source_rel.endswith("Cargo.toml"):
                py_chk = await asyncio.to_thread(_verify_cargo_toml_file, project.workspace_path, source_rel)
            if not py_chk.get("ok", True):
                restore_files(project.workspace_path, rep_snapshot)
                chk_err = (py_chk.get("output") or "").strip()[-800:]
                first_line = chk_err.splitlines()[-1][:140] if chk_err else py_chk.get("command", "")
                repair_feedback = (
                    f"Tu archivo `{source_rel}` anterior falló `{py_chk.get('command')}`:\n{chk_err}\n"
                    "Corrige TODOS los imports/variables sin definir "
                    f"y entrega `{source_rel}` completo."
                )
                activity_log.emit(
                    f"Auto-reparación cruzada en `{source_rel}` (intento {rep_try}/{len(repair_ladder)}) no pasó validación ({first_line}); revertida.",
                    source=rep_provider,
                    level="warn",
                )
                continue

            activity_log.emit(
                f"✅ Auto-reparación cruzada completada en `{source_rel}` por {rep_provider}:{rep_model} (intento {rep_try}/{len(repair_ladder)}). Re-verificando Tarea #{task.order + 1}...",
                source=rep_provider,
                level="ok",
            )
        # Los manifiestos Cargo.toml y archivos de datos (.ron/.json) ya reparados NO deben revertirse
        # si la tarea padre necesita otro reintento.
            preserve_across_retries = mismatch.get("kind") in (
                "cargo_manifest_error",
                "cargo_missing_member_manifest",
                "cargo_workspace_members",
                "cargo_dependency_error",
                "data_schema_mismatch",
                "rust_sibling_compile_error",
            )
            if parent_snapshot is not None and not preserve_across_retries:
                for k, v in rep_snapshot.items():
                    if k not in parent_snapshot:
                        parent_snapshot[k] = v
            return True

        return False

    async def _execute_single_task(
        self,
        project: Project,
        task: Task,
        st: AutopilotState,
        *,
        escalate_on_fail: bool,
    ) -> bool:
        settings = self.storage.load_settings()
        has_gemini = bool(settings.gemini_api_key.strip())
        upgrade_local_model = ""
        if project.compute_mode == "gpu_ram" and task.active_model and task.active_model != "gemini":
            if any(tag in task.active_model for tag in ("1.5b", "3b")):
                try:
                    ost = await OllamaClient(settings.ollama_base_url).get_status()
                    coders = [
                        m for m in ost.get("models", [])
                        if ("coder" in m["name"].lower() or "code" in m["name"].lower())
                        and m["name"] != task.active_model
                    ]
                    if coders:
                        coders.sort(key=lambda x: x["size_gb"], reverse=True)
                        upgrade_local_model = coders[0]["name"]
                except Exception:
                    pass
        ladder = self._build_attempt_ladder(
            task,
            has_gemini_key=has_gemini,
            escalate_on_fail=escalate_on_fail,
            upgrade_local_model=upgrade_local_model,
        )

        # Verificar y reclamar Issue en GitHub Scrum (anti-pisada con colegas)
        github_repo_slug = ""
        if task.github_issue_number:
            git_st_claim = await asyncio.to_thread(get_git_status, project.workspace_path)
            if git_st_claim.get("is_github") and git_st_claim.get("connected"):
                github_repo_slug = git_st_claim["repo_name"]
                claim = await asyncio.to_thread(
                    claim_github_issue,
                    github_repo_slug,
                    task.github_issue_number,
                    task.github_epic_issue_number,
                )
                if not claim.get("allowed", True):
                    if claim.get("reason") == "closed":
                        task.status = "done"
                        task.updated_at = utc_now_iso()
                        self.storage.save_project(project)
                        return True
                    # Otro colega ya la tiene 'En proceso': marcar localmente y saltar a la siguiente libre
                    task.status = "in_progress"
                    task.updated_at = utc_now_iso()
                    self.storage.save_project(project)
                    return True

        task.status = "in_progress"
        task.updated_at = utc_now_iso()
        self.storage.save_project(project)

        feedback = ""
        last_failure_reason = ""
        preserved_repaired_files: list[str] = []
        for attempt_idx, (provider, model_name) in enumerate(ladder, start=1):
            cross_repairs_done = 0
            if st.stop_requested:
                task.status = "pending"
                self.storage.save_project(project)
                if github_repo_slug and task.github_issue_number:
                    await asyncio.to_thread(
                        release_github_issue,
                        github_repo_slug,
                        task.github_issue_number,
                        completed=False,
                    )
                return False

            user_prompt, budget = self.prompt_builder(project, task, feedback)
            tag = f"[Tarea #{task.order + 1} • Intento {attempt_idx}/{len(ladder)}]"

            try:
                if provider == "ollama":
                    # Ajustar num_ctx adaptativamente según hardware real (VRAM + RAM), modelo y modo
                    ctx_plan = compute_effective_num_ctx(
                        configured_ctx=task.num_ctx,
                        total_input_tokens=budget["total_input_tokens"],
                        compute_mode=project.compute_mode,
                        model_name=model_name,
                    )
                    effective_ctx = ctx_plan["effective_ctx"]
                    activity_log.emit(
                        f"{tag} Ejecutando '{task.title}' en Ollama ({model_name}, modo={project.compute_mode}, ctx={effective_ctx}, ~{budget['total_input_tokens']:,} tok)...",
                        source="ollama",
                        level="info",
                    )
                    output_text, stats = await self._run_ollama_once(
                        settings.ollama_base_url,
                        model_name,
                        user_prompt,
                        effective_ctx,
                        st=st,
                    )
                    used_provider = f"ollama:{model_name}"
                    activity_log.emit(
                        f"{tag} Ollama terminó: {stats.get('output_tokens', 0)} tok ({stats.get('tokens_per_sec', 0)} tok/s).",
                        source="ollama",
                        level="ok",
                    )
                else:
                    st.live_output = f"Escalando '{task.title}' a Gemini ({project.active_gemini_model or project.gemini_model})...\n"
                    activity_log.emit(
                        f"{tag} Escalando '{task.title}' a Gemini ({project.active_gemini_model or project.gemini_model})...",
                        source="gemini",
                        level="info",
                    )
                    output_text, used_gem, iid = await self._run_gemini_once(
                        settings.gemini_api_key,
                        project,
                        user_prompt,
                        settings.gemini_default_model,
                    )
                    st.live_output = output_text
                    used_provider = f"gemini:{used_gem}"
                    project.active_gemini_model = used_gem
                    project.gemini_model = used_gem
                    if iid:
                        project.gemini_interaction_id = iid
            except Exception as exc:
                activity_log.emit(
                    f"{tag} Error ejecutando {provider}:{model_name}: {exc}",
                    source="ollama" if provider == "ollama" else "gemini",
                    level="warn",
                )
                feedback = f"El intento anterior falló con error: {exc}"
                continue

            proposals = extract_file_proposals(
                output_text,
                project.workspace_path,
                default_target_files=task.target_files,
            )
            real_proposals = [p for p in proposals if p.is_new or (p.diff and p.diff.strip())]
            # Exigir que al menos uno de los target_files haya sido creado/modificado (evita falsos positivos en context_files)
            if task.target_files and real_proposals:
                target_set = {t.strip().lstrip("./") for t in task.target_files if t.strip()}
                real_proposals = [p for p in real_proposals if p.path.lstrip("./") in target_set]

            task.last_output = output_text
            task.last_provider = used_provider
            task.last_proposals = proposals
            task.updated_at = utc_now_iso()
            self.storage.save_project(project)

            if not real_proposals:
                # Solo permitir continuar sin diff si el archivo ya tiene cambios locales pendientes en Git
                # (ej. tras una interrupción previa). Si el archivo está limpio en Git, el modelo NO aplicó la tarea.
                ws_chk = Path(project.workspace_path).expanduser().resolve()
                target_set_chk = {t.strip().lstrip("./") for t in (task.target_files or []) if t.strip()}
                git_st_chk = await asyncio.to_thread(get_git_status, project.workspace_path)
                dirty_paths = {
                    line[3:].strip().replace("\\", "/").lstrip("./")
                    for line in (git_st_chk.get("changed_files") or [])
                    if len(line) > 3
                }
                matching_existing = [
                    p for p in proposals
                    if (not target_set_chk or p.path.lstrip("./") in target_set_chk)
                    and p.path.replace("\\", "/").lstrip("./") in dirty_paths
                    and (ws_chk / p.path.lstrip("./")).is_file()
                    and (ws_chk / p.path.lstrip("./")).stat().st_size > 0
                ]
                if matching_existing:
                    activity_log.emit(
                        f"{tag} Archivo ya presente e idéntico en disco ({', '.join(p.path for p in matching_existing)}). Ejecutando verificación y auto-reparación cruzada...",
                        source="audit",
                        level="info",
                    )
                    real_proposals = matching_existing
                else:
                    activity_log.emit(
                        f"{tag} El modelo no produjo cambios reales en los archivos ({len(proposals)} bloques sin diff). Escalando al siguiente intento...",
                        source="audit",
                        level="warn",
                    )
                    feedback = (
                        "Tu respuesta anterior NO modificó realmente el archivo objetivo (quedó idéntico o sin formato <<<FILE: ruta>>> ... <<<END_FILE>>>). "
                        "Aplica los cambios exactos solicitados y entrega el archivo COMPLETO."
                    )
                    continue

            # Guardar snapshot antes de escribir en disco para rollback seguro
            snapshot = snapshot_files(project.workspace_path, [p.path for p in real_proposals])
            written = apply_file_proposals(project.workspace_path, real_proposals)

            # Validar que el modelo haya entregado TODOS los target_files que aún no existen en disco
            ws_root = Path(project.workspace_path).expanduser().resolve()
            written_norm = {w.replace("\\", "/").lstrip("./") for w in written}
            missing_targets = [
                t for t in (task.target_files or [])
                if t.replace("\\", "/").lstrip("./") not in written_norm
                and not (ws_root / t).exists()
            ]
            if missing_targets:
                restore_files(project.workspace_path, snapshot)
                last_failure_reason = (
                    f"Entrega incompleta: faltaron los archivos objetivo {', '.join(missing_targets)} "
                    f"(solo entregó {', '.join(written)})."
                )
                activity_log.emit(
                    f"{tag} Entrega incompleta: faltan {len(missing_targets)} archivo(s) objetivo ({', '.join(missing_targets)}). Reintentando...",
                    source="audit",
                    level="warn",
                )
                feedback = (
                    f"Tu respuesta anterior estuvo INCOMPLETA: solo entregaste {', '.join(written)}, "
                    f"pero esta tarea exige crear/actualizar TODOS estos archivos: {', '.join(task.target_files)}.\n"
                    f"Archivos faltantes: {', '.join(missing_targets)}.\n"
                    "Entrega TODOS los archivos completos usando un bloque `<<<FILE: ruta>>> ... <<<END_FILE>>>` por cada archivo."
                )
                continue

            # Si la tarea solo crea/edita scaffold o docs (Cargo.toml, Makefile, README.md, etc.) y aún no hay fuentes,
            # no ejecutar build todavía para evitar falsos errores como "failed to load manifest for workspace member"
            scaffold_names = {
                "makefile", "readme.md", "decisions.md", ".gitignore", ".env.example", "license",
                "cargo.toml", "package.json", "tsconfig.json", "pyproject.toml", "go.mod", "pom.xml",
            }
            only_scaffold_or_docs = all(
                (Path(w).name.lower() in scaffold_names or Path(w).suffix.lower() in (".md", ".txt", ".toml"))
                for w in written
            )
            source_exts = {".java", ".py", ".c", ".cpp", ".h", ".asm", ".s", ".rs", ".go", ".js", ".ts"}
            has_any_source = any(
                f.is_file() and f.suffix.lower() in source_exts
                for f in ws_root.rglob("*")
            ) if ws_root.exists() else False

            if only_scaffold_or_docs and (not has_any_source or all(Path(w).suffix.lower() in (".md", ".txt") for w in written)):
                # Validación estructural específica si se escribió un Makefile
                mk_error = ""
                for w in written:
                    if Path(w).name.lower() == "makefile":
                        mk_path = ws_root / w
                        mk_txt = mk_path.read_text(encoding="utf-8", errors="replace") if mk_path.exists() else ""
                        if "\t" not in mk_txt:
                            mk_error = "El Makefile no usa tabulaciones (TAB) en sus recetas."
                        elif re.search(r"^\s*all\s*:\s*$", mk_txt, re.MULTILINE) and re.search(r"\.o\s*:", mk_txt):
                            mk_error = "La regla 'all:' no declara el archivo objeto (.o) o ejecutable como dependencia."
                        else:
                            for var_name in ("AS", "LD", "CC", "ASM"):
                                if f"$({var_name})" in mk_txt:
                                    m_def = re.search(rf"^\s*{var_name}\s*[:?+]?=\s*([^\s#\n]+)", mk_txt, re.MULTILINE)
                                    if not m_def:
                                        mk_error = f"El Makefile usa $({var_name}) pero nunca define la variable {var_name}."
                                        break
                                    bin_val = m_def.group(1).strip()
                                    # Si es una asignación simple (no condicional) y el binario no existe en el sistema
                                    if not bin_val.startswith("$") and "ifneq" not in mk_txt and not shutil.which(bin_val):
                                        mk_error = (
                                            f"El Makefile asigna {var_name}={bin_val}, pero '{bin_val}' no está instalado en este equipo. "
                                            "Usa un ensamblador/compilador instalado (ej. arm-none-eabi-as/ld) o autodetección con ifneq."
                                        )
                                        break
                if mk_error:
                    restore_files(project.workspace_path, snapshot)
                    activity_log.emit(
                        f"{tag} Makefile inválido ({mk_error}). Revertido; reintentando con modelo superior...",
                        source="git",
                        level="warn",
                    )
                    feedback = (
                        f"El Makefile anterior tiene un error estructural: {mk_error}\n"
                        "Corrige el Makefile definiendo todas las variables (AS, LD, QEMU, etc.), "
                        "declarando correctamente las dependencias (ej. all: ahorcado / ahorcado: ahorcado.o / ahorcado.o: ahorcado.s) "
                        "y usando tabulaciones reales en cada receta."
                    )
                    continue

                activity_log.emit(
                    f"{tag} Cambios de documentación/scaffold aplicados ({', '.join(written)}). Verificación de build diferida hasta existir código fuente.",
                    source="system",
                    level="ok",
                )
                verify_res = {"ran": False, "command": "", "ok": True, "exit_code": 0, "output": "Scaffold/docs OK"}
            else:
                activity_log.emit(
                    f"{tag} Cambios aplicados temporalmente ({', '.join(written)}). Ejecutando pruebas/compilación...",
                    source="system",
                    level="info",
                )
                py_check = await asyncio.to_thread(
                    _verify_python_written_files,
                    project.workspace_path,
                    written,
                )
                if not py_check.get("ok", True):
                    verify_res = {
                        "ran": True,
                        "command": py_check.get("command", "python import check"),
                        "ok": False,
                        "exit_code": 1,
                        "output": py_check.get("output", ""),
                    }
                else:
                    # En Cargo Workspaces: si esta tarea escribió `crates/<nombre>/src/*.rs` y aún no existe
                    # `crates/<nombre>/Cargo.toml` o no está registrado en root `Cargo.toml`, auto-crearlo/registrarlo
                    # con Ollama local antes de correr `cargo test --workspace` para que el nuevo crate sí se compile.
                    ws_root = Path(project.workspace_path).expanduser().resolve()
                    root_cargo = ws_root / "Cargo.toml"
                    if root_cargo.is_file():
                        seen_crates: set[str] = set()
                        for w_rel in list(written):
                            m_crate = re.match(r"^(crates/[A-Za-z0-9_-]+)/src/.+\.rs$", w_rel.replace("\\", "/").lstrip("./"))
                            if not m_crate:
                                continue
                            crate_dir = m_crate.group(1)
                            if crate_dir in seen_crates:
                                continue
                            seen_crates.add(crate_dir)
                            member_toml = f"{crate_dir}/Cargo.toml"
                            if not (ws_root / member_toml).is_file():
                                created_mf = await self._attempt_cross_file_repair(
                                    project,
                                    task,
                                    {
                                        "kind": "cargo_missing_member_manifest",
                                        "source_file": member_toml,
                                        "consumer_file": w_rel,
                                        "symbol": crate_dir,
                                        "missing_member": f"manifiesto [package] y [dependencies] para `{crate_dir}` acorde a `{w_rel}`",
                                        "allow_create": True,
                                    },
                                    f"Nuevo crate `{crate_dir}` creado en `{w_rel}` sin `{member_toml}`.",
                                    settings,
                                    st,
                                    parent_snapshot=snapshot,
                                )
                                if created_mf:
                                    if member_toml not in written:
                                        written.append(member_toml)
                                    if member_toml not in preserved_repaired_files:
                                        preserved_repaired_files.append(member_toml)
                            if (ws_root / member_toml).is_file():
                                try:
                                    root_txt = root_cargo.read_text(encoding="utf-8", errors="ignore")
                                except Exception:
                                    root_txt = ""
                                if f'"{crate_dir}"' not in root_txt and f"'{crate_dir}'" not in root_txt:
                                    updated_root = await self._attempt_cross_file_repair(
                                        project,
                                        task,
                                        {
                                            "kind": "cargo_workspace_members",
                                            "source_file": "Cargo.toml",
                                            "consumer_file": member_toml,
                                            "symbol": "Cargo.toml",
                                            "missing_member": f"agregar `\"{crate_dir}\"` a `[workspace].members`",
                                        },
                                        f"El crate `{crate_dir}` ya tiene `{member_toml}` pero falta en `[workspace].members` de `Cargo.toml`.",
                                        settings,
                                        st,
                                        parent_snapshot=snapshot,
                                    )
                                    if updated_root:
                                        if "Cargo.toml" not in written:
                                            written.append("Cargo.toml")
                                        if "Cargo.toml" not in preserved_repaired_files:
                                            preserved_repaired_files.append("Cargo.toml")
                    verify_res = await asyncio.to_thread(
                        run_verify_command,
                        project.workspace_path,
                        project.verify_command,
                    )

            if not verify_res.get("ok", True):
                err_tail = (verify_res.get("output") or "")[-1800:]

                # Auto-reparación cruzada en Ollama local si el error está en otro archivo del workspace (ej. app/models.py)
                repaired_file_counts: dict[str, int] = {}
                while cross_repairs_done < 4 and not verify_res.get("ok", True):
                    mismatch = _detect_cross_file_mismatch(
                        err_tail,
                        project.workspace_path,
                        task.target_files or [],
                        project_spec=project.specification or "",
                    )
                    if not mismatch:
                        break
                    cross_repairs_done += 1
                    src_f = mismatch["source_file"]
                    prev_repeats = repaired_file_counts.get(src_f, 0)
                    repaired_file_counts[src_f] = prev_repeats + 1
                    repaired = await self._attempt_cross_file_repair(
                        project,
                        task,
                        mismatch,
                        err_tail,
                        settings,
                        st,
                        parent_snapshot=snapshot,
                        repeat_count=prev_repeats,
                    )
                    if not repaired:
                        break
                    if mismatch["source_file"] not in written:
                        written.append(mismatch["source_file"])
                    if mismatch["source_file"] not in preserved_repaired_files:
                        preserved_repaired_files.append(mismatch["source_file"])
                    py_check2 = await asyncio.to_thread(
                        _verify_python_written_files,
                        project.workspace_path,
                        written,
                    )
                    if not py_check2.get("ok", True):
                        verify_res = {
                            "ran": True,
                            "command": py_check2.get("command", "python import check"),
                            "ok": False,
                            "exit_code": 1,
                            "output": py_check2.get("output", ""),
                        }
                    else:
                        verify_res = await asyncio.to_thread(
                            run_verify_command,
                            project.workspace_path,
                            project.verify_command,
                        )
                    err_tail = (verify_res.get("output") or "")[-1800:]

            if not verify_res.get("ok", True):
                restore_files(project.workspace_path, snapshot)
                err_tail = (verify_res.get("output") or "")[-1800:]
                last_failure_reason = f"Falló `{verify_res.get('command')}`:\n{err_tail}"

                # Si falta una dependencia externa, intentar auto-instalarla de forma segura (sin sudo)
                dep_info = _detect_missing_dependency(err_tail, project.workspace_path)
                if dep_info:
                    raw_cmd = (dep_info.get("install_command") or "").strip()
                    sub_cmd = raw_cmd.split("&&", 1)[1].strip() if raw_cmd.startswith("cd ") and "&&" in raw_cmd else raw_cmd
                    safe_prefixes = (
                        ".venv/bin/pip install ",
                        "pip install ",
                        "pip3 install ",
                        "uv pip install ",
                        "pnpm add ",
                        "npm install ",
                        "go get ",
                        "cargo add ",
                    )
                    auto_installed = False
                    if (
                        any(sub_cmd.startswith(p) for p in safe_prefixes)
                        and not any(bad in sub_cmd for bad in (";", "|", "`", "$(", "&&", "sudo "))
                    ):
                        activity_log.emit(
                            f"📦 Auto-instalando dependencia faltante ({dep_info['ecosystem']}): {sub_cmd}...",
                            source="system",
                            level="warn",
                        )
                        try:
                            import shlex as _shlex
                            proc = await asyncio.to_thread(
                                subprocess.run,
                                _shlex.split(sub_cmd),
                                cwd=project.workspace_path,
                                capture_output=True,
                                text=True,
                                timeout=180,
                            )
                            if proc.returncode == 0:
                                auto_installed = True
                                activity_log.emit(
                                    f"✅ Dependencia '{dep_info['package']}' instalada automáticamente. Re-verificando Tarea #{task.order + 1}...",
                                    source="system",
                                    level="ok",
                                )
                        except Exception as exc:
                            activity_log.emit(
                                f"No se pudo auto-instalar '{dep_info['package']}': {exc}",
                                source="system",
                                level="warn",
                            )

                    if auto_installed:
                        # Re-ejecutar verificación sin perder los cambios de la tarea; si aún falla otro error, sigue el flujo normal
                        feedback = (
                            f"La dependencia faltante `{dep_info['package']}` ya fue instalada automáticamente. "
                            f"Si hubo otros errores en la salida anterior:\n{err_tail}\n"
                            "Corrige cualquier error restante y entrega los archivos completos."
                        )
                        continue

                    task.status = "blocked"
                    task.missing_dependency = dep_info
                    task.block_reason = (
                        f"Falta dependencia ({dep_info['ecosystem']}): {dep_info['package']}\n"
                        f"Instala con: {dep_info['install_command']}\n\n{err_tail}"
                    )[:2000]
                    task.updated_at = utc_now_iso()
                    self.storage.save_project(project)
                    activity_log.emit(
                        f"📦 Dependencia faltante en Tarea #{task.order + 1}: {dep_info['package']} — ejecuta: {dep_info['install_command']}",
                        source="system",
                        level="error",
                    )
                    if github_repo_slug and task.github_issue_number:
                        await asyncio.to_thread(
                            release_github_issue,
                            github_repo_slug,
                            task.github_issue_number,
                            completed=False,
                        )
                    return False

                contract_hint, hint_rel_path = _extract_import_contract_hint(err_tail, project.workspace_path)
                if hint_rel_path and hint_rel_path not in (task.context_files or []) and hint_rel_path not in (task.target_files or []):
                    task.context_files = [*(task.context_files or []), hint_rel_path]
                    self.storage.save_project(project)

                activity_log.emit(
                    f"{tag} Falló verificación ({verify_res.get('command')}). Cambios revertidos; reintentando con el error...",
                    source="git",
                    level="warn",
                )
                feedback = (
                    f"Los cambios anteriores fallaron al ejecutar `{verify_res.get('command')}`.\n"
                    f"Error del compilador/pruebas:\n{err_tail}\n"
                    f"{contract_hint}\n"
                    "Corrige el error manteniendo los requisitos de la tarea y entrega los archivos completos."
                )
                continue

            # ¡Compilación/pruebas exitosas! Marcar tarea completada y actualizar memoria
            task.status = "done"
            task.block_reason = ""
            task.missing_dependency = None
            task.updated_at = utc_now_iso()
            entry = f"- [Hecha] {task.title} -> archivos: {', '.join(written)}"
            if entry not in project.project_memory:
                project.project_memory = (project.project_memory.rstrip() + "\n" + entry + "\n").lstrip()
            self.storage.save_project(project)

            activity_log.emit(
                f"✅ Tarea #{task.order + 1} '{task.title}' verificada y completada ({used_provider}).",
                source="system",
                level="ok",
            )
            if github_repo_slug and task.github_issue_number:
                await asyncio.to_thread(
                    release_github_issue,
                    github_repo_slug,
                    task.github_issue_number,
                    completed=True,
                )

            # Si git_commit_mode == "auto", hacer commit automático de este hito verificado
            if project.git_commit_mode == "auto":
                git_st = await asyncio.to_thread(get_git_status, project.workspace_path)
                if git_st.get("is_repo") and not git_st.get("clean"):
                    diff_summary = await asyncio.to_thread(get_git_diff_summary, project.workspace_path)
                    ai_res = await asyncio.to_thread(
                        ai_verify_and_generate_commit,
                        workspace_path=project.workspace_path,
                        task_title=task.title,
                        task_description=task.description,
                        verify_result=verify_res,
                        diff_summary=diff_summary,
                        verifier_provider=project.git_verifier_provider,
                        gemini_api_key=settings.gemini_api_key,
                        gemini_model=project.gemini_model or settings.gemini_default_model,
                        sticky_gemini_model=project.active_gemini_model,
                        ollama_base_url=settings.ollama_base_url,
                    )
                    # Conservar el modelo activo si hubo fallback, sin sobrescribir gemini_interaction_id
                    if ai_res.get("used_model") and ai_res["used_model"] != project.active_gemini_model:
                        project.active_gemini_model = ai_res["used_model"]
                        project.gemini_model = ai_res["used_model"]
                        self.storage.save_project(project)

                    commit_paths = list(dict.fromkeys([*written, *preserved_repaired_files]))
                    commit_msg = ai_res.get("commit_message") or f"feat: {task.title}"
                    commit_msg = append_closes_issue_to_commit(commit_msg, task.github_issue_number)
                    c_res = await asyncio.to_thread(
                        execute_git_commit,
                        project.workspace_path,
                        commit_msg,
                        commit_paths,
                    )
                    if c_res.get("ok"):
                        activity_log.emit(
                            f"Commit automático ({c_res.get('commit_hash', '')}): {commit_msg.splitlines()[0]}",
                            source="git",
                            level="ok",
                        )
                    else:
                        activity_log.emit(
                            f"No se pudo crear commit automático: {c_res.get('output', '')}",
                            source="git",
                            level="warn",
                        )

            return True

        # Si agotó todos los intentos sin compilar, guardar motivo y liberar bloqueo en GitHub
        task.status = "blocked"
        task.missing_dependency = None
        task.block_reason = (last_failure_reason or feedback or "No pasó la verificación tras agotar los intentos.").strip()[:2000]
        task.updated_at = utc_now_iso()
        self.storage.save_project(project)
        short_reason = task.block_reason.splitlines()[0][:180]
        activity_log.emit(
            f"⛔ Tarea #{task.order + 1} bloqueada: {short_reason}",
            source="system",
            level="error",
        )
        if github_repo_slug and task.github_issue_number:
            await asyncio.to_thread(
                release_github_issue,
                github_repo_slug,
                task.github_issue_number,
                completed=False,
            )
        return False
