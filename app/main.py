from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app.activity_log import activity_log
from app.autopilot import AutopilotManager
from app.gemini_planner import (
    GEMINI_AVAILABLE_MODELS,
    LOCAL_WORKER_SYSTEM_PROMPT,
    GeminiPlanner,
    format_models_for_ui,
)
from app.git_verifier import (
    ai_verify_and_generate_commit,
    detect_toolchain_health,
    detect_verify_command,
    execute_git_commit,
    execute_git_push,
    get_git_diff_summary,
    get_git_status,
    run_verify_command,
)
from app.github_scrum import (
    append_closes_issue_to_commit,
    claim_github_issue,
    ensure_github_repo_for_project,
    get_gh_cli_status,
    publish_tasks_to_github,
    release_github_issue,
    sync_tasks_from_github,
)
from app.models import (
    AppSettings,
    ComputeMode,
    FileProposal,
    GitCommitMode,
    GitVerifierProvider,
    Project,
    Task,
    TaskStatus,
    utc_now_iso,
)
from app.ollama_client import (
    OllamaClient,
    compute_effective_num_ctx,
    filter_models_for_compute_mode,
    get_gpu_vram_info,
    get_recommended_models_for_mode,
    get_system_ram_gb,
    reassign_tasks_for_compute_mode,
)
from app.storage import Storage
from app.workspace import (
    apply_file_proposals,
    build_relative_import_guide,
    build_workspace_symbol_map,
    estimate_tokens,
    extract_file_proposals,
    get_language_strict_rules,
    read_context_files,
    read_workspace_codebase,
    scan_workspace_tree,
)

BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = BASE_DIR / "static"

storage = Storage()
app = FastAPI(title="Gestor de Modelos IA", version="0.1.0")


@app.middleware("http")
async def disable_static_cache(request, call_next):
    response = await call_next(request)
    if request.url.path == "/" or request.url.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
    return response


# --- Request DTOs ---


class SettingsUpdateRequest(BaseModel):
    gemini_api_key: Optional[str] = None
    gemini_default_model: Optional[str] = None
    ollama_base_url: Optional[str] = None
    vram_limit_mb: Optional[int] = None


class ProjectCreateRequest(BaseModel):
    name: str
    workspace_path: str
    specification: str = ""
    gemini_model: str = "gemini-4-hydrogen"


class ProjectUpdateRequest(BaseModel):
    name: Optional[str] = None
    workspace_path: Optional[str] = None
    specification: Optional[str] = None
    project_memory: Optional[str] = None
    gemini_model: Optional[str] = None
    git_commit_mode: Optional[GitCommitMode] = None
    git_verifier_provider: Optional[GitVerifierProvider] = None
    compute_mode: Optional[ComputeMode] = None
    graphical_mode: Optional[bool] = None
    verify_command: Optional[str] = None
    github_sprint: Optional[str] = None


class ComputeModeRequest(BaseModel):
    compute_mode: ComputeMode
    reassign_tasks: bool = True


class OllamaPullRequest(BaseModel):
    models: list[str]
    project_id: Optional[str] = None


class PlanProjectRequest(BaseModel):
    gemini_model: Optional[str] = None
    replace_existing: bool = True
    include_existing_code: bool = True
    graphical_mode: Optional[bool] = None


class TaskCreateRequest(BaseModel):
    title: str
    description: str = ""
    instructions: str = ""
    recommended_model: str = "qwen2.5-coder:3b"
    target_files: list[str] = []
    context_files: list[str] = []
    acceptance_criteria: str = ""
    num_ctx: int = 4096


class TaskUpdateRequest(BaseModel):
    title: Optional[str] = None
    description: Optional[str] = None
    instructions: Optional[str] = None
    selected_model: Optional[str] = None
    target_files: Optional[list[str]] = None
    context_files: Optional[list[str]] = None
    acceptance_criteria: Optional[str] = None
    num_ctx: Optional[int] = None
    status: Optional[TaskStatus] = None
    summary_note: Optional[str] = None


class RunTaskRequest(BaseModel):
    provider: str = "ollama"  # "ollama" | "gemini"
    model: Optional[str] = None
    num_ctx: Optional[int] = None
    temperature: float = 0.2
    extra_feedback: str = ""


class ApplyProposalsRequest(BaseModel):
    paths: Optional[list[str]] = None
    mark_done: bool = True


class InstallDependencyRequest(BaseModel):
    task_id: Optional[str] = None
    command: Optional[str] = None


class AutopilotStartRequest(BaseModel):
    escalate_on_fail: bool = True
    stop_on_error: bool = True
    auto_split_heavy: bool = True


class GitVerifyRequest(BaseModel):
    task_id: Optional[str] = None
    custom_command: Optional[str] = None


class GitCommitRequest(BaseModel):
    message: str
    paths: Optional[list[str]] = None


# --- Helpers ---


def _get_project_or_404(project_id: str) -> Project:
    proj = storage.get_project(project_id)
    if not proj:
        raise HTTPException(status_code=404, detail="Proyecto no encontrado")
    return proj


def _get_task_or_404(project: Project, task_id: str) -> tuple[int, Task]:
    for idx, task in enumerate(project.tasks):
        if task.id == task_id:
            return idx, task
    raise HTTPException(status_code=404, detail="Tarea no encontrada")


def _build_task_prompt(project: Project, task: Task, extra_feedback: str = "") -> tuple[str, dict]:
    # Incluir también target_files que ya existan si no estaban en context_files
    all_ctx_files: list[str] = []
    for f in task.context_files + task.target_files:
        if f and f not in all_ctx_files:
            all_ctx_files.append(f)

    # Si la tarea toca routers, servicios, controladores o tests, inyectar contratos clave
    # (models.py, schemas.py) existentes para evitar desajustes de columnas/esquemas
    needs_contracts = any(
        any(k in tf.lower() for k in ("router", "service", "test", "conftest", "main.py", "controller", "handler", "api/"))
        for tf in (task.target_files or [])
    )
    if needs_contracts:
        ws_root = Path(project.workspace_path).expanduser().resolve()
        for key_rel in ("app/models.py", "app/schemas.py", "src/models.py", "src/schemas.py", "models.py", "schemas.py"):
            if key_rel not in all_ctx_files and (ws_root / key_rel).is_file():
                all_ctx_files.append(key_rel)

    context_blob, files_meta = read_context_files(
        project.workspace_path,
        all_ctx_files,
        target_files=task.target_files,
        compress_readonly=True,
    )
    saved_tokens = sum(f.get("saved_tokens", 0) for f in files_meta)

    # Memoria compacta (limitada para no inflar el contexto local)
    memory_snippet = (project.project_memory or "").strip()
    if len(memory_snippet) > 2200:
        memory_snippet = memory_snippet[-2200:]

    # Mapa Vivo de Contratos del workspace (clases, columnas ORM, campos Pydantic, firmas reales)
    symbol_map = build_workspace_symbol_map(
        project.workspace_path,
        exclude_files=task.target_files,
        max_chars=2200,
    )

    parts = [
        f"PROYECTO: {project.name}",
    ]
    if memory_snippet:
        parts.append(f"MEMORIA COMPACTA DEL PROYECTO (lo ya construido):\n{memory_snippet}")
    if symbol_map:
        parts.append(
            "MAPA VIVO DE CONTRATOS REALES DEL WORKSPACE (RESPETA ESTOS NOMBRES EXACTOS DE CLASES, COLUMNAS, CAMPOS Y FUNCIONES — NO INVENTES OTROS):\n"
            f"{symbol_map}"
        )

    import_guide = build_relative_import_guide(project.workspace_path, task.target_files, all_ctx_files)
    lang_rules = get_language_strict_rules(project.workspace_path, task.target_files)
    if import_guide or lang_rules:
        parts.append("\n".join(x for x in (import_guide, lang_rules) if x))

    parts.append(
        f"TAREA ACTUAL: {task.title}\n"
        f"DESCRIPCIÓN: {task.description}\n"
        f"ARCHIVOS OBJETIVO A CREAR/MODIFICAR: {', '.join(task.target_files) or '(definir según instrucciones)'}\n"
        f"CRITERIO DE ACEPTACIÓN: {task.acceptance_criteria or 'Código limpio y funcional.'}\n\n"
        f"INSTRUCCIONES EXACTAS:\n{task.instructions}"
    )

    if context_blob:
        parts.append(f"ARCHIVOS DE CONTEXTO MÍNIMOS:\n{context_blob}")

    if extra_feedback.strip():
        parts.append(f"CORRECCIÓN / FEEDBACK ADICIONAL DEL USUARIO:\n{extra_feedback.strip()}")

    user_prompt = "\n\n---\n\n".join(parts)

    sys_tokens = estimate_tokens(LOCAL_WORKER_SYSTEM_PROMPT)
    user_tokens = estimate_tokens(user_prompt)
    total_input_tokens = sys_tokens + user_tokens
    reserve_output = 1024
    recommended_total = total_input_tokens + reserve_output

    ctx_plan = compute_effective_num_ctx(
        configured_ctx=task.num_ctx,
        total_input_tokens=total_input_tokens,
        compute_mode=project.compute_mode,
        model_name=task.active_model or "",
    )
    effective_ctx = ctx_plan["effective_ctx"]
    configured_ctx = ctx_plan["configured_ctx"]
    auto_adjusted_ctx = ctx_plan["auto_adjusted"]

    status_level = "ok"
    if total_input_tokens > effective_ctx * 0.80:
        status_level = "danger"
    elif total_input_tokens > effective_ctx * 0.60:
        status_level = "warn"

    budget = {
        "system_tokens": sys_tokens,
        "prompt_tokens": user_tokens,
        "total_input_tokens": total_input_tokens,
        "saved_tokens": saved_tokens,
        "num_ctx": effective_ctx,
        "configured_num_ctx": configured_ctx,
        "max_auto_ctx": ctx_plan["max_auto_ctx"],
        "auto_adjusted_ctx": auto_adjusted_ctx,
        "hardware_summary": ctx_plan["hardware_summary"],
        "compute_mode": project.compute_mode,
        "recommended_min_ctx": recommended_total,
        "usage_pct": min(100, round((total_input_tokens / max(1, effective_ctx)) * 100)),
        "level": status_level,
        "files": files_meta,
    }
    return user_prompt, budget


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


autopilot = AutopilotManager(storage=storage, prompt_builder=_build_task_prompt)


# --- Activity Logs Stream (Live Process Console) ---


@app.get("/api/logs")
async def get_activity_logs(limit: int = 250, after_id: int = 0) -> dict:
    return {"entries": activity_log.recent(limit=max(1, min(limit, 1000)), after_id=after_id)}


@app.get("/api/logs/stream")
async def stream_activity_logs(after_id: int = 0) -> StreamingResponse:
    async def event_gen():
        async for entry in activity_log.stream(after_id=after_id):
            if entry.get("type") == "ping":
                yield _sse("ping", {"ts": utc_now_iso()})
            else:
                yield _sse("log", entry)

    return StreamingResponse(
        event_gen(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/api/logs/clear")
async def clear_activity_logs() -> dict:
    activity_log.clear()
    activity_log.emit("Consola limpiada.", source="system", level="info")
    return {"cleared": True}


# --- System & Settings Routes ---


@app.get("/api/status")
async def get_system_status() -> dict:
    settings = storage.load_settings()
    ollama = OllamaClient(settings.ollama_base_url)
    ollama_status = await ollama.get_status()
    gpu_info = get_gpu_vram_info()
    available_gemini = (
        await asyncio.to_thread(format_models_for_ui, settings.gemini_api_key)
        if settings.gemini_api_key.strip()
        else GEMINI_AVAILABLE_MODELS
    )

    return {
        "ollama": ollama_status,
        "gpu": gpu_info,
        "gemini": {
            "configured": bool(settings.gemini_api_key.strip()),
            "default_model": settings.gemini_default_model,
            "available_models": available_gemini,
        },
        "github_cli": await asyncio.to_thread(get_gh_cli_status),
        "vram_limit_mb": settings.vram_limit_mb,
    }


@app.get("/api/settings")
async def get_settings() -> dict:
    s = storage.load_settings()
    return {
        "gemini_api_key_set": bool(s.gemini_api_key.strip()),
        "gemini_api_key_preview": (
            f"{s.gemini_api_key[:6]}...{s.gemini_api_key[-4:]}"
            if len(s.gemini_api_key) > 12
            else ("***" if s.gemini_api_key else "")
        ),
        "gemini_default_model": s.gemini_default_model,
        "ollama_base_url": s.ollama_base_url,
        "vram_limit_mb": s.vram_limit_mb,
    }


@app.put("/api/settings")
async def update_settings(req: SettingsUpdateRequest) -> dict:
    s = storage.load_settings()
    if req.gemini_api_key is not None and req.gemini_api_key.strip():
        s.gemini_api_key = req.gemini_api_key.strip()
    if req.gemini_default_model is not None:
        s.gemini_default_model = req.gemini_default_model.strip()
    if req.ollama_base_url is not None:
        s.ollama_base_url = req.ollama_base_url.strip().rstrip("/")
    if req.vram_limit_mb is not None:
        s.vram_limit_mb = max(1024, req.vram_limit_mb)
    storage.save_settings(s)
    return await get_settings()


# --- Projects Routes ---


@app.get("/api/projects")
async def list_projects() -> list[dict]:
    return [p.model_dump(mode="json") for p in storage.list_projects()]


def _normalize_workspace_path(raw: str) -> str:
    cleaned = raw.strip()
    if cleaned.startswith("home/") and Path("/" + cleaned).exists():
        return "/" + cleaned
    return cleaned


@app.post("/api/projects")
async def create_project(req: ProjectCreateRequest) -> dict:
    project = Project(
        name=req.name.strip() or "Proyecto sin nombre",
        workspace_path=_normalize_workspace_path(req.workspace_path),
        specification=req.specification,
        gemini_model=req.gemini_model,
    )
    storage.save_project(project)
    return project.model_dump(mode="json")


@app.get("/api/projects/{project_id}")
async def get_project(project_id: str) -> dict:
    return _get_project_or_404(project_id).model_dump(mode="json")


@app.put("/api/projects/{project_id}")
async def update_project(project_id: str, req: ProjectUpdateRequest) -> dict:
    project = _get_project_or_404(project_id)
    if req.name is not None:
        project.name = req.name.strip()
    if req.workspace_path is not None:
        project.workspace_path = _normalize_workspace_path(req.workspace_path)
    if req.specification is not None:
        project.specification = req.specification
    if req.project_memory is not None:
        project.project_memory = req.project_memory
    if req.gemini_model is not None:
        project.gemini_model = req.gemini_model
    if req.git_commit_mode is not None:
        project.git_commit_mode = req.git_commit_mode
    if req.git_verifier_provider is not None:
        project.git_verifier_provider = req.git_verifier_provider
    if req.compute_mode is not None:
        project.compute_mode = req.compute_mode
    if req.graphical_mode is not None:
        project.graphical_mode = bool(req.graphical_mode)
    if req.verify_command is not None:
        project.verify_command = req.verify_command.strip()
    if req.github_sprint is not None:
        project.github_sprint = req.github_sprint.strip() or "Sprint 1"
    storage.save_project(project)
    return project.model_dump(mode="json")


@app.delete("/api/projects/{project_id}")
async def delete_project(project_id: str) -> dict:
    if not storage.delete_project(project_id):
        raise HTTPException(status_code=404, detail="Proyecto no encontrado")
    return {"deleted": True}


@app.get("/api/projects/{project_id}/workspace")
async def get_workspace_files(project_id: str) -> dict:
    project = _get_project_or_404(project_id)
    return scan_workspace_tree(project.workspace_path)


@app.get("/api/ollama/recommendations")
async def get_ollama_recommendations(compute_mode: str = "gpu_only") -> dict:
    settings = storage.load_settings()
    ollama = OllamaClient(settings.ollama_base_url)
    ollama_status = await ollama.get_status()
    gpu_info = get_gpu_vram_info()
    vram_mb = gpu_info.get("total_mb") if gpu_info.get("available") else settings.vram_limit_mb
    ram_gb = get_system_ram_gb()

    recs = get_recommended_models_for_mode(
        compute_mode=compute_mode,
        installed_models=ollama_status.get("models", []),
        gpu_vram_mb=vram_mb or 3072,
        ram_gb=ram_gb,
    )
    recs["ollama_online"] = ollama_status.get("online", False)
    recs["gpu_name"] = gpu_info.get("name", "GPU local") if gpu_info.get("available") else "Sin GPU NVIDIA"
    return recs


@app.post("/api/ollama/pull")
async def pull_ollama_models_stream(req: OllamaPullRequest) -> StreamingResponse:
    models_to_pull = [m.strip() for m in req.models if m and m.strip()]
    if not models_to_pull:
        raise HTTPException(status_code=400, detail="Debes indicar al menos un modelo para instalar.")

    settings = storage.load_settings()
    ollama = OllamaClient(settings.ollama_base_url)

    async def event_gen():
        installed_ok: list[str] = []
        try:
            for idx, model_name in enumerate(models_to_pull, start=1):
                activity_log.emit(
                    f"⬇ Descargando modelo Ollama ({idx}/{len(models_to_pull)}): '{model_name}'...",
                    source="ollama",
                    level="info",
                )
                yield _sse(
                    "model_start",
                    {"model": model_name, "index": idx, "total_models": len(models_to_pull)},
                )
                last_pct_logged = -10
                async for prog in ollama.stream_pull_model(model_name):
                    yield _sse("progress", prog)
                    pct = prog.get("pct")
                    if pct is not None and int(pct) >= last_pct_logged + 25:
                        last_pct_logged = int(pct)
                        activity_log.emit(
                            f"Descargando '{model_name}': {pct}% ({prog.get('status', '')})",
                            source="ollama",
                            level="info",
                        )

                installed_ok.append(model_name)
                activity_log.emit(
                    f"✅ Modelo Ollama '{model_name}' instalado correctamente.",
                    source="ollama",
                    level="ok",
                )
                yield _sse("model_done", {"model": model_name, "index": idx, "total_models": len(models_to_pull)})

            # Si hay un proyecto activo, reasignar tareas automáticamente para aprovechar los nuevos modelos
            reassigned = 0
            if req.project_id:
                proj = storage.get_project(req.project_id)
                if proj:
                    st_after = await ollama.get_status()
                    res_re = reassign_tasks_for_compute_mode(
                        proj.tasks,
                        st_after.get("models", []),
                        proj.compute_mode,
                    )
                    reassigned = res_re.get("reassigned", 0)
                    storage.save_project(proj)
                    if reassigned > 0:
                        activity_log.emit(
                            f"Tareas reasignadas automáticamente tras instalar modelos: {reassigned} tarea(s).",
                            source="ollama",
                            level="ok",
                        )

            yield _sse(
                "all_done",
                {"installed": installed_ok, "reassigned": reassigned},
            )
        except Exception as exc:
            activity_log.emit(
                f"Error instalando modelo en Ollama: {exc}",
                source="ollama",
                level="error",
            )
            yield _sse("error", {"message": str(exc)})

    return StreamingResponse(event_gen(), media_type="text/event-stream")


@app.post("/api/projects/{project_id}/compute-mode")
async def set_project_compute_mode(project_id: str, req: ComputeModeRequest) -> dict:
    project = _get_project_or_404(project_id)
    project.compute_mode = req.compute_mode

    settings = storage.load_settings()
    ollama = OllamaClient(settings.ollama_base_url)
    ollama_status = await ollama.get_status()
    installed = ollama_status.get("models", [])

    summary = {"reassigned": 0, "mode": req.compute_mode}
    if req.reassign_tasks:
        summary = reassign_tasks_for_compute_mode(project.tasks, installed, req.compute_mode)

    gpu_info = get_gpu_vram_info()
    vram_mb = gpu_info.get("total_mb") if gpu_info.get("available") else settings.vram_limit_mb
    recs = get_recommended_models_for_mode(
        compute_mode=req.compute_mode,
        installed_models=installed,
        gpu_vram_mb=vram_mb or 3072,
        ram_gb=get_system_ram_gb(),
    )

    storage.save_project(project)
    mode_label = "Solo GPU (100% VRAM)" if req.compute_mode == "gpu_only" else "Híbrido GPU + RAM (16GB)"
    activity_log.emit(
        f"Modo de cómputo cambiado a '{mode_label}': {summary['reassigned']} tarea(s) pendiente(s) reasignadas.",
        source="ollama",
        level="ok",
    )
    return {
        "summary": summary,
        "recommendations": recs,
        "project": project.model_dump(mode="json"),
    }


@app.post("/api/projects/{project_id}/session/reset")
async def reset_project_gemini_session(project_id: str) -> dict:
    project = _get_project_or_404(project_id)
    project.active_gemini_model = ""
    project.gemini_interaction_id = ""
    storage.save_project(project)
    activity_log.emit(
        f"Sesión de Gemini reiniciada para '{project.name}'.",
        source="gemini",
        level="info",
    )
    return project.model_dump(mode="json")


# --- Sequential Autopilot Routes ---


@app.get("/api/projects/{project_id}/autopilot/status")
async def get_autopilot_status(project_id: str) -> dict:
    _get_project_or_404(project_id)
    return autopilot.get_state(project_id)


@app.post("/api/projects/{project_id}/install-dependency")
async def install_project_dependency(project_id: str, req: InstallDependencyRequest) -> dict:
    """Instala una dependencia de proyecto (pip/pnpm/npm/go/cargo) directamente desde la UI y desbloquea la tarea."""
    project = _get_project_or_404(project_id)
    target_task = None
    if req.task_id:
        target_task = next((t for t in project.tasks if t.id == req.task_id), None)
    if not target_task:
        target_task = next((t for t in project.tasks if t.status == "blocked" and t.missing_dependency), None)

    raw_cmd = (req.command or "").strip()
    if not raw_cmd and target_task and target_task.missing_dependency:
        raw_cmd = (target_task.missing_dependency.get("install_command") or "").strip()
    if not raw_cmd:
        raise HTTPException(status_code=400, detail="No hay comando de instalación disponible.")

    # Extraer solo el subcomando tras `cd ... && ` si viene formateado así
    install_subcmd = raw_cmd.split("&&", 1)[1].strip() if raw_cmd.startswith("cd ") and "&&" in raw_cmd else raw_cmd

    allowed_prefixes = (
        ".venv/bin/pip install ",
        "pip install ",
        "pip3 install ",
        "uv pip install ",
        "pnpm add ",
        "pnpm install",
        "npm install",
        "go get ",
        "cargo add ",
    )
    if not any(install_subcmd.startswith(p) for p in allowed_prefixes) or any(
        bad in install_subcmd for bad in (";", "|", "`", "$(", "&&", "sudo ")
    ):
        raise HTTPException(
            status_code=400,
            detail=f"Por seguridad, este comando debe ejecutarse manualmente en tu terminal: {raw_cmd}",
        )

    ws_root = Path(project.workspace_path).expanduser().resolve()
    activity_log.emit(
        f"📦 Instalando dependencia en '{project.name}': {install_subcmd}...",
        source="system",
        level="info",
    )

    def _run_install() -> tuple[int, str]:
        import shlex as _shlex
        import subprocess as _sp

        proc = _sp.run(
            _shlex.split(install_subcmd),
            cwd=str(ws_root),
            capture_output=True,
            text=True,
            timeout=180,
        )
        out = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
        return proc.returncode, out[-2500:]

    try:
        rc, output = await asyncio.to_thread(_run_install)
    except Exception as exc:
        activity_log.emit(f"Error instalando dependencia ({install_subcmd}): {exc}", source="system", level="error")
        raise HTTPException(status_code=500, detail=f"Error ejecutando instalación: {exc}") from exc

    if rc != 0:
        activity_log.emit(
            f"Falló la instalación ({install_subcmd}, exit {rc}). Revisa el detalle en el modal.",
            source="system",
            level="error",
        )
        return {"ok": False, "exit_code": rc, "output": output, "project": project.model_dump()}

    if target_task:
        target_task.status = "pending"
        target_task.block_reason = ""
        target_task.missing_dependency = None
        target_task.updated_at = utc_now_iso()
        storage.save_project(project)

    activity_log.emit(
        f"✅ Dependencia instalada correctamente ({install_subcmd}). Tarea desbloqueada y lista para continuar.",
        source="system",
        level="ok",
    )
    return {"ok": True, "exit_code": 0, "output": output, "project": project.model_dump()}


@app.post("/api/projects/{project_id}/autopilot/start")
async def start_autopilot(project_id: str, req: AutopilotStartRequest) -> dict:
    _get_project_or_404(project_id)
    try:
        return autopilot.start(
            project_id,
            escalate_on_fail=req.escalate_on_fail,
            stop_on_error=req.stop_on_error,
            auto_split_heavy=req.auto_split_heavy,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/projects/{project_id}/autopilot/stop")
async def stop_autopilot(project_id: str) -> dict:
    _get_project_or_404(project_id)
    return autopilot.stop(project_id)


# --- Gemini Architect Routes ---


@app.post("/api/projects/{project_id}/plan")
async def plan_project_with_gemini(project_id: str, req: PlanProjectRequest) -> dict:
    project = _get_project_or_404(project_id)
    if not project.specification.strip():
        raise HTTPException(
            status_code=400,
            detail="Escribe primero la especificación del proyecto antes de planificar.",
        )

    settings = storage.load_settings()
    ollama = OllamaClient(settings.ollama_base_url)
    ollama_status = await ollama.get_status()
    activity_log.emit(
        f"Iniciando planificación para '{project.name}' (workspace: {project.workspace_path})...",
        source="audit",
        level="info",
    )
    tree = scan_workspace_tree(project.workspace_path)
    activity_log.emit(
        f"Workspace escaneado: {len(tree.get('files', []))} archivos de texto detectados.",
        source="audit",
        level="info",
    )

    existing_codebase = ""
    audit_stats = None
    if req.include_existing_code:
        activity_log.emit(
            "Leyendo código fuente existente para auditoría...",
            source="audit",
            level="info",
        )
        audit = read_workspace_codebase(project.workspace_path)
        existing_codebase = audit["bundle_text"]
        audit_stats = {
            "files_included": audit["files_included"],
            "files_skipped": audit["files_skipped"],
            "estimated_tokens": audit["estimated_tokens"],
            "truncated": audit["truncated"],
        }
        activity_log.emit(
            f"Auditoría empaquetada: {audit['files_included']} archivos (~{audit['estimated_tokens']:,} tokens).",
            source="audit",
            level="ok",
        )

    try:
        planner = GeminiPlanner(
            api_key=settings.gemini_api_key,
            default_model=req.gemini_model or project.gemini_model or settings.gemini_default_model,
        )
        hw_info = ollama_status.get("hardware") or {}
        gpu_vram_mb = int(hw_info.get("gpu_vram_mb") or (get_gpu_vram_info().get("total_mb") or 0))
        ram_gb = float(hw_info.get("ram_gb") or get_system_ram_gb())
        allowed_models = filter_models_for_compute_mode(
            ollama_status.get("models", []),
            project.compute_mode,
        )
        use_graphical_mode = project.graphical_mode if req.graphical_mode is None else bool(req.graphical_mode)
        project.graphical_mode = use_graphical_mode
        plan, used_model, interaction_id, fallback_events = await asyncio.to_thread(
            planner.plan_project,
            project.name,
            project.specification,
            tree["tree_text"],
            allowed_models,
            req.gemini_model or project.gemini_model,
            existing_codebase,
            project.active_gemini_model or None,
            project.gemini_interaction_id or None,
            project.compute_mode,
            gpu_vram_mb,
            ram_gb,
            use_graphical_mode,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Error llamando a Gemini API: {exc}") from exc

    # Conservar el modelo que respondió y su sesión para el resto del proyecto
    project.active_gemini_model = used_model
    project.gemini_model = used_model
    if interaction_id:
        project.gemini_interaction_id = interaction_id

    new_tasks: list[Task] = []
    start_order = 0 if req.replace_existing else len(project.tasks)
    for idx, item in enumerate(plan.tasks):
        new_tasks.append(
            Task(
                order=start_order + idx,
                epic_title=item.epic_title or "General",
                title=item.title,
                description=item.description,
                instructions=item.instructions,
                recommended_model=item.recommended_model,
                target_files=item.target_files,
                context_files=item.context_files,
                acceptance_criteria=item.acceptance_criteria,
                num_ctx=item.num_ctx if item.num_ctx in (2048, 4096, 6144, 8192, 16384) else 4096,
            )
        )

    if req.replace_existing:
        project.tasks = new_tasks
        project.project_memory = f"## Arquitectura General\n{plan.architecture_summary}\n\n## Progreso\n"
    else:
        project.tasks.extend(new_tasks)
        if not project.project_memory.strip():
            project.project_memory = f"## Arquitectura General\n{plan.architecture_summary}\n\n## Progreso\n"

    if not project.verify_command.strip():
        local_detected = detect_verify_command(project.workspace_path)
        if local_detected:
            project.verify_command = local_detected
        elif getattr(plan, "recommended_verify_command", "").strip():
            # Filtrar segmentos bloqueantes (cargo run, uvicorn, npm run dev, etc.) que abrirían ventanas/servidores
            raw_v = plan.recommended_verify_command.strip()
            blocking_re = re.compile(r"\b(?:cargo\s+run|uvicorn|npm\s+run\s+dev|pnpm\s+run\s+dev|vite\b(?!\s+build))", re.IGNORECASE)
            safe_parts = [part.strip() for part in raw_v.split("&&") if part.strip() and not blocking_re.search(part)]
            project.verify_command = " && ".join(safe_parts) if safe_parts else raw_v

    storage.save_project(project)
    activity_log.emit(
        f"Plan completado con '{used_model}': {len(new_tasks)} micro-tareas generadas"
        + (f" (verificador: {project.verify_command})" if project.verify_command else "")
        + ".",
        source="gemini",
        level="ok",
    )
    result = project.model_dump(mode="json")
    result["audit_stats"] = audit_stats
    result["used_gemini_model"] = used_model
    result["fallback_events"] = fallback_events
    return result


# --- Tasks Routes ---


@app.post("/api/projects/{project_id}/tasks")
async def create_task(project_id: str, req: TaskCreateRequest) -> dict:
    project = _get_project_or_404(project_id)
    task = Task(
        order=len(project.tasks),
        title=req.title.strip(),
        description=req.description,
        instructions=req.instructions,
        recommended_model=req.recommended_model,
        target_files=req.target_files,
        context_files=req.context_files,
        acceptance_criteria=req.acceptance_criteria,
        num_ctx=req.num_ctx,
    )
    project.tasks.append(task)
    storage.save_project(project)
    return task.model_dump(mode="json")


@app.put("/api/projects/{project_id}/tasks/{task_id}")
async def update_task(project_id: str, task_id: str, req: TaskUpdateRequest) -> dict:
    project = _get_project_or_404(project_id)
    _, task = _get_task_or_404(project, task_id)

    for field in (
        "title",
        "description",
        "instructions",
        "selected_model",
        "target_files",
        "context_files",
        "acceptance_criteria",
        "num_ctx",
        "status",
        "summary_note",
    ):
        val = getattr(req, field)
        if val is not None:
            setattr(task, field, val)

    task.updated_at = utc_now_iso()
    storage.save_project(project)
    return task.model_dump(mode="json")


@app.delete("/api/projects/{project_id}/tasks/{task_id}")
async def delete_task(project_id: str, task_id: str) -> dict:
    project = _get_project_or_404(project_id)
    idx, _ = _get_task_or_404(project, task_id)
    project.tasks.pop(idx)
    for i, t in enumerate(project.tasks):
        t.order = i
    storage.save_project(project)
    return {"deleted": True}


@app.get("/api/projects/{project_id}/tasks/{task_id}/budget")
async def get_task_budget(project_id: str, task_id: str) -> dict:
    project = _get_project_or_404(project_id)
    _, task = _get_task_or_404(project, task_id)
    _, budget = _build_task_prompt(project, task)
    return budget


@app.post("/api/projects/{project_id}/tasks/{task_id}/split")
async def split_task_with_gemini(project_id: str, task_id: str) -> dict:
    project = _get_project_or_404(project_id)
    idx, task = _get_task_or_404(project, task_id)

    settings = storage.load_settings()
    ollama = OllamaClient(settings.ollama_base_url)
    ollama_status = await ollama.get_status()

    try:
        planner = GeminiPlanner(
            api_key=settings.gemini_api_key,
            default_model=project.active_gemini_model or project.gemini_model or settings.gemini_default_model,
        )
        allowed_models = filter_models_for_compute_mode(
            ollama_status.get("models", []),
            project.compute_mode,
        )
        split, used_model, interaction_id, fallback_events = await asyncio.to_thread(
            planner.split_task,
            task,
            project.project_memory,
            allowed_models,
            project.gemini_model,
            project.active_gemini_model or None,
            project.gemini_interaction_id or None,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Error dividiendo tarea con Gemini: {exc}") from exc

    project.active_gemini_model = used_model
    project.gemini_model = used_model
    if interaction_id:
        project.gemini_interaction_id = interaction_id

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
        )
        for item in split.subtasks
    ]

    project.tasks[idx : idx + 1] = replacement
    for i, t in enumerate(project.tasks):
        t.order = i

    storage.save_project(project)
    result = project.model_dump(mode="json")
    result["used_gemini_model"] = used_model
    result["fallback_events"] = fallback_events
    return result


@app.post("/api/projects/{project_id}/tasks/{task_id}/run")
async def run_task_stream(project_id: str, task_id: str, req: RunTaskRequest) -> StreamingResponse:
    project = _get_project_or_404(project_id)
    _, task = _get_task_or_404(project, task_id)
    settings = storage.load_settings()

    if req.num_ctx:
        task.num_ctx = req.num_ctx

    user_prompt, budget = _build_task_prompt(project, task, req.extra_feedback)

    async def event_generator():
        yield _sse("budget", budget)

        # Bloqueo colaborativo anti-pisada en GitHub Scrum (si está vinculado a un Issue)
        if task.github_issue_number:
            git_st = await asyncio.to_thread(get_git_status, project.workspace_path)
            if git_st.get("is_github") and git_st.get("connected"):
                claim = await asyncio.to_thread(
                    claim_github_issue,
                    git_st["repo_name"],
                    task.github_issue_number,
                    task.github_epic_issue_number,
                )
                if not claim.get("allowed", True):
                    if claim.get("reason") == "closed":
                        task.status = "done"
                        storage.save_project(project)
                    yield _sse("error", {"message": claim.get("message", "Tarea bloqueada en GitHub.")})
                    return

        task.status = "in_progress"
        task.updated_at = utc_now_iso()
        storage.save_project(project)

        chunks: list[str] = []
        stats: dict = {}

        try:
            used_provider_model = req.model or task.active_model
            if req.provider == "gemini":
                preferred = req.model or project.gemini_model or settings.gemini_default_model
                sticky = project.active_gemini_model or None
                prev_id = project.gemini_interaction_id or None
                activity_log.emit(
                    f"Escalando tarea '{task.title}' a Gemini (modelo preferido: {sticky or preferred})...",
                    source="gemini",
                    level="info",
                )
                planner = GeminiPlanner(settings.gemini_api_key, preferred)
                used_provider_model = sticky or preferred
                yield _sse("meta", {"provider": "gemini", "model": used_provider_model})

                queue: asyncio.Queue = asyncio.Queue()

                def _worker():
                    try:
                        for ev in planner.stream_escalated_task(
                            user_prompt,
                            model=preferred,
                            sticky_model=sticky,
                            previous_interaction_id=prev_id,
                        ):
                            queue.put_nowait(ev)
                    except Exception as exc:
                        queue.put_nowait({"type": "error", "message": str(exc)})
                    finally:
                        queue.put_nowait({"type": "eof"})

                loop = asyncio.get_running_loop()
                loop.run_in_executor(None, _worker)

                while True:
                    ev = await queue.get()
                    if ev["type"] == "eof":
                        break
                    if ev["type"] == "error":
                        raise RuntimeError(ev["message"])
                    if ev["type"] == "model_selected":
                        used_provider_model = ev["model"]
                        yield _sse("meta", {"provider": "gemini", "model": used_provider_model})
                    elif ev["type"] == "fallback":
                        used_provider_model = ev["to_model"]
                        yield _sse("fallback", ev)
                    elif ev["type"] == "delta":
                        chunks.append(ev["text"])
                        yield _sse("delta", {"text": ev["text"]})
                    elif ev["type"] == "stats":
                        stats = ev
                        if ev.get("model"):
                            used_provider_model = ev["model"]
                            project.active_gemini_model = ev["model"]
                            project.gemini_model = ev["model"]
                        if ev.get("interaction_id"):
                            project.gemini_interaction_id = ev["interaction_id"]
                        yield _sse("stats", ev)
            else:
                model_name = req.model or task.active_model
                if model_name == "gemini":
                    model_name = "qwen2.5-coder:3b"
                used_provider_model = model_name
                ollama = OllamaClient(settings.ollama_base_url)
                effective_ctx = int(budget.get("num_ctx") or task.num_ctx)
                activity_log.emit(
                    f"Ejecutando '{task.title}' en Ollama local ({model_name}, num_ctx={effective_ctx}, entrada ~{budget['total_input_tokens']:,} tok)...",
                    source="ollama",
                    level="info",
                )
                yield _sse("meta", {"provider": "ollama", "model": model_name, "num_ctx": effective_ctx})

                async for ev in ollama.stream_chat(
                    model=model_name,
                    system_prompt=LOCAL_WORKER_SYSTEM_PROMPT,
                    user_prompt=user_prompt,
                    num_ctx=effective_ctx,
                    temperature=req.temperature,
                ):
                    if ev["type"] == "delta":
                        chunks.append(ev["text"])
                        yield _sse("delta", {"text": ev["text"]})
                    elif ev["type"] == "stats":
                        stats = ev
                        activity_log.emit(
                            f"Ollama '{model_name}' terminó: {ev.get('output_tokens', 0)} tokens ({ev.get('tokens_per_sec', 0)} tok/s).",
                            source="ollama",
                            level="ok",
                        )
                        yield _sse("stats", ev)

            full_output = "".join(chunks)
            proposals = extract_file_proposals(
                full_output,
                project.workspace_path,
                default_target_files=task.target_files,
            )

            task.last_output = full_output
            task.last_provider = f"{req.provider}:{used_provider_model}"
            task.last_proposals = proposals
            task.status = "review"
            task.updated_at = utc_now_iso()
            storage.save_project(project)

            yield _sse(
                "done",
                {
                    "proposals": [p.model_dump(mode="json") for p in proposals],
                    "stats": stats,
                    "status": task.status,
                    "active_gemini_model": project.active_gemini_model,
                },
            )
        except Exception as exc:
            task.status = "blocked"
            task.updated_at = utc_now_iso()
            storage.save_project(project)
            yield _sse("error", {"message": str(exc)})

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@app.post("/api/projects/{project_id}/tasks/{task_id}/apply")
async def apply_task_proposals(
    project_id: str,
    task_id: str,
    req: ApplyProposalsRequest,
) -> dict:
    project = _get_project_or_404(project_id)
    _, task = _get_task_or_404(project, task_id)

    if not task.last_proposals:
        raise HTTPException(status_code=400, detail="No hay cambios propuestos para aplicar.")

    selected: list[FileProposal] = task.last_proposals
    if req.paths is not None:
        allowed = set(req.paths)
        selected = [p for p in task.last_proposals if p.path in allowed]

    if not selected:
        raise HTTPException(status_code=400, detail="No se seleccionó ningún archivo para aplicar.")

    try:
        written = apply_file_proposals(project.workspace_path, selected)
        activity_log.emit(
            f"Cambios aplicados en disco ({len(written)}): {', '.join(written)}",
            source="system",
            level="ok",
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if req.mark_done:
        task.status = "done"
        entry = f"- [Hecha] {task.title} -> archivos: {', '.join(written)}"
        if entry not in project.project_memory:
            project.project_memory = (project.project_memory.rstrip() + "\n" + entry + "\n").lstrip()
        if task.github_issue_number:
            git_st_done = await asyncio.to_thread(get_git_status, project.workspace_path)
            if git_st_done.get("is_github") and git_st_done.get("connected"):
                await asyncio.to_thread(
                    release_github_issue,
                    git_st_done["repo_name"],
                    task.github_issue_number,
                    completed=True,
                )

    task.updated_at = utc_now_iso()
    storage.save_project(project)

    git_status = get_git_status(project.workspace_path)
    git_auto_result = None
    git_suggest_commit = False

    if git_status.get("is_repo"):
        if project.git_commit_mode == "auto":
            settings = storage.load_settings()
            verify_res = await asyncio.to_thread(
                run_verify_command,
                project.workspace_path,
                project.verify_command,
            )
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
            # Conservar modelo activo si hubo fallback, sin tocar gemini_interaction_id
            if ai_res.get("used_model") and ai_res["used_model"] != project.active_gemini_model:
                project.active_gemini_model = ai_res["used_model"]
                project.gemini_model = ai_res["used_model"]
                storage.save_project(project)
            commit_res = None
            if ai_res["ok"]:
                commit_msg = append_closes_issue_to_commit(
                    ai_res["commit_message"], task.github_issue_number
                )
                ai_res["commit_message"] = commit_msg
                commit_res = await asyncio.to_thread(
                    execute_git_commit,
                    project.workspace_path,
                    commit_msg,
                    written,
                )
            git_auto_result = {
                "committed": bool(commit_res and commit_res.get("ok")),
                "verify": verify_res,
                "ai": ai_res,
                "commit": commit_res,
            }
        elif project.git_commit_mode == "manual":
            git_suggest_commit = True

    return {
        "written": written,
        "task": task.model_dump(mode="json"),
        "project_memory": project.project_memory,
        "git_mode": project.git_commit_mode,
        "git_suggest_commit": git_suggest_commit,
        "git_auto_result": git_auto_result,
    }


# --- Git & AI Verification Routes ---


@app.get("/api/projects/{project_id}/git/status")
async def get_project_git_status(project_id: str) -> dict:
    project = _get_project_or_404(project_id)
    st = await asyncio.to_thread(get_git_status, project.workspace_path)
    toolchain = await asyncio.to_thread(
        detect_toolchain_health, project.workspace_path, project.verify_command
    )
    st["detected_verify_command"] = toolchain.get("command", "")
    st["toolchain"] = toolchain
    st["git_commit_mode"] = project.git_commit_mode
    st["git_verifier_provider"] = project.git_verifier_provider
    st["verify_command"] = project.verify_command
    st["github_sprint"] = project.github_sprint
    st["gh_cli"] = await asyncio.to_thread(get_gh_cli_status)
    return st


@app.post("/api/projects/{project_id}/scrum/publish")
async def publish_project_scrum(project_id: str) -> dict:
    project = _get_project_or_404(project_id)
    if not project.tasks:
        raise HTTPException(
            status_code=400,
            detail="No hay tareas planificadas para publicar en GitHub Scrum.",
        )

    git_st = await asyncio.to_thread(get_git_status, project.workspace_path)
    repo_slug = git_st.get("repo_name", "")
    repo_auto_created = False
    if not git_st.get("is_github") or not git_st.get("connected"):
        gh_st = await asyncio.to_thread(get_gh_cli_status)
        if gh_st.get("installed") and gh_st.get("authenticated"):
            try:
                created_info = await asyncio.to_thread(ensure_github_repo_for_project, project, visibility="private")
                repo_slug = created_info["repo_name"]
                repo_auto_created = bool(created_info.get("created"))
            except RuntimeError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
        else:
            raise HTTPException(
                status_code=400,
                detail="Este proyecto no está conectado a GitHub y GitHub CLI (gh) no está autenticado.",
            )

    try:
        summary = await asyncio.to_thread(publish_tasks_to_github, project, repo_slug)
        summary["repo_auto_created"] = repo_auto_created
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    storage.save_project(project)
    return {
        "summary": summary,
        "project": project.model_dump(mode="json"),
    }


@app.post("/api/projects/{project_id}/scrum/sync")
async def sync_project_scrum(project_id: str) -> dict:
    project = _get_project_or_404(project_id)
    git_st = await asyncio.to_thread(get_git_status, project.workspace_path)
    if not git_st.get("is_github") or not git_st.get("connected"):
        raise HTTPException(
            status_code=400,
            detail="Este proyecto no está conectado a un repositorio de GitHub (Repo: Ninguno).",
        )

    try:
        summary = await asyncio.to_thread(sync_tasks_from_github, project, git_st["repo_name"])
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    storage.save_project(project)
    return {
        "summary": summary,
        "project": project.model_dump(mode="json"),
    }


@app.post("/api/projects/{project_id}/git/verify")
async def verify_project_for_commit(project_id: str, req: GitVerifyRequest) -> dict:
    project = _get_project_or_404(project_id)
    git_st = await asyncio.to_thread(get_git_status, project.workspace_path)
    if not git_st.get("is_repo"):
        raise HTTPException(
            status_code=400,
            detail="El directorio del proyecto no es un repositorio Git (ejecuta 'git init' o verifica la ruta).",
        )

    task_title = ""
    task_desc = ""
    task_issue_number = None
    if req.task_id:
        for t in project.tasks:
            if t.id == req.task_id:
                task_title = t.title
                task_desc = t.description
                task_issue_number = t.github_issue_number
                break

    settings = storage.load_settings()
    cmd_to_run = req.custom_command if req.custom_command is not None else project.verify_command
    verify_res = await asyncio.to_thread(run_verify_command, project.workspace_path, cmd_to_run)
    diff_summary = await asyncio.to_thread(get_git_diff_summary, project.workspace_path)
    ai_res = await asyncio.to_thread(
        ai_verify_and_generate_commit,
        workspace_path=project.workspace_path,
        task_title=task_title,
        task_description=task_desc,
        verify_result=verify_res,
        diff_summary=diff_summary,
        verifier_provider=project.git_verifier_provider,
        gemini_api_key=settings.gemini_api_key,
        gemini_model=project.gemini_model or settings.gemini_default_model,
        sticky_gemini_model=project.active_gemini_model,
        ollama_base_url=settings.ollama_base_url,
    )
    # Conservar modelo activo si hubo fallback, sin tocar gemini_interaction_id
    if ai_res.get("used_model") and ai_res["used_model"] != project.active_gemini_model:
        project.active_gemini_model = ai_res["used_model"]
        project.gemini_model = ai_res["used_model"]
        storage.save_project(project)

    if task_issue_number and ai_res.get("commit_message"):
        ai_res["commit_message"] = append_closes_issue_to_commit(
            ai_res["commit_message"], task_issue_number
        )

    return {
        "git": git_st,
        "verify": verify_res,
        "ai": ai_res,
    }


@app.post("/api/projects/{project_id}/git/commit")
async def commit_project_changes(project_id: str, req: GitCommitRequest) -> dict:
    project = _get_project_or_404(project_id)
    res = await asyncio.to_thread(
        execute_git_commit,
        project.workspace_path,
        req.message,
        req.paths,
    )
    if not res.get("ok"):
        activity_log.emit(f"Error en git commit: {res.get('output', '')}", source="git", level="error")
        raise HTTPException(status_code=400, detail=res.get("output", "Error al hacer commit"))
    activity_log.emit(
        f"Commit creado ({res.get('commit_hash', '')}): {req.message.splitlines()[0]}",
        source="git",
        level="ok",
    )
    res["git"] = await asyncio.to_thread(get_git_status, project.workspace_path)
    return res


@app.post("/api/projects/{project_id}/git/push")
async def push_project_changes(project_id: str) -> dict:
    project = _get_project_or_404(project_id)
    activity_log.emit(f"Ejecutando git push para '{project.name}'...", source="git", level="info")
    res = await asyncio.to_thread(execute_git_push, project.workspace_path)
    if not res.get("ok"):
        activity_log.emit(f"Error en git push: {res.get('output', '')}", source="git", level="error")
        raise HTTPException(status_code=400, detail=res.get("output", "Error al hacer push"))
    activity_log.emit("git push completado correctamente.", source="git", level="ok")
    return res


# --- Static Frontend ---


if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
async def serve_index():
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        return {"message": "Frontend no encontrado. Verifica static/index.html"}
    return FileResponse(str(index_path))
