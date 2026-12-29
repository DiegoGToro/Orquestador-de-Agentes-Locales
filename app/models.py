from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal, Optional
from uuid import uuid4

from pydantic import BaseModel, Field


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


TaskStatus = Literal["pending", "in_progress", "review", "done", "blocked"]
GitCommitMode = Literal["off", "manual", "auto"]
GitVerifierProvider = Literal["gemini", "ollama"]
ComputeMode = Literal["gpu_only", "gpu_ram"]


class FileProposal(BaseModel):
    path: str
    content: str
    diff: str = ""
    is_new: bool = True


class Task(BaseModel):
    id: str = Field(default_factory=lambda: uuid4().hex[:10])
    order: int = 0
    epic_title: str = ""
    title: str
    description: str = ""
    instructions: str = ""
    recommended_model: str = "qwen2.5-coder:3b"
    selected_model: Optional[str] = None
    target_files: list[str] = Field(default_factory=list)
    context_files: list[str] = Field(default_factory=list)
    acceptance_criteria: str = ""
    num_ctx: int = 4096
    split_depth: int = 0
    github_issue_number: Optional[int] = None
    github_issue_url: str = ""
    github_epic_issue_number: Optional[int] = None
    github_epic_issue_url: str = ""
    status: TaskStatus = "pending"
    block_reason: str = ""
    missing_dependency: Optional[dict] = None
    last_output: str = ""
    last_provider: str = ""
    last_proposals: list[FileProposal] = Field(default_factory=list)
    summary_note: str = ""
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)

    @property
    def active_model(self) -> str:
        return self.selected_model or self.recommended_model


class Project(BaseModel):
    id: str = Field(default_factory=lambda: uuid4().hex[:10])
    name: str
    workspace_path: str
    specification: str = ""
    project_memory: str = ""
    gemini_model: str = "gemini-4-hydrogen"
    active_gemini_model: str = ""
    gemini_interaction_id: str = ""
    git_commit_mode: GitCommitMode = "manual"
    git_verifier_provider: GitVerifierProvider = "ollama"
    compute_mode: ComputeMode = "gpu_only"
    graphical_mode: bool = False
    verify_command: str = ""
    github_sprint: str = "Sprint 1"
    tasks: list[Task] = Field(default_factory=list)
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)


class AppSettings(BaseModel):
    gemini_api_key: str = ""
    gemini_default_model: str = "gemini-4-hydrogen"
    ollama_base_url: str = "http://127.0.0.1:11434"
    vram_limit_mb: int = 3072


# --- Schemas para Structured Output de Gemini ---


class PlannedTaskSchema(BaseModel):
    epic_title: str = Field(
        default="General",
        description="Nombre corto de la Tarea Padre / Épica a la que pertenece esta subtarea (ej: 'Módulo de Ventas', 'Validaciones de Entidades').",
    )
    title: str = Field(description="Título corto e imperativo de la subtarea atómica (4-10 palabras).")
    description: str = Field(description="Resumen de 1-2 frases de lo que se logra.")
    instructions: str = Field(
        description=(
            "Instrucciones técnicas exactas, paso a paso y autocontenidas para que el modelo "
            "local asignado pueda escribir el código sin adivinar ni necesitar contexto extra."
        )
    )
    recommended_model: str = Field(
        description=(
            "Nombre EXACTO de uno de los modelos locales instalados en la lista provista "
            "(priorizando el coder más capaz disponible para tareas complejas, p. ej. 7b en modo híbrido) "
            "o 'gemini' solo si ningún modelo local puede con la tarea."
        )
    )
    target_files: list[str] = Field(
        description="Ruta relativa de IDEALMENTE 1 solo archivo que esta subtarea creará o modificará (máx. 2 solo si no compilan por separado)."
    )
    context_files: list[str] = Field(
        description="Rutas relativas de los archivos existentes MÍNIMOS (0 a 2) que el modelo local necesita leer para mantener el consumo bajo (< 2,200 tokens)."
    )
    acceptance_criteria: str = Field(
        description="Criterio claro para verificar que la subtarea quedó bien hecha."
    )
    num_ctx: int = Field(
        default=4096,
        description="Ventana de contexto recomendada para Ollama: 4096 (Solo GPU 3B), 6144 u 8192 (modo Híbrido GPU+RAM o modelos 1.5B/7B).",
    )


class ProjectPlanSchema(BaseModel):
    architecture_summary: str = Field(
        description="Resumen compacto de la arquitectura general y convenciones del proyecto (máx 15 líneas)."
    )
    recommended_verify_command: str = Field(
        default="",
        description=(
            "Comando exacto de compilación o verificación para este lenguaje/proyecto "
            "(ej: 'make', './mvnw -q test-compile', 'cargo check', 'go build ./...', 'python3 -m compileall -q .', 'npm run build')."
        ),
    )
    tasks: list[PlannedTaskSchema] = Field(
        description="Lista ordenada secuencialmente de micro-tareas atómicas ejecutables de principio a fin."
    )


class SplitTasksSchema(BaseModel):
    subtasks: list[PlannedTaskSchema] = Field(
        description="Lista de 2 a 4 sub-tareas más pequeñas y enfocadas que reemplazan a la tarea original."
    )


class GitVerificationSchema(BaseModel):
    ok: bool = Field(
        description="True solo si la compilación/verificación pasó (o no hubo errores) y el código del diff está coherente y bien montado."
    )
    summary: str = Field(
        description="Veredicto breve (1-2 frases en español) explicando si todo quedó bien montado o qué falló."
    )
    issues: list[str] = Field(
        default_factory=list,
        description="Lista de problemas detectados (vacía si todo está bien).",
    )
    commit_message: str = Field(
        description=(
            "Mensaje de commit coherente en español usando Conventional Commits, ej: "
            "'feat(ventas): agregar validación de stock en VentaService'. "
            "Puede incluir una segunda línea vacía y 2-3 bullets cortos si hay varios cambios."
        )
    )
