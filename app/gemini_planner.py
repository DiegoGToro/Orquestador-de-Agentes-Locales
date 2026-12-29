from __future__ import annotations

import re
import time
from typing import Any, Generator, Optional

from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types

from app.activity_log import activity_log
from app.models import ProjectPlanSchema, SplitTasksSchema, Task

# Orden de prioridad de modelos Gemini vigentes y verificados en la cuenta
PREFERRED_GEMINI_MODELS = [
    "gemini-4-hydrogen",
    "gemini-3.5-flash-lite",
    "gemini-3.5-flash",
    "gemini-3.1-flash-lite",
    "gemini-4-carbon",
    "gemini-4-neon",
]

MODEL_LABELS = {
    "gemini-4-hydrogen": "Gemini 4 Hydrogen (Recomendado • Equilibrado)",
    "gemini-3.5-flash-lite": "Gemini 3.5 Flash-Lite (Ultra rápido • Verificado ~2s)",
    "gemini-3.5-flash": "Gemini 3.5 Flash (Rápido • Verificado ~5s)",
    "gemini-3.1-flash-lite": "Gemini 3.1 Flash-Lite (Ligero • Verificado ~3.6s)",
    "gemini-4-carbon": "Gemini 4 Carbon (Razonamiento profundo)",
    "gemini-4-neon": "Gemini 4 Neon (Inteligencia de frontera)",
}

GEMINI_AVAILABLE_MODELS = [
    {"id": m, "label": MODEL_LABELS.get(m, m)} for m in PREFERRED_GEMINI_MODELS
]

EXCLUDED_MODEL_PATTERN = re.compile(
    r"(image|nano-banana|deep-research|omni|tts|audio|embedding|antigravity|"
    r"decision|genie|lyria|transcribe|live|gemini-1\.|gemini-2\.|"
    r"gemini-4-argon|gemini-3\.6-flash|gemini-3\.7-flash|gemini-3\.8-flash)",
    re.IGNORECASE,
)

RECOVERABLE_STATUS_CODES = {404, 408, 429, 500, 502, 503, 504}
RECOVERABLE_KEYWORDS = (
    "resource_exhausted",
    "quota",
    "rate limit",
    "unavailable",
    "overloaded",
    "not found",
    "not_found",
    "no longer available",
    "deadline",
    "timed out",
    "timeout",
    "temporarily",
)

# Caché en memoria para no consultar client.models.list() en cada polling de /api/status
_MODELS_CACHE: dict[str, tuple[float, list[str]]] = {}
_MODELS_CACHE_TTL_SEC = 300.0
# Modelos que devolvieron 404 (no disponibles en esta cuenta) para no volver a intentarlos
_UNAVAILABLE_MODELS: set[str] = set()

LOCAL_WORKER_SYSTEM_PROMPT = """Eres un ingeniero de software senior experto en código limpio, minimalista y eficiente trabajando en un orquestador de micro-tareas.
Reglas obligatorias:
1. Cumple SOLO la micro-tarea solicitada, sin refactorizar archivos fuera de alcance.
2. Principio KISS / YAGNI estricto: escribe la solución más directa, eficiente y con la MENOR cantidad de líneas necesarias. Prohibido código muerto, wrappers redundantes o imports sin usar.
3. Reutiliza exactamente las firmas, clases, símbolos y contratos existentes que ves en <<<CONTEXT_FILE>>>; nunca inventes nombres ni duplices lógica.
4. Sin comentarios obvios línea por línea (comenta solo lógica no trivial o contratos ABI).
5. Para cada archivo que crees o modifiques, entrega su contenido COMPLETO usando EXACTAMENTE este formato:

<<<FILE: ruta/relativa/del/archivo.ext>>>
(código completo aquí, sin rellenos tipo "... resto igual ...")
<<<END_FILE>>>

6. Después de los bloques de archivo, agrega un resumen de máximo 2 líneas.
7. No envuelvas los bloques <<<FILE: ...>>> dentro de comillas triples markdown."""


def create_gemini_client(api_key: str) -> genai.Client:
    """Crea un cliente Gemini con pocos reintentos por modelo para hacer fallback rápido."""
    try:
        http_options = genai_types.HttpOptions(
            retry_options=genai_types.HttpRetryOptions(attempts=2)
        )
        return genai.Client(api_key=api_key.strip(), http_options=http_options)
    except Exception:
        return genai.Client(api_key=api_key.strip())


def extract_error_status(exc: Exception) -> Optional[int]:
    for attr in ("status_code", "code"):
        val = getattr(exc, attr, None)
        if isinstance(val, int):
            return val
    raw = getattr(exc, "raw_response", None)
    if raw is not None:
        sc = getattr(raw, "status_code", None)
        if isinstance(sc, int):
            return sc
    return None


def describe_error(exc: Exception) -> str:
    sc = extract_error_status(exc)
    cls_name = type(exc).__name__
    short_msg = " ".join(str(exc).split())[:180]
    if sc:
        return f"{sc} {cls_name}: {short_msg}"
    return f"{cls_name}: {short_msg}"


def is_recoverable_error(exc: Exception) -> bool:
    sc = extract_error_status(exc)
    if sc in RECOVERABLE_STATUS_CODES:
        return True
    cls_name = type(exc).__name__.lower()
    if any(k in cls_name for k in ("timeout", "notfound", "ratelimit", "internalserver", "unavailable")):
        return True
    msg = str(exc).lower()
    return any(kw in msg for kw in RECOVERABLE_KEYWORDS)


def is_permanent_not_found(exc: Exception) -> bool:
    sc = extract_error_status(exc)
    msg = str(exc).lower()
    return sc == 404 or "notfounderror" in type(exc).__name__.lower() or "no longer available" in msg


def discover_available_gemini_models(
    api_key: str,
    force_refresh: bool = False,
    quiet: bool = False,
) -> list[str]:
    """
    Consulta los modelos habilitados en la cuenta (como en AgenteInteligente),
    descarta modelos especializados o legados y los ordena por prioridad.
    """
    key = (api_key or "").strip()
    if not key:
        return PREFERRED_GEMINI_MODELS.copy()

    now = time.monotonic()
    cached = _MODELS_CACHE.get(key)
    if not force_refresh and cached and (now - cached[0]) < _MODELS_CACHE_TTL_SEC:
        return cached[1].copy()

    try:
        if not quiet:
            activity_log.emit(
                "Consultando disponibilidad de modelos Gemini en la cuenta...",
                source="gemini",
                level="info",
            )
        client = create_gemini_client(key)
        discovered: list[str] = []
        for modelo in client.models.list():
            acciones = getattr(modelo, "supported_actions", None) or []
            if acciones and "generateContent" not in acciones:
                continue
            raw_name = getattr(modelo, "name", "") or ""
            if not raw_name:
                continue
            nombre = raw_name.removeprefix("models/")
            if not nombre.startswith("gemini-"):
                continue
            if EXCLUDED_MODEL_PATTERN.search(nombre):
                continue
            discovered.append(nombre)

        if discovered:
            avail_set = set(discovered)
            ordered = [m for m in PREFERRED_GEMINI_MODELS if m in avail_set]
            rest = sorted(m for m in avail_set if m not in ordered)
            result = ordered + rest
            _MODELS_CACHE[key] = (now, result)
            if not quiet:
                preview = ", ".join(result[:5]) + ("..." if len(result) > 5 else "")
                activity_log.emit(
                    f"Modelos Gemini disponibles ({len(result)}): {preview}",
                    source="gemini",
                    level="ok",
                )
            return result.copy()
    except Exception as exc:
        if not quiet:
            activity_log.emit(
                f"No se pudo listar modelos en la cuenta ({exc}); usando lista por defecto.",
                source="gemini",
                level="warn",
            )

    return PREFERRED_GEMINI_MODELS.copy()


def build_candidate_models(
    api_key: str,
    preferred_model: Optional[str] = None,
    sticky_model: Optional[str] = None,
) -> list[str]:
    """
    Construye la lista ordenada de candidatos:
    1) Modelo fijado en la sesión del proyecto (sticky_model) si existe.
    2) Modelo preferido seleccionado por el usuario.
    3) Resto de modelos disponibles en la cuenta ordenados por prioridad.
    """
    available = discover_available_gemini_models(api_key)
    candidates: list[str] = []

    for m in (sticky_model, preferred_model):
        if m and m.strip() and m.strip() not in candidates and m.strip() not in _UNAVAILABLE_MODELS:
            candidates.append(m.strip())

    for m in available:
        if m not in candidates and m not in _UNAVAILABLE_MODELS:
            candidates.append(m)

    return candidates or PREFERRED_GEMINI_MODELS.copy()


def format_models_for_ui(api_key: str, quiet: bool = True) -> list[dict]:
    models = discover_available_gemini_models(api_key, quiet=quiet)
    return [{"id": m, "label": MODEL_LABELS.get(m, m)} for m in models]


class GeminiPlanner:
    def __init__(self, api_key: str, default_model: str = "gemini-4-hydrogen") -> None:
        if not api_key or not api_key.strip():
            raise ValueError(
                "Falta GEMINI_API_KEY. Configúrala en Ajustes (icono de engranaje) o en el archivo .env."
            )
        self.api_key = api_key.strip()
        self.client = create_gemini_client(self.api_key)
        self.default_model = default_model or "gemini-4-hydrogen"

    def _create_interaction_with_fallback(
        self,
        *,
        system_instruction: str,
        prompt: str,
        response_format: Optional[dict[str, Any]] = None,
        preferred_model: Optional[str] = None,
        sticky_model: Optional[str] = None,
        previous_interaction_id: Optional[str] = None,
        timeout_sec: float = 95.0,
    ) -> tuple[Any, str, str, list[str]]:
        """
        Ejecuta interactions.create probando los modelos candidatos en orden.
        Conserva `previous_interaction_id` mientras permanezca en el mismo modelo activo;
        si cambia de modelo por indisponibilidad, abre nueva sesión en el modelo de respaldo.
        """
        candidates = build_candidate_models(
            self.api_key,
            preferred_model=preferred_model or self.default_model,
            sticky_model=sticky_model,
        )
        fallback_events: list[str] = []
        last_error: Optional[Exception] = None

        for idx, model_name in enumerate(candidates):
            kwargs: dict[str, Any] = {
                "model": model_name,
                "system_instruction": system_instruction,
                "input": prompt,
                "timeout": timeout_sec,
            }
            if response_format is not None:
                kwargs["response_format"] = response_format

            # Solo reutilizamos previous_interaction_id si seguimos en el mismo modelo de sesión
            use_prev_id = (
                bool(previous_interaction_id)
                and bool(sticky_model)
                and model_name == sticky_model
            )
            if use_prev_id:
                kwargs["previous_interaction_id"] = previous_interaction_id

            session_tag = "sesión encadenada" if use_prev_id else "sesión nueva"
            activity_log.emit(
                f"[Intento {idx + 1}/{len(candidates)}] Conectando con Gemini '{model_name}' ({session_tag}, timeout {int(timeout_sec)}s)...",
                source="gemini",
                level="info",
            )

            try:
                interaction = self.client.interactions.create(**kwargs)
                iid = getattr(interaction, "id", "") or ""
                activity_log.emit(
                    f"Respuesta recibida de '{model_name}'"
                    + (f" (sesión fijada: {iid[:12]}...)" if iid else ""),
                    source="gemini",
                    level="ok",
                )
                return (
                    interaction,
                    model_name,
                    iid,
                    fallback_events,
                )
            except Exception as exc:
                # Si falló solo por previous_interaction_id expirado/inválido, reintentar sin él en el mismo modelo
                if use_prev_id and not is_recoverable_error(exc):
                    try:
                        activity_log.emit(
                            f"Sesión previa expiró en '{model_name}'; reintentando con nueva sesión...",
                            source="gemini",
                            level="warn",
                        )
                        kwargs.pop("previous_interaction_id", None)
                        interaction = self.client.interactions.create(**kwargs)
                        fallback_events.append(
                            f"Sesión anterior expiró en {model_name}; se abrió una nueva sesión conservando la memoria del proyecto."
                        )
                        return (
                            interaction,
                            model_name,
                            getattr(interaction, "id", "") or "",
                            fallback_events,
                        )
                    except Exception as retry_exc:
                        exc = retry_exc

                last_error = exc
                err_desc = describe_error(exc)
                if is_permanent_not_found(exc):
                    _UNAVAILABLE_MODELS.add(model_name)

                if is_recoverable_error(exc) and idx < len(candidates) - 1:
                    next_model = candidates[idx + 1]
                    msg = f"'{model_name}' falló ({err_desc}); cambiando a '{next_model}'."
                    fallback_events.append(msg)
                    activity_log.emit(msg, source="gemini", level="warn")
                    continue
                activity_log.emit(
                    f"Error fatal en '{model_name}': {err_desc}",
                    source="gemini",
                    level="error",
                )
                raise

        raise RuntimeError(
            f"Ninguno de los modelos Gemini disponibles pudo responder. Último error: {last_error}"
        )

    def plan_project(
        self,
        project_name: str,
        specification: str,
        workspace_tree: str,
        available_local_models: list[dict],
        model: str | None = None,
        existing_codebase: str = "",
        sticky_model: str | None = None,
        previous_interaction_id: str | None = None,
        compute_mode: str = "gpu_only",
        gpu_vram_mb: int | None = None,
        ram_gb: float | None = None,
        graphical_mode: bool = False,
    ) -> tuple[ProjectPlanSchema, str, str, list[str]]:
        # Ordenar modelos locales de mayor a menor capacidad para visibilidad clara de Gemini
        ordered_models = sorted(
            available_local_models,
            key=lambda m: (
                0 if ("coder" in m.get("name", "").lower() or "code" in m.get("name", "").lower()) else 1,
                -float(m.get("size_gb", 0.0)),
            ),
        )
        models_desc = "\n".join(
            f"- {m['name']} ({m['size_gb']} GB, {m['badge']}, rol: {m['role']}, ctx seguro: {m['safe_ctx']})"
            for m in ordered_models
        ) or "- qwen2.5-coder:3b (1.9 GB, 100% GPU, código, ctx seguro: 4096)"

        coders = [
            m for m in ordered_models
            if "coder" in m.get("name", "").lower() or "code" in m.get("name", "").lower()
        ]
        docs = [m for m in ordered_models if m not in coders]
        best_coder_obj = coders[0] if coders else (ordered_models[0] if ordered_models else None)
        best_coder = best_coder_obj["name"] if best_coder_obj else "qwen2.5-coder:3b"
        fast_coder = coders[-1]["name"] if len(coders) > 1 else best_coder
        mid_coder = coders[1]["name"] if len(coders) > 2 else best_coder
        best_doc = docs[0]["name"] if docs else best_coder

        vram_gb = round((gpu_vram_mb or 0) / 1024.0, 1) if gpu_vram_mb else 0.0
        ram_total = round(float(ram_gb), 1) if ram_gb else 16.0
        hw_desc = (
            f"GPU {vram_gb} GB VRAM + {ram_total} GB RAM"
            if vram_gb > 0
            else f"CPU + {ram_total} GB RAM (sin GPU dedicada detectada)"
        )
        best_safe_ctx = int(best_coder_obj.get("safe_ctx", 4096)) if best_coder_obj else 4096
        if compute_mode == "gpu_ram":
            default_ctx = max(6144, min(best_safe_ctx, 8192))
            mode_desc = (
                f"HÍBRIDO (GPU {vram_gb} GB VRAM + {ram_total} GB RAM): PUEDES y DEBES aprovechar los modelos más capaces instalados "
                f"(especialmente `{best_coder}`) con `num_ctx` de {default_ctx} en tareas complejas."
            )
        else:
            default_ctx = min(best_safe_ctx, 8192)
            mode_desc = (
                f"SOLO GPU ({vram_gb} GB VRAM disponibles): usa únicamente modelos que caben 100% en GPU "
                f"(como `{best_coder}`) con `num_ctx` de {default_ctx}."
            )

        audit_rules = ""
        if existing_codebase.strip():
            audit_rules = (
                "\n\nMODO AUDITORÍA DE PROYECTO EXISTENTE:\n"
                "- Se te proporciona el código fuente actual del proyecto.\n"
                "- Analiza primero qué partes YA están implementadas correctamente y qué partes están incompletas, "
                "tienen TODOs/stubs, errores o faltan respecto a la especificación.\n"
                "- NO crees tareas redundantes para funcionalidad que ya está terminada y funcionando.\n"
                "- Respeta la estructura, estilo, nombres e imports del código existente.\n"
                "- Incluye en `context_files` los archivos existentes exactos que el modelo local necesita leer para continuar sin romper nada.\n"
                "- En `architecture_summary`, resume brevemente qué ya existe y qué falta completar."
            )

        system_instruction = (
            "Eres un Arquitecto de Software experto en orquestar proyectos grandes usando modelos locales "
            f"de Ollama según el hardware real del equipo ({hw_desc}). "
            "Tu misión es dividir una especificación completa en Tareas Padre (Épicas) compuestas por "
            "SUB-TAREAS ATÓMICAS livianas en tokens, ordenadas por dependencias y tan claras que los "
            "modelos locales instalados puedan ejecutarlas una por una sin saturar la memoria ni romper el proyecto.\n\n"
            f"MODO DE CÓMPUTO ACTIVO: {mode_desc}\n\n"
            "Reglas estrictas de eficiencia, asignación de modelos y bajo consumo de tokens:\n"
            "1. Agrupa las subtareas relacionadas bajo un mismo `epic_title` (ej: 'Autenticación', 'Motor de Monitoreo').\n"
            "2. NO sobre-fragmentes proyectos pequeños: si el proyecto entero es sencillo (< 300 líneas totales), usa pocos archivos cohesivos (2 a 4 subtareas claras).\n"
            "3. En proyectos medianos/grandes, CADA subtarea debe tocar ESTRICTAMENTE 1 solo archivo en `target_files` (solo permite 2 si no compilan por separado).\n"
            "4. Incluye SOLO 0 a 2 archivos en `context_files` para mantener el prompt compacto (< 2,500 tokens).\n"
            "5. En `architecture_summary`, documenta SIEMPRE el contrato exacto de firmas/imports/rutas/esquemas entre módulos (nombres exactos de clases, columnas ORM y campos Pydantic) para que los modelos locales no inventen nombres ni versiones obsoletas de librerías (ej. en Pydantic v2 usar `from pydantic_settings import BaseSettings`).\n"
            "   Para tests con BD (ej. `tests/conftest.py`), exige SIEMPRE BD aislada en memoria (`sqlite+aiosqlite:///:memory:` con `StaticPool` y `app.dependency_overrides[get_db]`) para que las pruebas nunca choquen con tablas viejas de PostgreSQL/MySQL.\n"
            "6. Las `instructions` deben ser quirúrgicas, concisas y orientadas a código limpio con la menor cantidad de líneas innecesarias.\n"
            "7. ASIGNACIÓN DE MODELOS (MUY IMPORTANTE — usa nombres EXACTOS de la lista de modelos instalados):\n"
            f"   - Modelo coder MÁS CAPAZ (`{best_coder}`): asígnalo SIEMPRE a tareas de lógica compleja o crítica (servicios, workers asíncronos, routers con CRUD/auth, WebSockets, tests de integración, lógica SPA JS, algoritmos).\n"
            f"   - Modelo coder intermedio (`{mid_coder}`): úsalo para modelos ORM, esquemas, HTML estructurado o utilidades medianas.\n"
            f"   - Modelo coder rápido (`{fast_coder}`): úsalo SOLO para cambios muy simples (config básica, dependencias, constantes, CSS sencillo, DTOs triviales).\n"
            f"   - Modelo de documentación (`{best_doc}`): úsalo para README.md y documentación extensa.\n"
            "   - Usa `'gemini'` ÚNICAMENTE si la tarea es imposible para los modelos locales instalados.\n"
            f"8. Usa `num_ctx` de {default_ctx} para tareas principales (o 4096 en tareas pequeñas) y responde siempre en español.\n"
            "9. REGLA OBLIGATORIA PARA VIDEOJUEGOS, APPS DE ESCRITORIO Y APPS GRÁFICAS/GUI:\n"
            "   - Si es un **videojuego 2D/3D** (Bevy, Three.js, Pygame, Godot, Canvas, SDL, etc.): incluye SIEMPRE una subtarea dedicada a la **Escena Visual Jugable** (spawnear cámara `Camera3d`/`Camera2d`, iluminación/fondo, mallas 3D o sprites visibles para entorno/jugador/enemigos/proyectiles, captura real de teclado/ratón y *spawn* inicial al entrar a `Playing`), con un *smoke-test* que verifique cámara activa, entidad jugador y **transicione al estado jugable (`Playing`) ejecutando varios `update()`** para detectar en pruebas cualquier `Event`/`Resource` sin registrar (`add_event`/`init_resource`).\n"
            "   - Si es una **aplicación de escritorio o gráfica/GUI** (PyQt/PySide, Tkinter, GTK, Tauri, Electron, egui/iced/Slint, JavaFX/Swing, Flutter, Web UI): incluye SIEMPRE una subtarea dedicada a la **Sesión Gráfica e Interacción Real** (ventana principal visible, montaje de vistas/widgets/layouts, conexión real de botones/menús/formularios/eventos con los servicios y manejo de estados vacíos/error) y **pruebas gráficas/UI automatizadas** (ej. instanciación de ventana/widgets en modo `offscreen`/headless como `QT_QPA_PLATFORM=offscreen` o `pytest-qt`, renderizado de árbol de componentes con Testing Library/Playwright, y verificación de eventos/navegación) para garantizar que la interfaz nunca abra en blanco ni desconectada."
            f"{audit_rules}"
        )

        codebase_section = ""
        if existing_codebase.strip():
            codebase_section = f"\n\nCÓDIGO FUENTE EXISTENTE EN EL WORKSPACE:\n{existing_codebase}\n"

        graphical_preset = ""
        if graphical_mode:
            graphical_preset = (
                "\n\nPERFIL ACTIVO: 🎮 MODO VIDEOJUEGO / APP GRÁFICA (CALIDAD VISUAL Y UX OBLIGATORIA):\n"
                "- Geometría/Arte: Prohibido representar entidades principales con una sola primitiva plana (un solo cubo/círculo). "
                "Exige modelos compuestos (rig jerárquico de 4–6+ piezas con animación básica) o sprites/widgets estilizados con texturas procedurales.\n"
                "- Materiales/Iluminación/Post-proceso: En 3D incluye cámara con HDR, Bloom, Tonemapping, sombras suaves, luz principal + Rim Light, niebla atmosférica (DistanceFog) y sombra de contacto AO. "
                "En 2D/GUI incluye layout responsivo limpio, paleta coherente, partículas/feedback visual y manejo de estados vacíos/error.\n"
                "- Escenario y Colisiones (si es juego): Nivel/pista cerrada con límites físicos sin huecos, colisiones completas (entorno, entidad-entidad, proyectiles) y spawns garantizados en zona libre.\n"
                "- UX Completa: Menú Principal, HUD compacto con telemetría real (nunca '--'), Menú de Pausa con ESC y panel interactivo para remapear controles (`KeyBindings`) con botón Restaurar Defecto (o navegación/configuración completa si es app de escritorio/GUI).\n"
                "- Smoke-Test Obligatorio: El test de integración debe verificar Cámara + entidades/vistas principales, transicionar al estado activo (`Playing` / pantalla principal) y ejecutar múltiples ticks/eventos sin panics."
            )

        prompt = (
            f"PROYECTO: {project_name}\n\n"
            f"MODELOS LOCALES INSTALADOS EN OLLAMA:\n{models_desc}\n\n"
            f"ARCHIVOS ACTUALES EN EL WORKSPACE:\n{workspace_tree}\n\n"
            f"ESPECIFICACIÓN / OBJETIVO DEL PROYECTO:\n{specification}"
            f"{graphical_preset}"
            f"{codebase_section}\n\n"
            "Genera el plan estructurado de micro-tareas ordenadas de principio a fin."
        )

        interaction, used_model, interaction_id, fallback_events = self._create_interaction_with_fallback(
            system_instruction=system_instruction,
            prompt=prompt,
            response_format={
                "type": "text",
                "mime_type": "application/json",
                "schema": ProjectPlanSchema.model_json_schema(),
            },
            preferred_model=model or self.default_model,
            sticky_model=sticky_model,
            previous_interaction_id=previous_interaction_id,
        )
        plan = ProjectPlanSchema.model_validate_json(interaction.output_text)
        return plan, used_model, interaction_id, fallback_events

    def split_task(
        self,
        task: Task,
        project_memory: str,
        available_local_models: list[dict],
        model: str | None = None,
        sticky_model: str | None = None,
        previous_interaction_id: str | None = None,
    ) -> tuple[SplitTasksSchema, str, str, list[str]]:
        models_desc = ", ".join(m["name"] for m in available_local_models) or "qwen2.5-coder:3b, qwen2.5-coder:1.5b"

        system_instruction = (
            "Eres un Arquitecto de Software ayudando a una PC con 3 GB de VRAM. "
            "La tarea actual es demasiado grande para un modelo local pequeño. "
            "Divídela en 2 a 4 sub-tareas más pequeñas, atómicas y secuenciales. "
            "Cada sub-tarea debe tocar 1 archivo idealmente y usar uno de los modelos disponibles. "
            "Responde en español."
        )

        prompt = (
            f"MODELOS LOCALES DISPONIBLES: {models_desc}\n\n"
            f"MEMORIA DEL PROYECTO:\n{project_memory or '(Sin memoria aún)'}\n\n"
            f"TAREA A DIVIDIR:\n"
            f"- Título: {task.title}\n"
            f"- Descripción: {task.description}\n"
            f"- Instrucciones: {task.instructions}\n"
            f"- Archivos objetivo: {task.target_files}\n"
            f"- Archivos de contexto: {task.context_files}\n"
            f"- Criterio de aceptación: {task.acceptance_criteria}\n"
        )

        interaction, used_model, interaction_id, fallback_events = self._create_interaction_with_fallback(
            system_instruction=system_instruction,
            prompt=prompt,
            response_format={
                "type": "text",
                "mime_type": "application/json",
                "schema": SplitTasksSchema.model_json_schema(),
            },
            preferred_model=model or self.default_model,
            sticky_model=sticky_model,
            previous_interaction_id=previous_interaction_id,
        )
        split = SplitTasksSchema.model_validate_json(interaction.output_text)
        return split, used_model, interaction_id, fallback_events

    def stream_escalated_task(
        self,
        user_prompt: str,
        model: str | None = None,
        sticky_model: str | None = None,
        previous_interaction_id: str | None = None,
    ) -> Generator[dict, None, None]:
        candidates = build_candidate_models(
            self.api_key,
            preferred_model=model or self.default_model,
            sticky_model=sticky_model,
        )
        last_error: Optional[Exception] = None

        for idx, model_name in enumerate(candidates):
            kwargs: dict[str, Any] = {
                "model": model_name,
                "system_instruction": LOCAL_WORKER_SYSTEM_PROMPT,
                "input": user_prompt,
                "stream": True,
                "timeout": 90.0,
            }
            use_prev_id = (
                bool(previous_interaction_id)
                and bool(sticky_model)
                and model_name == sticky_model
            )
            if use_prev_id:
                kwargs["previous_interaction_id"] = previous_interaction_id

            emitted_any_text = False
            try:
                activity_log.emit(
                    f"[Stream {idx + 1}/{len(candidates)}] Conectando con Gemini '{model_name}'...",
                    source="gemini",
                    level="info",
                )
                stream = self.client.interactions.create(**kwargs)
                interaction_id = ""
                yield {"type": "model_selected", "model": model_name}

                for event in stream:
                    if event.event_type == "interaction.created":
                        inter = getattr(event, "interaction", None)
                        if inter and getattr(inter, "id", None):
                            interaction_id = inter.id
                    elif event.event_type == "step.delta":
                        if getattr(event.delta, "type", None) == "text" and getattr(event.delta, "text", None):
                            emitted_any_text = True
                            yield {"type": "delta", "text": event.delta.text}
                    elif event.event_type == "interaction.completed":
                        inter = getattr(event, "interaction", None)
                        if inter and getattr(inter, "id", None):
                            interaction_id = inter.id
                        usage = getattr(inter, "usage", None) if inter else None
                        total = getattr(usage, "total_tokens", 0) if usage else 0
                        activity_log.emit(
                            f"Stream de Gemini '{model_name}' completado ({total} tokens).",
                            source="gemini",
                            level="ok",
                        )
                        yield {
                            "type": "stats",
                            "output_tokens": total,
                            "tokens_per_sec": 0,
                            "model": model_name,
                            "interaction_id": interaction_id,
                        }
                return
            except Exception as exc:
                last_error = exc
                err_desc = describe_error(exc)
                if is_permanent_not_found(exc):
                    _UNAVAILABLE_MODELS.add(model_name)
                if not emitted_any_text and is_recoverable_error(exc) and idx < len(candidates) - 1:
                    next_model = candidates[idx + 1]
                    reason = f"'{model_name}' falló ({err_desc}); cambiando a '{next_model}'."
                    activity_log.emit(reason, source="gemini", level="warn")
                    yield {
                        "type": "fallback",
                        "from_model": model_name,
                        "to_model": next_model,
                        "reason": reason,
                    }
                    continue
                activity_log.emit(
                    f"Error en stream de Gemini '{model_name}': {err_desc}",
                    source="gemini",
                    level="error",
                )
                raise

        raise RuntimeError(
            f"Ninguno de los modelos Gemini disponibles pudo responder. Último error: {last_error}"
        )
