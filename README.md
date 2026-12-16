# Orquestador de Agentes Locales

Orquestador híbrido ligero (**FastAPI + HTML/CSS/JS puro**) que combina la **API de Gemini** como **Arquitecto** con modelos locales de **Ollama** como **Ejecutores**, diseñado para desarrollar y auditar proyectos medianos y grandes incluso en equipos con GPUs modestas (desde 3 GB de VRAM) y escalando dinámicamente a equipos con mayor VRAM y RAM.

---

## Características Principales

- **Arquitectura Híbrida (Gemini + Ollama Local):** Gemini planifica, audita el código existente y divide el proyecto en micro-tareas atómicas; los modelos locales de Ollama ejecutan la mayor parte del código sin consumir cuota de la nube.
- **Adaptación Dinámica al Hardware Real:** Detecta automáticamente la VRAM de tu GPU (`nvidia-smi`) y la RAM del sistema para clasificar cada modelo instalado (`100% GPU • Ultra rápido`, `100% GPU • Óptimo`, `Híbrido GPU+RAM`, `Mayormente RAM/CPU`) y ajustar ventanas de contexto (`num_ctx`).
- **Modos de Cómputo (`Solo GPU` vs `Híbrido GPU + RAM`):** Permite alternar entre velocidad máxima en VRAM o aprovechar modelos más capaces (como `qwen2.5-coder:7b` o `14b`) combinando GPU + RAM, con reasignación automática de tareas pendientes.
- **Instalador de Modelos Ollama en 1 Clic:** Sugiere modelos según tu hardware y modo activo, permitiendo descargarlos directamente desde la interfaz web con barra de progreso en vivo.
- **VRAM Guard + Mapa Vivo de Contratos:** Mide el presupuesto de tokens antes de ejecutar cada tarea e inyecta automáticamente un mapa compacto con las clases, columnas ORM, campos Pydantic y firmas reales del workspace para evitar desajustes entre archivos.
- **Autopilot Secuencial con Verificación y Rollback:**
  - **Auto-Split local (0 tokens API):** Si una tarea pide 3+ archivos a la vez, la divide automáticamente en 1 micro-tarea por archivo para que Ollama no trunque ni omita entregas.
  - **Validación automática por lenguaje:** Detecta comandos de compilación/pruebas (`pytest`, `mvnw`, `cargo`, `go build`, `make`, `npm run build`, etc.) y valida sintaxis/importaciones Python al instante (`py_compile` + `importlib`).
  - **Auto-reparación cruzada 100% local:** Si falla un test o importación por desajuste de contrato en otro archivo del workspace (ej. `models.py`, `schemas.py`, `conftest.py`), Ollama local repara automáticamente el archivo origen y re-verifica la tarea.
  - **Alerta de dependencias faltantes:** Detecta paquetes o herramientas faltantes (`pip`, `npm`, `go`, CLI), detiene la tarea sin gastar reintentos y muestra un modal grande con el comando exacto de instalación.
  - **Protección contra bucles repetitivos:** Aborta generaciones en bucle sin imponer límites artificiales de tiempo total.
- **Consola de Procesos en Vivo:** Stream SSE con historial persistente en disco (`data/activity.jsonl`), heartbeat watchdog y reconexión automática con resincronización.
- **Integración Git y GitHub Scrum:**
  - Verificación IA de diffs (`Gemini ligero` u `Ollama local`), generación de mensajes *Conventional Commits*, commits manuales o automáticos y `git push`.
  - Publicación de tareas como **Épicas → Subtareas** en GitHub Issues + Milestones, bloqueo colaborativo anti-pisada (`status:in-progress`) y limpieza automática de issues obsoletos (`not planned` + `status:obsolete`) tras replanificar.

---

## Requisitos y Dependencias

### Dependencias del Sistema
| Dependencia | Obligatoria | Propósito |
| --- | :---: | --- |
| **Python 3.11+** (probado hasta 3.14) | Sí | Ejecución del backend FastAPI y herramientas de análisis AST |
| **Ollama** (`ollama serve`) | Sí | Ejecución de modelos locales en GPU / GPU+RAM |
| **Clave de Gemini API** | Sí | Planificación de arquitectura, auditoría y escalado puntual ([Google AI Studio](https://aistudio.google.com/apikey)) |
| **Git** | Sí | Control de versiones, diffs, rollback y commits automáticos |
| **NVIDIA Driver + `nvidia-smi`** | Opcional | Monitor en vivo de VRAM/temperatura y clasificación automática por VRAM |
| **GitHub CLI (`gh`)** | Opcional | Publicación y sincronización de tablero Scrum en GitHub (`gh auth login`) |
| **`uv`** | Opcional | Alternativa rápida para crear `.venv` con `./run.sh` |

### Dependencias de Python (`requirements.txt` / `pyproject.toml`)
- `fastapi>=0.115.0` — API REST y servidor de archivos estáticos / SSE
- `uvicorn[standard]>=0.34.0` — Servidor ASGI local
- `httpx>=0.28.0` — Cliente HTTP asíncrono para Ollama (`chat`, `tags`, `ps`, `pull`)
- `google-genai>=3.5.0` — SDK oficial de Google Gemini (Interactions API)
- `pydantic>=2.10.0` — Validación de modelos de datos y salidas estructuradas
- `python-dotenv>=1.0.1` — Carga de variables de entorno desde `.env`

---

## Instalación Paso a Paso

### 1. Clonar el repositorio
```bash
git clone https://github.com/DiegoGToro/Orquestador-de-Agentes-Locales.git
cd Orquestador-de-Agentes-Locales
```

### 2. Instalar e iniciar Ollama
En Linux:
```bash
curl -fsSL https://ollama.com/install.sh | sh
sudo systemctl enable --now ollama
```
*(No necesitas descargar modelos manualmente antes de empezar: puedes instalarlos con 1 clic desde la interfaz web en el botón **📦 Modelos**.)*

### 3. Crear entorno virtual e instalar dependencias Python
**Opción A (con `python3` y `pip`):**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**Opción B (automática con `uv`):**
```bash
./run.sh
```

### 4. Configurar variables de entorno
Copia el archivo de ejemplo y agrega tu clave de Gemini API (también puedes configurarla desde la interfaz en **⚙ Ajustes**):
```bash
cp .env.example .env
```
Contenido de `.env`:
```env
GEMINI_API_KEY=tu_api_key_aqui
GEMINI_DEFAULT_MODEL=gemini-4-hydrogen
OLLAMA_BASE_URL=http://127.0.0.1:11434
APP_HOST=127.0.0.1
APP_PORT=8765
```

### 5. Ejecutar el Orquestador
**Ejecución manual:**
```bash
.venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8765
```
Luego abre en tu navegador: **`http://127.0.0.1:8765`**

**Ejecución persistente en segundo plano (Linux `systemd --user`):**
Edita las rutas de `WorkingDirectory` y `ExecStart` en `gestor-modelos-ia.service` para que apunten a tu carpeta local y actívalo:
```bash
mkdir -p ~/.config/systemd/user
cp gestor-modelos-ia.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now gestor-modelos-ia.service
systemctl --user status gestor-modelos-ia.service
```

---

## Guía Básica de Funcionamiento

1. **Configura tus modelos locales (`📦 Modelos`):**
   - Abre la app en `http://127.0.0.1:8765`.
   - En la barra superior verás tu VRAM en vivo, el estado de Ollama y el estado de Gemini API.
   - Si no tienes modelos instalados (o al cambiar a **Híbrido GPU + RAM**), haz clic en **⬇ Instalar sugeridos** o en **📦 Modelos** para descargarlos directamente desde la interfaz.

2. **Crea un Proyecto:**
   - Haz clic en **+ Nuevo**, indica el nombre, la **ruta local de tu workspace** (puede ser una carpeta vacía o un proyecto existente) y escribe la **especificación completa** de lo que quieres construir o completar.
   - Elige el **Modo de cómputo** (`Solo GPU` o `Híbrido GPU + RAM`), el **Modo de Commit** (`Manual`, `Automático` o `Desactivado`) y opcionalmente el **Comando de verificación** (ej. `.venv/bin/pytest -q`, `./mvnw -q test-compile`, `npm run build`).

3. **Planifica con Gemini:**
   - Activa **Auditar código existente del directorio** si el proyecto ya tiene código.
   - Pulsa **✨ Planificar con Gemini**. Gemini analizará tu workspace y tus modelos locales instalados, y generará micro-tareas atómicas ordenadas por dependencias y agrupadas por Épicas.

4. **Opcional — Publica el Scrum en GitHub:**
   - Si el workspace tiene un remote de GitHub y `gh auth login` está activo, pulsa **⬆ Publicar Scrum** para crear el Milestone del Sprint, las Épicas y sus Subtareas en GitHub Issues (limpiando automáticamente issues huérfanos si replanificaste).

5. **Ejecuta las tareas (Manual o Autopilot):**
   - **Modo Manual:** Selecciona una tarea, revisa el **VRAM Guard**, pulsa **▶ Ejecutar en Local (Ollama)**, inspecciona el Diff generado y haz clic en **✔ Aplicar cambios al disco y completar**.
   - **Modo Secuencial (Autopilot):** Pulsa **▶ Ejecutar Todo en Secuencia**. El orquestador ejecutará cada tarea una tras otra, validará compilación/tests, hará auto-reparación cruzada local si detecta desajustes entre archivos, hará commit si está en modo automático y actualizará los issues en GitHub.
   - Sigue todo el proceso en tiempo real desde la **Consola de Procesos** en la parte inferior.

---

## Estructura del Proyecto

```text
.
├── app/
│   ├── main.py            # Servidor FastAPI, endpoints REST/SSE y constructor de prompts
│   ├── autopilot.py       # Ejecutor secuencial, Auto-Split local, verificación y auto-reparación cruzada
│   ├── gemini_planner.py  # Cliente Gemini API (descubrimiento de modelos, fallback y planificación)
│   ├── ollama_client.py   # Cliente Ollama, clasificación dinámica por hardware, reasignación y pull SSE
│   ├── workspace.py       # Escáner de workspace, Mapa Vivo de Contratos, extracción de diffs y rollback
│   ├── git_verifier.py    # Detección de toolchains, ejecución de build/tests y commits con IA
│   ├── github_scrum.py    # Integración con GitHub CLI (Épicas, Subtareas, bloqueo y limpieza de obsoletos)
│   ├── activity_log.py    # Bus de eventos persistente (data/activity.jsonl) para la Consola de Procesos
│   ├── models.py          # Esquemas Pydantic de proyectos, tareas, ajustes y salidas estructuradas
│   └── storage.py         # Persistencia local en JSON (data/projects.json y data/settings.json)
├── static/
│   ├── index.html         # Interfaz web SPA (estudio de tareas, modales y consola)
│   ├── styles.css         # Estilos oscuros responsivos
│   └── app.js             # Lógica de cliente, SSE con heartbeat watchdog y diff viewer
├── pyproject.toml         # Metadatos y dependencias del proyecto
├── requirements.txt       # Dependencias Python para instalación rápida con pip
├── .env.example           # Plantilla de variables de entorno
├── run.sh                 # Script de arranque rápido con uv
└── gestor-modelos-ia.service  # Plantilla de servicio systemd --user
```

---

## Seguridad y Privacidad
- El archivo `.gitignore` excluye automáticamente `.env`, `data/` (donde se guarda tu `GEMINI_API_KEY` en `data/settings.json`, tus proyectos y logs locales) y `.venv/`. Nunca subas tu `.env` ni la carpeta `data/` a un repositorio público.
