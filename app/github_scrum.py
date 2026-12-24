from __future__ import annotations

import json
import re
import shutil
import subprocess
import time
from typing import Optional

from app.activity_log import activity_log
from app.models import Project, Task, utc_now_iso

_GH_STATUS_CACHE: tuple[float, dict] | None = None
_GH_CACHE_TTL_SEC = 30.0


def parse_github_repo(remote_url: str) -> dict:
    """
    Extrae owner/repo y URL web desde un remote de Git (HTTPS o SSH).
    Si no es un repo válido o no tiene remote, devuelve repo_name='Ninguno'.
    """
    raw = (remote_url or "").strip()
    if not raw:
        return {
            "connected": False,
            "is_github": False,
            "repo_name": "Ninguno",
            "repo_url": "",
        }

    # SSH: git@github.com:owner/repo.git
    m_ssh = re.match(r"^git@github\.com:([^/]+/[^/]+?)(?:\.git)?$", raw)
    if m_ssh:
        slug = m_ssh.group(1)
        return {
            "connected": True,
            "is_github": True,
            "repo_name": slug,
            "repo_url": f"https://github.com/{slug}",
        }

    # HTTPS: https://github.com/owner/repo(.git)
    m_https = re.match(r"^https?://(?:[^@]+@)?github\.com/([^/]+/[^/]+?)(?:\.git)?/?$", raw)
    if m_https:
        slug = m_https.group(1)
        return {
            "connected": True,
            "is_github": True,
            "repo_name": slug,
            "repo_url": f"https://github.com/{slug}",
        }

    # Otro proveedor Git (GitLab, Bitbucket, local)
    clean_name = raw.rstrip("/").removesuffix(".git").split("/")[-1] or raw
    return {
        "connected": True,
        "is_github": False,
        "repo_name": clean_name,
        "repo_url": raw if raw.startswith("http") else "",
    }


def get_gh_cli_status(force_refresh: bool = False) -> dict:
    """Verifica si GitHub CLI (`gh`) está instalado y autenticado."""
    global _GH_STATUS_CACHE
    now = time.monotonic()
    if not force_refresh and _GH_STATUS_CACHE and (now - _GH_STATUS_CACHE[0]) < _GH_CACHE_TTL_SEC:
        return _GH_STATUS_CACHE[1].copy()

    if not shutil.which("gh"):
        res = {
            "installed": False,
            "authenticated": False,
            "account": "",
            "hint": "Instala con: sudo pacman -S github-cli && gh auth login",
        }
        _GH_STATUS_CACHE = (now, res)
        return res

    try:
        proc = subprocess.run(
            ["gh", "auth", "status"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        combined = (proc.stdout + "\n" + proc.stderr).strip()
        if proc.returncode == 0:
            m_user = re.search(r"Logged in to github\.com account\s+([^\s(]+)", combined)
            if not m_user:
                m_user = re.search(r"Logged in to github\.com as\s+([^\s(]+)", combined)
            account = m_user.group(1) if m_user else "autenticado"
            res = {
                "installed": True,
                "authenticated": True,
                "account": account,
                "hint": "",
            }
        else:
            res = {
                "installed": True,
                "authenticated": False,
                "account": "",
                "hint": "Ejecuta en tu terminal: gh auth login",
            }
    except Exception as exc:
        res = {
            "installed": True,
            "authenticated": False,
            "account": "",
            "hint": f"Error consultando gh: {exc}",
        }

    _GH_STATUS_CACHE = (now, res)
    return res


def _run_gh(args: list[str], timeout: int = 30) -> tuple[int, str, str]:
    proc = subprocess.run(
        ["gh", *args],
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    return proc.returncode, proc.stdout, proc.stderr


def _ensure_scrum_labels(repo: str) -> None:
    labels = [
        ("epic", "0052cc", "Tarea Padre / Épica que agrupa subtareas atómicas"),
        ("ai-task", "5319e7", "Subtarea atómica orquestada por GestorModelosIA"),
        ("status:todo", "cfd3d7", "Pendiente en Scrum"),
        ("status:in-progress", "1d76db", "En proceso (bloqueada para evitar pisada)"),
        ("status:done", "0e8a16", "Completada y verificada"),
        ("status:obsolete", "8b949e", "Reemplazado por nueva replanificación"),
    ]
    for name, color, desc in labels:
        _run_gh(
            ["label", "create", name, "--repo", repo, "--color", color, "--description", desc, "--force"],
            timeout=15,
        )


def _ensure_milestone(repo: str, sprint_name: str) -> Optional[str]:
    sprint = (sprint_name or "").strip()
    if not sprint:
        return None
    rc, out, _ = _run_gh(["api", f"repos/{repo}/milestones?state=all"], timeout=15)
    if rc == 0 and out.strip():
        try:
            existing = json.loads(out)
            for m in existing:
                if (m.get("title") or "").strip().lower() == sprint.lower():
                    return m["title"]
        except Exception:
            pass
    rc2, _, _ = _run_gh(
        ["api", f"repos/{repo}/milestones", "-f", f"title={sprint}", "-f", "state=open"],
        timeout=15,
    )
    return sprint if rc2 == 0 else None


def format_task_as_issue_body(task: Task) -> str:
    targets = "\n".join(f"- `{f}`" for f in task.target_files) or "- *(Por definir)*"
    contexts = "\n".join(f"- `{f}`" for f in task.context_files) or "- *(Ninguno)*"
    return (
        f"### Descripción\n{task.description or 'Micro-tarea del proyecto.'}\n\n"
        f"### Instrucciones Técnicas\n{task.instructions or 'Seguir especificación del proyecto.'}\n\n"
        f"### Archivos Objetivo (`target_files`)\n{targets}\n\n"
        f"### Archivos de Contexto (`context_files`)\n{contexts}\n\n"
        f"### Criterio de Aceptación\n{task.acceptance_criteria or 'Compila y pasa verificación sin errores.'}\n\n"
        f"---\n"
        f"*Modelo sugerido:* `{task.active_model}` • *Contexto:* `{task.num_ctx}` tokens • "
        f"*ID local:* `{task.id}`"
    )


def parse_issue_body_to_task_fields(body: str) -> dict:
    """Extrae target_files, context_files e instrucciones si el Issue vino de GestorModelosIA o manual."""
    text = body or ""
    targets: list[str] = []
    contexts: list[str] = []

    m_t = re.search(r"### Archivos Objetivo[^\n]*\n(.*?)(?=\n### |\n---|\Z)", text, re.DOTALL)
    if m_t:
        targets = re.findall(r"`([^`]+)`", m_t.group(1))

    m_c = re.search(r"### Archivos de Contexto[^\n]*\n(.*?)(?=\n### |\n---|\Z)", text, re.DOTALL)
    if m_c:
        contexts = re.findall(r"`([^`]+)`", m_c.group(1))

    m_i = re.search(r"### Instrucciones Técnicas\n(.*?)(?=\n### |\n---|\Z)", text, re.DOTALL)
    instructions = m_i.group(1).strip() if m_i else text.strip()

    m_a = re.search(r"### Criterio de Aceptación\n(.*?)(?=\n### |\n---|\Z)", text, re.DOTALL)
    criteria = m_a.group(1).strip() if m_a else "Compila y pasa verificación sin errores."

    return {
        "instructions": instructions,
        "target_files": [t for t in targets if t != "(Por definir)"],
        "context_files": [c for c in contexts if c != "(Ninguno)"],
        "acceptance_criteria": criteria,
    }


def _sanitize_repo_name(name: str) -> str:
    """Convierte el nombre del proyecto en un slug seguro para GitHub (letras, números, guiones)."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", (name or "").strip()).strip("-.")
    return cleaned or "proyecto-ia"


def ensure_github_repo_for_project(
    project: Project,
    *,
    visibility: str = "private",
) -> dict:
    """
    Si GitHub CLI (`gh`) está autenticado en el sistema y el workspace aún no tiene remote
    en GitHub, inicializa Git (si hace falta), crea el repositorio en GitHub y hace push inicial.
    """
    from pathlib import Path

    gh_status = get_gh_cli_status(force_refresh=True)
    if not gh_status["installed"] or not gh_status["authenticated"]:
        raise RuntimeError(gh_status.get("hint") or "GitHub CLI (gh) no está autenticado en el sistema.")

    ws = Path(project.workspace_path).expanduser().resolve()
    if not ws.exists():
        ws.mkdir(parents=True, exist_ok=True)

    # 1) Si no existe .git, inicializar repositorio local y commit inicial
    if not (ws / ".git").exists():
        subprocess.run(["git", "init", "-b", "main"], cwd=str(ws), capture_output=True, text=True, timeout=15)
        subprocess.run(["git", "add", "."], cwd=str(ws), capture_output=True, text=True, timeout=15)
        st = subprocess.run(["git", "status", "--porcelain"], cwd=str(ws), capture_output=True, text=True, timeout=10)
        if st.stdout.strip():
            subprocess.run(
                ["git", "commit", "-m", f"chore: inicializar repositorio {project.name}"],
                cwd=str(ws),
                capture_output=True,
                text=True,
                timeout=15,
            )

    # Verificar si ya existe al menos un commit (requerido para --push)
    has_commit = subprocess.run(["git", "rev-parse", "--verify", "HEAD"], cwd=str(ws), capture_output=True, text=True, timeout=10).returncode == 0
    if not has_commit:
        readme = ws / "README.md"
        if not readme.exists():
            readme.write_text(f"# {project.name}\n", encoding="utf-8")
        subprocess.run(["git", "add", "."], cwd=str(ws), capture_output=True, text=True, timeout=15)
        subprocess.run(
            ["git", "commit", "-m", f"chore: commit inicial de {project.name}"],
            cwd=str(ws),
            capture_output=True,
            text=True,
            timeout=15,
        )

    repo_slug_name = _sanitize_repo_name(project.name)
    vis_flag = "--public" if visibility == "public" else "--private"
    activity_log.emit(
        f"Creando repositorio GitHub '{repo_slug_name}' ({visibility}) automáticamente con gh CLI...",
        source="git",
        level="info",
    )
    rc, out, err = _run_gh(
        [
            "repo", "create", repo_slug_name,
            vis_flag,
            "--source", str(ws),
            "--remote", "origin",
            "--push",
        ],
        timeout=45,
    )
    if rc != 0:
        err_msg = (err or out or "").strip()
        # Si el repo ya existía en la cuenta, vincular remote origin y hacer push
        if "already exists" in err_msg.lower() and gh_status.get("account"):
            full_slug = f"{gh_status['account']}/{repo_slug_name}"
            subprocess.run(
                ["git", "remote", "add", "origin", f"git@github.com:{full_slug}.git"],
                cwd=str(ws),
                capture_output=True,
                text=True,
                timeout=10,
            )
            subprocess.run(
                ["git", "push", "-u", "origin", "HEAD"],
                cwd=str(ws),
                capture_output=True,
                text=True,
                timeout=30,
            )
            activity_log.emit(
                f"Repositorio existente '{full_slug}' vinculado y sincronizado automáticamente.",
                source="git",
                level="ok",
            )
            return {
                "created": False,
                "repo_name": full_slug,
                "repo_url": f"https://github.com/{full_slug}",
            }
        raise RuntimeError(f"No se pudo crear el repositorio en GitHub: {err_msg}")

    account = gh_status.get("account") or ""
    full_slug = f"{account}/{repo_slug_name}" if account else repo_slug_name
    m_url = re.search(r"https://github\.com/([^\s]+)", out + "\n" + err)
    if m_url:
        full_slug = m_url.group(1).strip().rstrip("/")
    activity_log.emit(
        f"✅ Repositorio GitHub '{full_slug}' creado y conectado automáticamente.",
        source="git",
        level="ok",
    )
    return {
        "created": True,
        "repo_name": full_slug,
        "repo_url": f"https://github.com/{full_slug}",
    }


def publish_tasks_to_github(project: Project, repo_slug: str) -> dict:
    """
    Publica las tareas en GitHub Scrum con jerarquía Épica (Tarea Padre) -> Sub-tareas atómicas:
    - Crea el Milestone del Sprint y etiquetas Scrum.
    - Crea cada subtarea como Issue individual.
    - Crea un Issue Padre (Épica) por cada grupo `epic_title` con checklist nativo `- [ ] #N` de sus subtareas.
    """
    gh_status = get_gh_cli_status(force_refresh=True)
    if not gh_status["installed"] or not gh_status["authenticated"]:
        raise RuntimeError(gh_status["hint"] or "GitHub CLI (gh) no está autenticado.")

    activity_log.emit(
        f"Preparando tablero Scrum jerárquico en GitHub '{repo_slug}' (Sprint: {project.github_sprint or 'General'})...",
        source="git",
        level="info",
    )
    _ensure_scrum_labels(repo_slug)
    milestone = _ensure_milestone(repo_slug, project.github_sprint)

    created_count = 0
    skipped_count = 0
    epics_created = 0

    # Agrupar tareas por Épica preservando el orden
    epic_groups: dict[str, list[Task]] = {}
    for task in project.tasks:
        epic_name = (task.epic_title or "General").strip() or "General"
        epic_groups.setdefault(epic_name, []).append(task)

    for epic_name, group_tasks in epic_groups.items():
        # 1) Crear subtareas que aún no tengan Issue
        for task in group_tasks:
            if task.github_issue_number:
                skipped_count += 1
                continue

            status_label = "status:done" if task.status == "done" else "status:todo"
            issue_title = f"[#{task.order + 1}] {task.title}"
            body = f"> **Épica:** {epic_name}\n\n" + format_task_as_issue_body(task)

            args = [
                "issue", "create",
                "--repo", repo_slug,
                "--title", issue_title,
                "--body", body,
                "--label", f"ai-task,{status_label}",
            ]
            if milestone:
                args.extend(["--milestone", milestone])

            rc, out, err = _run_gh(args, timeout=25)
            if rc != 0:
                activity_log.emit(
                    f"Error creando Issue para subtarea #{task.order + 1}: {err.strip() or out.strip()}",
                    source="git",
                    level="error",
                )
                raise RuntimeError(f"Error creando Issue en GitHub: {err.strip() or out.strip()}")

            url = out.strip().splitlines()[-1].strip()
            m_num = re.search(r"/issues/(\d+)$", url)
            if m_num:
                task.github_issue_number = int(m_num.group(1))
                task.github_issue_url = url
                task.updated_at = utc_now_iso()
                created_count += 1
                activity_log.emit(
                    f"Subtarea Issue #{task.github_issue_number} creada en {repo_slug}: {task.title}",
                    source="git",
                    level="ok",
                )
                if task.status == "done":
                    _run_gh(
                        [
                            "issue", "close", str(task.github_issue_number),
                            "--repo", repo_slug,
                            "--comment", "Cerrado automáticamente desde GestorModelosIA (subtarea ya completada localmente).",
                        ],
                        timeout=15,
                    )

        # 2) Crear Issue Padre (Épica) con checklist nativo de sus subtareas si aún no existe
        existing_epic_num = next((t.github_epic_issue_number for t in group_tasks if t.github_epic_issue_number), None)
        if not existing_epic_num and any(t.github_issue_number for t in group_tasks):
            checklist_lines = []
            for t in group_tasks:
                if t.github_issue_number:
                    mark = "x" if t.status == "done" else " "
                    checklist_lines.append(f"- [{mark}] #{t.github_issue_number} {t.title}")
            all_done = all(t.status == "done" for t in group_tasks)
            epic_status_label = "status:done" if all_done else "status:todo"
            epic_body = (
                f"## Épica: {epic_name}\n\n"
                f"Tarea padre del Sprint **{milestone or project.github_sprint}** dividida en "
                f"**{len(checklist_lines)} subtareas atómicas** optimizadas para modelos locales.\n\n"
                f"### Subtareas\n" + "\n".join(checklist_lines)
            )
            e_args = [
                "issue", "create",
                "--repo", repo_slug,
                "--title", f"[Épica] {epic_name}",
                "--body", epic_body,
                "--label", f"epic,ai-task,{epic_status_label}",
            ]
            if milestone:
                e_args.extend(["--milestone", milestone])

            rc_e, out_e, _ = _run_gh(e_args, timeout=25)
            if rc_e == 0:
                epic_url = out_e.strip().splitlines()[-1].strip()
                m_epic = re.search(r"/issues/(\d+)$", epic_url)
                if m_epic:
                    epic_num = int(m_epic.group(1))
                    epics_created += 1
                    for t in group_tasks:
                        t.github_epic_issue_number = epic_num
                        t.github_epic_issue_url = epic_url
                    activity_log.emit(
                        f"Épica padre #{epic_num} creada en {repo_slug}: {epic_name} ({len(checklist_lines)} subtareas)",
                        source="git",
                        level="ok",
                    )

    cleanup = _cleanup_obsolete_sprint_issues(repo_slug, milestone, project)
    obsolete_total = cleanup["obsolete_tasks_closed"] + cleanup["obsolete_epics_closed"]
    activity_log.emit(
        f"Scrum publicado en {repo_slug} (Sprint: {milestone or project.github_sprint}): "
        f"{created_count} subtarea(s) y {epics_created} épica(s) creadas; "
        f"{obsolete_total} issue(s) obsoleto(s) cerrados como not planned.",
        source="git",
        level="ok",
    )

    return {
        "repo": repo_slug,
        "milestone": milestone or "",
        "created": created_count,
        "epics_created": epics_created,
        "skipped": skipped_count,
        "obsolete_closed": cleanup["obsolete_tasks_closed"],
        "obsolete_epics_closed": cleanup["obsolete_epics_closed"],
    }


def _cleanup_obsolete_sprint_issues(
    repo_slug: str,
    milestone: Optional[str],
    project: Project,
) -> dict:
    """
    Cierra como `not planned` + `status:obsolete` los issues abiertos `ai-task` (y épicas `epic`)
    de este mismo Sprint que quedaron huérfanos tras una replanificación.
    - NUNCA toca issues cerrados (`status:done`), ni en `status:in-progress`, ni asignados a alguien.
    - NUNCA cierra una épica si aún tiene alguna subtarea en `status:in-progress`.
    """
    args = [
        "issue", "list",
        "--repo", repo_slug,
        "--state", "open",
        "--label", "ai-task",
        "--limit", "200",
        "--json", "number,title,labels,assignees,milestone,body",
    ]
    if milestone:
        args.extend(["--milestone", milestone])

    rc, out, _ = _run_gh(args, timeout=25)
    if rc != 0 or not out.strip():
        return {"obsolete_tasks_closed": 0, "obsolete_epics_closed": 0}

    try:
        open_issues = json.loads(out)
    except Exception:
        return {"obsolete_tasks_closed": 0, "obsolete_epics_closed": 0}

    active_task_nums = {t.github_issue_number for t in project.tasks if t.github_issue_number}
    active_epic_nums = {t.github_epic_issue_number for t in project.tasks if t.github_epic_issue_number}
    active_epic_titles = {
        f"[épica] {(t.epic_title or 'General').strip().lower()}"
        for t in project.tasks
    }

    # Identificar subtareas en progreso para proteger sus épicas padre
    in_progress_issue_nums: set[int] = set()
    in_progress_epic_names: set[str] = set()
    for iss in open_issues:
        labels = {lbl.get("name", "").lower() for lbl in (iss.get("labels") or [])}
        if "status:in-progress" in labels:
            in_progress_issue_nums.add(int(iss["number"]))
            m_ep = re.search(r">\s*\*\*Épica:\*\*\s*(.+)", iss.get("body") or "")
            if m_ep:
                in_progress_epic_names.add(m_ep.group(1).strip().lower())

    obsolete_tasks_closed = 0
    obsolete_epics_closed = 0

    for iss in open_issues:
        num = int(iss["number"])
        title = (iss.get("title") or "").strip()
        labels = {lbl.get("name", "").lower() for lbl in (iss.get("labels") or [])}
        assignees = iss.get("assignees") or []
        body = iss.get("body") or ""

        # Reglas de protección estrictas
        if "status:done" in labels or "status:in-progress" in labels or assignees:
            continue

        is_epic = "epic" in labels
        if not is_epic:
            if num in active_task_nums:
                continue
            if "status:todo" not in labels:
                continue
            _run_gh(
                [
                    "issue", "edit", str(num),
                    "--repo", repo_slug,
                    "--remove-label", "status:todo",
                    "--add-label", "status:obsolete",
                ],
                timeout=15,
            )
            rc_c, _, _ = _run_gh(
                [
                    "issue", "close", str(num),
                    "--repo", repo_slug,
                    "--reason", "not planned",
                    "--comment", "Reemplazado por nueva replanificación en GestorModelosIA",
                ],
                timeout=15,
            )
            if rc_c == 0:
                obsolete_tasks_closed += 1
        else:
            if num in active_epic_nums or title.lower() in active_epic_titles:
                continue
            # Proteger si tiene alguna subtarea en progreso (por checklist #N o nombre de épica)
            epic_clean = re.sub(r"^\[épica\]\s*", "", title, flags=re.IGNORECASE).strip().lower()
            referenced_nums = {int(n) for n in re.findall(r"#(\d+)", body)}
            if (epic_clean and epic_clean in in_progress_epic_names) or (referenced_nums & in_progress_issue_nums):
                continue
            _run_gh(
                [
                    "issue", "edit", str(num),
                    "--repo", repo_slug,
                    "--remove-label", "status:todo",
                    "--add-label", "status:obsolete",
                ],
                timeout=15,
            )
            rc_c, _, _ = _run_gh(
                [
                    "issue", "close", str(num),
                    "--repo", repo_slug,
                    "--reason", "not planned",
                    "--comment", "Reemplazado por nueva replanificación en GestorModelosIA",
                ],
                timeout=15,
            )
            if rc_c == 0:
                obsolete_epics_closed += 1

    return {
        "obsolete_tasks_closed": obsolete_tasks_closed,
        "obsolete_epics_closed": obsolete_epics_closed,
    }


def claim_github_issue(
    repo_slug: str,
    issue_number: Optional[int],
    epic_issue_number: Optional[int] = None,
) -> dict:
    """
    Bloqueo colaborativo anti-pisada:
    1) Verifica en vivo si el Issue sigue OPEN y NO está en `status:in-progress` por otro colega.
    2) Si está libre, lo marca `status:in-progress`, lo asigna a `@me` y marca la Épica padre `En proceso`.
    """
    if not repo_slug or repo_slug == "Ninguno" or not issue_number:
        return {"allowed": True, "skipped": True}

    gh_status = get_gh_cli_status()
    if not gh_status["installed"] or not gh_status["authenticated"]:
        return {"allowed": True, "skipped": True}

    my_account = (gh_status.get("account") or "").lower()
    rc, out, err = _run_gh(
        [
            "issue", "view", str(issue_number),
            "--repo", repo_slug,
            "--json", "state,labels,assignees",
        ],
        timeout=15,
    )
    if rc != 0:
        activity_log.emit(
            f"No se pudo verificar el estado del Issue #{issue_number} en GitHub ({err.strip()}); continuando localmente.",
            source="git",
            level="warn",
        )
        return {"allowed": True, "skipped": True}

    try:
        data = json.loads(out or "{}")
    except Exception:
        return {"allowed": True, "skipped": True}

    state = (data.get("state") or "").upper()
    labels = {(lbl.get("name") or "").lower() for lbl in data.get("labels", [])}
    assignees = [(a.get("login") or "").lower() for a in data.get("assignees", [])]

    if state == "CLOSED":
        msg = f"⛔ Issue #{issue_number} ya está CERRADO en GitHub (completado por otro colega). Se omite para evitar pisar cambios."
        activity_log.emit(msg, source="git", level="warn")
        return {"allowed": False, "reason": "closed", "message": msg}

    if "status:in-progress" in labels:
        assigned_to_me = bool(my_account and my_account in assignees)
        if not assigned_to_me:
            who = ", ".join(f"@{a}" for a in assignees) if assignees else "otro colaborador"
            msg = f"⛔ Issue #{issue_number} ya está 'En proceso' en GitHub ({who}). Se bloquea la ejecución para evitar pisar trabajo."
            activity_log.emit(msg, source="git", level="warn")
            return {"allowed": False, "reason": "in_progress_by_other", "message": msg}
        activity_log.emit(
            f"Issue #{issue_number} ya estaba 'En proceso' asignado a @{my_account}; retomando.",
            source="git",
            level="info",
        )
        return {"allowed": True, "claimed": True}

    # Reclamar el Issue en GitHub -> En proceso
    _run_gh(
        [
            "issue", "edit", str(issue_number),
            "--repo", repo_slug,
            "--remove-label", "status:todo",
            "--add-label", "status:in-progress",
            "--add-assignee", "@me",
        ],
        timeout=15,
    )
    if epic_issue_number:
        _run_gh(
            [
                "issue", "edit", str(epic_issue_number),
                "--repo", repo_slug,
                "--remove-label", "status:todo",
                "--add-label", "status:in-progress",
            ],
            timeout=15,
        )

    activity_log.emit(
        f"🔒 Issue #{issue_number} pasado a 'En proceso' en GitHub (@{my_account or 'me'}) para evitar pisadas.",
        source="git",
        level="ok",
    )
    return {"allowed": True, "claimed": True}


def release_github_issue(
    repo_slug: str,
    issue_number: Optional[int],
    *,
    completed: bool,
) -> None:
    """Actualiza el Issue en GitHub al terminar (`status:done`) o al fallar/cancelar (`status:todo`)."""
    if not repo_slug or repo_slug == "Ninguno" or not issue_number:
        return
    gh_status = get_gh_cli_status()
    if not gh_status["installed"] or not gh_status["authenticated"]:
        return

    if completed:
        _run_gh(
            [
                "issue", "edit", str(issue_number),
                "--repo", repo_slug,
                "--remove-label", "status:in-progress",
                "--add-label", "status:done",
            ],
            timeout=15,
        )
        activity_log.emit(
            f"Issue #{issue_number} marcado como 'status:done' en GitHub.",
            source="git",
            level="ok",
        )
    else:
        _run_gh(
            [
                "issue", "edit", str(issue_number),
                "--repo", repo_slug,
                "--remove-label", "status:in-progress",
                "--add-label", "status:todo",
            ],
            timeout=15,
        )
        activity_log.emit(
            f"🔓 Issue #{issue_number} liberado a 'status:todo' en GitHub.",
            source="git",
            level="info",
        )


def sync_tasks_from_github(project: Project, repo_slug: str) -> dict:
    """
    Sincroniza Issues de GitHub hacia el tablero local:
    - Si un Issue vinculado fue cerrado en GitHub -> marca la tarea local como 'done'.
    - Si hay Issues abiertos nuevos creados desde GitHub -> los importa como tareas locales listas para Ollama.
    """
    gh_status = get_gh_cli_status(force_refresh=True)
    if not gh_status["installed"] or not gh_status["authenticated"]:
        raise RuntimeError(gh_status["hint"] or "GitHub CLI (gh) no está autenticado.")

    activity_log.emit(
        f"Sincronizando Issues Scrum desde GitHub '{repo_slug}'...",
        source="git",
        level="info",
    )
    rc, out, err = _run_gh(
        [
            "issue", "list",
            "--repo", repo_slug,
            "--state", "all",
            "--limit", "100",
            "--json", "number,title,body,state,url",
        ],
        timeout=25,
    )
    if rc != 0:
        raise RuntimeError(f"Error consultando Issues en GitHub: {err.strip() or out.strip()}")

    issues = json.loads(out or "[]")
    by_number = {t.github_issue_number: t for t in project.tasks if t.github_issue_number}

    imported = 0
    updated = 0

    for issue in reversed(issues):
        num = issue.get("number")
        state = (issue.get("state") or "").upper()
        title = re.sub(r"^\[#\d+\]\s*", "", (issue.get("title") or "").strip())
        url = issue.get("url") or f"https://github.com/{repo_slug}/issues/{num}"
        body = issue.get("body") or ""

        if num in by_number:
            t = by_number[num]
            changed = False
            if state == "CLOSED" and t.status != "done":
                t.status = "done"
                changed = True
            elif state == "OPEN" and t.status == "done":
                t.status = "pending"
                changed = True
            if title and title != t.title:
                t.title = title
                changed = True
            if changed:
                t.updated_at = utc_now_iso()
                updated += 1
        elif state == "OPEN":
            parsed = parse_issue_body_to_task_fields(body)
            new_task = Task(
                order=len(project.tasks),
                title=title or f"Issue #{num}",
                description=f"Importada desde GitHub Issue #{num}",
                instructions=parsed["instructions"] or f"Resolver GitHub Issue #{num}: {title}",
                recommended_model="qwen2.5-coder:3b",
                target_files=parsed["target_files"],
                context_files=parsed["context_files"],
                acceptance_criteria=parsed["acceptance_criteria"],
                github_issue_number=num,
                github_issue_url=url,
                status="pending",
            )
            project.tasks.append(new_task)
            imported += 1

    for idx, t in enumerate(project.tasks):
        t.order = idx

    activity_log.emit(
        f"Sincronización Scrum completada: {imported} importadas, {updated} actualizadas desde {repo_slug}.",
        source="git",
        level="ok",
    )
    return {"repo": repo_slug, "imported": imported, "updated": updated}


def append_closes_issue_to_commit(commit_message: str, issue_number: Optional[int]) -> str:
    """Agrega 'Closes #N' al mensaje de commit si la tarea está vinculada a un Issue en GitHub."""
    msg = (commit_message or "").strip()
    if not issue_number or not msg:
        return msg
    ref = f"Closes #{issue_number}"
    if re.search(rf"\b(?:closes|fixes|resolves)\s+#{issue_number}\b", msg, re.IGNORECASE):
        return msg
    return f"{msg}\n\n{ref}"
