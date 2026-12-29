from __future__ import annotations

import json
import shlex
import shutil
import subprocess
from pathlib import Path
from typing import Optional

import httpx

from app.activity_log import activity_log
from app.gemini_planner import GeminiPlanner
from app.github_scrum import parse_github_repo
from app.models import GitVerificationSchema


def _run_cmd(
    args: list[str],
    cwd: Path,
    timeout: int = 30,
) -> tuple[int, str, str]:
    proc = subprocess.run(
        args,
        cwd=str(cwd),
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    return proc.returncode, proc.stdout, proc.stderr


def get_git_status(workspace_path: str) -> dict:
    root = Path(workspace_path).expanduser().resolve()
    empty_repo = parse_github_repo("")
    if not root.exists():
        return {"is_repo": False, "error": "El directorio no existe.", **empty_repo}

    try:
        rc, out, _ = _run_cmd(["git", "rev-parse", "--is-inside-work-tree"], root, timeout=5)
        if rc != 0 or out.strip() != "true":
            return {"is_repo": False, "branch": "", "changed_files": [], "clean": True, **empty_repo}

        _, branch_out, _ = _run_cmd(["git", "rev-parse", "--abbrev-ref", "HEAD"], root, timeout=5)
        branch = branch_out.strip() or "HEAD"

        _, status_out, _ = _run_cmd(["git", "status", "--porcelain"], root, timeout=5)
        changed = [line.strip() for line in status_out.splitlines() if line.strip()]

        _, remote_out, _ = _run_cmd(["git", "remote", "get-url", "origin"], root, timeout=5)
        remote_url = remote_out.strip()
        repo_info = parse_github_repo(remote_url)

        return {
            "is_repo": True,
            "branch": branch,
            "changed_files": changed,
            "changed_count": len(changed),
            "clean": len(changed) == 0,
            "remote_url": remote_url,
            **repo_info,
        }
    except Exception as exc:
        return {"is_repo": False, "error": str(exc), **empty_repo}


INSTALL_HINTS_ARCH = {
    "nasm": "sudo pacman -S nasm",
    "arm-none-eabi-as": "sudo pacman -S arm-none-eabi-binutils qemu-user",
    "aarch64-linux-gnu-as": "sudo pacman -S aarch64-linux-gnu-binutils qemu-user",
    "make": "sudo pacman -S make",
    "gcc": "sudo pacman -S gcc",
    "g++": "sudo pacman -S gcc",
    "clang": "sudo pacman -S clang",
    "ld": "sudo pacman -S binutils",
    "as": "sudo pacman -S binutils",
    "java": "sudo pacman -S jdk17-openjdk",
    "mvn": "sudo pacman -S maven",
    "gradle": "sudo pacman -S gradle",
    "cargo": "sudo pacman -S rust",
    "go": "sudo pacman -S go",
    "node": "sudo pacman -S nodejs npm",
    "npm": "sudo pacman -S nodejs npm",
    "python3": "sudo pacman -S python",
    "dotnet": "sudo pacman -S dotnet-sdk",
}


def detect_toolchain_health(workspace_path: str, custom_command: str = "") -> dict:
    """
    Detecta el stack/lenguaje del proyecto, el comando de verificación automático
    y si faltan compiladores o herramientas instaladas para validar los cambios.
    """
    root = Path(workspace_path).expanduser().resolve()
    if not root.exists():
        return {
            "stack": "Desconocido",
            "command": custom_command.strip(),
            "ready": False,
            "missing_tools": [],
            "install_hint": "",
            "warning": "El directorio del proyecto aún no existe.",
        }

    stack = "Genérico"
    command = (custom_command or "").strip()
    required_tools: list[str] = []

    if (root / "mvnw").exists():
        stack = "Java / Maven"
        command = command or "./mvnw -q test-compile"
        required_tools = ["java"]
    elif (root / "pom.xml").exists():
        stack = "Java / Maven"
        command = command or "mvn -q test-compile"
        required_tools = ["java", "mvn"]
    elif (root / "gradlew").exists():
        stack = "Java / Gradle"
        command = command or "./gradlew compileJava --quiet"
        required_tools = ["java"]
    elif (root / "build.gradle").exists() or (root / "build.gradle.kts").exists():
        stack = "Java / Gradle"
        command = command or "gradle compileJava --quiet"
        required_tools = ["java", "gradle"]
    elif (root / "Makefile").exists() or (root / "makefile").exists():
        mk = (root / "Makefile") if (root / "Makefile").exists() else (root / "makefile")
        mk_text = ""
        try:
            mk_text = mk.read_text(encoding="utf-8", errors="replace").lower()
        except Exception:
            pass
        command = command or "make"
        required_tools = ["make"]
        if "nasm" in mk_text or any(root.rglob("*.asm")):
            stack = "Assembler (NASM / Makefile)"
            required_tools.extend(["nasm", "ld"])
        elif "aarch64" in mk_text:
            stack = "Assembler ARM64 (Makefile)"
            required_tools.append("aarch64-linux-gnu-as")
        elif "arm-" in mk_text or "armv7" in mk_text or any(root.rglob("*.s")):
            stack = "Assembler ARM (Makefile)"
            if not (shutil.which("arm-linux-gnueabihf-as") or shutil.which("arm-none-eabi-as")):
                required_tools.append("arm-none-eabi-as")
        elif "g++" in mk_text or any(root.rglob("*.cpp")):
            stack = "C++ (Makefile)"
            required_tools.append("g++")
        elif "gcc" in mk_text or any(root.rglob("*.c")):
            stack = "C (Makefile)"
            required_tools.append("gcc")
        elif "clang" in mk_text:
            stack = "C/C++ (Clang / Makefile)"
            required_tools.append("clang")
        else:
            stack = "Makefile"
    elif (root / "Cargo.toml").exists():
        stack = "Rust (Cargo)"
        command = command or "cargo check"
        required_tools = ["cargo"]
    elif (root / "go.mod").exists():
        stack = "Go"
        command = command or "go build ./..."
        required_tools = ["go"]
    elif (root / "tsconfig.json").exists():
        stack = "TypeScript / Node"
        has_local_tsc = (root / "node_modules" / ".bin" / "tsc").exists()
        has_local_vitest = (root / "node_modules" / ".bin" / "vitest").exists()
        pm = "pnpm" if ((root / "pnpm-lock.yaml").exists() and shutil.which("pnpm")) else (
            "npm" if shutil.which("npm") else ("pnpm" if shutil.which("pnpm") else "npm")
        )
        if not command:
            if has_local_tsc and has_local_vitest:
                command = "./node_modules/.bin/tsc --noEmit && ./node_modules/.bin/vitest run"
            elif has_local_tsc:
                command = "./node_modules/.bin/tsc --noEmit"
            else:
                command = f"{pm} exec tsc --noEmit" if pm == "pnpm" else "npx tsc --noEmit"
        required_tools = ["node"] if has_local_tsc else ["node", pm]
    elif (root / "package.json").exists():
        stack = "JavaScript / Node"
        pm = "pnpm" if ((root / "pnpm-lock.yaml").exists() and shutil.which("pnpm")) else (
            "npm" if shutil.which("npm") else ("pnpm" if shutil.which("pnpm") else "npm")
        )
        command = command or f"{pm} run build"
        required_tools = ["node", pm]
    elif (root / "pyproject.toml").exists() or (root / "requirements.txt").exists() or any(root.glob("*.py")):
        stack = "Python"
        command = command or "python3 -m compileall -q ."
        required_tools = ["python3"]
    elif any(root.glob("*.csproj")):
        stack = "C# / .NET"
        command = command or "dotnet build"
        required_tools = ["dotnet"]
    elif any(root.rglob("*.asm")):
        stack = "Assembler (NASM)"
        required_tools = ["nasm", "ld"]

    # Si el usuario definió un comando personalizado, revisar también su binario principal
    if custom_command and custom_command.strip():
        try:
            first_bin = shlex.split(custom_command.strip())[0]
            if not first_bin.startswith("./") and "/" not in first_bin and first_bin not in required_tools:
                required_tools.insert(0, first_bin)
        except Exception:
            pass

    missing = [tool for tool in dict.fromkeys(required_tools) if not shutil.which(tool)]
    if missing:
        hints = [INSTALL_HINTS_ARCH.get(t, f"Instala '{t}' en tu sistema") for t in missing]
        # Combinar paquetes de pacman si todos son pacman
        pacman_pkgs = [h.removeprefix("sudo pacman -S ") for h in hints if h.startswith("sudo pacman -S ")]
        install_hint = (
            f"sudo pacman -S {' '.join(dict.fromkeys(pacman_pkgs))}"
            if len(pacman_pkgs) == len(hints)
            else " && ".join(dict.fromkeys(hints))
        )
        warning = (
            f"Falta(n) herramienta(s) de compilación para {stack}: {', '.join(missing)}. "
            f"Sin ellas las tareas no se podrán compilar ni validar automáticamente."
        )
        return {
            "stack": stack,
            "command": command,
            "ready": False,
            "missing_tools": missing,
            "install_hint": install_hint,
            "warning": warning,
        }

    if not command:
        return {
            "stack": stack,
            "command": "",
            "ready": False,
            "missing_tools": [],
            "install_hint": "",
            "warning": "No se detectó comando de compilación/pruebas automático. Configura uno en 'Comando de verificación' para validar cada tarea.",
        }

    return {
        "stack": stack,
        "command": command,
        "ready": True,
        "missing_tools": [],
        "install_hint": "",
        "warning": "",
    }


def detect_verify_command(workspace_path: str) -> str:
    """Detecta automáticamente un comando seguro de compilación/verificación según el stack."""
    info = detect_toolchain_health(workspace_path)
    return info.get("command", "") if info.get("ready") else ""


def _compact_cargo_errors(combined: str) -> str:
    """
    Elimina ruido de compilación de Cargo (`-L dependency=...` gigantes y bloques `warning:`)
    cuando existen errores reales (`error[E...]`, `error:`, `panicked at`), para que el LLM
    reciba el 100% del error real sin recortes por `[-1800:]`.
    """
    lines = [
        ln for ln in combined.splitlines()
        if not ("-L dependency=" in ln and len(ln) > 250)
    ]
    has_real_error = any(
        ln.lstrip().startswith(("error[", "error:")) or "panicked at" in ln or "FAILED" in ln
        for ln in lines
    )
    if not has_real_error:
        return "\n".join(lines).strip()

    filtered: list[str] = []
    skipping_warning = False
    for ln in lines:
        s = ln.lstrip()
        if s.startswith("warning:"):
            skipping_warning = True
            continue
        if skipping_warning:
            if (
                s.startswith(("error[", "error:", "Compiling ", "Checking ", "Finished ", "Running ", "failures:", "thread '", "test "))
                or "panicked at" in ln
            ):
                skipping_warning = False
            else:
                continue
        filtered.append(ln)
    return "\n".join(filtered).strip() or "\n".join(lines).strip()


def run_verify_command(workspace_path: str, custom_command: str = "", timeout: int = 120) -> dict:
    root = Path(workspace_path).expanduser().resolve()
    cmd_str = (custom_command or "").strip() or detect_verify_command(workspace_path)
    if not cmd_str:
        return {
            "ran": False,
            "command": "",
            "ok": True,
            "exit_code": 0,
            "output": "No se detectó comando de compilación automático (puedes configurar uno en el panel izquierdo).",
        }

    try:
        activity_log.emit(
            f"Ejecutando verificación de build: {cmd_str}",
            source="git",
            level="info",
        )
        if any(op in cmd_str for op in ("&&", "||", ";", "|")):
            args = ["bash", "-lc", cmd_str]
        else:
            args = shlex.split(cmd_str)
            # Si es ./mvnw o ./gradlew sin permiso +x, invocar con sh automáticamente
            if args and args[0] in ("./mvnw", "./gradlew"):
                script_path = root / args[0].removeprefix("./")
                if script_path.exists() and not script_path.stat().st_mode & 0o111:
                    args = ["sh", *args]
        effective_timeout = max(timeout, 600) if "cargo " in cmd_str else timeout
        rc, stdout, stderr = _run_cmd(args, root, timeout=effective_timeout)
        # En `cargo test`, los panics y `failures:` salen por `stdout`, mientras que los warnings de Cargo
        # salen por `stderr`. Poner `stderr` antes de `stdout` cuando hay fallos de test evita que `[-1800:]`
        # corte el mensaje real del panic.
        if rc != 0 and "cargo " in cmd_str and ("panicked at" in stdout or "failures:" in stdout or "FAILED" in stdout):
            combined = (stderr + "\n" + stdout).strip()
        else:
            combined = (stdout + "\n" + stderr).strip()

        # Fallback automático si un workspace Rust tiene un crate llamado `core` que sombrea `::core` en rustdoc (--doc)
        if (
            rc != 0
            and cmd_str.startswith("cargo test")
            and "--lib" not in cmd_str
            and "error: doctest failed" in combined
            and ("in `core`" in combined or "could not find" in combined)
        ):
            fallback_cargo = f"{cmd_str} --lib --bins --tests"
            activity_log.emit(
                f"rustdoc falló por crate `core` sombreando `::core`; ejecutando tests de librerías/binarios: {fallback_cargo}",
                source="git",
                level="warn",
            )
            return run_verify_command(workspace_path, fallback_cargo, timeout=effective_timeout)

        # Fallback automático si pnpm 11 bloquea por ERR_PNPM_IGNORED_BUILDS (esbuild, etc.)
        if rc != 0 and "ERR_PNPM_IGNORED_BUILDS" in combined and cmd_str.startswith("pnpm "):
            fallback_cmd = detect_verify_command(workspace_path)
            if fallback_cmd and fallback_cmd != cmd_str:
                activity_log.emit(
                    f"pnpm bloqueado por ERR_PNPM_IGNORED_BUILDS; usando verificador local directo: {fallback_cmd}",
                    source="git",
                    level="warn",
                )
                return run_verify_command(workspace_path, fallback_cmd, timeout=timeout)
        # Limpiar ruido de Cargo (`-L dependency=...` y bloques `warning:` cuando existen errores reales)
        if rc != 0 and "cargo " in cmd_str:
            combined = _compact_cargo_errors(combined)
        if len(combined) > 6000:
            combined = combined[-6000:]
        first_err = ""
        if rc != 0 and combined:
            err_lines = [ln.strip() for ln in combined.splitlines() if ln.strip()]
            first_err = " — " + " | ".join(err_lines[:2])[:220]
        activity_log.emit(
            f"Verificación {'exitosa (exit 0)' if rc == 0 else f'falló (exit {rc})'}: {cmd_str}{first_err}",
            source="git",
            level="ok" if rc == 0 else "error",
        )
        return {
            "ran": True,
            "command": cmd_str,
            "ok": rc == 0,
            "exit_code": rc,
            "output": combined or ("Compilación/verificación exitosa." if rc == 0 else "Falló sin salida."),
        }
    except subprocess.TimeoutExpired:
        return {
            "ran": True,
            "command": cmd_str,
            "ok": False,
            "exit_code": -1,
            "output": f"Timeout ({effective_timeout}s) ejecutando: {cmd_str}",
        }
    except Exception as exc:
        return {
            "ran": True,
            "command": cmd_str,
            "ok": False,
            "exit_code": -1,
            "output": f"No se pudo ejecutar '{cmd_str}': {exc}",
        }


def get_git_diff_summary(workspace_path: str, max_chars: int = 14000) -> str:
    root = Path(workspace_path).expanduser().resolve()
    parts: list[str] = []

    try:
        _, status_out, _ = _run_cmd(["git", "status", "--short"], root, timeout=5)
        if status_out.strip():
            parts.append(f"GIT STATUS:\n{status_out.strip()}")

        _, diff_out, _ = _run_cmd(["git", "diff", "--stat"], root, timeout=10)
        if diff_out.strip():
            parts.append(f"DIFF STAT:\n{diff_out.strip()}")

        _, full_diff, _ = _run_cmd(["git", "diff"], root, timeout=10)
        if full_diff.strip():
            parts.append(f"GIT DIFF:\n{full_diff.strip()}")

        # Incluir archivos nuevos (untracked)
        _, untracked_out, _ = _run_cmd(
            ["git", "ls-files", "--others", "--exclude-standard"],
            root,
            timeout=5,
        )
        untracked = [u.strip() for u in untracked_out.splitlines() if u.strip()]
        if untracked:
            untracked_chunks: list[str] = []
            for rel in untracked[:10]:
                p = root / rel
                if p.is_file() and p.stat().st_size < 40_000:
                    try:
                        txt = p.read_text(encoding="utf-8", errors="replace")[:2000]
                        untracked_chunks.append(f"+++ {rel} (nuevo)\n{txt}")
                    except Exception:
                        pass
            if untracked_chunks:
                parts.append("ARCHIVOS NUEVOS:\n" + "\n\n".join(untracked_chunks))
    except Exception as exc:
        return f"Error leyendo git diff: {exc}"

    combined = "\n\n".join(parts)
    if len(combined) > max_chars:
        combined = combined[:max_chars] + "\n... [diff truncado]"
    return combined


def ai_verify_and_generate_commit(
    *,
    workspace_path: str,
    task_title: str,
    task_description: str,
    verify_result: dict,
    diff_summary: str,
    verifier_provider: str = "gemini",
    gemini_api_key: str = "",
    gemini_model: str = "gemini-4-hydrogen",
    sticky_gemini_model: str = "",
    ollama_base_url: str = "http://127.0.0.1:11434",
    ollama_model: str = "qwen2.5-coder:3b",
) -> dict:
    """
    Usa Gemini ligero (sin previous_interaction_id ni historial previo) u Ollama local (0 tokens API)
    para verificar el montaje y redactar un commit coherente.
    """
    build_status = (
        f"Comando: {verify_result.get('command') or '(ninguno)'}\n"
        f"Resultado: {'ÉXITO (exit 0)' if verify_result.get('ok') else 'ERROR (exit ' + str(verify_result.get('exit_code')) + ')'}\n"
        f"Salida:\n{verify_result.get('output', '')[:2500]}"
    )

    system_prompt = (
        "Eres un revisor técnico senior y experto en Git. "
        "Revisa el resultado de compilación/verificación y el git diff de los cambios recientes.\n"
        "Reglas:\n"
        "1. Si la compilación falló (exit != 0) o ves errores graves (imports rotos, llaves sin cerrar, "
        "código incompleto o basura), marca `ok: false` y lista los problemas concretos en `issues`.\n"
        "2. Si todo está limpio y bien montado, marca `ok: true`.\n"
        "3. Redacta siempre un `commit_message` coherente y descriptivo en español siguiendo "
        "Conventional Commits (`feat(modulo): ...`, `fix(modulo): ...`, `docs: ...`, `refactor(modulo): ...`), "
        "que refleje con precisión los archivos y cambios reales del diff."
    )

    user_prompt = (
        f"TAREA RECIENTE: {task_title or '(Cambios en el repositorio)'}\n"
        f"DESCRIPCIÓN: {task_description or '(Sin descripción)'}\n\n"
        f"VERIFICACIÓN DE BUILD/COMPILACIÓN:\n{build_status}\n\n"
        f"CAMBIOS EN GIT:\n{diff_summary or '(Sin cambios detectados)'}"
    )

    # 1) Gemini ligero (stateless: SIN previous_interaction_id para no arrastrar los ~41k tokens de auditoría)
    if verifier_provider != "ollama" and gemini_api_key and gemini_api_key.strip():
        try:
            planner = GeminiPlanner(
                api_key=gemini_api_key.strip(),
                default_model=gemini_model or "gemini-4-hydrogen",
            )
            interaction, used_model, _, fallback_events = (
                planner._create_interaction_with_fallback(
                    system_instruction=system_prompt,
                    prompt=user_prompt,
                    response_format={
                        "type": "text",
                        "mime_type": "application/json",
                        "schema": GitVerificationSchema.model_json_schema(),
                    },
                    preferred_model=gemini_model or "gemini-4-hydrogen",
                    sticky_model=sticky_gemini_model or None,
                    previous_interaction_id=None,
                    timeout_sec=45.0,
                )
            )
            parsed = GitVerificationSchema.model_validate_json(interaction.output_text)
            ok = parsed.ok and bool(verify_result.get("ok", True))
            return {
                "ok": ok,
                "summary": parsed.summary,
                "issues": parsed.issues,
                "commit_message": parsed.commit_message.strip(),
                "provider": f"gemini:{used_model} (ligero)",
                "used_model": used_model,
                "fallback_events": fallback_events,
            }
        except Exception as exc:
            activity_log.emit(
                f"Gemini no pudo verificar el diff ({exc}); pasando a respaldo Ollama local...",
                source="git",
                level="warn",
            )

    # 2) Ollama local (seleccionado explícitamente o fallback) — 0 tokens API
    try:
        activity_log.emit(
            f"Verificando git diff con Ollama local ({ollama_model or 'qwen2.5-coder:3b'})...",
            source="ollama",
            level="info",
        )
        resp = httpx.post(
            f"{ollama_base_url.rstrip('/')}/api/chat",
            json={
                "model": ollama_model or "qwen2.5-coder:3b",
                "format": "json",
                "stream": False,
                "options": {"num_ctx": 4096, "temperature": 0.1},
                "messages": [
                    {
                        "role": "system",
                        "content": system_prompt
                        + '\nResponde SOLO con JSON válido: {"ok": true/false, "summary": "...", "issues": [], "commit_message": "..."}',
                    },
                    {"role": "user", "content": user_prompt[:9000]},
                ],
            },
            timeout=90.0,
        )
        resp.raise_for_status()
        content = resp.json().get("message", {}).get("content", "{}")
        data = json.loads(content)
        ok = bool(data.get("ok", verify_result.get("ok", True))) and bool(verify_result.get("ok", True))
        return {
            "ok": ok,
            "summary": str(data.get("summary") or "Verificación completada."),
            "issues": [str(i) for i in data.get("issues", [])],
            "commit_message": str(
                data.get("commit_message") or f"feat: {task_title or 'actualizar cambios del proyecto'}"
            ).strip(),
            "provider": f"ollama:{ollama_model}",
        }
    except Exception as exc:
        # 3) Último respaldo determinístico
        build_ok = bool(verify_result.get("ok", True))
        fallback_msg = f"feat: {task_title.lower()}" if task_title else "chore: actualizar archivos del proyecto"
        return {
            "ok": build_ok,
            "summary": (
                "Build verificado correctamente (mensaje generado localmente)."
                if build_ok
                else f"La verificación falló (revisa la salida del build). IA no disponible: {exc}"
            ),
            "issues": [] if build_ok else ["La compilación/verificación retornó error."],
            "commit_message": fallback_msg,
            "provider": "fallback",
        }


def execute_git_commit(
    workspace_path: str,
    message: str,
    paths: Optional[list[str]] = None,
) -> dict:
    root = Path(workspace_path).expanduser().resolve()
    msg = (message or "").strip()
    if not msg:
        return {"ok": False, "output": "El mensaje de commit no puede estar vacío."}

    try:
        if paths:
            rc, out, err = _run_cmd(["git", "add", "--", *paths], root, timeout=15)
        else:
            rc, out, err = _run_cmd(["git", "add", "-A"], root, timeout=15)
        if rc != 0:
            return {"ok": False, "output": (out + "\n" + err).strip()}

        rc, out, err = _run_cmd(["git", "commit", "-m", msg], root, timeout=20)
        combined = (out + "\n" + err).strip()
        if rc != 0:
            return {"ok": False, "output": combined or "No hubo cambios staged para commitear."}

        _, hash_out, _ = _run_cmd(["git", "rev-parse", "--short", "HEAD"], root, timeout=5)
        return {
            "ok": True,
            "commit_hash": hash_out.strip(),
            "message": msg,
            "output": combined,
        }
    except Exception as exc:
        return {"ok": False, "output": str(exc)}


def execute_git_push(workspace_path: str) -> dict:
    root = Path(workspace_path).expanduser().resolve()
    try:
        _, branch_out, _ = _run_cmd(["git", "rev-parse", "--abbrev-ref", "HEAD"], root, timeout=5)
        branch = branch_out.strip()
        rc, out, err = _run_cmd(["git", "push", "-u", "origin", branch], root, timeout=60)
        combined = (out + "\n" + err).strip()
        return {
            "ok": rc == 0,
            "branch": branch,
            "output": combined or ("Push completado." if rc == 0 else "Error haciendo push."),
        }
    except Exception as exc:
        return {"ok": False, "output": str(exc)}
