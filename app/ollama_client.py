from __future__ import annotations

import json
import os
import re
import subprocess
import time
from typing import AsyncGenerator

import httpx


def classify_model_for_hardware(
    name: str,
    size_bytes: int,
    gpu_vram_mb: int | None = None,
    ram_gb: float | None = None,
) -> dict:
    """
    Clasifica dinámicamente un modelo de Ollama en función de la VRAM real de la GPU
    y la RAM total del sistema, dejando ~22% de margen de VRAM para KV cache / contexto.
    """
    size_gb = round(size_bytes / (1024**3), 2) if size_bytes else 0.0
    lower = name.lower()

    vram_mb = int(gpu_vram_mb) if gpu_vram_mb is not None else 3072
    vram_gb = max(0.0, vram_mb / 1024.0)
    ram_total_gb = float(ram_gb) if ram_gb is not None else get_system_ram_gb()

    if vram_gb > 0 and size_gb <= vram_gb * 0.45:
        tier = "gpu_fast"
        badge = "100% GPU • Ultra rápido"
        safe_ctx = 8192
        max_ctx = 16384
    elif vram_gb > 0 and size_gb <= vram_gb * 0.78:
        tier = "gpu_fit"
        badge = "100% GPU • Óptimo"
        safe_ctx = 8192 if vram_gb >= 8.0 else (6144 if vram_gb >= 5.5 else 4096)
        max_ctx = 16384 if vram_gb >= 8.0 else 8192
    elif size_gb <= vram_gb + (ram_total_gb * 0.45):
        tier = "hybrid"
        badge = "Híbrido GPU+RAM • Alta capacidad"
        safe_ctx = 8192 if (vram_gb + ram_total_gb) >= 24.0 else (6144 if (vram_gb + ram_total_gb) >= 16.0 else 4096)
        max_ctx = 8192
    else:
        tier = "cpu_heavy"
        badge = "Mayormente RAM/CPU"
        safe_ctx = 4096 if ram_total_gb >= 16.0 else 2048
        max_ctx = 6144

    role = "General / Texto"
    if "coder" in lower or "code" in lower or "starcoder" in lower:
        role = "Código"
    elif "gemma" in lower:
        role = "Razonamiento / Redacción"
    elif "llama" in lower:
        role = "Texto / Documentación"

    return {
        "name": name,
        "size_gb": size_gb,
        "tier": tier,
        "badge": badge,
        "role": role,
        "safe_ctx": safe_ctx,
        "max_ctx": max_ctx,
    }


def classify_model_for_3gb_vram(name: str, size_bytes: int) -> dict:
    """Alias retrocompatible que usa el perfil de 3 GB VRAM + 16 GB RAM."""
    return classify_model_for_hardware(name, size_bytes, gpu_vram_mb=3072, ram_gb=16.0)


_HW_CTX_CACHE: tuple[float, int, float] | None = None
_VALID_CTX_TIERS = (2048, 4096, 6144, 8192, 16384)


def _estimate_model_size_gb(model_name: str, model_size_gb: float | None = None) -> float:
    if model_size_gb is not None and model_size_gb > 0:
        return float(model_size_gb)
    lower = (model_name or "").lower()
    m = re.search(r"(\d+(?:\.\d+)?)\s*b\b", lower)
    if m:
        params_b = float(m.group(1))
        # Aproximación Q4_K_M (~0.65 GB por cada 1B de parámetros)
        return round(max(0.6, params_b * 0.65), 2)
    return 2.0


def compute_effective_num_ctx(
    configured_ctx: int,
    total_input_tokens: int,
    compute_mode: str,
    model_name: str = "",
    *,
    gpu_vram_mb: int | None = None,
    ram_gb: float | None = None,
    model_size_gb: float | None = None,
) -> dict:
    """
    Calcula dinámicamente la ventana de contexto efectiva (`num_ctx`) según la VRAM
    real de la GPU, la RAM total del equipo, el peso del modelo y el modo de cómputo.
    """
    global _HW_CTX_CACHE
    if gpu_vram_mb is None or ram_gb is None:
        now = time.monotonic()
        if _HW_CTX_CACHE and (now - _HW_CTX_CACHE[0]) < 15.0:
            cached_vram, cached_ram = _HW_CTX_CACHE[1], _HW_CTX_CACHE[2]
        else:
            gpu_info = get_gpu_vram_info()
            cached_vram = int(gpu_info.get("total_mb") or 0) if gpu_info.get("available") else 0
            cached_ram = get_system_ram_gb()
            _HW_CTX_CACHE = (now, cached_vram, cached_ram)
        if gpu_vram_mb is None:
            gpu_vram_mb = cached_vram
        if ram_gb is None:
            ram_gb = cached_ram

    vram_gb = max(0.0, float(gpu_vram_mb) / 1024.0)
    ram_total = max(1.0, float(ram_gb))
    est_model_gb = _estimate_model_size_gb(model_name, model_size_gb)

    # Calcular techo seguro de auto-ajuste según memoria libre real
    if compute_mode == "gpu_only" and vram_gb > 0:
        free_vram = vram_gb - est_model_gb
        if free_vram >= 4.0:
            max_auto_ctx = 16384
        elif free_vram >= 1.8:
            max_auto_ctx = 8192
        elif free_vram >= 1.2:
            max_auto_ctx = 6144
        else:
            max_auto_ctx = 4096
    else:
        # Híbrido GPU + RAM (o solo CPU si no hay GPU NVIDIA)
        usable_mem = vram_gb + (ram_total * 0.60) - est_model_gb
        if usable_mem >= 16.0:
            max_auto_ctx = 16384
        elif usable_mem >= 6.5:
            max_auto_ctx = 8192
        elif usable_mem >= 3.5:
            max_auto_ctx = 6144
        else:
            max_auto_ctx = 4096

    # Contexto necesario dejando ~45% de margen para la respuesta generada
    needed_ctx = int(total_input_tokens * 1.45)
    base_ctx = int(configured_ctx or 4096)
    ceiling = max(base_ctx, max_auto_ctx)

    effective_ctx = base_ctx
    if needed_ctx > effective_ctx and ceiling > effective_ctx:
        for tier in _VALID_CTX_TIERS:
            if tier >= needed_ctx and tier <= ceiling:
                effective_ctx = tier
                break
        else:
            effective_ctx = ceiling

    hw_label = (
        f"{vram_gb:.1f}GB VRAM + {ram_total:.0f}GB RAM"
        if vram_gb > 0
        else f"CPU + {ram_total:.0f}GB RAM"
    )
    return {
        "effective_ctx": effective_ctx,
        "configured_ctx": base_ctx,
        "max_auto_ctx": max_auto_ctx,
        "auto_adjusted": effective_ctx != base_ctx,
        "hardware_summary": hw_label,
    }


def filter_models_for_compute_mode(models: list[dict], compute_mode: str) -> list[dict]:
    """Filtra y ajusta los límites de contexto de modelos según el modo de cómputo elegido."""
    result: list[dict] = []
    for m in models:
        item = dict(m)
        if compute_mode == "gpu_only":
            if item.get("tier") in ("gpu_fast", "gpu_fit"):
                result.append(item)
        else:
            # En modo GPU + RAM, ampliamos contexto seguro apoyándonos en la RAM del sistema
            if item.get("tier") in ("gpu_fit", "hybrid"):
                item["safe_ctx"] = max(item.get("safe_ctx", 4096), 6144)
            elif item.get("tier") == "cpu_heavy":
                item["safe_ctx"] = max(item.get("safe_ctx", 4096), 4096)
            result.append(item)
    return result or models


def reassign_tasks_for_compute_mode(
    tasks: list,
    installed_models: list[dict],
    compute_mode: str,
) -> dict:
    """
    Reasigna automáticamente modelo y num_ctx de las tareas NO completadas
    para aprovechar al máximo el modo elegido ('gpu_only' vs 'gpu_ram').
    """
    if not installed_models:
        return {"reassigned": 0, "mode": compute_mode}

    by_name = {m["name"]: m for m in installed_models}
    gpu_models = [m for m in installed_models if m["tier"] in ("gpu_fast", "gpu_fit")]
    hybrid_models = [m for m in installed_models if m["tier"] in ("hybrid", "cpu_heavy")]

    def _pick(pool: list[dict], prefer_coder: bool, prefer_largest: bool) -> str | None:
        if not pool:
            return None
        coders = [m for m in pool if "coder" in m["name"].lower() or "code" in m["name"].lower()]
        docs = [m for m in pool if m not in coders]
        candidates = coders if (prefer_coder and coders) else (docs if (not prefer_coder and docs) else pool)
        candidates = sorted(candidates, key=lambda x: x["size_gb"], reverse=prefer_largest)
        return candidates[0]["name"]

    best_gpu_coder = _pick(gpu_models, prefer_coder=True, prefer_largest=True) or installed_models[0]["name"]
    fast_gpu_coder = _pick(gpu_models, prefer_coder=True, prefer_largest=False) or best_gpu_coder
    best_gpu_doc = _pick(gpu_models, prefer_coder=False, prefer_largest=True) or best_gpu_coder

    hybrid_coders = [m for m in hybrid_models if "coder" in m["name"].lower() or "code" in m["name"].lower()]
    # Preferir el coder híbrido más capaz (ej. 7b sobre 4b), priorizando tier 'hybrid' sobre 'cpu_heavy'
    hybrid_coders_sorted = sorted(
        hybrid_coders,
        key=lambda x: (0 if x.get("tier") == "hybrid" else 1, -x.get("size_gb", 0.0)),
    )
    best_hybrid_coder = hybrid_coders_sorted[0]["name"] if hybrid_coders_sorted else None
    best_hybrid_general = _pick(hybrid_models, prefer_coder=False, prefer_largest=True)

    reassigned = 0
    for task in tasks:
        if task.status == "done":
            continue
        current_model = task.active_model
        if current_model == "gemini":
            continue

        title_lower = f"{task.title} {' '.join(task.target_files)}".lower()
        is_doc = any(k in title_lower for k in ("readme", "doc", ".md", "manual", "guia"))
        is_simple = (
            len(task.target_files) <= 1
            and len(task.context_files) <= 1
            and any(k in title_lower for k in ("pom.xml", "makefile", "config", ".env", "dto", "interface"))
        )

        new_model = current_model
        new_ctx = task.num_ctx

        if compute_mode == "gpu_only":
            # Si tenía un modelo híbrido/CPU, bajarlo al mejor modelo 100% GPU
            info = by_name.get(current_model)
            if not info or info["tier"] not in ("gpu_fast", "gpu_fit"):
                new_model = best_gpu_doc if is_doc else (fast_gpu_coder if is_simple else best_gpu_coder)
            # Proteger VRAM según el safe_ctx calculado para el hardware real del equipo
            final_info = by_name.get(new_model)
            if final_info and final_info["tier"] == "gpu_fit":
                cap_ctx = int(final_info.get("safe_ctx") or 4096)
                if new_ctx > cap_ctx:
                    new_ctx = cap_ctx
            elif final_info and final_info["tier"] == "gpu_fast":
                new_ctx = max(new_ctx, min(int(final_info.get("safe_ctx") or 8192), 8192))
        else:
            # Modo GPU + RAM: aprovechar modelos híbridos y mayor ventana de contexto
            if is_doc and best_hybrid_general:
                new_model = best_hybrid_general
                new_ctx = max(new_ctx, 6144)
            elif not is_simple and best_hybrid_coder:
                new_model = best_hybrid_coder
                new_ctx = max(new_ctx, 6144)
            elif not is_simple and len(task.context_files) >= 2:
                # Si no hay coder híbrido instalado, darle más contexto al coder 3B usando RAM
                new_model = best_gpu_coder
                new_ctx = max(new_ctx, 6144)

        if new_model != current_model or new_ctx != task.num_ctx:
            task.selected_model = new_model
            task.num_ctx = new_ctx
            reassigned += 1

    return {"reassigned": reassigned, "mode": compute_mode}


def get_system_ram_gb() -> float:
    """Detecta la RAM total del sistema en GB (Linux / POSIX)."""
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        return round((pages * page_size) / (1024**3), 1)
    except Exception:
        return 16.0


def get_recommended_models_for_mode(
    compute_mode: str,
    installed_models: list[dict],
    gpu_vram_mb: int = 3072,
    ram_gb: float = 16.0,
) -> dict:
    """
    Sugiere los modelos óptimos de Ollama según el hardware real (VRAM + RAM)
    y el modo elegido ('gpu_only' vs 'gpu_ram'), marcando cuáles ya están instalados.
    """
    installed_names = {m.get("name", "").lower() for m in installed_models}
    vram = gpu_vram_mb if gpu_vram_mb > 0 else 3072

    gpu_recs: list[dict] = []
    if vram <= 4200:
        gpu_recs = [
            {
                "name": "qwen2.5-coder:1.5b",
                "size_label": "~1.0 GB",
                "role": "Código rápido / configs / tareas simples",
                "tier_label": "100% GPU • Ultra rápido",
                "mode": "gpu_only",
            },
            {
                "name": "qwen2.5-coder:3b",
                "size_label": "~1.9 GB",
                "role": "Principal para código (servicios, lógica, controladores)",
                "tier_label": "100% GPU • Óptimo 3GB",
                "mode": "gpu_only",
            },
            {
                "name": "llama3.2:3b",
                "size_label": "~2.0 GB",
                "role": "Documentación, READMEs y texto general",
                "tier_label": "100% GPU • Óptimo 3GB",
                "mode": "gpu_only",
            },
        ]
    elif vram <= 8500:
        gpu_recs = [
            {
                "name": "qwen2.5-coder:3b",
                "size_label": "~1.9 GB",
                "role": "Código rápido y tareas ligeras",
                "tier_label": "100% GPU • Ultra rápido",
                "mode": "gpu_only",
            },
            {
                "name": "qwen2.5-coder:7b",
                "size_label": "~4.7 GB",
                "role": "Principal para código avanzado",
                "tier_label": "100% GPU • Óptimo 6-8GB",
                "mode": "gpu_only",
            },
            {
                "name": "gemma3:4b",
                "size_label": "~3.4 GB",
                "role": "Documentación y razonamiento",
                "tier_label": "100% GPU • Óptimo 6-8GB",
                "mode": "gpu_only",
            },
        ]
    else:
        gpu_recs = [
            {
                "name": "qwen2.5-coder:7b",
                "size_label": "~4.7 GB",
                "role": "Código rápido y general",
                "tier_label": "100% GPU • Ultra rápido",
                "mode": "gpu_only",
            },
            {
                "name": "qwen2.5-coder:14b",
                "size_label": "~9.0 GB",
                "role": "Código complejo y arquitectura",
                "tier_label": "100% GPU • Alta capacidad",
                "mode": "gpu_only",
            },
        ]

    recs = list(gpu_recs)

    if compute_mode == "gpu_ram":
        hybrid_extras: list[dict] = []
        if vram <= 4200 and ram_gb >= 12.0:
            hybrid_extras = [
                {
                    "name": "gemma3:4b",
                    "size_label": "~3.4 GB",
                    "role": "Documentación avanzada y razonamiento medio",
                    "tier_label": "Híbrido GPU + RAM",
                    "mode": "gpu_ram",
                },
                {
                    "name": "qwen2.5-coder:7b",
                    "size_label": "~4.7 GB",
                    "role": "Código complejo de mayor calidad (desbloqueado por 16GB RAM)",
                    "tier_label": "Híbrido GPU + RAM",
                    "mode": "gpu_ram",
                },
            ]
        elif ram_gb >= 24.0:
            hybrid_extras = [
                {
                    "name": "qwen2.5-coder:14b",
                    "size_label": "~9.0 GB",
                    "role": "Código complejo y refactorización pesada",
                    "tier_label": "Híbrido GPU + RAM",
                    "mode": "gpu_ram",
                }
            ]

        existing_rec_names = {r["name"] for r in recs}
        for ex in hybrid_extras:
            if ex["name"] not in existing_rec_names:
                recs.append(ex)

    enriched: list[dict] = []
    missing: list[dict] = []
    for r in recs:
        is_installed = (
            r["name"].lower() in installed_names
            or f"{r['name'].lower()}:latest" in installed_names
        )
        item = {**r, "installed": is_installed}
        enriched.append(item)
        if not is_installed:
            missing.append(item)

    return {
        "compute_mode": compute_mode,
        "gpu_vram_mb": vram,
        "ram_gb": ram_gb,
        "recommendations": enriched,
        "missing": missing,
        "missing_count": len(missing),
    }


def get_gpu_vram_info() -> dict:
    """Consulta nvidia-smi si está disponible para mostrar VRAM libre/usada en vivo."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.total,memory.free,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2,
        ).strip()
        if not out:
            return {"available": False}
        parts = [p.strip() for p in out.splitlines()[0].split(",")]
        return {
            "available": True,
            "name": parts[0],
            "used_mb": int(parts[1]),
            "total_mb": int(parts[2]),
            "free_mb": int(parts[3]),
            "temp_c": int(parts[4]) if len(parts) > 4 and parts[4].isdigit() else None,
        }
    except Exception:
        return {"available": False}


class OllamaClient:
    def __init__(self, base_url: str = "http://127.0.0.1:11434") -> None:
        self.base_url = base_url.rstrip("/")

    async def get_status(self) -> dict:
        try:
            async with httpx.AsyncClient(timeout=4.0) as client:
                tags_resp = await client.get(f"{self.base_url}/api/tags")
                tags_resp.raise_for_status()
                tags_data = tags_resp.json()

                running_models: list[dict] = []
                try:
                    ps_resp = await client.get(f"{self.base_url}/api/ps")
                    if ps_resp.status_code == 200:
                        for m in ps_resp.json().get("models", []):
                            running_models.append(
                                {
                                    "name": m.get("name"),
                                    "size_vram_mb": round(m.get("size_vram", 0) / (1024**2)),
                                    "size_mb": round(m.get("size", 0) / (1024**2)),
                                }
                            )
                except Exception:
                    pass

                gpu_info = get_gpu_vram_info()
                gpu_vram_mb = int(gpu_info.get("total_mb") or 0) if gpu_info.get("available") else 0
                ram_gb = get_system_ram_gb()

                models = [
                    classify_model_for_hardware(
                        m["name"],
                        m.get("size", 0),
                        gpu_vram_mb=gpu_vram_mb,
                        ram_gb=ram_gb,
                    )
                    for m in tags_data.get("models", [])
                ]
                models.sort(key=lambda x: x["size_gb"])

                return {
                    "online": True,
                    "base_url": self.base_url,
                    "models": models,
                    "running": running_models,
                    "hardware": {"gpu_vram_mb": gpu_vram_mb, "ram_gb": ram_gb},
                }
        except Exception as exc:
            return {
                "online": False,
                "base_url": self.base_url,
                "models": [],
                "running": [],
                "error": str(exc),
            }

    async def stream_chat(
        self,
        model: str,
        system_prompt: str,
        user_prompt: str,
        num_ctx: int = 4096,
        temperature: float = 0.2,
        num_predict: int = 4096,
    ) -> AsyncGenerator[dict, None]:
        safe_predict = max(1024, min(num_predict, num_ctx))
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "stream": True,
            "options": {
                "num_ctx": num_ctx,
                "num_predict": safe_predict,
                "temperature": temperature,
                "repeat_penalty": 1.07,
                "repeat_last_n": 128,
            },
        }

        recent_tail = ""
        # Sin límite de tiempo total: solo corta si Ollama se congela 90s sin emitir ningún token
        timeout = httpx.Timeout(connect=10.0, read=90.0, write=30.0, pool=10.0)
        async with httpx.AsyncClient(timeout=timeout) as client:
            async with client.stream(
                "POST",
                f"{self.base_url}/api/chat",
                json=payload,
            ) as response:
                if response.status_code != 200:
                    body = await response.aread()
                    raise RuntimeError(
                        f"Ollama respondió HTTP {response.status_code}: {body.decode('utf-8', errors='replace')}"
                    )

                async for line in response.aiter_lines():
                    if not line.strip():
                        continue
                    chunk = json.loads(line)
                    msg = chunk.get("message", {})
                    content = msg.get("content", "")
                    if content:
                        recent_tail = (recent_tail + content)[-2400:]
                        # Detectar SOLO bucles reales (evitando falsos positivos en código legítimo con bloques repetitivos como UI/ruedas):
                        # 1) Mismo fragmento (>=40 chars) repetido 5 veces seguidas sin variación, o
                        # 2) Bloque grande (>=120 chars) repetido >=6 veces en los últimos 2400 chars.
                        if len(recent_tail) >= 400:
                            is_stuck_loop = False
                            for pat_len in (40, 60, 90, 120):
                                if len(recent_tail) >= pat_len * 5:
                                    pat = recent_tail[-pat_len:]
                                    if pat.strip() and recent_tail.endswith(pat * 5):
                                        is_stuck_loop = True
                                        break
                            if not is_stuck_loop and len(recent_tail) >= 900:
                                big_seg = recent_tail[-120:]
                                if big_seg.strip() and recent_tail.count(big_seg) >= 6:
                                    is_stuck_loop = True
                            if is_stuck_loop:
                                raise RuntimeError(
                                    f"Bucle repetitivo detectado en Ollama '{model}'; abortado para proteger la GPU."
                                )
                        yield {"type": "delta", "text": content}

                    if chunk.get("done"):
                        eval_count = chunk.get("eval_count", 0)
                        eval_duration_ns = chunk.get("eval_duration", 0)
                        tok_per_sec = (
                            round(eval_count / (eval_duration_ns / 1e9), 1)
                            if eval_duration_ns > 0
                            else 0.0
                        )
                        yield {
                            "type": "stats",
                            "prompt_tokens": chunk.get("prompt_eval_count", 0),
                            "output_tokens": eval_count,
                            "tokens_per_sec": tok_per_sec,
                        }
                        break

    async def stream_pull_model(self, model_name: str) -> AsyncGenerator[dict, None]:
        """Descarga un modelo directamente en Ollama emitiendo progreso en tiempo real."""
        payload = {"name": model_name.strip(), "stream": True}
        timeout = httpx.Timeout(connect=10.0, read=600.0, write=30.0, pool=10.0)
        async with httpx.AsyncClient(timeout=timeout) as client:
            async with client.stream(
                "POST",
                f"{self.base_url}/api/pull",
                json=payload,
            ) as response:
                if response.status_code != 200:
                    body = await response.aread()
                    raise RuntimeError(
                        f"Ollama /api/pull respondió HTTP {response.status_code}: {body.decode('utf-8', errors='replace')}"
                    )

                async for line in response.aiter_lines():
                    if not line.strip():
                        continue
                    data = json.loads(line)
                    if data.get("error"):
                        raise RuntimeError(str(data["error"]))

                    total = data.get("total") or 0
                    completed = data.get("completed") or 0
                    pct = round((completed / total) * 100, 1) if total > 0 else None
                    yield {
                        "model": model_name,
                        "status": data.get("status", "descargando..."),
                        "completed": completed,
                        "total": total,
                        "pct": pct,
                    }
