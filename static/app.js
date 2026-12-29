const state = {
  status: null,
  projects: [],
  activeProjectId: null,
  activeTaskId: null,
  filter: "all",
  isStreaming: false,
  logSourceFilter: "all",
  logEntries: [],
  autopilotTimer: null,
  ollamaRecs: null,
  isPullingModels: false,
};

const $ = (id) => document.getElementById(id);

function showToast(msg, isError = false) {
  const toast = $("toast");
  toast.textContent = msg;
  toast.style.borderColor = isError ? "var(--danger)" : "var(--primary)";
  toast.classList.remove("hidden");
  clearTimeout(toast._timer);
  toast._timer = setTimeout(() => toast.classList.add("hidden"), 3800);
}

async function api(url, options = {}) {
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json", ...(options.headers || {}) },
    ...options,
  });
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const err = await res.json();
      detail = err.detail || detail;
    } catch {}
    throw new Error(detail);
  }
  return res.json();
}

function getActiveProject() {
  return state.projects.find((p) => p.id === state.activeProjectId) || null;
}

function getActiveTask() {
  const proj = getActiveProject();
  if (!proj) return null;
  return proj.tasks.find((t) => t.id === state.activeTaskId) || null;
}

// --- System Status (GPU + Ollama + Gemini) ---

async function refreshStatus() {
  try {
    const data = await api("/api/status");
    state.status = data;

    // GPU pill
    const gpuEl = $("pill-gpu");
    if (data.gpu && data.gpu.available) {
      const pct = Math.round((data.gpu.used_mb / Math.max(1, data.gpu.total_mb)) * 100);
      const temp = data.gpu.temp_c ? ` • ${data.gpu.temp_c}°C` : "";
      gpuEl.textContent = `VRAM: ${data.gpu.used_mb}/${data.gpu.total_mb} MB (${pct}%)${temp}`;
      gpuEl.className = "pill " + (pct > 85 ? "pill-err" : pct > 65 ? "pill-warn" : "pill-ok");
    } else {
      gpuEl.textContent = "GPU: nvidia-smi no disponible";
      gpuEl.className = "pill pill-muted";
    }

    // Ollama pill
    const olEl = $("pill-ollama");
    if (data.ollama && data.ollama.online) {
      const count = data.ollama.models.length;
      const loaded = data.ollama.running.length
        ? ` • Activo: ${data.ollama.running[0].name}`
        : "";
      olEl.textContent = `Ollama: Online (${count} modelos)${loaded}`;
      olEl.className = "pill pill-ok";
    } else {
      olEl.textContent = "Ollama: Desconectado";
      olEl.className = "pill pill-err";
    }

    // Gemini pill
    const gemEl = $("pill-gemini");
    if (data.gemini && data.gemini.configured) {
      gemEl.textContent = `Gemini API: Lista (${data.gemini.default_model})`;
      gemEl.className = "pill pill-ok clickable";
    } else {
      gemEl.textContent = "Gemini API: Sin clave (click aquí)";
      gemEl.className = "pill pill-warn clickable";
    }

    populateModelSelects();
  } catch (err) {
    console.error("Error refrescando estado:", err);
  }
}

function populateModelSelects() {
  if (!state.status) return;
  const geminiModels = state.status.gemini.available_models || [];
  const ollamaModels = (state.status.ollama && state.status.ollama.models) || [];

  // Gemini model selects
  for (const selectId of ["proj-gemini-model", "set-gemini-model"]) {
    const sel = $(selectId);
    if (!sel) continue;
    const prev = sel.value;
    sel.innerHTML = "";
    for (const m of geminiModels) {
      const opt = document.createElement("option");
      opt.value = m.id;
      opt.textContent = m.label;
      sel.appendChild(opt);
    }
    if (prev && geminiModels.some((m) => m.id === prev)) {
      sel.value = prev;
    } else {
      sel.value = state.status.gemini.default_model || "gemini-4-hydrogen";
    }
  }

  // Task model select (Ollama models)
  const taskSel = $("detail-model");
  if (taskSel) {
    const prev = taskSel.value;
    taskSel.innerHTML = "";
    for (const m of ollamaModels) {
      const opt = document.createElement("option");
      opt.value = m.name;
      opt.textContent = `${m.name} (${m.size_gb}GB • ${m.badge})`;
      taskSel.appendChild(opt);
    }
    if (!ollamaModels.length) {
      const opt = document.createElement("option");
      opt.value = "qwen2.5-coder:3b";
      opt.textContent = "qwen2.5-coder:3b (Ollama desconectado)";
      taskSel.appendChild(opt);
    }
    if (prev && [...taskSel.options].some((o) => o.value === prev)) {
      taskSel.value = prev;
    }
  }
}

// --- Projects ---

async function loadProjects() {
  state.projects = await api("/api/projects");
  if (!state.activeProjectId && state.projects.length > 0) {
    state.activeProjectId = state.projects[0].id;
  }
  renderProjects();
  renderActiveProject();
}

function renderProjects() {
  const list = $("project-list");
  list.innerHTML = "";
  if (!state.projects.length) {
    list.innerHTML = `<div class="muted">Aún no hay proyectos.</div>`;
    return;
  }
  for (const p of state.projects) {
    const done = p.tasks.filter((t) => t.status === "done").length;
    const item = document.createElement("div");
    item.className = "project-item" + (p.id === state.activeProjectId ? " active" : "");
    item.innerHTML = `
      <span class="project-item-name">${escapeHtml(p.name)}</span>
      <span class="muted">${done}/${p.tasks.length}</span>
    `;
    item.onclick = () => {
      state.activeProjectId = p.id;
      state.activeTaskId = p.tasks[0]?.id || null;
      renderProjects();
      renderActiveProject();
    };
    list.appendChild(item);
  }
}

function renderActiveProject() {
  const proj = getActiveProject();
  if (!proj) {
    $("project-editor-section").classList.add("hidden");
    $("tasks-container").classList.add("hidden");
    $("empty-project-state").classList.remove("hidden");
    if ($("pill-repo")) {
      $("pill-repo").textContent = "Repo: Ninguno";
      $("pill-repo").className = "pill pill-muted";
    }
    renderTaskDetail();
    return;
  }

  $("empty-project-state").classList.add("hidden");
  $("project-editor-section").classList.remove("hidden");
  $("tasks-container").classList.remove("hidden");

  $("proj-name").value = proj.name || "";
  $("proj-workspace").value = proj.workspace_path || "";
  $("proj-spec").value = proj.specification || "";
  $("proj-memory").value = proj.project_memory || "";
  $("proj-git-mode").value = proj.git_commit_mode || "manual";
  if ($("proj-git-verifier")) {
    $("proj-git-verifier").value = proj.git_verifier_provider || "gemini";
  }
  if ($("proj-compute-mode")) {
    $("proj-compute-mode").value = proj.compute_mode || "gpu_only";
  }
  if ($("proj-graphical-mode")) {
    $("proj-graphical-mode").checked = Boolean(proj.graphical_mode);
  }
  $("proj-verify-cmd").value = proj.verify_command || "";
  if ($("proj-github-sprint")) {
    $("proj-github-sprint").value = proj.github_sprint || "Sprint 1";
  }
  const preferredModel = proj.active_gemini_model || proj.gemini_model;
  if (preferredModel) {
    $("proj-gemini-model").value = preferredModel;
  }
  const sessionBar = $("proj-session-bar");
  if (sessionBar) {
    if (proj.active_gemini_model) {
      sessionBar.classList.remove("hidden");
      $("proj-session-label").textContent = `🔒 Sesión activa: ${proj.active_gemini_model}`;
    } else {
      sessionBar.classList.add("hidden");
    }
  }
  refreshGitStatus();
  refreshOllamaRecommendations();

  $("active-project-title").textContent = proj.name;
  const total = proj.tasks.length;
  const done = proj.tasks.filter((t) => t.status === "done").length;
  const pct = total ? Math.round((done / total) * 100) : 0;
  $("progress-fill").style.width = `${pct}%`;
  $("progress-text").textContent = `${done} / ${total} completadas (${pct}%)`;

  renderTaskList(proj);
  renderTaskDetail();
  refreshAutopilotStatus();
}

function renderTaskList(proj) {
  const container = $("task-list");
  container.innerHTML = "";

  const filtered = proj.tasks.filter((t) => {
    if (state.filter === "all") return true;
    return t.status === state.filter;
  });

  if (!filtered.length) {
    container.innerHTML = `
      <div class="empty-state" style="padding: 24px 10px;">
        <p>${proj.tasks.length ? "No hay tareas en este filtro." : "Aún no hay tareas. Haz clic en 'Planificar con Gemini' a la izquierda."}</p>
      </div>
    `;
    return;
  }

  // Agrupar visualmente por Épica (Tarea Padre -> Subtareas)
  const hasEpics = filtered.some((t) => t.epic_title && t.epic_title.trim() && t.epic_title !== "General");
  let lastEpic = null;

  for (const task of filtered) {
    if (hasEpics) {
      const epicName = (task.epic_title || "General").trim();
      if (epicName !== lastEpic) {
        lastEpic = epicName;
        const epicTasks = proj.tasks.filter((t) => ((t.epic_title || "General").trim()) === epicName);
        const epicDone = epicTasks.filter((t) => t.status === "done").length;
        const epicHeader = document.createElement("div");
        epicHeader.className = "epic-group-header";
        const epicLink = task.github_epic_issue_number
          ? `<a href="${escapeHtml(task.github_epic_issue_url || "#")}" target="_blank" rel="noopener" style="color: #79c0ff; text-decoration: none;">Épica #${task.github_epic_issue_number}</a>`
          : "";
        epicHeader.innerHTML = `
          <span>📁 ${escapeHtml(epicName)}</span>
          <span class="muted">${epicDone}/${epicTasks.length} ${epicLink}</span>
        `;
        container.appendChild(epicHeader);
      }
    }

    const card = document.createElement("div");
    card.className = "task-card" + (task.id === state.activeTaskId ? " active" : "");
    const modelName = task.selected_model || task.recommended_model || "qwen2.5-coder:3b";
    const isGem = modelName === "gemini";
    const filesLabel = (task.target_files || []).join(", ");

    const issueTag = task.github_issue_number
      ? `<a class="model-tag" href="${escapeHtml(task.github_issue_url || "#")}" target="_blank" rel="noopener" onclick="event.stopPropagation();" title="Abrir Issue #${task.github_issue_number} en GitHub">GH #${task.github_issue_number}</a>`
      : "";

    card.innerHTML = `
      <div class="task-card-top">
        <span class="task-order">#${task.order + 1}</span>
        <span class="badge badge-${task.status}">${statusLabel(task.status)}</span>
      </div>
      <div class="task-title">${escapeHtml(task.title)}</div>
      <div class="task-meta">
        <span class="model-tag ${isGem ? "model-tag-gemini" : ""}">${escapeHtml(modelName)}</span>
        ${issueTag}
        ${filesLabel ? `<span class="file-tag">📄 ${escapeHtml(filesLabel)}</span>` : ""}
      </div>
    `;
    card.onclick = () => {
      state.activeTaskId = task.id;
      renderTaskList(proj);
      renderTaskDetail();
    };
    container.appendChild(card);
  }
}

async function renderTaskDetail() {
  const task = getActiveTask();
  if (!task) {
    $("no-task-selected").classList.remove("hidden");
    $("task-studio").classList.add("hidden");
    return;
  }

  $("no-task-selected").classList.add("hidden");
  $("task-studio").classList.remove("hidden");

  $("detail-status-badge").textContent = statusLabel(task.status);
  $("detail-status-badge").className = `badge badge-${task.status}`;
  const blockBox = $("detail-block-reason-box");
  const blockTxt = $("detail-block-reason-text");
  const btnDep = $("btn-open-missing-dep");
  if (blockBox && blockTxt) {
    if (task.status === "blocked" && task.block_reason) {
      blockTxt.textContent = task.block_reason;
      blockBox.classList.remove("hidden");
      if (btnDep) {
        if (task.missing_dependency) {
          btnDep.classList.remove("hidden");
          btnDep.onclick = () => showMissingDependencyModal(task);
        } else {
          btnDep.classList.add("hidden");
        }
      }
    } else {
      blockTxt.textContent = "";
      blockBox.classList.add("hidden");
      if (btnDep) btnDep.classList.add("hidden");
    }
  }
  $("detail-title").value = task.title || "";
  $("detail-target-files").value = (task.target_files || []).join(", ");
  $("detail-context-files").value = (task.context_files || []).join(", ");
  $("detail-instructions").value = task.instructions || "";
  $("detail-criteria").value = task.acceptance_criteria || "";
  $("detail-num-ctx").value = String(task.num_ctx || 4096);

  const activeModel = task.selected_model || task.recommended_model;
  const sel = $("detail-model");
  if (activeModel && [...sel.options].some((o) => o.value === activeModel)) {
    sel.value = activeModel;
  }

  $("live-output").textContent = task.last_output || "(Aún no ejecutada)";
  $("run-stats").textContent = task.last_provider ? `Última ejecución: ${task.last_provider}` : "";

  renderProposals(task.last_proposals || []);
  await refreshTaskBudget();
}

async function refreshTaskBudget() {
  const proj = getActiveProject();
  const task = getActiveTask();
  if (!proj || !task) return;
  try {
    const b = await api(`/api/projects/${proj.id}/tasks/${task.id}/budget`);
    updateBudgetUI(b);
  } catch (err) {
    $("budget-label").textContent = "Error calculando tokens";
  }
}

function updateBudgetUI(b) {
  const modeLabel = b.compute_mode === "gpu_ram" ? "Híbrido GPU+RAM" : "Solo GPU";
  const levelText =
    b.level === "danger"
      ? `⚠ Muy justo para ${modeLabel} (considera dividir)`
      : b.level === "warn"
      ? "🟡 Uso moderado"
      : `🟢 Óptimo (${modeLabel})`;

  const hwTag = b.hardware_summary ? ` • ${b.hardware_summary}` : "";
  const autoNote =
    b.auto_adjusted_ctx && b.configured_num_ctx
      ? ` • ⚡ Auto-ajustado (${b.configured_num_ctx.toLocaleString()} → ${b.num_ctx.toLocaleString()}${hwTag})`
      : "";
  const savedNote =
    b.saved_tokens && b.saved_tokens > 0
      ? ` • 🗜️ -${b.saved_tokens.toLocaleString()} tok (Solo Firmas)`
      : "";
  $("budget-label").textContent = `~${b.total_input_tokens.toLocaleString()} / ${b.num_ctx.toLocaleString()} tokens (${b.usage_pct}%)${autoNote}${savedNote} • ${levelText}`;
  const fill = $("budget-fill");
  fill.style.width = `${b.usage_pct}%`;
  fill.className = "budget-fill " + (b.level !== "ok" ? b.level : "");

  // Reflejar el num_ctx efectivo en el selector visual si fue auto-ajustado
  const ctxSel = $("detail-num-ctx");
  if (ctxSel && b.num_ctx && [...ctxSel.options].some((o) => o.value === String(b.num_ctx))) {
    ctxSel.value = String(b.num_ctx);
  }

  const filesInfo = (b.files || [])
    .map((f) => {
      if (!f.exists) return `${f.path}: nuevo`;
      const tag = f.compressed ? ` [solo firmas, -${f.saved_tokens} tok]` : "";
      return `${f.path}: ~${f.tokens} tok${tag}`;
    })
    .join(" • ");
  $("budget-files-info").textContent = filesInfo || "Sin archivos de contexto inyectados.";
}

function renderProposals(proposals) {
  const sec = $("proposals-section");
  const list = $("proposals-list");
  list.innerHTML = "";

  if (!proposals || !proposals.length) {
    sec.classList.add("hidden");
    return;
  }

  sec.classList.remove("hidden");
  for (const prop of proposals) {
    const card = document.createElement("div");
    card.className = "diff-card";

    const diffHtml = formatDiff(prop.diff || prop.content);
    card.innerHTML = `
      <div class="diff-card-head">
        <label>
          <input type="checkbox" class="proposal-check" value="${escapeHtml(prop.path)}" checked />
          <span>${escapeHtml(prop.path)}</span>
        </label>
        <span class="badge ${prop.is_new ? "badge-done" : "badge-review"}">
          ${prop.is_new ? "Nuevo archivo" : "Modificado"}
        </span>
      </div>
      <pre class="diff-body">${diffHtml}</pre>
    `;
    list.appendChild(card);
  }
}

function formatDiff(diffText) {
  return diffText
    .split("\n")
    .map((line) => {
      const esc = escapeHtml(line);
      if (line.startsWith("+") && !line.startsWith("+++")) {
        return `<span class="diff-line-add">${esc}</span>`;
      }
      if (line.startsWith("-") && !line.startsWith("---")) {
        return `<span class="diff-line-del">${esc}</span>`;
      }
      if (line.startsWith("@@")) {
        return `<span class="diff-line-hunk">${esc}</span>`;
      }
      return `<span class="diff-line-ctx">${esc}</span>`;
    })
    .join("");
}

function statusLabel(s) {
  const map = {
    pending: "Pendiente",
    in_progress: "Ejecutando",
    review: "Revisar",
    done: "Hecha",
    blocked: "Bloqueada",
  };
  return map[s] || s;
}

function escapeHtml(str) {
  return String(str || "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function parseCsvList(val) {
  return val
    .split(",")
    .map((s) => s.trim())
    .filter(Boolean);
}

// --- Actions ---

async function saveCurrentProject(silent = false) {
  const proj = getActiveProject();
  if (!proj) return;
  const updated = await api(`/api/projects/${proj.id}`, {
    method: "PUT",
    body: JSON.stringify({
      name: $("proj-name").value,
      workspace_path: $("proj-workspace").value,
      specification: $("proj-spec").value,
      project_memory: $("proj-memory").value,
      gemini_model: $("proj-gemini-model").value,
      git_commit_mode: $("proj-git-mode").value,
      git_verifier_provider: $("proj-git-verifier") ? $("proj-git-verifier").value : "gemini",
      compute_mode: $("proj-compute-mode") ? $("proj-compute-mode").value : "gpu_only",
      graphical_mode: $("proj-graphical-mode") ? $("proj-graphical-mode").checked : false,
      verify_command: $("proj-verify-cmd").value,
      github_sprint: $("proj-github-sprint") ? $("proj-github-sprint").value : "Sprint 1",
    }),
  });
  const idx = state.projects.findIndex((p) => p.id === proj.id);
  if (idx >= 0) state.projects[idx] = updated;
  renderProjects();
  $("active-project-title").textContent = updated.name;
  refreshGitStatus();
  refreshOllamaRecommendations();
  if (!silent) showToast("Proyecto guardado.");
}

async function saveCurrentTask(silent = false) {
  const proj = getActiveProject();
  const task = getActiveTask();
  if (!proj || !task) return;
  const updated = await api(`/api/projects/${proj.id}/tasks/${task.id}`, {
    method: "PUT",
    body: JSON.stringify({
      title: $("detail-title").value,
      selected_model: $("detail-model").value,
      num_ctx: Number($("detail-num-ctx").value),
      target_files: parseCsvList($("detail-target-files").value),
      context_files: parseCsvList($("detail-context-files").value),
      instructions: $("detail-instructions").value,
      acceptance_criteria: $("detail-criteria").value,
    }),
  });
  const tIdx = proj.tasks.findIndex((t) => t.id === task.id);
  if (tIdx >= 0) proj.tasks[tIdx] = updated;
  renderTaskList(proj);
  await refreshTaskBudget();
  if (!silent) showToast("Tarea actualizada.");
}

async function planWithGemini() {
  const proj = getActiveProject();
  if (!proj) return;
  const btn = $("btn-plan-gemini");
  btn.disabled = true;
  btn.textContent = "⏳ Gemini está diseñando el plan...";
  try {
    await saveCurrentProject(true);
    const includeCode = $("proj-include-code")?.checked ?? true;
    const graphicalMode = $("proj-graphical-mode")?.checked ?? false;
    const updated = await api(`/api/projects/${proj.id}/plan`, {
      method: "POST",
      body: JSON.stringify({
        gemini_model: $("proj-gemini-model").value,
        replace_existing: true,
        include_existing_code: includeCode,
        graphical_mode: graphicalMode,
      }),
    });
    const idx = state.projects.findIndex((p) => p.id === proj.id);
    if (idx >= 0) state.projects[idx] = updated;
    state.activeTaskId = updated.tasks[0]?.id || null;
    renderProjects();
    renderActiveProject();
    const audit = updated.audit_stats;
    const fbNote =
      updated.fallback_events && updated.fallback_events.length
        ? ` • Respaldo: ${updated.used_gemini_model}`
        : "";
    if (audit && audit.files_included > 0) {
      showToast(
        `Plan listo (${updated.used_gemini_model || updated.gemini_model}): ${updated.tasks.length} tareas (auditó ${audit.files_included} archivos)${fbNote}.`
      );
    } else {
      showToast(`Plan generado (${updated.used_gemini_model || updated.gemini_model}): ${updated.tasks.length} micro-tareas${fbNote}.`);
    }
  } catch (err) {
    showToast(err.message, true);
  } finally {
    btn.disabled = false;
    btn.textContent = "✨ Planificar con Gemini";
  }
}

async function splitCurrentTask() {
  const proj = getActiveProject();
  const task = getActiveTask();
  if (!proj || !task) return;
  const btn = $("btn-split-task");
  btn.disabled = true;
  btn.textContent = "⏳ Dividiendo...";
  try {
    await saveCurrentTask(true);
    const updated = await api(`/api/projects/${proj.id}/tasks/${task.id}/split`, {
      method: "POST",
    });
    const idx = state.projects.findIndex((p) => p.id === proj.id);
    if (idx >= 0) state.projects[idx] = updated;
    state.activeTaskId = updated.tasks[task.order]?.id || updated.tasks[0]?.id || null;
    renderProjects();
    renderActiveProject();
    const fbNote =
      updated.fallback_events && updated.fallback_events.length
        ? ` (respaldo: ${updated.used_gemini_model})`
        : "";
    showToast(`Tarea dividida en sub-tareas más pequeñas para tu GPU${fbNote}.`);
  } catch (err) {
    showToast(err.message, true);
  } finally {
    btn.disabled = false;
    btn.textContent = "✂ Dividir tarea";
  }
}

async function runCurrentTask(provider) {
  if (state.isStreaming) return;
  const proj = getActiveProject();
  const task = getActiveTask();
  if (!proj || !task) return;

  await saveCurrentTask(true);

  state.isStreaming = true;
  $("btn-run-ollama").disabled = true;
  $("btn-run-gemini").disabled = true;
  $("btn-split-task").disabled = true;

  const outputEl = $("live-output");
  outputEl.textContent = "";
  $("run-stats").textContent = provider === "gemini" ? "Conectando con Gemini..." : "Cargando modelo en Ollama...";
  $("proposals-section").classList.add("hidden");

  try {
    const res = await fetch(`/api/projects/${proj.id}/tasks/${task.id}/run`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        provider,
        model: provider === "gemini" ? $("proj-gemini-model").value : $("detail-model").value,
        num_ctx: Number($("detail-num-ctx").value),
        extra_feedback: $("detail-feedback").value,
      }),
    });

    if (!res.ok) {
      throw new Error(`Error HTTP ${res.status}`);
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });

      const frames = buffer.split("\n\n");
      buffer = frames.pop() || "";

      for (const frame of frames) {
        const lines = frame.split("\n");
        let eventType = "message";
        let dataStr = "";
        for (const l of lines) {
          if (l.startsWith("event:")) eventType = l.slice(6).trim();
          if (l.startsWith("data:")) dataStr += l.slice(5).trim();
        }
        if (!dataStr) continue;
        const payload = JSON.parse(dataStr);

        if (eventType === "budget") {
          updateBudgetUI(payload);
        } else if (eventType === "meta") {
          $("run-stats").textContent = `Generando con ${payload.model}...`;
        } else if (eventType === "fallback") {
          $("run-stats").textContent = payload.reason || `Cambiando a ${payload.to_model}...`;
          showToast(payload.reason || `Cambiando automáticamente a ${payload.to_model}`);
        } else if (eventType === "delta") {
          outputEl.textContent += payload.text;
          outputEl.scrollTop = outputEl.scrollHeight;
        } else if (eventType === "stats") {
          const speed = payload.tokens_per_sec ? ` • ${payload.tokens_per_sec} tok/s` : "";
          $("run-stats").textContent = `Completado (${payload.output_tokens || 0} tokens${speed})`;
        } else if (eventType === "done") {
          task.last_output = outputEl.textContent;
          task.last_proposals = payload.proposals || [];
          task.status = payload.status || "review";
          if (payload.active_gemini_model) {
            proj.active_gemini_model = payload.active_gemini_model;
            proj.gemini_model = payload.active_gemini_model;
            renderActiveProject();
          }
          renderTaskList(proj);
          $("detail-status-badge").textContent = statusLabel(task.status);
          $("detail-status-badge").className = `badge badge-${task.status}`;
          renderProposals(task.last_proposals);
          if (task.last_proposals.length) {
            showToast(`Listo: ${task.last_proposals.length} archivo(s) detectado(s) para revisar.`);
          } else {
            showToast("Respuesta generada (no se detectaron bloques de archivo).");
          }
        } else if (eventType === "error") {
          throw new Error(payload.message || "Error durante la ejecución");
        }
      }
    }
  } catch (err) {
    showToast(err.message, true);
    $("run-stats").textContent = `Error: ${err.message}`;
  } finally {
    state.isStreaming = false;
    $("btn-run-ollama").disabled = false;
    $("btn-run-gemini").disabled = false;
    $("btn-split-task").disabled = false;
    // Sincronizar siempre el proyecto real desde disco para evitar estados desactualizados
    try {
      const fresh = await api(`/api/projects/${proj.id}`);
      const pIdx = state.projects.findIndex((p) => p.id === proj.id);
      if (pIdx >= 0) state.projects[pIdx] = fresh;
      renderProjects();
      renderActiveProject();
    } catch {}
    refreshStatus();
  }
}

async function applyDiffs() {
  const proj = getActiveProject();
  const task = getActiveTask();
  if (!proj || !task) return;

  const selectedPaths = [...document.querySelectorAll(".proposal-check:checked")].map((c) => c.value);
  if (!selectedPaths.length) {
    showToast("Selecciona al menos un archivo para aplicar.", true);
    return;
  }

  try {
    await saveCurrentProject(true);
    const res = await api(`/api/projects/${proj.id}/tasks/${task.id}/apply`, {
      method: "POST",
      body: JSON.stringify({ paths: selectedPaths, mark_done: true }),
    });
    const tIdx = proj.tasks.findIndex((t) => t.id === task.id);
    if (tIdx >= 0) proj.tasks[tIdx] = res.task;
    proj.project_memory = res.project_memory;
    renderProjects();
    renderActiveProject();

    if (res.git_auto_result) {
      const ar = res.git_auto_result;
      if (ar.committed) {
        const hash = ar.commit?.commit_hash || "";
        showToast(`✅ Aplicado y commiteado (${hash}): ${ar.ai.commit_message.split("\n")[0]}`);
        refreshGitStatus();
  refreshOllamaRecommendations();
      } else {
        showToast("⚠ Cambios aplicados, pero el commit automático se detuvo por verificación.", true);
        openGitCommitModalWithResult({
          git: { changed_files: selectedPaths },
          verify: ar.verify,
          ai: ar.ai,
        });
      }
    } else if (res.git_suggest_commit) {
      showToast(`Aplicado en disco: ${res.written.join(", ")}. Verificando para commit...`);
      openGitCommitModal(task.id);
    } else {
      showToast(`Aplicado en disco: ${res.written.join(", ")}`);
    }
  } catch (err) {
    showToast(err.message, true);
  }
}

// --- Git Verification & Commit ---

async function refreshGitStatus() {
  const proj = getActiveProject();
  const badge = $("git-branch-badge");
  const repoDisplay = $("git-repo-display");
  const repoPill = $("pill-repo");
  const ghStatusEl = $("gh-cli-status");
  const btnPub = $("btn-scrum-publish");
  const btnSync = $("btn-scrum-sync");
  if (!proj || !badge) return;
  try {
    const st = await api(`/api/projects/${proj.id}/git/status`);
    const repoName = st.repo_name || "Ninguno";
    const repoUrl = st.repo_url || "";

    if (st.is_repo && st.connected && repoName !== "Ninguno") {
      const changes = st.changed_count ? ` • ${st.changed_count} cambio(s)` : " • limpio";
      badge.textContent = `🌿 ${st.branch}${changes}`;
      if (repoDisplay) {
        repoDisplay.innerHTML = repoUrl
          ? `<a href="${escapeHtml(repoUrl)}" target="_blank" rel="noopener" style="color: #79c0ff; text-decoration: none;">${escapeHtml(repoName)} ↗</a>`
          : escapeHtml(repoName);
      }
      if (repoPill) {
        repoPill.innerHTML = repoUrl
          ? `<a href="${escapeHtml(repoUrl)}" target="_blank" rel="noopener" style="color: inherit; text-decoration: none;">Repo: ${escapeHtml(repoName)}</a>`
          : `Repo: ${escapeHtml(repoName)}`;
        repoPill.className = "pill pill-ok";
      }
      if (st.detected_verify_command && !$("proj-verify-cmd").value) {
        $("proj-verify-cmd").placeholder = `Auto: ${st.detected_verify_command}`;
      }
    } else if (st.is_repo) {
      badge.textContent = `🌿 ${st.branch} (solo local)`;
      if (repoDisplay) repoDisplay.textContent = "Ninguno";
      if (repoPill) {
        repoPill.textContent = "Repo: Ninguno";
        repoPill.className = "pill pill-muted";
      }
    } else {
      badge.textContent = "Sin Git";
      if (repoDisplay) repoDisplay.textContent = "Ninguno";
      if (repoPill) {
        repoPill.textContent = "Repo: Ninguno";
        repoPill.className = "pill pill-muted";
      }
    }

    const gh = st.gh_cli || {};
    const ghReady = Boolean(gh.installed && gh.authenticated);
    const canSync = Boolean(st.is_github && st.connected && ghReady);
    const canPublish = ghReady;
    if (ghStatusEl) {
      if (!gh.installed) {
        ghStatusEl.textContent = "⚠ gh CLI no instalado (sudo pacman -S github-cli && gh auth login)";
      } else if (!gh.authenticated) {
        ghStatusEl.textContent = "⚠ gh CLI sin sesión (ejecuta: gh auth login)";
      } else if (!st.is_github || !st.connected) {
        ghStatusEl.textContent = `🟢 gh CLI listo (@${gh.account}) — Publicar Scrum creará el repo automáticamente`;
      } else {
        ghStatusEl.textContent = `🟢 gh CLI listo (@${gh.account})`;
      }
    }
    if (btnPub) btnPub.disabled = !canPublish;
    if (btnSync) btnSync.disabled = !canSync;

    // Alerta de compilador / toolchain faltante para validación automática
    const tcAlert = $("toolchain-alert");
    const tc = st.toolchain || null;
    if (tcAlert && tc) {
      if (!tc.ready && tc.warning) {
        const cmdHtml = tc.install_hint
          ? `<div style="margin-top:4px;">Instala con: <code style="background:#0b0f14;padding:2px 6px;border-radius:4px;color:#fff;">${escapeHtml(tc.install_hint)}</code></div>`
          : "";
        tcAlert.innerHTML = `<strong>⚠ Verificación incompleta (${escapeHtml(tc.stack || "Proyecto")}):</strong> ${escapeHtml(tc.warning)}${cmdHtml}`;
        tcAlert.classList.remove("hidden");
      } else {
        tcAlert.classList.add("hidden");
      }
    }
  } catch {
    badge.textContent = "Git no disponible";
    if (repoDisplay) repoDisplay.textContent = "Ninguno";
    if (repoPill) {
      repoPill.textContent = "Repo: Ninguno";
      repoPill.className = "pill pill-muted";
    }
  }
}

async function publishScrumToGitHub() {
  const proj = getActiveProject();
  if (!proj) return;
  const btn = $("btn-scrum-publish");
  btn.disabled = true;
  btn.textContent = "⏳ Publicando...";
  try {
    await saveCurrentProject(true);
    const res = await api(`/api/projects/${proj.id}/scrum/publish`, { method: "POST" });
    const idx = state.projects.findIndex((p) => p.id === proj.id);
    if (idx >= 0) state.projects[idx] = res.project;
    renderActiveProject();
    const s = res.summary || {};
    const obs = (s.obsolete_closed || 0) + (s.obsolete_epics_closed || 0);
    const obsText = obs > 0 ? ` • ${obs} obsoleto(s) cerrados` : "";
    showToast(`Scrum publicado en ${s.repo}: ${s.created || 0} Issue(s) y ${s.epics_created || 0} Épica(s) creadas${obsText}.`);
  } catch (err) {
    showToast(err.message, true);
  } finally {
    btn.disabled = false;
    btn.textContent = "⬆ Publicar Scrum";
    refreshGitStatus();
  refreshOllamaRecommendations();
  }
}

async function syncScrumFromGitHub() {
  const proj = getActiveProject();
  if (!proj) return;
  const btn = $("btn-scrum-sync");
  btn.disabled = true;
  btn.textContent = "⏳ Sincronizando...";
  try {
    const res = await api(`/api/projects/${proj.id}/scrum/sync`, { method: "POST" });
    const idx = state.projects.findIndex((p) => p.id === proj.id);
    if (idx >= 0) state.projects[idx] = res.project;
    renderProjects();
    renderActiveProject();
    const s = res.summary || {};
    showToast(`Scrum sincronizado desde ${s.repo}: ${s.imported || 0} importadas, ${s.updated || 0} actualizadas.`);
  } catch (err) {
    showToast(err.message, true);
  } finally {
    btn.disabled = false;
    btn.textContent = "⬇ Sincronizar";
    refreshGitStatus();
  refreshOllamaRecommendations();
  }
}

function renderGitVerificationResult(data) {
  const banner = $("git-verdict-banner");
  const ai = data.ai || {};
  const verify = data.verify || {};

  const issuesHtml =
    ai.issues && ai.issues.length
      ? "<ul style='margin:6px 0 0 16px;padding:0;'>" +
        ai.issues.map((i) => `<li>${escapeHtml(i)}</li>`).join("") +
        "</ul>"
      : "";

  if (ai.ok) {
    banner.className = "verdict-banner verdict-ok";
    banner.innerHTML = `<strong>🟢 Verificación aprobada (${escapeHtml(ai.provider || "IA")}):</strong> ${escapeHtml(ai.summary || "Todo bien montado.")}${issuesHtml}`;
  } else {
    banner.className = "verdict-banner verdict-err";
    banner.innerHTML = `<strong>🔴 Atención (${escapeHtml(ai.provider || "IA")}):</strong> ${escapeHtml(ai.summary || "Se detectaron problemas.")}${issuesHtml}`;
  }

  const buildLabel = verify.ran
    ? `${verify.ok ? "🟢" : "🔴"} Build (${verify.command}) — exit ${verify.exit_code}`
    : "⚪ Sin comando de build configurado";
  $("git-build-summary").textContent = buildLabel;
  $("git-build-output").textContent = verify.output || "(Sin salida)";
  $("git-build-details").open = Boolean(verify.ran && !verify.ok);

  const files = (data.git && data.git.changed_files) || [];
  $("git-changed-files").textContent = files.length ? files.join("\n") : "(Sin cambios pendientes)";
  $("git-commit-message").value = ai.commit_message || "";
}

function openGitCommitModalWithResult(data) {
  $("git-modal-loading").classList.add("hidden");
  $("git-modal-content").classList.remove("hidden");
  const commitBtn = $("btn-git-confirm-commit");
  const hasChanges = !data.git || !data.git.clean;
  commitBtn.disabled = !hasChanges;
  commitBtn.textContent = hasChanges ? "✓ Confirmar Commit" : "✓ Árbol limpio (sin cambios)";
  renderGitVerificationResult(data);
  $("modal-git-commit").classList.remove("hidden");
}

async function openGitCommitModal(taskId = null) {
  const proj = getActiveProject();
  if (!proj) return;
  await saveCurrentProject(true);

  $("modal-git-commit").classList.remove("hidden");
  $("git-modal-loading").classList.remove("hidden");
  $("git-modal-content").classList.add("hidden");
  $("btn-git-confirm-commit").disabled = true;

  try {
    const data = await api(`/api/projects/${proj.id}/git/verify`, {
      method: "POST",
      body: JSON.stringify({
        task_id: taskId || state.activeTaskId || null,
        custom_command: $("proj-verify-cmd").value || null,
      }),
    });
    openGitCommitModalWithResult(data);
  } catch (err) {
    $("modal-git-commit").classList.add("hidden");
    showToast(err.message, true);
  }
}

async function confirmGitCommit() {
  const proj = getActiveProject();
  if (!proj) return;
  const msg = $("git-commit-message").value.trim();
  if (!msg) {
    showToast("Escribe un mensaje de commit.", true);
    return;
  }
  const btn = $("btn-git-confirm-commit");
  btn.disabled = true;
  try {
    const res = await api(`/api/projects/${proj.id}/git/commit`, {
      method: "POST",
      body: JSON.stringify({ message: msg }),
    });
    showToast(`✅ Commit creado (${res.commit_hash}): ${msg.split("\n")[0]}`);
    $("modal-git-commit").classList.add("hidden");
    refreshGitStatus();
  refreshOllamaRecommendations();
  } catch (err) {
    showToast(err.message, true);
  } finally {
    btn.disabled = false;
  }
}

async function pushToGitHub() {
  const proj = getActiveProject();
  if (!proj) return;
  showToast("⬆ Subiendo commits a GitHub (git push)...");
  try {
    const res = await api(`/api/projects/${proj.id}/git/push`, { method: "POST" });
    showToast(`✅ Push exitoso en rama ${res.branch}.`);
  } catch (err) {
    showToast(err.message, true);
  }
}

// --- Settings Modal ---

async function openSettingsModal() {
  const s = await api("/api/settings");
  $("set-gemini-key").value = "";
  $("set-gemini-preview").textContent = s.gemini_api_key_set
    ? `Clave actual configurada: ${s.gemini_api_key_preview}`
    : "Aún no hay clave configurada.";
  $("set-gemini-model").value = s.gemini_default_model || "gemini-4-hydrogen";
  $("set-ollama-url").value = s.ollama_base_url || "http://127.0.0.1:11434";
  $("modal-settings").classList.remove("hidden");
}

async function saveSettingsModal() {
  try {
    await api("/api/settings", {
      method: "PUT",
      body: JSON.stringify({
        gemini_api_key: $("set-gemini-key").value || null,
        gemini_default_model: $("set-gemini-model").value,
        ollama_base_url: $("set-ollama-url").value,
      }),
    });
    $("modal-settings").classList.add("hidden");
    showToast("Configuración guardada.");
    await refreshStatus();
  } catch (err) {
    showToast(err.message, true);
  }
}

// --- Event Listeners ---

function bindEvents() {
  $("btn-open-settings").onclick = openSettingsModal;
  if ($("btn-open-ollama-models")) $("btn-open-ollama-models").onclick = openOllamaModelsModal;
  if ($("btn-close-ollama-models")) {
    $("btn-close-ollama-models").onclick = () => $("modal-ollama-models").classList.add("hidden");
  }
  if ($("btn-view-suggested-models")) $("btn-view-suggested-models").onclick = openOllamaModelsModal;
  if ($("btn-install-suggested-quick")) {
    $("btn-install-suggested-quick").onclick = async () => {
      await openOllamaModelsModal();
      if (state.ollamaRecs && state.ollamaRecs.missing && state.ollamaRecs.missing.length) {
        pullOllamaModels(state.ollamaRecs.missing.map((m) => m.name));
      }
    };
  }
  if ($("btn-install-all-missing")) {
    $("btn-install-all-missing").onclick = () => {
      if (state.ollamaRecs && state.ollamaRecs.missing && state.ollamaRecs.missing.length) {
        pullOllamaModels(state.ollamaRecs.missing.map((m) => m.name));
      }
    };
  }
  $("pill-gemini").onclick = openSettingsModal;
  $("btn-close-settings").onclick = () => $("modal-settings").classList.add("hidden");
  $("btn-save-settings").onclick = saveSettingsModal;

  const openNewProj = () => {
    $("new-proj-name").value = "";
    $("new-proj-workspace").value = "/home/diegog/Documentos/AProyectos/";
    $("new-proj-spec").value = "";
    $("modal-new-project").classList.remove("hidden");
  };
  $("btn-new-project").onclick = openNewProj;
  $("btn-empty-new").onclick = openNewProj;
  $("btn-close-new-project").onclick = () => $("modal-new-project").classList.add("hidden");

  $("btn-create-project-confirm").onclick = async () => {
    try {
      const created = await api("/api/projects", {
        method: "POST",
        body: JSON.stringify({
          name: $("new-proj-name").value,
          workspace_path: $("new-proj-workspace").value,
          specification: $("new-proj-spec").value,
          gemini_model: $("proj-gemini-model").value || "gemini-4-hydrogen",
        }),
      });
      state.projects.unshift(created);
      state.activeProjectId = created.id;
      state.activeTaskId = null;
      $("modal-new-project").classList.add("hidden");
      renderProjects();
      renderActiveProject();
      showToast("Proyecto creado.");
    } catch (err) {
      showToast(err.message, true);
    }
  };

  $("btn-save-project").onclick = () => saveCurrentProject(false);
  $("btn-plan-gemini").onclick = planWithGemini;

  $("btn-delete-project").onclick = async () => {
    const proj = getActiveProject();
    if (!proj || !confirm(`¿Eliminar el proyecto "${proj.name}" del gestor? (No borra tus archivos en disco)`)) return;
    await api(`/api/projects/${proj.id}`, { method: "DELETE" });
    state.projects = state.projects.filter((p) => p.id !== proj.id);
    state.activeProjectId = state.projects[0]?.id || null;
    state.activeTaskId = null;
    renderProjects();
    renderActiveProject();
    showToast("Proyecto eliminado del gestor.");
  };

  $("btn-add-task").onclick = async () => {
    const proj = getActiveProject();
    if (!proj) return;
    const created = await api(`/api/projects/${proj.id}/tasks`, {
      method: "POST",
      body: JSON.stringify({
        title: "Nueva micro-tarea",
        instructions: "Describe qué debe implementar el modelo local...",
        recommended_model: "qwen2.5-coder:3b",
        num_ctx: 4096,
      }),
    });
    proj.tasks.push(created);
    state.activeTaskId = created.id;
    renderProjects();
    renderActiveProject();
  };

  $("btn-save-task").onclick = () => saveCurrentTask(false);
  $("btn-delete-task").onclick = async () => {
    const proj = getActiveProject();
    const task = getActiveTask();
    if (!proj || !task) return;
    if (!confirm(`¿Seguro que deseas eliminar la tarea #${task.order + 1} "${task.title}"? Esta acción no se puede deshacer.`)) {
      return;
    }
    await api(`/api/projects/${proj.id}/tasks/${task.id}`, { method: "DELETE" });
    proj.tasks = proj.tasks.filter((t) => t.id !== task.id);
    state.activeTaskId = proj.tasks[0]?.id || null;
    renderProjects();
    renderActiveProject();
    showToast("Tarea eliminada.");
  };

  $("btn-run-ollama").onclick = () => runCurrentTask("ollama");
  $("btn-run-gemini").onclick = () => runCurrentTask("gemini");
  $("btn-split-task").onclick = splitCurrentTask;
  $("btn-apply-diffs").onclick = applyDiffs;
  if ($("btn-autopilot-start")) $("btn-autopilot-start").onclick = startAutopilot;
  if ($("btn-autopilot-stop")) $("btn-autopilot-stop").onclick = stopAutopilot;

  if ($("btn-reset-session")) {
    $("btn-reset-session").onclick = async () => {
      const proj = getActiveProject();
      if (!proj) return;
      const updated = await api(`/api/projects/${proj.id}/session/reset`, { method: "POST" });
      const idx = state.projects.findIndex((p) => p.id === proj.id);
      if (idx >= 0) state.projects[idx] = updated;
      renderActiveProject();
      showToast("Sesión de Gemini reiniciada. Puedes elegir otro modelo si lo deseas.");
    };
  }

  // Git & Verification controls
  $("btn-git-verify-sidebar").onclick = () => openGitCommitModal();
  $("btn-git-verify-task").onclick = () => openGitCommitModal(state.activeTaskId);
  if ($("btn-scrum-publish")) $("btn-scrum-publish").onclick = publishScrumToGitHub;
  if ($("btn-scrum-sync")) $("btn-scrum-sync").onclick = syncScrumFromGitHub;
  $("btn-git-push-sidebar").onclick = pushToGitHub;
  $("btn-git-push-modal").onclick = pushToGitHub;
  $("btn-close-git-modal").onclick = () => $("modal-git-commit").classList.add("hidden");
  $("btn-git-reverify").onclick = () => openGitCommitModal(state.activeTaskId);
  $("btn-git-confirm-commit").onclick = confirmGitCommit;
  $("proj-git-mode").onchange = () => saveCurrentProject(true);
  if ($("proj-git-verifier")) {
    $("proj-git-verifier").onchange = () => saveCurrentProject(true);
  }
  if ($("proj-graphical-mode")) {
    $("proj-graphical-mode").onchange = () => saveCurrentProject(true);
  }
  if ($("proj-compute-mode")) {
    $("proj-compute-mode").onchange = async () => {
      const proj = getActiveProject();
      if (!proj) return;
      const mode = $("proj-compute-mode").value;
      try {
        const res = await api(`/api/projects/${proj.id}/compute-mode`, {
          method: "POST",
          body: JSON.stringify({ compute_mode: mode, reassign_tasks: true }),
        });
        const idx = state.projects.findIndex((p) => p.id === proj.id);
        if (idx >= 0) state.projects[idx] = res.project;
        renderActiveProject();
        if (res.recommendations) {
          state.ollamaRecs = res.recommendations;
          renderOllamaSuggestBanner(res.recommendations);
        }
        const label = mode === "gpu_only" ? "Solo GPU" : "Híbrido GPU + RAM";
        const extra =
          res.recommendations && res.recommendations.missing_count > 0
            ? ` • ${res.recommendations.missing_count} modelo(s) nuevo(s) sugerido(s) para instalar.`
            : "";
        showToast(`Modo '${label}' activado: ${res.summary.reassigned} tarea(s) reasignadas${extra}`);
      } catch (err) {
        showToast(err.message, true);
      }
    };
  }

  $("detail-num-ctx").onchange = () => saveCurrentTask(true);

  for (const chip of document.querySelectorAll(".chip[data-filter]")) {
    chip.onclick = () => {
      document.querySelectorAll(".chip[data-filter]").forEach((c) => c.classList.remove("active"));
      chip.classList.add("active");
      state.filter = chip.dataset.filter;
      const proj = getActiveProject();
      if (proj) renderTaskList(proj);
    };
  }

  // Consola inferior de procesos
  if ($("btn-toggle-dock")) {
    $("btn-toggle-dock").onclick = () => {
      const dock = $("activity-dock");
      const collapsed = dock.classList.toggle("collapsed");
      $("btn-toggle-dock").textContent = collapsed ? "▲ Expandir" : "▼ Ocultar";
    };
  }
  if ($("btn-clear-logs")) {
    $("btn-clear-logs").onclick = async () => {
      await api("/api/logs/clear", { method: "POST" });
      state.logEntries = [];
      renderActivityLogs();
    };
  }
  for (const chip of document.querySelectorAll(".chip[data-log-source]")) {
    chip.onclick = () => {
      document.querySelectorAll(".chip[data-log-source]").forEach((c) => c.classList.remove("active"));
      chip.classList.add("active");
      state.logSourceFilter = chip.dataset.logSource;
      renderActivityLogs();
    };
  }
}

// --- Ollama Model Recommendations & 1-Click Installer ---

async function refreshOllamaRecommendations() {
  const proj = getActiveProject();
  const mode = proj ? proj.compute_mode || "gpu_only" : "gpu_only";
  try {
    const data = await api(`/api/ollama/recommendations?compute_mode=${encodeURIComponent(mode)}`);
    state.ollamaRecs = data;
    renderOllamaSuggestBanner(data);
    return data;
  } catch {
    return null;
  }
}

function renderOllamaSuggestBanner(recs) {
  const box = $("ollama-suggest-box");
  const text = $("ollama-suggest-text");
  if (!box || !text || !recs) return;

  if (recs.missing_count > 0) {
    const modeName = recs.compute_mode === "gpu_ram" ? "Híbrido GPU + RAM" : "Solo GPU";
    const names = recs.missing.map((m) => `<strong>${escapeHtml(m.name)}</strong> (${escapeHtml(m.size_label)})`).join(", ");
    text.innerHTML = `💡 <strong>${recs.missing_count} modelo(s) sugerido(s)</strong> para <em>${modeName}</em>: ${names}`;
    box.classList.remove("hidden");
  } else {
    box.classList.add("hidden");
  }
}

async function openOllamaModelsModal() {
  $("modal-ollama-models").classList.remove("hidden");
  const recs = await refreshOllamaRecommendations();
  if (!recs) {
    $("ollama-hw-summary").textContent = "No se pudo consultar Ollama.";
    return;
  }
  renderOllamaModelsModal(recs);
}

function renderOllamaModelsModal(recs) {
  const modeName = recs.compute_mode === "gpu_ram" ? "Híbrido GPU + RAM" : "Solo GPU (100% VRAM)";
  $("ollama-hw-summary").textContent =
    `${recs.gpu_name || "GPU"} (${recs.gpu_vram_mb} MB VRAM) • ${recs.ram_gb} GB RAM • Modo activo: ${modeName}`;

  const list = $("ollama-models-list");
  list.innerHTML = "";

  for (const m of recs.recommendations || []) {
    const row = document.createElement("div");
    row.style.cssText =
      "display:flex;align-items:center;justify-content:space-between;gap:10px;padding:10px 12px;border:1px solid var(--border);border-radius:8px;background:var(--panel-alt);";
    row.innerHTML = `
      <div style="min-width:0;">
        <div style="font-family:var(--mono);font-size:13px;font-weight:600;">${escapeHtml(m.name)} <span class="muted">(${escapeHtml(m.size_label)})</span></div>
        <div class="muted">${escapeHtml(m.role)} • ${escapeHtml(m.tier_label)}</div>
      </div>
      <div>
        ${
          m.installed
            ? `<span class="badge badge-done">Instalado</span>`
            : `<button class="btn btn-primary btn-xs btn-pull-one" data-model="${escapeHtml(m.name)}" ${state.isPullingModels ? "disabled" : ""}>⬇ Instalar</button>`
        }
      </div>
    `;
    list.appendChild(row);
  }

  for (const btn of list.querySelectorAll(".btn-pull-one")) {
    btn.onclick = () => pullOllamaModels([btn.dataset.model]);
  }

  const btnAll = $("btn-install-all-missing");
  if (recs.missing_count > 0) {
    btnAll.textContent = `⬇ Instalar todos los sugeridos (${recs.missing_count})`;
    btnAll.disabled = state.isPullingModels;
    btnAll.classList.remove("hidden");
  } else {
    btnAll.classList.add("hidden");
  }
}

async function pullOllamaModels(modelNames) {
  if (state.isPullingModels || !modelNames || !modelNames.length) return;
  state.isPullingModels = true;

  const progBox = $("ollama-pull-progress-box");
  const titleEl = $("ollama-pull-title");
  const pctEl = $("ollama-pull-pct");
  const fillEl = $("ollama-pull-fill");
  const statusEl = $("ollama-pull-status");

  progBox.classList.remove("hidden");
  $("btn-install-all-missing").disabled = true;
  document.querySelectorAll(".btn-pull-one").forEach((b) => (b.disabled = true));

  const proj = getActiveProject();
  try {
    const res = await fetch("/api/ollama/pull", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        models: modelNames,
        project_id: proj ? proj.id : null,
      }),
    });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });

      const frames = buffer.split("\n\n");
      buffer = frames.pop() || "";

      for (const frame of frames) {
        let evType = "message";
        let dataStr = "";
        for (const l of frame.split("\n")) {
          if (l.startsWith("event:")) evType = l.slice(6).trim();
          if (l.startsWith("data:")) dataStr += l.slice(5).trim();
        }
        if (!dataStr) continue;
        const payload = JSON.parse(dataStr);

        if (evType === "model_start") {
          titleEl.textContent = `Descargando ${payload.model} (${payload.index}/${payload.total_models})...`;
          pctEl.textContent = "0%";
          fillEl.style.width = "0%";
          statusEl.textContent = "Iniciando descarga en Ollama...";
        } else if (evType === "progress") {
          const pct = payload.pct != null ? payload.pct : null;
          if (pct != null) {
            pctEl.textContent = `${pct}%`;
            fillEl.style.width = `${Math.min(100, pct)}%`;
          }
          const sizeInfo =
            payload.total > 0
              ? ` (${(payload.completed / 1e9).toFixed(2)} / ${(payload.total / 1e9).toFixed(2)} GB)`
              : "";
          statusEl.textContent = `${payload.status || "descargando"}${sizeInfo}`;
        } else if (evType === "model_done") {
          pctEl.textContent = "100%";
          fillEl.style.width = "100%";
          statusEl.textContent = `✅ ${payload.model} instalado.`;
        } else if (evType === "all_done") {
          const re = payload.reassigned ? ` (${payload.reassigned} tarea(s) reasignadas)` : "";
          showToast(`✅ Instalado(s): ${(payload.installed || []).join(", ")}${re}`);
        } else if (evType === "error") {
          throw new Error(payload.message || "Error descargando modelo");
        }
      }
    }
  } catch (err) {
    showToast(err.message, true);
    statusEl.textContent = `Error: ${err.message}`;
  } finally {
    state.isPullingModels = false;
    await refreshStatus();
    if (proj) {
      try {
        const fresh = await api(`/api/projects/${proj.id}`);
        const idx = state.projects.findIndex((p) => p.id === proj.id);
        if (idx >= 0) state.projects[idx] = fresh;
        renderActiveProject();
      } catch {}
    }
    const recs = await refreshOllamaRecommendations();
    if (recs) renderOllamaModelsModal(recs);
  }
}

// --- Sequential Autopilot ---

async function refreshAutopilotStatus() {
  const proj = getActiveProject();
  if (!proj) return;
  try {
    const ap = await api(`/api/projects/${proj.id}/autopilot/status`);
    updateAutopilotUI(ap);
    if (ap.running && !state.autopilotTimer) {
      startAutopilotPolling(proj.id);
    }
  } catch {}
}

function updateAutopilotUI(ap) {
  const btnStart = $("btn-autopilot-start");
  const btnStop = $("btn-autopilot-stop");
  const line = $("autopilot-status-line");
  if (!btnStart || !btnStop || !line) return;

  const isRunning = Boolean(ap.running);
  for (const id of ["btn-run-ollama", "btn-run-gemini", "btn-split-task", "btn-plan-gemini"]) {
    const el = $(id);
    if (el) el.disabled = isRunning || state.isStreaming;
  }

  if (isRunning) {
    btnStart.disabled = true;
    btnStart.textContent = `⏳ Ejecutando (${ap.completed_in_run}/${ap.total_to_run})...`;
    btnStop.classList.remove("hidden");
    line.classList.remove("hidden");
    line.textContent = ap.last_message || "Ejecutando tareas en secuencia...";
  } else {
    btnStart.disabled = false;
    btnStart.textContent = "▶ Ejecutar Todo en Secuencia";
    btnStop.classList.add("hidden");
    if (ap.last_message) {
      line.classList.remove("hidden");
      line.textContent = ap.last_message;
    } else {
      line.classList.add("hidden");
    }
  }
}

function startAutopilotPolling(projectId) {
  if (state.autopilotTimer) clearInterval(state.autopilotTimer);
  state.autopilotTimer = setInterval(async () => {
    try {
      const [ap, fresh] = await Promise.all([
        api(`/api/projects/${projectId}/autopilot/status`),
        api(`/api/projects/${projectId}`),
      ]);
      const pIdx = state.projects.findIndex((p) => p.id === projectId);
      if (pIdx >= 0) state.projects[pIdx] = fresh;
      if (state.activeProjectId === projectId) {
        renderProjects();
        renderTaskList(fresh);
        const total = fresh.tasks.length;
        const done = fresh.tasks.filter((t) => t.status === "done").length;
        const pct = total ? Math.round((done / total) * 100) : 0;
        $("progress-fill").style.width = `${pct}%`;
        $("progress-text").textContent = `${done} / ${total} completadas (${pct}%)`;
        $("proj-memory").value = fresh.project_memory || "";
        if (ap.current_task_id && state.activeTaskId !== ap.current_task_id) {
          state.activeTaskId = ap.current_task_id;
          renderTaskDetail();
        } else if (ap.current_task_id && state.activeTaskId === ap.current_task_id) {
          const curTask = fresh.tasks.find((t) => t.id === ap.current_task_id);
          if (curTask) {
            $("detail-status-badge").textContent = statusLabel(curTask.status);
            $("detail-status-badge").className = `badge badge-${curTask.status}`;
            const liveText = ap.live_output || curTask.last_output || "";
            if (liveText) {
              const outEl = $("live-output");
              outEl.textContent = liveText;
              outEl.scrollTop = outEl.scrollHeight;
            }
          }
        }
        updateAutopilotUI(ap);
      }
      if (!ap.running) {
        clearInterval(state.autopilotTimer);
        state.autopilotTimer = null;
        if (state.activeProjectId === projectId) {
          renderActiveProject();
        }
        const depBlocked = (fresh.tasks || []).find((t) => t.status === "blocked" && t.missing_dependency);
        if (depBlocked) {
          state.activeTaskId = depBlocked.id;
          renderTaskDetail();
          showMissingDependencyModal(depBlocked);
        }
        showToast(ap.last_message || "Ejecución secuencial finalizada.");
      }
    } catch {}
  }, 2500);
}

async function startAutopilot() {
  const proj = getActiveProject();
  if (!proj) return;
  const btnStart = $("btn-autopilot-start");
  if (btnStart) {
    btnStart.disabled = true;
    btnStart.textContent = "⏳ Iniciando secuencia...";
  }
  try {
    await saveCurrentProject(true);
    const ap = await api(`/api/projects/${proj.id}/autopilot/start`, {
      method: "POST",
      body: JSON.stringify({ escalate_on_fail: true, stop_on_error: true }),
    });
    updateAutopilotUI(ap);
    startAutopilotPolling(proj.id);
    showToast("Ejecución secuencial iniciada. Sigue el progreso en la consola inferior.");
  } catch (err) {
    if (btnStart) {
      btnStart.disabled = false;
      btnStart.textContent = "▶ Ejecutar Todo en Secuencia";
    }
    showToast(err.message, true);
  }
}

async function stopAutopilot() {
  const proj = getActiveProject();
  if (!proj) return;
  try {
    const ap = await api(`/api/projects/${proj.id}/autopilot/stop`, { method: "POST" });
    updateAutopilotUI(ap);
    showToast("Deteniendo al terminar el paso actual...");
  } catch (err) {
    showToast(err.message, true);
  }
}

// --- Live Activity Process Console (SSE) ---

function renderActivityLogs() {
  const body = $("activity-log-body");
  if (!body) return;
  body.innerHTML = "";
  const filtered = state.logEntries.filter(
    (e) => state.logSourceFilter === "all" || e.source === state.logSourceFilter
  );
  // Más recientes arriba
  for (let i = filtered.length - 1; i >= 0; i--) {
    appendLogRow(filtered[i], false, true);
  }
  body.scrollTop = 0;
}

function appendLogRow(entry, shouldScroll = true, appendAtBottom = false) {
  const body = $("activity-log-body");
  if (!body) return;
  if (state.logSourceFilter !== "all" && entry.source !== state.logSourceFilter) {
    return;
  }
  const row = document.createElement("div");
  row.className = "log-row";
  row.innerHTML = `
    <span class="log-ts">[${escapeHtml(entry.ts)}]</span>
    <span class="log-src log-src-${escapeHtml(entry.source)}">${escapeHtml(entry.source)}</span>
    <span class="log-msg-${escapeHtml(entry.level)}">${escapeHtml(entry.message)}</span>
  `;
  if (appendAtBottom) {
    body.appendChild(row);
  } else {
    body.prepend(row);
    if (shouldScroll) {
      body.scrollTop = 0;
    }
  }
}

function showMissingDependencyModal(task) {
  if (!task || !task.missing_dependency) return;
  const dep = task.missing_dependency;
  const summary = $("missing-dep-summary");
  const cmdEl = $("missing-dep-cmd");
  const errEl = $("missing-dep-error");
  const btnCopy = $("btn-copy-dep-cmd");
  if (summary) {
    summary.innerHTML =
      `La <strong>Tarea #${task.order + 1} (${escapeHtml(task.title)})</strong> se detuvo porque falta la dependencia ` +
      `<code>${escapeHtml(dep.package || "desconocida")}</code> (${escapeHtml(dep.ecosystem || "Externo")}).<br/>` +
      `<span class="muted">${escapeHtml(dep.hint || "")}</span>`;
  }
  if (cmdEl) cmdEl.textContent = dep.install_command || "";
  if (errEl) errEl.textContent = dep.error || task.block_reason || "";
  if (btnCopy) {
    btnCopy.onclick = async () => {
      try {
        await navigator.clipboard.writeText(dep.install_command || "");
        showToast("Comando copiado al portapapeles.");
      } catch {
        showToast("Selecciona y copia el comando manualmente.");
      }
    };
  }
  const btnInstall = $("btn-install-dep-now");
  if (btnInstall) {
    const cmdText = (dep.install_command || "").trim();
    const isSudo = cmdText.includes("sudo ");
    btnInstall.classList.toggle("hidden", !cmdText || isSudo);
    btnInstall.disabled = false;
    btnInstall.textContent = "⚡ Instalar y continuar secuencia";
    btnInstall.onclick = async () => {
      const proj = getActiveProject();
      if (!proj) return;
      btnInstall.disabled = true;
      btnInstall.textContent = "⏳ Instalando dependencia...";
      try {
        const res = await api(`/api/projects/${proj.id}/install-dependency`, {
          method: "POST",
          body: JSON.stringify({ task_id: task.id, command: cmdText }),
        });
        if (!res.ok) {
          if (errEl) errEl.textContent = res.output || "Error instalando dependencia.";
          showToast("No se pudo instalar automáticamente. Revisa el error en el modal.", true);
          btnInstall.disabled = false;
          btnInstall.textContent = "⚡ Reintentar instalación";
          return;
        }
        const idx = state.projects.findIndex((p) => p.id === proj.id);
        if (idx >= 0 && res.project) state.projects[idx] = res.project;
        closeModal("modal-missing-dep");
        renderActiveProject();
        showToast("Dependencia instalada y tarea desbloqueada. Reanudando secuencia...");
        await startAutopilot();
      } catch (err) {
        showToast(err.message || "Error instalando dependencia.", true);
        btnInstall.disabled = false;
        btnInstall.textContent = "⚡ Instalar y continuar secuencia";
      }
    };
  }
  openModal("modal-missing-dep");
}

let _activityEs = null;
let _activityReconnectTimer = null;
let _activityWatchdogTimer = null;
let _activityReconnectDelay = 1500;
let _lastLogId = 0;
let _lastLogBeatAt = 0;

function _ingestLogEntry(entry) {
  if (!entry || !entry.id) return;
  _lastLogBeatAt = Date.now();
  if (entry.id > _lastLogId) _lastLogId = entry.id;
  if (state.logEntries.some((e) => e.id === entry.id)) return;
  state.logEntries.push(entry);
  if (state.logEntries.length > 600) state.logEntries.shift();
  appendLogRow(entry, true);
  const latest = $("activity-latest");
  if (latest) {
    latest.textContent = `[${entry.source.toUpperCase()}] ${entry.message}`;
  }
}

async function syncMissedActivityLogs() {
  try {
    const res = await api(`/api/logs?limit=250&after_id=${_lastLogId}`);
    for (const entry of res.entries || []) {
      _ingestLogEntry(entry);
    }
  } catch {}
}

function _scheduleActivityReconnect() {
  const dot = $("activity-dot");
  if (dot) dot.classList.add("offline");
  if (_activityEs) {
    try { _activityEs.close(); } catch {}
    _activityEs = null;
  }
  if (!_activityReconnectTimer) {
    const delay = _activityReconnectDelay;
    _activityReconnectDelay = Math.min(_activityReconnectDelay * 2, 8000);
    _activityReconnectTimer = setTimeout(async () => {
      _activityReconnectTimer = null;
      await syncMissedActivityLogs();
      connectActivityLogStream();
    }, delay);
  }
}

function connectActivityLogStream() {
  const dot = $("activity-dot");
  if (_activityReconnectTimer) {
    clearTimeout(_activityReconnectTimer);
    _activityReconnectTimer = null;
  }
  if (_activityEs) {
    try { _activityEs.close(); } catch {}
    _activityEs = null;
  }

  _lastLogBeatAt = Date.now();
  const es = new EventSource(`/api/logs/stream?after_id=${_lastLogId}`);
  _activityEs = es;

  es.onopen = () => {
    _activityReconnectDelay = 1500;
    _lastLogBeatAt = Date.now();
    if (dot) dot.classList.remove("offline");
  };

  es.addEventListener("ping", () => {
    _lastLogBeatAt = Date.now();
    if (dot) dot.classList.remove("offline");
  });

  es.addEventListener("log", (ev) => {
    try {
      _ingestLogEntry(JSON.parse(ev.data));
    } catch {}
  });

  es.onerror = () => {
    _scheduleActivityReconnect();
  };

  if (!_activityWatchdogTimer) {
    _activityWatchdogTimer = setInterval(async () => {
      const staleMs = Date.now() - _lastLogBeatAt;
      if (!_activityEs || _activityEs.readyState === EventSource.CLOSED || staleMs > 32000) {
        _scheduleActivityReconnect();
      }
    }, 10000);
    document.addEventListener("visibilitychange", async () => {
      if (document.visibilityState === "visible") {
        await syncMissedActivityLogs();
        if (!_activityEs || _activityEs.readyState !== EventSource.OPEN) {
          connectActivityLogStream();
        }
      }
    });
  }
}

// --- Boot ---
(async function init() {
  bindEvents();
  connectActivityLogStream();
  await refreshStatus();
  await loadProjects();
  setInterval(refreshStatus, 8000);
})();
