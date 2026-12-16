(() => {
  "use strict";

  const ACCENTS = ["peach", "butter", "mint", "lilac", "sky"];
  const ELEMENT_IDS = [
    "versionChip",
    "queuePill",
    "queuePillText",
    "statRunning",
    "statQueued",
    "statDone",
    "statFailed",
    "tabSingle",
    "tabBatch",
    "jobForm",
    "inputPath",
    "inputFile",
    "pickedFileHint",
    "outputPath",
    "suggestions",
    "inputLanguage",
    "outputLanguage",
    "languageNote",
    "batchFiles",
    "addBatchRowBtn",
    "batchCount",
    "batchRows",
    "globalOutputEnabled",
    "globalOutputName",
    "globalInputLangEnabled",
    "globalInputLanguage",
    "globalOutputLangEnabled",
    "globalOutputLanguage",
    "model",
    "modelList",
    "device",
    "computeType",
    "beamSize",
    "vad",
    "vadFields",
    "vadThreshold",
    "vadThresholdOut",
    "vadMinSilence",
    "vadSpeechPad",
    "formError",
    "batchResults",
    "submitBtn",
    "submitLabel",
    "workerTag",
    "clearHistoryBtn",
    "activeJobs",
    "emptyState",
    "historySection",
    "historyJobs",
    "cwdLabel",
    "toastStack",
    "previewDialog",
    "previewTitle",
    "previewMeta",
    "previewText",
    "previewSrt",
    "previewTranscript",
    "previewClose",
  ];

  const els = {};
  const state = {
    config: null,
    languageNames: new Map(),
    snapshot: null,
    signature: "",
    mode: "single",
    submitting: false,
    connected: true,
    connectionKnown: false,
    eventSource: null,
    previewRequestId: 0,
    selectedFile: null,
    batchRowSeq: 0,
    rowFiles: new Map(),
  };

  const ICONS = {
    pause:
      '<svg viewBox="0 0 16 16" fill="none" aria-hidden="true"><path d="M5.5 3.2v9.6M10.5 3.2v9.6" stroke="currentColor" stroke-width="2.2" stroke-linecap="round"/></svg>',
    play: '<svg viewBox="0 0 16 16" fill="currentColor" aria-hidden="true"><path d="M5 3.1 12.4 8 5 12.9V3.1Z"/></svg>',
    stop: '<svg viewBox="0 0 16 16" fill="currentColor" aria-hidden="true"><rect x="4" y="4" width="8" height="8" rx="2"/></svg>',
    trash:
      '<svg viewBox="0 0 16 16" fill="none" aria-hidden="true"><path d="M3 4.6h10M6.4 4.6V3h3.2v1.6M4.5 4.6l.6 8.1h5.8l.6-8.1" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></svg>',
    retry:
      '<svg viewBox="0 0 16 16" fill="none" aria-hidden="true"><path d="M12.6 8a4.6 4.6 0 1 1-1.4-3.3M12.6 3.1v2.8h-2.8" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/></svg>',
    preview:
      '<svg viewBox="0 0 16 16" fill="none" aria-hidden="true"><path d="M1.6 8S4 4.1 8 4.1 14.4 8 14.4 8 12 11.9 8 11.9 1.6 8 1.6 8Z" stroke="currentColor" stroke-width="1.6" stroke-linejoin="round"/><circle cx="8" cy="8" r="1.7" fill="currentColor"/></svg>',
    download:
      '<svg viewBox="0 0 16 16" fill="none" aria-hidden="true"><path d="M8 2.4v7.7M5 7.5 8 10.5l3-3M3 13.2h10" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"/></svg>',
  };

  // ------------------------------------------------------------- utilities
  function escapeHtml(value) {
    return String(value ?? "").replace(/[&<>"']/g, (character) => {
      switch (character) {
        case "&":
          return "&amp;";
        case "<":
          return "&lt;";
        case ">":
          return "&gt;";
        case '"':
          return "&quot;";
        default:
          return "&#39;";
      }
    });
  }

  function basename(path) {
    const parts = String(path ?? "").split(/[\\/]/);
    return parts[parts.length - 1] || String(path ?? "");
  }

  function splitPath(path) {
    const value = String(path ?? "");
    const index = Math.max(value.lastIndexOf("/"), value.lastIndexOf("\\"));
    return {
      dir: index >= 0 ? value.slice(0, index + 1) : "",
      base: index >= 0 ? value.slice(index + 1) : value,
    };
  }

  function stemOf(name) {
    const { base } = splitPath(name);
    const index = base.lastIndexOf(".");
    return index > 0 ? base.slice(0, index) : base;
  }

  function deriveOutputPath(inputPath) {
    const raw = String(inputPath ?? "").trim();
    if (!raw) {
      return "";
    }
    const { dir, base } = splitPath(raw);
    const stem = stemOf(base) || "subtitles";
    return `${dir}${stem}.srt`;
  }

  function sanitizeOutputBase(raw) {
    const cleaned = basename(String(raw ?? "").trim()).replace(/\.srt$/i, "").trim();
    return cleaned || "subtitles";
  }

  function languageName(code) {
    if (!code || code === "auto") {
      return "Auto-detect";
    }
    return state.languageNames.get(code) || String(code).toUpperCase();
  }

  function formatDuration(seconds) {
    const total = Math.max(0, Math.round(Number(seconds) || 0));
    if (total < 60) {
      return `${total}s`;
    }
    const hours = Math.floor(total / 3600);
    const minutes = Math.floor((total % 3600) / 60);
    const secs = total % 60;
    if (hours > 0) {
      return `${hours}h ${String(minutes).padStart(2, "0")}m`;
    }
    return `${minutes}m ${String(secs).padStart(2, "0")}s`;
  }

  function formatBytes(bytes) {
    const value = Number(bytes);
    if (!Number.isFinite(value)) {
      return "";
    }
    if (value < 1024) {
      return `${value} B`;
    }
    if (value < 1024 * 1024) {
      return `${(value / 1024).toFixed(1)} KB`;
    }
    if (value < 1024 * 1024 * 1024) {
      return `${(value / (1024 * 1024)).toFixed(1)} MB`;
    }
    return `${(value / (1024 * 1024 * 1024)).toFixed(2)} GB`;
  }

  function accentFor(job) {
    if (job.status === "running") {
      return "peach";
    }
    if (job.status === "paused") {
      return "mint";
    }
    let hash = 0;
    for (const character of String(job.id || "")) {
      hash = (hash * 31 + character.charCodeAt(0)) >>> 0;
    }
    return ACCENTS[hash % ACCENTS.length];
  }

  async function parseErrorResponse(response) {
    let data = null;
    const contentType = response.headers.get("content-type") || "";
    if (contentType.includes("application/json")) {
      try {
        data = await response.json();
      } catch (_error) {
        data = null;
      }
    }
    let detail = data && data.detail;
    if (Array.isArray(detail)) {
      detail = detail.map((item) => item.msg || JSON.stringify(item)).join("; ");
    } else if (detail && typeof detail === "object") {
      detail = JSON.stringify(detail);
    }
    return detail || `Request failed (HTTP ${response.status}).`;
  }

  async function api(path, options = {}) {
    const headers = { Accept: "application/json", ...(options.headers || {}) };
    if (options.body) {
      headers["Content-Type"] = "application/json";
    }
    let response;
    try {
      response = await fetch(path, { ...options, headers });
    } catch (_error) {
      throw new Error("Could not reach the subtitle server. Is it still running?");
    }
    if (!response.ok) {
      throw new Error(await parseErrorResponse(response));
    }
    const contentType = response.headers.get("content-type") || "";
    if (contentType.includes("application/json")) {
      try {
        return await response.json();
      } catch (_error) {
        return null;
      }
    }
    return null;
  }

  async function uploadFile(file) {
    let response;
    try {
      response = await fetch(`/api/uploads?filename=${encodeURIComponent(file.name)}`, {
        method: "POST",
        headers: {
          Accept: "application/json",
          "Content-Type": file.type || "application/octet-stream",
        },
        body: file,
      });
    } catch (_error) {
      throw new Error(`Could not upload "${file.name}" to the server.`);
    }
    if (!response.ok) {
      throw new Error(await parseErrorResponse(response));
    }
    return response.json();
  }

  function toast(message, kind = "success") {
    while (els.toastStack.children.length >= 4) {
      els.toastStack.firstElementChild.remove();
    }
    const node = document.createElement("div");
    node.className = `toast toast--${kind}`;
    node.setAttribute("role", kind === "error" ? "alert" : "status");

    const icon = document.createElement("span");
    icon.className = "toast-icon";
    icon.setAttribute("aria-hidden", "true");
    icon.textContent = kind === "error" ? "✕" : kind === "info" ? "i" : "✓";

    const text = document.createElement("span");
    text.textContent = message;
    node.append(icon, text);
    els.toastStack.appendChild(node);
    requestAnimationFrame(() => {
      requestAnimationFrame(() => node.classList.add("is-visible"));
    });
    window.setTimeout(() => {
      node.classList.remove("is-visible");
      node.classList.add("is-leaving");
      window.setTimeout(() => node.remove(), 240);
    }, 4200);
  }

  // --------------------------------------------------------- form helpers
  function showFormError(message) {
    els.formError.textContent = message;
    els.formError.hidden = false;
  }

  function hideFormError() {
    els.formError.hidden = true;
    els.formError.textContent = "";
  }

  function hideBatchResults() {
    els.batchResults.hidden = true;
    els.batchResults.innerHTML = "";
  }

  function showBatchResults(errors, createdCount, rows) {
    const title =
      createdCount > 0
        ? `Queued ${createdCount} job${createdCount === 1 ? "" : "s"}. Some rows could not be queued:`
        : "No jobs were queued. Fix these rows and try again:";
    const items = errors
      .map((error) => {
        const row = rows[error.index];
        const label =
          error.input_path || (row && row.input) || `row ${error.index + 1}`;
        return `<li><strong>Row ${escapeHtml(error.index + 1)}</strong> · ${escapeHtml(
          basename(label) || label
        )}: ${escapeHtml(error.error)}</li>`;
      })
      .join("");
    els.batchResults.innerHTML = `<strong>${escapeHtml(title)}</strong><ul>${items}</ul>`;
    els.batchResults.hidden = false;
  }

  function updateSubmitLabel(busyLabel) {
    if (state.submitting) {
      els.submitLabel.textContent = busyLabel || "Submitting…";
      return;
    }
    els.submitLabel.textContent = state.mode === "batch" ? "Queue batch" : "Add to queue";
  }

  function setSubmitting(busy, busyLabel) {
    state.submitting = busy;
    els.submitBtn.disabled = busy;
    updateSubmitLabel(busyLabel);
  }

  function setMode(mode) {
    state.mode = mode === "batch" ? "batch" : "single";
    for (const tab of [els.tabSingle, els.tabBatch]) {
      const active = tab.dataset.mode === state.mode;
      tab.classList.toggle("is-active", active);
      tab.setAttribute("aria-selected", String(active));
      tab.tabIndex = active ? 0 : -1;
    }
    document.querySelectorAll(".mode-pane").forEach((pane) => {
      pane.hidden = pane.dataset.pane !== state.mode;
    });
    hideFormError();
    hideBatchResults();
    updateSubmitLabel();
    if (state.mode === "single") {
      updateOutputPlaceholder();
      updateLanguageNote();
    } else {
      updateBatchCount();
    }
  }

  function updateOutputPlaceholder() {
    const raw = els.inputPath.value.trim();
    const derived = deriveOutputPath(raw);
    els.outputPath.placeholder = `auto: ${derived ? basename(derived) : "sample.srt"}`;
  }

  function updateLanguageNote() {
    const inputLanguage = els.inputLanguage.value || "auto";
    const outputLanguage = els.outputLanguage.value || "en";
    const outputName = languageName(outputLanguage);
    let text = "";
    let warning = false;

    if (outputLanguage === "en") {
      if (inputLanguage === "auto") {
        text =
          "Auto-detect the spoken language, then translate to English if needed (task=translate).";
      } else if (inputLanguage === "en") {
        text = "English input and English output: transcribe without translation (task=transcribe).";
      } else {
        text = `Translate spoken ${languageName(
          inputLanguage
        )} to English (task=translate).`;
      }
    } else if (inputLanguage === "auto") {
      text = `Auto-detect the spoken language. Succeeds only when the detected language is ${outputName}.`;
    } else if (inputLanguage === outputLanguage) {
      text = `Transcribe ${outputName} speech without translation (task=transcribe).`;
    } else {
      text = `Whisper cannot translate ${languageName(
        inputLanguage
      )} → ${outputName}. Select English output or set input and output languages to match.`;
      warning = true;
    }

    els.languageNote.textContent = text;
    els.languageNote.classList.toggle("is-warning", warning);
  }

  function syncVadFields() {
    const enabled = els.vad.checked;
    els.vadFields.classList.toggle("is-off", !enabled);
    for (const input of els.vadFields.querySelectorAll("input")) {
      input.disabled = !enabled;
    }
  }

  function updateThresholdOutput() {
    const value = Number(els.vadThreshold.value);
    els.vadThresholdOut.textContent = Number.isFinite(value) ? value.toFixed(2) : "0.50";
  }

  function readNumber(input, fallback) {
    const raw = String(input.value ?? "").trim();
    if (raw === "") {
      return fallback;
    }
    const value = Number(raw);
    return Number.isFinite(value) ? value : fallback;
  }

  function collectSettings() {
    return {
      input_language: els.inputLanguage.value || "auto",
      output_language: els.outputLanguage.value || "en",
      model: (els.model.value || "").trim() || "large-v3",
      device: els.device.value || "cuda",
      compute_type: els.computeType.value || null,
      beam_size: Math.max(1, Math.trunc(readNumber(els.beamSize, 5))),
      vad: Boolean(els.vad.checked),
      vad_threshold: Math.min(1, Math.max(0, readNumber(els.vadThreshold, 0.5))),
      vad_min_silence_ms: Math.max(0, Math.trunc(readNumber(els.vadMinSilence, 2000))),
      vad_speech_pad_ms: Math.max(0, Math.trunc(readNumber(els.vadSpeechPad, 400))),
    };
  }

  // ------------------------------------------------------------- batch UI
  function batchRows() {
    return Array.from(els.batchRows.querySelectorAll(".batch-row"));
  }

  function inputLanguageOptionsHtml() {
    const languages = [...(state.config?.languages || [])].sort((a, b) =>
      a.name.localeCompare(b.name)
    );
    return [
      '<option value="auto">Auto-detect</option>',
      ...languages.map(
        (language) =>
          `<option value="${escapeHtml(language.code)}">${escapeHtml(
            language.name
          )} (${escapeHtml(language.code)})</option>`
      ),
    ].join("");
  }

  function outputLanguageOptionsHtml() {
    const languages = [...(state.config?.languages || [])].sort((a, b) =>
      a.name.localeCompare(b.name)
    );
    return languages
      .map(
        (language) =>
          `<option value="${escapeHtml(language.code)}">${escapeHtml(
            language.name
          )} (${escapeHtml(language.code)})</option>`
      )
      .join("");
  }

  function createBatchRow(options = {}) {
    const id = `row-${++state.batchRowSeq}`;
    const input = options.input ?? "";
    const explicitOutput = options.output;
    const output = explicitOutput !== undefined ? explicitOutput : deriveOutputPath(input);
    const manualOutput = explicitOutput !== undefined;
    const inputLang = options.inputLanguage || els.inputLanguage.value || "auto";
    const outputLang = options.outputLanguage || els.outputLanguage.value || "en";

    const row = document.createElement("div");
    row.className = "batch-row";
    row.dataset.rowId = id;
    row.innerHTML = `
      <div class="row-order">
        <span class="row-number">1</span>
        <div class="row-order-buttons">
          <button type="button" data-row-action="up" title="Move row up" aria-label="Move row up">↑</button>
          <button type="button" data-row-action="down" title="Move row down" aria-label="Move row down">↓</button>
        </div>
      </div>
      <label class="row-field" data-field="input">
        <span class="row-label">Input path</span>
        <input type="text" data-field="input" placeholder="sample.mp4 or /path/file.mkv" value="${escapeHtml(
          input
        )}" autocomplete="off" autocapitalize="off" spellcheck="false" aria-label="Input path" />
      </label>
      <label class="row-field" data-field="output">
        <span class="row-label">Output .srt</span>
        <input type="text" data-field="output" placeholder="sample.srt" value="${escapeHtml(
          output
        )}" data-auto="${manualOutput ? "false" : "true"}" autocomplete="off" autocapitalize="off" spellcheck="false" aria-label="Output .srt path" />
      </label>
      <label class="row-field" data-field="input_language">
        <span class="row-label">Spoken language</span>
        <span class="select-wrap">
          <select data-field="input_language" aria-label="Spoken language"></select>
        </span>
      </label>
      <label class="row-field" data-field="output_language">
        <span class="row-label">Subtitle language</span>
        <span class="select-wrap">
          <select data-field="output_language" aria-label="Subtitle language"></select>
        </span>
      </label>
      <button type="button" class="row-remove" data-row-action="remove" title="Remove row" aria-label="Remove row">×</button>
    `;

    const inputSelect = row.querySelector('select[data-field="input_language"]');
    const outputSelect = row.querySelector('select[data-field="output_language"]');
    inputSelect.innerHTML = inputLanguageOptionsHtml();
    outputSelect.innerHTML = outputLanguageOptionsHtml();
    inputSelect.value = inputLang;
    outputSelect.value = outputLang;
    if (options.file) {
      state.rowFiles.set(id, options.file);
      const pathInput = row.querySelector('input[data-field="input"]');
      pathInput.title = `Will upload "${options.file.name}" on submit`;
    }
    els.batchRows.appendChild(row);
    renumberBatchRows();
    applyBatchGlobals();
    updateBatchCount();
    return row;
  }

  function renumberBatchRows() {
    const rows = batchRows();
    rows.forEach((row, index) => {
      row.querySelector(".row-number").textContent = String(index + 1);
      const up = row.querySelector('[data-row-action="up"]');
      const down = row.querySelector('[data-row-action="down"]');
      up.disabled = index === 0;
      down.disabled = index === rows.length - 1;
      const inputId = row.dataset.rowId;
      const file = state.rowFiles.get(inputId);
      const pathInput = row.querySelector('input[data-field="input"]');
      if (file) {
        pathInput.title = `Will upload "${file.name}" on submit`;
      }
    });
    if (els.globalOutputEnabled.checked) {
      const base = sanitizeOutputBase(els.globalOutputName.value);
      rows.forEach((row, index) => {
        if (row.dataset.outputOverridden !== "1") {
          return;
        }
        const outputInput = row.querySelector('input[data-field="output"]');
        outputInput.value = numberedOutputPath(row, base, index + 1);
      });
    }
  }

  function numberedOutputPath(row, base, number) {
    const inputPath = row.querySelector('input[data-field="input"]').value.trim();
    const { dir } = splitPath(inputPath);
    return `${dir}${base}-${number}.srt`;
  }

  function updateBatchCount() {
    const count = batchRows().length;
    els.batchCount.textContent = `${count} row${count === 1 ? "" : "s"}`;
    let empty = els.batchRows.querySelector(".batch-empty");
    if (count === 0) {
      if (!empty) {
        empty = document.createElement("p");
        empty.className = "batch-empty";
        empty.textContent =
          "No rows in this batch. Choose files above or use “+ Add row” to enter a path.";
        els.batchRows.appendChild(empty);
      }
    } else if (empty) {
      empty.remove();
    }
  }

  function applyBatchGlobals() {
    const useOutput = els.globalOutputEnabled.checked;
    const useInputLang = els.globalInputLangEnabled.checked;
    const useOutputLang = els.globalOutputLangEnabled.checked;
    const base = sanitizeOutputBase(els.globalOutputName.value);

    els.globalOutputName.disabled = !useOutput;
    els.globalInputLanguage.disabled = !useInputLang;
    els.globalOutputLanguage.disabled = !useOutputLang;

    batchRows().forEach((row, index) => {
      const outputInput = row.querySelector('input[data-field="output"]');
      const inputLangSelect = row.querySelector('select[data-field="input_language"]');
      const outputLangSelect = row.querySelector('select[data-field="output_language"]');

      if (useOutput) {
        if (row.dataset.outputOverridden !== "1") {
          row.dataset.outputOverridden = "1";
          row.dataset.manualOutput = outputInput.value;
          row.dataset.manualOutputAuto = outputInput.dataset.auto || "true";
        }
        outputInput.disabled = true;
        outputInput.value = numberedOutputPath(row, base, index + 1);
      } else if (row.dataset.outputOverridden === "1") {
        outputInput.disabled = false;
        outputInput.value = row.dataset.manualOutput || "";
        outputInput.dataset.auto = row.dataset.manualOutputAuto || "true";
        delete row.dataset.outputOverridden;
        delete row.dataset.manualOutput;
        delete row.dataset.manualOutputAuto;
      } else {
        outputInput.disabled = false;
      }

      if (useInputLang) {
        if (row.dataset.inputLangOverridden !== "1") {
          row.dataset.inputLangOverridden = "1";
          row.dataset.manualInputLang = inputLangSelect.value;
        }
        inputLangSelect.value = els.globalInputLanguage.value || "auto";
        inputLangSelect.disabled = true;
      } else if (row.dataset.inputLangOverridden === "1") {
        inputLangSelect.disabled = false;
        inputLangSelect.value = row.dataset.manualInputLang || "auto";
        delete row.dataset.inputLangOverridden;
        delete row.dataset.manualInputLang;
      } else {
        inputLangSelect.disabled = false;
      }

      if (useOutputLang) {
        if (row.dataset.outputLangOverridden !== "1") {
          row.dataset.outputLangOverridden = "1";
          row.dataset.manualOutputLang = outputLangSelect.value;
        }
        outputLangSelect.value = els.globalOutputLanguage.value || "en";
        outputLangSelect.disabled = true;
      } else if (row.dataset.outputLangOverridden === "1") {
        outputLangSelect.disabled = false;
        outputLangSelect.value = row.dataset.manualOutputLang || "en";
        delete row.dataset.outputLangOverridden;
        delete row.dataset.manualOutputLang;
      } else {
        outputLangSelect.disabled = false;
      }
    });
  }

  function handleBatchRowsInput(event) {
    const target = event.target;
    if (!(target instanceof HTMLElement)) {
      return;
    }
    const row = target.closest(".batch-row");
    if (!row) {
      return;
    }
    const field = target.dataset.field;

    if (field === "input") {
      row.classList.remove("is-error");
      const value = target.value;
      const file = state.rowFiles.get(row.dataset.rowId);
      if (file && value.trim() !== file.name) {
        state.rowFiles.delete(row.dataset.rowId);
        target.removeAttribute("title");
      }
      const outputInput = row.querySelector('input[data-field="output"]');
      const derived = deriveOutputPath(value);
      if (row.dataset.outputOverridden === "1") {
        if (row.dataset.manualOutputAuto !== "false") {
          row.dataset.manualOutput = derived;
        }
        const rows = batchRows();
        const index = rows.indexOf(row);
        outputInput.value = numberedOutputPath(
          row,
          sanitizeOutputBase(els.globalOutputName.value),
          index + 1
        );
      } else if (outputInput.dataset.auto !== "false") {
        outputInput.value = derived;
      }
    } else if (field === "output") {
      target.dataset.auto = "false";
    } else if (field === "input_language" || field === "output_language") {
      row.classList.remove("is-error");
    }
  }

  function isBlankBatchRow(row) {
    const input = row.querySelector('input[data-field="input"]').value.trim();
    if (input) {
      return false;
    }
    const outputInput = row.querySelector('input[data-field="output"]');
    const output = outputInput.value.trim();
    if (!output) {
      return true;
    }
    return outputInput.dataset.auto !== "false" || row.dataset.outputOverridden === "1";
  }

  function findBlankBatchRow() {
    return batchRows().find((row) => isBlankBatchRow(row)) || null;
  }

  function fillBatchRowWithFile(row, file) {
    const pathInput = row.querySelector('input[data-field="input"]');
    pathInput.value = file.name;
    pathInput.dispatchEvent(new Event("input", { bubbles: true }));
    state.rowFiles.set(row.dataset.rowId, file);
    pathInput.title = `Will upload "${file.name}" on submit`;
  }

  function addBatchFiles(fileList) {
    const files = Array.from(fileList || []);
    files.forEach((file) => {
      const row = findBlankBatchRow() || createBatchRow();
      fillBatchRowWithFile(row, file);
    });
    els.batchFiles.value = "";
    hideFormError();
  }

  function clearBatchRows() {
    els.batchRows.innerHTML = "";
    state.rowFiles.clear();
    updateBatchCount();
  }

  function rowsForSubmit() {
    return batchRows().map((row) => ({
      row,
      input: row.querySelector('input[data-field="input"]').value.trim(),
      output: row.querySelector('input[data-field="output"]').value.trim(),
      inputLanguage: row.querySelector('select[data-field="input_language"]').value,
      outputLanguage: row.querySelector('select[data-field="output_language"]').value,
    }));
  }

  // ------------------------------------------------------------- config UI
  function renderSuggestions(items) {
    if (!Array.isArray(items) || items.length === 0) {
      els.suggestions.hidden = true;
      els.suggestions.innerHTML = "";
      return;
    }
    const label = document.createElement("span");
    label.className = "suggestion-label";
    label.textContent = "Local media files — click to fill the input path:";
    els.suggestions.replaceChildren(label);
    items.forEach((item) => {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "suggestion-chip";
      button.textContent = item.name;
      button.title = item.path;
      button.dataset.path = item.path;
      els.suggestions.appendChild(button);
    });
    els.suggestions.hidden = false;
  }

  async function loadConfig() {
    const config = await api("/api/config");
    state.config = config;
    state.languageNames = new Map(
      (config.languages || []).map((language) => [language.code, language.name])
    );

    els.inputLanguage.innerHTML = inputLanguageOptionsHtml();
    els.outputLanguage.innerHTML = outputLanguageOptionsHtml();
    els.globalInputLanguage.innerHTML = inputLanguageOptionsHtml();
    els.globalOutputLanguage.innerHTML = outputLanguageOptionsHtml();

    const defaults = config.defaults || {};
    els.inputLanguage.value = defaults.input_language || "auto";
    els.outputLanguage.value = defaults.output_language || "en";
    els.globalInputLanguage.value = defaults.input_language || "auto";
    els.globalOutputLanguage.value = defaults.output_language || "en";
    els.model.value = defaults.model || "large-v3";
    els.device.value = defaults.device || "cuda";
    els.computeType.value = defaults.compute_type || "";
    els.beamSize.value = defaults.beam_size ?? 5;
    els.vad.checked = defaults.vad !== false;
    els.vadThreshold.value = defaults.vad_threshold ?? 0.5;
    els.vadMinSilence.value = defaults.vad_min_silence_ms ?? 2000;
    els.vadSpeechPad.value = defaults.vad_speech_pad_ms ?? 400;
    els.modelList.innerHTML = (config.models || [])
      .map((model) => `<option value="${escapeHtml(model)}"></option>`)
      .join("");
    els.versionChip.textContent = `v${config.version}`;
    els.cwdLabel.textContent = config.cwd;
    els.cwdLabel.title = `Relative paths resolve from ${config.cwd}`;

    renderSuggestions(config.suggested_inputs);
    syncVadFields();
    updateThresholdOutput();
    updateOutputPlaceholder();
    updateLanguageNote();
    createBatchRow();
  }

  // ------------------------------------------------------------- rendering
  function statusLabel(job, position) {
    switch (job.status) {
      case "queued":
        return position ? `Queued #${position}` : "Queued";
      case "running":
        if (job.cancel_requested) {
          return "Stopping";
        }
        if (job.pause_requested) {
          return "Pausing";
        }
        return "Running";
      case "paused":
        return "Paused";
      case "done":
        return "Completed";
      case "failed":
        return "Failed";
      case "canceled":
        return "Canceled";
      default:
        return job.status;
    }
  }

  function renderControls(job) {
    const id = escapeHtml(job.id);
    const name = escapeHtml(job.input_name);
    const parts = [];

    if (job.status === "running") {
      if (job.cancel_requested) {
        parts.push(
          `<button class="mini-btn mini-btn--berry" type="button" disabled>${ICONS.stop}Stopping…</button>`
        );
      } else {
        parts.push(
          `<button class="mini-btn mini-btn--warm" type="button" data-action="pause" data-id="${id}" title="Pause after the current segment" ${
            job.pause_requested ? "disabled" : ""
          }>${ICONS.pause}${job.pause_requested ? "Pausing…" : "Pause"}</button>`
        );
        parts.push(
          `<button class="mini-btn mini-btn--berry" type="button" data-action="cancel" data-id="${id}" title="Cancel after the current segment">${ICONS.stop}Cancel</button>`
        );
      }
    } else if (job.status === "queued") {
      parts.push(
        `<button class="mini-btn mini-btn--berry mini-btn--icon" type="button" data-action="remove" data-id="${id}" title="Remove from queue" aria-label="Remove ${name} from queue">${ICONS.trash}</button>`
      );
    } else if (job.status === "paused") {
      parts.push(
        `<button class="mini-btn mini-btn--mint" type="button" data-action="resume" data-id="${id}" title="Resume from the last saved segment">${ICONS.play}Resume</button>`
      );
      parts.push(
        `<button class="mini-btn mini-btn--berry" type="button" data-action="cancel" data-id="${id}" title="Cancel this paused job">${ICONS.stop}Cancel</button>`
      );
    } else if (job.status === "done") {
      parts.push(
        `<button class="mini-btn mini-btn--butter" type="button" data-action="preview" data-id="${id}" title="Preview SRT content">${ICONS.preview}Preview</button>`
      );
      parts.push(
        `<a class="mini-btn mini-btn--mint" href="/api/jobs/${encodeURIComponent(
          job.id
        )}/download/srt" download title="Download SRT file">${ICONS.download}.srt</a>`
      );
      parts.push(
        `<a class="mini-btn" href="/api/jobs/${encodeURIComponent(
          job.id
        )}/download/transcript" download title="Download timestamped JSON transcript">${ICONS.download}.json</a>`
      );
      parts.push(
        `<button class="mini-btn mini-btn--icon" type="button" data-action="remove" data-id="${id}" title="Remove from list" aria-label="Remove ${name} from list">${ICONS.trash}</button>`
      );
    } else if (job.status === "failed" || job.status === "canceled") {
      parts.push(
        `<button class="mini-btn mini-btn--warm" type="button" data-action="retry" data-id="${id}" title="Retry this job">${ICONS.retry}Retry</button>`
      );
      parts.push(
        `<button class="mini-btn mini-btn--icon" type="button" data-action="remove" data-id="${id}" title="Remove from list" aria-label="Remove ${name} from list">${ICONS.trash}</button>`
      );
    }
    return parts.join("");
  }

  function renderJobCard(job, options = {}) {
    const accent = accentFor(job);
    const history = Boolean(options.history);
    const position = options.position || null;
    const badge = escapeHtml(statusLabel(job, position));
    const inputLanguage = languageName(job.input_language);
    const outputLanguage = languageName(job.output_language);

    const chips = [
      `<span class="chip chip--lang">${escapeHtml(inputLanguage)} → ${escapeHtml(
        outputLanguage
      )}</span>`,
      `<span class="chip">${escapeHtml(job.model)}</span>`,
      `<span class="chip">${escapeHtml(job.device)}</span>`,
      `<span class="chip">${job.vad ? "VAD on" : "VAD off"}</span>`,
    ];
    if (job.detected_language) {
      chips.push(
        `<span class="chip chip--done">detected ${escapeHtml(
          languageName(job.detected_language)
        )}</span>`
      );
    }

    let body = "";
    if (job.status === "running" || job.status === "paused") {
      const progress = Math.max(0, Math.min(100, Number(job.progress) || 0));
      const indeterminate =
        job.status === "running" &&
        progress <= 0 &&
        !job.pause_requested &&
        !job.cancel_requested;
      const details = [];
      if (job.segments > 0) {
        details.push(`${job.segments} segment${job.segments === 1 ? "" : "s"}`);
      }
      if (job.audio_duration) {
        details.push(`of ${formatDuration(job.audio_duration)}`);
      }
      if (job.status === "paused") {
        details.push("progress saved");
      } else if (job.cancel_requested) {
        details.push("stopping after current segment");
      } else if (job.pause_requested) {
        details.push("pausing after current segment");
      }
      const detailText = details.join(" · ") || "starting";
      const percentText =
        progress > 0
          ? `${progress.toFixed(1)}%`
          : job.status === "paused"
            ? "saved"
            : "starting";
      body += `
        <div class="progress-block">
          <div class="progress-top">
            <span>${escapeHtml(detailText)}</span>
            <span>${escapeHtml(percentText)}</span>
          </div>
          <div class="progress-track ${
            indeterminate ? "is-indeterminate" : ""
          }" role="progressbar" aria-valuemin="0" aria-valuemax="100" aria-valuenow="${Math.round(
            progress
          )}" aria-label="Subtitle progress">
            <div class="progress-fill" style="width:${progress}%"></div>
          </div>
        </div>`;
      if (job.last_message && !job.cancel_requested) {
        body += `<p class="job-log" title="${escapeHtml(
          job.last_message
        )}"><span class="log-marker" aria-hidden="true">›</span><span class="log-text">${escapeHtml(
          job.last_message
        )}</span></p>`;
      }
    }

    if (job.error) {
      body += `<p class="job-error">${escapeHtml(job.error)}</p>`;
    }

    if (job.status === "done") {
      const resultBits = [
        `<span class="chip chip--done">${job.segments} subtitle block${
          job.segments === 1 ? "" : "s"
        }</span>`,
      ];
      if (job.audio_duration) {
        resultBits.push(
          `<span class="chip">${escapeHtml(formatDuration(job.audio_duration))} audio</span>`
        );
      }
      resultBits.push(
        `<span class="chip" title="${escapeHtml(
          job.output_path
        )}">${escapeHtml(job.output_name)}</span>`
      );
      body += `<div class="job-result-row">${resultBits.join("")}</div>`;
    } else if (job.status === "failed" || job.status === "canceled") {
      if (job.segments > 0) {
        body += `<div class="job-result-row"><span class="chip">${job.segments} segment${
          job.segments === 1 ? "" : "s"
        } saved in checkpoint</span></div>`;
      }
    }

    return `
      <article class="job-card job-card--${accent} is-${escapeHtml(job.status)}${
        history ? " is-history" : ""
      }" data-job-id="${escapeHtml(job.id)}">
        <div class="job-top">
          <div class="job-identity">
            <span class="job-badge">${badge}</span>
            <div class="job-title-wrap">
              <h3 class="job-title" title="${escapeHtml(job.input_path)}">${escapeHtml(
                job.input_name
              )}</h3>
              <p class="job-path" title="${escapeHtml(job.input_path)}">${escapeHtml(
                job.input_path
              )}</p>
            </div>
          </div>
          <div class="job-controls">${renderControls(job)}</div>
        </div>
        <div class="job-meta">${chips.join("")}</div>
        ${body}
      </article>`;
  }

  function updateStats(data) {
    const counts = data.counts || {};
    els.statRunning.textContent = String(counts.running || 0);
    els.statQueued.textContent = String(counts.queued || 0);
    els.statDone.textContent = String(counts.done || 0);
    els.statFailed.textContent = String((counts.failed || 0) + (counts.canceled || 0));
  }

  function updateHeaderStatus(data) {
    const counts = data.counts || {};
    const running = (data.jobs || []).find((job) => job.status === "running");

    if (!data.worker_alive) {
      els.queuePill.dataset.state = "offline";
      els.queuePillText.textContent = "Worker offline";
    } else if (running) {
      els.queuePill.dataset.state = "busy";
      if (running.cancel_requested) {
        els.queuePillText.textContent = "Stopping after current segment…";
      } else if (running.pause_requested) {
        els.queuePillText.textContent = "Pausing after current segment…";
      } else {
        const percent =
          running.progress > 0 ? ` · ${Math.round(running.progress)}%` : "";
        els.queuePillText.textContent = `Running: ${basename(
          running.input_name
        )}${percent}`;
      }
    } else if (counts.paused > 0) {
      els.queuePill.dataset.state = "paused";
      els.queuePillText.textContent = `${counts.paused} paused`;
    } else if (counts.queued > 0) {
      els.queuePill.dataset.state = "busy";
      els.queuePillText.textContent = `${counts.queued} queued`;
    } else {
      els.queuePill.dataset.state = "idle";
      els.queuePillText.textContent = "Idle";
    }

    els.workerTag.textContent = data.worker_alive ? "Worker online" : "Worker offline";
    els.workerTag.classList.toggle("is-offline", !data.worker_alive);
  }

  function renderQueue(data) {
    const activeStatuses = new Set(["queued", "running", "paused"]);
    const active = (data.jobs || []).filter((job) => activeStatuses.has(job.status));
    const history = (data.jobs || [])
      .filter((job) => ["done", "failed", "canceled"].includes(job.status))
      .reverse();

    let queuePosition = 0;
    els.activeJobs.innerHTML = active
      .map((job) => {
        let position = null;
        if (job.status === "queued") {
          queuePosition += 1;
          position = queuePosition;
        }
        return renderJobCard(job, { history: false, position });
      })
      .join("");
    els.emptyState.hidden = active.length > 0;

    els.historySection.hidden = history.length === 0;
    els.clearHistoryBtn.hidden = history.length === 0;
    els.historyJobs.innerHTML = history
      .map((job) => renderJobCard(job, { history: true }))
      .join("");
  }

  function applySnapshot(data, forceRender = false) {
    state.snapshot = data;
    updateStats(data);
    updateHeaderStatus(data);
    const signature = JSON.stringify({
      jobs: data.jobs,
      current_id: data.current_id,
      worker_alive: data.worker_alive,
    });
    if (!forceRender && signature === state.signature) {
      return;
    }
    state.signature = signature;
    renderQueue(data);
  }

  function markConnected() {
    if (state.connectionKnown && !state.connected) {
      toast("Connection restored.", "success");
    }
    state.connected = true;
    state.connectionKnown = true;
  }

  function markDisconnected() {
    if (state.connectionKnown && state.connected) {
      toast("Connection lost — retrying…", "error");
    }
    state.connected = false;
    state.connectionKnown = true;
    els.queuePill.dataset.state = "offline";
    els.queuePillText.textContent = "Server unreachable — retrying…";
    els.workerTag.textContent = "Disconnected";
    els.workerTag.classList.add("is-offline");
  }

  async function fetchAndApply(forceRender = false) {
    try {
      const data = await api("/api/jobs");
      markConnected();
      applySnapshot(data, forceRender);
      return true;
    } catch (_error) {
      markDisconnected();
      return false;
    }
  }

  function connectEvents() {
    if (!("EventSource" in window)) {
      return;
    }
    if (state.eventSource) {
      state.eventSource.close();
    }
    const source = new EventSource("/api/events");
    state.eventSource = source;

    source.addEventListener("jobs", (event) => {
      try {
        const data = JSON.parse(event.data);
        markConnected();
        applySnapshot(data);
      } catch (_error) {
        // Ignore a malformed frame; the next snapshot is complete on its own.
      }
    });

    source.onopen = () => {
      markConnected();
    };

    source.onerror = () => {
      markDisconnected();
      if (source.readyState === EventSource.CLOSED && state.eventSource === source) {
        window.setTimeout(() => {
          if (state.eventSource === source) {
            connectEvents();
          }
        }, 1500);
      }
    };
  }

  // --------------------------------------------------------------- actions
  function clearSelectedSingleFile() {
    state.selectedFile = null;
    els.inputFile.value = "";
    els.pickedFileHint.hidden = true;
    els.pickedFileHint.textContent = "";
  }

  async function submitSingle() {
    let inputPath = els.inputPath.value.trim();
    if (!inputPath) {
      showFormError("Enter an input path or choose a file first.");
      els.inputPath.focus();
      return;
    }

    const settings = collectSettings();
    setSubmitting(true, state.selectedFile ? "Uploading file…" : "Submitting…");
    try {
      if (state.selectedFile) {
        const uploaded = await uploadFile(state.selectedFile);
        inputPath = uploaded.path;
        els.inputPath.value = uploaded.path;
        clearSelectedSingleFile();
      }
      updateSubmitLabel("Submitting…");
      const job = await api("/api/jobs", {
        method: "POST",
        body: JSON.stringify({
          ...settings,
          input_path: inputPath,
          output_path: els.outputPath.value.trim() || null,
        }),
      });
      toast(`Queued "${job.input_name}".`, "success");
      els.inputPath.value = "";
      els.outputPath.value = "";
      clearSelectedSingleFile();
      updateOutputPlaceholder();
      await fetchAndApply(true);
      els.inputPath.focus();
    } catch (error) {
      showFormError(error.message);
    } finally {
      setSubmitting(false);
    }
  }

  async function submitBatch() {
    for (const item of rowsForSubmit()) {
      if (isBlankBatchRow(item.row)) {
        item.row.remove();
      }
    }
    const rows = rowsForSubmit();
    if (rows.length === 0) {
      updateBatchCount();
      showFormError("Add at least one file to the batch.");
      return;
    }
    const emptyRow = rows.find((item) => !item.input);
    if (emptyRow) {
      emptyRow.row.classList.add("is-error");
      const index = rows.indexOf(emptyRow) + 1;
      showFormError(`Row ${index} needs an input path.`);
      emptyRow.row.querySelector('input[data-field="input"]').focus();
      return;
    }

    const filesToUpload = rows.filter((item) => state.rowFiles.has(item.row.dataset.rowId));
    setSubmitting(
      true,
      filesToUpload.length > 0 ? `Uploading 1/${filesToUpload.length}…` : "Submitting batch…"
    );
    hideBatchResults();

    try {
      let uploadedCount = 0;
      for (const item of filesToUpload) {
        const file = state.rowFiles.get(item.row.dataset.rowId);
        updateSubmitLabel(`Uploading ${uploadedCount + 1}/${filesToUpload.length}…`);
        const uploaded = await uploadFile(file);
        item.row.querySelector('input[data-field="input"]').value = uploaded.path;
        state.rowFiles.delete(item.row.dataset.rowId);
        item.input = uploaded.path;
        uploadedCount += 1;
      }

      // Re-read rows after uploads so paths are current.
      const currentRows = rowsForSubmit();
      const entries = currentRows.map((item) => ({
        input_path: item.input,
        output_path: item.output || null,
        input_language: item.inputLanguage || null,
        output_language: item.outputLanguage || null,
      }));

      updateSubmitLabel(`Submitting ${entries.length}…`);
      const result = await api("/api/jobs/batch", {
        method: "POST",
        body: JSON.stringify({
          settings: collectSettings(),
          entries,
        }),
      });
      const created = result.created || [];
      const errors = result.errors || [];
      const errorIndexes = new Set(errors.map((error) => error.index));

      if (created.length > 0) {
        toast(`Queued ${created.length} job${created.length === 1 ? "" : "s"}.`, "success");
      }

      if (errors.length > 0) {
        showBatchResults(
          errors,
          created.length,
          currentRows.map((item) => ({ input: item.input }))
        );
        toast(
          `${errors.length} row${errors.length === 1 ? "" : "s"} could not be queued.`,
          "error"
        );
      }

      // Remove successfully queued rows; keep errored rows visible for editing.
      currentRows.forEach((item, index) => {
        if (!errorIndexes.has(index)) {
          item.row.remove();
        } else {
          item.row.classList.add("is-error");
        }
      });
      if (batchRows().length === 0) {
        createBatchRow();
      } else {
        renumberBatchRows();
        applyBatchGlobals();
        updateBatchCount();
      }
      els.batchFiles.value = "";
      await fetchAndApply(true);
    } catch (error) {
      showFormError(error.message);
    } finally {
      setSubmitting(false);
    }
  }

  async function handleSubmit(event) {
    event.preventDefault();
    if (state.submitting) {
      return;
    }
    hideFormError();
    if (state.mode === "batch") {
      await submitBatch();
    } else {
      await submitSingle();
    }
  }

  async function handleJobClick(event) {
    const button = event.target.closest("button[data-action]");
    if (!button || button.disabled) {
      return;
    }
    const action = button.dataset.action;
    const jobId = button.dataset.id;
    if (!action || !jobId) {
      return;
    }
    if (action === "preview") {
      await openPreview(jobId);
      return;
    }

    button.disabled = true;
    try {
      if (action === "remove") {
        await api(`/api/jobs/${encodeURIComponent(jobId)}`, { method: "DELETE" });
      } else if (action === "pause") {
        await api(`/api/jobs/${encodeURIComponent(jobId)}/pause`, { method: "POST" });
      } else if (action === "resume") {
        await api(`/api/jobs/${encodeURIComponent(jobId)}/resume`, { method: "POST" });
      } else if (action === "cancel") {
        await api(`/api/jobs/${encodeURIComponent(jobId)}/cancel`, { method: "POST" });
      } else if (action === "retry") {
        await api(`/api/jobs/${encodeURIComponent(jobId)}/retry`, { method: "POST" });
      }
      if (action === "remove") {
        toast("Job removed from the list.", "info");
      }
    } catch (error) {
      toast(error.message, "error");
    } finally {
      await fetchAndApply(true);
    }
  }

  async function clearHistory() {
    els.clearHistoryBtn.disabled = true;
    try {
      const result = await api("/api/jobs/clear-history", { method: "POST" });
      if (result.removed > 0) {
        toast(
          `Cleared ${result.removed} finished job${result.removed === 1 ? "" : "s"}.`,
          "info"
        );
      }
      await fetchAndApply(true);
    } catch (error) {
      toast(error.message, "error");
    } finally {
      els.clearHistoryBtn.disabled = false;
    }
  }

  async function openPreview(jobId) {
    const requestId = ++state.previewRequestId;
    const encoded = encodeURIComponent(jobId);
    const srtUrl = `/api/jobs/${encoded}/download/srt`;
    const transcriptUrl = `/api/jobs/${encoded}/download/transcript`;
    els.previewSrt.href = srtUrl;
    els.previewTranscript.href = transcriptUrl;
    els.previewTitle.textContent = "Loading preview…";
    els.previewMeta.textContent = "";
    els.previewText.textContent = "Loading…";
    if (!els.previewDialog.open) {
      els.previewDialog.showModal();
    }
    try {
      const data = await api(`/api/jobs/${encoded}/preview`);
      if (requestId !== state.previewRequestId) {
        return;
      }
      els.previewTitle.textContent = data.output_name;
      const meta = [`source: ${data.input_name}`];
      if (data.total_blocks === 0) {
        meta.push("no speech segments found");
      } else {
        meta.push(
          `showing ${data.shown_blocks} of ${data.total_blocks} subtitle block${
            data.total_blocks === 1 ? "" : "s"
          }`
        );
        if (data.truncated) {
          meta.push("truncated preview");
        }
      }
      if (data.total_bytes) {
        meta.push(formatBytes(data.total_bytes));
      }
      els.previewMeta.textContent = meta.join(" · ");
      els.previewText.textContent =
        data.excerpt || "(This subtitle file is empty — no speech segments were detected.)";
    } catch (error) {
      if (requestId !== state.previewRequestId) {
        return;
      }
      els.previewTitle.textContent = "Preview failed";
      els.previewMeta.textContent = "";
      els.previewText.textContent = error.message;
    }
  }

  // ------------------------------------------------------------------- init
  function cacheElements() {
    for (const id of ELEMENT_IDS) {
      els[id] = document.getElementById(id);
    }
  }

  function bindSingleFilePicker() {
    els.inputFile.addEventListener("change", () => {
      const file = els.inputFile.files && els.inputFile.files[0];
      state.selectedFile = file || null;
      if (!file) {
        els.pickedFileHint.hidden = true;
        els.pickedFileHint.textContent = "";
        return;
      }
      els.inputPath.value = file.name;
      els.pickedFileHint.textContent = `Selected: ${file.name} (${formatBytes(
        file.size
      )}) — will be uploaded to the server on submit.`;
      els.pickedFileHint.hidden = false;
      hideFormError();
      updateOutputPlaceholder();
    });
  }

  function bindBatchEvents() {
    els.addBatchRowBtn.addEventListener("click", () => {
      const row = createBatchRow();
      row.querySelector('input[data-field="input"]').focus();
    });

    els.batchFiles.addEventListener("change", () => {
      addBatchFiles(els.batchFiles.files);
    });

    els.batchRows.addEventListener("input", handleBatchRowsInput);
    els.batchRows.addEventListener("change", (event) => {
      if (event.target instanceof HTMLElement && event.target.dataset.field) {
        handleBatchRowsInput(event);
      }
    });
    els.batchRows.addEventListener("click", (event) => {
      const button = event.target.closest("button[data-row-action]");
      if (!button) {
        return;
      }
      const row = button.closest(".batch-row");
      if (!row) {
        return;
      }
      const action = button.dataset.rowAction;
      if (action === "remove") {
        state.rowFiles.delete(row.dataset.rowId);
        row.remove();
        if (batchRows().length === 0) {
          updateBatchCount();
        } else {
          renumberBatchRows();
          if (els.globalOutputEnabled.checked) {
            applyBatchGlobals();
          }
          updateBatchCount();
        }
      } else if (action === "up") {
        const previous = row.previousElementSibling;
        if (previous && previous.classList.contains("batch-row")) {
          els.batchRows.insertBefore(row, previous);
          renumberBatchRows();
          applyBatchGlobals();
        }
      } else if (action === "down") {
        const next = row.nextElementSibling;
        if (next && next.classList.contains("batch-row")) {
          els.batchRows.insertBefore(next, row);
          renumberBatchRows();
          applyBatchGlobals();
        }
      }
    });

    els.globalOutputEnabled.addEventListener("change", applyBatchGlobals);
    els.globalInputLangEnabled.addEventListener("change", applyBatchGlobals);
    els.globalOutputLangEnabled.addEventListener("change", applyBatchGlobals);
    els.globalOutputName.addEventListener("input", () => {
      if (els.globalOutputEnabled.checked) {
        renumberBatchRows();
      }
    });
    els.globalInputLanguage.addEventListener("change", () => {
      if (els.globalInputLangEnabled.checked) {
        applyBatchGlobals();
      }
    });
    els.globalOutputLanguage.addEventListener("change", () => {
      if (els.globalOutputLangEnabled.checked) {
        applyBatchGlobals();
      }
    });
  }

  function bindEvents() {
    els.tabSingle.addEventListener("click", () => setMode("single"));
    els.tabBatch.addEventListener("click", () => setMode("batch"));
    for (const tab of [els.tabSingle, els.tabBatch]) {
      tab.addEventListener("keydown", (event) => {
        if (event.key === "ArrowRight" || event.key === "ArrowLeft") {
          event.preventDefault();
          const next = state.mode === "single" ? "batch" : "single";
          setMode(next);
          (next === "single" ? els.tabSingle : els.tabBatch).focus();
        }
      });
    }

    els.jobForm.addEventListener("submit", handleSubmit);

    els.inputPath.addEventListener("input", () => {
      if (state.selectedFile) {
        clearSelectedSingleFile();
      }
      hideFormError();
      updateOutputPlaceholder();
    });
    bindSingleFilePicker();

    els.outputLanguage.addEventListener("change", () => {
      updateOutputPlaceholder();
      updateLanguageNote();
      if (!batchRows().some((row) => row.dataset.inputLangOverridden === "1")) {
        // New batch rows inherit the current single-form languages by default.
      }
    });
    els.inputLanguage.addEventListener("change", updateLanguageNote);

    els.suggestions.addEventListener("click", (event) => {
      const chip = event.target.closest(".suggestion-chip");
      if (!chip) {
        return;
      }
      clearSelectedSingleFile();
      els.inputPath.value = chip.dataset.path || "";
      updateOutputPlaceholder();
      hideFormError();
      els.inputPath.focus();
    });

    els.vad.addEventListener("change", syncVadFields);
    els.vadThreshold.addEventListener("input", updateThresholdOutput);

    bindBatchEvents();

    els.activeJobs.addEventListener("click", handleJobClick);
    els.historyJobs.addEventListener("click", handleJobClick);
    els.clearHistoryBtn.addEventListener("click", clearHistory);

    els.previewClose.addEventListener("click", () => els.previewDialog.close());
    els.previewDialog.addEventListener("click", (event) => {
      if (event.target === els.previewDialog) {
        els.previewDialog.close();
      }
    });
    els.previewDialog.addEventListener("cancel", () => {
      state.previewRequestId += 1;
    });

  }

  async function init() {
    cacheElements();
    bindEvents();
    updateSubmitLabel();
    try {
      await api("/health");
    } catch (_error) {
      // The queue snapshot below will surface connection errors in the UI.
    }
    try {
      await loadConfig();
    } catch (error) {
      showFormError(`Could not load server configuration: ${error.message}`);
    }
    await fetchAndApply(true);
    connectEvents();
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
