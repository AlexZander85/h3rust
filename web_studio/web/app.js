const state = {
  system: null,
  projects: [],
  project: null,
  projectLoadSeq: 0,
  selectedCutId: null,
  selectedTakeId: null,
  durationMode: "frames",
  paramMode: "auto",
  assets: {
    first_key: null,
    last_key: null,
    keys: [],
    ref_images: [],
    ref_videos: [],
    audio: null,
    ref_audios: [],
  },
  disabledMaterials: {
    first_key: false,
    last_key: false,
    keys: [],
    ref_images: [],
    ref_videos: [],
  },
  linkSource: null,
  lastKeyLinkSource: null,
  guideVideoTakeId: "",
  cwWindows: [],
  genTab: "standard",
  centerCorrectedTakeId: null,
  activeJobId: null,
  jobTimer: null,
  queuePollInFlight: false,
  queueFetchedAtMs: 0,
  queueElapsedTimer: null,
  planTimer: null,
  cutSaveTimer: null,
  isApplyingCutForm: false,
  formDirty: false,
  inspectedTake: null,
  isSubmittingGen: false,
  queue: { lanes: [], running: null, running_jobs: [], running_count: 0, queued: [], queued_count: 0, active_count: 0, recent: [], workers: [] },
  trackedActiveJobs: new Map(),
  enhancer: null,
  worker: { alive: false, gpu_pci_bus: null, loaded_model: null },
  workers: [],
  keepModelByGpu: {},
  rdna4FastByGpu: {},
  enhDraftPrompts: {},
  enhancedSourceKey: null,
  currentPlayer: null,
};

const $ = (id) => document.getElementById(id);

function showToast(msg, ms = 3200) {
  const el = $("toast");
  el.textContent = msg;
  el.classList.remove("hidden");
  clearTimeout(el._t);
  el._t = setTimeout(() => el.classList.add("hidden"), ms);
}

async function api(path, opts = {}) {
  const res = await fetch(path, opts);
  const txt = await res.text();
  let data = {};
  try {
    data = txt ? JSON.parse(txt) : {};
  } catch {
    data = { error: txt };
  }
  if (!res.ok) {
    const err = new Error(data.error || `HTTP ${res.status}`);
    err.status = res.status;
    err.data = data;
    throw err;
  }
  return data;
}

function fmtDate(sec) {
  if (!sec) return "";
  const d = new Date(sec * 1000);
  const pad = (n) => String(n).padStart(2, "0");
  return `${pad(d.getMonth() + 1)}/${pad(d.getDate())} ${pad(d.getHours())}:${pad(d.getMinutes())}:${pad(d.getSeconds())}`;
}

function isContextWindowsEnabled() {
  const el = $("mCwMode");
  return !!(el && el.value && el.value !== "off");
}

function currentMaxFrames() {
  return isContextWindowsEnabled() ? 1569 : 362;
}

function alignFrames(raw, maxCap = null) {
  const cap = maxCap || currentMaxFrames();
  const f = Math.max(5, Math.min(cap, Math.round(raw)));
  if (f <= 5) return 5;
  return Math.min(cap, Math.floor((f - 5 + 16) / 17) * 17 + 5);
}

function parseCwPromptsText(raw) {
  if (!raw || !raw.trim()) return [];
  const hasSep = /^\s*---\s*$/m.test(raw);
  const parts = hasSep ? raw.split(/^\s*---\s*$/m) : raw.split(/\n\s*\n+/);
  return parts.map((s) => s.trim()).filter(Boolean);
}

function formatCwPromptsText(arr) {
  if (!Array.isArray(arr) || !arr.length) return "";
  return arr.map((s) => String(s || "").trim()).filter(Boolean).join("\n---\n");
}

function normalizeCwWindowsList(raw, fallbackPrompts = null) {
  const out = [];
  if (Array.isArray(raw) && raw.length) {
    for (const item of raw) {
      if (!item || typeof item !== "object") continue;
      out.push({
        prompt: typeof item.prompt === "string" ? item.prompt : "",
        ref_images: Array.isArray(item.ref_images) ? item.ref_images.filter((s) => typeof s === "string" && s.trim()) : [],
        ref_videos: Array.isArray(item.ref_videos) ? item.ref_videos.filter((s) => typeof s === "string" && s.trim()) : [],
      });
    }
  } else if (Array.isArray(fallbackPrompts) && fallbackPrompts.length) {
    for (const p of fallbackPrompts) {
      out.push({ prompt: typeof p === "string" ? p : "", ref_images: [], ref_videos: [] });
    }
  }
  return out;
}

function cleanCwWindowsForPayload() {
  const arr = (state.cwWindows || []).map((w) => ({
    prompt: (w && typeof w.prompt === "string" ? w.prompt : "").trim(),
    ref_images: Array.isArray(w && w.ref_images) ? w.ref_images.filter(Boolean) : [],
    ref_videos: Array.isArray(w && w.ref_videos) ? w.ref_videos.filter(Boolean) : [],
  }));
  const hasAny = arr.some((w) => w.prompt || w.ref_images.length || w.ref_videos.length);
  return hasAny ? arr : [];
}

function computeCwWindowSpecs() {
  const fps = Math.max(8, Math.min(60, Number($("fpsInput") && $("fpsInput").value) || 24));
  const aligned = currentAlignedFrames();
  const cwLen = Math.max(22, Math.min(362, parseInt($("mCwLength") && $("mCwLength").value, 10) || 209));
  const cwOv = Math.max(5, Math.min(cwLen - 17, parseInt($("mCwOverlap") && $("mCwOverlap").value, 10) || 39));
  const stride = Math.max(17, cwLen - cwOv);
  if (aligned <= cwLen) {
    return [{ idx: 0, f_start: 0, f_end: aligned, t0: 0, t1: aligned / fps }];
  }
  const wins = [];
  let s = 0;
  let idx = 0;
  while (s + cwLen < aligned) {
    wins.push({ idx, f_start: s, f_end: s + cwLen, t0: s / fps, t1: (s + cwLen) / fps });
    s += stride;
    idx++;
  }
  const lastStart = Math.max(0, aligned - cwLen);
  wins.push({ idx, f_start: lastStart, f_end: aligned, t0: lastStart / fps, t1: aligned / fps });
  return wins;
}

function isUploadedTake(t) {
  return !!(t && (t.resolved_model === "uploaded" || t.param_mode === "uploaded"));
}

function getSelectedCutRecord() {
  if (!state.project || !state.selectedCutId) return null;
  return (state.project.cuts || []).find((c) => c.id === state.selectedCutId) || null;
}

function setGenTab(tab) {
  state.genTab = tab === "cw" ? "cw" : "standard";
  document.querySelectorAll(".gen-mode-tab").forEach((b) => {
    b.classList.toggle("active", b.dataset.genTab === state.genTab);
  });
  if ($("genTabStandard")) $("genTabStandard").classList.toggle("hidden", state.genTab !== "standard");
  if ($("genTabCw")) $("genTabCw").classList.toggle("hidden", state.genTab !== "cw");
  if (state.genTab === "cw") {
    renderCwWindowsEditor();
  }
}

function clearCenterCorrectedPreview() {
  state.centerCorrectedTakeId = null;
  if ($("centerCorrectedPreviewBox")) $("centerCorrectedPreviewBox").classList.add("hidden");
  const video = $("centerCorrectedVideo");
  if (video) {
    try {
      video.pause();
      video.removeAttribute("src");
      video.removeAttribute("data-src-url");
      video.load();
    } catch {}
    video.classList.remove("visible");
  }
  if ($("centerCorrectedPlaceholder")) $("centerCorrectedPlaceholder").classList.remove("hidden");
  if ($("btnCenterCorrectedPopup")) $("btnCenterCorrectedPopup").classList.add("hidden");
  if ($("centerCorrectedMeta")) {
    $("centerCorrectedMeta").textContent = t("center_corrected_empty_meta");
    $("centerCorrectedMeta").className = "badge badge-muted";
  }
  if ($("centerCorrectedDlBar")) {
    $("centerCorrectedDlBar").classList.add("hidden");
    $("centerCorrectedDlBar").innerHTML = "";
  }
}

function playCenterCorrectedTake(take) {
  if (!state.project || !take) {
    clearCenterCorrectedPreview();
    return;
  }
  const srcName = take.video_preview || take.video_master;
  if (!srcName) {
    clearCenterCorrectedPreview();
    return;
  }
  state.centerCorrectedTakeId = take.id;
  if ($("centerCorrectedPreviewBox")) $("centerCorrectedPreviewBox").classList.remove("hidden");
  const url = `/api/projects/${state.project.id}/outputs/${encodeURIComponent(srcName)}`;
  const video = $("centerCorrectedVideo");
  if (video) {
    if (video.getAttribute("data-src-url") !== url) {
      video.src = url;
      video.setAttribute("data-src-url", url);
    }
    video.classList.add("visible");
  }
  if ($("centerCorrectedPlaceholder")) $("centerCorrectedPlaceholder").classList.add("hidden");
  if ($("genHeadCorrectedBadge")) {
    $("genHeadCorrectedBadge").addEventListener("click", () => {
      if (state.genTab !== "standard") setGenTab("standard");
      const sec = $("centerCorrectedSection");
      if (sec) sec.scrollIntoView({ behavior: "smooth", block: "center" });
    });
  }
  if ($("btnCenterCorrectedPopup")) {
    $("btnCenterCorrectedPopup").classList.remove("hidden");
    $("btnCenterCorrectedPopup").dataset.takeId = take.id;
  }
  const cut = getSelectedCutRecord();
  const isAdopted = !!(cut && cut.active_take_id === take.id);
  const label = (take.prompt || "").trim() || `Cut #${take.cut_number}`;
  if ($("centerCorrectedMeta")) {
    $("centerCorrectedMeta").textContent = `${isAdopted ? "★ 採用中 · " : ""}${label} (${take.width}×${take.height} · ${take.aligned_frames}f@${take.fps}fps)`;
    $("centerCorrectedMeta").className = isAdopted ? "badge badge-ok" : "badge badge-accent";
  }
  const dlBar = $("centerCorrectedDlBar");
  if (dlBar) {
    dlBar.innerHTML = "";
    dlBar.classList.remove("hidden");
    if (take.video_preview) {
      const u = `/api/projects/${state.project.id}/outputs/${encodeURIComponent(take.video_preview)}?download=1&name=${encodeURIComponent(`cut${take.cut_number}_corrected_preview.mp4`)}`;
      dlBar.innerHTML += `<a class="btn btn-xs btn-accent" href="${u}">⬇ プレビュー (MP4)</a>`;
    }
    if (take.video_master) {
      const u = `/api/projects/${state.project.id}/outputs/${encodeURIComponent(take.video_master)}?download=1&name=${encodeURIComponent(`cut${take.cut_number}_corrected_master.mp4`)}`;
      dlBar.innerHTML += `<a class="btn btn-xs" href="${u}">⬇ 原本動画</a>`;
    }
  }
  document.querySelectorAll(".corrected-item").forEach((el) => {
    el.classList.toggle("is-selected", el.dataset.takeId === take.id);
  });
}

async function setCutActiveTake(cutId, takeId, toastMsg) {
  if (!state.project || !cutId) return;
  try {
    await api(`/api/projects/${state.project.id}/cuts/${cutId}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ active_take_id: takeId }),
    });
    await loadProject(state.project.id, { preserveForm: true });
    const cut = getSelectedCutRecord();
    const selTake = cut ? resolveCutSelectedTake(cut) : null;
    if (selTake) playTake(selTake);
    if (toastMsg) showToast(toastMsg, 3500);
  } catch (e) {
    showToast(`採用動画の更新失敗: ${e.message}`, 4500);
  }
}

function renderCenterCorrectedPanel() {
  const cut = getSelectedCutRecord();
  const takes = (state.project && state.project.takes) || [];
  const cutTakes = cut
    ? takes.filter((x) => x.cut_id === cut.id && x.status === "done" && (x.video_preview || x.video_master)).reverse()
    : [];
  const upTakes = cutTakes.filter((x) => isUploadedTake(x));
  const genTakes = cutTakes.filter((x) => !isUploadedTake(x));
  const activeTake = cut ? resolveCutSelectedTake(cut) : null;
  const isUploadedAdopted = isUploadedTake(activeTake);

  // Update center "生成設定" header badge when a corrected video is adopted for the selected cut
  const headBadge = $("genHeadCorrectedBadge");
  if (headBadge) {
    headBadge.classList.toggle("hidden", !isUploadedAdopted);
  }

  // Update header & adopt selector inside Center Corrected section
  const cutLbl = $("centerCorrectedCutLabel");
  if (cutLbl) {
    cutLbl.textContent = cut ? `#${cut.number} ${cut.name || "Cut " + cut.number}` : "カット未選択";
  }
  const stBadge = $("centerCorrectedStatusBadge");
  if (stBadge) {
    if (!cut) {
      stBadge.textContent = "カット未選択";
      stBadge.className = "badge badge-muted";
    } else if (isUploadedAdopted) {
      stBadge.textContent = `補正動画 採用中 (${upTakes.length}本)`;
      stBadge.className = "badge badge-ok";
    } else if (upTakes.length > 0) {
      stBadge.textContent = `補正動画 ${upTakes.length}本（未採用）`;
      stBadge.className = "badge badge-accent";
    } else {
      stBadge.textContent = "補正動画なし";
      stBadge.className = "badge badge-muted";
    }
  }

  const adoptSel = $("centerAdoptTakeSelect");
  if (adoptSel) {
    adoptSel.innerHTML = "";
    if (!cutTakes.length) {
      const opt = document.createElement("option");
      opt.value = "";
      opt.textContent = "完了済み動画なし";
      adoptSel.appendChild(opt);
      adoptSel.disabled = true;
    } else {
      adoptSel.disabled = false;
      for (const tk of cutTakes) {
        const opt = document.createElement("option");
        opt.value = tk.id;
        const kind = isUploadedTake(tk) ? "[補正動画]" : "[生成動画]";
        const desc = isUploadedTake(tk)
          ? (tk.prompt || "").trim() || fmtDate(tk.created_at)
          : `${fmtDate(tk.created_at)} · ${tk.resolved_model} · seed:${tk.seed}`;
        opt.textContent = `${kind} ${desc}`;
        adoptSel.appendChild(opt);
      }
      if (activeTake && [...adoptSel.options].some((o) => o.value === activeTake.id)) {
        adoptSel.value = activeTake.id;
      }
    }
  }

  const listEl = $("centerCorrectedList");
  if (!listEl) return;
  listEl.innerHTML = "";

  if (!cut) {
    listEl.innerHTML = `<div class="hint">左ペインでカットを選択してください。</div>`;
    clearCenterCorrectedPreview();
    return;
  }

  if (!upTakes.length) {
    listEl.innerHTML = "";
    clearCenterCorrectedPreview();
    return;
  }

  for (const tk of upTakes) {
    const isAct = !!(activeTake && activeTake.id === tk.id);
    const thumbUrl = tk.thumb
      ? `/api/projects/${state.project.id}/outputs/${encodeURIComponent(tk.thumb)}`
      : "";
    const title = (tk.prompt || "").trim() || `補正動画 (${fmtDate(tk.created_at)})`;
    const item = document.createElement("div");
    item.className = "corrected-item" + (isAct ? " is-adopted" : "") + (state.centerCorrectedTakeId === tk.id ? " is-selected" : "");
    item.dataset.takeId = tk.id;
    item.innerHTML = `
      ${thumbUrl ? `<img class="corrected-item-thumb" src="${thumbUrl}" alt="thumb" />` : `<div class="corrected-item-thumb"></div>`}
      <div class="corrected-item-body">
        <div class="corrected-item-top">
          <label class="cut-adopt-toggle" title="${escapeHtml(t("upload_take_auto_adopt_tip"))}">
            <input type="checkbox" data-cact="adopt" ${isAct ? "checked" : ""} />
            <span>${escapeHtml(t("cut_adopt_label"))}</span>
          </label>
          <span class="cut-uploaded-badge">${escapeHtml(t("cut_uploaded_badge"))}</span>
          <span class="corrected-item-title" title="${escapeHtml(title)}">${escapeHtml(title)}</span>
        </div>
        <div class="corrected-item-meta">${fmtDate(tk.created_at)} | ${tk.width}×${tk.height} | ${tk.aligned_frames}f@${tk.fps}fps</div>
        <div class="corrected-item-actions">
          <button type="button" class="btn btn-xs" data-cact="preview">▶ プレビュー</button>
          <button type="button" class="btn btn-xs" data-cact="popup">${escapeHtml(t("btn_popup_play"))}</button>
          ${isAct ? `<span class="badge badge-ok">🔒 採用中</span>` : `<button type="button" class="btn btn-xs btn-danger" data-cact="del">🗑 削除</button>`}
        </div>
      </div>
    `;
    item.addEventListener("click", (e) => {
      if (e.target.closest("button, input, label, a")) return;
      playCenterCorrectedTake(tk);
      playTake(tk);
    });
    item.querySelector('[data-cact="preview"]').addEventListener("click", (e) => {
      e.stopPropagation();
      playCenterCorrectedTake(tk);
      playTake(tk);
    });
    item.querySelector('[data-cact="popup"]').addEventListener("click", (e) => {
      e.stopPropagation();
      openTakeVideoPopup(tk);
    });
    item.querySelector('[data-cact="adopt"]').addEventListener("change", async (e) => {
      e.stopPropagation();
      const checked = e.target.checked;
      if (checked) {
        await setCutActiveTake(cut.id, tk.id, `Cut #${cut.number} の採用動画を補正動画に変更しました`);
      } else {
        const fallback = genTakes[0] || upTakes.find((x) => x.id !== tk.id) || null;
        if (!fallback) {
          e.target.checked = true;
          showToast("このカットには他に切り替え可能な生成動画がありません", 3500);
          return;
        }
        await setCutActiveTake(
          cut.id,
          fallback.id,
          isUploadedTake(fallback)
            ? `Cut #${cut.number} の採用を別の補正動画へ切り替えました`
            : `Cut #${cut.number} の採用を生成動画へ戻しました`
        );
      }
    });
    const delBtn = item.querySelector('[data-cact="del"]');
    if (delBtn) {
      delBtn.addEventListener("click", async (e) => {
        e.stopPropagation();
        const ok = await showConfirmDialog({
          title: "補正動画の削除",
          message: `補正動画「${title}」を削除しますか？`,
          detail: "サーバー上の動画ファイルも削除されます。",
          confirmText: t("dlg_delete_btn"),
          danger: true,
        });
        if (!ok) return;
        try {
          await api(`/api/projects/${state.project.id}/takes/delete`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ take_ids: [tk.id] }),
          });
          if (state.centerCorrectedTakeId === tk.id) state.centerCorrectedTakeId = null;
          await loadProject(state.project.id, { preserveForm: true });
          showToast("補正動画を削除しました", 2500);
        } catch (err) {
          showToast(`削除失敗: ${err.message}`, 4500);
        }
      });
    }
    listEl.appendChild(item);
  }

  const currentPreview =
    upTakes.find((x) => x.id === state.centerCorrectedTakeId) ||
    (isUploadedAdopted ? activeTake : null) ||
    upTakes[0];
  playCenterCorrectedTake(currentPreview);
}

async function uploadFileForCwWindow(winIdx, kind, files) {
  if (!state.project || !files || !files.length) return;
  while (state.cwWindows.length <= winIdx) {
    state.cwWindows.push({ prompt: "", ref_images: [], ref_videos: [] });
  }
  const slotKey = kind === "ref_video" ? "ref_videos" : "ref_images";
  const maxItems = kind === "ref_video" ? 3 : 9;
  for (const file of files) {
    try {
      const res = await api(`/api/projects/${state.project.id}/assets`, {
        method: "POST",
        headers: {
          "Content-Type": "application/octet-stream",
          "X-Filename": encodeURIComponent(file.name || "upload.bin"),
          "X-Kind": kind,
        },
        body: file,
      });
      if (res && res.asset && res.asset.id) {
        if (!state.project.assets) state.project.assets = {};
        state.project.assets[res.asset.id] = res.asset;
        if (!state.cwWindows[winIdx][slotKey].includes(res.asset.id) && state.cwWindows[winIdx][slotKey].length < maxItems) {
          state.cwWindows[winIdx][slotKey].push(res.asset.id);
        }
      }
    } catch (e) {
      showToast(`アップロード失敗: ${e.message}`, 4500);
    }
  }
  renderCwWindowsEditor();
  schedulePlanPreview();
  scheduleSaveCutSettings();
}

function renderCwWindowsEditor() {
  const wrap = $("cwWindowsEditor");
  if (!wrap) return;
  const specs = computeCwWindowSpecs();
  const mode = $("mCwMode") ? $("mCwMode").value : "off";
  if (mode === "off") {
    wrap.innerHTML = `<div class="hint">Context Windows を「自動」または「ON」にするか、上の長尺プリセットを選ぶとウィンドウ別設定が表示されます。</div>`;
    return;
  }
  while (state.cwWindows.length < specs.length) {
    state.cwWindows.push({ prompt: "", ref_images: [], ref_videos: [] });
  }
  const assetMap = (state.project && state.project.assets) || {};
  const allImages = Object.values(assetMap).filter((a) => a && (a.kind === "ref_image" || a.kind === "keyframe" || /^(png|jpe?g|webp|bmp)$/i.test(a.ext || "")));
  const allVideos = Object.values(assetMap).filter((a) => a && (a.kind === "ref_video" || /^(mp4|mov|webm|mkv)$/i.test(a.ext || "")));

  wrap.innerHTML = "";
  for (const sp of specs) {
    const wi = sp.idx;
    const wData = state.cwWindows[wi] || { prompt: "", ref_images: [], ref_videos: [] };
    const card = document.createElement("div");
    card.className = "cw-win-card";
    card.innerHTML = `
      <div class="cw-win-card-head">
        <strong>Window ${wi + 1}</strong>
        <span class="badge">${sp.f_start}..${sp.f_end}f (${sp.t0.toFixed(1)}s - ${sp.t1.toFixed(1)}s)</span>
      </div>
      <div class="field" style="margin-bottom:4px">
        <textarea class="cw-win-prompt" rows="2" placeholder="Window ${wi + 1} 専用プロンプト（空欄時は通常タブのプロンプトを使用）">${escapeHtml(wData.prompt || "")}</textarea>
      </div>
      <div class="cw-win-media-row">
        <div class="cw-win-slot" data-cw-slot="ref_images">
          <div class="cw-win-slot-head">
            <span>参照画像 (${(wData.ref_images || []).length}/9)</span>
            <div class="inline-controls">
              <select class="select-xs cw-pick-img" style="max-width:110px">
                <option value="">＋既存画像</option>
                ${allImages.map((a) => `<option value="${escapeHtml(a.id)}">${escapeHtml(a.orig_name || a.id.slice(0, 8))}</option>`).join("")}
              </select>
              <label class="btn btn-xs">＋追加<input type="file" accept="image/*" multiple class="hidden-file cw-up-img" /></label>
            </div>
          </div>
          <div class="cw-win-chips cw-img-chips"></div>
        </div>
        <div class="cw-win-slot" data-cw-slot="ref_videos">
          <div class="cw-win-slot-head">
            <span>参照動画 (${(wData.ref_videos || []).length}/3・空=自動スライス)</span>
            <div class="inline-controls">
              <select class="select-xs cw-pick-vid" style="max-width:110px">
                <option value="">＋既存動画</option>
                ${allVideos.map((a) => `<option value="${escapeHtml(a.id)}">${escapeHtml(a.orig_name || a.id.slice(0, 8))}</option>`).join("")}
              </select>
              <label class="btn btn-xs">＋追加<input type="file" accept="video/*" class="hidden-file cw-up-vid" /></label>
            </div>
          </div>
          <div class="cw-win-chips cw-vid-chips"></div>
        </div>
      </div>
    `;

    // Prompt listener
    const pTa = card.querySelector(".cw-win-prompt");
    pTa.addEventListener("input", () => {
      state.cwWindows[wi].prompt = pTa.value;
    });
    pTa.addEventListener("change", () => {
      state.cwWindows[wi].prompt = pTa.value;
      schedulePlanPreview();
      scheduleSaveCutSettings();
    });

    // Render chips helper
    const renderChips = (container, listKey, isImg) => {
      container.innerHTML = "";
      const ids = state.cwWindows[wi][listKey] || [];
      if (!ids.length) {
        container.innerHTML = `<span class="hint" style="margin:0;font-size:10.5px">${isImg ? "未設定（通常タブを引き継ぎ）" : "未設定（通常タブ動画を自動スライス）"}</span>`;
        return;
      }
      ids.forEach((aid, idx) => {
        const meta = assetMap[aid];
        const name = (meta && meta.orig_name) || aid.slice(0, 8);
        const chip = document.createElement("span");
        chip.className = "cw-win-chip";
        const thumb = isImg && state.project ? `<img src="/api/projects/${state.project.id}/assets/${aid}" alt="" />` : "";
        chip.innerHTML = `${thumb}<span class="chip-name" title="${escapeHtml(name)}">${escapeHtml(name)}</span><button type="button" class="btn btn-xs" style="padding:0 4px">×</button>`;
        chip.querySelector("button").addEventListener("click", () => {
          state.cwWindows[wi][listKey].splice(idx, 1);
          renderCwWindowsEditor();
          schedulePlanPreview();
          scheduleSaveCutSettings();
        });
        container.appendChild(chip);
      });
    };
    renderChips(card.querySelector(".cw-img-chips"), "ref_images", true);
    renderChips(card.querySelector(".cw-vid-chips"), "ref_videos", false);

    // Pick existing image/video
    card.querySelector(".cw-pick-img").addEventListener("change", (e) => {
      const aid = e.target.value;
      e.target.value = "";
      if (aid && !state.cwWindows[wi].ref_images.includes(aid) && state.cwWindows[wi].ref_images.length < 9) {
        state.cwWindows[wi].ref_images.push(aid);
        renderCwWindowsEditor();
        schedulePlanPreview();
        scheduleSaveCutSettings();
      }
    });
    card.querySelector(".cw-pick-vid").addEventListener("change", (e) => {
      const aid = e.target.value;
      e.target.value = "";
      if (aid && !state.cwWindows[wi].ref_videos.includes(aid) && state.cwWindows[wi].ref_videos.length < 3) {
        state.cwWindows[wi].ref_videos.push(aid);
        renderCwWindowsEditor();
        schedulePlanPreview();
        scheduleSaveCutSettings();
      }
    });

    // File uploads
    card.querySelector(".cw-up-img").addEventListener("change", async (e) => {
      const files = [...e.target.files];
      e.target.value = "";
      await uploadFileForCwWindow(wi, "ref_image", files);
    });
    card.querySelector(".cw-up-vid").addEventListener("change", async (e) => {
      const files = [...e.target.files];
      e.target.value = "";
      await uploadFileForCwWindow(wi, "ref_video", files);
    });

    // Drag & Drop per slot
    card.querySelectorAll(".cw-win-slot").forEach((slotEl) => {
      const isVid = slotEl.dataset.cwSlot === "ref_videos";
      slotEl.addEventListener("dragover", (e) => {
        e.preventDefault();
        slotEl.classList.add("drag-over");
      });
      slotEl.addEventListener("dragleave", () => slotEl.classList.remove("drag-over"));
      slotEl.addEventListener("drop", async (e) => {
        e.preventDefault();
        slotEl.classList.remove("drag-over");
        const files = [...(e.dataTransfer && e.dataTransfer.files ? e.dataTransfer.files : [])];
        if (files.length) {
          await uploadFileForCwWindow(wi, isVid ? "ref_video" : "ref_image", files);
        }
      });
    });

    wrap.appendChild(card);
  }
}

function syncContextWindowsUi() {
  const mode = $("mCwMode") ? $("mCwMode").value : "off";
  const enabled = mode !== "off";
  if ($("framesInput")) {
    $("framesInput").max = enabled ? "1569" : "362";
  }
  if ($("secondsInput")) {
    $("secondsInput").max = enabled ? "66.0" : "15.0";
  }
  const fps = Math.max(8, Math.min(60, Number($("fpsInput") && $("fpsInput").value) || 24));
  const aligned = currentAlignedFrames();
  const specs = computeCwWindowSpecs();
  const nWin = specs.length;
  if ($("cwWindowHint")) {
    if (!enabled) {
      $("cwWindowHint").textContent = `最大 362f (${(362 / fps).toFixed(1)}s)`;
    } else {
      $("cwWindowHint").textContent =
        nWin > 1
          ? `CW ${nWin}窓 (${aligned}f / ${(aligned / fps).toFixed(1)}s)`
          : `最大 1569f (現在 ${aligned}f・1窓)`;
    }
  }
  if ($("genTabCwBadge")) {
    const b = $("genTabCwBadge");
    if (!enabled) {
      b.textContent = "OFF";
      b.className = "badge badge-muted";
    } else {
      b.textContent = nWin > 1 ? `ON · ${nWin}窓` : `${mode.toUpperCase()}`;
      b.className = "badge badge-accent";
    }
  }
  if (state.genTab === "cw") {
    renderCwWindowsEditor();
  }
}

function syncGuideVideoBanner() {
  const tid = (state.guideVideoTakeId || "").trim();
  const banner = $("guideVideoBanner");
  const txt = $("guideVideoText");
  const btn = $("btnGuideVideoPrevCut");
  if (btn) btn.classList.toggle("active", !!tid);
  if (!banner || !txt) return;
  if (!tid) {
    banner.classList.add("hidden");
    txt.textContent = "";
    return;
  }
  const takes = (state.project && state.project.takes) || [];
  const tRec = takes.find((x) => x.id === tid);
  const fCount = Math.max(5, Math.min(124, parseInt($("mGuideVideoFrames") && $("mGuideVideoFrames").value, 10) || 22));
  const label = tRec
    ? `Cut ${tRec.cut_number}${tRec.cut_name ? ` (${tRec.cut_name})` : ""} / ${tid}`
    : tid;
  txt.textContent = `🎬 末尾${fCount}f 動+音アンカー: ${label}`;
  banner.classList.remove("hidden");
}

function getWidthHeight() {
  const preset = $("resPreset").value;
  if (preset !== "custom") {
    const [w, h] = preset.split("x").map(Number);
    return { width: w, height: h };
  }
  return {
    width: Math.max(256, Math.round((Number($("widthInput").value) || 1280) / 32) * 32),
    height: Math.max(256, Math.round((Number($("heightInput").value) || 704) / 32) * 32),
  };
}

function currentAlignedFrames() {
  const fps = Math.max(8, Math.min(60, Number($("fpsInput").value) || 24));
  let raw = 124;
  if (state.durationMode === "seconds") {
    const sec = Math.max(0.2, Number($("secondsInput").value) || 5.0);
    raw = Math.round(sec * fps);
  } else {
    raw = Math.max(5, Number($("framesInput").value) || 124);
  }
  return Math.min(currentMaxFrames(), alignFrames(raw));
}

function defaultDisabledMaterials() {
  return {
    first_key: false,
    last_key: false,
    keys: [],
    ref_images: [],
    ref_videos: [],
  };
}

function normalizeDisabledMaterials(raw, assets = null) {
  const base = defaultDisabledMaterials();
  if (!raw || typeof raw !== "object") return base;
  const a = assets || state.assets || {};
  base.first_key = !!(raw.first_key && a.first_key);
  base.last_key = !!(raw.last_key && a.last_key);
  const keyFrames = new Set((a.keys || []).map((k) => Number(k.frame_idx)));
  base.keys = [...new Set((raw.keys || []).map(Number).filter((n) => Number.isInteger(n) && n >= 0 && (!assets || keyFrames.has(n))))].sort((x, y) => x - y);
  const imgLen = (a.ref_images || []).length;
  base.ref_images = [...new Set((raw.ref_images || []).map(Number).filter((n) => Number.isInteger(n) && n >= 0 && (!assets || n < imgLen)))].sort((x, y) => x - y);
  const vidLen = (a.ref_videos || []).length;
  base.ref_videos = [...new Set((raw.ref_videos || []).map(Number).filter((n) => Number.isInteger(n) && n >= 0 && (!assets || n < vidLen)))].sort((x, y) => x - y);
  return base;
}

function getActiveAssetsForGeneration() {
  const a = state.assets || {};
  const dm = normalizeDisabledMaterials(state.disabledMaterials, a);
  const disKeys = new Set(dm.keys);
  const disImgs = new Set(dm.ref_images);
  const disVids = new Set(dm.ref_videos);
  return {
    first_key: dm.first_key ? null : a.first_key || null,
    last_key: dm.last_key ? null : a.last_key || null,
    keys: normalizeKeysList(a.keys).filter((k) => !disKeys.has(k.frame_idx)),
    ref_images: (a.ref_images || []).filter((_, i) => !disImgs.has(i)),
    ref_videos: (a.ref_videos || []).filter((_, i) => !disVids.has(i)),
    audio: a.audio || null,
    ref_audios: [...(a.ref_audios || [])],
  };
}

function normalizeKeysList(rawKeys, assetMap = null) {
  const byFrame = new Map();
  for (const item of rawKeys || []) {
    if (!item || typeof item !== "object") continue;
    const aid = item.asset || item.asset_id;
    const fIdx = Number(item.frame_idx);
    if (!aid || !Number.isInteger(fIdx) || fIdx < 0) continue;
    if (assetMap && !assetMap[aid]) continue;
    const strVal = Number(item.strength);
    const strength = Number.isFinite(strVal) ? Math.max(0, Math.min(2, strVal)) : 1.0;
    byFrame.set(fIdx, { asset: String(aid), frame_idx: fIdx, strength });
  }
  return [...byFrame.values()].sort((a, b) => a.frame_idx - b.frame_idx);
}

function updateDurationDisplay() {
  const fps = Math.max(8, Math.min(60, Number($("fpsInput").value) || 24));
  const aligned = currentAlignedFrames();
  const realSec = (aligned / fps).toFixed(2);
  $("alignedDurationInfo").textContent = `${aligned}f / ${realSec}s`;
  const keyInp = $("addKeyFrameIdx");
  if (keyInp) {
    keyInp.max = String(Math.max(0, aligned - 1));
  }
  if (state.project && state.assets && state.assets.keys && state.assets.keys.length) {
    renderMaterialSlots();
  }
  syncContextWindowsUi();
}

function renderEngineStatus() {
  const sys = state.system;
  if (!sys) return;
  const stEl = $("engineStatus");
  if (sys.h3rust_found) {
    stEl.textContent = t("engine_ok");
    stEl.className = "badge badge-ok";
  } else {
    stEl.textContent = t("engine_missing");
    stEl.className = "badge badge-err";
  }
}

function renderSystemPromptOptions() {
  const sys = state.system;
  if (!sys) return;
  const spSel = $("sysPromptSelect");
  const prev = spSel.value;
  spSel.innerHTML = "";
  for (const p of sys.system_prompts || []) {
    const opt = document.createElement("option");
    opt.value = p.id;
    const i18nKey = `sys_preset_${p.id}`;
    const localized = t(i18nKey);
    opt.textContent = localized !== i18nKey ? localized : p.label;
    opt.dataset.text = p.text;
    spSel.appendChild(opt);
  }
  if (prev && [...spSel.options].some((o) => o.value === prev)) {
    spSel.value = prev;
  }
}

function ensureSelectOption(sel, value, fallback) {
  const v = value !== undefined && value !== null ? String(value).trim() : "";
  if (!v) {
    sel.value = fallback;
    return;
  }
  if (![...sel.options].some((o) => o.value === v)) {
    const opt = document.createElement("option");
    opt.value = v;
    opt.textContent = v + t("m_missing_local_suffix");
    opt.dataset.missingLocal = "1";
    sel.appendChild(opt);
  }
  sel.value = v;
}

function renderManualModelAndLoraOptions() {
  const sys = state.system;
  if (!sys) return;
  const mModel = $("mModel");
  const prevModel = mModel.value;
  const baseModels = [
    ["auto", t("m_auto")],
    ["ref2va", "ref2va (INT8)"],
    ["ref2va-w6a8", "ref2va-w6a8 (W6A8)"],
    ["fl2va", "fl2va (INT8)"],
    ["fl2va-w6a8", "fl2va-w6a8 (W6A8)"],
  ];
  mModel.innerHTML = "";
  for (const [v, lbl] of baseModels) {
    const opt = document.createElement("option");
    opt.value = v;
    opt.textContent = lbl;
    mModel.appendChild(opt);
  }
  for (const f of (sys.models && sys.models.diffusion_files) || []) {
    const opt = document.createElement("option");
    opt.value = f;
    opt.textContent = f;
    mModel.appendChild(opt);
  }
  ensureSelectOption(mModel, prevModel || "auto", "auto");

  const loraFiles = (sys.models && sys.models.lora_files) || [];
  const mLora = $("mLora");
  const prevLora = mLora.value;
  mLora.innerHTML = `<option value="auto">${escapeHtml(t("m_auto"))}</option><option value="none">${escapeHtml(t("m_none"))}</option>`;
  for (const f of loraFiles) {
    const opt = document.createElement("option");
    opt.value = f;
    opt.textContent = f;
    mLora.appendChild(opt);
  }
  ensureSelectOption(mLora, prevLora || "auto", "auto");

  const mExtraLora = $("mExtraLora");
  if (mExtraLora) {
    const prevExtra = mExtraLora.value;
    mExtraLora.innerHTML = `<option value="none">${escapeHtml(t("m_none"))}</option>`;
    for (const f of loraFiles) {
      const opt = document.createElement("option");
      opt.value = f;
      opt.textContent = f;
      mExtraLora.appendChild(opt);
    }
    ensureSelectOption(mExtraLora, prevExtra || "none", "none");
  }
}

function renderProjectOptions() {
  const sel = $("projectSelect");
  const prev = sel.value;
  sel.innerHTML = "";
  for (const p of state.projects || []) {
    const opt = document.createElement("option");
    opt.value = p.id;
    opt.textContent = t("proj_opt_fmt", {
      name: p.name,
      cuts: p.cut_count,
      takes: p.take_count,
    });
    sel.appendChild(opt);
  }
  if (prev && [...sel.options].some((o) => o.value === prev)) {
    sel.value = prev;
  }
}

function syncLangMenuUI() {
  const lang = window.H3I18N ? window.H3I18N.getLang() : "ja";
  document.querySelectorAll(".lang-option").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.lang === lang);
  });
}

function refreshLocalizedUI() {
  if (window.H3I18N) window.H3I18N.applyDomI18n();
  syncLangMenuUI();
  renderEngineStatus();
  renderSystemPromptOptions();
  renderManualModelAndLoraOptions();
  if (state.system && state.system.gpus) {
    renderGpuSelect(state.system.gpus);
  }
  renderProjectOptions();
  updateWorkerResidencyUI(state.worker);
  refreshEnhancerStatusBadge();
  renderCuts();
  renderRenders();
  renderHistoryFilter();
  renderHistory();
  renderMaterialSlots();
  updateAdjacentKeyframeButtons();
  renderQueueUI();
  schedulePlanPreview();
}

function populateSystemUI() {
  const sys = state.system;
  renderEngineStatus();
  renderGpuSelect(sys.gpus || []);
  renderSystemPromptOptions();
  renderManualModelAndLoraOptions();

  if (sys.enhancer) {
    state.enhancer = sys.enhancer;
    $("autoEnhanceCheck").checked = !!(sys.enhancer.configured && sys.enhancer.enabled_by_default);
    if (sys.enhancer.default_style) {
      $("enhanceStyleSelect").value = sys.enhancer.default_style;
    }
    populateEnhancerForm(sys.enhancer);
    refreshEnhancerStatusBadge();
  }

  const savedGlobal = localStorage.getItem("h3rust_keep_model");
  state.workers = Array.isArray(sys.workers) ? sys.workers : sys.worker && sys.worker.alive ? [sys.worker] : [];
  for (const w of state.workers) {
    if (w && w.alive) {
      const k = normalizeGpuKey(w.gpu_pci_bus);
      state.keepModelByGpu[k] = true;
    }
  }
  const curBus = normalizeGpuKey($("gpuSelect").value);
  if (state.keepModelByGpu[curBus] === undefined) {
    const savedBus = localStorage.getItem(`h3rust_keep_model_${curBus}`);
    state.keepModelByGpu[curBus] = savedBus !== null ? savedBus === "1" : savedGlobal === "1";
  }
  $("keepModelCheck").checked = !!state.keepModelByGpu[curBus];
  updateWorkerResidencyUI(sys.worker || { alive: false, gpu_pci_bus: null, loaded_model: null }, sys.workers);
  syncRdna4FastForSelectedGpu();

  if (sys.queue) {
    applyQueueSnapshot(sys.queue, { skipCompletionEvents: true });
  }
  startQueueBackgroundPolling();
}

function normalizeGpuKey(bus) {
  const raw = String(bus || "").trim();
  if (!raw) return "auto";
  const at = raw.indexOf("@");
  if (at > 0) {
    return `${raw.slice(0, at).trim().toLowerCase()}@${raw.slice(at + 1).trim().toUpperCase()}`;
  }
  return raw.toUpperCase();
}

function formatGpuBusLabel(bus) {
  const key = normalizeGpuKey(bus);
  if (key === "auto") return "GPU (自動)";
  const found =
    state.system && Array.isArray(state.system.gpus)
      ? state.system.gpus.find((g) => normalizeGpuKey(g.pci_bus) === key)
      : null;
  if (found && found.is_remote) {
    const nlabel = found.remote_node_name || found.remote_node_id || "Remote";
    const rbus = found.remote_pci_bus || key;
    return `[${nlabel}] ${shortGpuName(found.name || "GPU")} (PCI ${rbus})`;
  }
  if (found && found.name) {
    return `${shortGpuName(found.name)} (PCI ${key})`;
  }
  return `PCI ${key}`;
}

function getLaneForGpu(bus) {
  const key = normalizeGpuKey(bus);
  const lanes = (state.queue && state.queue.lanes) || [];
  return lanes.find((l) => normalizeGpuKey(l.gpu_pci_bus) === key) || null;
}

function getWorkerForGpu(bus) {
  const key = normalizeGpuKey(bus);
  const lane = getLaneForGpu(key);
  if (lane && lane.worker) return lane.worker;
  const list = state.workers || [];
  const found = list.find((w) => w && w.alive && normalizeGpuKey(w.gpu_pci_bus) === key);
  if (found) return found;
  if (state.worker && state.worker.alive && normalizeGpuKey(state.worker.gpu_pci_bus) === key) {
    return state.worker;
  }
  return { alive: false, gpu_pci_bus: key === "auto" ? null : key, loaded_model: null };
}

function syncKeepModelForSelectedGpu() {
  const sel = $("gpuSelect");
  const chk = $("keepModelCheck");
  if (!sel || !chk) return;
  const key = normalizeGpuKey(sel.value);
  const w = getWorkerForGpu(key);
  if (w.alive) {
    state.keepModelByGpu[key] = true;
  } else if (state.keepModelByGpu[key] === undefined) {
    const savedBus = localStorage.getItem(`h3rust_keep_model_${key}`);
    const savedGlobal = localStorage.getItem("h3rust_keep_model");
    state.keepModelByGpu[key] = savedBus !== null ? savedBus === "1" : savedGlobal === "1";
  }
  chk.checked = !!state.keepModelByGpu[key];
  updateWorkerResidencyUI(state.worker, state.workers);
  syncRdna4FastForSelectedGpu();
}

function getSelectedGpuInfo() {
  const sel = $("gpuSelect");
  const bus = sel ? sel.value : "";
  if (!bus || !state.system || !Array.isArray(state.system.gpus)) return null;
  return state.system.gpus.find((g) => g.pci_bus === bus) || null;
}

function syncRdna4FastForSelectedGpu() {
  const wrap = $("rdna4FastWrap");
  const chk = $("rdna4FastCheck");
  if (!wrap || !chk) return;
  const g = getSelectedGpuInfo();
  const isRdna4 = !!(g && g.is_rdna4);
  wrap.classList.toggle("hidden", !isRdna4);
  if (!isRdna4) {
    chk.checked = false;
    return;
  }
  const key = normalizeGpuKey(g.pci_bus);
  if (state.rdna4FastByGpu[key] === undefined) {
    const saved = localStorage.getItem(`h3rust_rdna4_fast_${key}`);
    state.rdna4FastByGpu[key] = saved === "1";
  }
  chk.checked = !!state.rdna4FastByGpu[key];
}

function updateWorkerResidencyUI(worker, workersList = null) {
  if (worker) {
    state.worker = worker;
  }
  if (Array.isArray(workersList)) {
    state.workers = workersList;
  }
  const wrap = $("keepModelWrap");
  const dot = $("workerResidencyDot");
  const chk = $("keepModelCheck");
  if (!wrap || !dot || !chk) return;

  const curKey = normalizeGpuKey($("gpuSelect") ? $("gpuSelect").value : "");
  const curWorker = getWorkerForGpu(curKey);
  const lane = getLaneForGpu(curKey);
  const hasQueuedOrRunning = !!(lane && (lane.active_count || 0) > 0);

  // Prevent unchecking "keep model" while this GPU still has running or queued jobs
  const lockKeep = hasQueuedOrRunning && (chk.checked || curWorker.alive);
  chk.disabled = lockKeep;
  wrap.classList.toggle("is-locked", lockKeep);

  if (curWorker.alive) {
    const bus = curWorker.gpu_pci_bus || curKey;
    const mdl = curWorker.loaded_model || "MiniMax H3";
    wrap.classList.add("resident");
    dot.classList.remove("hidden");
    const tip = lockKeep
      ? `GPU PCI ${bus} に実行中またはキュー待機中のジョブがあるため解除できません（先にキューを取り消してください）`
      : t("keep_model_resident_tip", { bus, model: mdl });
    dot.title = tip;
    wrap.title = tip;
  } else {
    wrap.classList.remove("resident");
    dot.classList.add("hidden");
    wrap.title = lockKeep
      ? `GPU PCI ${curKey} に実行中またはキュー待機中のジョブがあるため変更できません（先にキューを取り消してください）`
      : t("keep_model_tip");
  }
}

async function unloadResidentWorker(reasonText = null, targetGpuBus = null) {
  try {
    const bus = targetGpuBus !== null ? targetGpuBus : $("gpuSelect").value || "";
    const res = await api("/api/worker/unload", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(bus ? { gpu_pci_bus: bus } : {}),
    });
    updateWorkerResidencyUI(res.worker, res.workers);
    if (res.gpus) {
      const selectedBus = $("gpuSelect").value;
      renderGpuSelect(res.gpus);
      if (selectedBus && [...$("gpuSelect").options].some((o) => o.value === selectedBus)) {
        $("gpuSelect").value = selectedBus;
      }
    }
    if (res.queue) {
      await applyQueueSnapshot(res.queue, { skipCompletionEvents: true });
    }
    if (res.unloaded) {
      const gpus = Array.isArray(res.unloaded_gpus) && res.unloaded_gpus.length
        ? res.unloaded_gpus.join(", ")
        : res.was_gpu || "";
      const busLabel = gpus ? ` (GPU PCI ${gpus})` : "";
      showToast(reasonText ? `${reasonText}${busLabel}` : `モデルをアンロードしました${busLabel}`);
    }
    return true;
  } catch (e) {
    showToast(`アンロード失敗: ${e.message}`, 4500);
    return false;
  }
}

async function refreshEnhancerStatusBadge() {
  const el = $("enhancerStatus");
  const ec = state.enhancer;
  if (!el || !ec) return;
  if (ec.provider === "gemini" || ec.provider === "anthropic") {
    const label = ec.provider === "gemini" ? "Gemini" : "Claude";
    if (ec.has_api_key) {
      el.textContent = t("enh_configured", { label });
      el.className = "badge badge-ok clickable-badge";
    } else {
      el.textContent = t("enh_need_key", { label });
      el.className = "badge badge-warn clickable-badge";
    }
    return;
  }
  el.textContent = t("enh_checking");
  el.className = "badge badge-muted clickable-badge";
  try {
    const res = await api("/api/enhancer/probe", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({}),
    });
    const models = res.models || [];
    const chosen = ec.model || models[0] || "";
    if (models.length > 0 || chosen) {
      const shortName = chosen.length > 24 ? chosen.slice(0, 22) + "…" : chosen;
      el.textContent = t("enh_connected", { model: shortName || "OK" });
      el.className = "badge badge-ok clickable-badge";
    } else {
      el.textContent = t("enh_connected_nomodel");
      el.className = "badge badge-warn clickable-badge";
    }
  } catch {
    if (ec.configured) {
      el.textContent = t("enh_disconnected");
      el.className = "badge badge-err clickable-badge";
    } else {
      el.textContent = t("enh_unconfigured");
      el.className = "badge badge-muted clickable-badge";
    }
  }
}

function currentEnhanceSourceKey() {
  const act = getActiveAssetsForGeneration();
  return JSON.stringify([
    $("promptText").value.trim(),
    $("negPromptText").value.trim(),
    $("enhanceStyleSelect").value,
    $("sysPromptText").value.trim(),
    act.first_key || "",
    act.last_key || "",
    act.keys || [],
    act.ref_images || [],
    act.ref_videos || [],
    act.audio || "",
    $("audioModeSelect").value || "auto",
  ]);
}

function enhanceSourceKeyFromTake(t) {
  if (!t) return "";
  const a = t.assets || {};
  return JSON.stringify([
    (t.prompt || "").trim(),
    (t.negative_prompt || "").trim(),
    t.enhance_style || "h3_enhance",
    (t.system_prompt || "").trim(),
    a.first_key || "",
    a.last_key || "",
    a.keys || [],
    a.ref_images || [],
    a.ref_videos || [],
    a.audio || "",
    t.audio_mode || "auto",
  ]);
}

function markEnhancedStale() {
  if (state.enhancedSourceKey && state.enhancedSourceKey !== currentEnhanceSourceKey()) {
    $("enhancedMetaBadge").textContent = "元の入力・参照を変更（生成時に再強化）";
    $("enhancedMetaBadge").className = "badge badge-warn";
  }
}

function setEnhancedDisplay(enPrompt, enNeg, metaLabel) {
  const box = $("enhancedResultBox");
  const p = (enPrompt || "").trim();
  const n = (enNeg || "").trim();
  $("enhancedPromptText").value = p;
  $("enhancedNegPromptText").value = n;
  if (p || n) {
    box.classList.remove("hidden");
    $("enhancedMetaBadge").textContent = metaLabel || "強化済";
    $("enhancedMetaBadge").className = "badge badge-accent";
  } else {
    box.classList.add("hidden");
  }
}

function loadEnhSysEditorFor(styleKey) {
  const ec = state.enhancer || {};
  const defs = ec.default_system_prompts || {};
  const defText = defs[styleKey] || "";
  const curText =
    state.enhDraftPrompts[styleKey] !== undefined
      ? state.enhDraftPrompts[styleKey]
      : (ec.custom_system_prompts && ec.custom_system_prompts[styleKey]) || defText;
  $("enhSysPromptEditor").value = curText;
  updateEnhSysBadge(styleKey, curText);
}

function updateEnhSysBadge(styleKey, curText) {
  const ec = state.enhancer || {};
  const defs = ec.default_system_prompts || {};
  const defText = (defs[styleKey] || "").trim();
  const isCustom = curText.trim().length > 0 && curText.trim() !== defText;
  const badge = $("enhSysStatusBadge");
  badge.textContent = isCustom ? "カスタム編集済" : "既定";
  badge.className = isCustom ? "badge badge-accent" : "badge badge-muted";
}

function populateEnhancerForm(ec) {
  if (!ec) return;
  $("enhProvider").value = ec.provider || "openai_compat";
  $("enhApiUrl").value = ec.api_url || "";
  $("enhModel").value = ec.model || "";
  $("enhTemp").value = ec.temperature !== undefined ? ec.temperature : 0.4;
  $("enhTopP").value = ec.top_p !== undefined && ec.top_p !== null ? ec.top_p : "";
  $("enhTopK").value = ec.top_k !== undefined && ec.top_k !== null ? ec.top_k : "";
  $("enhMaxTokens").value = ec.max_tokens !== undefined && ec.max_tokens !== null ? ec.max_tokens : 1536;
  $("enhTimeoutSec").value = ec.timeout_sec !== undefined && ec.timeout_sec !== null ? ec.timeout_sec : 180;
  $("enhVision").checked = !!ec.send_vision;
  $("enhThinking").checked = !!ec.enable_thinking;
  $("enhDefaultOn").checked = ec.configured ? !!ec.enabled_by_default : true;
  $("enhDefaultStyle").value = ec.default_style || "h3_enhance";
  $("enhApiKey").value = "";
  $("enhApiKey").placeholder = ec.has_api_key
    ? "API キー保存済み（変更時のみ入力）"
    : "ローカル LM Studio / Ollama は空欄でOK";
  state.enhDraftPrompts = { ...(ec.custom_system_prompts || {}) };
  const editStyle = $("enhanceStyleSelect").value || ec.default_style || "h3_enhance";
  $("enhEditStyleSelect").value = editStyle;
  loadEnhSysEditorFor(editStyle);
}

function renderGpuSelect(gpus) {
  const sel = $("gpuSelect");
  const prev = sel.value;
  sel.innerHTML = "";
  if (!gpus.length) {
    const opt = document.createElement("option");
    opt.value = "";
    opt.textContent = "GPU未検出 (自動)";
    sel.appendChild(opt);
    return;
  }
  // Pick first idle GPU by default if no previous selection
  let defaultBus = "";
  for (const g of gpus) {
    const opt = document.createElement("option");
    opt.value = g.pci_bus;
    const isOffline = g.online === false;
    if (isOffline) {
      opt.disabled = true;
      opt.textContent = t("gpu_remote_offline_fmt", {
        node: g.remote_node_name || g.remote_node_id || g.name || "Remote",
      });
    } else if (g.is_remote) {
      opt.textContent = t("gpu_remote_opt_fmt", {
        node: g.remote_node_name || g.remote_node_id || "Remote",
        bus: g.remote_pci_bus || g.pci_bus,
        name: g.name,
        free: g.free_gib,
        total: g.total_gib,
      });
    } else {
      opt.textContent = t("gpu_opt_fmt", {
        bus: g.pci_bus,
        name: g.name,
        free: g.free_gib,
        total: g.total_gib,
      });
    }
    sel.appendChild(opt);
    if (!defaultBus && !isOffline && !g.is_remote && (g.util_pct === 0 || g.util_pct === null) && g.free_gib >= 14.0) {
      defaultBus = g.pci_bus;
    }
  }
  const prevOpt = prev ? [...sel.options].find((o) => o.value === prev && !o.disabled) : null;
  if (prevOpt) {
    sel.value = prev;
  } else if (defaultBus) {
    sel.value = defaultBus;
  } else {
    const firstOnline = [...sel.options].find((o) => !o.disabled);
    if (firstOnline) sel.value = firstOnline.value;
  }
  syncRdna4FastForSelectedGpu();
}

async function loadProjects(selectId = null, opts = {}) {
  const data = await api("/api/projects");
  state.projects = data.projects || [];
  renderProjectOptions();
  const sel = $("projectSelect");
  const target = selectId || (state.project && state.project.id) || (state.projects[0] && state.projects[0].id);
  if (target) {
    sel.value = target;
    await loadProject(target, opts);
  }
}

async function loadProject(projectId, opts = {}) {
  const reqSeq = ++state.projectLoadSeq;
  const isSameProject = state.project && state.project.id === projectId;
  const fetched = await api(`/api/projects/${projectId}`);
  // A04: Discard stale responses if another project load started while awaiting
  if (reqSeq !== state.projectLoadSeq) return;
  state.project = fetched;
  const cuts = state.project.cuts || [];

  renderCuts();
  renderRenders();
  renderHistoryFilter();
  renderHistory();
  renderCenterCorrectedPanel();
  if (!(opts.preserveForm && isSameProject)) {
    updateRenderRangeDefaults();
  }
  renderQueueUI();

  if (opts.preserveForm && isSameProject) {
    if (state.selectedCutId && !cuts.some((c) => c.id === state.selectedCutId)) {
      state.selectedCutId = null;
    }
    renderCuts();
    renderCenterCorrectedPanel();
    renderMaterialSlots();
    updateAdjacentKeyframeButtons();
    schedulePlanPreview();
    return;
  }

  let targetCut = null;
  if (isSameProject && state.selectedCutId) {
    targetCut = cuts.find((c) => c.id === state.selectedCutId) || null;
  }
  if (!targetCut && state.project.last_selected_cut_id) {
    targetCut = cuts.find((c) => c.id === state.project.last_selected_cut_id) || null;
  }
  if (!targetCut) {
    const lsCutId = localStorage.getItem(`h3rust_last_cut_${projectId}`);
    if (lsCutId) {
      targetCut = cuts.find((c) => c.id === lsCutId) || null;
    }
  }
  if (!targetCut) {
    const savedCutNum = sessionStorage.getItem(`h3rust_cut_${projectId}`);
    if (savedCutNum !== null) {
      const n = parseInt(savedCutNum, 10);
      if (!Number.isNaN(n)) {
        targetCut = cuts.find((c) => c.number === n) || null;
      }
    }
  }
  if (!targetCut && cuts.length > 0) {
    const sorted = [...cuts].sort((a, b) => a.number - b.number);
    targetCut = sorted[0];
  }

  if (targetCut) {
    selectCut(targetCut, { skipSavePrev: true, skipPersistSelected: true });
  } else {
    state.selectedCutId = null;
    applyCutSettingsToForm(defaultCutSettings(), null);
    clearPreviewPlayer();
    renderCuts();
  }
}

function updateRenderRangeDefaults() {
  if (!state.project || !state.project.cuts.length) return;
  const nums = state.project.cuts.map((c) => c.number).sort((a, b) => a - b);
  $("renderStartCut").value = nums[0];
  $("renderEndCut").value = nums[nums.length - 1];
}

function renderCuts() {
  const list = $("cutsList");
  list.innerHTML = "";
  if (!state.project) return;
  const cuts = [...state.project.cuts].sort((a, b) => a.number - b.number);
  for (const c of cuts) {
    const takes = state.project.takes.filter((t) => t.cut_id === c.id && t.status === "done");
    const div = document.createElement("div");
    const isAdopted = c.adopted !== false;
    div.className = "cut-item" + (state.selectedCutId === c.id ? " active" : "") + (isAdopted ? "" : " is-unadopted");
    const linkInfo = c.link_source
      ? `<div class="cut-meta">${escapeHtml(
          t("cut_link_from", {
            num: c.link_source.source_cut_number,
            point: c.link_source.is_last_frame
              ? t("cut_link_last")
              : c.link_source.point_sec.toFixed(2) + "s",
          })
        )}</div>`
      : "";
    const sceneText = [c.scene_number ? `S${c.scene_number}` : "", c.scene_name || ""].filter(Boolean).join(" ");
    const sceneBadge = sceneText ? `<span class="scene-badge">${escapeHtml(sceneText)}</span>` : "";
    const reviewBadge = (c.review_notes || "").trim()
      ? `<span class="review-badge" title="指摘事項（取り直し理由）あり">⚠ 指摘</span>`
      : "";
    const selTake = resolveCutSelectedTake(c);
    const isUploadedAdopted = !!(
      selTake &&
      (selTake.resolved_model === "uploaded" || selTake.param_mode === "uploaded")
    );
    const uploadedBadge = isUploadedAdopted
      ? `<span class="cut-uploaded-badge" title="${escapeHtml(t("cut_uploaded_badge_tip"))}">${escapeHtml(t("cut_uploaded_badge"))}</span>`
      : "";
    div.innerHTML = `
      <div class="cut-item-top">
        <div class="cut-title-wrap">
          <label class="cut-adopt-toggle" title="${escapeHtml(t("cut_adopt_tip"))}">
            <input type="checkbox" data-act="adopt" ${isAdopted ? "checked" : ""} />
            <span>${escapeHtml(t("cut_adopt_label"))}</span>
          </label>
          <span class="cut-num-badge">#${c.number}</span>${uploadedBadge}
          <strong>${escapeHtml(c.name || "Cut " + c.number)}</strong>${sceneBadge}${reviewBadge}
        </div>
        <div class="cut-actions">
          <button class="btn btn-xs" data-act="details">${escapeHtml(t("cut_details_btn"))}</button>
          <button class="btn btn-xs btn-danger" data-act="del">×</button>
        </div>
      </div>
      <div class="cut-meta">${escapeHtml(t("cut_generated_count", { n: takes.length }))}${isAdopted ? "" : ` · ${escapeHtml(t("cut_unadopted_tag"))}`}</div>
      ${linkInfo}
    `;
    div.addEventListener("click", (e) => {
      if (e.target.closest("button") || e.target.closest(".cut-adopt-toggle")) return;
      selectCut(c);
    });
    div.querySelector('[data-act="adopt"]').addEventListener("change", async (e) => {
      const checked = e.target.checked;
      c.adopted = checked;
      div.classList.toggle("is-unadopted", !checked);
      try {
        const saved = await api(`/api/projects/${state.project.id}/cuts/${c.id}`, {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ adopted: checked }),
        });
        syncCutRevisionFromResponse(c, saved);
        renderCuts();
      } catch (err) {
        c.adopted = !checked;
        e.target.checked = !checked;
        div.classList.toggle("is-unadopted", checked);
        showToast(`採用状態の保存失敗: ${err.message}`, 4000);
      }
    });
    div.querySelector('[data-act="details"]').addEventListener("click", () => {
      openCutDetailsModal(c);
    });
    div.querySelector('[data-act="del"]').addEventListener("click", async () => {
      const ok = await showConfirmDialog({
        title: t("dlg_del_cut_title"),
        message: t("dlg_del_cut_msg", { num: c.number, name: c.name || `Cut ${c.number}` }),
        detail: t("dlg_del_cut_detail"),
        confirmText: t("dlg_delete_btn"),
        danger: true,
      });
      if (!ok) return;
      const wasSelected = state.selectedCutId === c.id;
      await api(`/api/projects/${state.project.id}/cuts/${c.id}`, { method: "DELETE" });
      if (wasSelected) state.selectedCutId = null;
      await loadProject(state.project.id, { preserveForm: !wasSelected });
    });
    list.appendChild(div);
  }
}

function defaultCutSettings() {
  const proj = state.project || {};
  const w = proj.default_width || 1280;
  const h = proj.default_height || 704;
  const fps = proj.default_fps || 24;
  const resStr = `${w}x${h}`;
  const resPreset = [...$("resPreset").options].some((o) => o.value === resStr) ? resStr : "custom";
  const ec = state.enhancer;
  return {
    width: w,
    height: h,
    res_preset: resPreset,
    duration_mode: "frames",
    frames: 124,
    duration_sec: +(124 / fps).toFixed(2),
    fps,
    seed: 3101,
    cfg: 1.0,
    system_prompt_id: "none",
    system_prompt: "",
    prompt: "",
    negative_prompt: "",
    auto_enhance: !!(ec && ec.configured && ec.enabled_by_default),
    enhance_style: (ec && ec.default_style) || "h3_enhance",
    enhanced_prompt: "",
    enhanced_negative_prompt: "",
    enhanced_source_key: null,
    param_mode: "auto",
    priority: "speed",
    audio_mode: "auto",
    manual_params: {
      model: "auto",
      lora: "auto",
      lora_strength: 1.0,
      lora_mode: "comfy",
      extra_lora: "none",
      extra_lora_strength: 1.0,
      extra_lora_mode: "comfy",
      preset: "express3",
      steps: 4,
      sampler: "euler",
      scheduler: "simple",
      attn: "dense-fp8-hq",
      previz_scale: 0.5,
      offload_layers: -1,
      sigmas: "",
      video_vae_int8: true,
      fl2va_mode: false,
      context_windows: "off",
      cw_length: 209,
      cw_overlap: 39,
      cw_carry: 22,
      cw_seq_steps: null,
      cw_prompts: [],
      cw_windows: [],
      guide_video_take_id: "",
      guide_video_frames: 22,
    },
    assets: {
      first_key: null,
      last_key: null,
      keys: [],
      ref_images: [],
      ref_videos: [],
      audio: null,
      ref_audios: [],
    },
    disabled_materials: defaultDisabledMaterials(),
    link_source: null,
    last_key_link_source: null,
  };
}

function settingsFromTake(t) {
  const def = defaultCutSettings();
  const w = t.width || def.width;
  const h = t.height || def.height;
  const resStr = `${w}x${h}`;
  const resPreset = [...$("resPreset").options].some((o) => o.value === resStr) ? resStr : "custom";
  const hasEnhanced = !!(t.enhanced_prompt || t.enhanced_negative_prompt);
  return {
    width: w,
    height: h,
    res_preset: resPreset,
    duration_mode: t.duration_mode || "frames",
    frames: t.frames || t.aligned_frames || 124,
    duration_sec: t.duration_sec || 5.0,
    fps: t.fps || 24,
    seed: t.seed !== undefined && t.seed !== null ? t.seed : 3101,
    cfg: t.cfg !== undefined && t.cfg !== null ? t.cfg : 1.0,
    system_prompt_id: t.system_prompt_id || "none",
    system_prompt: t.system_prompt || "",
    prompt: t.prompt || "",
    negative_prompt: t.negative_prompt || "",
    auto_enhance:
      t.auto_enhance !== undefined && t.auto_enhance !== null
        ? !!t.auto_enhance
        : hasEnhanced
          ? true
          : def.auto_enhance,
    enhance_style: t.enhance_style || def.enhance_style,
    enhanced_prompt: t.enhanced_prompt || "",
    enhanced_negative_prompt: t.enhanced_negative_prompt || "",
    enhanced_source_key: null,
    param_mode: t.param_mode || "auto",
    priority: t.priority || "speed",
    audio_mode: t.audio_mode || "auto",
    manual_params: {
      ...def.manual_params,
      ...(t.manual_params && typeof t.manual_params === "object" ? t.manual_params : {}),
    },
    assets: {
      first_key: (t.assets && t.assets.first_key) || null,
      last_key: (t.assets && t.assets.last_key) || null,
      keys: normalizeKeysList(t.assets && t.assets.keys),
      ref_images: [...((t.assets && t.assets.ref_images) || [])],
      ref_videos: [...((t.assets && t.assets.ref_videos) || [])],
      audio: (t.assets && t.assets.audio) || null,
      ref_audios: [...((t.assets && t.assets.ref_audios) || [])],
    },
    disabled_materials: defaultDisabledMaterials(),
    link_source: t.link_source ? { ...t.link_source } : null,
    last_key_link_source: t.last_key_link_source ? { ...t.last_key_link_source } : null,
  };
}

function collectCutSettingsFromForm() {
  const { width, height } = getWidthHeight();
  const priorityEl = document.querySelector('input[name="priority"]:checked');
  const offloadRaw = parseInt($("mOffload").value, 10);
  return {
    width,
    height,
    res_preset: $("resPreset").value || "1280x704",
    duration_mode: state.durationMode,
    frames: parseInt($("framesInput").value, 10) || 124,
    duration_sec: parseFloat($("secondsInput").value) || 5.0,
    fps: parseInt($("fpsInput").value, 10) || 24,
    seed: parseInt($("seedInput").value, 10) || 0,
    cfg: parseFloat($("cfgInput").value) || 1.0,
    system_prompt_id: $("sysPromptSelect").value || "none",
    system_prompt: $("sysPromptText").value || "",
    prompt: $("promptText").value || "",
    negative_prompt: $("negPromptText").value || "",
    auto_enhance: $("autoEnhanceCheck").checked,
    enhance_style: $("enhanceStyleSelect").value || "h3_enhance",
    enhanced_prompt: $("enhancedPromptText").value || "",
    enhanced_negative_prompt: $("enhancedNegPromptText").value || "",
    enhanced_source_key: state.enhancedSourceKey || null,
    param_mode: state.paramMode,
    priority: priorityEl ? priorityEl.value : "speed",
    audio_mode: $("audioModeSelect").value || "auto",
    manual_params: {
      model: $("mModel").value,
      lora: $("mLora").value,
      lora_strength: parseFloat($("mLoraStrength").value) || 1.0,
      lora_mode: $("mLoraMode").value,
      extra_lora: $("mExtraLora") ? $("mExtraLora").value : "none",
      extra_lora_strength: $("mExtraLoraStrength") ? (parseFloat($("mExtraLoraStrength").value) || 1.0) : 1.0,
      extra_lora_mode: $("mExtraLoraMode") ? $("mExtraLoraMode").value : "comfy",
      preset: $("mPreset").value,
      steps: parseInt($("mSteps").value, 10) || 4,
      sampler: $("mSampler").value,
      scheduler: $("mScheduler").value,
      attn: $("mAttn").value,
      previz_scale: parseFloat($("mPrevizScale").value) || 0.5,
      offload_layers: Number.isNaN(offloadRaw) ? -1 : offloadRaw,
      sigmas: $("mSigmas").value.trim(),
      video_vae_int8: $("mVaeInt8").checked,
      fl2va_mode: $("mFl2vaMode").checked,
      context_windows: $("mCwMode") ? $("mCwMode").value : "off",
      cw_length: $("mCwLength") ? (parseInt($("mCwLength").value, 10) || 209) : 209,
      cw_overlap: $("mCwOverlap") ? (parseInt($("mCwOverlap").value, 10) || 39) : 39,
      cw_carry: $("mCwCarry") ? (Number.isNaN(parseInt($("mCwCarry").value, 10)) ? 22 : parseInt($("mCwCarry").value, 10)) : 22,
      cw_seq_steps: $("mCwSeqSteps") && $("mCwSeqSteps").value.trim() !== "" ? parseInt($("mCwSeqSteps").value, 10) : null,
      cw_prompts: $("mCwPrompts") ? parseCwPromptsText($("mCwPrompts").value) : [],
      cw_windows: cleanCwWindowsForPayload(),
      guide_video_take_id: (state.guideVideoTakeId || "").trim(),
      guide_video_frames: $("mGuideVideoFrames") ? (parseInt($("mGuideVideoFrames").value, 10) || 22) : 22,
    },
    assets: {
      first_key: state.assets.first_key || null,
      last_key: state.assets.last_key || null,
      keys: normalizeKeysList(state.assets.keys),
      ref_images: [...(state.assets.ref_images || [])],
      ref_videos: [...(state.assets.ref_videos || [])],
      audio: state.assets.audio || null,
      ref_audios: [...(state.assets.ref_audios || [])],
    },
    disabled_materials: normalizeDisabledMaterials(state.disabledMaterials, state.assets),
    link_source: state.linkSource ? { ...state.linkSource } : null,
    last_key_link_source: state.lastKeyLinkSource ? { ...state.lastKeyLinkSource } : null,
  };
}

function applyManualParamsToForm(rawMp) {
  const def = defaultCutSettings();
  const mp = {
    ...def.manual_params,
    ...(rawMp && typeof rawMp === "object" ? rawMp : {}),
  };
  ensureSelectOption($("mModel"), mp.model || "auto", "auto");
  ensureSelectOption($("mLora"), mp.lora || "auto", "auto");
  $("mLoraStrength").value = mp.lora_strength !== undefined ? mp.lora_strength : 1.0;
  $("mLoraMode").value = mp.lora_mode || "comfy";
  if ($("mExtraLora")) {
    ensureSelectOption($("mExtraLora"), mp.extra_lora || "none", "none");
  }
  if ($("mExtraLoraStrength")) {
    $("mExtraLoraStrength").value = mp.extra_lora_strength !== undefined ? mp.extra_lora_strength : 1.0;
  }
  if ($("mExtraLoraMode")) {
    $("mExtraLoraMode").value = mp.extra_lora_mode || "comfy";
  }
  $("mPreset").value = mp.preset || "express3";
  $("mSteps").value = mp.steps || 4;
  $("mSampler").value = mp.sampler || "euler";
  $("mScheduler").value = mp.scheduler || "simple";
  $("mAttn").value = mp.attn || "dense-fp8-hq";
  const psVal = mp.previz_scale !== undefined ? Number(mp.previz_scale) : 0.5;
  const psOpt = [...$("mPrevizScale").options].find((o) => Math.abs(Number(o.value) - psVal) < 1e-6);
  $("mPrevizScale").value = psOpt ? psOpt.value : "0.5";
  $("mOffload").value = mp.offload_layers !== undefined ? mp.offload_layers : -1;
  $("mSigmas").value = mp.sigmas || "";
  $("mVaeInt8").checked = mp.video_vae_int8 !== undefined ? !!mp.video_vae_int8 : true;
  $("mFl2vaMode").checked = !!mp.fl2va_mode;
  if ($("mCwMode")) {
    const cwMode = mp.context_windows === "on" || mp.context_windows === "auto" ? mp.context_windows : "off";
    $("mCwMode").value = cwMode;
  }
  if ($("mCwLength")) $("mCwLength").value = mp.cw_length !== undefined && mp.cw_length !== null ? mp.cw_length : 209;
  if ($("mCwOverlap")) $("mCwOverlap").value = mp.cw_overlap !== undefined && mp.cw_overlap !== null ? mp.cw_overlap : 39;
  if ($("mCwCarry")) $("mCwCarry").value = mp.cw_carry !== undefined && mp.cw_carry !== null ? mp.cw_carry : 22;
  if ($("mCwSeqSteps")) $("mCwSeqSteps").value = mp.cw_seq_steps !== undefined && mp.cw_seq_steps !== null ? mp.cw_seq_steps : "";
  if ($("mCwPrompts")) $("mCwPrompts").value = formatCwPromptsText(mp.cw_prompts);
  state.cwWindows = normalizeCwWindowsList(mp.cw_windows, mp.cw_prompts);
  state.guideVideoTakeId = typeof mp.guide_video_take_id === "string" ? mp.guide_video_take_id.trim() : "";
  if ($("mGuideVideoFrames")) $("mGuideVideoFrames").value = mp.guide_video_frames !== undefined && mp.guide_video_frames !== null ? mp.guide_video_frames : 22;
  syncContextWindowsUi();
  syncGuideVideoBanner();
}

function applyCutSettingsToForm(rawSettings, cutMeta = null) {
  const def = defaultCutSettings();
  const s = rawSettings && typeof rawSettings === "object" ? rawSettings : def;
  const assetMap = (state.project && state.project.assets) || {};
  const validAid = (aid) => (aid && assetMap[aid] ? aid : null);

  state.isApplyingCutForm = true;
  try {
    const w = s.width || def.width;
    const h = s.height || def.height;
    const resStr = `${w}x${h}`;
    const presetChoice =
      s.res_preset && [...$("resPreset").options].some((o) => o.value === s.res_preset)
        ? s.res_preset
        : [...$("resPreset").options].some((o) => o.value === resStr)
          ? resStr
          : "custom";
    $("resPreset").value = presetChoice;
    $("widthInput").value = w;
    $("heightInput").value = h;
    $("customResRow").classList.toggle("hidden", presetChoice !== "custom");

    setDurationMode(s.duration_mode || "frames");
    $("framesInput").value = s.frames || 124;
    $("secondsInput").value = s.duration_sec !== undefined ? s.duration_sec : 5.2;
    $("fpsInput").value = s.fps || 24;
    updateDurationDisplay();

    const spId = s.system_prompt_id || "none";
    $("sysPromptSelect").value = [...$("sysPromptSelect").options].some((o) => o.value === spId) ? spId : "none";
    $("sysPromptText").value = s.system_prompt || "";
    $("promptText").value = s.prompt || "";
    $("negPromptText").value = s.negative_prompt || "";

    $("autoEnhanceCheck").checked = s.auto_enhance !== undefined ? !!s.auto_enhance : def.auto_enhance;
    if (s.enhance_style && [...$("enhanceStyleSelect").options].some((o) => o.value === s.enhance_style)) {
      $("enhanceStyleSelect").value = s.enhance_style;
    } else {
      $("enhanceStyleSelect").value = def.enhance_style;
    }

    $("cfgInput").value = s.cfg !== undefined && s.cfg !== null ? s.cfg : 1.0;
    $("seedInput").value = s.seed !== undefined && s.seed !== null ? s.seed : 3101;
    $("audioModeSelect").value = s.audio_mode || "auto";

    setParamMode(s.param_mode || "auto");
    const pr = document.querySelector(`input[name="priority"][value="${s.priority || "speed"}"]`);
    if (pr) {
      pr.checked = true;
      syncPriorityCardStyles();
    }

    applyManualParamsToForm(s.manual_params);
    updateDurationDisplay();

    const a = s.assets && typeof s.assets === "object" ? s.assets : {};
    state.assets = {
      first_key: validAid(a.first_key),
      last_key: validAid(a.last_key),
      keys: normalizeKeysList(a.keys, assetMap),
      ref_images: (a.ref_images || []).map(validAid).filter(Boolean),
      ref_videos: (a.ref_videos || []).map(validAid).filter(Boolean),
      audio: validAid(a.audio),
      ref_audios: (a.ref_audios || []).map(validAid).filter(Boolean),
    };
    state.disabledMaterials = normalizeDisabledMaterials(s.disabled_materials, state.assets);

    const enP = (s.enhanced_prompt || "").trim();
    const enN = (s.enhanced_negative_prompt || "").trim();
    if (enP || enN) {
      setEnhancedDisplay(enP, enN, t("enhanced_badge_done"));
      // A11: Never fabricate a matching key when enhanced_source_key is missing (treat as stale until verified)
      state.enhancedSourceKey = s.enhanced_source_key || null;
      if (!state.enhancedSourceKey) {
        $("enhancedMetaBadge").textContent = "元の入力・参照を確認（生成時に再強化）";
        $("enhancedMetaBadge").className = "badge badge-warn";
      } else {
        markEnhancedStale();
      }
    } else {
      setEnhancedDisplay("", "", "");
      state.enhancedSourceKey = null;
    }

    const rawLink =
      s.link_source !== undefined
        ? s.link_source
        : cutMeta && cutMeta.link_source
          ? cutMeta.link_source
          : null;
    state.linkSource = state.assets.first_key && rawLink ? { ...rawLink } : null;
    state.lastKeyLinkSource =
      state.assets.last_key && s.last_key_link_source ? { ...s.last_key_link_source } : null;
  } finally {
    state.isApplyingCutForm = false;
    state.formDirty = false;
  }

  renderMaterialSlots();
  updateAdjacentKeyframeButtons();
  checkNegCfgHint();
  schedulePlanPreview();
}

function scheduleSaveCutSettings() {
  if (state.isApplyingCutForm || !state.project || !state.selectedCutId) return;
  const cut = (state.project.cuts || []).find((c) => c.id === state.selectedCutId);
  if (!cut) return;
  state.formDirty = true;
  const snap = collectCutSettingsFromForm();
  cut.settings = snap;
  cut.link_source = snap.link_source ? { ...snap.link_source } : null;
  const formName = $("cutNameInput").value.trim();
  if (formName) cut.name = formName;
  clearTimeout(state.cutSaveTimer);
  state.cutSaveTimer = setTimeout(() => {
    flushSaveCutSettings();
  }, 350);
}

function flushSaveCutSettings(opts = {}) {
  clearTimeout(state.cutSaveTimer);
  state.cutSaveTimer = null;
  if (state.isApplyingCutForm || !state.project || !state.selectedCutId) {
    return Promise.resolve();
  }
  if (!opts.force && !state.formDirty) {
    return Promise.resolve();
  }
  const targetProjectId = state.project.id;
  const cut = (state.project.cuts || []).find((c) => c.id === state.selectedCutId);
  if (!cut) return Promise.resolve();
  state.formDirty = false;
  const snap = collectCutSettingsFromForm();
  cut.settings = snap;
  cut.link_source = snap.link_source ? { ...snap.link_source } : null;
  const formName = $("cutNameInput").value.trim();
  if (formName) cut.name = formName;

  const bodyObj = {
    name: cut.name || `Cut ${cut.number}`,
    link_source: cut.link_source,
    settings: snap,
  };
  // A10: Send optimistic concurrency expected_revision so Web autosave cannot silently clobber MCP edits
  if (typeof cut.revision === "number" && cut.revision > 0) {
    bodyObj.expected_revision = cut.revision;
  }
  const url = `/api/projects/${targetProjectId}/cuts/${cut.id}`;
  if (opts.keepalive) {
    try {
      fetch(url, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(bodyObj),
        keepalive: true,
      }).catch(() => {});
    } catch {}
    return Promise.resolve();
  }
  return api(url, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(bodyObj),
  })
    .then((saved) => {
      if (saved && typeof saved.revision === "number") {
        cut.revision = saved.revision;
      }
      if (saved && typeof saved.updated_at === "number") {
        cut.updated_at = saved.updated_at;
      }
    })
    .catch((err) => {
      if (err && err.status === 409) {
        showToast("他クライアント（MCP等）でカットが更新されたため最新状態を再読込します", 5000);
        if (state.project && state.project.id === targetProjectId) {
          loadProject(targetProjectId);
        }
      } else {
        state.formDirty = true;
        showToast(`カット設定の自動保存に失敗しました: ${(err && err.message) || "通信エラー"}`, 4500);
      }
    });
}

async function ensureSelectedCutRecord() {
  if (!state.project) return null;
  if (state.selectedCutId) {
    const existing = (state.project.cuts || []).find((c) => c.id === state.selectedCutId);
    if (existing) return existing;
  }
  const raw = parseInt($("cutNumberInput").value, 10);
  const num = Number.isNaN(raw) ? 0 : raw;
  const byNum = (state.project.cuts || []).find((c) => c.number === num);
  if (byNum) {
    state.selectedCutId = byNum.id;
    return byNum;
  }
  const name = $("cutNameInput").value.trim() || `Cut ${num}`;
  const snap = collectCutSettingsFromForm();
  const created = await api(`/api/projects/${state.project.id}/cuts`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      number: num,
      name,
      link_source: snap.link_source,
      settings: snap,
    }),
  });
  state.project.cuts.push(created);
  state.project.cuts.sort((a, b) => a.number - b.number);
  state.selectedCutId = created.id;
  renderCuts();
  renderHistoryFilter();
  updateRenderRangeDefaults();
  return created;
}

function syncCutRevisionFromResponse(cut, saved) {
  if (!cut || !saved) return;
  if (typeof saved.revision === "number") {
    cut.revision = saved.revision;
  }
  if (typeof saved.updated_at === "number") {
    cut.updated_at = saved.updated_at;
  }
}

function resolveCutSelectedTake(cut) {
  if (!state.project || !cut || !cut.active_take_id) return null;
  const takes = state.project.takes || [];
  // A01 + A02: Honor explicit active_take_id; allow legacy empty cut_id while rejecting cross-cut mismatches
  return (
    takes.find(
      (t) =>
        t.id === cut.active_take_id &&
        (!t.cut_id || t.cut_id === cut.id) &&
        t.status === "done" &&
        (t.video_preview || t.video_master)
    ) || null
  );
}

function clearPreviewPlayer() {
  state.selectedTakeId = null;
  state.currentPlayer = null;
  const video = $("mainVideo");
  try {
    video.pause();
    video.removeAttribute("src");
    video.load();
  } catch {}
  video.classList.remove("visible");
  $("playerPlaceholder").classList.remove("hidden");
  $("btnPopupPlayer").classList.add("hidden");
  $("playerMeta").textContent = t("player_unselected");
  $("playerMeta").className = "badge badge-muted";
  $("playerDownloadBar").classList.add("hidden");
  $("playerDownloadBar").innerHTML = "";
  $("nextCutBox").classList.add("hidden");
  $("takeMaterialsBox").classList.add("hidden");
  renderHistory();
}

function selectCut(c, opts = {}) {
  if (!state.project || !c) return;
  if (!opts.skipSavePrev && state.selectedCutId && state.selectedCutId !== c.id) {
    flushSaveCutSettings();
  }
  const cut = (state.project.cuts || []).find((x) => x.id === c.id) || c;
  state.selectedCutId = cut.id;
  state.isApplyingCutForm = true;
  $("cutNumberInput").value = cut.number;
  $("cutNameInput").value = cut.name || "";
  state.isApplyingCutForm = false;

  sessionStorage.setItem(`h3rust_cut_${state.project.id}`, String(cut.number));
  localStorage.setItem(`h3rust_last_cut_${state.project.id}`, cut.id);
  state.project.last_selected_cut_id = cut.id;
  if (!opts.skipPersistSelected) {
    api(`/api/projects/${state.project.id}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ last_selected_cut_id: cut.id }),
    }).catch(() => {});
  }

  const selTake = resolveCutSelectedTake(cut);
  if (cut.settings && typeof cut.settings === "object") {
    applyCutSettingsToForm(cut.settings, cut);
  } else if (selTake) {
    applyCutSettingsToForm(settingsFromTake(selTake), cut);
  } else {
    applyCutSettingsToForm(defaultCutSettings(), cut);
  }

  renderCuts();
  updateAdjacentKeyframeButtons();

  // Auto-filter right Take History pane to the newly selected cut
  const histSel = $("historyFilterCut");
  if (histSel) {
    if (![...histSel.options].some((o) => o.value === cut.id)) {
      renderHistoryFilter();
    }
    if ([...histSel.options].some((o) => o.value === cut.id)) {
      histSel.value = cut.id;
    }
  }
  renderHistory();
  renderCenterCorrectedPanel();

  if (selTake) {
    playTake(selTake);
  } else {
    clearPreviewPlayer();
  }
}

function updateSeqRenderMetaBar() {
  const bar = $("seqRenderMetaBar");
  if (!bar) return;
  if (!state.project) {
    bar.textContent = "";
    return;
  }
  const p = state.project;
  const rw = p.render_width;
  const rh = p.render_height;
  const rf = p.render_fps;
  const parts = [];
  if (rw && rh) {
    parts.push(`出力: ${rw}×${rh} / ${rf || p.default_fps || 24}fps`);
  } else {
    parts.push(`出力: 先頭クリップ準拠 (既定 ${p.default_width || 1280}×${p.default_height || 704} / ${p.default_fps || 24}fps)`);
  }
  const se = p.sequence_edit || {};
  const enabledInserts = (se.inserts || []).filter((i) => i.enabled !== false).length;
  const totalInserts = (se.inserts || []).length;
  const cutEditsCount = se.cut_edits ? Object.keys(se.cut_edits).length : 0;
  if (totalInserts > 0) {
    parts.push(`外部動画: ${enabledInserts}/${totalInserts}件`);
  }
  if (cutEditsCount > 0) {
    parts.push(`トリム/フィット編集: ${cutEditsCount}カット`);
  }
  bar.textContent = parts.join(" ｜ ");
}

function renderRenders() {
  updateSeqRenderMetaBar();
  const list = $("rendersList");
  list.innerHTML = "";
  if (!state.project) return;
  const renders = [...(state.project.renders || [])].reverse();
  if (!renders.length) {
    list.innerHTML = `<div class="hint">${escapeHtml(t("renders_empty"))}</div>`;
    return;
  }
  for (const r of renders) {
    const url = `/api/projects/${state.project.id}/renders/${encodeURIComponent(r.file_name)}`;
    const segCount = Array.isArray(r.segments) ? r.segments.length : 0;
    const hasInsertSeg = Array.isArray(r.segments) && r.segments.some((s) => s && s.kind === "insert");
    const createdStr = r.created_at
      ? (() => {
          const d = new Date(r.created_at * 1000);
          const pad = (n) => String(n).padStart(2, "0");
          return `${d.getFullYear()}/${pad(d.getMonth() + 1)}/${pad(d.getDate())} ${pad(d.getHours())}:${pad(d.getMinutes())}:${pad(d.getSeconds())}`;
        })()
      : "";
    const defaultRangeName = `Cut ${r.start_cut} 〜 Cut ${r.end_cut}`;
    const metaParts = [];
    if (r.name !== defaultRangeName && r.start_cut !== undefined && r.end_cut !== undefined) {
      metaParts.push(defaultRangeName);
    }
    if (r.width && r.height) {
      metaParts.push(`${r.width}×${r.height}${r.fps ? ` / ${r.fps}fps` : ""}`);
    }
    if (segCount > 0) {
      metaParts.push(hasInsertSeg ? `${segCount}クリップ` : `${segCount}カット`);
    }
    if (createdStr) {
      metaParts.push(createdStr);
    }
    const div = document.createElement("div");
    div.className = "render-item";
    div.innerHTML = `
      <div class="render-item-top">
        <strong>${escapeHtml(r.name)}</strong>
        <span>${r.duration_sec}s</span>
      </div>
      <div class="cut-meta">${escapeHtml(metaParts.join(" | "))}</div>
      <div class="hist-btns" style="margin-top:5px">
        <button class="btn btn-xs btn-accent" data-act="play">${escapeHtml(t("btn_play"))}</button>
        <a class="btn btn-xs" href="${url}?download=1&name=${encodeURIComponent(r.name + '.mp4')}">${escapeHtml(t("dl_btn"))}</a>
        <button class="btn btn-xs btn-danger" data-act="del">${escapeHtml(t("dlg_delete_btn"))}</button>
      </div>
    `;
    div.querySelector('[data-act="play"]').addEventListener("click", () => {
      openRenderPopup(r);
    });
    div.querySelector('[data-act="del"]').addEventListener("click", async () => {
      const ok = await showConfirmDialog({
        title: t("dlg_del_render_title"),
        message: t("dlg_del_render_msg", { name: r.name, sec: r.duration_sec }),
        detail: t("dlg_del_render_detail"),
        confirmText: t("dlg_delete_btn"),
        danger: true,
      });
      if (!ok) return;
      await api(`/api/projects/${state.project.id}/renders/${r.id}`, { method: "DELETE" });
      await loadProject(state.project.id, { preserveForm: true });
      showToast(`「${r.name}」を削除しました`);
    });
    list.appendChild(div);
  }
}

function renderHistoryFilter() {
  const sel = $("historyFilterCut");
  const prev = sel.value;
  sel.innerHTML = `<option value="all">${escapeHtml(t("filter_all_cuts"))}</option>`;
  if (!state.project) return;
  const cuts = [...state.project.cuts].sort((a, b) => a.number - b.number);
  for (const c of cuts) {
    const opt = document.createElement("option");
    opt.value = c.id;
    opt.textContent = `#${c.number} ${c.name}`;
    sel.appendChild(opt);
  }
  if ([...sel.options].some((o) => o.value === prev)) sel.value = prev;
}

function shortGpuName(name) {
  if (!name) return "";
  return String(name)
    .replace(/^NVIDIA\s+GeForce\s+/i, "")
    .replace(/^NVIDIA\s+/i, "")
    .trim();
}

function formatTakeGpuLabel(t) {
  const bus = (t.gpu_pci_bus || "").trim();
  let rawName = (t.gpu_name || "").trim();
  if (!rawName && bus && state.system && Array.isArray(state.system.gpus)) {
    const found = state.system.gpus.find((g) => g.pci_bus === bus);
    if (found && found.name) rawName = found.name;
  }
  const shortName = shortGpuName(rawName);
  if (shortName && bus) return `${shortName}(PCI ${bus})`;
  if (shortName) return shortName;
  if (bus) return `PCI ${bus}`;
  return "";
}

function formatTakeModeLabel(t) {
  if (t.param_mode === "manual") {
    const preset = (t.manual_params && t.manual_params.preset) || "";
    return preset ? `マニュアル(${preset})` : "マニュアル";
  }
  const map = {
    fastest: "自動・最速",
    speed: "自動・速度優先",
    balanced: "自動・バランス",
    quality: "自動・品質優先",
    max_quality: "自動・最高画質",
  };
  return map[t.priority] || `自動(${t.priority || "speed"})`;
}

function renderHistoryCorrectedStatus() {
  const el = $("historyCorrectedStatus");
  if (!el) return;
  if (!state.project) {
    el.innerHTML = "";
    el.className = "history-corrected-status";
    return;
  }
  const filterCut = $("historyFilterCut") ? $("historyFilterCut").value : "all";
  const targetCutId = filterCut !== "all" ? filterCut : state.selectedCutId;
  const cut = targetCutId ? (state.project.cuts || []).find((c) => c.id === targetCutId) : null;
  if (!cut) {
    const allUploaded = (state.project.takes || []).filter((t) => isUploadedTake(t) && t.status === "done");
    el.className = "history-corrected-status";
    el.innerHTML = `<span>補正動画（全カット合計）: <strong>${allUploaded.length}本</strong></span>`;
    return;
  }
  const upTakes = (state.project.takes || []).filter(
    (t) => t.cut_id === cut.id && isUploadedTake(t) && t.status === "done"
  );
  const activeTake = resolveCutSelectedTake(cut);
  const isUploadedAdopted = isUploadedTake(activeTake);
  el.className = "history-corrected-status" + (isUploadedAdopted ? " has-adopted" : "");
  if (!upTakes.length) {
    el.innerHTML = `<span class="cut-num-badge">#${cut.number}</span><span>補正動画: なし</span>`;
  } else if (isUploadedAdopted) {
    el.innerHTML = `<span class="cut-num-badge">#${cut.number}</span><span class="cut-uploaded-badge">${escapeHtml(t("cut_uploaded_badge"))}</span><span class="badge badge-ok">採用中</span><span>（${upTakes.length}本登録済み・編集は中央ペイン）</span>`;
  } else {
    el.innerHTML = `<span class="cut-num-badge">#${cut.number}</span><span class="cut-uploaded-badge">${escapeHtml(t("cut_uploaded_badge"))}</span><span class="badge badge-muted">未採用</span><span>（${upTakes.length}本登録済み・編集は中央ペイン）</span>`;
  }
}

function renderHistory() {
  renderHistoryCorrectedStatus();
  const list = $("historyList");
  list.innerHTML = "";
  if (!state.project) return;
  const filterCut = $("historyFilterCut").value;
  let takes = [...state.project.takes].reverse().filter((t) => !isUploadedTake(t));
  if (filterCut !== "all") {
    takes = takes.filter((t) => t.cut_id === filterCut);
  }
  if (!takes.length) {
    list.innerHTML = `<div class="hint">${escapeHtml(t("history_empty"))}</div>`;
    return;
  }
  for (const t of takes) {
    const cut = state.project.cuts.find((c) => c.id === t.cut_id);
    const isActive = !!(cut && cut.active_take_id === t.id);
    const isRunning = t.status === "running";
    const isQueued = t.status === "queued";
    const isCurrentCut = !!(state.selectedCutId && t.cut_id === state.selectedCutId);
    const isProtected = isActive || isRunning || isQueued;
    const statusCls =
      t.status === "done"
        ? "badge-ok"
        : isRunning
          ? "badge-accent"
          : isQueued
            ? "badge-warn"
            : "badge-err";
    const statusLabel = isRunning
      ? window.t("badge_running")
      : isQueued
        ? window.t("badge_queued")
        : t.status;
    const thumbUrl = t.thumb
      ? `/api/projects/${state.project.id}/outputs/${encodeURIComponent(t.thumb)}`
      : "";
    const matCount =
      (t.assets.first_key ? 1 : 0) +
      (t.assets.last_key ? 1 : 0) +
      (t.assets.keys || []).length +
      (t.assets.ref_images || []).length +
      (t.assets.ref_videos || []).length +
      (t.assets.audio ? 1 : 0);

    const itemClasses = ["hist-item"];
    if (state.selectedTakeId === t.id) itemClasses.push("selected-view");
    if (isActive) itemClasses.push("is-adopted");
    if (isCurrentCut) itemClasses.push("is-current-cut");
    if (isQueued) itemClasses.push("is-queued");
    if (isRunning) itemClasses.push("is-running");

    const lockTip = isRunning || isQueued ? window.t("hist_lock_inflight") : window.t("hist_lock_adopted");
    const selectControl = isProtected
      ? `<span class="hist-lock" title="${escapeHtml(lockTip)}">🔒</span>`
      : `<input type="checkbox" class="hist-check" value="${t.id}" />`;
    const adoptedBadge = isActive
      ? `<span class="badge badge-ok">${escapeHtml(
          isCurrentCut ? window.t("badge_adopted_cur") : window.t("badge_adopted")
        )}</span>`
      : "";

    const div = document.createElement("div");
    div.className = itemClasses.join(" ");
    div.innerHTML = `
      ${selectControl}
      ${
        thumbUrl
          ? `<img class="hist-thumb" src="${thumbUrl}" alt="thumb" />`
          : `<div class="hist-thumb"></div>`
      }
      <div>
        <div class="hist-title">
          <span class="cut-num-badge">#${t.cut_number}</span>
          <span>${escapeHtml(t.cut_name || "Cut " + t.cut_number)}</span>
          <span class="badge ${statusCls}">${escapeHtml(statusLabel)}</span>
          ${adoptedBadge}
          ${t.enhanced_prompt || t.enhanced_negative_prompt ? `<span class="badge badge-accent">${escapeHtml(window.t("badge_enhanced"))}</span>` : ""}
        </div>
        <div class="hist-prompt">${escapeHtml(t.prompt || "—")}</div>
        <div class="hist-meta">
          ${fmtDate(t.created_at)} | ${t.resolved_model} | ${escapeHtml(formatTakeModeLabel(t))}${formatTakeGpuLabel(t) ? ` | ${escapeHtml(formatTakeGpuLabel(t))}` : ""} | seed:${t.seed} | CFG:${t.cfg} | ${t.aligned_frames}f@${t.fps}fps | ${t.elapsed_sec}s | 素材:${matCount}
        </div>
        <div class="hist-btns">
          ${t.status === "done" ? `<button class="btn btn-xs" data-act="popup">${escapeHtml(window.t("btn_popup_play"))}</button>` : ""}
          <button class="btn btn-xs" data-act="inspect">${escapeHtml(window.t("btn_inspect_take"))}</button>
          <button class="btn btn-xs" data-act="load">${escapeHtml(window.t("btn_load_take"))}</button>
        </div>
      </div>
    `;
    const selectFn = () => {
      selectHistoryTake(t);
    };
    div.addEventListener("click", (e) => {
      if (e.target.closest("button, input, a, label")) return;
      selectFn();
    });
    const th = div.querySelector(".hist-thumb");
    if (th) {
      th.addEventListener("click", (e) => {
        e.stopPropagation();
        selectFn();
      });
    }
    const popb = div.querySelector('[data-act="popup"]');
    if (popb) {
      popb.addEventListener("click", (e) => {
        e.stopPropagation();
        openTakeVideoPopup(t);
      });
    }
    const inspb = div.querySelector('[data-act="inspect"]');
    if (inspb) {
      inspb.addEventListener("click", (e) => {
        e.stopPropagation();
        openTakeSettingsModal(t);
      });
    }
    div.querySelector('[data-act="load"]').addEventListener("click", (e) => {
      e.stopPropagation();
      requestLoadTakeIntoForm(t);
    });
    list.appendChild(div);
  }
}

function playTake(t) {
  state.selectedTakeId = t.id;
  const video = $("mainVideo");
  const placeholder = $("playerPlaceholder");
  const dlBar = $("playerDownloadBar");
  const nextBox = $("nextCutBox");
  const matsBox = $("takeMaterialsBox");

  const srcName = t.video_preview || t.video_master;
  if (!srcName) return;
  const url = `/api/projects/${state.project.id}/outputs/${encodeURIComponent(srcName)}`;
  const title = `Cut #${t.cut_number} | seed ${t.seed} | ${t.resolved_model}`;
  const dlUrl = `${url}?download=1&name=${encodeURIComponent(`cut${t.cut_number}_s${t.seed}_preview.mp4`)}`;
  state.currentPlayer = { url, title, downloadUrl: dlUrl };
  video.src = url;
  video.classList.add("visible");
  placeholder.classList.add("hidden");
  $("btnPopupPlayer").classList.remove("hidden");
  $("playerMeta").textContent = title;
  $("playerMeta").className = "badge badge-accent";

  // Next cut default number = current cut number + 1
  $("nextCutNumInput").value = t.cut_number + 1;
  nextBox.classList.remove("hidden");

  // Downloads for generated outputs
  dlBar.innerHTML = "";
  dlBar.classList.remove("hidden");
  if (t.video_preview) {
    const u = `/api/projects/${state.project.id}/outputs/${encodeURIComponent(t.video_preview)}?download=1&name=${encodeURIComponent(`cut${t.cut_number}_s${t.seed}_preview.mp4`)}`;
    dlBar.innerHTML += `<a class="btn btn-xs btn-accent" href="${u}">⬇ 動画 (MP4)</a>`;
  }
  if (t.video_master) {
    const u = `/api/projects/${state.project.id}/outputs/${encodeURIComponent(t.video_master)}?download=1&name=${encodeURIComponent(`cut${t.cut_number}_s${t.seed}_master10bit.mp4`)}`;
    dlBar.innerHTML += `<a class="btn btn-xs" href="${u}">⬇ 原本 (10bit)</a>`;
  }
  if (t.audio_wav) {
    const u = `/api/projects/${state.project.id}/outputs/${encodeURIComponent(t.audio_wav)}?download=1&name=${encodeURIComponent(`cut${t.cut_number}_s${t.seed}.wav`)}`;
    dlBar.innerHTML += `<a class="btn btn-xs" href="${u}">⬇ 音声 (WAV)</a>`;
  }

  // Show downloadable materials used by this take
  const matItems = [];
  const pushMat = (label, aid) => {
    if (!aid) return;
    const meta = state.project.assets[aid];
    if (!meta) return;
    matItems.push({ label, aid, meta });
  };
  pushMat("開始キー", t.assets.first_key);
  pushMat("終了キー", t.assets.last_key);
  (t.assets.keys || []).forEach((k) => {
    if (k && k.asset) pushMat(`キー f${k.frame_idx}`, k.asset);
  });
  (t.assets.ref_images || []).forEach((aid, i) => pushMat(`参照画${i + 1}`, aid));
  (t.assets.ref_videos || []).forEach((aid, i) => pushMat(`参照動画${i + 1}`, aid));
  pushMat("音声", t.assets.audio);

  const ml = $("takeMaterialsList");
  ml.innerHTML = "";
  if (matItems.length) {
    matsBox.classList.remove("hidden");
    for (const item of matItems) {
      const url = `/api/projects/${state.project.id}/assets/${item.aid}`;
      const ext = (item.meta.ext || "").toLowerCase();
      const isImg = isImageExt(ext);
      const chip = document.createElement("div");
      chip.className = "mat-chip";
      chip.innerHTML = `
        <span class="mat-preview-trigger" title="クリックで拡大表示・再生">
          ${isImg ? `<img src="${url}" />` : `<span>${mediaIcon(ext)}</span>`}
          <span class="mat-name">${escapeHtml(item.label)}: ${escapeHtml(item.meta.orig_name)}</span>
        </span>
        <a href="${url}?download=1" title="ダウンロード">⬇</a>
      `;
      chip.querySelector(".mat-preview-trigger").addEventListener("click", () => {
        openMediaModal(url, `${item.label}: ${item.meta.orig_name}`, ext);
      });
      ml.appendChild(chip);
    }
  } else {
    matsBox.classList.add("hidden");
  }
  renderHistory();
}

function openRenderPopup(r) {
  if (!state.project || !r) return;
  const url = `/api/projects/${state.project.id}/renders/${encodeURIComponent(r.file_name)}`;
  const title = `${r.name} (${r.duration_sec}s)`;
  const dlUrl = `${url}?download=1&name=${encodeURIComponent(r.name + ".mp4")}`;
  const mainVid = $("mainVideo");
  if (mainVid && !mainVid.paused) {
    mainVid.pause();
  }
  openMediaModal(url, title, "mp4", {
    downloadUrl: dlUrl,
    startTime: 0,
    syncBackToMain: false,
  });
}

function selectHistoryTake(t) {
  if (!t) return;
  if (t.status === "done" && (t.video_preview || t.video_master)) {
    playTake(t);
  } else {
    state.selectedTakeId = t.id;
    renderHistory();
  }
}

function openTakeVideoPopup(t) {
  if (!state.project || !t || t.status !== "done") return;
  const srcName = t.video_preview || t.video_master;
  if (!srcName) return;
  const url = `/api/projects/${state.project.id}/outputs/${encodeURIComponent(srcName)}`;
  const title = `Cut #${t.cut_number} ${t.cut_name || ""} | seed ${t.seed} | ${t.resolved_model}`.trim();
  const dlUrl = `${url}?download=1&name=${encodeURIComponent(`cut${t.cut_number}_s${t.seed}_preview.mp4`)}`;
  const mainVid = $("mainVideo");
  if (mainVid && !mainVid.paused) {
    mainVid.pause();
  }
  openMediaModal(url, title, "mp4", {
    downloadUrl: dlUrl,
    startTime: 0,
    syncBackToMain: false,
  });
}

function diffTakeWithCurrentForm(t) {
  const cur = collectCutSettingsFromForm();
  const next = settingsFromTake(t);
  const diffs = [];
  const curCutNum = parseInt($("cutNumberInput").value, 10);
  const curCutName = ($("cutNameInput").value || "").trim();
  const nextCutName = (t.cut_name || "").trim();
  if (!Number.isNaN(curCutNum) && curCutNum !== t.cut_number) {
    diffs.push(`カット番号: #${curCutNum} → #${t.cut_number}`);
  } else if (t.cut_id && state.selectedCutId && t.cut_id !== state.selectedCutId) {
    diffs.push(`対象カット: 別のカット (#${t.cut_number})`);
  }
  if (curCutName !== nextCutName) {
    diffs.push(`カット名: ${curCutName || "(空)"} → ${nextCutName || "(空)"}`);
  }
  if (cur.width !== next.width || cur.height !== next.height) {
    diffs.push(`解像度: ${cur.width}×${cur.height} → ${next.width}×${next.height}`);
  }
  if (cur.duration_mode !== next.duration_mode) {
    diffs.push(`尺モード: ${cur.duration_mode} → ${next.duration_mode}`);
  } else if (cur.duration_mode === "seconds") {
    if (Math.abs((cur.duration_sec || 0) - (next.duration_sec || 0)) > 0.01) {
      diffs.push(`秒数: ${cur.duration_sec}s → ${next.duration_sec}s`);
    }
  } else if (cur.frames !== next.frames) {
    diffs.push(`フレーム数: ${cur.frames}f → ${next.frames}f`);
  }
  if (cur.fps !== next.fps) {
    diffs.push(`FPS: ${cur.fps} → ${next.fps}`);
  }
  if (cur.seed !== next.seed) {
    diffs.push(`シード値: ${cur.seed} → ${next.seed}`);
  }
  if (Math.abs((cur.cfg || 1) - (next.cfg || 1)) > 1e-4) {
    diffs.push(`CFG: ${cur.cfg} → ${next.cfg}`);
  }
  if ((cur.system_prompt_id || "none") !== (next.system_prompt_id || "none") || (cur.system_prompt || "").trim() !== (next.system_prompt || "").trim()) {
    diffs.push("システムプロンプト");
  }
  if ((cur.prompt || "").trim() !== (next.prompt || "").trim()) {
    diffs.push("プロンプト");
  }
  if ((cur.negative_prompt || "").trim() !== (next.negative_prompt || "").trim()) {
    diffs.push("ネガティブプロンプト");
  }
  if (!!cur.auto_enhance !== !!next.auto_enhance || (cur.enhance_style || "") !== (next.enhance_style || "")) {
    diffs.push("プロンプト強化設定");
  }
  if ((cur.enhanced_prompt || "").trim() !== (next.enhanced_prompt || "").trim() || (cur.enhanced_negative_prompt || "").trim() !== (next.enhanced_negative_prompt || "").trim()) {
    diffs.push("強化後プロンプト");
  }
  if ((cur.audio_mode || "auto") !== (next.audio_mode || "auto")) {
    diffs.push(`音声モード: ${cur.audio_mode} → ${next.audio_mode}`);
  }
  if ((cur.param_mode || "auto") !== (next.param_mode || "auto")) {
    diffs.push(`パラメーターモード: ${cur.param_mode} → ${next.param_mode}`);
  } else if (cur.param_mode === "auto") {
    if ((cur.priority || "speed") !== (next.priority || "speed")) {
      diffs.push(`自動プリセット: ${cur.priority} → ${next.priority}`);
    }
  } else {
    const cmpKeys = ["model", "lora", "lora_strength", "lora_mode", "preset", "steps", "sampler", "scheduler", "attn", "previz_scale", "offload_layers", "sigmas", "video_vae_int8", "fl2va_mode"];
    const cmpCur = cur.manual_params || {};
    const cmpNext = next.manual_params || {};
    if (cmpKeys.some((k) => String(cmpCur[k] ?? "") !== String(cmpNext[k] ?? ""))) {
      diffs.push("マニュアル詳細パラメーター");
    }
  }
  const ca = getActiveAssetsForGeneration();
  const na = next.assets || {};
  const arrEq = (a, b) => {
    const aa = a || [];
    const bb = b || [];
    return aa.length === bb.length && aa.every((v, i) => v === bb[i]);
  };
  if ((ca.first_key || null) !== (na.first_key || null)) diffs.push("開始キーフレーム");
  if ((ca.last_key || null) !== (na.last_key || null)) diffs.push("終了キーフレーム");
  const normK = (list) =>
    normalizeKeysList(list).map((k) => `${k.frame_idx}:${k.asset}:${k.strength}`);
  if (!arrEq(normK(ca.keys), normK(na.keys))) diffs.push("指定コマキーフレーム");
  if (!arrEq(ca.ref_images, na.ref_images)) diffs.push("参照画像");
  if (!arrEq(ca.ref_videos, na.ref_videos)) diffs.push("参照動画");
  if ((ca.audio || null) !== (na.audio || null)) diffs.push("音声ファイル");
  return diffs;
}

async function requestLoadTakeIntoForm(t) {
  if (!t) return;
  const diffs = diffTakeWithCurrentForm(t);
  if (diffs.length > 0) {
    const ok = await showConfirmDialog({
      title: window.t("dlg_load_take_title"),
      message: window.t("dlg_load_take_msg"),
      detail: window.t("dlg_load_take_detail", {
        num: t.cut_number,
        name: t.cut_name || `Cut ${t.cut_number}`,
      }),
      items: diffs,
      confirmText: window.t("dlg_load_take_btn"),
      danger: false,
    });
    if (!ok) return;
  }
  loadTakeIntoForm(t, { play: false });
  closeTakeSettingsModal();
  showToast("履歴の設定とマテリアル参照を中央ペインへ読み込みました（GPU設定は維持）");
}

function closeTakeSettingsModal() {
  state.inspectedTake = null;
  const modal = $("takeSettingsModal");
  if (modal) modal.classList.add("hidden");
}

function openTakeSettingsModal(t) {
  if (!state.project || !t) return;
  state.inspectedTake = t;
  const modal = $("takeSettingsModal");
  const body = $("takeSettingsBody");
  const s = settingsFromTake(t);
  const assetMap = (state.project && state.project.assets) || {};
  const gpuLabel = formatTakeGpuLabel(t) || "—";

  const prioLabels = {
    fastest: window.t("prio_fastest"),
    speed: window.t("prio_speed"),
    balanced: window.t("prio_balanced"),
    quality: window.t("prio_quality"),
    max_quality: window.t("prio_max_quality"),
  };
  const audioModeLabels = {
    auto: window.t("audio_mode_auto"),
    dialogue: window.t("audio_mode_dialogue"),
    lock: window.t("audio_mode_lock"),
    silence: window.t("audio_mode_silence"),
  };
  const enhStyleLabels = {
    h3_enhance: window.t("enh_style_standard"),
    h3_structured: window.t("enh_style_structured_short"),
    translate_faithful: window.t("enh_style_faithful"),
  };
  const sysPresetOpt = [...$("sysPromptSelect").options].find((o) => o.value === (s.system_prompt_id || "none"));
  const sysPresetLabel = sysPresetOpt ? sysPresetOpt.textContent : s.system_prompt_id || "none";

  $("takeSettingsTitle").textContent = `${window.t("ts_modal_title")} — Cut #${t.cut_number} ${t.cut_name || ""}`.trim();

  const kv = (label, val) => `
    <div class="ts-kv">
      <div class="ts-kv-label">${escapeHtml(label)}</div>
      <div class="ts-kv-val">${escapeHtml(String(val ?? "—"))}</div>
    </div>
  `;
  const promptBlock = (label, text, extraCls = "") => {
    const trimmed = (text || "").trim();
    return `
      <div class="ts-prompt-block">
        <div class="ts-prompt-label">${label}</div>
        <pre class="ts-pre ${trimmed ? extraCls : "ts-empty"}">${escapeHtml(trimmed || "(なし)")}</pre>
      </div>
    `;
  };

  const mp = s.manual_params || {};
  const durationSummary =
    s.duration_mode === "seconds"
      ? `${s.duration_sec}s (${t.aligned_frames}f @ ${s.fps}fps)`
      : `${s.frames}f → 実尺 ${t.aligned_frames}f (${(t.aligned_frames / Math.max(1, s.fps)).toFixed(2)}s @ ${s.fps}fps)`;

  const paramDetailHtml =
    s.param_mode === "manual"
      ? `
        <div class="ts-grid">
          ${kv(window.t("m_model"), mp.model || "auto")}
          ${kv("LoRA", mp.lora || "auto")}
          ${kv(window.t("m_lora_strength"), `${mp.lora_strength ?? 1.0} / ${mp.lora_mode || "comfy"}`)}
          ${kv(window.t("m_preset"), mp.preset === "custom" ? `custom (${mp.steps ?? 4} steps)` : mp.preset || "express3")}
          ${kv(window.t("m_sampler"), `${mp.sampler || "euler"} / ${mp.scheduler || "simple"}`)}
          ${kv(window.t("m_attn"), mp.attn || "dense-fp8-hq")}
          ${kv(window.t("m_previz_scale"), mp.previz_scale ?? 0.5)}
          ${kv(window.t("m_offload"), mp.offload_layers ?? -1)}
          ${kv(window.t("m_sigmas"), mp.sigmas || "(自動)")}
          ${kv(window.t("m_vae_int8"), mp.video_vae_int8 !== false ? "ON" : "OFF")}
          ${kv(window.t("m_fl2va_mode"), mp.fl2va_mode ? "ON" : "OFF")}
        </div>
      `
      : `
        <div class="ts-grid">
          ${kv("モード", window.t("pmode_auto"))}
          ${kv("プロファイル", prioLabels[s.priority] || s.priority)}
          ${kv("実使用モデル", t.resolved_model || "—")}
          ${kv("実使用 LoRA", t.resolved_lora || "—")}
        </div>
      `;

  const linkInfoFirst = t.link_source
    ? `🔗 Cut #${t.link_source.source_cut_number} (${t.link_source.is_last_frame ? "最終フレーム" : `${Number(t.link_source.point_sec || 0).toFixed(2)}s`})`
    : "";
  const linkInfoLast = t.last_key_link_source
    ? `🔗 Cut #${t.last_key_link_source.source_cut_number} (先頭フレーム)`
    : "";

  body.innerHTML = `
    <div class="ts-meta-bar">
      <span class="badge badge-accent">#${t.cut_number} ${escapeHtml(t.cut_name || "Cut " + t.cut_number)}</span>
      <span>${escapeHtml(fmtDate(t.created_at))}</span>
      <span>| ${escapeHtml(t.resolved_model || "—")}</span>
      <span>| ${escapeHtml(formatTakeModeLabel(t))}</span>
      <span>| GPU: ${escapeHtml(gpuLabel)}</span>
      <span>| ${escapeHtml(String(t.elapsed_sec ?? 0))}s</span>
    </div>

    <div class="ts-section">
      <div class="ts-section-title">基本設定・解像度・尺</div>
      <div class="ts-grid">
        ${kv("カット番号 / 名前", `#${t.cut_number} ${t.cut_name || ""}`.trim())}
        ${kv(window.t("resolution_label"), `${s.width} × ${s.height}`)}
        ${kv("尺 / FPS", durationSummary)}
        ${kv(window.t("seed_label"), s.seed)}
        ${kv("CFG", s.cfg)}
        ${kv("音声モード", audioModeLabels[s.audio_mode] || s.audio_mode)}
      </div>
    </div>

    <div class="ts-section">
      <div class="ts-section-title">プロンプト設定</div>
      <div class="ts-grid" style="margin-bottom:8px">
        ${kv("システムプロンプトプリセット", sysPresetLabel)}
        ${kv("プロンプト強化", s.auto_enhance ? `ON (${enhStyleLabels[s.enhance_style] || s.enhance_style})` : "OFF")}
      </div>
      ${promptBlock("システムプロンプト", s.system_prompt)}
      ${promptBlock("プロンプト（元の入力）", s.prompt)}
      ${promptBlock("ネガティブプロンプト（元の入力）", s.negative_prompt)}
      ${s.enhanced_prompt || s.enhanced_negative_prompt ? promptBlock("✨ 強化されたプロンプト（英語）", s.enhanced_prompt, "ts-enhanced") : ""}
      ${s.enhanced_negative_prompt ? promptBlock("✨ 強化されたネガティブプロンプト（英語）", s.enhanced_negative_prompt, "ts-enhanced") : ""}
    </div>

    <div class="ts-section">
      <div class="ts-section-title">マテリアル</div>
      <div class="ts-mats-grid">
        <div class="ts-mat-slot">
          <div class="ts-mat-head"><span>${escapeHtml(window.t("first_key_label"))}</span><span>${escapeHtml(linkInfoFirst)}</span></div>
          <div class="ts-mat-items" data-ts-slot="first_key"></div>
        </div>
        <div class="ts-mat-slot">
          <div class="ts-mat-head"><span>${escapeHtml(window.t("last_key_label"))}</span><span>${escapeHtml(linkInfoLast)}</span></div>
          <div class="ts-mat-items" data-ts-slot="last_key"></div>
        </div>
        <div class="ts-mat-slot ts-mat-slot-wide">
          <div class="ts-mat-head"><span>${escapeHtml(window.t("keys_label"))}</span><span>${(s.assets && s.assets.keys ? s.assets.keys.length : 0)}枚（コマ番号昇順・丸めなし）</span></div>
          <div class="ts-mat-items" data-ts-slot="keys"></div>
        </div>
        <div class="ts-mat-slot">
          <div class="ts-mat-head"><span>${escapeHtml(window.t("ref_images_label"))}</span></div>
          <div class="ts-mat-items" data-ts-slot="ref_images"></div>
        </div>
        <div class="ts-mat-slot">
          <div class="ts-mat-head"><span>${escapeHtml(window.t("ref_videos_label"))}</span></div>
          <div class="ts-mat-items" data-ts-slot="ref_videos"></div>
        </div>
        <div class="ts-mat-slot ts-mat-slot-wide">
          <div class="ts-mat-head"><span>${escapeHtml(window.t("audio_slot_label"))}</span><span>${escapeHtml(audioModeLabels[s.audio_mode] || s.audio_mode)}</span></div>
          <div class="ts-mat-items" data-ts-slot="audio"></div>
        </div>
      </div>
    </div>

    <div class="ts-section">
      <div class="ts-section-title">パラメーター制御（${escapeHtml(s.param_mode === "manual" ? window.t("pmode_manual") : window.t("pmode_auto"))}）</div>
      ${paramDetailHtml}
    </div>
  `;

  const renderTsSlot = (slotKey, ids, tagPrefix) => {
    const el = body.querySelector(`[data-ts-slot="${slotKey}"]`);
    if (!el) return;
    const arr = (Array.isArray(ids) ? ids : ids ? [ids] : []).filter(Boolean);
    if (!arr.length) {
      el.innerHTML = `<span class="hint" style="margin:0">${escapeHtml(window.t("mat_empty"))}</span>`;
      return;
    }
    arr.forEach((aid, idx) => {
      const meta = assetMap[aid];
      const name = meta ? meta.orig_name : aid;
      const ext = meta ? meta.ext : "";
      const url = `/api/projects/${state.project.id}/assets/${aid}`;
      const tag = tagPrefix ? `[${tagPrefix}${idx + 1}] ` : "";
      const chip = document.createElement("div");
      chip.className = "mat-chip";
      chip.innerHTML = `
        <span class="mat-preview-trigger" title="クリックで拡大表示・再生">
          ${meta && isImageExt(ext) ? `<img src="${url}" />` : `<span>${mediaIcon(ext)}</span>`}
          <span class="mat-name">${escapeHtml(tag + name)}</span>
        </span>
        <a href="${url}?download=1" title="ダウンロード">⬇</a>
      `;
      chip.querySelector(".mat-preview-trigger").addEventListener("click", () => {
        openMediaModal(url, tag + name, ext);
      });
      el.appendChild(chip);
    });
  };
  const a = s.assets || {};
  renderTsSlot("first_key", a.first_key, "");
  renderTsSlot("last_key", a.last_key, "");
  {
    const keysEl = body.querySelector('[data-ts-slot="keys"]');
    const kList = normalizeKeysList(a.keys);
    if (keysEl) {
      if (!kList.length) {
        keysEl.innerHTML = `<span class="hint" style="margin:0">${escapeHtml(window.t("mat_empty"))}</span>`;
      } else {
        kList.forEach((k) => {
          const meta = assetMap[k.asset];
          const name = meta ? meta.orig_name : k.asset;
          const ext = meta ? meta.ext : "";
          const url = `/api/projects/${state.project.id}/assets/${k.asset}`;
          const condT = ((k.frame_idx * 5) / 3).toFixed(2);
          const shortHash = k.asset.slice(0, 10);
          const tag = `[f${k.frame_idx}] `;
          const chip = document.createElement("div");
          chip.className = "mat-chip";
          chip.title = `frame_idx=${k.frame_idx} | cond_t=+${condT} | strength=${k.strength} | sha256=${k.asset}`;
          chip.innerHTML = `
            <span class="mat-preview-trigger" title="クリックで拡大表示・再生">
              ${meta && isImageExt(ext) ? `<img src="${url}" />` : `<span>${mediaIcon(ext)}</span>`}
              <span class="mat-name">${escapeHtml(tag + name)} <small style="color:var(--muted)">(${shortHash})</small></span>
            </span>
            <a href="${url}?download=1" title="ダウンロード">⬇</a>
          `;
          chip.querySelector(".mat-preview-trigger").addEventListener("click", () => {
            openMediaModal(url, tag + name, ext);
          });
          keysEl.appendChild(chip);
        });
      }
    }
  }
  renderTsSlot("ref_images", a.ref_images, "P");
  renderTsSlot("ref_videos", a.ref_videos, "V");
  renderTsSlot("audio", a.audio, "");

  modal.classList.remove("hidden");
}

function loadTakeIntoForm(t, opts = {}) {
  const switchedCut = !!(state.selectedCutId && t.cut_id && state.selectedCutId !== t.cut_id);
  if (switchedCut) {
    flushSaveCutSettings();
  }
  state.selectedCutId = t.cut_id || null;
  state.isApplyingCutForm = true;
  $("cutNumberInput").value = t.cut_number;
  $("cutNameInput").value = t.cut_name || "";
  state.isApplyingCutForm = false;

  // Keep current GPU selection unchanged when recalling a history take
  applyCutSettingsToForm(settingsFromTake(t), { link_source: t.link_source || null });

  if (state.selectedCutId && state.project) {
    sessionStorage.setItem(`h3rust_cut_${state.project.id}`, String(t.cut_number));
    localStorage.setItem(`h3rust_last_cut_${state.project.id}`, state.selectedCutId);
    if (switchedCut) {
      state.project.last_selected_cut_id = state.selectedCutId;
      api(`/api/projects/${state.project.id}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ last_selected_cut_id: state.selectedCutId }),
      }).catch(() => {});
    }
    renderCuts();
    if (!opts.skipSave) {
      flushSaveCutSettings({ force: true });
    }
  }

  if (opts.play === true && t.status === "done" && (t.video_preview || t.video_master)) {
    playTake(t);
  }
}

function renderMaterialSlots() {
  if (!state.project) return;
  state.disabledMaterials = normalizeDisabledMaterials(state.disabledMaterials, state.assets);
  const dm = state.disabledMaterials;

  const renderOne = (slotEl, ids, isMulti, kindLabel, slotKey) => {
    slotEl.innerHTML = "";
    const arr = (isMulti ? ids : ids ? [ids] : []).filter(Boolean);
    if (!arr.length) {
      slotEl.classList.add("empty");
      slotEl.textContent = t("mat_empty");
      return;
    }
    slotEl.classList.remove("empty");
    const hasToggle = slotKey !== "audio";
    const disIdxSet =
      slotKey === "ref_images"
        ? new Set(dm.ref_images)
        : slotKey === "ref_videos"
          ? new Set(dm.ref_videos)
          : null;
    let activeOrd = 0;

    arr.forEach((aid, idx) => {
      const isDisabled =
        slotKey === "first_key"
          ? !!dm.first_key
          : slotKey === "last_key"
            ? !!dm.last_key
            : disIdxSet
              ? disIdxSet.has(idx)
              : false;
      if (!isDisabled) activeOrd += 1;

      const meta = state.project.assets[aid];
      const name = meta ? meta.orig_name : aid.slice(0, 8);
      const ext = meta ? (meta.ext || "").toLowerCase() : "";
      const isImg = isImageExt(ext);
      const url = `/api/projects/${state.project.id}/assets/${aid}`;
      const hasPrompt = !!(meta && ((meta.prompt && meta.prompt.trim()) || (meta.negative_prompt && meta.negative_prompt.trim())));
      const showPromptBtn = isImg && (slotKey === "first_key" || slotKey === "last_key" || slotKey === "ref_images");
      const chip = document.createElement("div");
      chip.className = "mat-chip" + (isDisabled ? " mat-chip-disabled" : "");
      const tag = isMulti ? (isDisabled ? "OFF: " : `${kindLabel}${activeOrd}: `) : "";
      chip.innerHTML = `
        ${hasToggle ? `<input type="checkbox" class="mat-enable-chk" ${isDisabled ? "" : "checked"} title="チェック時は動画生成に使用します" />` : ""}
        <span class="mat-preview-trigger" title="クリックで拡大表示・再生">
          ${isImg ? `<img src="${url}" />` : `<span>${mediaIcon(ext)}</span>`}
          <span class="mat-name">${escapeHtml(tag + name)}</span>
        </span>
        ${showPromptBtn ? `<button type="button" class="mat-prompt-btn${hasPrompt ? " has-prompt" : ""}" data-act="prompt" title="${hasPrompt ? "生成プロンプト（登録済）を編集" : "生成プロンプトを登録・アップロード"}">📝</button>` : ""}
        <a href="${url}?download=1" title="ダウンロード">⬇</a>
        <button type="button" data-act="remove" title="外す">×</button>
      `;
      if (hasToggle) {
        const chk = chip.querySelector(".mat-enable-chk");
        chk.addEventListener("change", () => {
          const enabled = chk.checked;
          if (slotKey === "first_key") {
            state.disabledMaterials.first_key = !enabled;
          } else if (slotKey === "last_key") {
            state.disabledMaterials.last_key = !enabled;
          } else if (slotKey === "ref_images" || slotKey === "ref_videos") {
            const set = new Set(state.disabledMaterials[slotKey] || []);
            if (enabled) set.delete(idx);
            else set.add(idx);
            state.disabledMaterials[slotKey] = [...set].sort((a, b) => a - b);
          }
          renderMaterialSlots();
          markEnhancedStale();
          schedulePlanPreview();
          flushSaveCutSettings({ force: true });
        });
      }
      chip.querySelector(".mat-preview-trigger").addEventListener("click", () => {
        openMediaModal(url, tag + name, ext);
      });
      const pBtn = chip.querySelector('[data-act="prompt"]');
      if (pBtn) {
        pBtn.addEventListener("click", () => {
          if (window.openAssetPromptModal) window.openAssetPromptModal(aid, tag + name);
        });
      }
      chip.querySelector('[data-act="remove"]').addEventListener("click", () => {
        if (slotEl.id === "slot_first_key") {
          state.assets.first_key = null;
          state.linkSource = null;
          state.disabledMaterials.first_key = false;
        } else if (slotEl.id === "slot_last_key") {
          state.assets.last_key = null;
          state.lastKeyLinkSource = null;
          state.disabledMaterials.last_key = false;
        } else if (slotEl.id === "slot_audio") {
          state.assets.audio = null;
        } else if (slotEl.id === "slot_ref_images") {
          state.assets.ref_images.splice(idx, 1);
          state.disabledMaterials.ref_images = (state.disabledMaterials.ref_images || [])
            .filter((i) => i !== idx)
            .map((i) => (i > idx ? i - 1 : i));
        } else if (slotEl.id === "slot_ref_videos") {
          state.assets.ref_videos.splice(idx, 1);
          state.disabledMaterials.ref_videos = (state.disabledMaterials.ref_videos || [])
            .filter((i) => i !== idx)
            .map((i) => (i > idx ? i - 1 : i));
        }
        renderMaterialSlots();
        renderCuts();
        markEnhancedStale();
        schedulePlanPreview();
        flushSaveCutSettings({ force: true });
      });
      slotEl.appendChild(chip);
    });
  };

  renderOne($("slot_first_key"), state.assets.first_key, false, "", "first_key");
  renderOne($("slot_last_key"), state.assets.last_key, false, "", "last_key");
  {
    const keysEl = $("slot_keys");
    if (keysEl) {
      keysEl.innerHTML = "";
      const kList = normalizeKeysList(state.assets.keys);
      state.assets.keys = kList;
      const aligned = currentAlignedFrames();
      const disKeySet = new Set(dm.keys || []);
      if (!kList.length) {
        keysEl.classList.add("empty");
        keysEl.textContent = t("mat_empty");
      } else {
        keysEl.classList.remove("empty");
        kList.forEach((k) => {
          const meta = state.project.assets[k.asset];
          const name = meta ? meta.orig_name : k.asset;
          const ext = meta ? meta.ext : "";
          const url = `/api/projects/${state.project.id}/assets/${k.asset}`;
          const outOfRange = k.frame_idx >= aligned;
          const isDisabled = disKeySet.has(k.frame_idx);
          const chip = document.createElement("div");
          chip.className =
            "mat-chip" +
            (outOfRange && !isDisabled ? " mat-chip-warn" : "") +
            (isDisabled ? " mat-chip-disabled" : "");
          chip.title = outOfRange
            ? `コマ番号 ${k.frame_idx} が実尺 ${aligned}f (0..${aligned - 1}) を超えています | sha256=${k.asset}`
            : `frame_idx=${k.frame_idx} | cond_t=+${((k.frame_idx * 5) / 3).toFixed(2)} | sha256=${k.asset}`;
          chip.innerHTML = `
            <input type="checkbox" class="mat-enable-chk" ${isDisabled ? "" : "checked"} title="チェック時は動画生成に使用します" />
            <span class="key-frame-tag">f<input type="number" class="key-frame-input" min="0" max="${Math.max(0, aligned - 1)}" value="${k.frame_idx}" /></span>
            <span class="mat-preview-trigger" title="クリックで拡大表示">
              ${meta && isImageExt(ext) ? `<img src="${url}" />` : `<span>${mediaIcon(ext)}</span>`}
              <span class="mat-name">${escapeHtml(name)}</span>
            </span>
            ${outOfRange ? `<span class="badge badge-err">範囲外</span>` : ""}
            <button type="button" class="mat-prompt-btn${meta && meta.prompt && meta.prompt.trim() ? " has-prompt" : ""}" data-act="prompt" title="${meta && meta.prompt && meta.prompt.trim() ? "生成プロンプト（登録済）を編集" : "生成プロンプトを登録・アップロード"}">📝</button>
            <a href="${url}?download=1" title="ダウンロード">⬇</a>
            <button type="button" data-act="remove" title="削除">×</button>
          `;
          const kChk = chip.querySelector(".mat-enable-chk");
          kChk.addEventListener("change", () => {
            const set = new Set(state.disabledMaterials.keys || []);
            if (kChk.checked) set.delete(k.frame_idx);
            else set.add(k.frame_idx);
            state.disabledMaterials.keys = [...set].sort((a, b) => a - b);
            renderMaterialSlots();
            markEnhancedStale();
            schedulePlanPreview();
            flushSaveCutSettings({ force: true });
          });
          chip.querySelector(".mat-preview-trigger").addEventListener("click", () => {
            openMediaModal(url, `[f${k.frame_idx}] ${name}`, ext);
          });
          chip.querySelector('[data-act="prompt"]').addEventListener("click", () => {
            if (window.openAssetPromptModal) window.openAssetPromptModal(k.asset, `[f${k.frame_idx}] ${name}`);
          });
          const fInp = chip.querySelector(".key-frame-input");
          fInp.addEventListener("change", () => {
            const oldF = k.frame_idx;
            const nextF = parseInt(fInp.value, 10);
            const curAligned = currentAlignedFrames();
            if (Number.isNaN(nextF) || nextF < 0 || nextF >= curAligned) {
              showToast(`コマ番号は 0〜${curAligned - 1} の範囲で指定してください`, 3500);
              fInp.value = String(oldF);
              return;
            }
            if (nextF !== oldF && state.assets.keys.some((x) => x.frame_idx === nextF)) {
              showToast(`コマ番号 ${nextF} にはすでに別のキーがあります（同じコマに2枚は置けません）`, 3800);
              fInp.value = String(oldF);
              return;
            }
            k.frame_idx = nextF;
            const dSet = new Set(state.disabledMaterials.keys || []);
            if (dSet.delete(oldF)) dSet.add(nextF);
            state.disabledMaterials.keys = [...dSet].sort((a, b) => a - b);
            if (nextF === 0) {
              state.assets.first_key = null;
              state.linkSource = null;
              state.disabledMaterials.first_key = false;
            }
            if (nextF === curAligned - 1) {
              state.assets.last_key = null;
              state.lastKeyLinkSource = null;
              state.disabledMaterials.last_key = false;
            }
            state.assets.keys = normalizeKeysList(state.assets.keys);
            renderMaterialSlots();
            renderCuts();
            markEnhancedStale();
            schedulePlanPreview();
            flushSaveCutSettings({ force: true });
          });
          chip.querySelector('[data-act="remove"]').addEventListener("click", () => {
            state.assets.keys = (state.assets.keys || []).filter((x) => x.frame_idx !== k.frame_idx);
            state.disabledMaterials.keys = (state.disabledMaterials.keys || []).filter((f) => f !== k.frame_idx);
            renderMaterialSlots();
            renderCuts();
            markEnhancedStale();
            schedulePlanPreview();
            flushSaveCutSettings({ force: true });
          });
          keysEl.appendChild(chip);
        });
      }
    }
  }
  renderOne($("slot_ref_images"), state.assets.ref_images, true, "P", "ref_images");
  renderOne($("slot_ref_videos"), state.assets.ref_videos, true, "V", "ref_videos");
  renderOne($("slot_audio"), state.assets.audio, false, "", "audio");

  // Render named SFX WAV files attached to the current cut (same green D&D / prompt 📝 UX)
  const sfxSlotEl = $("slot_sfx_files");
  if (sfxSlotEl) {
    const curCut = state.project
      ? (state.project.cuts || []).find((c) => c.id === state.selectedCutId)
      : null;
    const sfxList = curCut && Array.isArray(curCut.sfx_files) ? curCut.sfx_files : [];
    sfxSlotEl.innerHTML = "";
    if (!sfxList.length) {
      sfxSlotEl.classList.add("empty");
      sfxSlotEl.textContent = t("mat_empty");
    } else {
      sfxSlotEl.classList.remove("empty");
      sfxList.forEach((entry, idx) => {
        const meta = state.project.assets[entry.asset];
        const ext = meta ? (meta.ext || "wav").toLowerCase() : "wav";
        const url = `/api/projects/${state.project.id}/assets/${entry.asset}`;
        const hasPrompt = !!(meta && ((meta.prompt && meta.prompt.trim()) || (meta.negative_prompt && meta.negative_prompt.trim())));
        const dispName = entry.name || (meta ? meta.orig_name : entry.asset.slice(0, 8));
        const chip = document.createElement("div");
        chip.className = "mat-chip";
        chip.innerHTML = `
          <span class="mat-preview-trigger" title="クリックで再生">
            <span>${mediaIcon(ext)}</span>
          </span>
          <input type="text" class="sfx-chip-name" value="${escapeHtml(entry.name || "")}" placeholder="${escapeHtml(t("sfx_name_ph"))}" />
          <button type="button" class="mat-prompt-btn${hasPrompt ? " has-prompt" : ""}" data-act="prompt" title="${hasPrompt ? "生成プロンプト（登録済）を編集" : "生成プロンプトを登録・アップロード"}">📝</button>
          <a href="${url}?download=1" title="ダウンロード">⬇</a>
          <button type="button" data-act="remove" title="外す">×</button>
        `;
        chip.querySelector(".mat-preview-trigger").addEventListener("click", () => {
          openMediaModal(url, dispName, ext);
        });
        chip.querySelector(".sfx-chip-name").addEventListener("change", async (e) => {
          entry.name = e.target.value.trim();
          await api(`/api/projects/${state.project.id}/cuts/${curCut.id}`, {
            method: "PATCH",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ sfx_files: sfxList }),
          })
            .then((saved) => syncCutRevisionFromResponse(curCut, saved))
            .catch(() => {});
        });
        chip.querySelector('[data-act="prompt"]').addEventListener("click", () => {
          if (window.openAssetPromptModal) window.openAssetPromptModal(entry.asset, dispName);
        });
        chip.querySelector('[data-act="remove"]').addEventListener("click", async () => {
          sfxList.splice(idx, 1);
          renderMaterialSlots();
          await api(`/api/projects/${state.project.id}/cuts/${curCut.id}`, {
            method: "PATCH",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ sfx_files: sfxList }),
          })
            .then((saved) => syncCutRevisionFromResponse(curCut, saved))
            .catch(() => {});
        });
        sfxSlotEl.appendChild(chip);
      });
    }
  }

  const banner = $("linkSourceBanner");
  const bannerParts = [];
  if (state.linkSource) {
    const ls = state.linkSource;
    bannerParts.push(
      ls.is_last_frame
        ? `🔗 Cut #${ls.source_cut_number} の最終フレームをこのカットの開始キーに設定中`
        : `🔗 Cut #${ls.source_cut_number} の ${ls.point_sec.toFixed(2)}s (frame ${ls.point_frame}) から接続（連続レンダリング時に自動トリムされます）`
    );
  }
  if (state.lastKeyLinkSource && state.assets.last_key) {
    bannerParts.push(
      `🔗 Cut #${state.lastKeyLinkSource.source_cut_number} の先頭フレームを終了キーに設定中`
    );
  }
  if (bannerParts.length) {
    $("linkSourceText").textContent = bannerParts.join(" / ");
    banner.classList.remove("hidden");
  } else {
    banner.classList.add("hidden");
  }
}

async function uploadFilesForSlot(slot, files) {
  if (!state.project || !files.length) return;
  const kindMap = {
    first_key: "keyframe",
    last_key: "keyframe",
    keys: "keyframe",
    ref_images: "ref_image",
    ref_videos: "ref_video",
    audio: "audio",
    sfx_files: "audio",
  };
  let keyFrameIdx = null;
  if (slot === "keys") {
    const rawF = parseInt($("addKeyFrameIdx").value, 10);
    const aligned = currentAlignedFrames();
    if (Number.isNaN(rawF) || rawF < 0 || rawF >= aligned) {
      showToast(`コマ番号は 0〜${aligned - 1} の範囲で指定してください（現在の実尺: ${aligned}f）`, 4200);
      return;
    }
    keyFrameIdx = rawF;
  }
  const alignedNow = currentAlignedFrames();
  for (const file of files) {
    try {
      const buf = await file.arrayBuffer();
      const res = await api(`/api/projects/${state.project.id}/assets`, {
        method: "POST",
        headers: {
          "X-Filename": encodeURIComponent(file.name),
          "X-Kind": kindMap[slot] || "file",
        },
        body: buf,
      });
      const asset = res.asset;
      state.project.assets[asset.id] = asset;
      if (slot === "first_key") {
        state.assets.keys = (state.assets.keys || []).filter((k) => k.frame_idx !== 0);
        state.assets.first_key = asset.id;
        state.linkSource = null;
        state.disabledMaterials.first_key = false;
        state.disabledMaterials.keys = (state.disabledMaterials.keys || []).filter((f) => f !== 0);
      } else if (slot === "last_key") {
        state.assets.keys = (state.assets.keys || []).filter((k) => k.frame_idx !== alignedNow - 1);
        state.assets.last_key = asset.id;
        state.lastKeyLinkSource = null;
        state.disabledMaterials.last_key = false;
        state.disabledMaterials.keys = (state.disabledMaterials.keys || []).filter((f) => f !== alignedNow - 1);
      } else if (slot === "keys") {
        state.assets.keys = (state.assets.keys || []).filter((k) => k.frame_idx !== keyFrameIdx);
        state.disabledMaterials.keys = (state.disabledMaterials.keys || []).filter((f) => f !== keyFrameIdx);
        if (keyFrameIdx === 0) {
          state.assets.first_key = null;
          state.linkSource = null;
          state.disabledMaterials.first_key = false;
        }
        if (keyFrameIdx === alignedNow - 1) {
          state.assets.last_key = null;
          state.lastKeyLinkSource = null;
          state.disabledMaterials.last_key = false;
        }
        state.assets.keys.push({ asset: asset.id, frame_idx: keyFrameIdx, strength: 1.0 });
        state.assets.keys = normalizeKeysList(state.assets.keys);
        showToast(`キーフレーム f${keyFrameIdx} に設定: ${file.name}`);
        break;
      } else if (slot === "audio") {
        state.assets.audio = asset.id;
      } else if (slot === "sfx_files") {
        const cut = await ensureSelectedCutRecord();
        if (!Array.isArray(cut.sfx_files)) cut.sfx_files = [];
        const nameInputEl = $("sfxNameInput");
        const customName = nameInputEl ? nameInputEl.value.trim() : "";
        const sfxName = customName || file.name.replace(/\.[^.]+$/, "");
        if (customName && nameInputEl) nameInputEl.value = "";
        cut.sfx_files.push({ name: sfxName, asset: asset.id, prompt: "" });
        const savedSfx = await api(`/api/projects/${state.project.id}/cuts/${cut.id}`, {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ sfx_files: cut.sfx_files }),
        });
        syncCutRevisionFromResponse(cut, savedSfx);
        showToast(`効果音を追加しました: ${sfxName}`);
        renderMaterialSlots();
        continue;
      } else if (slot === "ref_images") {
        if (state.assets.ref_images.length < 9) state.assets.ref_images.push(asset.id);
      } else if (slot === "ref_videos") {
        if (state.assets.ref_videos.length < 3) state.assets.ref_videos.push(asset.id);
      }
      showToast(res.deduplicated ? `既存マテリアルを再利用: ${file.name}` : `アップロード完了: ${file.name}`);
    } catch (e) {
      showToast(`アップロード失敗: ${e.message}`);
    }
  }
  renderMaterialSlots();
  markEnhancedStale();
  schedulePlanPreview();
  await ensureSelectedCutRecord();
  await flushSaveCutSettings({ force: true });
}

function collectRequestPayload() {
  const { width, height } = getWidthHeight();
  const priorityEl = document.querySelector('input[name="priority"]:checked');
  const cutNumVal = $("cutNumberInput").value.trim();
  const cutNum = cutNumVal === "" ? 0 : parseInt(cutNumVal, 10) || 0;
  const offloadRaw = parseInt($("mOffload").value, 10);
  const gpuBus = $("gpuSelect").value || "";
  const gpuInfo =
    gpuBus && state.system && Array.isArray(state.system.gpus)
      ? state.system.gpus.find((g) => g.pci_bus === gpuBus)
      : null;
  return {
    cut_id: state.selectedCutId,
    cut_number: cutNum,
    cut_name: $("cutNameInput").value.trim(),
    gpu_pci_bus: gpuBus,
    gpu_name: (gpuInfo && gpuInfo.name) || "",
    width,
    height,
    res_preset: $("resPreset").value || "1280x704",
    duration_mode: state.durationMode,
    frames: parseInt($("framesInput").value, 10) || 124,
    duration_sec: parseFloat($("secondsInput").value) || 5.0,
    fps: parseInt($("fpsInput").value, 10) || 24,
    seed: parseInt($("seedInput").value, 10) || 0,
    cfg: parseFloat($("cfgInput").value) || 1.0,
    system_prompt_id: $("sysPromptSelect").value || "none",
    system_prompt: $("sysPromptText").value || "",
    prompt: $("promptText").value || "",
    negative_prompt: $("negPromptText").value || "",
    auto_enhance: $("autoEnhanceCheck").checked,
    enhance_style: $("enhanceStyleSelect").value || "h3_enhance",
    enhanced_prompt:
      $("autoEnhanceCheck").checked &&
      state.enhancedSourceKey === currentEnhanceSourceKey() &&
      $("enhancedPromptText").value.trim()
        ? $("enhancedPromptText").value.trim()
        : null,
    enhanced_negative_prompt:
      $("autoEnhanceCheck").checked &&
      state.enhancedSourceKey === currentEnhanceSourceKey() &&
      $("enhancedNegPromptText").value.trim()
        ? $("enhancedNegPromptText").value.trim()
        : null,
    enhanced_source_key:
      $("autoEnhanceCheck").checked &&
      state.enhancedSourceKey === currentEnhanceSourceKey()
        ? state.enhancedSourceKey
        : null,
    param_mode: state.paramMode,
    priority: priorityEl ? priorityEl.value : "speed",
    audio_mode: $("audioModeSelect").value || "auto",
    keep_model: $("keepModelCheck").checked,
    rdna4_fast_mode: !!($("rdna4FastCheck") && $("rdna4FastWrap") && !$("rdna4FastWrap").classList.contains("hidden") && $("rdna4FastCheck").checked),
    assets: getActiveAssetsForGeneration(),
    cut_assets: state.assets,
    disabled_materials: normalizeDisabledMaterials(state.disabledMaterials, state.assets),
    link_source: state.linkSource,
    last_key_link_source: state.lastKeyLinkSource,
    manual_params: {
      model: $("mModel").value,
      lora: $("mLora").value,
      lora_strength: parseFloat($("mLoraStrength").value) || 1.0,
      lora_mode: $("mLoraMode").value,
      extra_lora: $("mExtraLora") ? $("mExtraLora").value : "none",
      extra_lora_strength: $("mExtraLoraStrength") ? (parseFloat($("mExtraLoraStrength").value) || 1.0) : 1.0,
      extra_lora_mode: $("mExtraLoraMode") ? $("mExtraLoraMode").value : "comfy",
      preset: $("mPreset").value,
      steps: parseInt($("mSteps").value, 10) || 4,
      sampler: $("mSampler").value,
      scheduler: $("mScheduler").value,
      attn: $("mAttn").value,
      previz_scale: parseFloat($("mPrevizScale").value) || 0.5,
      offload_layers: Number.isNaN(offloadRaw) ? -1 : offloadRaw,
      sigmas: $("mSigmas").value.trim(),
      video_vae_int8: $("mVaeInt8").checked,
      fl2va_mode: $("mFl2vaMode").checked,
      context_windows: $("mCwMode") ? $("mCwMode").value : "off",
      cw_length: $("mCwLength") ? (parseInt($("mCwLength").value, 10) || 209) : 209,
      cw_overlap: $("mCwOverlap") ? (parseInt($("mCwOverlap").value, 10) || 39) : 39,
      cw_carry: $("mCwCarry") ? (Number.isNaN(parseInt($("mCwCarry").value, 10)) ? 22 : parseInt($("mCwCarry").value, 10)) : 22,
      cw_seq_steps: $("mCwSeqSteps") && $("mCwSeqSteps").value.trim() !== "" ? parseInt($("mCwSeqSteps").value, 10) : null,
      cw_prompts: $("mCwPrompts") ? parseCwPromptsText($("mCwPrompts").value) : [],
      cw_windows: cleanCwWindowsForPayload(),
      guide_video_take_id: (state.guideVideoTakeId || "").trim(),
      guide_video_frames: $("mGuideVideoFrames") ? (parseInt($("mGuideVideoFrames").value, 10) || 22) : 22,
    },
  };
}

function schedulePlanPreview() {
  clearTimeout(state.planTimer);
  state.planTimer = setTimeout(updatePlanPreview, 120);
}

async function updatePlanPreview() {
  if (!state.project) return;
  try {
    const payload = collectRequestPayload();
    const res = await api(`/api/projects/${state.project.id}/preview-plan`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (payload.param_mode === "auto" && res.manual_params && typeof res.manual_params === "object") {
      state.lastAutoManualParams = res.manual_params;
    }
    $("planSummary").textContent = t("plan_summary_fmt", {
      summary: res.summary,
      lora: res.lora,
      frames: res.aligned_frames,
      sec: res.aligned_sec,
    });
    const warnEl = $("planWarning");
    if (res.warning) {
      warnEl.textContent = "⚠ " + res.warning;
      warnEl.classList.remove("hidden");
    } else {
      warnEl.classList.add("hidden");
    }
  } catch (e) {
    $("planSummary").textContent = `プレビュー不可: ${e.message}`;
  }
}

function checkNegCfgHint() {
  const hasNeg = $("negPromptText").value.trim().length > 0;
  const cfg = parseFloat($("cfgInput").value) || 1.0;
  $("btnEnableCfgForNeg").classList.toggle("hidden", !(hasNeg && cfg <= 1.001));
}

function setDurationMode(mode) {
  state.durationMode = mode;
  document.querySelectorAll("[data-durmode]").forEach((b) => {
    b.classList.toggle("active", b.dataset.durmode === mode);
  });
  $("framesField").classList.toggle("hidden", mode !== "frames");
  $("secondsField").classList.toggle("hidden", mode !== "seconds");
  updateDurationDisplay();
  schedulePlanPreview();
}

function setParamMode(mode) {
  state.paramMode = mode;
  document.querySelectorAll("[data-pmode]").forEach((b) => {
    b.classList.toggle("active", b.dataset.pmode === mode);
  });
  $("autoModePanel").classList.toggle("hidden", mode !== "auto");
  $("manualModePanel").classList.toggle("hidden", mode !== "manual");
  schedulePlanPreview();
}

function syncPriorityCardStyles() {
  document.querySelectorAll(".prio-card").forEach((c) => {
    const inp = c.querySelector("input");
    c.classList.toggle("active", inp && inp.checked);
  });
}

const QUEUE_POLL_ACTIVE_MS = 1000;
const QUEUE_POLL_IDLE_MS = 3000;
const QUEUE_POLL_ERROR_MS = 5000;

function resolveJobProjectName(job) {
  if (!job) return "";
  if (job.project_name && String(job.project_name).trim()) {
    return String(job.project_name).trim();
  }
  if (job.project_id === "__remote__") return "Remote";
  if (job.project_id && Array.isArray(state.projects)) {
    const found = state.projects.find((p) => p.id === job.project_id);
    if (found && found.name) return found.name;
  }
  if (state.project && job.project_id === state.project.id && state.project.name) {
    return state.project.name;
  }
  return "";
}

function isOtherProjectJob(job) {
  if (!job || !job.project_id) return false;
  if (job.project_id === "__remote__") return true;
  return !state.project || job.project_id !== state.project.id;
}

function shortProjName(name, maxLen = 18) {
  if (!name) return "";
  return name.length > maxLen ? name.slice(0, maxLen - 1) + "…" : name;
}

function getLiveElapsedSec(job) {
  if (!job) return 0;
  const base = Number(job.elapsed_sec || 0);
  if (job.status === "running" && state.queueFetchedAtMs > 0) {
    const delta = Math.max(0, (performance.now() - state.queueFetchedAtMs) / 1000);
    return base + delta;
  }
  return Math.max(0, base);
}

function formatElapsedSec(sec, opts = {}) {
  const raw = Math.max(0, Number(sec) || 0);
  const total = Math.floor(raw);
  if (total < 60) {
    return opts.showTenths ? `${raw.toFixed(1)}s` : `${total}s`;
  }
  const h = Math.floor(total / 3600);
  const m = Math.floor((total % 3600) / 60);
  const s = total % 60;
  const pad = (n) => String(n).padStart(2, "0");
  return h > 0 ? `${h}:${pad(m)}:${pad(s)}` : `${m}:${pad(s)}`;
}

function getSelectedGpuRunningJob() {
  const q = state.queue || {};
  const lanes = Array.isArray(q.lanes) ? q.lanes : [];
  const selGpuKey = normalizeGpuKey($("gpuSelect") ? $("gpuSelect").value : "");
  const selLane = lanes.find((l) => normalizeGpuKey(l.gpu_pci_bus) === selGpuKey) || null;
  return (selLane && selLane.running) || null;
}

function getPrimaryRunningJob() {
  const q = state.queue || {};
  const runningJobs = Array.isArray(q.running_jobs)
    ? q.running_jobs
    : q.running
      ? [q.running]
      : [];
  return getSelectedGpuRunningJob() || runningJobs[0] || null;
}

function updateQueueElapsedDisplays() {
  const q = state.queue || {};
  const runningJobs = Array.isArray(q.running_jobs)
    ? q.running_jobs
    : q.running
      ? [q.running]
      : [];
  if (!runningJobs.length) {
    syncQueueElapsedTicker(false);
    return;
  }
  const primaryRunning = getPrimaryRunningJob();
  if (primaryRunning) {
    const elapsedText = formatElapsedSec(getLiveElapsedSec(primaryRunning));
    const pctEl = $("queuePctText");
    if (pctEl && !pctEl.classList.contains("hidden")) {
      pctEl.textContent = `${primaryRunning.progress_pct || 0}% (${elapsedText})`;
    }
    const jobElapsedEl = $("jobElapsed");
    if (jobElapsedEl && state.activeJobId === primaryRunning.job_id) {
      jobElapsedEl.textContent = elapsedText;
    }
  }
  const byId = new Map(runningJobs.map((j) => [j.job_id, j]));
  document.querySelectorAll("[data-live-elapsed-jid]").forEach((el) => {
    const job = byId.get(el.dataset.liveElapsedJid);
    if (job) {
      el.textContent = formatElapsedSec(getLiveElapsedSec(job));
    }
  });
}

function syncQueueElapsedTicker(hasRunning) {
  if (hasRunning) {
    if (!state.queueElapsedTimer) {
      state.queueElapsedTimer = setInterval(updateQueueElapsedDisplays, 250);
    }
  } else if (state.queueElapsedTimer) {
    clearInterval(state.queueElapsedTimer);
    state.queueElapsedTimer = null;
  }
}

function renderQueueUI() {
  const q = state.queue || {
    lanes: [],
    running: null,
    running_jobs: [],
    running_count: 0,
    queued: [],
    queued_count: 0,
    active_count: 0,
    recent: [],
    workers: [],
  };
  const lanes = Array.isArray(q.lanes) ? q.lanes : [];
  const runningJobs = Array.isArray(q.running_jobs)
    ? q.running_jobs
    : q.running
      ? [q.running]
      : [];
  const queued = q.queued || [];
  const queuedCount = q.queued_count !== undefined ? q.queued_count : queued.length;
  const runningCount = q.running_count !== undefined ? q.running_count : runningJobs.length;
  const activeCount = q.active_count !== undefined ? q.active_count : queuedCount + runningCount;

  const selGpuKey = normalizeGpuKey($("gpuSelect") ? $("gpuSelect").value : "");
  const selLane = lanes.find((l) => normalizeGpuKey(l.gpu_pci_bus) === selGpuKey) || null;
  const selRunning = (selLane && selLane.running) || null;
  const primaryRunning = selRunning || runningJobs[0] || null;

  syncQueueElapsedTicker(runningJobs.length > 0);

  const bar = $("queueBar");
  const dot = $("queueDot");
  const curLbl = $("queueCurrentLabel");
  const pctEl = $("queuePctText");
  const miniTrack = $("queueMiniTrack");
  const miniFill = $("queueMiniFill");
  const btnCancelCur = $("btnQueueCancelCurrent");
  const countBadge = $("queueCountBadge");
  const toggleBtn = $("btnQueueToggle");
  const clearBtn = $("btnQueueClearWaiting");

  if (bar && dot && curLbl) {
    if (primaryRunning) {
      bar.classList.add("active");
      dot.className = "queue-dot running";
      const gpuTag = `[PCI ${normalizeGpuKey(primaryRunning.gpu_pci_bus)}] `;
      const multiPrefix =
        runningCount > 1
          ? `(${runningCount} GPU 並列) `
          : !selRunning
            ? "(他GPU稼働中) "
            : "";
      const projName = resolveJobProjectName(primaryRunning);
      const projPrefix = isOtherProjectJob(primaryRunning) && projName ? `[${shortProjName(projName)}] ` : "";
      const cutLabel = `#${primaryRunning.cut_number} ${primaryRunning.cut_name || "Cut " + primaryRunning.cut_number}`;
      curLbl.textContent = `${multiPrefix}${gpuTag}${projPrefix}${cutLabel} · ${primaryRunning.phase || t("job_running")}`;
      curLbl.title = `${projName ? `[${projName}] ` : ""}${gpuTag}${cutLabel} · ${primaryRunning.phase || ""}`;
      pctEl.textContent = `${primaryRunning.progress_pct || 0}% (${formatElapsedSec(getLiveElapsedSec(primaryRunning))})`;
      pctEl.classList.remove("hidden");
      miniTrack.classList.remove("hidden");
      miniFill.style.width = `${primaryRunning.progress_pct || 0}%`;
      // A05: Only arm the top-bar direct cancel button when the CURRENTLY SELECTED GPU is running
      if (selRunning) {
        btnCancelCur.classList.remove("hidden");
        btnCancelCur.dataset.targetJobId = selRunning.job_id;
      } else {
        btnCancelCur.classList.add("hidden");
        btnCancelCur.dataset.targetJobId = "";
      }
    } else if (queued.length > 0) {
      bar.classList.add("active");
      dot.className = "queue-dot running";
      const first = queued[0];
      const projName = resolveJobProjectName(first);
      const projPrefix = isOtherProjectJob(first) && projName ? `[${shortProjName(projName)}] ` : "";
      curLbl.textContent = `[PCI ${normalizeGpuKey(first.gpu_pci_bus)}] ${projPrefix}#${first.cut_number} ${first.cut_name || "Cut " + first.cut_number} · ${first.phase || ""}`;
      curLbl.title = `${projName ? `[${projName}] ` : ""}[PCI ${normalizeGpuKey(first.gpu_pci_bus)}] #${first.cut_number} ${first.cut_name || ""}`;
      pctEl.classList.add("hidden");
      miniTrack.classList.add("hidden");
      btnCancelCur.classList.add("hidden");
      btnCancelCur.dataset.targetJobId = "";
    } else {
      bar.classList.remove("active");
      dot.className = "queue-dot idle";
      curLbl.textContent = t("queue_idle");
      curLbl.title = "";
      pctEl.classList.add("hidden");
      miniTrack.classList.add("hidden");
      btnCancelCur.classList.add("hidden");
      btnCancelCur.dataset.targetJobId = "";
    }
  }

  if (countBadge) {
    countBadge.textContent =
      runningCount > 1
        ? `並列 ${runningCount} / 待機 ${queuedCount}`
        : t("queue_waiting_badge", { n: queuedCount });
  }
  if (toggleBtn) {
    toggleBtn.classList.toggle("has-waiting", queuedCount > 0 || runningCount > 1);
  }
  if (clearBtn) {
    clearBtn.classList.toggle("hidden", queuedCount === 0);
  }

  // Generate button reflects whether the CURRENTLY SELECTED GPU has active jobs
  const genBtn = $("btnGenerate");
  const selGpuActive = selLane ? (selLane.active_count || 0) : 0;
  if (genBtn && !state.isSubmittingGen) {
    genBtn.disabled = false;
    genBtn.textContent = selGpuActive > 0 ? t("btn_enqueue") : t("btn_generate");
  }

  updateWorkerResidencyUI(q.worker, q.workers);

  // A05: Center live job panel & cancel button target ONLY the selected GPU's running job
  if (selRunning) {
    state.activeJobId = selRunning.job_id;
    $("jobPanel").classList.remove("hidden");
    $("btnCancelJob").classList.remove("hidden");
    const pName = resolveJobProjectName(selRunning);
    const pPart = isOtherProjectJob(selRunning) && pName ? `${shortProjName(pName)} · ` : "";
    const cutTag = `[PCI ${normalizeGpuKey(selRunning.gpu_pci_bus)} · ${pPart}#${selRunning.cut_number} ${selRunning.cut_name || "Cut " + selRunning.cut_number}] `;
    $("jobPhase").textContent = cutTag + (selRunning.phase || t("job_running"));
    $("jobElapsed").textContent = formatElapsedSec(getLiveElapsedSec(selRunning));
    $("jobProgressBar").style.width = `${selRunning.progress_pct || 0}%`;
    const logEl = $("jobLogs");
    const nextLogs = (selRunning.logs || []).join("\n");
    if (logEl.textContent !== nextLogs) {
      logEl.textContent = nextLogs;
      logEl.scrollTop = logEl.scrollHeight;
    }
  } else {
    state.activeJobId = null;
    $("btnCancelJob").classList.add("hidden");
    const lastFin = (q.recent || []).find((r) => normalizeGpuKey(r.gpu_pci_bus) === selGpuKey);
    if (lastFin && !$("jobPanel").classList.contains("hidden")) {
      const pName = resolveJobProjectName(lastFin);
      const pPart = isOtherProjectJob(lastFin) && pName ? `${shortProjName(pName)} · ` : "";
      const cutTag = `[PCI ${normalizeGpuKey(lastFin.gpu_pci_bus)} · ${pPart}#${lastFin.cut_number} ${lastFin.cut_name || "Cut " + lastFin.cut_number}] `;
      $("jobPhase").textContent = cutTag + (lastFin.phase || lastFin.status);
      $("jobElapsed").textContent = formatElapsedSec(lastFin.elapsed_sec || 0, { showTenths: true });
      if (lastFin.status === "done") {
        $("jobProgressBar").style.width = "100%";
      } else if (lastFin.progress_pct !== undefined) {
        $("jobProgressBar").style.width = `${lastFin.progress_pct}%`;
      }
    }
  }

  // Render per-GPU grouped queue dropdown
  const body = $("queueDropdownBody");
  if (!body) return;
  body.innerHTML = "";

  if (!lanes.length && !runningJobs.length && !queued.length) {
    body.innerHTML = `<div class="hint">${escapeHtml(t("queue_empty_msg"))}</div>`;
    return;
  }

  const jumpToCutIfPresent = async (item) => {
    if (!item || !item.project_id || item.project_id === "__remote__") return;
    closeQueueDropdown();
    if (!state.project || item.project_id !== state.project.id) {
      await flushSaveCutSettings();
      if (!state.projects.some((p) => p.id === item.project_id)) {
        try {
          const data = await api("/api/projects");
          state.projects = data.projects || [];
          renderProjectOptions();
        } catch {}
      }
      const sel = $("projectSelect");
      if (sel && [...sel.options].some((o) => o.value === item.project_id)) {
        sel.value = item.project_id;
      }
      state.selectedCutId = null;
      await loadProject(item.project_id);
    }
    if (!state.project) return;
    const found = (state.project.cuts || []).find(
      (c) => c.id === item.cut_id || c.number === item.cut_number
    );
    if (found) {
      selectCut(found);
    }
  };

  for (const lane of lanes) {
    const gKey = normalizeGpuKey(lane.gpu_pci_bus);
    const lRun = lane.running || null;
    const lQueued = lane.queued || [];
    const lWorker = lane.worker || { alive: false };
    const isSel = gKey === selGpuKey;

    const grp = document.createElement("div");
    grp.className = "queue-gpu-group" + (isSel ? " is-selected-gpu" : "");

    const head = document.createElement("div");
    head.className = "queue-gpu-head";
    const statusParts = [];
    if (lRun) statusParts.push(`<span class="badge badge-accent">実行中 1</span>`);
    if (lQueued.length) statusParts.push(`<span class="badge badge-warn">待機 ${lQueued.length}</span>`);
    if (lWorker.alive) {
      statusParts.push(`<span class="badge badge-ok">常駐: ${escapeHtml(lWorker.loaded_model || "H3")}</span>`);
    }
    head.innerHTML = `
      <div class="queue-gpu-title">
        <span>${escapeHtml(formatGpuBusLabel(gKey))}</span>
        ${statusParts.join("")}
      </div>
      <div class="queue-gpu-actions">
        ${lQueued.length > 0 ? `<button type="button" class="btn btn-xs" data-clear-gpu="${escapeHtml(gKey)}">待機解除</button>` : ""}
        ${lWorker.alive && !lRun && lQueued.length === 0 ? `<button type="button" class="btn btn-xs btn-danger" data-unload-gpu="${escapeHtml(gKey)}">モデル解放</button>` : ""}
      </div>
    `;
    const clrGpuBtn = head.querySelector("[data-clear-gpu]");
    if (clrGpuBtn) {
      clrGpuBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        clearWaitingQueue(gKey);
      });
    }
    const unlGpuBtn = head.querySelector("[data-unload-gpu]");
    if (unlGpuBtn) {
      unlGpuBtn.addEventListener("click", async (e) => {
        e.stopPropagation();
        const ok = await unloadResidentWorker("常駐モデルを解放しました", gKey);
        if (ok) {
          state.keepModelByGpu[gKey] = false;
          localStorage.setItem(`h3rust_keep_model_${gKey}`, "0");
          syncKeepModelForSelectedGpu();
        }
      });
    }
    grp.appendChild(head);

    if (lRun) {
      const runProjName = resolveJobProjectName(lRun);
      const runOther = isOtherProjectJob(lRun);
      const runCanJump = lRun.project_id && lRun.project_id !== "__remote__";
      const card = document.createElement("div");
      card.className = "queue-item is-running" + (runOther ? " is-other-proj" : "");
      card.innerHTML = `
        <div class="queue-item-top">
          <div class="queue-item-title" style="cursor:${runCanJump ? "pointer" : "default"}" title="${runCanJump ? escapeHtml((runProjName ? `[${runProjName}] ` : "") + "クリックで該当プロジェクト・カットへ移動") : ""}">
            ${runProjName ? `<span class="badge queue-proj-badge${runOther ? " is-other-proj" : ""}" title="${escapeHtml(runProjName)}">${escapeHtml(runProjName)}</span>` : ""}
            <span class="cut-num-badge">#${lRun.cut_number}</span>
            <span class="queue-item-cutname">${escapeHtml(lRun.cut_name || "Cut " + lRun.cut_number)}</span>
            <span class="badge badge-accent">${lRun.progress_pct || 0}%</span>
          </div>
          <button type="button" class="btn btn-xs btn-danger" data-cancel-jid="${escapeHtml(lRun.job_id)}">${escapeHtml(t("btn_cancel"))}</button>
        </div>
        <div class="queue-item-phase">
          <span>${escapeHtml(lRun.phase || "")}</span>
          <span data-live-elapsed-jid="${escapeHtml(lRun.job_id)}">${formatElapsedSec(getLiveElapsedSec(lRun))}</span>
        </div>
        <div class="queue-mini-track"><div class="queue-mini-fill" style="width:${lRun.progress_pct || 0}%"></div></div>
        ${lRun.specs ? `<div class="queue-item-meta">${escapeHtml(lRun.specs)}</div>` : ""}
        ${lRun.summary ? `<div class="queue-item-summary">${escapeHtml(lRun.summary)}</div>` : ""}
        ${lRun.prompt_preview ? `<div class="queue-item-prompt">${escapeHtml(lRun.prompt_preview)}</div>` : ""}
      `;
      if (runCanJump) {
        card.querySelector(".queue-item-title").addEventListener("click", () => jumpToCutIfPresent(lRun));
      }
      card.querySelector("[data-cancel-jid]").addEventListener("click", (e) => {
        e.stopPropagation();
        cancelJobById(lRun.job_id);
      });
      grp.appendChild(card);
    }

    if (lQueued.length > 0) {
      lQueued.forEach((item, idx) => {
        const pos = item.queue_position || idx + 1;
        const posLabel = pos === 1 ? t("queue_order_next", { pos }) : t("queue_order_n", { pos });
        const qProjName = resolveJobProjectName(item);
        const qOther = isOtherProjectJob(item);
        const qCanJump = item.project_id && item.project_id !== "__remote__";
        const card = document.createElement("div");
        card.className = "queue-item" + (qOther ? " is-other-proj" : "");
        card.innerHTML = `
          <div class="queue-item-top">
            <div class="queue-item-title" style="cursor:${qCanJump ? "pointer" : "default"}" title="${qCanJump ? escapeHtml((qProjName ? `[${qProjName}] ` : "") + "クリックで該当プロジェクト・カットへ移動") : ""}">
              <span class="badge badge-warn">${escapeHtml(posLabel)}</span>
              ${qProjName ? `<span class="badge queue-proj-badge${qOther ? " is-other-proj" : ""}" title="${escapeHtml(qProjName)}">${escapeHtml(qProjName)}</span>` : ""}
              <span class="cut-num-badge">#${item.cut_number}</span>
              <span class="queue-item-cutname">${escapeHtml(item.cut_name || "Cut " + item.cut_number)}</span>
            </div>
            <button type="button" class="btn btn-xs btn-danger" data-cancel-jid="${escapeHtml(item.job_id)}">${escapeHtml(t("btn_cancel"))}</button>
          </div>
          ${item.specs ? `<div class="queue-item-meta">${escapeHtml(item.specs)}</div>` : ""}
          ${item.summary ? `<div class="queue-item-summary">${escapeHtml(item.summary)}</div>` : ""}
          ${item.prompt_preview ? `<div class="queue-item-prompt">${escapeHtml(item.prompt_preview)}</div>` : ""}
        `;
        if (qCanJump) {
          card.querySelector(".queue-item-title").addEventListener("click", () => jumpToCutIfPresent(item));
        }
        card.querySelector("[data-cancel-jid]").addEventListener("click", (e) => {
          e.stopPropagation();
          cancelJobById(item.job_id);
        });
        grp.appendChild(card);
      });
    } else if (!lRun && lWorker.alive) {
      const hint = document.createElement("div");
      hint.className = "hint";
      hint.textContent = "待機中ジョブなし（モデル常駐中）";
      grp.appendChild(hint);
    }

    body.appendChild(grp);
  }
}

function closeQueueDropdown() {
  const dd = $("queueDropdown");
  const btn = $("btnQueueToggle");
  if (dd) dd.classList.add("hidden");
  if (btn) btn.setAttribute("aria-expanded", "false");
}

async function applyQueueSnapshot(q, opts = {}) {
  if (!q) return;
  const prevTracked = new Map(state.trackedActiveJobs);
  state.queue = q;
  state.queueFetchedAtMs = performance.now();
  updateWorkerResidencyUI(q.worker, q.workers);

  const nextTracked = new Map();
  const runningList = Array.isArray(q.running_jobs)
    ? q.running_jobs
    : q.running
      ? [q.running]
      : [];
  for (const rj of runningList) {
    nextTracked.set(rj.job_id, rj);
  }
  for (const item of q.queued || []) {
    nextTracked.set(item.job_id, item);
  }
  state.trackedActiveJobs = nextTracked;

  renderQueueUI();

  if (opts.skipCompletionEvents) return;

  // Detect any tracked job that just transitioned out of running/queued
  const finishedIds = [];
  for (const jid of prevTracked.keys()) {
    if (!nextTracked.has(jid)) {
      finishedIds.push(jid);
    }
  }

  // Also detect externally started jobs (e.g., via MCP / another tab) for the currently viewed project
  let startedInCurProj = false;
  if (state.project) {
    for (const [jid, job] of nextTracked.entries()) {
      const prev = prevTracked.get(jid);
      if (job.project_id === state.project.id && (!prev || prev.status !== job.status)) {
        startedInCurProj = true;
        break;
      }
    }
  }

  if (!finishedIds.length) {
    if (startedInCurProj && state.project) {
      await loadProject(state.project.id, { preserveForm: true });
    }
    return;
  }

  const recentMap = new Map((q.recent || []).map((r) => [r.job_id, r]));
  const finishedObjs = finishedIds.map((jid) => recentMap.get(jid) || prevTracked.get(jid)).filter(Boolean);
  const curProjAffected = !!(
    state.project && finishedObjs.some((fin) => fin.project_id === state.project.id)
  );
  let refreshedProj = false;
  // A04: Only reload the currently displayed project when a finished job belongs to it
  if (curProjAffected && state.project) {
    await loadProjects(state.project.id, { preserveForm: true });
    refreshedProj = true;
  } else {
    try {
      const data = await api("/api/projects");
      state.projects = data.projects || [];
      renderProjectOptions();
    } catch {}
  }
  try {
    const g = await api("/api/gpus");
    const curBus = $("gpuSelect").value;
    renderGpuSelect(g.gpus || []);
    if (curBus && [...$("gpuSelect").options].some((o) => o.value === curBus)) {
      $("gpuSelect").value = curBus;
    }
    updateWorkerResidencyUI(g.worker, g.workers);
  } catch {}

  for (const jid of finishedIds) {
    const fin = recentMap.get(jid) || prevTracked.get(jid);
    if (!fin) continue;
    const pName = resolveJobProjectName(fin);
    const pPrefix = isOtherProjectJob(fin) && pName ? `[${shortProjName(pName)}] ` : "";
    const cutTag = `${pPrefix}Cut #${fin.cut_number}`;
    if (fin.status === "done") {
      if (refreshedProj && state.project && fin.project_id === state.project.id) {
        const take = state.project.takes.find((x) => x.id === fin.take_id);
        if (take && (!state.selectedCutId || state.selectedCutId === take.cut_id)) {
          playTake(take);
          // A11: Verify full source key (prompt + ref images + videos + style + audio), not just prompt text
          if (
            (take.enhanced_prompt || take.enhanced_negative_prompt) &&
            enhanceSourceKeyFromTake(take) === currentEnhanceSourceKey()
          ) {
            setEnhancedDisplay(take.enhanced_prompt, take.enhanced_negative_prompt, "自動強化済");
            state.enhancedSourceKey = currentEnhanceSourceKey();
          }
        }
      }
      showToast(`${cutTag} の生成完了 (${formatElapsedSec(fin.elapsed_sec || 0, { showTenths: true })})`);
    } else if (fin.status === "cancelled") {
      showToast(`${cutTag} をキャンセルしました`);
    } else if (fin.status === "failed") {
      showToast(`${cutTag} の生成失敗: ${fin.error || "エラー"}`, 5000);
    }
  }
  updateAdjacentKeyframeButtons();
}

async function cancelJobById(jobId) {
  if (!jobId) return;
  try {
    const res = await api(`/api/jobs/${jobId}/cancel`, { method: "POST" });
    if (res.queue) {
      await applyQueueSnapshot(res.queue, { skipCompletionEvents: true });
    }
    if (res.immediate) {
      if (state.project) {
        await loadProject(state.project.id, { preserveForm: true });
      }
      showToast(t("queue_cancelled_toast"));
    } else {
      showToast("キャンセル要求を送信しました");
      ensureQueuePolling();
    }
  } catch (e) {
    showToast(`キャンセル失敗: ${e.message}`, 4500);
  }
}

async function clearWaitingQueue(gpuPciBus = null) {
  if (!gpuPciBus) {
    const waiting = (state.queue && state.queue.queued) || [];
    const hasOtherProj = waiting.some((j) => isOtherProjectJob(j));
    const gpus = new Set(waiting.map((j) => normalizeGpuKey(j.gpu_pci_bus)));
    if (hasOtherProj || gpus.size > 1) {
      const ok = await showConfirmDialog({
        title: "全GPUの待機キュー一括キャンセル",
        message: `待機中ジョブ ${waiting.length} 件（${gpus.size} GPU${hasOtherProj ? "・他プロジェクト含む" : ""}）をすべてキャンセルしますか？`,
        detail: "特定のGPUだけ解除する場合は、各GPU横の「待機解除」ボタンを使用してください。",
        confirmText: "すべてキャンセル",
        danger: true,
      });
      if (!ok) return;
    }
  }
  try {
    const res = await api("/api/queue/clear", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(gpuPciBus ? { gpu_pci_bus: gpuPciBus } : { all: true }),
    });
    if (res.queue) {
      await applyQueueSnapshot(res.queue, { skipCompletionEvents: true });
    }
    if (state.project) {
      await loadProject(state.project.id, { preserveForm: true });
    }
    if (res.cleared > 0) {
      showToast(t("queue_cleared_toast", { n: res.cleared }));
    }
  } catch (e) {
    showToast(`キュークリア失敗: ${e.message}`, 4500);
  }
}

function scheduleNextQueuePoll(delayMs) {
  if (state.jobTimer) {
    clearTimeout(state.jobTimer);
    state.jobTimer = null;
  }
  if (typeof document !== "undefined" && document.hidden) {
    return;
  }
  state.jobTimer = setTimeout(() => {
    state.jobTimer = null;
    refreshQueueNow();
  }, delayMs);
}

async function refreshQueueNow(opts = {}) {
  if (state.queuePollInFlight) return;
  if (state.jobTimer) {
    clearTimeout(state.jobTimer);
    state.jobTimer = null;
  }
  state.queuePollInFlight = true;
  let nextDelay = QUEUE_POLL_IDLE_MS;
  try {
    const q = await api("/api/queue");
    await applyQueueSnapshot(q, opts);
    nextDelay = q && q.active_count > 0 ? QUEUE_POLL_ACTIVE_MS : QUEUE_POLL_IDLE_MS;
  } catch {
    nextDelay = QUEUE_POLL_ERROR_MS;
  } finally {
    state.queuePollInFlight = false;
    scheduleNextQueuePoll(nextDelay);
  }
}

function startQueueBackgroundPolling() {
  const hasActive = !!(state.queue && state.queue.active_count > 0);
  scheduleNextQueuePoll(hasActive ? QUEUE_POLL_ACTIVE_MS : QUEUE_POLL_IDLE_MS);
}

function ensureQueuePolling() {
  refreshQueueNow();
}

function findAdjacentCutTake(direction) {
  if (!state.project) return null;
  const curRaw = parseInt($("cutNumberInput").value, 10);
  const curNum = Number.isNaN(curRaw) ? 0 : curRaw;
  const takes = state.project.takes || [];
  const cuts = state.project.cuts || [];

  const doneTakeForCut = (cut) => {
    if (!cut.active_take_id) return null;
    return (
      takes.find(
        (t) =>
          t.id === cut.active_take_id &&
          t.cut_id === cut.id &&
          t.status === "done" &&
          (t.video_master || t.video_preview)
      ) || null
    );
  };

  const byNum = new Map();
  for (const c of cuts) {
    const t = doneTakeForCut(c);
    if (t) byNum.set(c.number, { cut: c, take: t });
  }
  const candidates = [...byNum.values()].sort((a, b) => a.cut.number - b.cut.number);

  if (direction === "prev") {
    let best = null;
    for (const item of candidates) {
      if (item.cut.number < curNum) best = item;
    }
    return best;
  } else {
    for (const item of candidates) {
      if (item.cut.number > curNum) return item;
    }
    return null;
  }
}

function updateAdjacentKeyframeButtons() {
  const curRaw = parseInt($("cutNumberInput").value, 10);
  const curNum = Number.isNaN(curRaw) ? 0 : curRaw;
  const prevCand = findAdjacentCutTake("prev");
  const nextCand = findAdjacentCutTake("next");

  document.querySelectorAll(".btn-adj-key").forEach((btn) => {
    const dir = btn.dataset.adjDir;
    const cand = dir === "prev" ? prevCand : nextCand;
    btn.disabled = false;
    if (cand) {
      btn.classList.remove("btn-inactive");
      const cutName = cand.cut.name ? ` (${cand.cut.name})` : "";
      if (dir === "prev") {
        btn.textContent = t("adj_prev_cut", { num: cand.cut.number });
        btn.title = t("adj_prev_tip", { num: cand.cut.number, name: cutName });
      } else {
        btn.textContent = t("adj_next_cut", { num: cand.cut.number });
        btn.title = t("adj_next_tip", { num: cand.cut.number, name: cutName });
      }
    } else {
      btn.classList.add("btn-inactive");
      btn.textContent = dir === "prev" ? t("adj_prev_default") : t("adj_next_default");
      btn.title =
        dir === "prev"
          ? t("adj_prev_none_tip", { num: curNum })
          : t("adj_next_none_tip", { num: curNum });
    }
  });
}

async function pickAdjacentCutKeyframe(slot, direction, btn) {
  if (!state.project) return;
  const curRaw = parseInt($("cutNumberInput").value, 10);
  const curNum = Number.isNaN(curRaw) ? 0 : curRaw;
  const cand = findAdjacentCutTake(direction);
  if (!cand) {
    showToast(
      direction === "prev"
        ? t("adj_prev_none_toast", { num: curNum })
        : t("adj_next_none_toast", { num: curNum }),
      4500
    );
    $("cutNumberInput").focus();
    $("cutNumberInput").select();
    return;
  }
  const mode = direction === "prev" ? "last" : "first";
  const origText = btn ? btn.textContent : "";
  if (btn) {
    btn.disabled = true;
    btn.textContent = "抽出中...";
  }
  try {
    const res = await api(`/api/projects/${state.project.id}/extract-frame`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ take_id: cand.take.id, mode }),
    });
    state.project.assets[res.asset.id] = res.asset;
    state.assets[slot] = res.asset.id;
    if (slot === "first_key") state.disabledMaterials.first_key = false;
    if (slot === "last_key") state.disabledMaterials.last_key = false;
    if (slot === "first_key" && direction === "prev") {
      state.linkSource = res.link_source;
    } else if (slot === "last_key" && direction === "next") {
      state.lastKeyLinkSource = res.link_source;
    }
    await ensureSelectedCutRecord();
    markEnhancedStale();
    await flushSaveCutSettings({ force: true });
    renderCuts();
    renderMaterialSlots();
    schedulePlanPreview();
    const slotLabel = slot === "first_key" ? "開始キーフレーム" : "終了キーフレーム";
    const posLabel = direction === "prev" ? "最終フレーム" : "先頭フレーム";
    showToast(`Cut #${cand.cut.number} の${posLabel}を${slotLabel}に設定しました`);
  } catch (e) {
    showToast(`フレーム抽出エラー: ${e.message}`);
  } finally {
    if (btn) btn.textContent = origText;
    updateAdjacentKeyframeButtons();
  }
}

async function extractAndLinkNextCut(mode, explicitSec = null) {
  if (!state.project || !state.selectedTakeId) return;
  try {
    // Save current cut's form state before switching to the next cut
    await flushSaveCutSettings();

    const payload = { take_id: state.selectedTakeId, mode };
    if (mode === "time") payload.time_sec = explicitSec;
    const res = await api(`/api/projects/${state.project.id}/extract-frame`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    state.project.assets[res.asset.id] = res.asset;

    const nextNum = parseInt($("nextCutNumInput").value, 10);
    const targetNum = Number.isNaN(nextNum) ? 1 : nextNum;
    let targetCut = state.project.cuts.find((c) => c.number === targetNum);
    if (!targetCut) {
      targetCut = await api(`/api/projects/${state.project.id}/cuts`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          number: targetNum,
          name: `Cut ${targetNum}`,
          link_source: res.link_source,
        }),
      });
      state.project.cuts.push(targetCut);
      state.project.cuts.sort((a, b) => a.number - b.number);
    }

    // Preserve target cut's own saved settings (or latest take) while updating its Start Keyframe & link
    const existingTake = resolveCutSelectedTake(targetCut);
    const baseSettings =
      targetCut.settings && typeof targetCut.settings === "object"
        ? JSON.parse(JSON.stringify(targetCut.settings))
        : existingTake
          ? settingsFromTake(existingTake)
          : defaultCutSettings();
    baseSettings.assets = baseSettings.assets || {
      first_key: null,
      last_key: null,
      keys: [],
      ref_images: [],
      ref_videos: [],
      audio: null,
      ref_audios: [],
    };
    baseSettings.assets.keys = (baseSettings.assets.keys || []).filter((k) => Number(k.frame_idx) !== 0);
    baseSettings.assets.first_key = res.asset.id;
    baseSettings.link_source = res.link_source;

    const updatedCut = await api(`/api/projects/${state.project.id}/cuts/${targetCut.id}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        link_source: res.link_source,
        settings: baseSettings,
        select: true,
      }),
    });
    const idx = state.project.cuts.findIndex((c) => c.id === updatedCut.id);
    if (idx >= 0) state.project.cuts[idx] = updatedCut;

    renderHistoryFilter();
    updateRenderRangeDefaults();
    selectCut(updatedCut, { skipSavePrev: true, skipPersistSelected: true });
    showToast(
      res.link_source.is_last_frame
        ? `最終フレームを Cut #${targetNum} の開始キーに設定しました`
        : `${res.link_source.point_sec.toFixed(2)}s のフレームを Cut #${targetNum} の開始キーに設定しました`
    );
  } catch (e) {
    showToast(`フレーム抽出エラー: ${e.message}`);
  }
}

function isImageExt(ext) {
  return ["png", "jpg", "jpeg", "webp", "bmp", "gif"].includes((ext || "").toLowerCase());
}

function isVideoExt(ext) {
  return ["mp4", "webm", "mov", "mkv", "avi"].includes((ext || "").toLowerCase());
}

function isAudioExt(ext) {
  return ["wav", "mp3", "flac", "ogg", "m4a", "aac"].includes((ext || "").toLowerCase());
}

function mediaIcon(ext) {
  if (isVideoExt(ext)) return "🎬";
  if (isAudioExt(ext)) return "🔊";
  return "📄";
}

function openTextModal(title, text) {
  const modal = $("mediaModal");
  const body = $("modalBody");
  $("modalTitle").textContent = title || "テキスト";
  $("modalDownloadBtn").classList.add("hidden");
  body.innerHTML = "";
  const pre = document.createElement("pre");
  pre.style.cssText = "margin:0;max-width:80vw;max-height:72vh;overflow:auto;white-space:pre-wrap;color:#e6ebf5;font-size:13px;line-height:1.6;";
  pre.textContent = text || "";
  body.appendChild(pre);
  modal.classList.remove("hidden");
}

function openPopupForCurrentPlayer(explicitStartSec = null) {
  if (!state.currentPlayer) return;
  const mainVid = $("mainVideo");
  const startTime =
    explicitStartSec !== null
      ? explicitStartSec
      : mainVid && !Number.isNaN(mainVid.currentTime)
        ? mainVid.currentTime
        : 0;
  if (mainVid && !mainVid.paused) {
    mainVid.pause();
  }
  openMediaModal(state.currentPlayer.url, state.currentPlayer.title, "mp4", {
    downloadUrl: state.currentPlayer.downloadUrl,
    startTime,
    syncBackToMain: true,
  });
}

let modalSyncBackToMain = false;

function openMediaModal(url, title, ext, opts = {}) {
  const modal = $("mediaModal");
  const body = $("modalBody");
  modalSyncBackToMain = !!opts.syncBackToMain;
  $("modalTitle").textContent = title || "Preview";
  $("modalDownloadBtn").classList.remove("hidden");
  $("modalDownloadBtn").href = opts.downloadUrl || `${url}?download=1`;
  body.innerHTML = "";
  if (isImageExt(ext)) {
    const img = document.createElement("img");
    img.src = url;
    img.alt = title || "";
    body.appendChild(img);
  } else if (isVideoExt(ext)) {
    const vid = document.createElement("video");
    vid.src = url;
    vid.controls = true;
    vid.autoplay = true;
    vid.playsInline = true;
    if (opts.startTime && opts.startTime > 0) {
      vid.addEventListener(
        "loadedmetadata",
        () => {
          try {
            vid.currentTime = Math.min(opts.startTime, vid.duration || opts.startTime);
          } catch {}
        },
        { once: true }
      );
    }
    body.appendChild(vid);
  } else if (isAudioExt(ext)) {
    const aud = document.createElement("audio");
    aud.src = url;
    aud.controls = true;
    aud.autoplay = true;
    body.appendChild(aud);
  } else {
    body.innerHTML = `<div class="hint">Preview not supported in browser. Use Download instead.</div>`;
  }
  modal.classList.remove("hidden");
}

function closeMediaModal() {
  const modal = $("mediaModal");
  const body = $("modalBody");
  const mainVid = $("mainVideo");
  body.querySelectorAll("video, audio").forEach((el) => {
    try {
      if (modalSyncBackToMain && el.tagName === "VIDEO" && mainVid && !Number.isNaN(el.currentTime)) {
        mainVid.currentTime = el.currentTime;
      }
      el.pause();
      el.src = "";
    } catch {}
  });
  modalSyncBackToMain = false;
  body.innerHTML = "";
  modal.classList.add("hidden");
}

function escapeHtml(str) {
  return String(str || "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

let activeAppDialog = null;

function openAppDialog(opts) {
  return new Promise((resolve) => {
    if (activeAppDialog) {
      activeAppDialog.finish(null);
    }
    const modal = $("appDialogModal");
    $("appDialogTitle").textContent = opts.title || "確認";
    $("appDialogMessage").textContent = opts.message || "";

    const detailEl = $("appDialogDetail");
    if (opts.detail) {
      detailEl.textContent = opts.detail;
      detailEl.classList.remove("hidden");
    } else {
      detailEl.textContent = "";
      detailEl.classList.add("hidden");
    }

    const listEl = $("appDialogList");
    listEl.innerHTML = "";
    if (opts.items && opts.items.length) {
      for (const item of opts.items) {
        const li = document.createElement("li");
        li.textContent = item;
        listEl.appendChild(li);
      }
      listEl.classList.remove("hidden");
    } else {
      listEl.classList.add("hidden");
    }

    const fieldsEl = $("appDialogFields");
    fieldsEl.innerHTML = "";
    const inputMap = {};
    if (opts.fields && opts.fields.length) {
      for (const f of opts.fields) {
        const wrap = document.createElement("div");
        wrap.className = "field";
        wrap.style.marginBottom = "0";
        const lbl = document.createElement("label");
        lbl.textContent = f.label || f.key;
        const inp = document.createElement("input");
        inp.type = f.type || "text";
        inp.value = f.value != null ? String(f.value) : "";
        if (f.placeholder) inp.placeholder = f.placeholder;
        wrap.appendChild(lbl);
        wrap.appendChild(inp);
        fieldsEl.appendChild(wrap);
        inputMap[f.key] = inp;
      }
      fieldsEl.classList.remove("hidden");
    } else {
      fieldsEl.classList.add("hidden");
    }

    const btnCancel = $("btnAppDialogCancel");
    const btnConfirm = $("btnAppDialogConfirm");
    btnCancel.textContent = opts.cancelText || t("dlg_cancel");
    btnConfirm.textContent = opts.confirmText || t("dlg_ok");
    btnConfirm.className = opts.danger ? "btn btn-sm btn-danger" : "btn btn-sm btn-primary";

    const finish = (accepted) => {
      if (!activeAppDialog) return;
      activeAppDialog = null;
      modal.classList.add("hidden");
      if (!accepted) {
        resolve(opts.mode === "confirm" ? false : null);
      } else if (opts.mode === "confirm") {
        resolve(true);
      } else {
        const out = {};
        for (const [k, inp] of Object.entries(inputMap)) {
          out[k] = inp.value;
        }
        resolve(out);
      }
    };

    activeAppDialog = { finish, mode: opts.mode };
    modal.classList.remove("hidden");

    const firstInput = Object.values(inputMap)[0];
    if (firstInput) {
      firstInput.focus();
      firstInput.select();
    } else if (opts.danger) {
      btnCancel.focus();
    } else {
      btnConfirm.focus();
    }
  });
}

function showConfirmDialog(opts) {
  return openAppDialog({ ...opts, mode: "confirm" });
}

function showInputDialog(opts) {
  return openAppDialog({ ...opts, mode: "input" });
}

function bindEvents() {
  $("btnAppDialogCancel").addEventListener("click", () => activeAppDialog && activeAppDialog.finish(false));
  $("btnCloseAppDialog").addEventListener("click", () => activeAppDialog && activeAppDialog.finish(false));
  $("btnAppDialogConfirm").addEventListener("click", () => activeAppDialog && activeAppDialog.finish(true));
  $("appDialogModal").addEventListener("click", (e) => {
    if (e.target === $("appDialogModal") && activeAppDialog) activeAppDialog.finish(false);
  });
  $("appDialogFields").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && activeAppDialog) {
      e.preventDefault();
      activeAppDialog.finish(true);
    }
  });

  // Top-right Generation Queue Dropdown & Cancel Controls
  const queueDd = $("queueDropdown");
  const queueToggleBtn = $("btnQueueToggle");
  const toggleQueueDropdown = (e) => {
    e.stopPropagation();
    const open = queueDd.classList.contains("hidden");
    closeSettingsMenu();
    queueDd.classList.toggle("hidden", !open);
    queueToggleBtn.setAttribute("aria-expanded", open ? "true" : "false");
    if (open) {
      renderQueueUI();
      refreshQueueNow();
    }
  };
  queueToggleBtn.addEventListener("click", toggleQueueDropdown);
  $("queueBarSummary").addEventListener("click", toggleQueueDropdown);
  queueDd.addEventListener("click", (e) => e.stopPropagation());
  $("btnQueueCancelCurrent").addEventListener("click", (e) => {
    e.stopPropagation();
    const targetId = e.currentTarget.dataset.targetJobId;
    if (targetId) {
      cancelJobById(targetId);
    }
  });
  $("btnQueueClearWaiting").addEventListener("click", (e) => {
    e.stopPropagation();
    clearWaitingQueue();
  });

  // Top-right Settings Gear & Language selector
  const gearBtn = $("btnSettingsGear");
  const settingsPop = $("settingsPopover");
  const closeSettingsMenu = () => {
    settingsPop.classList.add("hidden");
    gearBtn.setAttribute("aria-expanded", "false");
  };
  gearBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    closeQueueDropdown();
    const open = settingsPop.classList.contains("hidden");
    settingsPop.classList.toggle("hidden", !open);
    gearBtn.setAttribute("aria-expanded", open ? "true" : "false");
    syncLangMenuUI();
  });
  settingsPop.addEventListener("click", (e) => e.stopPropagation());
  document.addEventListener("click", () => {
    if (!settingsPop.classList.contains("hidden")) closeSettingsMenu();
    if (!queueDd.classList.contains("hidden")) closeQueueDropdown();
  });
  document.querySelectorAll(".lang-option").forEach((btn) => {
    btn.addEventListener("click", () => {
      const lang = btn.dataset.lang;
      if (window.H3I18N) {
        window.H3I18N.setLang(lang);
        refreshLocalizedUI();
        closeSettingsMenu();
        showToast(t("toast_lang_changed"));
      }
    });
  });

  $("projectSelect").addEventListener("change", async (e) => {
    await flushSaveCutSettings();
    state.selectedCutId = null;
    await loadProject(e.target.value);
    renderQueueUI();
    refreshQueueNow();
  });
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) {
      if (state.jobTimer) {
        clearTimeout(state.jobTimer);
        state.jobTimer = null;
      }
    } else {
      refreshQueueNow();
    }
  });
  window.addEventListener("focus", () => {
    if (!document.hidden) {
      refreshQueueNow();
    }
  });
  window.addEventListener("beforeunload", () => {
    flushSaveCutSettings({ keepalive: true });
  });
  $("btnNewProject").addEventListener("click", async () => {
    const vals = await showInputDialog({
      title: t("dlg_new_proj_title"),
      message: t("dlg_new_proj_msg"),
      fields: [
        {
          key: "name",
          label: t("dlg_new_proj_field"),
          type: "text",
          value: t("dlg_new_proj_default"),
        },
      ],
      confirmText: t("dlg_create_btn"),
    });
    if (!vals || !vals.name.trim()) return;
    const p = await api("/api/projects", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name: vals.name.trim() }),
    });
    await loadProjects(p.id);
    showToast(`プロジェクト「${p.name}」を作成しました`);
  });

  // Project Backup & Restore Modals
  let currentBackupInfo = null;
  let isRestoringProject = false;

  function fmtBytes(n) {
    const v = Number(n) || 0;
    if (v >= 1024 * 1024 * 1024) return `${(v / (1024 * 1024 * 1024)).toFixed(2)} GiB`;
    if (v >= 1024 * 1024) return `${(v / (1024 * 1024)).toFixed(1)} MiB`;
    if (v >= 1024) return `${(v / 1024).toFixed(1)} KiB`;
    return `${v} B`;
  }

  function updateBackupSizeEstimate() {
    if (!currentBackupInfo) return;
    const info = currentBackupInfo;
    const incHist = $("bkIncludeHistory").checked;
    const incRend = $("bkIncludeRenders").checked;
    const assetsBytes = incHist ? info.all_assets_bytes : info.cut_assets_bytes;
    const histBytes = incHist ? info.outputs_bytes : 0;
    const rendBytes = incRend ? info.renders_bytes : 0;
    const total = assetsBytes + histBytes + rendBytes;
    $("bkHistorySize").textContent = incHist
      ? `履歴 ${info.take_count}件 (${fmtBytes(info.outputs_bytes)}) ＋ 全素材 ${info.all_assets_count}件 (${fmtBytes(info.all_assets_bytes)})`
      : `OFF時: カット設定＆参照素材 ${info.cut_assets_count}件のみ (${fmtBytes(info.cut_assets_bytes)})`;
    $("bkRendersSize").textContent = `連続レンダリング ${info.render_count}本 (${fmtBytes(info.renders_bytes)})`;
    $("bkEstTotal").textContent = `約 ${fmtBytes(total)}`;
  }

  function closeBackupModal() {
    $("backupModal").classList.add("hidden");
  }

  function fmtUnixLocal(ts) {
    if (!ts) return "—";
    const d = new Date(ts * 1000);
    const pad = (n) => String(n).padStart(2, "0");
    return `${d.getFullYear()}/${pad(d.getMonth() + 1)}/${pad(d.getDate())} ${pad(d.getHours())}:${pad(d.getMinutes())}:${pad(d.getSeconds())}`;
  }

  function alignCutDefaultDimJs(v) {
    return Math.max(256, Math.min(1920, Math.floor((v + 16) / 32) * 32));
  }
  function updatePdRenderHint() {
    const hintEl = $("pdRenderCutDefaultHint");
    if (!hintEl) return;
    const rw = Math.max(64, Math.min(3840, Math.floor((parseInt($("pdRenderWidth").value, 10) || 1280) / 2) * 2));
    const rh = Math.max(64, Math.min(3840, Math.floor((parseInt($("pdRenderHeight").value, 10) || 704) / 2) * 2));
    const rf = Math.max(1, Math.min(120, parseInt($("pdRenderFps").value, 10) || 24));
    const cw = alignCutDefaultDimJs(rw);
    const ch = alignCutDefaultDimJs(rh);
    const cf = Math.max(8, Math.min(60, rf));
    if (cw === rw && ch === rh && cf === rf) {
      hintEl.textContent = `連続レンダリング出力・新規カット既定ともに ${rw}×${rh} / ${rf}fps が適用されます。`;
    } else {
      hintEl.textContent = `連続レンダリング出力: ${rw}×${rh} / ${rf}fps（新規カット既定: ${cw}×${ch} / ${cf}fps・H3 32倍数補正）`;
    }
  }
  function syncPdPresetFromInputs() {
    const rw = parseInt($("pdRenderWidth").value, 10) || 1280;
    const rh = parseInt($("pdRenderHeight").value, 10) || 704;
    const key = `${rw}x${rh}`;
    const sel = $("pdResPreset");
    sel.value = [...sel.options].some((o) => o.value === key) ? key : "custom";
    updatePdRenderHint();
  }
  $("pdResPreset").addEventListener("change", () => {
    const v = $("pdResPreset").value;
    if (v && v !== "custom" && v.includes("x")) {
      const [w, h] = v.split("x").map((n) => parseInt(n, 10));
      if (w && h) {
        $("pdRenderWidth").value = w;
        $("pdRenderHeight").value = h;
      }
    }
    updatePdRenderHint();
  });
  $("pdRenderWidth").addEventListener("input", syncPdPresetFromInputs);
  $("pdRenderHeight").addEventListener("input", syncPdPresetFromInputs);
  $("pdRenderFps").addEventListener("input", updatePdRenderHint);

  function setPdTab(tab) {
    document.querySelectorAll(".pd-tab").forEach((b) => {
      b.classList.toggle("active", b.dataset.pdTab === tab);
    });
    $("pdTabBasic").classList.toggle("hidden", tab !== "basic");
    $("pdTabScript").classList.toggle("hidden", tab !== "script");
    if ($("pdTabScriptHist")) $("pdTabScriptHist").classList.toggle("hidden", tab !== "script_history");
    if ($("pdTabPrevizHist")) $("pdTabPrevizHist").classList.toggle("hidden", tab !== "previz_history");
  }
  document.querySelectorAll(".pd-tab").forEach((b) => {
    b.addEventListener("click", () => setPdTab(b.dataset.pdTab));
  });

  function renderProjectHistoryList(containerId, entries, removeFieldKey, label) {
    const wrap = $(containerId);
    if (!wrap) return;
    wrap.innerHTML = "";
    const arr = Array.isArray(entries) ? entries : [];
    if (!arr.length) {
      wrap.innerHTML = `<div class="hint" style="margin:2px 0">まだ更新歴はありません。</div>`;
      return;
    }
    // Display newest first with 1-based revision index
    for (let i = arr.length - 1; i >= 0; i--) {
      const e = arr[i];
      const card = document.createElement("div");
      card.className = "hist-entry-card";
      const bodyHtml = renderMarkdown(e.content || "");
      card.innerHTML = `
        <div class="hist-entry-head">
          <span><strong>#${i + 1}</strong> · ${escapeHtml(fmtUnixLocal(e.created_at))}</span>
          <button type="button" class="btn btn-xs btn-danger" data-act="del" title="削除">🗑</button>
        </div>
        <div class="hist-entry-body md-preview" style="border:none;background:transparent;padding:0;min-height:0">${bodyHtml || escapeHtml(e.content || "")}</div>
      `;
      card.querySelector('[data-act="del"]').addEventListener("click", async () => {
        if (!state.project) return;
        try {
          const updated = await api(`/api/projects/${state.project.id}`, {
            method: "PATCH",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ [removeFieldKey]: e.id }),
          });
          state.project.script_history = updated.script_history || [];
          state.project.previz_history = updated.previz_history || [];
          state.project.updated_at = updated.updated_at;
          renderProjectHistoryLists();
          showToast(`${label}を削除しました`);
        } catch (err) {
          showToast(`削除失敗: ${err.message}`, 4500);
        }
      });
      wrap.appendChild(card);
    }
  }

  function renderProjectHistoryLists() {
    if (!state.project) return;
    renderProjectHistoryList("pdScriptHistList", state.project.script_history, "remove_script_history_id", "脚本更新歴");
    renderProjectHistoryList("pdPrevizHistList", state.project.previz_history, "remove_previz_history_id", "プリビズ更新歴");
    if (typeof renderPdExpandHistoryList === "function" && !$("pdExpandModal").classList.contains("hidden")) {
      renderPdExpandHistoryList();
    }
  }

  async function appendProjectHistoryEntry(fieldKey, inputId, prefix, label) {
    if (!state.project) return false;
    const text = $(inputId).value.trim();
    if (!text) {
      showToast(`${label}の更新内容を入力してください`);
      return false;
    }
    try {
      const updated = await api(`/api/projects/${state.project.id}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ [fieldKey]: text }),
      });
      state.project.script_history = updated.script_history || [];
      state.project.previz_history = updated.previz_history || [];
      state.project.updated_at = updated.updated_at;
      $("pdUpdatedAt").textContent = fmtUnixLocal(updated.updated_at);
      $(inputId).value = "";
      setMdFieldMode(prefix, "raw");
      renderProjectHistoryLists();
      showToast(`${label}を追加しました`);
      return true;
    } catch (err) {
      showToast(`追加失敗: ${err.message}`, 4500);
      return false;
    }
  }
  $("btnAddScriptHistory").addEventListener("click", () => {
    appendProjectHistoryEntry("append_script_history", "pdScriptHistNewInput", "pdScriptHistNew", "脚本更新歴");
  });
  $("btnAddPrevizHistory").addEventListener("click", () => {
    appendProjectHistoryEntry("append_previz_history", "pdPrevizHistNewInput", "pdPrevizHistNew", "プリビズ更新歴");
  });

  // Full-size Expand Popup for Project Script, Script History, and Previz History
  const pdExpandState = {
    kind: null, // "script" | "script_history" | "previz_history"
    scriptMode: "preview", // "raw" | "preview" | "split"
    search: "",
  };

  function renderPdExpandScriptPreview() {
    const pv = $("pdExpandScriptPreview");
    const raw = $("pdExpandScriptInput").value;
    const html = renderMarkdown(raw);
    if (html) {
      pv.innerHTML = html;
      pv.classList.remove("md-empty");
    } else {
      pv.textContent = "(未記入)";
      pv.classList.add("md-empty");
    }
  }

  function setPdExpandScriptMode(mode) {
    pdExpandState.scriptMode = mode;
    document.querySelectorAll("#pdExpandScriptModes [data-exp-mode]").forEach((b) => {
      b.classList.toggle("active", b.dataset.expMode === mode);
    });
    const ta = $("pdExpandScriptInput");
    const pv = $("pdExpandScriptPreview");
    ta.classList.toggle("hidden", mode === "preview");
    pv.classList.toggle("hidden", mode === "raw");
    if (mode !== "raw") renderPdExpandScriptPreview();
  }

  function renderPdExpandHistoryList() {
    if (!state.project) return;
    if (pdExpandState.kind !== "script_history" && pdExpandState.kind !== "previz_history") return;
    const isScript = pdExpandState.kind === "script_history";
    const entries = isScript ? (state.project.script_history || []) : (state.project.previz_history || []);
    const removeKey = isScript ? "remove_script_history_id" : "remove_previz_history_id";
    const label = isScript ? "脚本更新歴" : "プリビズ更新歴";
    const q = pdExpandState.search.trim().toLowerCase();
    const wrap = $("pdExpandHistList");
    wrap.innerHTML = "";
    const filtered = [];
    for (let i = entries.length - 1; i >= 0; i--) {
      const e = entries[i];
      if (!q || (e.content || "").toLowerCase().includes(q) || fmtUnixLocal(e.created_at).toLowerCase().includes(q)) {
        filtered.push({ entry: e, num: i + 1 });
      }
    }
    $("pdExpandHistCount").textContent = q
      ? `${filtered.length} / ${entries.length}件`
      : `${entries.length}件`;
    if (!filtered.length) {
      wrap.innerHTML = `<div class="hint" style="margin:4px 0">${entries.length ? "一致する更新歴はありません。" : "まだ更新歴はありません。"}</div>`;
      return;
    }
    for (const { entry: e, num } of filtered) {
      const card = document.createElement("div");
      card.className = "hist-entry-card";
      const bodyHtml = renderMarkdown(e.content || "");
      card.innerHTML = `
        <div class="hist-entry-head">
          <span><strong>#${num}</strong> · ${escapeHtml(fmtUnixLocal(e.created_at))}</span>
          <button type="button" class="btn btn-xs btn-danger" data-act="del" title="削除">🗑</button>
        </div>
        <div class="hist-entry-body md-preview" style="border:none;background:transparent;padding:0;min-height:0">${bodyHtml || escapeHtml(e.content || "")}</div>
      `;
      card.querySelector('[data-act="del"]').addEventListener("click", async () => {
        if (!state.project) return;
        try {
          const updated = await api(`/api/projects/${state.project.id}`, {
            method: "PATCH",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ [removeKey]: e.id }),
          });
          state.project.script_history = updated.script_history || [];
          state.project.previz_history = updated.previz_history || [];
          state.project.updated_at = updated.updated_at;
          $("pdUpdatedAt").textContent = fmtUnixLocal(updated.updated_at);
          renderProjectHistoryLists();
          showToast(`${label}を削除しました`);
        } catch (err) {
          showToast(`削除失敗: ${err.message}`, 4500);
        }
      });
      wrap.appendChild(card);
    }
  }

  function isPdExpandTextKind(kind) {
    return kind === "script" || kind === "pd_comment" || kind === "cd_comment";
  }

  function closePdExpandModal() {
    if (pdExpandState.kind === "script") {
      $("pdScriptInput").value = $("pdExpandScriptInput").value;
      const pv = $("pdScriptPreview");
      if (pv && !pv.classList.contains("hidden")) setMdFieldMode("pdScript", "preview");
    } else if (pdExpandState.kind === "pd_comment") {
      $("pdCommentInput").value = $("pdExpandScriptInput").value;
      const pv = $("pdCommentPreview");
      if (pv && !pv.classList.contains("hidden")) setMdFieldMode("pdComment", "preview");
    } else if (pdExpandState.kind === "cd_comment") {
      $("cdCommentInput").value = $("pdExpandScriptInput").value;
      const pv = $("cdCommentPreview");
      if (pv && !pv.classList.contains("hidden")) setMdFieldMode("cdComment", "preview");
    }
    pdExpandState.kind = null;
    $("pdExpandModal").classList.add("hidden");
  }

  function openPdExpandModal(kind) {
    if (!state.project) return;
    pdExpandState.kind = kind;
    pdExpandState.search = "";
    const isText = isPdExpandTextKind(kind);
    $("pdExpandScriptPane").classList.toggle("hidden", !isText);
    $("pdExpandScriptModes").classList.toggle("hidden", !isText);
    $("btnPdExpandSaveScript").classList.toggle("hidden", !isText);
    $("pdExpandHistPane").classList.toggle("hidden", isText);

    if (isText) {
      let srcVal = "";
      if (kind === "script") {
        $("pdExpandTitle").textContent = `${t("pd_script_label")} — ${state.project.name || ""}`;
        srcVal = $("pdScriptInput").value;
      } else if (kind === "pd_comment") {
        $("pdExpandTitle").textContent = `📝 ${t("pd_comment_label")} — ${state.project.name || ""}`;
        srcVal = $("pdCommentInput").value;
      } else if (kind === "cd_comment") {
        const cutNum = $("cdNumberInput") ? $("cdNumberInput").value : "";
        const cutName = $("cdNameInput") ? $("cdNameInput").value : "";
        $("pdExpandTitle").textContent = `💬 Cut #${cutNum}${cutName ? ` (${cutName})` : ""} ${t("cd_comment_label")}`;
        srcVal = $("cdCommentInput").value;
      }
      $("pdExpandScriptInput").value = srcVal;
      setPdExpandScriptMode(srcVal.trim() ? "preview" : "raw");
    } else {
      const isScriptHist = kind === "script_history";
      $("pdExpandTitle").textContent = `${isScriptHist ? t("pd_script_hist_label") : t("pd_previz_hist_label")} — ${state.project.name || ""}`;
      $("pdExpandHistAddTitle").textContent = isScriptHist ? "脚本更新歴を追加" : "プリビズ更新歴を追加";
      $("pdExpandHistSearch").value = "";
      $("pdExpandHistNewInput").value = "";
      setMdFieldMode("pdExpandHistNew", "raw");
      $("pdExpandHistAddBox").classList.add("hidden");
      renderPdExpandHistoryList();
    }
    $("pdExpandModal").classList.remove("hidden");
  }

  $("btnExpandPdScript").addEventListener("click", () => openPdExpandModal("script"));
  if ($("btnExpandPdComment")) $("btnExpandPdComment").addEventListener("click", () => openPdExpandModal("pd_comment"));
  if ($("btnExpandCdComment")) $("btnExpandCdComment").addEventListener("click", () => openPdExpandModal("cd_comment"));
  $("btnExpandPdScriptHist").addEventListener("click", () => openPdExpandModal("script_history"));
  $("btnExpandPdPrevizHist").addEventListener("click", () => openPdExpandModal("previz_history"));
  $("btnClosePdExpand").addEventListener("click", closePdExpandModal);
  $("btnClosePdExpandFoot").addEventListener("click", closePdExpandModal);
  $("pdExpandModal").addEventListener("click", (e) => {
    if (e.target === $("pdExpandModal")) closePdExpandModal();
  });
  document.querySelectorAll("#pdExpandScriptModes [data-exp-mode]").forEach((btn) => {
    btn.addEventListener("click", () => setPdExpandScriptMode(btn.dataset.expMode));
  });
  $("pdExpandScriptInput").addEventListener("input", () => {
    const val = $("pdExpandScriptInput").value;
    if (pdExpandState.kind === "script") $("pdScriptInput").value = val;
    else if (pdExpandState.kind === "pd_comment") $("pdCommentInput").value = val;
    else if (pdExpandState.kind === "cd_comment") $("cdCommentInput").value = val;
    if (pdExpandState.scriptMode !== "raw") {
      renderPdExpandScriptPreview();
    }
  });
  $("btnPdExpandSaveScript").addEventListener("click", async () => {
    if (!state.project) return;
    const textVal = $("pdExpandScriptInput").value;
    try {
      if (pdExpandState.kind === "script") {
        $("pdScriptInput").value = textVal;
        const updated = await api(`/api/projects/${state.project.id}`, {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ script: textVal }),
        });
        state.project.script = updated.script || "";
        state.project.updated_at = updated.updated_at;
        $("pdUpdatedAt").textContent = fmtUnixLocal(updated.updated_at);
        showToast("プロジェクト脚本を保存しました");
      } else if (pdExpandState.kind === "pd_comment") {
        $("pdCommentInput").value = textVal;
        const updated = await api(`/api/projects/${state.project.id}`, {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ comment: textVal }),
        });
        state.project.comment = updated.comment || "";
        state.project.updated_at = updated.updated_at;
        $("pdUpdatedAt").textContent = fmtUnixLocal(updated.updated_at);
        showToast("プロジェクトコメントを保存しました");
      } else if (pdExpandState.kind === "cd_comment") {
        $("cdCommentInput").value = textVal;
        if (editingCutDetailsId) {
          const updated = await api(`/api/projects/${state.project.id}/cuts/${editingCutDetailsId}`, {
            method: "PATCH",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ comment: textVal }),
          });
          const c = (state.project.cuts || []).find((x) => x.id === editingCutDetailsId);
          if (c) {
            c.comment = updated.comment || textVal;
            syncCutRevisionFromResponse(c, updated);
          }
          if ($("cdUpdatedAt") && updated.updated_at) $("cdUpdatedAt").textContent = fmtUnixLocal(updated.updated_at);
          showToast("カットコメントを保存しました");
        }
      }
    } catch (e) {
      showToast(`保存失敗: ${e.message}`, 5000);
    }
  });
  $("pdExpandHistSearch").addEventListener("input", (e) => {
    pdExpandState.search = e.target.value;
    renderPdExpandHistoryList();
  });
  $("btnPdExpandToggleAdd").addEventListener("click", () => {
    const box = $("pdExpandHistAddBox");
    box.classList.toggle("hidden");
    if (!box.classList.contains("hidden")) {
      $("pdExpandHistNewInput").focus();
    }
  });
  $("btnPdExpandHistAddSubmit").addEventListener("click", async () => {
    if (pdExpandState.kind === "script_history") {
      const ok = await appendProjectHistoryEntry("append_script_history", "pdExpandHistNewInput", "pdExpandHistNew", "脚本更新歴");
      if (ok) $("pdExpandHistAddBox").classList.add("hidden");
    } else if (pdExpandState.kind === "previz_history") {
      const ok = await appendProjectHistoryEntry("append_previz_history", "pdExpandHistNewInput", "pdExpandHistNew", "プリビズ更新歴");
      if (ok) $("pdExpandHistAddBox").classList.add("hidden");
    }
  });
  $("btnPdExpandCopy").addEventListener("click", async () => {
    if (!state.project) return;
    let text = "";
    if (isPdExpandTextKind(pdExpandState.kind)) {
      text = $("pdExpandScriptInput").value;
    } else if (pdExpandState.kind === "script_history" || pdExpandState.kind === "previz_history") {
      const entries = pdExpandState.kind === "script_history"
        ? (state.project.script_history || [])
        : (state.project.previz_history || []);
      const title = pdExpandState.kind === "script_history" ? "# 脚本更新歴" : "# プリビズ更新歴";
      text = `${title}\n\n` + entries.map((e, i) => `## #${i + 1} [${fmtUnixLocal(e.created_at)}]\n\n${(e.content || "").trim()}`).join("\n\n");
    }
    try {
      await navigator.clipboard.writeText(text);
      showToast("Markdown をクリップボードにコピーしました");
    } catch (e) {
      showToast(`コピー失敗: ${e.message}`, 4000);
    }
  });

  function closeProjectDetailsModal() {
    $("projectDetailsModal").classList.add("hidden");
  }
  function openProjectDetailsModal(initialTab = "basic") {
    if (!state.project) return showToast("プロジェクトが選択されていません");
    $("pdNameInput").value = state.project.name || "";
    $("pdWorkTitleInput").value = state.project.work_title || "";
    $("pdCommentInput").value = state.project.comment || "";
    $("pdScriptInput").value = state.project.script || "";
    $("pdScriptHistNewInput").value = "";
    $("pdPrevizHistNewInput").value = "";
    setMdFieldMode("pdComment", "raw");
    setMdFieldMode("pdScript", "raw");
    setMdFieldMode("pdScriptHistNew", "raw");
    setMdFieldMode("pdPrevizHistNew", "raw");
    renderProjectHistoryLists();
    const rw = state.project.render_width || state.project.default_width || 1280;
    const rh = state.project.render_height || state.project.default_height || 704;
    const rf = state.project.render_fps || state.project.default_fps || 24;
    $("pdRenderWidth").value = rw;
    $("pdRenderHeight").value = rh;
    $("pdRenderFps").value = rf;
    syncPdPresetFromInputs();
    $("pdCreatedAt").textContent = fmtUnixLocal(state.project.created_at);
    $("pdUpdatedAt").textContent = fmtUnixLocal(state.project.updated_at);
    setPdTab(initialTab);
    $("projectDetailsModal").classList.remove("hidden");
  }
  $("btnProjectDetails").addEventListener("click", () => openProjectDetailsModal("basic"));
  $("btnPdOpenReviewSummary").addEventListener("click", () => {
    closeProjectDetailsModal();
    openReviewSummaryModal();
  });
  $("btnCloseProjectDetails").addEventListener("click", closeProjectDetailsModal);
  $("btnCancelProjectDetails").addEventListener("click", closeProjectDetailsModal);
  $("projectDetailsModal").addEventListener("click", (e) => {
    if (e.target === $("projectDetailsModal")) closeProjectDetailsModal();
  });
  $("btnSaveProjectDetails").addEventListener("click", async () => {
    if (!state.project) return;
    const name = $("pdNameInput").value.trim();
    if (!name) return showToast("プロジェクト名を入力してください");
    const rwRaw = parseInt($("pdRenderWidth").value, 10);
    const rhRaw = parseInt($("pdRenderHeight").value, 10);
    const rfRaw = parseInt($("pdRenderFps").value, 10);
    if (!rwRaw || rwRaw < 64 || rwRaw > 3840 || !rhRaw || rhRaw < 64 || rhRaw > 3840) {
      return showToast("出力幅・高さは 64〜3840 の範囲で指定してください");
    }
    if (!rfRaw || rfRaw < 1 || rfRaw > 120) {
      return showToast("出力 FPS は 1〜120 の範囲で指定してください");
    }
    const payload = {
      name,
      work_title: $("pdWorkTitleInput").value.trim(),
      comment: $("pdCommentInput").value,
      script: $("pdScriptInput").value,
      render_width: rwRaw,
      render_height: rhRaw,
      render_fps: rfRaw,
    };
    const pendingSh = $("pdScriptHistNewInput").value.trim();
    if (pendingSh) payload.append_script_history = pendingSh;
    const pendingPh = $("pdPrevizHistNewInput").value.trim();
    if (pendingPh) payload.append_previz_history = pendingPh;
    try {
      const updated = await api(`/api/projects/${state.project.id}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      state.project.name = updated.name;
      state.project.work_title = updated.work_title;
      state.project.comment = updated.comment;
      state.project.script = updated.script || "";
      state.project.script_history = updated.script_history || [];
      state.project.previz_history = updated.previz_history || [];
      state.project.render_width = updated.render_width;
      state.project.render_height = updated.render_height;
      state.project.render_fps = updated.render_fps;
      state.project.default_width = updated.default_width;
      state.project.default_height = updated.default_height;
      state.project.default_fps = updated.default_fps;
      state.project.updated_at = updated.updated_at;
      updateSeqRenderMetaBar();
      if (typeof updateSeqEditHeaderMeta === "function") updateSeqEditHeaderMeta();
      await loadProjects(state.project.id);
      closeProjectDetailsModal();
      showToast("プロジェクト詳細を保存しました");
    } catch (e) {
      showToast(`保存失敗: ${e.message}`, 5000);
    }
  });

  function renderInlineMd(escapedLine) {
    let s = escapedLine;
    // Inline code (protect first via placeholder)
    const codes = [];
    s = s.replace(/`([^`]+)`/g, (_, c) => {
      codes.push(`<code>${c}</code>`);
      return `\u0000C${codes.length - 1}\u0000`;
    });
    // Links [text](url) — allow http/https/mailto only
    s = s.replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+|mailto:[^\s)]+)\)/g, '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>');
    // Bold, italic, strikethrough
    s = s.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
    s = s.replace(/~~([^~]+)~~/g, "<del>$1</del>");
    s = s.replace(/(^|[^*])\*([^*\n]+)\*/g, "$1<em>$2</em>");
    s = s.replace(/\u0000C(\d+)\u0000/g, (_, i) => codes[Number(i)]);
    return s;
  }

  function renderMarkdown(raw) {
    const src = String(raw || "").replace(/\r\n/g, "\n");
    if (!src.trim()) return "";
    const lines = src.split("\n");
    const out = [];
    let inCode = false;
    let codeBuf = [];
    let listType = null;
    const closeList = () => {
      if (listType) {
        out.push(`</${listType}>`);
        listType = null;
      }
    };
    const isTableSep = (ln) => /^\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)+\|?\s*$/.test(ln);
    const splitTableRow = (ln) =>
      ln.trim().replace(/^\|/, "").replace(/\|$/, "").split("|").map((c) => c.trim());

    for (let i = 0; i < lines.length; i++) {
      const line = lines[i];
      if (/^```/.test(line.trim())) {
        if (inCode) {
          out.push(`<pre><code>${escapeHtml(codeBuf.join("\n"))}</code></pre>`);
          codeBuf = [];
          inCode = false;
        } else {
          closeList();
          inCode = true;
        }
        continue;
      }
      if (inCode) {
        codeBuf.push(line);
        continue;
      }
      if (!line.trim()) {
        closeList();
        continue;
      }
      // Horizontal rule
      if (/^\s*([-*_])\s*\1\s*\1[\s\-*_]*$/.test(line)) {
        closeList();
        out.push("<hr />");
        continue;
      }
      // Table
      if (line.includes("|") && i + 1 < lines.length && isTableSep(lines[i + 1])) {
        closeList();
        const headCells = splitTableRow(line).map((c) => `<th>${renderInlineMd(escapeHtml(c))}</th>`).join("");
        const bodyRows = [];
        i += 2;
        while (i < lines.length && lines[i].trim() && lines[i].includes("|")) {
          const cells = splitTableRow(lines[i]).map((c) => `<td>${renderInlineMd(escapeHtml(c))}</td>`).join("");
          bodyRows.push(`<tr>${cells}</tr>`);
          i++;
        }
        i--;
        out.push(`<table><thead><tr>${headCells}</tr></thead><tbody>${bodyRows.join("")}</tbody></table>`);
        continue;
      }
      // Heading
      const hm = line.match(/^(#{1,4})\s+(.*)$/);
      if (hm) {
        closeList();
        const lvl = hm[1].length;
        out.push(`<h${lvl}>${renderInlineMd(escapeHtml(hm[2]))}</h${lvl}>`);
        continue;
      }
      // Blockquote
      const bq = line.match(/^>\s?(.*)$/);
      if (bq) {
        closeList();
        out.push(`<blockquote>${renderInlineMd(escapeHtml(bq[1]))}</blockquote>`);
        continue;
      }
      // Task list item
      const tm = line.match(/^\s*[-*]\s+\[([ xX])\]\s+(.*)$/);
      if (tm) {
        if (listType !== "ul") {
          closeList();
          out.push("<ul>");
          listType = "ul";
        }
        const checked = tm[1].toLowerCase() === "x" ? "checked" : "";
        out.push(`<li class="md-task"><input type="checkbox" disabled ${checked} /> ${renderInlineMd(escapeHtml(tm[2]))}</li>`);
        continue;
      }
      // Unordered list
      const ul = line.match(/^\s*[-*+]\s+(.*)$/);
      if (ul) {
        if (listType !== "ul") {
          closeList();
          out.push("<ul>");
          listType = "ul";
        }
        out.push(`<li>${renderInlineMd(escapeHtml(ul[1]))}</li>`);
        continue;
      }
      // Ordered list
      const ol = line.match(/^\s*\d+\.\s+(.*)$/);
      if (ol) {
        if (listType !== "ol") {
          closeList();
          out.push("<ol>");
          listType = "ol";
        }
        out.push(`<li>${renderInlineMd(escapeHtml(ol[1]))}</li>`);
        continue;
      }
      // Paragraph (collapse consecutive non-blank lines with <br />)
      closeList();
      const para = [renderInlineMd(escapeHtml(line))];
      while (
        i + 1 < lines.length &&
        lines[i + 1].trim() &&
        !/^(```|#{1,4}\s|>\s?|\s*[-*+]\s|\s*\d+\.\s)/.test(lines[i + 1])
      ) {
        i++;
        para.push(renderInlineMd(escapeHtml(lines[i])));
      }
      out.push(`<p>${para.join("<br />")}</p>`);
    }
    if (inCode) {
      out.push(`<pre><code>${escapeHtml(codeBuf.join("\n"))}</code></pre>`);
    }
    closeList();
    return out.join("");
  }

  function setMdFieldMode(prefix, mode) {
    const ta = $(`${prefix}Input`);
    const pv = $(`${prefix}Preview`);
    const wrap = document.querySelector(`.md-toggle[data-md-for="${prefix}"]`);
    if (!ta || !pv || !wrap) return;
    wrap.querySelectorAll(".md-tab").forEach((b) => {
      b.classList.toggle("active", b.dataset.mdMode === mode);
    });
    if (mode === "preview") {
      const html = renderMarkdown(ta.value);
      if (html) {
        pv.innerHTML = html;
        pv.classList.remove("md-empty");
      } else {
        pv.textContent = "(なし)";
        pv.classList.add("md-empty");
      }
      ta.classList.add("hidden");
      pv.classList.remove("hidden");
    } else {
      pv.classList.add("hidden");
      ta.classList.remove("hidden");
    }
  }

  document.querySelectorAll(".md-toggle").forEach((wrap) => {
    const prefix = wrap.dataset.mdFor;
    wrap.querySelectorAll(".md-tab").forEach((btn) => {
      btn.addEventListener("click", () => setMdFieldMode(prefix, btn.dataset.mdMode));
    });
  });

  // Structured JSON dialogue form/JSON editor
  let dialogueEntries = [];
  let dialogueMode = "form";

  function parseDialogueRaw(raw) {
    const s = String(raw || "").trim();
    if (!s) return [];
    if (s.startsWith("[")) {
      try {
        const arr = JSON.parse(s);
        if (Array.isArray(arr)) {
          return arr.map((item) => {
            const out = {
              speaker: String(item.speaker || "").trim(),
              text: String(item.text || ""),
              emotion_tags: Array.isArray(item.emotion_tags) ? item.emotion_tags.map(String) : [],
              style_tags: Array.isArray(item.style_tags) ? item.style_tags.map(String) : [],
            };
            if (item.id != null && String(item.id).trim()) out.id = String(item.id).trim();
            if (item.acting != null && String(item.acting).trim()) out.acting = String(item.acting).trim();
            if (item.timecode != null && String(item.timecode).trim()) out.timecode = String(item.timecode).trim();
            if (typeof item.start_sec === "number" && Number.isFinite(item.start_sec)) out.start_sec = item.start_sec;
            if (typeof item.end_sec === "number" && Number.isFinite(item.end_sec)) out.end_sec = item.end_sec;
            return out;
          });
        }
      } catch {}
    }
    return [{ speaker: "", text: s, emotion_tags: [], style_tags: [] }];
  }

  function cleanDialogueEntries(entries) {
    return entries.map((e) => {
      const out = {
        speaker: String(e.speaker || "").trim(),
        text: String(e.text || ""),
        emotion_tags: Array.isArray(e.emotion_tags) ? e.emotion_tags : [],
        style_tags: Array.isArray(e.style_tags) ? e.style_tags : [],
      };
      if (e.id && String(e.id).trim()) out.id = String(e.id).trim();
      if (e.acting && String(e.acting).trim()) out.acting = String(e.acting).trim();
      if (e.timecode && String(e.timecode).trim()) out.timecode = String(e.timecode).trim();
      if (typeof e.start_sec === "number" && Number.isFinite(e.start_sec)) out.start_sec = e.start_sec;
      if (typeof e.end_sec === "number" && Number.isFinite(e.end_sec)) out.end_sec = e.end_sec;
      return out;
    });
  }

  function splitTags(str) {
    return String(str || "")
      .split(/[,、]/)
      .map((x) => x.trim())
      .filter(Boolean);
  }

  function renderDialogueForm() {
    const box = $("cdDialogueRows");
    box.innerHTML = "";
    dialogueEntries.forEach((entry, idx) => {
      const row = document.createElement("div");
      row.className = "dl-row";
      row.innerHTML = `
        <div class="dl-row-top">
          <input type="text" data-dl-k="id" style="max-width:74px" placeholder="ID (D001)" value="${escapeHtml(entry.id || "")}" />
          <input type="text" data-dl-k="speaker" placeholder="${escapeHtml(t("dl_speaker_ph"))}" value="${escapeHtml(entry.speaker || "")}" />
          <input type="text" data-dl-k="timecode" style="max-width:96px" placeholder="時刻 (00:12+04)" value="${escapeHtml(entry.timecode || "")}" />
          <input type="text" data-dl-k="emotion_tags" placeholder="${escapeHtml(t("dl_emotion_ph"))}" value="${escapeHtml((entry.emotion_tags || []).join(", "))}" />
          <input type="text" data-dl-k="style_tags" placeholder="${escapeHtml(t("dl_style_ph"))}" value="${escapeHtml((entry.style_tags || []).join(", "))}" />
          <button type="button" class="btn btn-xs btn-danger" data-dl-del="${idx}">×</button>
        </div>
        <div class="dl-row-top" style="margin-top:4px">
          <input type="text" data-dl-k="acting" placeholder="演技指示（任意: 例 目をそらしながら）" value="${escapeHtml(entry.acting || "")}" />
          <input type="number" data-dl-k="start_sec" style="max-width:86px" step="0.05" min="0" placeholder="開始(s)" value="${entry.start_sec ?? ""}" />
          <input type="number" data-dl-k="end_sec" style="max-width:86px" step="0.05" min="0" placeholder="終了(s)" value="${entry.end_sec ?? ""}" />
        </div>
        <textarea rows="2" data-dl-k="text" placeholder="${escapeHtml(t("dl_text_ph"))}">${escapeHtml(entry.text || "")}</textarea>
      `;
      row.querySelectorAll("[data-dl-k]").forEach((el) => {
        el.addEventListener("input", () => {
          const k = el.dataset.dlK;
          if (k === "emotion_tags" || k === "style_tags") {
            dialogueEntries[idx][k] = splitTags(el.value);
          } else if (k === "start_sec" || k === "end_sec") {
            const n = parseFloat(el.value);
            if (el.value.trim() !== "" && Number.isFinite(n) && n >= 0) {
              dialogueEntries[idx][k] = Math.round(n * 1000) / 1000;
            } else {
              delete dialogueEntries[idx][k];
            }
          } else {
            dialogueEntries[idx][k] = el.value;
          }
          $("cdDialogueInput").value = dialogueEntries.length
            ? JSON.stringify(cleanDialogueEntries(dialogueEntries), null, 2)
            : "";
        });
      });
      row.querySelector("[data-dl-del]").addEventListener("click", () => {
        dialogueEntries.splice(idx, 1);
        renderDialogueForm();
        $("cdDialogueInput").value = dialogueEntries.length
          ? JSON.stringify(cleanDialogueEntries(dialogueEntries), null, 2)
          : "";
      });
      box.appendChild(row);
    });
  }

  function renderDialoguePreview(entries) {
    const pv = $("cdDialoguePreview");
    if (!pv) return;
    if (!entries.length) {
      pv.textContent = "(なし)";
      pv.classList.add("md-empty");
      return;
    }
    pv.classList.remove("md-empty");
    pv.innerHTML = entries
      .map((entry) => {
        const speaker = (entry.speaker || "").trim() || "（話者未指定）";
        const idTag = entry.id ? `<span class="badge" style="font-size:10px">${escapeHtml(entry.id)}</span>` : "";
        const timeParts = [];
        if (entry.timecode) timeParts.push(entry.timecode);
        if (entry.start_sec != null || entry.end_sec != null) {
          timeParts.push(`${entry.start_sec ?? 0}s〜${entry.end_sec ?? ""}s`);
        }
        const timeTag = timeParts.length ? `<span class="seq-row-sub">[${escapeHtml(timeParts.join(" / "))}]</span>` : "";
        const emoTags = (entry.emotion_tags || [])
          .filter(Boolean)
          .map((x) => `<span class="dl-tag-emotion">${escapeHtml(x)}</span>`)
          .join("");
        const styTags = (entry.style_tags || [])
          .filter(Boolean)
          .map((x) => `<span class="dl-tag-style">${escapeHtml(x)}</span>`)
          .join("");
        const actingHtml = entry.acting
          ? `<div class="seq-row-sub" style="margin:2px 0">🎭 ${escapeHtml(entry.acting)}</div>`
          : "";
        const text = escapeHtml(entry.text || "");
        return `
          <div class="dl-pv-item">
            <div class="dl-pv-head">
              ${idTag}
              <span class="dl-pv-speaker">${escapeHtml(speaker)}</span>
              ${timeTag}${emoTags}${styTags}
            </div>
            ${actingHtml}
            <div class="dl-pv-text">${text || '<span style="color:var(--muted)">(本文なし)</span>'}</div>
          </div>
        `;
      })
      .join("");
  }

  function setDialogueMode(mode) {
    if (dialogueMode === "json" && mode !== "json") {
      const raw = $("cdDialogueInput").value.trim();
      if (raw) {
        try {
          const arr = JSON.parse(raw);
          if (!Array.isArray(arr)) throw new Error("JSON 配列である必要があります");
          dialogueEntries = parseDialogueRaw(raw);
        } catch (err) {
          showToast(`セリフ JSON が不正です: ${err.message}`, 4000);
          return;
        }
      } else {
        dialogueEntries = [];
      }
      if (mode === "form") renderDialogueForm();
    } else if (mode === "json") {
      $("cdDialogueInput").value = dialogueEntries.length
        ? JSON.stringify(dialogueEntries, null, 2)
        : "";
    }
    if (mode === "preview") {
      renderDialoguePreview(dialogueEntries);
    }
    dialogueMode = mode;
    document.querySelectorAll("#cdDialogueToggle .md-tab").forEach((b) => {
      b.classList.toggle("active", b.dataset.dlMode === mode);
    });
    $("cdDialogueFormWrap").classList.toggle("hidden", mode !== "form");
    $("cdDialogueInput").classList.toggle("hidden", mode !== "json");
    $("cdDialoguePreview").classList.toggle("hidden", mode !== "preview");
  }

  document.querySelectorAll("#cdDialogueToggle .md-tab").forEach((btn) => {
    btn.addEventListener("click", () => setDialogueMode(btn.dataset.dlMode));
  });
  $("btnAddDialogueRow").addEventListener("click", () => {
    dialogueEntries.push({ speaker: "", text: "", emotion_tags: [], style_tags: [] });
    renderDialogueForm();
    $("cdDialogueInput").value = JSON.stringify(dialogueEntries, null, 2);
  });

  function formatNowLocalStamp() {
    const d = new Date();
    const p = (n) => String(n).padStart(2, "0");
    return `${d.getFullYear()}-${p(d.getMonth() + 1)}-${p(d.getDate())} ${p(d.getHours())}:${p(d.getMinutes())}`;
  }
  function quickAppendMdLine(appendInputId, targetPrefix) {
    const inp = $(appendInputId);
    const ta = $(`${targetPrefix}Input`);
    if (!inp || !ta) return false;
    const text = inp.value.trim();
    if (!text) return false;
    const line = `- [${formatNowLocalStamp()}] ${text}`;
    ta.value = ta.value.trim() ? `${ta.value.replace(/\s+$/, "")}\n${line}` : line;
    inp.value = "";
    const pv = $(`${targetPrefix}Preview`);
    if (pv && !pv.classList.contains("hidden")) {
      setMdFieldMode(targetPrefix, "preview");
    }
    return true;
  }
  $("btnCdReviewAppend").addEventListener("click", () => {
    quickAppendMdLine("cdReviewAppendInput", "cdReviewNotes");
  });
  $("cdReviewAppendInput").addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      e.preventDefault();
      quickAppendMdLine("cdReviewAppendInput", "cdReviewNotes");
    }
  });
  $("btnCdRevisionAppend").addEventListener("click", () => {
    quickAppendMdLine("cdRevisionAppendInput", "cdRevision");
  });
  $("cdRevisionAppendInput").addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      e.preventDefault();
      quickAppendMdLine("cdRevisionAppendInput", "cdRevision");
    }
  });

  let editingCutDetailsId = null;
  function closeCutDetailsModal() {
    editingCutDetailsId = null;
    $("cutDetailsModal").classList.add("hidden");
  }
  window.openCutDetailsModal = (c) => {
    if (!state.project || !c) return;
    editingCutDetailsId = c.id;
    $("cdModalTitle").textContent = `${t("cd_modal_title")} — #${c.number} ${c.name || ""}`.trim();
    $("cdNumberInput").value = c.number;
    $("cdNameInput").value = c.name || `Cut ${c.number}`;
    $("cdSceneNumInput").value = c.scene_number || "";
    $("cdSceneNameInput").value = c.scene_name || "";
    $("cdScriptInput").value = c.script || "";
    dialogueEntries = parseDialogueRaw(c.dialogue || "");
    $("cdDialogueInput").value = dialogueEntries.length
      ? JSON.stringify(dialogueEntries, null, 2)
      : "";
    renderDialogueForm();
    setDialogueMode("form");
    $("cdReviewNotesInput").value = c.review_notes || "";
    $("cdReviewAppendInput").value = "";
    $("cdRevisionInput").value = c.revision_history || "";
    $("cdRevisionAppendInput").value = "";
    $("cdCommentInput").value = c.comment || "";
    $("cdCreatedAt").textContent = fmtUnixLocal(c.created_at);
    $("cdUpdatedAt").textContent = fmtUnixLocal(c.updated_at || c.created_at);
    setMdFieldMode("cdScript", "raw");
    setMdFieldMode("cdReviewNotes", "raw");
    setMdFieldMode("cdRevision", "raw");
    setMdFieldMode("cdComment", "raw");
    $("cutDetailsModal").classList.remove("hidden");
  };
  $("btnCloseCutDetails").addEventListener("click", closeCutDetailsModal);
  $("btnCancelCutDetails").addEventListener("click", closeCutDetailsModal);
  $("cutDetailsModal").addEventListener("click", (e) => {
    if (e.target === $("cutDetailsModal")) closeCutDetailsModal();
  });
  $("btnSaveCutDetails").addEventListener("click", async () => {
    if (!state.project || !editingCutDetailsId) return;
    const newNum = parseInt($("cdNumberInput").value, 10);
    if (Number.isNaN(newNum)) return showToast("Cut # must be a number");
    const newName = $("cdNameInput").value.trim() || `Cut ${newNum}`;
    // Auto-append any pending text typed in the quick-append boxes before saving
    quickAppendMdLine("cdReviewAppendInput", "cdReviewNotes");
    quickAppendMdLine("cdRevisionAppendInput", "cdRevision");
    let dialoguePayload = "";
    if (dialogueMode === "json") {
      const raw = $("cdDialogueInput").value.trim();
      if (raw) {
        try {
          const parsed = JSON.parse(raw);
          if (!Array.isArray(parsed)) throw new Error("JSON 配列である必要があります");
          dialoguePayload = parsed;
        } catch (err) {
          return showToast(`セリフ JSON が不正です: ${err.message}`, 4000);
        }
      }
    } else {
      dialoguePayload = dialogueEntries;
    }
    try {
      await api(`/api/projects/${state.project.id}/cuts/${editingCutDetailsId}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          number: newNum,
          name: newName,
          scene_number: $("cdSceneNumInput").value.trim(),
          scene_name: $("cdSceneNameInput").value.trim(),
          script: $("cdScriptInput").value,
          dialogue: dialoguePayload,
          review_notes: $("cdReviewNotesInput").value,
          revision_history: $("cdRevisionInput").value,
          comment: $("cdCommentInput").value,
        }),
      });
      const wasSelected = state.selectedCutId === editingCutDetailsId;
      await loadProject(state.project.id, { preserveForm: true });
      if (wasSelected) {
        $("cutNumberInput").value = newNum;
        $("cutNameInput").value = newName;
        sessionStorage.setItem(`h3rust_cut_${state.project.id}`, String(newNum));
      }
      updateAdjacentKeyframeButtons();
      closeCutDetailsModal();
      if (!$("reviewSummaryModal").classList.contains("hidden")) {
        await refreshReviewSummaryData();
      }
      showToast(`カット詳細を保存しました (#${newNum})`);
    } catch (e) {
      showToast(`保存失敗: ${e.message}`, 5000);
    }
  });

  // Unified Project History & Review Notes Summary Modal
  const reviewSummaryState = {
    data: null,
    tab: "script_history", // script_history | previz_history | cuts
    filter: "all", // all | review_notes | revision_history | with_any
    search: "",
    showScript: false,
  };

  function setReviewSummaryTab(tab) {
    reviewSummaryState.tab = tab;
    document.querySelectorAll("[data-rs-tab]").forEach((b) => {
      b.classList.toggle("active", b.dataset.rsTab === tab);
    });
    if ($("rsCutFilterGroup")) {
      $("rsCutFilterGroup").classList.toggle("hidden", tab !== "cuts");
    }
    renderReviewSummaryBody();
  }

  function renderReviewSummaryBody() {
    const d = reviewSummaryState.data;
    const statsEl = $("rsStatsBar");
    const bodyEl = $("rsUnifiedBody");
    if (!d) return;
    const st = d.stats || {};
    statsEl.innerHTML = `
      <span class="badge">脚本更新: ${st.script_history_count ?? 0}件</span>
      <span class="badge">プリビズ更新: ${st.previz_history_count ?? 0}件</span>
      <span class="badge">カット更新: ${st.total_cuts ?? 0}</span>
      <span class="badge" style="border-color:rgba(245,158,11,.5);color:#fbbf24">指摘事項あり: ${st.cuts_with_review_notes ?? 0}カット</span>
      <span class="badge">修正歴あり: ${st.cuts_with_revisions ?? 0}カット</span>
    `;
    if ($("rsTabScriptCount")) $("rsTabScriptCount").textContent = String(st.script_history_count ?? 0);
    if ($("rsTabPrevizCount")) $("rsTabPrevizCount").textContent = String(st.previz_history_count ?? 0);
    if ($("rsTabCutsCount")) $("rsTabCutsCount").textContent = String(st.total_cuts ?? 0);
    if ($("rsCutFilterGroup")) {
      $("rsCutFilterGroup").classList.toggle("hidden", reviewSummaryState.tab !== "cuts");
    }

    const q = reviewSummaryState.search.trim().toLowerCase();
    const matchText = (txt) => !q || String(txt || "").toLowerCase().includes(q);

    bodyEl.innerHTML = "";

    // Optional Project Script section
    if (reviewSummaryState.showScript) {
      const sec = document.createElement("div");
      sec.className = "rs-section";
      const hasScript = (d.script || "").trim().length > 0;
      sec.innerHTML = `
        <h3>📜 プロジェクト脚本</h3>
        <div class="md-preview">${hasScript ? renderMarkdown(d.script) : '<span class="md-empty">（未記入）</span>'}</div>
      `;
      bodyEl.appendChild(sec);
    }

    // Helper for Project Script History & Previz History sections
    const renderHistSec = (title, list) => {
      const sec = document.createElement("div");
      sec.className = "rs-section";
      const filtered = (list || []).filter((e) => matchText(e.content) || matchText(e.created_at_iso));
      let inner = `<h3>${escapeHtml(title)} (${filtered.length}件)</h3>`;
      if (!filtered.length) {
        inner += `<div class="hint" style="margin:0">記録はありません。</div>`;
      } else {
        for (let i = filtered.length - 1; i >= 0; i--) {
          const e = filtered[i];
          inner += `
            <div class="hist-entry-card">
              <div class="hist-entry-head"><span><strong>#${i + 1}</strong> · ${escapeHtml(fmtUnixLocal(e.created_at))}</span></div>
              <div class="hist-entry-body md-preview" style="border:none;background:transparent;padding:0;min-height:0">${renderMarkdown(e.content || "")}</div>
            </div>
          `;
        }
      }
      sec.innerHTML = inner;
      bodyEl.appendChild(sec);
    };

    if (reviewSummaryState.tab === "script_history") {
      renderHistSec("📝 脚本更新歴", d.script_history);
      return;
    }
    if (reviewSummaryState.tab === "previz_history") {
      renderHistSec("🎬 プリビズ更新歴", d.previz_history);
      return;
    }

    // Unified Per-Cut Revision History & Review Notes (カット更新 tab)
    const cutSec = document.createElement("div");
    cutSec.className = "rs-section";
    const cuts = (d.cuts || []).filter((c) => {
      const hasRn = (c.review_notes || "").trim().length > 0;
      const hasRev = (c.revision_history || "").trim().length > 0;
      if (reviewSummaryState.filter === "review_notes" && !hasRn) return false;
      if (reviewSummaryState.filter === "revision_history" && !hasRev) return false;
      if (reviewSummaryState.filter === "with_any" && !hasRn && !hasRev) return false;
      if (q) {
        const hay = `${c.number} ${c.name} ${c.scene_number} ${c.scene_name} ${c.review_notes} ${c.revision_history}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });
    const h3 = document.createElement("h3");
    h3.textContent = `✂ カット更新（修正内容歴・指摘事項歴: ${cuts.length}件）`;
    cutSec.appendChild(h3);

    if (!cuts.length) {
      const empty = document.createElement("div");
      empty.className = "hint";
      empty.style.margin = "0";
      empty.textContent = "条件に一致するカットはありません。";
      cutSec.appendChild(empty);
    } else {
      for (const c of cuts) {
        const hasRn = (c.review_notes || "").trim().length > 0;
        const hasRev = (c.revision_history || "").trim().length > 0;
        const card = document.createElement("div");
        card.className = "rs-cut-card";
        const sceneTxt = [c.scene_number ? `Scene ${c.scene_number}` : "", c.scene_name || ""].filter(Boolean).join(" ");
        card.innerHTML = `
          <div class="rs-cut-card-head">
            <div>
              <strong>Cut ${c.number} — ${escapeHtml(c.name || "")}</strong>
              ${sceneTxt ? `<span class="scene-badge">${escapeHtml(sceneTxt)}</span>` : ""}
              ${c.adopted ? "" : `<span class="badge badge-muted">不採用</span>`}
              ${hasRn ? `<span class="review-badge">⚠ 指摘あり</span>` : ""}
            </div>
            <button type="button" class="btn btn-xs" data-act="edit-cut">📝 カット詳細を編集</button>
          </div>
          ${hasRn ? `<div class="rs-subblock rs-subblock-review"><div class="rs-subblock-label">⚠ 指摘事項（取り直し理由・リテイク記録）</div><div class="md-preview" style="border:none;background:transparent;padding:0;min-height:0">${renderMarkdown(c.review_notes)}</div></div>` : ""}
          ${hasRev ? `<div class="rs-subblock rs-subblock-rev"><div class="rs-subblock-label">📝 修正内容歴</div><div class="md-preview" style="border:none;background:transparent;padding:0;min-height:0">${renderMarkdown(c.revision_history)}</div></div>` : ""}
          ${!hasRn && !hasRev ? `<div class="hint" style="margin:0">（指摘事項・修正内容歴の記録なし）</div>` : ""}
        `;
        card.querySelector('[data-act="edit-cut"]').addEventListener("click", () => {
          const fullCut = (state.project?.cuts || []).find((x) => x.id === c.cut_id);
          if (fullCut) openCutDetailsModal(fullCut);
        });
        cutSec.appendChild(card);
      }
    }
    bodyEl.appendChild(cutSec);
  }

  async function refreshReviewSummaryData() {
    if (!state.project) return;
    const pid = state.project.id;
    const data = await api(`/api/projects/${pid}/review-summary?include_script=1`);
    reviewSummaryState.data = data;
    $("btnRsDownloadMd").href = `/api/projects/${pid}/review-summary?format=markdown&download=1&include_script=1`;
    $("btnRsDownloadJson").href = `/api/projects/${pid}/review-summary?format=json&download=1&include_script=1`;
    renderReviewSummaryBody();
  }

  async function openReviewSummaryModal() {
    if (!state.project) return showToast("プロジェクトが選択されていません");
    try {
      await refreshReviewSummaryData();
      $("reviewSummaryModal").classList.remove("hidden");
    } catch (e) {
      showToast(`履歴まとめの読込失敗: ${e.message}`, 5000);
    }
  }
  function closeReviewSummaryModal() {
    $("reviewSummaryModal").classList.add("hidden");
  }
  $("btnReviewSummary").addEventListener("click", openReviewSummaryModal);
  $("btnCloseReviewSummary").addEventListener("click", closeReviewSummaryModal);
  $("btnCloseReviewSummaryFoot").addEventListener("click", closeReviewSummaryModal);
  $("reviewSummaryModal").addEventListener("click", (e) => {
    if (e.target === $("reviewSummaryModal")) closeReviewSummaryModal();
  });
  document.querySelectorAll("[data-rs-tab]").forEach((btn) => {
    btn.addEventListener("click", () => setReviewSummaryTab(btn.dataset.rsTab));
  });
  document.querySelectorAll("[data-rs-filter]").forEach((btn) => {
    btn.addEventListener("click", () => {
      reviewSummaryState.filter = btn.dataset.rsFilter;
      document.querySelectorAll("[data-rs-filter]").forEach((b) => {
        b.classList.toggle("active", b === btn);
      });
      renderReviewSummaryBody();
    });
  });
  $("rsShowScriptCheck").addEventListener("change", (e) => {
    reviewSummaryState.showScript = e.target.checked;
    renderReviewSummaryBody();
  });
  $("rsSearchInput").addEventListener("input", (e) => {
    reviewSummaryState.search = e.target.value;
    renderReviewSummaryBody();
  });
  $("btnRsCopyMd").addEventListener("click", async () => {
    if (!state.project) return;
    try {
      const resp = await fetch(`/api/projects/${state.project.id}/review-summary?format=markdown&include_script=1`);
      const md = await resp.text();
      await navigator.clipboard.writeText(md);
      showToast("Markdown をクリップボードにコピーしました");
    } catch (e) {
      showToast(`コピー失敗: ${e.message}`, 4500);
    }
  });

  // Asset generation prompt modal (keyframes & reference images)
  let editingAssetPromptId = null;
  function closeAssetPromptModal() {
    editingAssetPromptId = null;
    $("assetPromptModal").classList.add("hidden");
  }
  window.openAssetPromptModal = (aid, displayLabel) => {
    if (!state.project || !aid) return;
    const meta = state.project.assets && state.project.assets[aid];
    if (!meta) return;
    editingAssetPromptId = aid;
    const url = `/api/projects/${state.project.id}/assets/${aid}`;
    const isImg = isImageExt((meta.ext || "").toLowerCase());
    $("apModalTitle").textContent = `${t("ap_modal_title")} — ${displayLabel || meta.orig_name}`;
    $("apAssetHead").innerHTML = `
      ${isImg ? `<img src="${url}" alt="" />` : `<span class="ap-asset-icon">${mediaIcon((meta.ext || "").toLowerCase())}</span>`}
      <div>
        <div><strong>${escapeHtml(displayLabel || meta.orig_name)}</strong></div>
        <div class="hint" style="margin:2px 0 0">${escapeHtml(aid.slice(0, 16))}…</div>
      </div>
    `;
    $("apPromptInput").value = meta.prompt || "";
    $("apNegPromptInput").value = meta.negative_prompt || "";
    setMdFieldMode("apPrompt", "raw");
    setMdFieldMode("apNegPrompt", "raw");
    $("assetPromptModal").classList.remove("hidden");
  };
  async function loadPromptFileToInput(file, targetPrefix = "apPrompt") {
    if (!file) return;
    try {
      const text = await file.text();
      $(`${targetPrefix}Input`).value = text;
      setMdFieldMode(targetPrefix, "raw");
      showToast(`プロンプトファイルを読み込みました: ${file.name}`);
    } catch (err) {
      showToast(`読み込み失敗: ${err.message}`, 4000);
    }
  }
  function bindPromptDropZone(dropId, fileId, targetPrefix) {
    $(fileId).addEventListener("change", async (e) => {
      const file = e.target.files && e.target.files[0];
      e.target.value = "";
      await loadPromptFileToInput(file, targetPrefix);
    });
    const dz = $(dropId);
    dz.addEventListener("dragover", (e) => {
      e.preventDefault();
      dz.classList.add("drag-over");
    });
    dz.addEventListener("dragleave", () => dz.classList.remove("drag-over"));
    dz.addEventListener("drop", async (e) => {
      e.preventDefault();
      dz.classList.remove("drag-over");
      const file = e.dataTransfer.files && e.dataTransfer.files[0];
      await loadPromptFileToInput(file, targetPrefix);
    });
  }
  bindPromptDropZone("apDropZone", "apFileInput", "apPrompt");
  bindPromptDropZone("apNegDropZone", "apNegFileInput", "apNegPrompt");
  $("btnCloseAssetPrompt").addEventListener("click", closeAssetPromptModal);
  $("btnCancelAssetPrompt").addEventListener("click", closeAssetPromptModal);
  $("assetPromptModal").addEventListener("click", (e) => {
    if (e.target === $("assetPromptModal")) closeAssetPromptModal();
  });
  $("btnSaveAssetPrompt").addEventListener("click", async () => {
    if (!state.project || !editingAssetPromptId) return;
    const promptText = $("apPromptInput").value;
    const negPromptText = $("apNegPromptInput").value;
    try {
      await api(`/api/projects/${state.project.id}/assets/${editingAssetPromptId}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ prompt: promptText, negative_prompt: negPromptText }),
      });
      if (state.project.assets[editingAssetPromptId]) {
        state.project.assets[editingAssetPromptId].prompt = promptText;
        state.project.assets[editingAssetPromptId].negative_prompt = negPromptText;
      }
      renderMaterialSlots();
      closeAssetPromptModal();
      showToast("素材プロンプトを保存しました");
    } catch (err) {
      showToast(`保存失敗: ${err.message}`, 4000);
    }
  });

  $("btnBackupProject").addEventListener("click", async () => {
    if (!state.project) return showToast("プロジェクトが選択されていません");
    try {
      await flushSaveCutSettings();
      const info = await api(`/api/projects/${state.project.id}/backup-info`);
      currentBackupInfo = info;
      $("bkProjectSummary").textContent =
        `対象プロジェクト: 「${info.project_name}」 (カット: ${info.cut_count} / 履歴: ${info.take_count} / 連続レンダリング: ${info.render_count})`;
      $("bkActiveWarn").classList.toggle("hidden", !info.has_active_jobs);
      $("bkIncludeHistory").checked = true;
      $("bkIncludeRenders").checked = false;
      updateBackupSizeEstimate();
      $("backupModal").classList.remove("hidden");
    } catch (e) {
      showToast(`バックアップ情報の取得に失敗: ${e.message}`, 5000);
    }
  });
  $("bkIncludeHistory").addEventListener("change", updateBackupSizeEstimate);
  $("bkIncludeRenders").addEventListener("change", updateBackupSizeEstimate);
  $("btnCloseBackupModal").addEventListener("click", closeBackupModal);
  $("btnCancelBackupModal").addEventListener("click", closeBackupModal);
  $("backupModal").addEventListener("click", (e) => {
    if (e.target === $("backupModal")) closeBackupModal();
  });
  $("btnDownloadBackup").addEventListener("click", () => {
    if (!state.project) return;
    const incHist = $("bkIncludeHistory").checked ? 1 : 0;
    const incRend = $("bkIncludeRenders").checked ? 1 : 0;
    const url = `/api/projects/${state.project.id}/backup?include_history=${incHist}&include_renders=${incRend}`;
    const a = document.createElement("a");
    a.href = url;
    a.download = "";
    document.body.appendChild(a);
    a.click();
    a.remove();
    closeBackupModal();
    showToast("バックアップ ZIP のダウンロードを開始しました");
  });

  function closeRestoreModal() {
    if (isRestoringProject) return;
    $("restoreModal").classList.add("hidden");
  }

  $("btnRestoreProject").addEventListener("click", () => {
    if (!state.project) return showToast("リストア先のプロジェクトが選択されていません");
    const curName = state.project.name || state.project.id;
    $("rsTargetBanner").textContent =
      `⚠ リストア先「${curName}」の内容（カット・素材・履歴・連続レンダリング）は、選択したバックアップ ZIP の内容で完全に置き換わります。別プロジェクトとして読み込みたい場合は、先に「+ 新規」でプロジェクトを作成してから実行してください。`;
    $("rsNameKeepLabel").textContent = `現在のプロジェクト名「${curName}」を維持する`;
    $("restoreZipInput").value = "";
    $("rsFileMeta").textContent = "";
    const keepRadio = document.querySelector('input[name="rsNameMode"][value="keep"]');
    if (keepRadio) keepRadio.checked = true;
    $("rsProgressWrap").classList.add("hidden");
    $("rsProgressFill").style.width = "0%";
    $("rsProgressPct").textContent = "0%";
    $("btnExecuteRestore").disabled = true;
    $("restoreModal").classList.remove("hidden");
  });
  $("restoreZipInput").addEventListener("change", () => {
    const file = $("restoreZipInput").files && $("restoreZipInput").files[0];
    if (file) {
      $("rsFileMeta").textContent = `選択ファイル: ${file.name} (${fmtBytes(file.size)})`;
      $("btnExecuteRestore").disabled = false;
    } else {
      $("rsFileMeta").textContent = "";
      $("btnExecuteRestore").disabled = true;
    }
  });
  $("btnCloseRestoreModal").addEventListener("click", closeRestoreModal);
  $("btnCancelRestoreModal").addEventListener("click", closeRestoreModal);
  $("restoreModal").addEventListener("click", (e) => {
    if (e.target === $("restoreModal")) closeRestoreModal();
  });
  $("btnExecuteRestore").addEventListener("click", () => {
    if (!state.project || isRestoringProject) return;
    const file = $("restoreZipInput").files && $("restoreZipInput").files[0];
    if (!file) return showToast("バックアップ ZIP ファイルを選択してください");
    const targetPid = state.project.id;
    const modeEl = document.querySelector('input[name="rsNameMode"]:checked');
    const nameMode = modeEl ? modeEl.value : "keep";

    isRestoringProject = true;
    $("btnExecuteRestore").disabled = true;
    $("btnCancelRestoreModal").disabled = true;
    $("btnCloseRestoreModal").disabled = true;
    $("restoreZipInput").disabled = true;
    $("rsProgressWrap").classList.remove("hidden");
    $("rsProgressText").textContent = "ZIP をアップロード中...";
    $("rsProgressPct").textContent = "0%";
    $("rsProgressFill").style.width = "0%";

    const xhr = new XMLHttpRequest();
    xhr.open("POST", `/api/projects/${targetPid}/restore?name_mode=${encodeURIComponent(nameMode)}`);
    xhr.setRequestHeader("Content-Type", "application/zip");
    xhr.upload.onprogress = (ev) => {
      if (ev.lengthComputable && ev.total > 0) {
        const pct = Math.min(99, Math.round((ev.loaded / ev.total) * 100));
        $("rsProgressPct").textContent = `${pct}%`;
        $("rsProgressFill").style.width = `${pct}%`;
        if (pct >= 99) {
          $("rsProgressText").textContent = "ZIP を展開・検証・置換中...";
        }
      }
    };
    const finishUi = () => {
      isRestoringProject = false;
      $("btnCancelRestoreModal").disabled = false;
      $("btnCloseRestoreModal").disabled = false;
      $("restoreZipInput").disabled = false;
      $("btnExecuteRestore").disabled = !($("restoreZipInput").files && $("restoreZipInput").files[0]);
    };
    xhr.onload = async () => {
      let data = {};
      try {
        data = xhr.responseText ? JSON.parse(xhr.responseText) : {};
      } catch {
        data = { error: xhr.responseText };
      }
      if (xhr.status >= 200 && xhr.status < 300) {
        $("rsProgressFill").style.width = "100%";
        $("rsProgressPct").textContent = "100%";
        $("rsProgressText").textContent = "リストア完了！";
        finishUi();
        closeRestoreModal();
        state.formDirty = false;
        state.selectedCutId = null;
        await loadProjects(targetPid);
        showToast(
          `「${data.project_name || targetPid}」をリストアしました（カット: ${data.cuts ?? 0} / 履歴: ${data.takes ?? 0} / レンダリング: ${data.renders ?? 0}）`,
          5200
        );
      } else {
        finishUi();
        $("rsProgressWrap").classList.add("hidden");
        showToast(`リストア失敗: ${data.error || `HTTP ${xhr.status}`}`, 6000);
      }
    };
    xhr.onerror = () => {
      finishUi();
      $("rsProgressWrap").classList.add("hidden");
      showToast("リストア通信エラーが発生しました", 5000);
    };
    xhr.send(file);
  });

  $("btnRefreshGpu").addEventListener("click", async () => {
    const d = await api("/api/gpus");
    const curBus = $("gpuSelect").value;
    renderGpuSelect(d.gpus || []);
    if (curBus && [...$("gpuSelect").options].some((o) => o.value === curBus)) {
      $("gpuSelect").value = curBus;
    }
    updateWorkerResidencyUI(d.worker, d.workers);
    showToast("GPU 状況を更新しました");
  });

  $("gpuSelect").addEventListener("change", () => {
    // Each GPU has its own independent queue & resident worker; switching GPU does NOT unload other GPUs.
    syncKeepModelForSelectedGpu();
    renderQueueUI();
    schedulePlanPreview();
  });

  if ($("rdna4FastCheck")) {
    $("rdna4FastCheck").addEventListener("change", () => {
      const g = getSelectedGpuInfo();
      if (!g || !g.is_rdna4) return;
      const key = normalizeGpuKey(g.pci_bus);
      const enabled = $("rdna4FastCheck").checked;
      state.rdna4FastByGpu[key] = enabled;
      localStorage.setItem(`h3rust_rdna4_fast_${key}`, enabled ? "1" : "0");
      schedulePlanPreview();
    });
  }

  $("keepModelCheck").addEventListener("change", async () => {
    const chk = $("keepModelCheck");
    const keep = chk.checked;
    const curKey = normalizeGpuKey($("gpuSelect").value);
    const lane = getLaneForGpu(curKey);
    const hasActive = !!(lane && (lane.active_count || 0) > 0);
    if (!keep && hasActive) {
      chk.checked = true;
      showToast(`GPU PCI ${curKey} にキューが残っているため解除できません（先にキューを取り消してください）`, 4200);
      return;
    }
    state.keepModelByGpu[curKey] = keep;
    localStorage.setItem(`h3rust_keep_model_${curKey}`, keep ? "1" : "0");
    localStorage.setItem("h3rust_keep_model", keep ? "1" : "0");
    if (!keep) {
      const w = getWorkerForGpu(curKey);
      if (w && w.alive) {
        const ok = await unloadResidentWorker("モデル維持を OFF にしたためアンロードしました", curKey);
        if (!ok) {
          chk.checked = true;
          state.keepModelByGpu[curKey] = true;
        }
      }
    }
    updateWorkerResidencyUI(state.worker, state.workers);
  });

  $("btnAddCut").addEventListener("click", async () => {
    if (!state.project) return;
    const maxNum = state.project.cuts.reduce((m, c) => Math.max(m, c.number), -1);
    const defaultNum = maxNum + 1;
    const vals = await showInputDialog({
      title: t("dlg_add_cut_title"),
      message: t("dlg_add_cut_msg"),
      fields: [
        { key: "number", label: t("dlg_cut_num_field"), type: "number", value: String(defaultNum) },
        { key: "name", label: t("dlg_cut_name_field"), type: "text", value: `Cut ${defaultNum}` },
      ],
      confirmText: t("dlg_add_btn"),
    });
    if (!vals) return;
    const num = parseInt(vals.number, 10);
    if (Number.isNaN(num)) return showToast("カット番号は数値を入力してください");
    const name = vals.name.trim() || `Cut ${num}`;
    await flushSaveCutSettings();
    const cut = await api(`/api/projects/${state.project.id}/cuts`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ number: num, name, settings: defaultCutSettings() }),
    });
    await loadProject(state.project.id, { preserveForm: true });
    selectCut(cut, { skipSavePrev: true });
  });

  $("cutNumberInput").addEventListener("input", updateAdjacentKeyframeButtons);
  $("cutNumberInput").addEventListener("change", updateAdjacentKeyframeButtons);
  document.querySelectorAll(".btn-adj-key").forEach((btn) => {
    btn.addEventListener("click", () =>
      pickAdjacentCutKeyframe(btn.dataset.keySlot, btn.dataset.adjDir, btn)
    );
  });

  $("resPreset").addEventListener("change", () => {
    $("customResRow").classList.toggle("hidden", $("resPreset").value !== "custom");
    schedulePlanPreview();
    scheduleSaveCutSettings();
  });
  ["widthInput", "heightInput", "framesInput", "secondsInput", "fpsInput"].forEach((id) => {
    $(id).addEventListener("input", () => {
      updateDurationDisplay();
      schedulePlanPreview();
      scheduleSaveCutSettings();
    });
  });

  document.querySelectorAll("[data-durmode]").forEach((b) => {
    b.addEventListener("click", () => {
      setDurationMode(b.dataset.durmode);
      scheduleSaveCutSettings();
    });
  });
  document.querySelectorAll("[data-pmode]").forEach((b) => {
    b.addEventListener("click", async () => {
      const nextMode = b.dataset.pmode;
      if (nextMode === "manual" && state.paramMode === "auto") {
        let seedMp = state.lastAutoManualParams || null;
        if (state.project) {
          try {
            const payload = collectRequestPayload();
            payload.param_mode = "auto";
            const res = await api(`/api/projects/${state.project.id}/preview-plan`, {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify(payload),
            });
            if (res && res.manual_params && typeof res.manual_params === "object") {
              seedMp = res.manual_params;
              state.lastAutoManualParams = seedMp;
            }
          } catch {}
        }
        if (seedMp) {
          state.isApplyingCutForm = true;
          try {
            applyManualParamsToForm(seedMp);
          } finally {
            state.isApplyingCutForm = false;
          }
        }
      }
      setParamMode(nextMode);
      scheduleSaveCutSettings();
    });
  });
  document.querySelectorAll('input[name="priority"]').forEach((r) => {
    r.addEventListener("change", () => {
      syncPriorityCardStyles();
      schedulePlanPreview();
      scheduleSaveCutSettings();
    });
  });

  $("sysPromptSelect").addEventListener("change", (e) => {
    const opt = e.target.selectedOptions[0];
    $("sysPromptText").value = (opt && opt.dataset.text) || "";
    scheduleSaveCutSettings();
  });
  ["sysPromptText", "promptText", "enhancedPromptText", "enhancedNegPromptText", "seedInput", "cutNameInput"].forEach(
    (id) => {
      $(id).addEventListener("input", scheduleSaveCutSettings);
    }
  );
  ["autoEnhanceCheck", "enhanceStyleSelect"].forEach((id) => {
    $(id).addEventListener("change", scheduleSaveCutSettings);
  });

  $("negPromptText").addEventListener("input", () => {
    checkNegCfgHint();
    schedulePlanPreview();
    scheduleSaveCutSettings();
  });
  $("cfgInput").addEventListener("input", () => {
    checkNegCfgHint();
    schedulePlanPreview();
    scheduleSaveCutSettings();
  });
  $("btnEnableCfgForNeg").addEventListener("click", () => {
    $("cfgInput").value = "4.0";
    checkNegCfgHint();
    schedulePlanPreview();
    scheduleSaveCutSettings();
  });

  $("btnRandomSeed").addEventListener("click", () => {
    $("seedInput").value = Math.floor(Math.random() * 2147483647);
    scheduleSaveCutSettings();
  });

  // Model / LoRA / Manual inputs trigger preview update & per-cut auto-save
  [
    "mModel", "mLora", "mLoraStrength", "mLoraMode",
    "mExtraLora", "mExtraLoraStrength", "mExtraLoraMode",
    "mCwMode", "mCwLength", "mCwOverlap", "mCwCarry", "mCwSeqSteps", "mCwPrompts", "mGuideVideoFrames",
    "mPreset", "mSteps",
    "mSampler", "mScheduler", "mAttn", "mPrevizScale", "mOffload", "mSigmas",
    "mVaeInt8", "mFl2vaMode", "audioModeSelect", "cutNameInput"
  ].forEach((id) => {
    const el = $(id);
    if (!el) return;
    el.addEventListener("change", () => {
      if (id === "mCwMode" || id === "mCwLength" || id === "mCwOverlap") {
        syncContextWindowsUi();
        updateDurationDisplay();
      } else if (id === "mGuideVideoFrames") {
        syncGuideVideoBanner();
      }
      schedulePlanPreview();
      scheduleSaveCutSettings();
    });
  });

  if ($("btnGuideVideoPrevCut")) {
    $("btnGuideVideoPrevCut").addEventListener("click", () => {
      if (!state.project) return;
      const cand = findAdjacentCutTake("prev");
      if (!cand || !cand.take) {
        showToast("前カットに完了済みテイクが見つかりません", 3500);
        return;
      }
      state.guideVideoTakeId = cand.take.id;
      syncGuideVideoBanner();
      schedulePlanPreview();
      scheduleSaveCutSettings();
      showToast(`Cut ${cand.cut.number} の末尾22f（映像＋音声）を連続アンカーに設定しました`, 3000);
    });
  }
  if ($("btnClearGuideVideo")) {
    $("btnClearGuideVideo").addEventListener("click", () => {
      state.guideVideoTakeId = "";
      syncGuideVideoBanner();
      schedulePlanPreview();
      scheduleSaveCutSettings();
    });
  }

  // Center Generator Tabs (Standard vs Context Windows Long Clip)
  document.querySelectorAll(".gen-mode-tab").forEach((btn) => {
    btn.addEventListener("click", () => setGenTab(btn.dataset.genTab));
  });
  document.querySelectorAll(".cw-len-preset").forEach((btn) => {
    btn.addEventListener("click", () => {
      const targetFrames = parseInt(btn.dataset.cwFrames, 10);
      if (!targetFrames) return;
      if ($("mCwMode")) $("mCwMode").value = "on";
      setDurationMode("frames");
      if ($("framesInput")) {
        $("framesInput").max = "1569";
        $("framesInput").value = String(targetFrames);
      }
      syncContextWindowsUi();
      updateDurationDisplay();
      schedulePlanPreview();
      scheduleSaveCutSettings();
    });
  });
  if ($("btnCwCopyGlobalRefs")) {
    $("btnCwCopyGlobalRefs").addEventListener("click", () => {
      const imgs = [...((state.assets && state.assets.ref_images) || [])];
      if (!imgs.length) {
        showToast("通常タブに参照画像が設定されていません", 3000);
        return;
      }
      const specs = computeCwWindowSpecs();
      while (state.cwWindows.length < specs.length) {
        state.cwWindows.push({ prompt: "", ref_images: [], ref_videos: [] });
      }
      for (let i = 0; i < specs.length; i++) {
        state.cwWindows[i].ref_images = [...imgs];
      }
      renderCwWindowsEditor();
      schedulePlanPreview();
      scheduleSaveCutSettings();
      showToast(`参照画像 ${imgs.length} 枚を全 ${specs.length} 窓へコピーしました`, 2500);
    });
  }
  if ($("btnCwClearWindows")) {
    $("btnCwClearWindows").addEventListener("click", () => {
      state.cwWindows = [];
      renderCwWindowsEditor();
      schedulePlanPreview();
      scheduleSaveCutSettings();
      showToast("窓別設定をクリアしました", 2500);
    });
  }

  // Upload Corrected/Edited Video as Take (Button + Drag & Drop)
  async function uploadCorrectedTakeVideo(file) {
    if (!state.project || !file) return;
    await ensureSelectedCutRecord();
    const targetProjectId = state.project.id;
    const cutId = state.selectedCutId || "";
    const autoAdopt = $("uploadTakeAutoAdopt") ? $("uploadTakeAutoAdopt").checked : true;
    showToast(`「${file.name}」をアップロード＆プレビュー変換中...`, 15000);
    try {
      const qs = new URLSearchParams();
      if (cutId) qs.set("cut_id", cutId);
      qs.set("adopt", autoAdopt ? "true" : "false");
      const res = await api(`/api/projects/${targetProjectId}/takes/upload?${qs.toString()}`, {
        method: "POST",
        headers: {
          "Content-Type": "application/octet-stream",
          "X-Filename": encodeURIComponent(file.name || "corrected.mp4"),
        },
        body: file,
      });
      // A04: Only refresh/preview in the active view if the user is still on the same project
      if (state.project && state.project.id === targetProjectId) {
        await loadProject(targetProjectId, { preserveForm: true });
        if (res && res.take) {
          const freshTake = (state.project.takes || []).find((x) => x.id === res.take.id) || res.take;
          if (freshTake) {
            state.centerCorrectedTakeId = freshTake.id;
            playCenterCorrectedTake(freshTake);
            playTake(freshTake);
          }
        }
        renderCenterCorrectedPanel();
      }
      showToast(
        autoAdopt
          ? `補正動画「${file.name}」を登録し、採用動画に設定しました`
          : `補正動画「${file.name}」を登録しました`,
        4000
      );
    } catch (e) {
      showToast(`補正動画アップロード失敗: ${e.message}`, 5500);
    }
  }
  if ($("centerAdoptTakeSelect")) {
    $("centerAdoptTakeSelect").addEventListener("change", async (e) => {
      const cut = getSelectedCutRecord();
      const tid = e.target.value;
      if (!cut || !tid) return;
      const tk = (state.project && state.project.takes || []).find((x) => x.id === tid);
      await setCutActiveTake(
        cut.id,
        tid,
        tk && isUploadedTake(tk)
          ? `Cut #${cut.number} の採用動画を補正動画へ変更しました`
          : `Cut #${cut.number} の採用動画を変更しました（連続レンダリングに反映）`
      );
    });
  }
  if ($("genHeadCorrectedBadge")) {
    $("genHeadCorrectedBadge").addEventListener("click", () => {
      if (state.genTab !== "standard") setGenTab("standard");
      const sec = $("centerCorrectedSection");
      if (sec) sec.scrollIntoView({ behavior: "smooth", block: "center" });
    });
  }
  if ($("btnCenterCorrectedPopup")) {
    $("btnCenterCorrectedPopup").addEventListener("click", () => {
      const tid = $("btnCenterCorrectedPopup").dataset.takeId || state.centerCorrectedTakeId;
      const tk = (state.project && state.project.takes || []).find((x) => x.id === tid);
      if (tk) openTakeVideoPopup(tk);
    });
  }
  if ($("uploadTakeVideoInput")) {
    $("uploadTakeVideoInput").addEventListener("change", async (e) => {
      const f = e.target.files && e.target.files[0];
      e.target.value = "";
      if (f) await uploadCorrectedTakeVideo(f);
    });
  }
  if ($("uploadTakeDropZone")) {
    const dz = $("uploadTakeDropZone");
    dz.addEventListener("dragover", (e) => {
      e.preventDefault();
      dz.classList.add("drag-over");
    });
    dz.addEventListener("dragleave", () => dz.classList.remove("drag-over"));
    dz.addEventListener("drop", async (e) => {
      e.preventDefault();
      dz.classList.remove("drag-over");
      const f = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
      if (f) await uploadCorrectedTakeVideo(f);
    });
  }

  // Draggable Left & Right Workspace Pane Splitters (persisted in localStorage)
  (function initPaneSplitters() {
    const ws = document.querySelector(".workspace");
    const spL = $("splitterLeft");
    const spR = $("splitterRight");
    if (!ws || !spL || !spR) return;
    const savedL = parseInt(localStorage.getItem("h3rust_pane_left_w") || "", 10);
    const savedR = parseInt(localStorage.getItem("h3rust_pane_right_w") || "", 10);
    if (savedL >= 200 && savedL <= 560) ws.style.setProperty("--pane-left-w", `${savedL}px`);
    if (savedR >= 300 && savedR <= 760) ws.style.setProperty("--pane-right-w", `${savedR}px`);

    const bindSplitter = (el, side, defW, minW, maxW, lsKey) => {
      el.addEventListener("dblclick", () => {
        ws.style.setProperty(side === "left" ? "--pane-left-w" : "--pane-right-w", `${defW}px`);
        localStorage.removeItem(lsKey);
      });
      el.addEventListener("pointerdown", (ev) => {
        ev.preventDefault();
        el.setPointerCapture(ev.pointerId);
        el.classList.add("dragging");
        const startX = ev.clientX;
        const paneEl = side === "left" ? document.querySelector(".panel-left") : document.querySelector(".panel-right");
        const startW = paneEl ? paneEl.getBoundingClientRect().width : defW;
        const onMove = (mv) => {
          const dx = mv.clientX - startX;
          const nextW = Math.round(Math.max(minW, Math.min(maxW, side === "left" ? startW + dx : startW - dx)));
          ws.style.setProperty(side === "left" ? "--pane-left-w" : "--pane-right-w", `${nextW}px`);
        };
        const onUp = () => {
          el.classList.remove("dragging");
          el.removeEventListener("pointermove", onMove);
          el.removeEventListener("pointerup", onUp);
          el.removeEventListener("pointercancel", onUp);
          const finalW = paneEl ? Math.round(paneEl.getBoundingClientRect().width) : defW;
          localStorage.setItem(lsKey, String(finalW));
        };
        el.addEventListener("pointermove", onMove);
        el.addEventListener("pointerup", onUp);
        el.addEventListener("pointercancel", onUp);
      });
    };
    bindSplitter(spL, "left", 280, 200, 560, "h3rust_pane_left_w");
    bindSplitter(spR, "right", 460, 300, 760, "h3rust_pane_right_w");
  })();

  if ($("btnRefreshModels")) {
    $("btnRefreshModels").addEventListener("click", async () => {
      try {
        state.system = await api("/api/system");
        renderManualModelAndLoraOptions();
        schedulePlanPreview();
        const modelsCount = ((state.system.models && state.system.models.diffusion_files) || []).length;
        const lorasCount = ((state.system.models && state.system.models.lora_files) || []).length;
        toast(t("toast_models_refreshed", { models: modelsCount, loras: lorasCount }));
      } catch (e) {
        toast(String(e.message || e), true);
      }
    });
  }
  $("cutNumberInput").addEventListener("change", schedulePlanPreview);

  $("cutNumberInput").addEventListener("change", () => {
    if (!state.project) return;
    const n = parseInt($("cutNumberInput").value, 10);
    if (!Number.isNaN(n)) {
      sessionStorage.setItem(`h3rust_cut_${state.project.id}`, String(n));
    }
    const found = state.project.cuts.find((c) => c.number === n);
    if (found) {
      if (found.id !== state.selectedCutId) {
        selectCut(found);
      }
      return;
    }
    flushSaveCutSettings();
    state.selectedCutId = null;
    renderCuts();
    updateAdjacentKeyframeButtons();
  });

  // File uploads & drag-and-drop on material slots
  document.querySelectorAll("input[data-upload]").forEach((inp) => {
    inp.addEventListener("change", async (e) => {
      const files = [...e.target.files];
      e.target.value = "";
      await uploadFilesForSlot(inp.dataset.upload, files);
    });
  });
  document.querySelectorAll(".mat-slot").forEach((slotEl) => {
    slotEl.addEventListener("dragover", (e) => {
      e.preventDefault();
      slotEl.classList.add("drag-over");
    });
    slotEl.addEventListener("dragleave", () => slotEl.classList.remove("drag-over"));
    slotEl.addEventListener("drop", async (e) => {
      e.preventDefault();
      slotEl.classList.remove("drag-over");
      const files = [...(e.dataTransfer.files || [])];
      await uploadFilesForSlot(slotEl.dataset.slot, files);
    });
  });

  $("btnClearLinkSource").addEventListener("click", () => {
    state.linkSource = null;
    state.lastKeyLinkSource = null;
    renderMaterialSlots();
    renderCuts();
    flushSaveCutSettings({ force: true });
  });

  $("btnResetForm").addEventListener("click", () => {
    applyCutSettingsToForm(defaultCutSettings(), null);
    if (state.selectedCutId) {
      renderCuts();
      flushSaveCutSettings({ force: true });
    }
  });

  $("btnGenerate").addEventListener("click", async () => {
    if (!state.project || state.isSubmittingGen) return;
    const btn = $("btnGenerate");
    const submittedCutId = state.selectedCutId;
    const submittedProjectId = state.project.id;
    state.isSubmittingGen = true;
    btn.disabled = true;
    btn.textContent = "キューへ登録中...";
    try {
      const payload = collectRequestPayload();
      const res = await api(`/api/projects/${submittedProjectId}/generate`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const stillOnSameCut =
        state.project &&
        state.project.id === submittedProjectId &&
        (state.selectedCutId === submittedCutId || (!submittedCutId && res.take && res.take.cut_id));
      if (stillOnSameCut) {
        if (res.take && res.take.cut_id) {
          state.selectedCutId = res.take.cut_id;
        }
        state.formDirty = false;
        if (res.take && (res.take.enhanced_prompt || res.take.enhanced_negative_prompt)) {
          setEnhancedDisplay(res.take.enhanced_prompt, res.take.enhanced_negative_prompt, "自動強化済");
          state.enhancedSourceKey = currentEnhanceSourceKey();
        }
      }
      if (res.queue) {
        await applyQueueSnapshot(res.queue, { skipCompletionEvents: true });
      }
      if (res.job_id && res.take) {
        state.trackedActiveJobs.set(res.job_id, {
          job_id: res.job_id,
          project_id: submittedProjectId,
          take_id: res.take.id,
          cut_id: res.take.cut_id,
          cut_number: res.take.cut_number,
          cut_name: res.take.cut_name,
        });
      }
      if (state.project && state.project.id === submittedProjectId) {
        await loadProject(submittedProjectId, { preserveForm: true });
      }
      ensureQueuePolling();
      if (res.queued) {
        showToast(
          t("queue_added_toast", {
            num: res.take ? res.take.cut_number : payload.cut_number,
            pos: res.queue_position || 1,
          })
        );
      } else {
        showToast(payload.auto_enhance ? "生成を開始しました（プロンプト自動強化中...）" : "生成を開始しました");
      }
    } catch (e) {
      showToast(`生成開始エラー: ${e.message}`, 6000);
    } finally {
      state.isSubmittingGen = false;
      btn.disabled = false;
      renderQueueUI();
    }
  });

  // Mark enhanced preview stale when user edits original prompt/negative/style/system/audio
  $("promptText").addEventListener("input", markEnhancedStale);
  $("negPromptText").addEventListener("input", markEnhancedStale);
  $("enhanceStyleSelect").addEventListener("change", markEnhancedStale);
  $("sysPromptText").addEventListener("input", markEnhancedStale);
  $("sysPromptSelect").addEventListener("change", markEnhancedStale);
  $("audioModeSelect").addEventListener("change", markEnhancedStale);

  $("btnClearEnhanced").addEventListener("click", () => {
    setEnhancedDisplay("", "", "");
    state.enhancedSourceKey = null;
    scheduleSaveCutSettings();
  });

  // Prompt Enhancer immediate preview into separate box (never overwrites original!)
  $("btnEnhanceNow").addEventListener("click", async () => {
    if (!state.project) return;
    const rawPrompt = $("promptText").value.trim();
    if (!rawPrompt) return showToast("プロンプトを入力してください");
    const btn = $("btnEnhanceNow");
    btn.disabled = true;
    btn.textContent = "✨ 強化中...";
    try {
      const payload = collectRequestPayload();
      const res = await api(`/api/projects/${state.project.id}/enhance-prompt`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      setEnhancedDisplay(res.enhanced_prompt, res.enhanced_negative || "", `強化済 (${res.model_used})`);
      state.enhancedSourceKey = currentEnhanceSourceKey();
      $("autoEnhanceCheck").checked = true;
      scheduleSaveCutSettings();
      showToast(`プロンプト強化完了 (${res.model_used}) — 下の別枠に表示しました`);
    } catch (e) {
      showToast(`プロンプト強化失敗: ${e.message}`, 6000);
    } finally {
      btn.disabled = false;
      btn.textContent = "✨ 事前確認";
    }
  });

  // Enhancer settings modal
  const openEnhModal = () => {
    populateEnhancerForm(state.enhancer);
    $("enhProbeStatus").textContent = "";
    $("enhModelList").classList.add("hidden");
    $("enhancerModal").classList.remove("hidden");
  };
  const closeEnh = () => $("enhancerModal").classList.add("hidden");
  $("btnEnhancerSettings").addEventListener("click", () => {
    $("settingsPopover").classList.add("hidden");
    $("btnSettingsGear").setAttribute("aria-expanded", "false");
    openEnhModal();
  });
  $("enhancerStatus").addEventListener("click", openEnhModal);

  const renderVqList = (nodes) => {
    const el = $("vqList");
    if (!el) return;
    el.innerHTML = "";
    if (!nodes || !nodes.length) {
      const p = document.createElement("div");
      p.className = "hint";
      p.textContent = t("vq_empty");
      el.appendChild(p);
      return;
    }
    for (const n of nodes) {
      const row = document.createElement("div");
      row.style.cssText =
        "border:1px solid var(--border);border-radius:8px;padding:8px 10px;display:flex;justify-content:space-between;align-items:center;gap:8px;background:rgba(255,255,255,0.02);";
      const left = document.createElement("div");
      left.style.cssText = "min-width:0;flex:1;";
      const badgeColor = n.online ? "#22c55e" : "#ef4444";
      const badgeTxt = n.online ? t("vq_online") : t("vq_offline");
      const gpuSummary = Array.isArray(n.gpus) && n.gpus.length
        ? n.gpus.map((g) => `${g.pci_bus} (${shortGpuName(g.name || "GPU")})`).join(", ")
        : n.error || "-";
      const authBadge = n.has_token ? t("vq_auth_token_badge") : t("vq_auth_none_badge");
      left.innerHTML = `
        <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap;">
          <strong>${escapeHtml(n.name || n.id)}</strong>
          <span class="badge badge-muted">${escapeHtml(n.id)}</span>
          <span class="badge badge-muted">${escapeHtml(authBadge)}</span>
          <span style="font-size:11px;font-weight:600;color:${badgeColor};">● ${escapeHtml(badgeTxt)}</span>
        </div>
        <div style="font-size:11px;color:var(--muted);margin-top:2px;word-break:break-all;">${escapeHtml(n.url)}${n.gpu_pci_bus ? ` (PCI ${escapeHtml(n.gpu_pci_bus)})` : ""}</div>
        <div style="font-size:11px;color:var(--muted);margin-top:2px;">${escapeHtml(gpuSummary)}</div>
      `;
      const right = document.createElement("div");
      right.style.cssText = "display:flex;gap:6px;flex-shrink:0;";
      const btnProbe = document.createElement("button");
      btnProbe.type = "button";
      btnProbe.className = "btn btn-xs";
      btnProbe.textContent = t("vq_probe_btn");
      btnProbe.addEventListener("click", async () => {
        $("vqStatusMsg").textContent = `${n.name || n.id} へ接続確認中...`;
        try {
          const p = await api(`/api/remote-nodes/${encodeURIComponent(n.id)}/probe`, { method: "POST" });
          $("vqStatusMsg").textContent = p.online
            ? `${n.name || n.id}: OK (${(p.gpus || []).length} GPU)`
            : `${n.name || n.id}: ${p.error || "offline"}`;
          await refreshVqModalAndGpus();
        } catch (err) {
          $("vqStatusMsg").textContent = String(err.message || err);
        }
      });
      const btnDel = document.createElement("button");
      btnDel.type = "button";
      btnDel.className = "btn btn-xs btn-danger";
      btnDel.textContent = t("vq_del_btn");
      btnDel.addEventListener("click", async () => {
        try {
          const res = await api(`/api/remote-nodes/${encodeURIComponent(n.id)}`, { method: "DELETE" });
          if (res.gpus && state.system) {
            state.system.gpus = res.gpus;
            renderGpuSelect(res.gpus);
          }
          $("vqStatusMsg").textContent = `仮想キュー '${n.id}' を削除しました。`;
          await refreshVqModalAndGpus();
        } catch (err) {
          $("vqStatusMsg").textContent = String(err.message || err);
        }
      });
      right.appendChild(btnProbe);
      right.appendChild(btnDel);
      row.appendChild(left);
      row.appendChild(right);
      el.appendChild(row);
    }
  };

  const syncVqTokenInputs = () => {
    if ($("vqNoAuthCheck") && $("vqTokenInput")) {
      const noAuth = $("vqNoAuthCheck").checked;
      $("vqTokenInput").disabled = noAuth;
      if (noAuth) $("vqTokenInput").value = "";
      $("vqTokenInput").placeholder = noAuth ? "認証なし" : "H3RUST_REMOTE_TOKEN";
    }
    if ($("vqSrvNoAuthCheck") && $("vqSrvTokenInput")) {
      const srvNoAuth = $("vqSrvNoAuthCheck").checked;
      $("vqSrvTokenInput").disabled = srvNoAuth;
      if (srvNoAuth) $("vqSrvTokenInput").value = "";
      $("vqSrvTokenInput").placeholder = srvNoAuth ? "認証なし（LAN 内向け）" : "共有トークンを入力";
    }
  };

  const refreshVqModalAndGpus = async () => {
    try {
      const [data, srv] = await Promise.all([
        api("/api/remote-nodes?check=1"),
        api("/api/remote-server-config"),
      ]);
      renderVqList(data.nodes || []);
      if ($("vqSrvAllowCheck")) $("vqSrvAllowCheck").checked = srv.allow_remote !== false;
      if ($("vqSrvNoAuthCheck")) $("vqSrvNoAuthCheck").checked = !srv.require_token;
      syncVqTokenInputs();
      const g = await api("/api/gpus");
      if (state.system) state.system.gpus = g.gpus || [];
      renderGpuSelect(g.gpus || []);
    } catch (err) {
      $("vqStatusMsg").textContent = String(err.message || err);
    }
  };

  const openVqModal = async () => {
    $("vqStatusMsg").textContent = "";
    if ($("vqSrvStatusMsg")) $("vqSrvStatusMsg").textContent = "";
    syncVqTokenInputs();
    $("virtualQueueModal").classList.remove("hidden");
    await refreshVqModalAndGpus();
  };
  const closeVqModal = () => $("virtualQueueModal").classList.add("hidden");
  if ($("vqNoAuthCheck")) $("vqNoAuthCheck").addEventListener("change", syncVqTokenInputs);
  if ($("vqSrvNoAuthCheck")) $("vqSrvNoAuthCheck").addEventListener("change", syncVqTokenInputs);
  if ($("btnVirtualQueues")) {
    $("btnVirtualQueues").addEventListener("click", () => {
      $("settingsPopover").classList.add("hidden");
      $("btnSettingsGear").setAttribute("aria-expanded", "false");
      openVqModal();
    });
  }
  if ($("btnCloseVqModal")) $("btnCloseVqModal").addEventListener("click", closeVqModal);
  if ($("virtualQueueModal")) {
    $("virtualQueueModal").addEventListener("click", (e) => {
      if (e.target === $("virtualQueueModal")) closeVqModal();
    });
  }
  if ($("btnVqRefresh")) $("btnVqRefresh").addEventListener("click", refreshVqModalAndGpus);
  if ($("btnVqSrvSave")) {
    $("btnVqSrvSave").addEventListener("click", async () => {
      const allow_remote = $("vqSrvAllowCheck") ? $("vqSrvAllowCheck").checked : true;
      const no_auth = $("vqSrvNoAuthCheck") ? $("vqSrvNoAuthCheck").checked : true;
      const token = ($("vqSrvTokenInput") ? $("vqSrvTokenInput").value : "").trim();
      $("vqSrvStatusMsg").textContent = "保存中...";
      try {
        const res = await api("/api/remote-server-config", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            allow_remote,
            require_token: !no_auth,
            no_auth,
            token: no_auth ? "" : token || undefined,
          }),
        });
        $("vqSrvStatusMsg").textContent = res.require_token
          ? "保存しました（トークン認証あり）"
          : "保存しました（トークン認証なし）";
        if ($("vqSrvTokenInput")) $("vqSrvTokenInput").value = "";
      } catch (err) {
        $("vqSrvStatusMsg").textContent = String(err.message || err);
      }
    });
  }
  if ($("btnVqSave")) {
    $("btnVqSave").addEventListener("click", async () => {
      const id = ($("vqIdInput").value || "").trim();
      const name = ($("vqNameInput").value || "").trim();
      const url = ($("vqUrlInput").value || "").trim();
      const gpu_pci_bus = ($("vqBusInput").value || "").trim();
      const no_auth = $("vqNoAuthCheck") ? $("vqNoAuthCheck").checked : true;
      const token = ($("vqTokenInput").value || "").trim();
      if (!id || !url) {
        $("vqStatusMsg").textContent = "ID と URL を入力してください。";
        return;
      }
      $("vqStatusMsg").textContent = "登録・接続テスト中...";
      try {
        const res = await api("/api/remote-nodes", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            id,
            name: name || id,
            url,
            gpu_pci_bus: gpu_pci_bus || null,
            no_auth,
            token: no_auth ? "" : token || undefined,
            enabled: true,
            test_connection: true,
          }),
        });
        if (res.gpus && state.system) {
          state.system.gpus = res.gpus;
          renderGpuSelect(res.gpus);
        }
        const n = res.node || {};
        $("vqStatusMsg").textContent = n.online
          ? `登録完了: ${n.name || n.id} (${(n.gpus || []).length} GPU 検出)`
          : `登録完了（現在オフライン: ${n.error || "接続不可"}）`;
        $("vqIdInput").value = "";
        $("vqNameInput").value = "";
        $("vqUrlInput").value = "";
        $("vqBusInput").value = "";
        $("vqTokenInput").value = "";
        await refreshVqModalAndGpus();
      } catch (err) {
        $("vqStatusMsg").textContent = String(err.message || err);
      }
    });
  }
  $("btnCloseEnhModal").addEventListener("click", closeEnh);
  $("enhancerModal").addEventListener("click", (e) => {
    if (e.target === $("enhancerModal")) closeEnh();
  });

  const ENH_PRESETS = {
    lmstudio: { provider: "openai_compat", url: "http://127.0.0.1:1234/v1/chat/completions", model: "" },
    ollama: { provider: "openai_compat", url: "http://127.0.0.1:11434/v1/chat/completions", model: "" },
    llamacpp: { provider: "openai_compat", url: "http://127.0.0.1:8080/v1/chat/completions", model: "" },
    gemini: { provider: "gemini", url: "", model: "gemini-2.5-flash" },
    openai: { provider: "openai_compat", url: "https://api.openai.com/v1/chat/completions", model: "gpt-4o-mini" },
    anthropic: { provider: "anthropic", url: "https://api.anthropic.com/v1/messages", model: "claude-sonnet-4-20250514" },
  };
  document.querySelectorAll("[data-enh-preset]").forEach((b) => {
    b.addEventListener("click", () => {
      const p = ENH_PRESETS[b.dataset.enhPreset];
      if (!p) return;
      $("enhProvider").value = p.provider;
      $("enhApiUrl").value = p.url;
      $("enhModel").value = p.model;
      $("enhProbeStatus").textContent = "プリセットを反映しました。「接続テスト＆一覧」または「設定を保存」を押してください。";
    });
  });

  $("enhEditStyleSelect").addEventListener("change", (e) => {
    loadEnhSysEditorFor(e.target.value);
  });
  $("enhSysPromptEditor").addEventListener("input", () => {
    const key = $("enhEditStyleSelect").value;
    const val = $("enhSysPromptEditor").value;
    state.enhDraftPrompts[key] = val;
    updateEnhSysBadge(key, val);
  });
  $("btnResetEnhSysPrompt").addEventListener("click", () => {
    const key = $("enhEditStyleSelect").value;
    const defs = (state.enhancer && state.enhancer.default_system_prompts) || {};
    const defText = defs[key] || "";
    delete state.enhDraftPrompts[key];
    $("enhSysPromptEditor").value = defText;
    updateEnhSysBadge(key, defText);
    showToast("選択中テンプレートを既定に戻しました（保存で確定）");
  });

  const readEnhForm = () => {
    const curKey = $("enhEditStyleSelect").value;
    state.enhDraftPrompts[curKey] = $("enhSysPromptEditor").value;
    const rawTemp = parseFloat($("enhTemp").value);
    const rawTopP = $("enhTopP").value.trim();
    const rawTopK = $("enhTopK").value.trim();
    const parsedTopP = rawTopP === "" ? null : parseFloat(rawTopP);
    const parsedTopK = rawTopK === "" ? null : parseInt(rawTopK, 10);
    const parsedMaxTok = parseInt($("enhMaxTokens").value, 10);
    const parsedTimeout = parseInt($("enhTimeoutSec").value, 10);
    return {
      provider: $("enhProvider").value,
      api_url: $("enhApiUrl").value.trim(),
      model: $("enhModel").value.trim(),
      api_key: $("enhApiKey").value.trim(),
      temperature: Number.isFinite(rawTemp) ? rawTemp : 0.4,
      top_p: Number.isFinite(parsedTopP) ? parsedTopP : null,
      top_k: Number.isFinite(parsedTopK) ? parsedTopK : null,
      max_tokens: Number.isFinite(parsedMaxTok) && parsedMaxTok > 0 ? parsedMaxTok : 1536,
      timeout_sec: Number.isFinite(parsedTimeout) && parsedTimeout > 0 ? parsedTimeout : 180,
      send_vision: $("enhVision").checked,
      enable_thinking: $("enhThinking").checked,
      enabled_by_default: $("enhDefaultOn").checked,
      default_style: $("enhDefaultStyle").value || "h3_enhance",
      custom_system_prompts: state.enhDraftPrompts,
    };
  };

  $("btnProbeEnhancer").addEventListener("click", async () => {
    $("enhProbeStatus").textContent = "接続確認中...";
    try {
      const res = await api("/api/enhancer/probe", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(readEnhForm()),
      });
      const models = res.models || [];
      if (models.length) {
        const sel = $("enhModelList");
        sel.innerHTML = `<option value="">取得モデルから選択 (${models.length}件)</option>`;
        for (const m of models) {
          const opt = document.createElement("option");
          opt.value = m;
          opt.textContent = m;
          sel.appendChild(opt);
        }
        sel.classList.remove("hidden");
        if (!$("enhModel").value.trim()) $("enhModel").value = models[0];
        $("enhProbeStatus").textContent = `接続OK: ${models.length} 件のモデルを検出しました。`;
      } else {
        $("enhProbeStatus").textContent = "接続OK（モデル一覧が空です。LM Studio 等でモデルをロードしてください）";
      }
    } catch (e) {
      $("enhProbeStatus").textContent = `接続失敗: ${e.message}`;
    }
  });

  $("enhModelList").addEventListener("change", (e) => {
    if (e.target.value) $("enhModel").value = e.target.value;
  });

  $("btnSaveEnhancer").addEventListener("click", async () => {
    try {
      state.enhancer = await api("/api/enhancer/config", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(readEnhForm()),
      });
      $("autoEnhanceCheck").checked = !!(state.enhancer.configured && state.enhancer.enabled_by_default);
      if (state.enhancer.default_style) {
        $("enhanceStyleSelect").value = state.enhancer.default_style;
      }
      closeEnh();
      refreshEnhancerStatusBadge();
      showToast("エンハンサー設定を保存しました");
    } catch (e) {
      $("enhProbeStatus").textContent = `保存失敗: ${e.message}`;
    }
  });

  $("btnCancelJob").addEventListener("click", async () => {
    if (!state.activeJobId) return;
    await cancelJobById(state.activeJobId);
  });

  // Wide prompt editor modal
  const PROMPT_EDITOR_FIELDS = [
    { id: "promptText", tabKey: "pe_tab_prompt", titleKey: "pe_title_prompt", hintKey: "prompt_ph" },
    { id: "negPromptText", tabKey: "pe_tab_neg", titleKey: "pe_title_neg", hintKey: "neg_prompt_ph" },
    { id: "enhancedPromptText", tabKey: "pe_tab_enh_prompt", titleKey: "pe_title_enh_prompt", hintKey: "enhanced_prompt_ph" },
    { id: "enhancedNegPromptText", tabKey: "pe_tab_enh_neg", titleKey: "pe_title_enh_neg", hintKey: "enhanced_neg_ph" },
    { id: "sysPromptText", tabKey: "pe_tab_sys", titleKey: "pe_title_sys", hintKey: "sys_prompt_ph" },
  ];
  let promptEditorActiveId = null;
  let promptEditorSnapshots = {};

  function updatePromptEditorStats() {
    const val = $("promptEditorTextarea").value || "";
    const chars = val.length;
    const lines = val ? val.split(/\r?\n/).length : 1;
    const words = val.trim() ? val.trim().split(/\s+/).length : 0;
    $("promptEditorStats").textContent = t("pe_stats", { chars, lines, words });
  }

  function commitPromptEditorCurrent() {
    if (!promptEditorActiveId) return;
    const target = $(promptEditorActiveId);
    if (!target) return;
    const nextVal = $("promptEditorTextarea").value;
    if (target.value !== nextVal) {
      target.value = nextVal;
      target.dispatchEvent(new Event("input", { bubbles: true }));
      if (
        (promptEditorActiveId === "enhancedPromptText" || promptEditorActiveId === "enhancedNegPromptText") &&
        nextVal.trim()
      ) {
        $("enhancedResultBox").classList.remove("hidden");
      }
    }
  }

  function switchPromptEditorTab(targetId) {
    commitPromptEditorCurrent();
    const meta = PROMPT_EDITOR_FIELDS.find((f) => f.id === targetId) || PROMPT_EDITOR_FIELDS[0];
    promptEditorActiveId = meta.id;
    const target = $(meta.id);
    if (!(meta.id in promptEditorSnapshots)) {
      promptEditorSnapshots[meta.id] = target ? target.value : "";
    }
    $("promptEditorTitle").textContent = t(meta.titleKey);
    $("promptEditorHint").textContent = t(meta.hintKey);
    const ta = $("promptEditorTextarea");
    ta.value = target ? target.value : "";
    ta.placeholder = target ? target.placeholder || "" : "";
    updatePromptEditorStats();

    const tabsEl = $("promptEditorTabs");
    tabsEl.innerHTML = "";
    const showEnhanced =
      !$("enhancedResultBox").classList.contains("hidden") ||
      meta.id === "enhancedPromptText" ||
      meta.id === "enhancedNegPromptText";
    for (const f of PROMPT_EDITOR_FIELDS) {
      if (f.id === "sysPromptText" && meta.id !== "sysPromptText" && !$("sysPromptText").value.trim()) {
        continue;
      }
      if ((f.id === "enhancedPromptText" || f.id === "enhancedNegPromptText") && !showEnhanced) {
        continue;
      }
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "prompt-editor-tab" + (f.id === meta.id ? " active" : "");
      btn.textContent = t(f.tabKey);
      btn.addEventListener("click", () => switchPromptEditorTab(f.id));
      tabsEl.appendChild(btn);
    }
    ta.focus();
    ta.setSelectionRange(ta.value.length, ta.value.length);
  }

  function openPromptEditor(targetId) {
    promptEditorSnapshots = {};
    promptEditorActiveId = null;
    $("promptEditorModal").classList.remove("hidden");
    switchPromptEditorTab(targetId);
  }

  function closePromptEditor(apply) {
    if (apply) {
      commitPromptEditorCurrent();
    } else {
      for (const [id, orig] of Object.entries(promptEditorSnapshots)) {
        const el = $(id);
        if (el && el.value !== orig) {
          el.value = orig;
          el.dispatchEvent(new Event("input", { bubbles: true }));
        }
      }
    }
    promptEditorActiveId = null;
    promptEditorSnapshots = {};
    $("promptEditorModal").classList.add("hidden");
  }

  document.querySelectorAll(".btn-expand-prompt").forEach((btn) => {
    btn.addEventListener("click", () => openPromptEditor(btn.dataset.expandTarget));
  });
  $("promptEditorTextarea").addEventListener("input", updatePromptEditorStats);
  $("promptEditorTextarea").addEventListener("keydown", (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
      e.preventDefault();
      closePromptEditor(true);
    }
  });
  $("btnApplyPromptEditor").addEventListener("click", () => closePromptEditor(true));
  $("btnClosePromptEditor").addEventListener("click", () => closePromptEditor(true));
  $("btnCancelPromptEditor").addEventListener("click", () => closePromptEditor(false));
  $("promptEditorModal").addEventListener("click", (e) => {
    if (e.target === $("promptEditorModal")) closePromptEditor(true);
  });

  // Take Settings Inspector modal handlers
  $("btnCloseTakeSettings").addEventListener("click", closeTakeSettingsModal);
  $("btnTakeSettingsLoad").addEventListener("click", () => {
    if (state.inspectedTake) {
      requestLoadTakeIntoForm(state.inspectedTake);
    }
  });
  $("takeSettingsModal").addEventListener("click", (e) => {
    if (e.target === $("takeSettingsModal")) closeTakeSettingsModal();
  });

  // Media lightbox modal close handlers
  $("btnPopupPlayer").addEventListener("click", () => openPopupForCurrentPlayer(null));
  $("btnCloseModal").addEventListener("click", closeMediaModal);
  $("mediaModal").addEventListener("click", (e) => {
    if (e.target === $("mediaModal")) closeMediaModal();
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      if (activeAppDialog) {
        activeAppDialog.finish(false);
      } else if (!$("mediaModal").classList.contains("hidden")) {
        closeMediaModal();
      } else if (!$("backupModal").classList.contains("hidden")) {
        closeBackupModal();
      } else if (!$("restoreModal").classList.contains("hidden")) {
        closeRestoreModal();
      } else if (!$("takeSettingsModal").classList.contains("hidden")) {
        closeTakeSettingsModal();
      } else if (!$("promptEditorModal").classList.contains("hidden")) {
        closePromptEditor(true);
      } else if (!queueDd.classList.contains("hidden")) {
        closeQueueDropdown();
      } else if (!settingsPop.classList.contains("hidden")) {
        closeSettingsMenu();
      }
    }
  });

  // Video time tracking for frame extraction
  $("mainVideo").addEventListener("timeupdate", () => {
    const t = $("mainVideo").currentTime || 0;
    $("curPlayTime").textContent = t.toFixed(2);
    $("extractSecInput").value = t.toFixed(2);
  });
  $("btnLinkLastFrame").addEventListener("click", () => extractAndLinkNextCut("last"));
  $("btnLinkCurrentTime").addEventListener("click", () =>
    extractAndLinkNextCut("time", $("mainVideo").currentTime || 0)
  );
  $("btnLinkExactSec").addEventListener("click", () =>
    extractAndLinkNextCut("time", parseFloat($("extractSecInput").value) || 0)
  );

  // History filter & batch delete
  $("historyFilterCut").addEventListener("change", renderHistory);
  $("btnDeleteSelected").addEventListener("click", async () => {
    if (!state.project) return;
    const ids = [...document.querySelectorAll(".hist-check:checked")].map((c) => c.value);
    if (!ids.length) return showToast("削除する履歴を選択してください");
    const takeById = new Map((state.project.takes || []).map((t) => [t.id, t]));
    const previewItems = ids.slice(0, 6).map((id) => {
      const t = takeById.get(id);
      if (!t) return id;
      const p = (t.prompt || t.enhanced_prompt || "(プロンプトなし)").replace(/\s+/g, " ").trim();
      return `Cut #${t.cut_number} (${t.width}x${t.height} ${t.frames}f) — ${p.slice(0, 48)}${p.length > 48 ? "…" : ""}`;
    });
    if (ids.length > 6) {
      previewItems.push(`… ほか ${ids.length - 6} 件`);
    }
    const ok = await showConfirmDialog({
      title: t("dlg_del_takes_title"),
      message: t("dlg_del_takes_msg", { n: ids.length }),
      detail: t("dlg_del_takes_detail"),
      items: previewItems,
      confirmText: t("dlg_del_takes_btn", { n: ids.length }),
      danger: true,
    });
    if (!ok) return;
    const res = await api(`/api/projects/${state.project.id}/takes/delete`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ take_ids: ids }),
    });
    await loadProjects(state.project.id, { preserveForm: true });
    const curCut = (state.project && state.project.cuts || []).find((c) => c.id === state.selectedCutId);
    if (curCut) {
      const selTake = resolveCutSelectedTake(curCut);
      if (selTake) playTake(selTake);
      else clearPreviewPlayer();
    }
    showToast(`${res.deleted} 件の履歴を削除しました`);
  });

  // Sequence Cut Edit Modal (NLE Continuous Program Monitor + Visual Timeline)
  const seqEditState = {
    overview: null,
    cutEdits: {}, // cut_id -> { cut_id, trim_start_sec, trim_end_sec, fit_mode }
    inserts: [],  // SequenceInsertClip[] + probed metadata
    activeTarget: null, // { type: "cut", cut_id } | { type: "insert", id }
    timeline: [], // resolved playable sequence clips in exact render order
    totalDur: 0,
    pxPerSec: 55,
    playing: false,
    activeSlot: 0, // 0 -> seqNleVidA, 1 -> seqNleVidB
    currentIdx: -1,
    currentGlobalSec: 0,
    standaloneClip: null, // used when previewing a clip outside render range / disabled
    stopAtGlobalSec: null,
    rafId: null,
    scrubbing: false,
    trimDrag: null,
  };

  const nleVids = [$("seqNleVidA"), $("seqNleVidB")];
  function getActiveNleVid() {
    return nleVids[seqEditState.activeSlot];
  }
  function getStandbyNleVid() {
    return nleVids[1 - seqEditState.activeSlot];
  }

  function parseOptionalSec(raw) {
    const s = String(raw == null ? "" : raw).trim();
    if (!s) return null;
    const n = parseFloat(s);
    return Number.isFinite(n) && n >= 0 ? Math.round(n * 100) / 100 : null;
  }

  function fmtTimecode(sec) {
    const s = Math.max(0, Number.isFinite(sec) ? sec : 0);
    const m = Math.floor(s / 60);
    const rem = s - m * 60;
    return `${String(m).padStart(2, "0")}:${rem < 10 ? "0" : ""}${rem.toFixed(2)}`;
  }

  function setNleVolume(vol) {
    const v = Math.max(0, Math.min(1, Number.isFinite(vol) ? vol : 1));
    nleVids.forEach((el) => {
      if (el) el.volume = v;
    });
  }

  function buildNleTimeline() {
    const items = [];
    if (!seqEditState.overview) {
      seqEditState.timeline = [];
      seqEditState.totalDur = 0;
      return items;
    }
    const lo = Math.min(parseInt($("renderStartCut").value, 10) || 0, parseInt($("renderEndCut").value, 10) || 0);
    const hi = Math.max(parseInt($("renderStartCut").value, 10) || 0, parseInt($("renderEndCut").value, 10) || 0);
    const cuts = seqEditState.overview.cuts || [];
    const existingCutIds = new Set(cuts.map((c) => c.cut_id));
    const enabledInserts = seqEditState.inserts
      .map((ins, idx) => ({ ins, idx }))
      .filter(({ ins }) => ins.enabled !== false && ins.video_url);

    const pushInsert = (ins) => {
      const srcDur = Math.max(0.1, ins.duration_sec || 0);
      if (!ins.duration_sec || srcDur <= 0.05) return;
      const st = Math.max(0, Math.min(srcDur - 0.05, ins.trim_start_sec != null ? ins.trim_start_sec : 0));
      const rawEnd = ins.trim_end_sec != null ? ins.trim_end_sec : srcDur;
      const en = Math.max(st + 0.05, Math.min(srcDur, rawEnd));
      const posLabel = ins.position === "opening" ? "OP" : ins.position === "ending" ? "ED" : "間";
      const disp = ins.name || ins.orig_name || (ins.asset_id || "").slice(0, 8);
      items.push({
        key: `ins:${ins.id}`,
        type: "insert",
        id: ins.id,
        label: `[${posLabel}] ${disp}`,
        shortLabel: `${posLabel}: ${disp}`,
        videoUrl: ins.video_url,
        srcDur,
        trimStart: st,
        trimEnd: en,
        usedDur: Math.max(0.05, en - st),
        fitMode: ins.fit_mode === "crop" ? "crop" : "pad",
        isTrimmed: st > 0.005 || en < srcDur - 0.005,
        autoTrimEnd: null,
      });
    };

    // 1. Opening inserts
    enabledInserts
      .filter(({ ins }) => ins.position === "opening")
      .sort((a, b) => (a.ins.order ?? 0) - (b.ins.order ?? 0) || a.idx - b.idx)
      .forEach(({ ins }) => pushInsert(ins));

    // 2. Cuts in range interleaved with after_cut inserts
    const selectedCuts = cuts
      .filter((c) => c.adopted && c.has_video && c.video_url && c.cut_number >= lo && c.cut_number <= hi)
      .sort((a, b) => a.cut_number - b.cut_number);
    for (const c of selectedCuts) {
      const ce = seqEditState.cutEdits[c.cut_id] || {};
      const srcDur = Math.max(0.1, c.duration_sec || 0);
      const st = Math.max(0, Math.min(srcDur - 0.05, ce.trim_start_sec != null ? ce.trim_start_sec : 0));
      const rawEnd = ce.trim_end_sec != null ? ce.trim_end_sec : (c.auto_trim_end_sec != null ? c.auto_trim_end_sec : srcDur);
      const en = Math.max(st + 0.05, Math.min(srcDur, rawEnd));
      items.push({
        key: `cut:${c.cut_id}`,
        type: "cut",
        id: c.cut_id,
        cutNumber: c.cut_number,
        label: `Cut ${c.cut_number}${c.cut_name ? ` — ${c.cut_name}` : ""}`,
        shortLabel: `Cut ${c.cut_number}${c.cut_name ? ` ${c.cut_name}` : ""}`,
        videoUrl: c.video_url,
        srcDur,
        trimStart: st,
        trimEnd: en,
        usedDur: Math.max(0.05, en - st),
        fitMode: ce.fit_mode === "crop" ? "crop" : "pad",
        isTrimmed: st > 0.005 || en < srcDur - 0.005,
        autoTrimEnd: c.auto_trim_end_sec ?? null,
      });

      enabledInserts
        .filter(({ ins }) => {
          if (ins.position !== "after_cut") return false;
          if (ins.after_cut_id && existingCutIds.has(ins.after_cut_id)) {
            return ins.after_cut_id === c.cut_id;
          }
          return ins.after_cut_number === c.cut_number;
        })
        .sort((a, b) => (a.ins.order ?? 0) - (b.ins.order ?? 0) || a.idx - b.idx)
        .forEach(({ ins }) => pushInsert(ins));
    }

    // 3. Ending inserts
    enabledInserts
      .filter(({ ins }) => ins.position === "ending")
      .sort((a, b) => (a.ins.order ?? 0) - (b.ins.order ?? 0) || a.idx - b.idx)
      .forEach(({ ins }) => pushInsert(ins));

    let cursor = 0;
    for (const it of items) {
      it.globalStart = cursor;
      it.globalEnd = cursor + it.usedDur;
      cursor = it.globalEnd;
    }
    seqEditState.timeline = items;
    seqEditState.totalDur = cursor;
    return items;
  }

  function updateSeqEditHeaderMeta() {
    const btn = $("btnSeqEditOpenProjDetails");
    if (btn && state.project) {
      const rw = state.project.render_width || state.project.default_width || 1280;
      const rh = state.project.render_height || state.project.default_height || 704;
      const rf = state.project.render_fps || state.project.default_fps || 24;
      btn.textContent = `🎞 出力: ${rw}×${rh} / ${rf}fps`;
    }
    buildNleTimeline();
    const durBadge = $("seqEditTotalDur");
    if (durBadge) {
      durBadge.textContent = `合計予想尺: ${seqEditState.totalDur.toFixed(2)}s (${seqEditState.timeline.length}クリップ)`;
    }
  }

  function updateNlePlayBtn() {
    const btn = $("btnNlePlayPause");
    if (!btn) return;
    btn.textContent = seqEditState.playing ? "⏸ 一時停止" : t("se_nle_play");
  }

  function pauseNlePlayback() {
    seqEditState.playing = false;
    seqEditState.stopAtGlobalSec = null;
    if (seqEditState.rafId) {
      cancelAnimationFrame(seqEditState.rafId);
      seqEditState.rafId = null;
    }
    nleVids.forEach((v) => {
      if (v) v.pause();
    });
    updateNlePlayBtn();
  }

  function updateNlePlayheadVisual(autoScroll = false) {
    const ph = $("seqNlePlayhead");
    const scroller = $("seqNleTrackScroll");
    if (!ph) return;
    const x = Math.max(0, seqEditState.currentGlobalSec * seqEditState.pxPerSec);
    ph.style.left = `${x}px`;
    if (autoScroll && scroller) {
      const vw = scroller.clientWidth;
      if (x < scroller.scrollLeft + 24) {
        scroller.scrollLeft = Math.max(0, x - 40);
      } else if (x > scroller.scrollLeft + vw - 40) {
        scroller.scrollLeft = Math.max(0, x - vw + 80);
      }
    }
  }

  function updateNleTimecodeUI(clip, localSec) {
    const gt = $("seqNleGlobalTime");
    const ct = $("seqPreviewTime");
    const ov = $("seqNleOverlayLabel");
    if (gt) {
      gt.textContent = `${fmtTimecode(seqEditState.currentGlobalSec)} / ${fmtTimecode(seqEditState.totalDur)}`;
    }
    if (clip) {
      const ls = Number.isFinite(localSec) ? localSec : clip.trimStart;
      if (ct) {
        ct.textContent = `クリップ内 ${ls.toFixed(2)}s / ${clip.srcDur.toFixed(2)}s (${clip.trimStart.toFixed(2)}〜${clip.trimEnd.toFixed(2)}s)`;
      }
      if (ov) {
        ov.textContent = `${clip.label} [${clip.fitMode === "crop" ? "Crop" : "Pad"}]`;
      }
    } else {
      if (ct) ct.textContent = "クリップ内 0.00s / 0.00s";
      if (ov) ov.textContent = "—";
    }
  }

  function loadVideoAtTime(vid, url, localSec, fitMode, playAfter) {
    vid.classList.toggle("fit-crop", fitMode === "crop");
    const targetSec = Math.max(0, Number.isFinite(localSec) ? localSec : 0);
    const sameUrl = vid.dataset.loadedUrl === url;
    const applySeek = () => {
      try {
        if (Math.abs((vid.currentTime || 0) - targetSec) > 0.025) {
          vid.currentTime = targetSec;
        }
      } catch {}
      if (playAfter) {
        vid.play().catch(() => {});
      }
    };
    if (sameUrl && vid.readyState >= 1) {
      applySeek();
    } else {
      vid.dataset.loadedUrl = url;
      const onLoaded = () => {
        vid.removeEventListener("loadedmetadata", onLoaded);
        applySeek();
      };
      vid.addEventListener("loadedmetadata", onLoaded);
      if (!sameUrl) {
        vid.src = url;
        vid.load();
      }
    }
  }

  function preloadStandbyClip(nextIdx) {
    const standby = getStandbyNleVid();
    if (!standby) return;
    if (nextIdx < 0 || nextIdx >= seqEditState.timeline.length) return;
    const next = seqEditState.timeline[nextIdx];
    if (standby.dataset.loadedUrl === next.videoUrl) {
      standby.classList.toggle("fit-crop", next.fitMode === "crop");
      if (standby.readyState >= 1 && Math.abs((standby.currentTime || 0) - next.trimStart) > 0.08) {
        try { standby.currentTime = next.trimStart; } catch {}
      }
      return;
    }
    standby.pause();
    loadVideoAtTime(standby, next.videoUrl, next.trimStart, next.fitMode, false);
  }

  function setActiveTargetFromClip(clip) {
    if (!clip) {
      seqEditState.activeTarget = null;
      $("btnSeqMarkStart").disabled = true;
      $("btnSeqMarkEnd").disabled = true;
      $("btnSeqClearTrim").disabled = true;
      return;
    }
    seqEditState.activeTarget =
      clip.type === "cut" ? { type: "cut", cut_id: clip.id } : { type: "insert", id: clip.id };
    $("btnSeqMarkStart").disabled = false;
    $("btnSeqMarkEnd").disabled = false;
    $("btnSeqClearTrim").disabled = false;
  }

  function highlightActiveClipUI() {
    const t = seqEditState.activeTarget;
    const activeKey = t ? (t.type === "cut" ? `cut:${t.cut_id}` : `ins:${t.id}`) : null;
    document.querySelectorAll("#seqNleTrack .nle-clip").forEach((el) => {
      el.classList.toggle("is-selected", el.dataset.key === activeKey);
    });
    document.querySelectorAll("#seqInsertsList .seq-row").forEach((el) => {
      el.classList.toggle("seq-row-active", t && t.type === "insert" && el.dataset.insId === t.id);
    });
    document.querySelectorAll("#seqCutsList .seq-row").forEach((el) => {
      el.classList.toggle("seq-row-active", t && t.type === "cut" && el.dataset.cutId === t.cut_id);
    });
  }

  function seekNleGlobal(gSec, opts = {}) {
    const tl = seqEditState.timeline;
    const emptyEl = $("seqNleEmptyOverlay");
    if (!tl.length) {
      if (emptyEl) emptyEl.classList.remove("hidden");
      seqEditState.currentIdx = -1;
      seqEditState.currentGlobalSec = 0;
      setActiveTargetFromClip(null);
      updateNleTimecodeUI(null, 0);
      updateNlePlayheadVisual(false);
      return;
    }
    if (emptyEl) emptyEl.classList.add("hidden");
    seqEditState.standaloneClip = null;

    const clamped = Math.max(0, Math.min(seqEditState.totalDur, Number.isFinite(gSec) ? gSec : 0));
    let idx = tl.length - 1;
    for (let i = 0; i < tl.length; i++) {
      if (clamped < tl[i].globalEnd - 0.0005 || i === tl.length - 1) {
        idx = i;
        break;
      }
    }
    const clip = tl[idx];
    const localSec = Math.min(clip.trimEnd, Math.max(clip.trimStart, clip.trimStart + (clamped - clip.globalStart)));
    seqEditState.currentIdx = idx;
    seqEditState.currentGlobalSec = clamped;
    setActiveTargetFromClip(clip);

    const shouldPlay = opts.autoPlay === true || (opts.keepPlaying && seqEditState.playing);
    if (!shouldPlay && !opts.keepPlaying) {
      pauseNlePlayback();
    }
    const activeVid = getActiveNleVid();
    const standbyVid = getStandbyNleVid();
    if (standbyVid) standbyVid.pause();
    loadVideoAtTime(activeVid, clip.videoUrl, localSec, clip.fitMode, shouldPlay);
    preloadStandbyClip(idx + 1);
    updateNleTimecodeUI(clip, localSec);
    updateNlePlayheadVisual(!!opts.autoScroll);
    highlightActiveClipUI();

    if (shouldPlay) {
      seqEditState.playing = true;
      updateNlePlayBtn();
      startNleTicker();
    }
  }

  function startNleTicker() {
    if (seqEditState.rafId) cancelAnimationFrame(seqEditState.rafId);
    const tick = () => {
      if (!seqEditState.playing) {
        seqEditState.rafId = null;
        return;
      }
      const vid = getActiveNleVid();
      // Standalone mode (when previewing a disabled insert or out-of-range cut)
      if (seqEditState.standaloneClip) {
        const sc = seqEditState.standaloneClip;
        const cur = Number.isFinite(vid.currentTime) ? vid.currentTime : sc.trimStart;
        updateNleTimecodeUI(sc, cur);
        if (cur >= sc.trimEnd - 0.03 || vid.ended) {
          pauseNlePlayback();
          return;
        }
        seqEditState.rafId = requestAnimationFrame(tick);
        return;
      }

      const tl = seqEditState.timeline;
      const idx = seqEditState.currentIdx;
      if (idx < 0 || idx >= tl.length) {
        pauseNlePlayback();
        return;
      }
      const clip = tl[idx];
      const curLocal = Number.isFinite(vid.currentTime) ? vid.currentTime : clip.trimStart;
      const gNow = Math.min(clip.globalEnd, clip.globalStart + Math.max(0, curLocal - clip.trimStart));
      seqEditState.currentGlobalSec = gNow;
      updateNleTimecodeUI(clip, curLocal);
      updateNlePlayheadVisual(true);

      if (seqEditState.stopAtGlobalSec != null && gNow >= seqEditState.stopAtGlobalSec) {
        pauseNlePlayback();
        return;
      }

      if (curLocal >= clip.trimEnd - 0.035 || vid.ended) {
        const nextIdx = idx + 1;
        if (nextIdx < tl.length) {
          const next = tl[nextIdx];
          const standby = getStandbyNleVid();
          const oldActive = vid;
          seqEditState.activeSlot = 1 - seqEditState.activeSlot;
          seqEditState.currentIdx = nextIdx;
          seqEditState.currentGlobalSec = next.globalStart;
          setActiveTargetFromClip(next);

          oldActive.pause();
          oldActive.classList.remove("is-active");
          standby.classList.add("is-active");
          loadVideoAtTime(standby, next.videoUrl, next.trimStart, next.fitMode, true);
          preloadStandbyClip(nextIdx + 1);
          updateNleTimecodeUI(next, next.trimStart);
          updateNlePlayheadVisual(true);
          highlightActiveClipUI();
        } else {
          seqEditState.currentGlobalSec = seqEditState.totalDur;
          updateNlePlayheadVisual(false);
          pauseNlePlayback();
          return;
        }
      }
      seqEditState.rafId = requestAnimationFrame(tick);
    };
    seqEditState.rafId = requestAnimationFrame(tick);
  }

  function renderNleTimeline() {
    updateSeqEditHeaderMeta();
    const ruler = $("seqNleRuler");
    const track = $("seqNleTrack");
    const canvas = $("seqNleCanvas");
    if (!ruler || !track || !canvas) return;

    const tl = seqEditState.timeline;
    const px = seqEditState.pxPerSec;
    const totalW = Math.max(($("seqNleTrackScroll")?.clientWidth || 720) - 2, Math.ceil(seqEditState.totalDur * px) + 40);
    canvas.style.width = `${totalW}px`;

    // Time ruler ticks adapted to zoom level
    ruler.innerHTML = "";
    const step = px >= 80 ? 1 : px >= 40 ? 2 : 5;
    const maxSec = Math.max(step, Math.ceil(seqEditState.totalDur) + step);
    for (let s = 0; s <= maxSec; s += step) {
      const tick = document.createElement("div");
      tick.className = "nle-tick";
      tick.style.left = `${s * px}px`;
      const mm = Math.floor(s / 60);
      const ss = s % 60;
      tick.textContent = `${mm}:${String(ss).padStart(2, "0")}`;
      ruler.appendChild(tick);
    }

    // Visual clip blocks with left/right trim drag handles
    track.innerHTML = "";
    const activeT = seqEditState.activeTarget;
    const activeKey = activeT ? (activeT.type === "cut" ? `cut:${activeT.cut_id}` : `ins:${activeT.id}`) : null;
    for (const it of tl) {
      const el = document.createElement("div");
      el.className = `nle-clip${it.type === "insert" ? " is-insert" : ""}${it.key === activeKey ? " is-selected" : ""}`;
      el.dataset.key = it.key;
      const leftPx = it.globalStart * px;
      const widthPx = Math.max(24, it.usedDur * px);
      el.style.left = `${leftPx}px`;
      el.style.width = `${widthPx}px`;
      el.title = `${it.label} (${it.trimStart.toFixed(2)}s 〜 ${it.trimEnd.toFixed(2)}s / 元 ${it.srcDur.toFixed(2)}s)`;

      const hL = document.createElement("div");
      hL.className = "nle-handle nle-handle-l";
      hL.title = "ドラッグで開始点をトリム";
      const hR = document.createElement("div");
      hR.className = "nle-handle nle-handle-r";
      hR.title = "ドラッグで終了点をトリム";

      const body = document.createElement("div");
      body.className = "nle-clip-body";
      body.innerHTML = `
        <div class="nle-clip-name">${escapeHtml(it.shortLabel)}</div>
        <div class="nle-clip-meta">${it.usedDur.toFixed(2)}s${it.isTrimmed ? " ✂" : ""} · ${it.fitMode === "crop" ? "Crop" : "Pad"}</div>
      `;

      const startTrimDrag = (side, e) => {
        e.stopPropagation();
        e.preventDefault();
        pauseNlePlayback();
        seqEditState.trimDrag = {
          side,
          item: it,
          startX: e.clientX,
          origStart: it.trimStart,
          origEnd: it.trimEnd,
          handleEl: side === "left" ? hL : hR,
        };
        (side === "left" ? hL : hR).classList.add("is-dragging");
        setActiveTargetFromClip(it);
        highlightActiveClipUI();
        const tip = $("seqNleOverlayTrimTip");
        if (tip) {
          tip.textContent = side === "left" ? `開始: ${it.trimStart.toFixed(2)}s` : `終了: ${it.trimEnd.toFixed(2)}s`;
          tip.classList.remove("hidden");
        }
      };
      hL.addEventListener("pointerdown", (e) => startTrimDrag("left", e));
      hR.addEventListener("pointerdown", (e) => startTrimDrag("right", e));

      el.appendChild(hL);
      el.appendChild(body);
      el.appendChild(hR);
      track.appendChild(el);
    }

    const emptyEl = $("seqNleEmptyOverlay");
    if (emptyEl) emptyEl.classList.toggle("hidden", tl.length > 0 || !!seqEditState.standaloneClip);
    updateNlePlayheadVisual(false);
  }

  function applyTrimValueToSource(item, newStart, newEnd) {
    const rStart = Math.round(newStart * 100) / 100;
    const rEnd = Math.round(newEnd * 100) / 100;
    if (item.type === "cut") {
      const ce = seqEditState.cutEdits[item.id] || {
        cut_id: item.id,
        trim_start_sec: null,
        trim_end_sec: null,
        fit_mode: item.fitMode || "pad",
      };
      ce.trim_start_sec = rStart <= 0.01 ? null : rStart;
      const defaultEnd = item.autoTrimEnd != null ? item.autoTrimEnd : item.srcDur;
      ce.trim_end_sec = Math.abs(rEnd - defaultEnd) <= 0.02 ? null : rEnd;
      if (ce.trim_start_sec == null && ce.trim_end_sec == null && (ce.fit_mode || "pad") === "pad") {
        delete seqEditState.cutEdits[item.id];
      } else {
        seqEditState.cutEdits[item.id] = ce;
      }
    } else {
      const ins = seqEditState.inserts.find((x) => x.id === item.id);
      if (ins) {
        ins.trim_start_sec = rStart <= 0.01 ? null : rStart;
        ins.trim_end_sec = Math.abs(rEnd - item.srcDur) <= 0.02 ? null : rEnd;
      }
    }
  }

  function resetSeqPreviewPlayer() {
    pauseNlePlayback();
    nleVids.forEach((v) => {
      if (!v) return;
      v.removeAttribute("src");
      v.dataset.loadedUrl = "";
      v.load();
    });
    seqEditState.activeTarget = null;
    seqEditState.standaloneClip = null;
    seqEditState.currentIdx = -1;
    seqEditState.currentGlobalSec = 0;
    updateNleTimecodeUI(null, 0);
    $("btnSeqMarkStart").disabled = true;
    $("btnSeqMarkEnd").disabled = true;
    $("btnSeqClearTrim").disabled = true;
  }

  function selectSeqPreviewTarget(target, autoPlay = true) {
    buildNleTimeline();
    const key = target.type === "cut" ? `cut:${target.cut_id}` : `ins:${target.id}`;
    const tlItem = seqEditState.timeline.find((x) => x.key === key);
    if (tlItem) {
      seekNleGlobal(tlItem.globalStart, { autoPlay, autoScroll: true });
      return;
    }
    // Fallback for out-of-range cut or disabled insert: play standalone so user can still inspect/trim it
    let clip = null;
    if (target.type === "cut") {
      const c = (seqEditState.overview?.cuts || []).find((x) => x.cut_id === target.cut_id);
      if (!c || !c.video_url) return showToast("このカットには生成済み動画がありません");
      const ce = seqEditState.cutEdits[c.cut_id] || {};
      const srcDur = Math.max(0.1, c.duration_sec || 0);
      clip = {
        key,
        type: "cut",
        id: c.cut_id,
        label: `Cut ${c.cut_number}${c.cut_name ? ` — ${c.cut_name}` : ""} (単体プレビュー)`,
        videoUrl: c.video_url,
        srcDur,
        trimStart: ce.trim_start_sec ?? 0,
        trimEnd: ce.trim_end_sec ?? c.auto_trim_end_sec ?? srcDur,
        fitMode: ce.fit_mode === "crop" ? "crop" : "pad",
      };
    } else {
      const ins = seqEditState.inserts.find((x) => x.id === target.id);
      if (!ins || !ins.video_url) return showToast("外部動画ファイルが見つかりません");
      const srcDur = Math.max(0.1, ins.duration_sec || 1);
      clip = {
        key,
        type: "insert",
        id: ins.id,
        label: `外部動画: ${ins.name || ins.orig_name} (単体プレビュー)`,
        videoUrl: ins.video_url,
        srcDur,
        trimStart: ins.trim_start_sec ?? 0,
        trimEnd: ins.trim_end_sec ?? srcDur,
        fitMode: ins.fit_mode === "crop" ? "crop" : "pad",
      };
    }
    pauseNlePlayback();
    seqEditState.standaloneClip = clip;
    setActiveTargetFromClip(clip);
    const emptyEl = $("seqNleEmptyOverlay");
    if (emptyEl) emptyEl.classList.add("hidden");
    loadVideoAtTime(getActiveNleVid(), clip.videoUrl, clip.trimStart, clip.fitMode, autoPlay);
    updateNleTimecodeUI(clip, clip.trimStart);
    highlightActiveClipUI();
    if (autoPlay) {
      seqEditState.playing = true;
      updateNlePlayBtn();
      startNleTicker();
    }
  }

  function renderSeqEditLists() {
    renderSeqInsertsList();
    renderSeqCutsList();
    renderNleTimeline();
    highlightActiveClipUI();
  }

  function renderSeqInsertsList() {
    const wrap = $("seqInsertsList");
    wrap.innerHTML = "";
    if (!seqEditState.inserts.length) {
      wrap.innerHTML = `<div class="hint" style="margin:2px 0">外部動画はまだ登録されていません（オープニング・アイキャッチ・エンディング等を追加できます）。</div>`;
      return;
    }
    const cuts = seqEditState.overview?.cuts || [];
    for (const ins of seqEditState.inserts) {
      const row = document.createElement("div");
      const isAct = seqEditState.activeTarget && seqEditState.activeTarget.type === "insert" && seqEditState.activeTarget.id === ins.id;
      row.className = `seq-row${isAct ? " seq-row-active" : ""}${ins.enabled ? "" : " seq-row-muted"}`;
      row.dataset.insId = ins.id;

      const durText = ins.duration_sec ? `${ins.duration_sec}s` : "読込中/不明";
      const dimText = ins.width && ins.height ? `${ins.width}×${ins.height}` : "";
      const cutOptsHtml = cuts
        .map((c) => {
          const sel = ins.after_cut_id === c.cut_id || (!ins.after_cut_id && ins.after_cut_number === c.cut_number) ? "selected" : "";
          return `<option value="${escapeHtml(c.cut_id)}" ${sel}>Cut ${c.cut_number}${c.cut_name ? `: ${escapeHtml(c.cut_name)}` : ""}</option>`;
        })
        .join("");

      row.innerHTML = `
        <label class="seq-field-inline" title="連続レンダリングに含める">
          <input type="checkbox" data-f="enabled" ${ins.enabled ? "checked" : ""} />
        </label>
        <div class="seq-field-inline">
          <input type="text" data-f="name" value="${escapeHtml(ins.name || "")}" placeholder="名称 (例: オープニング)" />
        </div>
        <div class="seq-field-inline">
          <select data-f="position">
            <option value="opening" ${ins.position === "opening" ? "selected" : ""}>オープニング（最初）</option>
            <option value="after_cut" ${ins.position === "after_cut" ? "selected" : ""}>カットの後（間）</option>
            <option value="ending" ${ins.position === "ending" ? "selected" : ""}>エンディング（終わり）</option>
          </select>
        </div>
        <div class="seq-field-inline ${ins.position === "after_cut" ? "" : "hidden"}" data-wrap="after_cut">
          <select data-f="after_cut_id">${cutOptsHtml}</select>
        </div>
        <label class="seq-field-inline">順
          <input type="number" data-f="order" value="${ins.order ?? 0}" step="1" style="width:48px" />
        </label>
        <label class="seq-field-inline">開始(s)
          <input type="number" data-f="trim_start_sec" value="${ins.trim_start_sec ?? ""}" min="0" step="0.05" placeholder="0.00" />
        </label>
        <label class="seq-field-inline">終了(s)
          <input type="number" data-f="trim_end_sec" value="${ins.trim_end_sec ?? ""}" min="0" step="0.05" placeholder="${ins.duration_sec ?? "フル"}" />
        </label>
        <div class="seq-field-inline">
          <select data-f="fit_mode" title="画面比率が異なる場合の合わせ方">
            <option value="pad" ${(ins.fit_mode || "pad") === "pad" ? "selected" : ""}>Pad (黒帯)</option>
            <option value="crop" ${ins.fit_mode === "crop" ? "selected" : ""}>Crop (切抜)</option>
          </select>
        </div>
        <span class="seq-row-sub">${escapeHtml([durText, dimText].filter(Boolean).join(" / "))}</span>
        <div class="inline-controls" style="margin-left:auto">
          <button type="button" class="btn btn-xs btn-accent" data-act="preview" title="ここから連続再生">▶</button>
          <button type="button" class="btn btn-xs btn-danger" data-act="delete" title="削除">🗑</button>
        </div>
      `;

      row.querySelector('[data-f="enabled"]').addEventListener("change", (e) => {
        ins.enabled = e.target.checked;
        row.classList.toggle("seq-row-muted", !ins.enabled);
        renderNleTimeline();
      });
      row.querySelector('[data-f="name"]').addEventListener("input", (e) => {
        ins.name = e.target.value;
        renderNleTimeline();
      });
      row.querySelector('[data-f="position"]').addEventListener("change", (e) => {
        ins.position = e.target.value;
        if (ins.position === "after_cut" && !ins.after_cut_id && cuts.length) {
          ins.after_cut_id = cuts[0].cut_id;
          ins.after_cut_number = cuts[0].cut_number;
        }
        renderSeqEditLists();
      });
      row.querySelector('[data-f="after_cut_id"]').addEventListener("change", (e) => {
        ins.after_cut_id = e.target.value;
        const found = cuts.find((c) => c.cut_id === ins.after_cut_id);
        ins.after_cut_number = found ? found.cut_number : null;
        renderNleTimeline();
      });
      row.querySelector('[data-f="order"]').addEventListener("input", (e) => {
        ins.order = parseInt(e.target.value, 10) || 0;
        renderNleTimeline();
      });
      row.querySelector('[data-f="trim_start_sec"]').addEventListener("input", (e) => {
        ins.trim_start_sec = parseOptionalSec(e.target.value);
        renderNleTimeline();
      });
      row.querySelector('[data-f="trim_end_sec"]').addEventListener("input", (e) => {
        ins.trim_end_sec = parseOptionalSec(e.target.value);
        renderNleTimeline();
      });
      row.querySelector('[data-f="fit_mode"]').addEventListener("change", (e) => {
        ins.fit_mode = e.target.value === "crop" ? "crop" : "pad";
        renderNleTimeline();
      });
      row.querySelector('[data-act="preview"]').addEventListener("click", () => {
        selectSeqPreviewTarget({ type: "insert", id: ins.id }, true);
      });
      row.querySelector('[data-act="delete"]').addEventListener("click", () => {
        seqEditState.inserts = seqEditState.inserts.filter((x) => x.id !== ins.id);
        if (seqEditState.activeTarget && seqEditState.activeTarget.type === "insert" && seqEditState.activeTarget.id === ins.id) {
          resetSeqPreviewPlayer();
        }
        renderSeqEditLists();
      });
      wrap.appendChild(row);
    }
  }

  function renderSeqCutsList() {
    const wrap = $("seqCutsList");
    wrap.innerHTML = "";
    const cuts = seqEditState.overview?.cuts || [];
    if (!cuts.length) {
      wrap.innerHTML = `<div class="hint">カットがありません。</div>`;
      return;
    }
    const lo = Math.min(parseInt($("renderStartCut").value, 10) || 0, parseInt($("renderEndCut").value, 10) || 0);
    const hi = Math.max(parseInt($("renderStartCut").value, 10) || 0, parseInt($("renderEndCut").value, 10) || 0);
    for (const c of cuts) {
      const ce = seqEditState.cutEdits[c.cut_id] || {
        cut_id: c.cut_id,
        trim_start_sec: null,
        trim_end_sec: null,
        fit_mode: "pad",
      };
      const inRange = c.cut_number >= lo && c.cut_number <= hi;
      const isAct = seqEditState.activeTarget && seqEditState.activeTarget.type === "cut" && seqEditState.activeTarget.cut_id === c.cut_id;
      const row = document.createElement("div");
      row.className = `seq-row${isAct ? " seq-row-active" : ""}${!c.adopted || !c.has_video || !inRange ? " seq-row-muted" : ""}`;
      row.dataset.cutId = c.cut_id;

      const badges = [];
      if (!c.adopted) badges.push("採用OFF");
      if (!inRange) badges.push("範囲外");
      if (!c.has_video) badges.push("未生成");
      if (c.source_warning === "master_missing") badges.push("プレビューのみ");
      if (c.probe_warning) badges.push("推定尺");
      if (c.duration_sec != null) badges.push(`尺 ${c.duration_sec}s`);
      if (c.width && c.height) badges.push(`${c.width}×${c.height}`);
      if (c.auto_trim_end_sec != null) badges.push(`自動連結終了 ${c.auto_trim_end_sec}s`);

      const endPh = c.auto_trim_end_sec != null ? `自動:${c.auto_trim_end_sec}` : (c.duration_sec != null ? `${c.duration_sec}` : "フル");
      row.innerHTML = `
        <div class="seq-row-title">
          <strong>Cut ${c.cut_number}${c.cut_name ? ` — ${escapeHtml(c.cut_name)}` : ""}</strong>
          <span class="seq-row-sub">${escapeHtml(badges.join(" / "))}</span>
        </div>
        <label class="seq-field-inline">開始(s)
          <input type="number" data-f="trim_start_sec" value="${ce.trim_start_sec ?? ""}" min="0" step="0.05" placeholder="0.00" />
        </label>
        <label class="seq-field-inline">終了(s)
          <input type="number" data-f="trim_end_sec" value="${ce.trim_end_sec ?? ""}" min="0" step="0.05" placeholder="${escapeHtml(endPh)}" />
        </label>
        <div class="seq-field-inline">
          <select data-f="fit_mode" title="画面比率が異なる場合の合わせ方">
            <option value="pad" ${(ce.fit_mode || "pad") === "pad" ? "selected" : ""}>Pad (黒帯)</option>
            <option value="crop" ${ce.fit_mode === "crop" ? "selected" : ""}>Crop (切抜)</option>
          </select>
        </div>
        <div class="inline-controls">
          <button type="button" class="btn btn-xs btn-accent" data-act="preview" ${c.has_video ? "" : "disabled"} title="ここから連続再生">▶</button>
          <button type="button" class="btn btn-xs" data-act="reset" title="このカットの編集をリセット">↺</button>
        </div>
      `;

      const commitEdit = () => {
        if (ce.trim_start_sec == null && ce.trim_end_sec == null && (ce.fit_mode || "pad") === "pad") {
          delete seqEditState.cutEdits[c.cut_id];
        } else {
          seqEditState.cutEdits[c.cut_id] = { ...ce };
        }
        renderNleTimeline();
      };
      row.querySelector('[data-f="trim_start_sec"]').addEventListener("input", (e) => {
        ce.trim_start_sec = parseOptionalSec(e.target.value);
        commitEdit();
      });
      row.querySelector('[data-f="trim_end_sec"]').addEventListener("input", (e) => {
        ce.trim_end_sec = parseOptionalSec(e.target.value);
        commitEdit();
      });
      row.querySelector('[data-f="fit_mode"]').addEventListener("change", (e) => {
        ce.fit_mode = e.target.value === "crop" ? "crop" : "pad";
        commitEdit();
      });
      row.querySelector('[data-act="preview"]').addEventListener("click", () => {
        selectSeqPreviewTarget({ type: "cut", cut_id: c.cut_id }, true);
      });
      row.querySelector('[data-act="reset"]').addEventListener("click", () => {
        delete seqEditState.cutEdits[c.cut_id];
        renderSeqEditLists();
      });
      wrap.appendChild(row);
    }
  }

  async function uploadExternalSeqVideos(fileList) {
    if (!state.project || !fileList || !fileList.length) return;
    const defaultPos = $("seqInsertDefaultPos").value || "opening";
    const cuts = seqEditState.overview?.cuts || [];
    for (const file of [...fileList]) {
      try {
        showToast(`外部動画をアップロード中: ${file.name}...`);
        const res = await api(`/api/projects/${state.project.id}/assets`, {
          method: "POST",
          headers: {
            "X-Filename": encodeURIComponent(file.name),
            "X-Kind": "seq_video",
            "Content-Type": file.type || "application/octet-stream",
          },
          body: file,
        });
        const asset = res.asset;
        const baseName = file.name.replace(/\.[^.]+$/, "");
        const maxOrder = seqEditState.inserts
          .filter((i) => i.position === defaultPos)
          .reduce((m, i) => Math.max(m, i.order ?? 0), -1);
        const newIns = {
          id: `ins_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`,
          name: baseName,
          asset_id: asset.id,
          orig_name: asset.orig_name,
          position: defaultPos,
          after_cut_id: defaultPos === "after_cut" && cuts.length ? cuts[0].cut_id : null,
          after_cut_number: defaultPos === "after_cut" && cuts.length ? cuts[0].cut_number : null,
          order: maxOrder + 1,
          enabled: true,
          trim_start_sec: null,
          trim_end_sec: null,
          fit_mode: "pad",
          exists: true,
          video_url: `/api/projects/${state.project.id}/assets/${asset.id}`,
          duration_sec: null,
          width: null,
          height: null,
        };
        seqEditState.inserts.push(newIns);
        renderSeqEditLists();
        // Probe metadata asynchronously via browser video element for immediate timeline placement
        const probeVid = document.createElement("video");
        probeVid.preload = "metadata";
        probeVid.src = newIns.video_url;
        probeVid.onloadedmetadata = () => {
          if (Number.isFinite(probeVid.duration)) {
            newIns.duration_sec = Math.round(probeVid.duration * 100) / 100;
          }
          if (probeVid.videoWidth && probeVid.videoHeight) {
            newIns.width = probeVid.videoWidth;
            newIns.height = probeVid.videoHeight;
          }
          renderSeqEditLists();
          if (seqEditState.currentIdx < 0 && seqEditState.timeline.length) {
            seekNleGlobal(0, { autoPlay: false });
          }
        };
        showToast(`外部動画「${baseName}」を追加しました`);
      } catch (e) {
        showToast(`アップロード失敗 (${file.name}): ${e.message}`, 5000);
      }
    }
  }

  function fitNleZoomToViewport() {
    const scroller = $("seqNleTrackScroll");
    if (!scroller || seqEditState.totalDur <= 0.1) return;
    const vw = Math.max(320, scroller.clientWidth - 48);
    const ideal = Math.max(20, Math.min(150, Math.floor(vw / seqEditState.totalDur)));
    seqEditState.pxPerSec = ideal;
    if ($("seqNleZoom")) $("seqNleZoom").value = ideal;
    renderNleTimeline();
  }

  function closeSeqEditModal() {
    resetSeqPreviewPlayer();
    $("seqEditModal").classList.add("hidden");
  }

  let seqEditLoading = false;
  async function openSeqEditModal() {
    if (!state.project) return showToast("プロジェクトが選択されていません");
    if (seqEditLoading) return;
    seqEditLoading = true;
    const openBtn = $("btnOpenSeqEdit");
    const prevBtnText = openBtn ? openBtn.textContent : "";
    if (openBtn) {
      openBtn.disabled = true;
      openBtn.textContent = "⏳ 読込中...";
    }
    try {
      const ov = await api(`/api/projects/${state.project.id}/sequence-edit`);
      seqEditState.overview = ov;
      seqEditState.cutEdits = {};
      for (const c of ov.cuts || []) {
        if (c.trim_start_sec != null || c.trim_end_sec != null || (c.fit_mode && c.fit_mode !== "pad")) {
          seqEditState.cutEdits[c.cut_id] = {
            cut_id: c.cut_id,
            trim_start_sec: c.trim_start_sec,
            trim_end_sec: c.trim_end_sec,
            fit_mode: c.fit_mode || "pad",
          };
        }
      }
      seqEditState.inserts = (ov.inserts || []).map((x) => ({ ...x }));
      resetSeqPreviewPlayer();
      const volEl = $("seqNleVolume");
      setNleVolume(volEl ? (parseFloat(volEl.value) || 1) : 1);
      $("seqEditModal").classList.remove("hidden");
      renderSeqEditLists();
      fitNleZoomToViewport();
      if (seqEditState.timeline.length > 0) {
        seekNleGlobal(0, { autoPlay: false });
      }
      // Browser metadata self-healing: if ffprobe could not inspect an existing insert,
      // let HTML5 <video> probe its duration/dimensions so it still appears on the timeline.
      for (const ins of seqEditState.inserts) {
        if (ins.exists && ins.video_url && !ins.duration_sec) {
          const pv = document.createElement("video");
          pv.preload = "metadata";
          pv.src = ins.video_url;
          pv.onloadedmetadata = () => {
            let changed = false;
            if (Number.isFinite(pv.duration) && pv.duration > 0) {
              ins.duration_sec = Math.round(pv.duration * 100) / 100;
              changed = true;
            }
            if (pv.videoWidth && pv.videoHeight) {
              ins.width = pv.videoWidth;
              ins.height = pv.videoHeight;
              changed = true;
            }
            if (changed && !$("seqEditModal").classList.contains("hidden")) {
              renderSeqEditLists();
            }
          };
        }
      }
    } catch (e) {
      console.error("[SeqEdit] openSeqEditModal failed:", e);
      showToast(`カット編集の読込失敗: ${e.message}`, 5000);
    } finally {
      seqEditLoading = false;
      if (openBtn) {
        openBtn.disabled = false;
        openBtn.textContent = prevBtnText;
      }
    }
  }

  async function saveSeqEditConfig() {
    if (!state.project) return false;
    const payload = {
      cut_edits: seqEditState.cutEdits,
      inserts: seqEditState.inserts.map((ins) => ({
        id: ins.id,
        name: ins.name || "",
        asset_id: ins.asset_id,
        position: ins.position || "opening",
        after_cut_id: ins.position === "after_cut" ? ins.after_cut_id : null,
        after_cut_number: ins.position === "after_cut" ? ins.after_cut_number : null,
        order: ins.order ?? 0,
        enabled: ins.enabled !== false,
        trim_start_sec: ins.trim_start_sec,
        trim_end_sec: ins.trim_end_sec,
        fit_mode: ins.fit_mode || "pad",
      })),
    };
    const updated = await api(`/api/projects/${state.project.id}/sequence-edit`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    seqEditState.overview = updated;
    await loadProject(state.project.id, { preserveForm: true });
    showToast("カット編集を保存しました");
    return true;
  }

  $("btnOpenSeqEdit").addEventListener("click", openSeqEditModal);
  $("btnCloseSeqEdit").addEventListener("click", closeSeqEditModal);
  $("btnCancelSeqEdit").addEventListener("click", closeSeqEditModal);
  $("seqEditModal").addEventListener("click", (e) => {
    if (e.target === $("seqEditModal")) closeSeqEditModal();
  });
  $("btnSeqEditOpenProjDetails").addEventListener("click", () => {
    openProjectDetailsModal();
  });

  // NLE Transport Controls
  function toggleNlePlayPause() {
    if (seqEditState.playing) {
      pauseNlePlayback();
      return;
    }
    if (seqEditState.standaloneClip) {
      seqEditState.playing = true;
      updateNlePlayBtn();
      getActiveNleVid().play().catch(() => {});
      startNleTicker();
      return;
    }
    if (!seqEditState.timeline.length) return;
    const startSec = seqEditState.currentGlobalSec >= seqEditState.totalDur - 0.05 ? 0 : seqEditState.currentGlobalSec;
    seekNleGlobal(startSec, { autoPlay: true, autoScroll: true });
  }
  $("btnNlePlayPause").addEventListener("click", toggleNlePlayPause);
  $("btnNleToStart").addEventListener("click", () => {
    if (!seqEditState.timeline.length) return;
    seekNleGlobal(0, { autoPlay: false, autoScroll: true });
  });
  $("btnNlePrevClip").addEventListener("click", () => {
    const tl = seqEditState.timeline;
    if (!tl.length) return;
    const idx = Math.max(0, seqEditState.currentIdx);
    const curClip = tl[idx];
    const targetIdx = seqEditState.currentGlobalSec > curClip.globalStart + 0.35 ? idx : Math.max(0, idx - 1);
    seekNleGlobal(tl[targetIdx].globalStart, { keepPlaying: true, autoScroll: true });
  });
  $("btnNleNextClip").addEventListener("click", () => {
    const tl = seqEditState.timeline;
    if (!tl.length) return;
    const nextIdx = Math.min(tl.length - 1, Math.max(0, seqEditState.currentIdx) + 1);
    seekNleGlobal(tl[nextIdx].globalStart, { keepPlaying: true, autoScroll: true });
  });
  function stepNleSeconds(deltaSec) {
    pauseNlePlayback();
    if (seqEditState.standaloneClip) {
      const sc = seqEditState.standaloneClip;
      const vid = getActiveNleVid();
      const next = Math.max(0, Math.min(sc.srcDur, (vid.currentTime || 0) + deltaSec));
      vid.currentTime = next;
      updateNleTimecodeUI(sc, next);
      return;
    }
    if (!seqEditState.timeline.length) return;
    seekNleGlobal(seqEditState.currentGlobalSec + deltaSec, { autoPlay: false, autoScroll: true });
  }
  $("btnNleStepBack").addEventListener("click", () => stepNleSeconds(-1 / 24));
  $("btnNleStepFwd").addEventListener("click", () => stepNleSeconds(1 / 24));
  $("btnNleJoinPreview").addEventListener("click", () => {
    const tl = seqEditState.timeline;
    if (!tl.length) return;
    const idx = Math.max(0, seqEditState.currentIdx);
    const clip = tl[idx];
    const boundary = clip.globalEnd;
    const startFrom = Math.max(0, boundary - 2.0);
    const stopAt = Math.min(seqEditState.totalDur, boundary + 2.0);
    seqEditState.stopAtGlobalSec = stopAt < seqEditState.totalDur - 0.05 ? stopAt : null;
    seekNleGlobal(startFrom, { autoPlay: true, autoScroll: true });
  });
  $("seqNleVolume").addEventListener("input", (e) => {
    setNleVolume(parseFloat(e.target.value));
  });
  $("seqNleZoom").addEventListener("input", (e) => {
    seqEditState.pxPerSec = parseInt(e.target.value, 10) || 55;
    renderNleTimeline();
  });
  $("btnNleZoomFit").addEventListener("click", fitNleZoomToViewport);

  // Timeline Scrubbing & Trim Handle Dragging
  const nleCanvas = $("seqNleCanvas");
  function clientXToGlobalSec(clientX) {
    const rect = nleCanvas.getBoundingClientRect();
    const x = Math.max(0, clientX - rect.left);
    return Math.max(0, Math.min(seqEditState.totalDur, x / seqEditState.pxPerSec));
  }
  nleCanvas.addEventListener("pointerdown", (e) => {
    if (e.target.closest(".nle-handle") || !seqEditState.timeline.length) return;
    e.preventDefault();
    seqEditState.scrubbing = true;
    const wasPlaying = seqEditState.playing;
    pauseNlePlayback();
    seqEditState._resumeAfterScrub = wasPlaying;
    seekNleGlobal(clientXToGlobalSec(e.clientX), { autoPlay: false });
  });
  window.addEventListener("pointermove", (e) => {
    if (seqEditState.scrubbing) {
      seekNleGlobal(clientXToGlobalSec(e.clientX), { autoPlay: false });
      return;
    }
    const td = seqEditState.trimDrag;
    if (!td) return;
    const deltaSec = (e.clientX - td.startX) / seqEditState.pxPerSec;
    const tip = $("seqNleOverlayTrimTip");
    if (td.side === "left") {
      const newStart = Math.max(0, Math.min(td.origEnd - 0.1, td.origStart + deltaSec));
      applyTrimValueToSource(td.item, newStart, td.origEnd);
      if (tip) tip.textContent = `開始: ${newStart.toFixed(2)}s`;
      loadVideoAtTime(getActiveNleVid(), td.item.videoUrl, newStart, td.item.fitMode, false);
      renderNleTimeline();
      updateNleTimecodeUI({ ...td.item, trimStart: newStart, trimEnd: td.origEnd }, newStart);
    } else {
      const newEnd = Math.max(td.origStart + 0.1, Math.min(td.item.srcDur, td.origEnd + deltaSec));
      applyTrimValueToSource(td.item, td.origStart, newEnd);
      if (tip) tip.textContent = `終了: ${newEnd.toFixed(2)}s`;
      loadVideoAtTime(getActiveNleVid(), td.item.videoUrl, newEnd, td.item.fitMode, false);
      renderNleTimeline();
      updateNleTimecodeUI({ ...td.item, trimStart: td.origStart, trimEnd: newEnd }, newEnd);
    }
  });
  window.addEventListener("pointerup", () => {
    if (seqEditState.scrubbing) {
      seqEditState.scrubbing = false;
      if (seqEditState._resumeAfterScrub) {
        seqEditState._resumeAfterScrub = false;
        seekNleGlobal(seqEditState.currentGlobalSec, { autoPlay: true, autoScroll: true });
      }
    }
    if (seqEditState.trimDrag) {
      const td = seqEditState.trimDrag;
      if (td.handleEl) td.handleEl.classList.remove("is-dragging");
      seqEditState.trimDrag = null;
      const tip = $("seqNleOverlayTrimTip");
      if (tip) tip.classList.add("hidden");
      renderSeqEditLists();
      const updatedItem = seqEditState.timeline.find((x) => x.key === td.item.key);
      if (updatedItem) {
        seekNleGlobal(td.side === "left" ? updatedItem.globalStart : Math.max(updatedItem.globalStart, updatedItem.globalEnd - 0.05), { autoPlay: false });
      }
    }
  });

  // Keyboard Shortcuts while Cut Edit Modal is active
  window.addEventListener("keydown", (e) => {
    if ($("seqEditModal").classList.contains("hidden")) return;
    if (!$("projectDetailsModal").classList.contains("hidden")) return;
    const tag = (e.target && e.target.tagName || "").toLowerCase();
    if (tag === "input" || tag === "textarea" || tag === "select") return;
    if (e.code === "Space") {
      e.preventDefault();
      toggleNlePlayPause();
    } else if (e.key === "ArrowLeft") {
      e.preventDefault();
      stepNleSeconds(e.shiftKey ? -0.5 : -1 / 24);
    } else if (e.key === "ArrowRight") {
      e.preventDefault();
      stepNleSeconds(e.shiftKey ? 0.5 : 1 / 24);
    } else if (e.key === "i" || e.key === "I") {
      e.preventDefault();
      $("btnSeqMarkStart").click();
    } else if (e.key === "o" || e.key === "O") {
      e.preventDefault();
      $("btnSeqMarkEnd").click();
    } else if (e.key === "Home") {
      e.preventDefault();
      $("btnNleToStart").click();
    }
  });

  function mutateActiveSeqTrim(fn) {
    const t = seqEditState.activeTarget;
    if (!t) return;
    if (t.type === "cut") {
      const ce = seqEditState.cutEdits[t.cut_id] || {
        cut_id: t.cut_id,
        trim_start_sec: null,
        trim_end_sec: null,
        fit_mode: "pad",
      };
      fn(ce);
      if (ce.trim_start_sec == null && ce.trim_end_sec == null && (ce.fit_mode || "pad") === "pad") {
        delete seqEditState.cutEdits[t.cut_id];
      } else {
        seqEditState.cutEdits[t.cut_id] = ce;
      }
    } else {
      const ins = seqEditState.inserts.find((x) => x.id === t.id);
      if (!ins) return;
      fn(ins);
    }
    renderSeqEditLists();
  }

  $("btnSeqMarkStart").addEventListener("click", () => {
    const sec = Math.round((getActiveNleVid().currentTime || 0) * 100) / 100;
    mutateActiveSeqTrim((obj) => {
      obj.trim_start_sec = sec;
    });
    const cur = seqEditState.timeline[seqEditState.currentIdx];
    if (cur) seekNleGlobal(cur.globalStart, { autoPlay: false });
  });
  $("btnSeqMarkEnd").addEventListener("click", () => {
    const sec = Math.round((getActiveNleVid().currentTime || 0) * 100) / 100;
    mutateActiveSeqTrim((obj) => {
      obj.trim_end_sec = sec;
    });
    const cur = seqEditState.timeline[seqEditState.currentIdx];
    if (cur) seekNleGlobal(Math.max(cur.globalStart, cur.globalEnd - 0.05), { autoPlay: false });
  });
  $("btnSeqClearTrim").addEventListener("click", () => {
    mutateActiveSeqTrim((obj) => {
      obj.trim_start_sec = null;
      obj.trim_end_sec = null;
    });
  });

  $("seqInsertFileInput").addEventListener("change", async (e) => {
    const files = e.target.files;
    if (files && files.length) {
      await uploadExternalSeqVideos(files);
      e.target.value = "";
    }
  });
  const seqDrop = $("seqInsertDropZone");
  seqDrop.addEventListener("dragover", (e) => {
    e.preventDefault();
    seqDrop.classList.add("drag-over");
  });
  seqDrop.addEventListener("dragleave", (e) => {
    if (!seqDrop.contains(e.relatedTarget)) seqDrop.classList.remove("drag-over");
  });
  seqDrop.addEventListener("drop", async (e) => {
    e.preventDefault();
    seqDrop.classList.remove("drag-over");
    if (e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files.length) {
      await uploadExternalSeqVideos(e.dataTransfer.files);
    }
  });

  $("btnSaveSeqEdit").addEventListener("click", async () => {
    try {
      await saveSeqEditConfig();
      closeSeqEditModal();
    } catch (e) {
      showToast(`保存失敗: ${e.message}`, 5000);
    }
  });

  async function runSequenceRender() {
    if (!state.project) return;
    const targetProjectId = state.project.id;
    const start_cut = parseInt($("renderStartCut").value, 10) || 0;
    const end_cut = parseInt($("renderEndCut").value, 10) || 0;
    const name = $("renderName").value.trim();
    const stEl = $("renderStatus");
    stEl.textContent = "FFmpeg で連続レンダリング中...";
    $("btnRenderSeq").disabled = true;
    try {
      const res = await api(`/api/projects/${targetProjectId}/render-sequence`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ start_cut, end_cut, name }),
      });
      // A04: Only reload the view if the user is still viewing targetProjectId
      if (state.project && state.project.id === targetProjectId) {
        await loadProject(targetProjectId, { preserveForm: true });
        stEl.textContent = `完了: ${res.render.name} (${res.render.duration_sec}秒)`;
      }
      showToast("連続レンダリングが完了しました！");
    } catch (e) {
      if (state.project && state.project.id === targetProjectId) {
        stEl.textContent = `エラー: ${e.message}`;
      }
      showToast(`レンダリング失敗: ${e.message}`, 5000);
    } finally {
      $("btnRenderSeq").disabled = false;
    }
  }

  $("btnSaveAndRenderSeq").addEventListener("click", async () => {
    try {
      await saveSeqEditConfig();
      closeSeqEditModal();
      await runSequenceRender();
    } catch (e) {
      showToast(`保存失敗: ${e.message}`, 5000);
    }
  });

  // Sequence rendering
  $("btnRenderSeq").addEventListener("click", runSequenceRender);
}

async function init() {
  if (window.H3I18N) {
    window.H3I18N.applyDomI18n();
  }
  syncLangMenuUI();
  bindEvents();
  updateDurationDisplay();
  try {
    state.system = await api("/api/system");
    populateSystemUI();
    await loadProjects();
  } catch (e) {
    showToast(`Init error: ${e.message}`, 6000);
  }
}

init();
