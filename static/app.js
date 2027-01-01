(() => {
  // Header GPU indicator
  const headerGpuPill = document.getElementById("headerGpuPill");

  // Step 1: Analyze
  const analyzeForm = document.getElementById("analyzeForm");
  const photoInput = document.getElementById("photoInput");
  const dropzone = document.getElementById("dropzone");
  const dropzoneText = document.getElementById("dropzoneText");
  const photoPreview = document.getElementById("photoPreview");
  const analyzeBtn = document.getElementById("analyzeBtn");
  const analyzeStatus = document.getElementById("analyzeStatus");
  const analyzeError = document.getElementById("analyzeError");

  // Step 2: Review & Generate
  const reviewSection = document.getElementById("reviewSection");
  const reviewSummary = document.getElementById("reviewSummary");
  const reviewWarning = document.getElementById("reviewWarning");
  const cropGrid = document.getElementById("cropGrid");
  const selectUniqueBtn = document.getElementById("selectUniqueBtn");
  const clearAllBtn = document.getElementById("clearAllBtn");
  const fontNameInput = document.getElementById("fontNameInput");
  const modeRadios = document.querySelectorAll('input[name="gen_mode"]');
  const aiOptionsBox = document.getElementById("aiOptionsBox");
  const localGpuBadge = document.getElementById("localGpuBadge");
  const styleAdaptCheck = document.getElementById("styleAdaptCheck");
  const unifyAiCheck = document.getElementById("unifyAiCheck");
  const generateBtn = document.getElementById("generateBtn");
  const genStatus = document.getElementById("genStatus");
  const genStatusText = document.getElementById("genStatusText");
  const genError = document.getElementById("genError");

  // Step 3: Preview & Download
  const resultSection = document.getElementById("resultSection");
  const resultSummary = document.getElementById("resultSummary");
  const warningBox = document.getElementById("warningBox");
  const fontPreviewInput = document.getElementById("fontPreviewInput");
  const fontSizeSlider = document.getElementById("fontSizeSlider");
  const fontSizeValue = document.getElementById("fontSizeValue");
  const presetBtns = document.querySelectorAll(".preset-btn");
  const includedChips = document.getElementById("includedChips");
  const downloadTtfBtn = document.getElementById("downloadTtfBtn");

  let dynamicStyleEl = null;
  let currentSessionId = null;
  let currentItems = [];

  function getSelectedMode() {
    const el = document.querySelector('input[name="gen_mode"]:checked');
    return el ? el.value : "passthrough";
  }

  function setSelectedMode(value) {
    modeRadios.forEach((r) => {
      r.checked = r.value === value;
    });
    syncAiOptionsBox();
  }

  function isAiMode(val) {
    return val === "ai_2350" || val === "ai_11317";
  }

  function syncAiOptionsBox() {
    aiOptionsBox.classList.toggle("is-inactive", !isAiMode(getSelectedMode()));
  }

  function setBadgeContent(el, icon, boldText, suffixText, codeText) {
    el.textContent = "";
    el.appendChild(document.createTextNode(`${icon} `));
    const strong = document.createElement("strong");
    strong.textContent = boldText;
    el.appendChild(strong);
    if (suffixText) {
      el.appendChild(document.createTextNode(suffixText));
    }
    if (codeText) {
      const code = document.createElement("code");
      code.className = "install-cmd";
      code.textContent = codeText;
      el.appendChild(code);
    }
  }

  function renderGpuStatus(localAi) {
    localGpuBadge.classList.remove("ai-badge-info", "ai-badge-warn");
    headerGpuPill.classList.remove("is-ready", "is-warn");

    if (localAi && localAi.available && localAi.has_cuda) {
      headerGpuPill.textContent = `GPU 준비 완료 · ${localAi.device}`;
      headerGpuPill.classList.add("is-ready");
      setBadgeContent(
        localGpuBadge,
        "✅",
        "내 PC GPU 준비 완료:",
        ` ${localAi.device} (VRAM ~1.2GB 사용)`,
        null
      );
      setSelectedMode("ai_2350");
    } else if (localAi && localAi.available && localAi.cpu_only_torch) {
      headerGpuPill.textContent = "CPU PyTorch 감지 (CUDA 재설치 필요)";
      headerGpuPill.classList.add("is-warn");
      localGpuBadge.classList.add("ai-badge-warn");
      const fixCmd =
        localAi.fix_hint ||
        ".\\.venv\\Scripts\\python.exe scripts/install_gpu.py";
      setBadgeContent(
        localGpuBadge,
        "⚠️",
        `CPU 전용 PyTorch(${localAi.torch_version || ""})가 설치되어 있습니다.`,
        "",
        fixCmd
      );
    } else if (localAi && localAi.available) {
      headerGpuPill.textContent = "CPU 모드 (CUDA 미감지)";
      headerGpuPill.classList.add("is-warn");
      localGpuBadge.classList.add("ai-badge-warn");
      setBadgeContent(
        localGpuBadge,
        "⚠️",
        localAi.device || "NVIDIA CUDA GPU가 감지되지 않았습니다.",
        "",
        null
      );
    } else {
      headerGpuPill.textContent = "GPU 패키지 미설치";
      localGpuBadge.classList.add("ai-badge-info");
      const cmd = (localAi && localAi.install_hint) || ".\\.venv\\Scripts\\python.exe scripts/install_gpu.py";
      setBadgeContent(
        localGpuBadge,
        "ℹ️",
        "내 PC GPU AI 생성을 위해 최초 1회 설치가 필요합니다:",
        "",
        cmd
      );
    }
  }

  async function initApp() {
    syncAiOptionsBox();
    try {
      const res = await fetch("/api/config");
      if (res.ok) {
        const cfg = await res.json();
        renderGpuStatus(cfg.local_ai || null);
      }
    } catch {
      headerGpuPill.textContent = "서버 연결 확인 필요";
    }
  }

  modeRadios.forEach((r) => r.addEventListener("change", syncAiOptionsBox));

  // Photo Dropzone
  const showPreview = (file) => {
    if (!file) return;
    photoPreview.src = URL.createObjectURL(file);
    photoPreview.classList.remove("hidden");
    dropzoneText.textContent = `선택된 파일: ${file.name}`;
  };
  photoInput.addEventListener("change", () => {
    if (photoInput.files && photoInput.files[0]) showPreview(photoInput.files[0]);
  });
  ["dragenter", "dragover"].forEach((evt) => {
    dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      dropzone.classList.add("dragover");
    });
  });
  ["dragleave", "drop"].forEach((evt) => {
    dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      dropzone.classList.remove("dragover");
    });
  });
  dropzone.addEventListener("drop", (e) => {
    const files = e.dataTransfer?.files;
    if (files && files[0]) {
      photoInput.files = files;
      showPreview(files[0]);
    }
  });

  // Step 2: Crop Review Grid
  function getApprovedSelections() {
    const selections = [];
    const seen = new Set();
    cropGrid.querySelectorAll(".crop-card").forEach((card) => {
      const chk = card.querySelector(".crop-check");
      const inp = card.querySelector(".crop-char-input");
      const ch = (inp.value || "").trim();
      if (chk.checked && ch.length === 1 && !seen.has(ch)) {
        seen.add(ch);
        selections.push({ crop_id: card.dataset.cropId, char: ch });
      }
    });
    return selections;
  }

  function updateSummary() {
    const selected = getApprovedSelections();
    reviewSummary.innerHTML =
      `추출 <strong>${currentItems.length}개</strong> · 채택됨 <strong class="accent-num">${selected.length}자</strong> ` +
      `<span class="opt-label">(권장 20~60자)</span>`;
    generateBtn.textContent = `채택한 ${selected.length}자로 내 폰트 만들기 (.ttf)`;
    generateBtn.disabled = selected.length === 0;
  }

  function renderCropGrid(items) {
    cropGrid.innerHTML = "";
    items.forEach((item) => {
      const card = document.createElement("div");
      card.className = "crop-card";
      card.dataset.cropId = item.crop_id;
      if (item.low_confidence) card.classList.add("is-low-conf");
      if (!item.selected) card.classList.add("is-unchecked");

      const img = document.createElement("img");
      img.src = item.preview_url;
      img.alt = item.char || "?";

      const controls = document.createElement("div");
      controls.className = "crop-card-controls";

      const chk = document.createElement("input");
      chk.type = "checkbox";
      chk.className = "crop-check";
      chk.checked = Boolean(item.selected);
      chk.addEventListener("change", () => {
        card.classList.toggle("is-unchecked", !chk.checked);
        updateSummary();
      });

      const inp = document.createElement("input");
      inp.type = "text";
      inp.className = "crop-char-input";
      inp.maxLength = 1;
      inp.value = item.char || "";
      inp.addEventListener("input", () => {
        if (inp.value.trim().length === 1 && !chk.checked) {
          chk.checked = true;
          card.classList.remove("is-unchecked");
        }
        updateSummary();
      });

      controls.appendChild(chk);
      controls.appendChild(inp);

      const meta = document.createElement("div");
      meta.className = "crop-meta";
      const pct = Math.round((item.confidence || 0) * 100);
      meta.textContent = item.duplicate ? `중복 · ${pct}%` : `신뢰도 ${pct}%`;

      card.appendChild(img);
      card.appendChild(controls);
      card.appendChild(meta);
      cropGrid.appendChild(card);
    });
    updateSummary();
  }

  selectUniqueBtn.addEventListener("click", () => {
    const seen = new Set();
    cropGrid.querySelectorAll(".crop-card").forEach((card) => {
      const chk = card.querySelector(".crop-check");
      const ch = (card.querySelector(".crop-char-input").value || "").trim();
      const shouldSelect = ch.length === 1 && !seen.has(ch);
      if (shouldSelect) seen.add(ch);
      chk.checked = shouldSelect;
      card.classList.toggle("is-unchecked", !shouldSelect);
    });
    updateSummary();
  });

  clearAllBtn.addEventListener("click", () => {
    cropGrid.querySelectorAll(".crop-card").forEach((card) => {
      card.querySelector(".crop-check").checked = false;
      card.classList.add("is-unchecked");
    });
    updateSummary();
  });

  // Step 1 Submit: OCR Analyze
  analyzeForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    analyzeError.classList.add("hidden");
    reviewWarning.classList.add("hidden");

    if (!photoInput.files || !photoInput.files[0]) {
      analyzeError.textContent = "먼저 손글씨 사진을 선택해 주세요.";
      analyzeError.classList.remove("hidden");
      return;
    }

    const formData = new FormData(analyzeForm);
    analyzeBtn.disabled = true;
    analyzeStatus.classList.remove("hidden");

    try {
      const res = await fetch("/api/freehand/analyze", { method: "POST", body: formData });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.message || data.detail || "손글씨 분석 중 오류가 발생했습니다.");
      }
      currentSessionId = data.session_id;
      currentItems = data.items || [];
      renderCropGrid(currentItems);

      if (data.warnings && data.warnings.length > 0) {
        reviewWarning.textContent = data.warnings.join(" / ");
        reviewWarning.classList.remove("hidden");
      }

      reviewSection.classList.remove("hidden");
      reviewSection.scrollIntoView({ behavior: "smooth", block: "start" });
    } catch (err) {
      analyzeError.textContent = err.message || "분석 요청에 실패했습니다.";
      analyzeError.classList.remove("hidden");
    } finally {
      analyzeBtn.disabled = false;
      analyzeStatus.classList.add("hidden");
    }
  });

  // Step 3: Live Font Preview
  function setPreviewFontSize(px) {
    const pt = Math.round(px * 0.75 * 10) / 10;
    fontSizeSlider.value = String(px);
    fontSizeValue.textContent = `${pt}pt (${px}px)`;
    fontPreviewInput.style.fontSize = `${px}px`;
    presetBtns.forEach((btn) => {
      btn.classList.toggle("active", Number(btn.dataset.size) === Number(px));
    });
  }

  fontSizeSlider.addEventListener("input", () => setPreviewFontSize(Number(fontSizeSlider.value)));
  presetBtns.forEach((btn) => btn.addEventListener("click", () => setPreviewFontSize(Number(btn.dataset.size))));

  async function applyWebFont(fontFamilyName, ttfUrl) {
    const cacheBustedUrl = `${ttfUrl}?t=${Date.now()}`;
    if (window.FontFace) {
      const face = new FontFace(fontFamilyName, `url("${cacheBustedUrl}") format("truetype")`);
      const loaded = await face.load();
      document.fonts.add(loaded);
    } else {
      if (dynamicStyleEl) dynamicStyleEl.remove();
      dynamicStyleEl = document.createElement("style");
      dynamicStyleEl.textContent = `@font-face { font-family: "${fontFamilyName}"; src: url("${cacheBustedUrl}") format("truetype"); }`;
      document.head.appendChild(dynamicStyleEl);
    }
    fontPreviewInput.style.fontFamily = `"${fontFamilyName}", sans-serif`;
  }

  function buildSampleSentence(chars, totalCount) {
    if (totalCount >= 10000) {
      return "다람쥐 헌 쳇바퀴에 타고파! ㅋㅋㅋ ㅠㅠ 뷁·힣까지 모두 OK! 2027 FontMakeronPC 12345";
    }
    if (totalCount >= 2000) {
      return "다람쥐 헌 쳇바퀴에 타고파. 안녕하세요, 내 손글씨로 만든 2,350자 한글 폰트입니다!";
    }
    return chars.join(" ");
  }

  async function renderGeneratedResult(data) {
    const previewFamily = `MFM_${data.job_id}`;
    await applyWebFont(previewFamily, data.ttf_url);

    resultSummary.textContent = "";
    const nameStrong = document.createElement("strong");
    nameStrong.textContent = data.font_name;
    resultSummary.appendChild(nameStrong);
    resultSummary.appendChild(document.createTextNode(" 생성 완료 · 포함 글자 "));
    const countStrong = document.createElement("strong");
    countStrong.textContent = `${data.glyph_count.toLocaleString()}자`;
    resultSummary.appendChild(countStrong);
    if (data.adopted_sample_count) {
      resultSummary.appendChild(
        document.createTextNode(` (샘플 ${data.adopted_sample_count}자 기반)`)
      );
    }

    if (data.warnings && data.warnings.length > 0) {
      warningBox.textContent = data.warnings.join(" / ");
      warningBox.classList.remove("hidden");
    } else {
      warningBox.classList.add("hidden");
    }

    fontPreviewInput.value = buildSampleSentence(data.processed_chars, data.glyph_count);
    setPreviewFontSize(Number(fontSizeSlider.value));

    includedChips.innerHTML = "";
    data.processed_chars.forEach((ch) => {
      const chip = document.createElement("button");
      chip.type = "button";
      chip.className = "chip";
      chip.textContent = ch;
      chip.style.fontFamily = `"${previewFamily}", sans-serif`;
      chip.title = `클릭하여 '${ch}' 추가`;
      chip.addEventListener("click", () => {
        fontPreviewInput.value += ch;
        fontPreviewInput.focus();
      });
      includedChips.appendChild(chip);
    });

    downloadTtfBtn.href = data.ttf_url;
    downloadTtfBtn.download = data.ttf_filename;

    resultSection.classList.remove("hidden");
    resultSection.scrollIntoView({ behavior: "smooth", block: "start" });
  }

  // Step 2 Submit: Generate TTF
  generateBtn.addEventListener("click", async () => {
    genError.classList.add("hidden");
    if (!currentSessionId) return;

    const selections = getApprovedSelections();
    if (selections.length === 0) {
      genError.textContent = "최소 1자 이상 글자를 선택해 주세요.";
      genError.classList.remove("hidden");
      return;
    }

    const activeMode = getSelectedMode();
    generateBtn.disabled = true;
    genStatus.classList.remove("hidden");
    if (activeMode === "ai_11317") {
      genStatusText.textContent = "내 PC GPU에서 11,317자(한글 전체+자모+영문·숫자) 생성 및 TTF 변환 중... (약 1~2분)";
    } else if (activeMode === "ai_2350") {
      genStatusText.textContent = "내 PC GPU에서 2,350자 생성 및 TTF 변환 중... (약 15~30초)";
    } else {
      genStatusText.textContent = "채택한 글자들을 12pt 최적화 TTF로 변환 중...";
    }

    try {
      const res = await fetch(`/api/freehand/${currentSessionId}/generate`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          font_name: fontNameInput.value.trim() || "MyHandwriting",
          mode: activeMode,
          unify_with_ai: Boolean(unifyAiCheck && unifyAiCheck.checked),
          style_adapt: Boolean(!styleAdaptCheck || styleAdaptCheck.checked),
          selections,
        }),
      });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.message || data.detail || "폰트 생성 중 오류가 발생했습니다.");
      }
      await renderGeneratedResult(data);
    } catch (err) {
      genError.textContent = err.message || "폰트 생성 요청에 실패했습니다.";
      genError.classList.remove("hidden");
    } finally {
      generateBtn.disabled = false;
      genStatus.classList.add("hidden");
      updateSummary();
    }
  });

  initApp();
})();
