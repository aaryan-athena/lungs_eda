// LungLens page logic: analyzer (upload -> /api/predict -> ranked findings +
// Grad-CAM overlay) and the landing sections filled from /api/model.
(function () {
  "use strict";

  const MAX_BYTES = 25 * 1024 * 1024;
  const $ = (id) => document.getElementById(id);

  // Plain-language descriptions and NIH label counts (original release).
  // Keys match the model's label names.
  const META = {
    Atelectasis: { c: 11559, d: "Part of the lung has collapsed or has not fully expanded." },
    Cardiomegaly: { c: 2776, d: "The heart shadow looks larger than expected." },
    Effusion: { c: 13317, d: "Fluid collects in the space around the lung." },
    Infiltration: { c: 19894, d: "Denser patches in lung tissue, often from inflammation or infection." },
    Mass: { c: 5782, d: "A lung lesion larger than 3 cm." },
    Nodule: { c: 6331, d: "A small round spot in the lung, 3 cm or less." },
    Pneumonia: { c: 1431, d: "Lung infection that fills air spaces and shows up as a cloudy area." },
    Pneumothorax: { c: 5302, d: "Air between the lung and chest wall, which can collapse the lung." },
    Consolidation: { c: 4667, d: "Air spaces fill with fluid or cells, so the lung looks solid." },
    Edema: { c: 2303, d: "Excess fluid in lung tissue." },
    Emphysema: { c: 2516, d: "Damaged, over-inflated air sacs." },
    Fibrosis: { c: 1686, d: "Scarring that stiffens lung tissue." },
    Pleural_Thickening: { c: 3385, d: "Thickened lining around the lungs." },
    Hernia: { c: 227, d: "Abdominal contents push up through the diaphragm." },
  };
  const DEFAULT_LABELS = Object.keys(META);

  const pretty = (l) => { const s = l.replace(/_/g, " "); return s.charAt(0).toUpperCase() + s.slice(1).toLowerCase(); };
  const fmt = (v, d = 2) => (v == null ? "–" : Number(v).toFixed(d));

  let info = null;          // /api/model
  let labels = DEFAULT_LABELS;

  /* =====================================================================
     Analyzer
     ===================================================================== */
  const base = $("base"), heat = $("heat"), rows = $("rows");
  const bctx = base.getContext("2d"), hctx = heat.getContext("2d");
  const S = base.width;
  const state = { result: null, sel: null, on: true, op: 0.7, name: "", busy: false };
  const camCache = {};

  // Attention ramp: transparent below ~8%, then blue -> teal -> yellow -> red.
  function cmap(t) {
    if (t < 0.08) return [0, 0, 0, 0];
    const a = Math.min(1, t * 1.25);
    if (t < 0.4) { const u = (t - 0.08) / 0.32; return [40 + u * 20, 90 + u * 140, 255 - u * 50, a * 0.55]; }
    if (t < 0.72) { const v = (t - 0.4) / 0.32; return [60 + v * 195, 230 - v * 20, 205 - v * 160, a * 0.78]; }
    const k = (t - 0.72) / 0.28; return [255, 210 - k * 150, 45 - k * 10, a * 0.9];
  }
  const LUT = new Uint8ClampedArray(256 * 4);
  for (let i = 0; i < 256; i++) {
    const c = cmap(i / 255);
    LUT.set([c[0], c[1], c[2], c[3] * 255], i * 4);
  }

  function camCanvas(label) {
    if (camCache[label]) return camCache[label];
    const n = state.result.cam_size, raw = atob(state.result.cams[label]);
    const img = new ImageData(n, n);
    for (let i = 0; i < n * n; i++) img.data.set(LUT.subarray(raw.charCodeAt(i) * 4, raw.charCodeAt(i) * 4 + 4), i * 4);
    const off = document.createElement("canvas");
    off.width = off.height = n;
    off.getContext("2d").putImageData(img, 0, 0);
    return (camCache[label] = off);
  }

  function drawHeat() {
    hctx.clearRect(0, 0, S, S);
    if (!state.result || !state.sel) return;
    hctx.imageSmoothingEnabled = true;
    hctx.imageSmoothingQuality = "high";
    hctx.drawImage(camCanvas(state.sel), 0, 0, S, S);
  }

  // Rank by score relative to its own threshold: raw scores are not
  // comparable across findings because class weighting shifts each one.
  function ranked(preds) {
    return [...preds].sort((a, b) => (b.flagged - a.flagged) || (b.score / b.threshold - a.score / a.threshold));
  }

  function renderRows() {
    const r = state.result;
    const order = r ? ranked(r.predictions)
      : labels.map((l) => ({ label: l, score: 0, threshold: info ? info.thresholds[l] : 0.5, flagged: false }));
    const flagged = order.filter((p) => p.flagged).map((p) => pretty(p.label));

    rows.replaceChildren(...order.map((p) => {
      const li = document.createElement("li"), b = document.createElement("button");
      b.type = "button";
      b.className = "row" + (p.flagged ? " flag" : "");
      b.dataset.n = p.label;
      b.disabled = !r;
      b.setAttribute("aria-pressed", String(p.label === state.sel));
      if (r) b.setAttribute("aria-label", `${pretty(p.label)}: score ${fmt(p.score)}, threshold ${fmt(p.threshold)}${p.flagged ? ", above threshold" : ""}`);
      b.innerHTML = '<span class="nm"></span><span class="pc"></span><span class="bar"><i style="--v:0"></i><u></u></span>';
      const nm = b.querySelector(".nm");
      nm.textContent = pretty(p.label);
      if (r) {
        const pill = document.createElement("span");
        pill.className = "pill " + (p.flagged ? "flag" : "low");
        pill.textContent = p.flagged ? "Flagged" : "Below threshold";
        nm.append(" ", pill);
      }
      b.querySelector(".pc").textContent = r ? fmt(p.score) : "—";
      const u = b.querySelector("u");
      u.style.setProperty("--t", p.threshold * 100 + "%");
      u.title = `Threshold ${fmt(p.threshold)}`;
      li.appendChild(b);
      return li;
    }));
    requestAnimationFrame(() => requestAnimationFrame(() => {
      order.forEach((p, i) => rows.children[i].querySelector("i").style.setProperty("--v", r ? p.score : 0));
    }));

    $("sum").textContent = !r ? "Waiting for an X-ray"
      : flagged.length ? (flagged.length === 1 ? "1 finding above its threshold" : `${flagged.length} findings above their thresholds`)
      : "No finding above its threshold";
    $("sumSub").textContent = !r ? `Upload an image to score all ${labels.length} findings.`
      : flagged.length ? `${flagged.join(", ")}. Select a finding to view its heatmap.`
      : "Select any finding to view its heatmap.";

    const meta = $("meta");
    meta.replaceChildren();
    if (r) {
      for (const t of [`${(r.elapsed_ms / 1000).toFixed(2)} s inference`,
        `Input ${r.input.width}×${r.input.height}`,
        `Model view ${r.input.model_size}×${r.input.model_size}`]) {
        const s = document.createElement("span");
        s.textContent = t;
        meta.append(s);
      }
    }
  }

  function caption() {
    const c = $("cap");
    c.hidden = !state.result || !state.on;
    if (state.result) c.textContent = `${state.name} · ${pretty(state.sel)} · Grad-CAM`;
  }
  function applyOverlay() { heat.style.opacity = state.on ? state.op : 0; caption(); }

  function select(label) {
    if (!state.result) return;
    state.sel = label;
    drawHeat();
    rows.querySelectorAll(".row").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.n === label)));
    caption();
  }

  rows.addEventListener("click", (e) => { const b = e.target.closest(".row"); if (b) select(b.dataset.n); });
  $("heatOn").addEventListener("change", (e) => { state.on = e.target.checked; applyOverlay(); });
  $("op").addEventListener("input", (e) => { state.op = e.target.value / 100; $("opv").textContent = e.target.value + "%"; applyOverlay(); });

  function drawToBase(img, crop) {
    bctx.fillStyle = "#05070a";
    bctx.fillRect(0, 0, S, S);
    const w = img.naturalWidth || img.width, h = img.naturalHeight || img.height;
    if (crop) { const s = Math.min(w, h); bctx.drawImage(img, (w - s) / 2, (h - s) / 2, s, s, 0, 0, S, S); }
    else bctx.drawImage(img, 0, 0, S, S);
  }

  function loadImage(src) {
    return new Promise((res, rej) => { const i = new Image(); i.onload = () => res(i); i.onerror = rej; i.src = src; });
  }

  function reset() {
    state.result = null;
    state.sel = null;
    for (const k of Object.keys(camCache)) delete camCache[k];
    hctx.clearRect(0, 0, S, S);
    bctx.clearRect(0, 0, S, S);
    $("download").disabled = true;
    $("dropMsg").classList.remove("has");
    renderRows();
    caption();
  }

  async function analyze(file) {
    const err = $("err");
    if (state.busy || !file) return;
    err.textContent = "";
    if (file.type && !file.type.startsWith("image/")) { err.textContent = "That file is not an image. Choose a chest X-ray in PNG, JPEG, BMP, TIFF or WebP."; return; }
    if (file.size > MAX_BYTES) { err.textContent = "That image is larger than 25 MB."; return; }

    state.busy = true;
    reset();
    state.name = file.name && file.name.length > 24 ? file.name.slice(0, 21) + "…" : (file.name || "Pasted image");
    $("dropMsg").classList.add("has");
    $("busy").hidden = false;

    // Show a local preview while the model runs (browsers cannot decode TIFF; that's fine).
    const url = URL.createObjectURL(file);
    loadImage(url).then((img) => { if (state.busy) drawToBase(img, true); }).catch(() => {});

    try {
      const body = new FormData();
      body.append("file", file);
      const res = await fetch("/api/predict", { method: "POST", body });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(data.detail || `The analysis service returned an error (HTTP ${res.status}).`);
      drawToBase(await loadImage(data.image), false);
      state.result = data;
      state.sel = ranked(data.predictions)[0].label;
      renderRows();
      drawHeat();
      applyOverlay();
      $("download").disabled = false;
    } catch (e) {
      reset();
      err.textContent = e instanceof TypeError ? "The analysis service did not respond. Try again in a moment." : e.message;
    } finally {
      URL.revokeObjectURL(url);
      $("busy").hidden = true;
      state.busy = false;
    }
  }

  const fileInput = $("file");
  fileInput.addEventListener("change", (e) => { analyze(e.target.files[0]); e.target.value = ""; });
  const st = $("stage");
  ["dragenter", "dragover"].forEach((t) => st.addEventListener(t, (e) => { e.preventDefault(); st.classList.add("over"); }));
  ["dragleave", "drop"].forEach((t) => st.addEventListener(t, (e) => { e.preventDefault(); st.classList.remove("over"); }));
  st.addEventListener("drop", (e) => { e.stopPropagation(); analyze(e.dataTransfer.files[0]); });
  // Dropping a file anywhere else on the page should not navigate away from it.
  window.addEventListener("dragover", (e) => e.preventDefault());
  window.addEventListener("drop", (e) => e.preventDefault());
  window.addEventListener("paste", (e) => {
    const item = [...((e.clipboardData && e.clipboardData.items) || [])].find((i) => i.type.startsWith("image/"));
    if (item) { analyze(item.getAsFile()); $("analyze").scrollIntoView(); }
  });

  $("download").addEventListener("click", () => {
    if (!state.result) return;
    const out = document.createElement("canvas");
    out.width = out.height = S;
    const ctx = out.getContext("2d");
    ctx.drawImage(base, 0, 0);
    if (state.on) { ctx.globalAlpha = state.op; ctx.drawImage(heat, 0, 0); }
    const a = document.createElement("a");
    a.download = `lunglens-gradcam-${state.sel.toLowerCase()}.png`;
    a.href = out.toDataURL("image/png");
    a.click();
  });

  /* =====================================================================
     Landing sections
     ===================================================================== */
  function renderGrid() {
    const mx = Math.max(...labels.map((l) => (META[l] ? META[l].c : 0)));
    $("grid").replaceChildren(...labels.map((l) => {
      const m = META[l] || { c: 0, d: (info && info.descriptions && info.descriptions[l]) || "" };
      const pc = info && info.per_class && info.per_class[l];
      const card = document.createElement("div");
      card.className = "fcard";
      card.innerHTML = '<h3></h3><p></p><div class="ct"><small><span>Images with this label</span><span></span></small><div class="tr"><i></i></div></div>';
      const h = card.querySelector("h3");
      h.textContent = pretty(l);
      if (pc && pc.auroc != null) {
        const s = document.createElement("small");
        s.textContent = `AUROC ${fmt(pc.auroc)}`;
        h.append(s);
      }
      card.querySelector("p").textContent = m.d;
      card.querySelector(".ct small span:last-child").textContent = m.c.toLocaleString("en-US");
      card.querySelector(".tr i").style.setProperty("--w", (mx ? (m.c / mx) * 100 : 0).toFixed(1) + "%");
      return card;
    }));
  }

  function renderChart() {
    const per = (info && info.per_class) || {};
    const Wd = 560, rowH = 22, top = 30, left = 132, right = 52, min = 0.5, max = 1;
    const H = top + rowH * labels.length + 34;
    const x = (v) => left + (Math.max(min, Math.min(max, v)) - min) / (max - min) * (Wd - left - right);
    const order = labels.slice().sort((a, b) => ((per[b] && per[b].auroc) || 0) - ((per[a] && per[a].auroc) || 0));
    let s = "";
    const bx = x(0.8), bw = x(0.84) - x(0.8);
    s += `<rect class="band" x="${bx}" y="${top - 10}" width="${bw}" height="${rowH * labels.length + 10}" rx="4"/>`;
    [0.5, 0.6, 0.7, 0.8, 0.9, 1].forEach((t) => {
      s += `<line class="ax" x1="${x(t)}" x2="${x(t)}" y1="${top - 10}" y2="${top + rowH * labels.length}"/><text x="${x(t)}" y="${top + rowH * labels.length + 18}" text-anchor="middle">${t.toFixed(1)}</text>`;
    });
    s += `<text class="bandl" x="${bx + bw / 2}" y="${top - 16}" text-anchor="middle">Published baselines</text>`;
    order.forEach((l, i) => {
      const y = top + i * rowH + rowH / 2, v = per[l] && per[l].auroc;
      s += `<text x="${left - 10}" y="${y + 4}" text-anchor="end">${pretty(l)}</text>`;
      if (v != null) {
        const tip = `${pretty(l)}: AUROC ${fmt(v, 3)}, AUPRC ${fmt(per[l].auprc, 3)}`;
        s += `<g><title>${tip}</title><line x1="${x(min)}" x2="${x(v)}" y1="${y}" y2="${y}" style="stroke:var(--accent);stroke-width:2"/><circle cx="${x(v)}" cy="${y}" r="5" style="fill:var(--warm)"/></g>`;
        s += `<text class="v" x="${Wd - 4}" y="${y + 4}" text-anchor="end">${fmt(v)}</text>`;
      } else {
        s += `<line class="ax" x1="${x(min)}" x2="${x(max)}" y1="${y}" y2="${y}" stroke-dasharray="2 5"/>`;
      }
    });
    const svg = $("chart");
    svg.setAttribute("viewBox", `0 0 ${Wd} ${H}`);
    svg.innerHTML = s;
  }

  function renderModel() {
    const pend = $("pend");
    if (!info) { pend.textContent = "Could not load evaluation results"; return; }
    const split = info.metrics_split;
    pend.textContent = split === "test" ? "Official NIH test split"
      : split === "val" ? "Validation split · test results pending"
      : "Evaluation results pending";
    pend.classList.toggle("ok", split === "test");
    $("meanAuroc").textContent = fmt(info.auroc_mean, 3);
    $("meanAuprc").textContent = fmt(info.auprc_mean, 3);
    const archs = { densenet121: "DenseNet-121", resnet50: "ResNet-50", convnext_tiny: "ConvNeXt-Tiny", efficientnet_b0: "EfficientNet-B0" };
    $("specArch").textContent = archs[info.arch] || info.arch;
    if (info.epoch != null) $("specEpoch").textContent = `Epoch ${info.epoch + 1}, best validation mean AUROC`;
    document.querySelectorAll(".js-size").forEach((n) => { n.textContent = info.image_size; });
  }

  renderRows();
  renderGrid();
  renderChart();

  fetch("/api/model")
    .then((r) => { if (!r.ok) throw new Error(`HTTP ${r.status}`); return r.json(); })
    .then((j) => {
      info = j;
      if (Array.isArray(j.labels) && j.labels.length) labels = j.labels;
      if (!state.result) renderRows();
      renderGrid();
      renderChart();
      renderModel();
    })
    .catch(() => renderModel());
})();
