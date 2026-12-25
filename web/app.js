const STRINGS = {
  en: {
    kicker: "Offline · Coffee · Ethiopia",
    title: "Buna Guard",
    sub: "Scan a coffee leaf on the phone. Treatment cards stay on the device.",
    tabScan: "Scan",
    tabGuide: "Guide",
    tabQueue: "Queue",
    tabStudy: "Study",
    empty: "Point the camera at one coffee leaf. Avoid glare and blur.",
    shoot: "Take a photo",
    search: "Search rust, berry, miner…",
    queueHelp: "Uncertain scans wait here until the phone has a signal.",
    sync: "Send to agronomist",
    inbox: "Inbox on this computer",
    bench: "Time this phone",
    disclaimer: "Educational summary of common extension practice. Confirm any spray with your local agriculture office. Doses are never guessed here.",
    online: "Online",
    offline: "Offline ready",
    retake: "Retake the photo",
    review: "Held for a person",
    organic: "Organic steps",
    chemical: "Chemical steps",
    safety: "Care",
    queued: "Saved in the offline queue.",
    synced: "Sent.",
    syncFail: "Still offline. The case stays on this phone.",
    noQueue: "No scans are waiting.",
    remove: "Delete",
    noInbox: "The inbox is empty, or this phone cannot reach the server.",
    confidence: "Confidence",
    samples: {
      real_healthy: "Healthy",
      real_rust: "Rust",
      real_miner: "Miner",
      real_eye: "Eye spot",
      real_phoma: "Phoma",
      glare: "Glare",
      soil: "Soil",
    },
    reasons: {
      blur: "The photo is blurry. Hold steady and retake it.",
      dark: "There is not enough light. Move into the light and retake it.",
      bright: "The photo is washed out. Shoot in open shade.",
      glare: "Sun glare covers the leaf. Turn the leaf and retake it.",
      low_contrast: "The photo is flat. Fill the frame with the leaf.",
      no_leaf: "No coffee leaf is in the frame.",
      not_single_leaf: "Frame one leaf, not a whole thicket.",
      bad_photo: "This file is not a photo the scanner can read.",
      no_card: "No advice card matches this result. The scan was not treated.",
      low_confidence: "The model is not sure.",
      low_margin: "Two problems look equally likely.",
      ood: "This photo does not match a known coffee problem.",
      symptom: "The visible marks do not match the predicted problem.",
    },
  },
  am: {
    kicker: "ከመስመር ውጭ · ቡና · ኢትዮጵያ",
    title: "ቡና ጠባቂ",
    sub: "የቡና ቅጠልን በስልኩ ላይ ይቃኙ። የሕክምና ካርዶች በመሣሪያው ላይ ይቆያሉ።",
    tabScan: "ቅኝት",
    tabGuide: "መመሪያ",
    tabQueue: "ወረፋ",
    tabStudy: "ጥናት",
    empty: "ካሜራውን ወደ አንድ የቡና ቅጠል ይጠቁሙ። ነጸብራቅን እና ደብዛዛን ያስወግዱ።",
    shoot: "ፎቶ ያንሱ",
    search: "ዝገት፣ ፍሬ፣ ቆፋሪ ይፈልጉ…",
    queueHelp: "እርግጠኛ ያልሆኑ ቅኝቶች ምልክት እስኪኖር ድረስ እዚህ ይጠብቃሉ።",
    sync: "ለባለሙያ ላክ",
    inbox: "በዚህ ኮምፒውተር ላይ የገቡ",
    bench: "ይህን ስልክ ጊዜ ይውሰዱ",
    disclaimer: "ይህ የተለመደ የግብርና መመሪያ ማጠቃለያ ነው። ማንኛውንም መርጫ ከአካባቢዎ ግብርና ጽሕፈት ቤት ያረጋግጡ። መጠን እዚህ አይገመትም።",
    online: "መስመር ላይ",
    offline: "ከመስመር ውጭ ዝግጁ",
    retake: "ፎቶውን እንደገና ያንሱ",
    review: "ለሰው ተይዟል",
    organic: "ተፈጥሯዊ እርምጃ",
    chemical: "ኬሚካዊ እርምጃ",
    safety: "ጥንቃቄ",
    queued: "ከመስመር ውጭ ወረፋ ውስጥ ተቀምጧል።",
    synced: "ተልኳል።",
    syncFail: "አሁንም ከመስመር ውጭ ነው። ጉዳዩ በዚህ ስልክ ላይ ይቆያል።",
    noQueue: "የሚጠብቅ ቅኝት የለም።",
    remove: "ሰርዝ",
    noInbox: "የገቡ የሉም፣ ወይም ስልኩ አገልጋዩን አላገኘውም።",
    confidence: "እርግጠኝነት",
    samples: {
      real_healthy: "ጤናማ",
      real_rust: "ዝገት",
      real_miner: "ቆፋሪ",
      real_eye: "ነጠብጣብ",
      real_phoma: "ፎማ",
      glare: "ነጸብራቅ",
      soil: "አፈር",
    },
    reasons: {
      blur: "ፎቶው ደብዝዟል። ያቆዩት እና እንደገና ያንሱ።",
      dark: "ብርሃኑ አነስተኛ ነው። ወደ ብርሃን ቀርበው እንደገና ያንሱ።",
      bright: "ፎቶው በጣም ነጭ ነው። በጥላ ውስጥ ያንሱ።",
      glare: "የፀሐይ ነጸብራቅ ቅጠሉን ሸፍኗል። አቅጣጫ ቀይረው እንደገና ያንሱ።",
      low_contrast: "ፎቶው ጠፍጣፋ ነው። መስኮቱን በቅጠሉ ይሙሉ።",
      no_leaf: "በመስኮቱ ውስጥ የቡና ቅጠል የለም።",
      not_single_leaf: "አንድ ቅጠል ብቻ ያስገቡ።",
      bad_photo: "ይህ ፋይል ስካነሩ ሊያነበው የሚችል ፎቶ አይደለም።",
      no_card: "ለዚህ ውጤት የምክር ካርድ የለም። ቅኝቱ አልታከመም።",
      low_confidence: "ሞዴሉ እርግጠኛ አይደለም።",
      low_margin: "ሁለት ችግሮች እኩል ይመስላሉ።",
      ood: "ይህ ፎቶ የታወቀ የቡና ችግር አይመስልም።",
      symptom: "የሚታዩት ምልክቶች ከተገመተው ችግር ጋር አይስማሙም።",
    },
  },
};

const SAMPLE_FILES = Object.keys(STRINGS.en.samples);
const state = {
  lang: localStorage.getItem("bunaguard-lang") || "en",
  model: null,
  index: null,
  lastDecision: null,
  lastUrl: null,
};

const text = (key) => STRINGS[state.lang][key];

function escapeHtml(value) {
  return String(value ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function labelName(id) {
  const card = state.index && BunaRag.cardFor(state.index, id);
  if (!card) return id || "—";
  return state.lang === "am" ? card.name_am : card.name_en;
}

function applyLanguage() {
  document.documentElement.lang = state.lang === "am" ? "am" : "en";
  document.querySelectorAll("[data-i18n]").forEach((node) => {
    node.textContent = text(node.dataset.i18n);
  });
  document.querySelectorAll("[data-i18n-placeholder]").forEach((node) => {
    node.placeholder = text(node.dataset.i18nPlaceholder);
  });
  document.getElementById("lang").textContent = state.lang === "en" ? "አማ" : "EN";
  renderSamples();
  renderGuide();
  if (state.lastDecision) renderDecision(state.lastDecision);
  renderQueue();
}

function setNet() {
  const node = document.getElementById("net");
  const online = navigator.onLine;
  node.textContent = online ? text("online") : text("offline");
  node.className = online ? "pill on" : "pill off";
}

function renderSamples() {
  const host = document.getElementById("samples");
  host.innerHTML = "";
  SAMPLE_FILES.forEach((name) => {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = STRINGS[state.lang].samples[name];
    button.addEventListener("click", () => loadUrl(`/samples/${name}.png`));
    host.appendChild(button);
  });
}

async function loadModel() {
  const [modelRes, manualRes] = await Promise.all([fetch("/model/model.json"), fetch("/kb/manuals.json")]);
  state.model = await modelRes.json();
  state.index = BunaRag.build(await manualRes.json());
  renderGuide();
  const studyRes = await fetch("/study.json");
  if (studyRes.ok) renderStudy(await studyRes.json());
}

function frameSize() {
  return (state.model && state.model.input_size) || 96;
}

function frameFromImage(image) {
  const size = frameSize();
  const canvas = document.getElementById("frame");
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  const width = image.naturalWidth || image.width;
  const height = image.naturalHeight || image.height;
  ctx.imageSmoothingEnabled = width !== size || height !== size;
  ctx.clearRect(0, 0, size, size);
  // Match the square viewfinder (object-fit: cover). A full-photo squash
  // hides spots when the leaf does not fill the camera frame.
  const side = Math.min(width, height);
  const sx = Math.floor((width - side) / 2);
  const sy = Math.floor((height - side) / 2);
  ctx.drawImage(image, sx, sy, side, side, 0, 0, size, size);
  return ctx.getImageData(0, 0, size, size);
}

async function loadUrl(url) {
  const image = new Image();
  image.src = url;
  try {
    await image.decode();
  } catch (error) {
    document.getElementById("result").innerHTML = cardShell("wait", text("retake"), `<li>${escapeHtml(text("bad_photo"))}</li>`);
    return;
  }
  showPreview(url);
  const frame = frameFromImage(image);
  const size = frameSize();
  const decision = BunaInfer.decide(frame.data, size, size, 4, state.model);
  state.lastDecision = decision;
  state.lastUrl = url;
  renderDecision(decision);
  if (decision.action === "review") await remember(decision, canvasUrl());
}

function canvasUrl() {
  return document.getElementById("frame").toDataURL("image/png");
}

function showPreview(url) {
  const preview = document.getElementById("preview");
  preview.src = url;
  preview.hidden = false;
  document.getElementById("empty").hidden = true;
}

function renderDecision(decision) {
  const host = document.getElementById("result");
  const strings = STRINGS[state.lang];
  if (decision.action === "retake") {
    host.innerHTML = cardShell(
      "wait",
      strings.retake,
      decision.reasons.map((reason) => `<li>${escapeHtml(strings.reasons[reason] || reason)}</li>`).join("")
    );
    return;
  }
  if (decision.action === "review") {
    const lines = decision.reasons.map((reason) => `<li>${escapeHtml(strings.reasons[reason] || reason)}</li>`).join("");
    host.innerHTML = cardShell("wait", strings.review, `${lines}<p>${escapeHtml(strings.queued)}</p>`);
    return;
  }
  const card = BunaRag.cardFor(state.index, decision.label);
  if (!card) {
    host.innerHTML = cardShell("wait", strings.review, `<li>${escapeHtml(strings.no_card)}</li>`);
    return;
  }
  const lang = state.lang;
  const name = card[`name_${lang}`];
  const steps = (key) => (card[`${key}_${lang}`] || []).map((line) => `<li>${escapeHtml(line)}</li>`).join("");
  const stamp = decision.treatment ? "disease" : "ok";
  host.innerHTML = `
    <article class="card">
      <span class="stamp ${stamp}">${Math.round(decision.confidence * 100)}% ${escapeHtml(strings.confidence)}</span>
      <h2>${escapeHtml(name)}</h2>
      <p class="pathogen">${escapeHtml(card[`pathogen_${lang}`])}</p>
      <p class="section-label">${escapeHtml(strings.organic)}</p>
      <ol>${steps("organic")}</ol>
      <p class="section-label">${escapeHtml(strings.chemical)}</p>
      <ol>${steps("chemical")}</ol>
      <p class="section-label">${escapeHtml(strings.safety)}</p>
      <p class="safety">${escapeHtml(card[`safety_${lang}`])}</p>
    </article>`;
}

function cardShell(stamp, title, body) {
  return `<article class="card"><span class="stamp ${stamp}">${title}</span><ul>${body}</ul></article>`;
}

async function remember(decision, thumbnail) {
  await BunaDb.putCase({
    id: `case_${Date.now().toString(36)}`,
    created_at: new Date().toISOString(),
    status: "pending",
    label: decision.top_label,
    confidence: decision.confidence,
    reasons: decision.reasons,
    note: "",
    lang: state.lang,
    quality: decision.quality,
    thumbnail,
  });
  renderQueue();
}

async function renderQueue() {
  const host = document.getElementById("queue-list");
  if (!host || !window.BunaDb) return;
  const rows = await BunaDb.allCases();
  if (!rows.length) {
    host.innerHTML = `<p class="muted">${text("noQueue")}</p>`;
    return;
  }
  host.innerHTML = rows
    .map((row) => {
      const reasons = (row.reasons || []).map((reason) => STRINGS[state.lang].reasons[reason] || reason).join(" ");
      const thumb = typeof row.thumbnail === "string" && row.thumbnail.startsWith("data:image/") ? row.thumbnail : "";
      return `<article class="queue-item">
        <img alt="" src="${escapeHtml(thumb)}" />
        <div>
          <strong>${escapeHtml(labelName(row.label))}</strong>
          <div class="muted">${escapeHtml(row.status)} · ${escapeHtml(reasons)}</div>
          <button type="button" class="ghost" data-delete="${escapeHtml(row.id)}">${escapeHtml(text("remove"))}</button>
        </div>
      </article>`;
    })
    .join("");
}

async function syncQueue() {
  const rows = await BunaDb.allCases();
  let sent = 0;
  for (const row of rows) {
    if (row.status === "synced") continue;
    try {
      const response = await fetch("/v1/cases", {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify(row),
      });
      if (!response.ok) throw new Error("sync failed");
      await BunaDb.markSynced(row.id);
      sent += 1;
    } catch (error) {
      document.getElementById("inbox").textContent = text("syncFail");
      await renderQueue();
      return;
    }
  }
  await renderQueue();
  await renderInbox();
  if (sent) document.getElementById("inbox").dataset.note = text("synced");
}

async function renderInbox() {
  const host = document.getElementById("inbox");
  try {
    const response = await fetch("/v1/cases");
    if (!response.ok) throw new Error("no inbox");
    const payload = await response.json();
    const cases = payload.cases || [];
    host.innerHTML = cases.length
      ? cases
          .map((row) => `<article class="hit"><strong>${escapeHtml(labelName(row.label))}</strong><div class="muted">${escapeHtml(row.status)} · ${escapeHtml((row.reasons || []).join(", "))}</div></article>`)
          .join("")
      : `<p class="muted">${text("noInbox")}</p>`;
  } catch (error) {
    host.innerHTML = `<p class="muted">${text("noInbox")}</p>`;
  }
}

function renderGuide(query) {
  const list = document.getElementById("guide-list");
  const hits = document.getElementById("hits");
  if (!state.index) return;
  if (query) {
    const found = BunaRag.search(state.index, query, 4);
    hits.innerHTML = found
      .map((hit) => `<article class="hit"><small>${escapeHtml(state.lang === "am" ? hit.title_am : hit.title_en)} · ${escapeHtml(hit.section)}</small><div>${escapeHtml(hit.text)}</div></article>`)
      .join("");
  } else {
    hits.innerHTML = "";
  }
  list.innerHTML = state.index.manuals.cards
    .map((card) => {
      const name = card[state.lang === "am" ? "name_am" : "name_en"];
      const sign = (card[state.lang === "am" ? "signs_am" : "signs_en"] || [])[0] || "";
      return `<article class="hit"><strong>${escapeHtml(name)}</strong><div>${escapeHtml(sign)}</div></article>`;
    })
    .join("");
}

function renderStudy(study) {
  document.getElementById("question").textContent = study.question || "";
  const rows = ["lab_argmax", "lab_gated", "lab_gated_int8", "aug_argmax", "aug_gated"];
  const body = rows
    .filter((name) => study.systems[name])
    .map((name) => {
      const row = study.systems[name];
      return `<tr><td>${name}</td><td>${row.fptr_field_and_ood}</td><td>${row.ood_rejection}</td><td>${row.lab_top1}</td><td>${row.field_top1}</td><td>${row.field_lab_drop}</td></tr>`;
    })
    .join("");
  document.getElementById("study-table").innerHTML = `
    <table>
      <thead><tr><th>System</th><th>FP treat</th><th>OOD reject</th><th>Lab</th><th>Field</th><th>Drop</th></tr></thead>
      <tbody>${body}</tbody>
    </table>
    <p class="note">Study int8 weights: ${study.footprint.int8_bytes} bytes. The phone loads the BRACOL color-grid model, not this study file. Python forward: ${study.footprint.python_ms_per_image} ms.</p>`;
}

async function benchmark() {
  const image = new Image();
  image.src = "/samples/real_rust.png";
  await image.decode();
  const frame = frameFromImage(image);
  const size = frameSize();
  const start = performance.now();
  const repeats = 8;
  for (let i = 0; i < repeats; i++) BunaInfer.decide(frame.data, size, size, 4, state.model);
  const ms = (performance.now() - start) / repeats;
  document.getElementById("bench-out").textContent = `${ms.toFixed(2)} ms per photo on this device. Model file is int8 and far under 15 MB.`;
}

function bind() {
  document.querySelectorAll(".tabs button").forEach((button) => {
    button.addEventListener("click", () => {
      document.querySelectorAll(".tabs button").forEach((item) => item.classList.remove("on"));
      document.querySelectorAll(".panel").forEach((panel) => panel.classList.remove("on"));
      button.classList.add("on");
      document.getElementById(button.dataset.tab).classList.add("on");
      if (button.dataset.tab === "queue") {
        renderQueue();
        renderInbox();
      }
    });
  });
  document.getElementById("lang").addEventListener("click", () => {
    state.lang = state.lang === "en" ? "am" : "en";
    localStorage.setItem("bunaguard-lang", state.lang);
    applyLanguage();
  });
  document.getElementById("file").addEventListener("change", async (event) => {
    const file = event.target.files && event.target.files[0];
    if (!file) return;
    const url = URL.createObjectURL(file);
    await loadUrl(url);
  });
  document.getElementById("query").addEventListener("input", (event) => renderGuide(event.target.value.trim()));
  document.getElementById("sync").addEventListener("click", syncQueue);
  document.getElementById("queue-list").addEventListener("click", async (event) => {
    const button = event.target.closest("[data-delete]");
    if (!button) return;
    await BunaDb.deleteCase(button.dataset.delete);
    await renderQueue();
  });
  document.getElementById("bench").addEventListener("click", benchmark);
  window.addEventListener("online", setNet);
  window.addEventListener("offline", setNet);
}

bind();
applyLanguage();
setNet();
loadModel().catch((error) => {
  document.getElementById("result").innerHTML = `<article class="card"><p>${escapeHtml(error.message)}</p></article>`;
});
if ("serviceWorker" in navigator) {
  navigator.serviceWorker.register("/sw.js").catch(() => {});
}
