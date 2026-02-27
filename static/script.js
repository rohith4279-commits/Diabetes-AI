const processingOverlay = document.getElementById("processingOverlay");

const manualForm = document.getElementById("manualForm");
const csvForm = document.getElementById("csvForm");
const csvFileInput = document.getElementById("csvFile");
const uploadMeta = document.getElementById("uploadMeta");
const recentUploads = document.getElementById("recentUploads");

const resultSection = document.getElementById("resultSection");
const resultSummary = document.getElementById("resultSummary");
const resultCards = document.getElementById("resultCards");
const globalMessage = document.getElementById("globalMessage");

function setLoading(buttonId, loading) {
  const button = document.getElementById(buttonId);
  const spinner = button.querySelector(".spinner");
  const label = button.querySelector(".btn-label");

  button.disabled = loading;
  spinner.classList.toggle("hidden", !loading);

  if (buttonId === "manualPredictBtn") {
    label.textContent = loading ? "Analyzing..." : "Generate Assessment";
  } else {
    label.textContent = loading ? "Processing..." : "Run Batch Prediction";
  }

  processingOverlay.classList.toggle("is-hidden", !loading);
}

function showMessage(text, type = "success") {
  globalMessage.textContent = text;
  globalMessage.className = `global-message ${type}`;
}

function clearMessage() {
  globalMessage.textContent = "";
  globalMessage.className = "global-message";
}

function addRecentUpload(name) {
  if (!name) {
    return;
  }

  const item = document.createElement("li");
  item.innerHTML = `<span>${name}</span><i class="state-dot on"></i>`;
  recentUploads.prepend(item);

  while (recentUploads.children.length > 5) {
    recentUploads.removeChild(recentUploads.lastElementChild);
  }
}

function renderResults(response) {
  resultCards.innerHTML = "";
  resultSection.classList.remove("hidden");

  resultSummary.textContent = `${response.records_processed} record(s)`;

  response.results.forEach((item, index) => {
    const isRisk = item.prediction === "Diabetic";
    const card = document.createElement("article");
    card.className = `result-card ${isRisk ? "risk" : "safe"}`;
    card.style.animationDelay = `${Math.min(index * 65, 360)}ms`;

    card.innerHTML = `
      <h3 class="result-title">Patient ${item.patient_id !== null && item.patient_id !== undefined && item.patient_id !== "" ? item.patient_id : index + 1}</h3>
      <div class="status ${isRisk ? "risk" : "safe"}">${item.prediction}</div>
      <div>Confidence: <strong>${Number(item.confidence).toFixed(2)}%</strong></div>
      <div class="progress-wrap">
        <div class="progress-bar">
          <div class="progress-fill ${isRisk ? "risk" : "safe"}" style="width:0%"></div>
        </div>
      </div>
    `;

    resultCards.appendChild(card);

    requestAnimationFrame(() => {
      const fill = card.querySelector(".progress-fill");
      fill.style.width = `${Math.max(0, Math.min(100, item.confidence))}%`;
    });
  });

  resultSection.scrollIntoView({ behavior: "smooth", block: "start" });
}

async function submitManual(event) {
  event.preventDefault();
  clearMessage();
  setLoading("manualPredictBtn", true);

  const formData = new FormData(manualForm);
  const payload = {
    gender: formData.get("gender"),
    age: Number(formData.get("age")),
    hypertension: Number(formData.get("hypertension")),
    heart_disease: Number(formData.get("heart_disease")),
    smoking_history: formData.get("smoking_history"),
    bmi: Number(formData.get("bmi")),
    HbA1c_level: Number(formData.get("HbA1c_level")),
    blood_glucose_level: Number(formData.get("blood_glucose_level"))
  };

  try {
    const res = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload)
    });

    const data = await res.json();
    if (!res.ok || !data.success) {
      throw new Error(data.error || "Prediction failed.");
    }

    renderResults(data);
    showMessage("Assessment generated successfully.", "success");
  } catch (err) {
    showMessage(err.message, "error");
  } finally {
    setLoading("manualPredictBtn", false);
  }
}

async function submitCsv(event) {
  event.preventDefault();
  clearMessage();

  const file = csvFileInput.files[0];
  if (!file) {
    showMessage("Please choose a CSV/XLSX file first.", "error");
    return;
  }

  setLoading("csvPredictBtn", true);

  const form = new FormData();
  form.append("file", file);

  try {
    const res = await fetch("/api/predict", {
      method: "POST",
      body: form
    });

    const data = await res.json();
    if (!res.ok || !data.success) {
      throw new Error(data.error || "Batch prediction failed.");
    }

    renderResults(data);
    showMessage("Batch prediction completed successfully.", "success");
    uploadMeta.textContent = `Dataset uploaded successfully \u2705 | File: ${file.name} | Records processed: ${data.records_processed}`;
    uploadMeta.classList.add("show");
    addRecentUpload(file.name);
  } catch (err) {
    showMessage(err.message, "error");
  } finally {
    setLoading("csvPredictBtn", false);
  }
}

function addRippleEffect(event) {
  const button = event.currentTarget;
  const wave = document.createElement("span");
  const diameter = Math.max(button.clientWidth, button.clientHeight);

  wave.classList.add("ripple-wave");
  wave.style.width = `${diameter}px`;
  wave.style.height = `${diameter}px`;
  wave.style.left = `${event.clientX - button.getBoundingClientRect().left - diameter / 2}px`;
  wave.style.top = `${event.clientY - button.getBoundingClientRect().top - diameter / 2}px`;

  const existing = button.querySelector(".ripple-wave");
  if (existing) {
    existing.remove();
  }

  button.appendChild(wave);
}

manualForm.addEventListener("submit", submitManual);
csvForm.addEventListener("submit", submitCsv);

csvFileInput.addEventListener("change", () => {
  const file = csvFileInput.files[0];
  if (!file) {
    uploadMeta.textContent = "";
    uploadMeta.classList.remove("show");
    return;
  }

  uploadMeta.textContent = `Dataset uploaded successfully \u2705 | File: ${file.name}`;
  uploadMeta.classList.add("show");
});

document.querySelectorAll(".ripple").forEach((button) => {
  button.addEventListener("click", addRippleEffect);
});
