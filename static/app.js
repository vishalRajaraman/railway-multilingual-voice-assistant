const recordButton = document.getElementById("recordButton");
const recordLabel = document.getElementById("recordLabel");
const timerLabel = document.getElementById("timer");
const statusLine = document.getElementById("status");
const indicator = document.getElementById("recordingIndicator");

const transcriptBox = document.getElementById("transcript");
const languageLabel = document.getElementById("language");
const confidenceLabel = document.getElementById("confidence");
const resultState = document.getElementById("resultState");

const assistantReply = document.getElementById("assistantReply");
const assistantState = document.getElementById("assistantState");
const assistantOptions = document.getElementById("assistantOptions");
const audioControls = document.getElementById("audioControls");
const assistantAudio = document.getElementById("assistantAudio");
const resetSessionButton = document.getElementById("resetSessionButton");

const MAX_SECONDS = 20;
const INACTIVITY_TIMEOUT_MS = 3 * 60 * 1000; // 3 minutes
const LIVE_DEMO_URL = "https://railway-multilingual-voice-assistant.onrender.com/";

/** Returns a friendly HTML status message when an API key is missing. */
function noKeyMessage(feature) {
  return `🔑 ${feature} API key not set — <a href="${LIVE_DEMO_URL}" target="_blank" rel="noopener" style="color:inherit;font-weight:700;text-decoration:underline;">try the Live Demo ↗</a> to use all features.`;
}

/** Check if an error message indicates a missing API key. */
function isMissingKeyError(msg) {
  return /api.?key.*(missing|not set|not configured)|subscription.?key|unauthorized/i.test(msg || "");
}

let sessionId =
  (window.crypto?.randomUUID && window.crypto.randomUUID()) ||
  `kiosk-${Date.now()}-${Math.random().toString(16).slice(2)}`;
let lastDetectedLanguage = null;
let isSendingChat = false;
let voiceLoopActive = false;
let cancelRecordingOnStop = false;
let inactivityTimer = null;
let clarifyAutoRecordTimer = null;
let activeRequestController = null;
let chatGeneration = 0;

const LANGUAGE_NAMES = {
  en: "English",
  ta: "Tamil",
  hi: "Hindi",
  te: "Telugu",
  kn: "Kannada",
  ml: "Malayalam",
  bn: "Bengali",
  mr: "Marathi",
  gu: "Gujarati",
  pa: "Punjabi",
  od: "Odia",
  or: "Odia",
  ur: "Urdu",
  as: "Assamese",
};

function formatLanguageName(code) {
  if (!code) return "Not detected";
  const short = String(code).trim().split("-")[0].toLowerCase();
  return LANGUAGE_NAMES[short] || code;
}

function stopAssistantAudio() {
  if (!assistantAudio.paused) {
    assistantAudio.pause();
  }
  assistantAudio.currentTime = 0;
}

function resetInactivityTimer() {
  clearTimeout(inactivityTimer);
  inactivityTimer = setTimeout(() => {
    resetConversation("Session expired after 3 minutes of inactivity. Started a new chat.");
  }, INACTIVITY_TIMEOUT_MS);
}

let mediaRecorder = null;
let chunks = [];
let stream = null;

let stopTimer = null;
let countdownTimer = null;

let secondsLeft = MAX_SECONDS;
let isRecording = false;

// Update status message
function setStatus(message, state = "") {
  statusLine.className = `status-line ${state}`;

  statusLine.innerHTML = `
        <span class="status-dot"></span>
        ${message}
    `;
}

// Reset previous transcription
function resetResult() {
  transcriptBox.textContent = "Your recognised words will appear here.";

  transcriptBox.classList.add("empty");

  languageLabel.textContent = "—";
  confidenceLabel.textContent = "—";

  resultState.textContent = "WAITING";
}

// Select supported audio format
function preferredMimeType() {
  const candidates = ["audio/webm;codecs=opus", "audio/webm", "audio/mp4"];

  return candidates.find((type) => MediaRecorder.isTypeSupported(type)) || "";
}

// Start microphone recording
async function startRecording() {
  if (!navigator.mediaDevices?.getUserMedia || !window.MediaRecorder) {
    setStatus(
      "This browser does not support microphone recording. Try a recent Chrome or Edge.",
      "error",
    );

    return;
  }

  try {
    stream = await navigator.mediaDevices.getUserMedia({
      audio: true,
    });

    chunks = [];

    const mimeType = preferredMimeType();

    mediaRecorder = new MediaRecorder(
      stream,
      mimeType ? { mimeType } : undefined,
    );

    mediaRecorder.addEventListener("dataavailable", (event) => {
      if (event.data && event.data.size > 0) {
        chunks.push(event.data);
      }
    });

    mediaRecorder.addEventListener("stop", async () => {
      clearInterval(countdownTimer);
      clearTimeout(stopTimer);

      stream?.getTracks().forEach((track) => track.stop());

      stream = null;

      isRecording = false;

      updateRecordingUI(false);

      if (cancelRecordingOnStop) {
        cancelRecordingOnStop = false;
        return;
      }

      const blob = new Blob(chunks, {
        type: "audio/webm",
      });

      if (!blob.size) {
        setStatus("No audio was captured. Please try again.", "error");

        return;
      }

      await sendForTranscription(blob);
    });

    mediaRecorder.start();

    isRecording = true;
    voiceLoopActive = true;
    resetInactivityTimer();

    secondsLeft = MAX_SECONDS;

    updateRecordingUI(true);

    setStatus("Listening… speak your train question.", "busy");

    timerLabel.textContent = `${secondsLeft} seconds remaining`;

    countdownTimer = setInterval(() => {
      secondsLeft -= 1;

      timerLabel.textContent = `${secondsLeft} seconds remaining`;
    }, 1000);

    stopTimer = setTimeout(() => {
      if (mediaRecorder?.state === "recording") {
        mediaRecorder.stop();
      }
    }, MAX_SECONDS * 1000);
  } catch (error) {
    setStatus(
      error.name === "NotAllowedError"
        ? "Microphone permission was denied. Allow microphone access and try again."
        : `Could not access microphone: ${error.message}`,
      "error",
    );
  }
}

// Stop microphone recording
function stopRecording() {
  if (mediaRecorder?.state === "recording") {
    clearTimeout(stopTimer);

    mediaRecorder.stop();

    setStatus("Processing your speech…", "busy");

    recordLabel.textContent = "Processing";

    timerLabel.textContent = "Sending audio securely";
  }
}

// Update microphone button UI
function updateRecordingUI(recording) {
  recordButton.classList.toggle("recording", recording);

  recordButton.setAttribute(
    "aria-label",
    recording ? "Stop recording" : "Start recording",
  );

  recordLabel.textContent = recording ? "Tap to finish" : "Tap to speak";

  indicator.classList.toggle("visible", recording);

  if (!recording) {
    timerLabel.textContent = "Your recording can be up to 20 seconds";
  }
}

// Send recorded audio to Python backend
async function sendForTranscription(blob) {
  const gen = chatGeneration;
  setStatus("Sending audio to Sarvam…", "busy");

  resultState.textContent = "PROCESSING";

  recordButton.disabled = true;
  activeRequestController?.abort();
  const controller = new AbortController();
  activeRequestController = controller;

  try {
    const extension = blob.type.includes("mp4") ? "m4a" : "webm";

    const formData = new FormData();

    formData.append("audio", blob, `railway-query.${extension}`);
    if (lastDetectedLanguage && !lastDetectedLanguage.startsWith("en")) {
      formData.append("language_code", lastDetectedLanguage);
    }

    const response = await fetch("/api/transcribe", {
      method: "POST",
      body: formData,
      signal: controller.signal,
    });

    if (gen !== chatGeneration) return;

    const result = await response.json();

    if (!response.ok) {
      const code = typeof result.detail === "object" ? result.detail?.code : "";
      const service = (typeof result.detail === "object" && result.detail?.service) || "Sarvam";
      const detail =
        typeof result.detail === "string"
          ? result.detail
          : result.detail?.message || JSON.stringify(result.detail || result);

      const err = new Error(detail || "Transcription request failed.");
      err.isMissingKey =
        code === "missing_api_key" ||
        code === "invalid_api_key" ||
        response.status === 401 ||
        response.status === 403 ||
        isMissingKeyError(detail);
      err.service = service;
      throw err;
    }

    // Display recognized text
    transcriptBox.textContent =
      result.transcript || "No speech was recognised.";

    transcriptBox.classList.toggle("empty", !result.transcript);

    // Lock session language to the first detected language until Refresh
    if (!lastDetectedLanguage && result.language_code) {
      lastDetectedLanguage = result.language_code;
    } else if (
      lastDetectedLanguage &&
      lastDetectedLanguage.startsWith("en") &&
      result.language_code &&
      !result.language_code.startsWith("en")
    ) {
      lastDetectedLanguage = result.language_code;
    }

    // Display locked session language (or newly detected language) as human-readable name
    languageLabel.textContent = formatLanguageName(
      lastDetectedLanguage || result.language_code,
    );

    // Display language confidence
    confidenceLabel.textContent = Number.isFinite(result.language_probability)
      ? `${(result.language_probability * 100).toFixed(1)}%`
      : "Not provided";

    resultState.textContent = "COMPLETE";

    setStatus("Transcription complete.", "success");

    if (result.transcript && result.transcript.trim()) {
      await sendToAssistant(result.transcript.trim(), lastDetectedLanguage);
    }
  } catch (error) {
    if (error?.name === "AbortError" || gen !== chatGeneration) return;
    resultState.textContent = "ERROR";

    if (error.isMissingKey || isMissingKeyError(error.message)) {
      setStatus(noKeyMessage(error.service || "Sarvam"), "error");
    } else {
      setStatus(error.message, "error");
    }
  } finally {
    if (activeRequestController === controller) {
      activeRequestController = null;
    }
    recordButton.disabled = false;

    recordLabel.textContent = "Tap to speak";

    timerLabel.textContent = "Your recording can be up to 20 seconds";
  }
}

// Microphone button click handler (supports barge-in while TTS is speaking)
recordButton.addEventListener("click", () => {
  if (recordButton.disabled || isSendingChat) return;

  resetInactivityTimer();

  if (isRecording) {
    stopRecording();
  } else {
    stopAssistantAudio();
    resetResult();
    startRecording();
  }
});

// Build a structured train schema table
function buildTrainTable(trains, isLater = false) {
  const wrapper = document.createElement("div");
  wrapper.className = "schema-table-wrapper";

  const header = document.createElement("p");
  header.className = "schema-header";
  header.textContent = isLater
    ? "No trains in next 5 hrs — later trains:"
    : `${trains.length} train${trains.length > 1 ? "s" : ""} found:`;
  wrapper.appendChild(header);

  const table = document.createElement("table");
  table.className = "schema-table";
  const thead = table.createTHead();
  const hrow = thead.insertRow();
  ["#", "Train No", "Name", "Departure"].forEach((h) => {
    const th = document.createElement("th");
    th.textContent = h;
    hrow.appendChild(th);
  });

  const tbody = table.createTBody();
  trains.slice(0, 6).forEach((train, idx) => {
    const row = tbody.insertRow();
    row.style.cursor = "pointer";
    row.title = "Tap to select this train";
    row.addEventListener("click", () => {
      if (!isSendingChat) {
        sendToAssistant(
          `Tell me about train ${train.train_number || idx + 1}`,
          lastDetectedLanguage,
        );
      }
    });
    [
      idx + 1,
      train.train_number || "—",
      train.localized_train_name || train.train_name || "—",
      train.departure_time || "—",
    ].forEach((val) => {
      const td = row.insertCell();
      td.textContent = val;
    });
  });

  wrapper.appendChild(table);
  return wrapper;
}

function formatCardTime(raw) {
  if (!raw) return "";
  const m = String(raw).match(/T(\d{2}):(\d{2})/);
  if (m) {
    const h = parseInt(m[1], 10);
    const min = m[2];
    const suffix = h < 12 ? "AM" : "PM";
    const h12 = h % 12 || 12;
    return `${h12}:${min} ${suffix}`;
  }
  return String(raw);
}

// Build a live status info card
function buildLiveStatusCard(live) {
  const card = document.createElement("div");
  card.className = "schema-status-card";

  const rows = [];
  const num = live.train_number || "";
  const name = live.localized_train_name || live.train_name || "";
  if (num || name) rows.push(["Train", `${num} – ${name}`]);

  const delay = live.delay_minutes;
  if (live.is_cancelled) {
    rows.push(["Status", "Cancelled"]);
  } else if (delay != null && parseInt(delay) > 0) {
    rows.push(["Status", `Running ~${delay} min late`]);
  } else {
    rows.push(["Status", "On time"]);
  }

  const loc = live.localized_current_station_name || live.current_station_name || live.current_station_code;
  if (loc) rows.push(["Location", loc]);

  const eta = live.kiosk_eta_human || live.kiosk_etd_human || formatCardTime(live.kiosk_eta || live.kiosk_etd);
  if (eta) rows.push(["ETA at CBE", eta]);

  const pf = live.platform_number;
  if (pf) {
    rows.push(["Platform", String(pf)]);
  } else {
    rows.push(["Platform", "Check station board"]);
  }

  rows.forEach(([label, value]) => {
    const row = document.createElement("div");
    row.className = "status-row";
    const lel = document.createElement("span");
    lel.className = "status-label";
    lel.textContent = label;
    const vel = document.createElement("span");
    vel.className = "status-value";
    vel.textContent = value;
    row.appendChild(lel);
    row.appendChild(vel);
    card.appendChild(row);
  });

  return card;
}

function renderAssistantOptions(data) {
  assistantOptions.innerHTML = "";
  if (!data) {
    assistantOptions.hidden = true;
    return;
  }

  const trains = data.type === "train_options" ? data.trains || [] : [];
  if (trains.length > 0) {
    trains.slice(0, 6).forEach((train, index) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "option-chip";
      const dep = train.departure_time ? ` · ${train.departure_time}` : "";
      const displayName = train.localized_train_name || train.train_name || "";
      btn.textContent = `${index + 1}. ${train.train_number || ""} ${displayName}${dep}`;
      btn.addEventListener("click", () => {
        if (!isSendingChat) {
          sendToAssistant(
            `Tell me about train ${train.train_number || index + 1}`,
            lastDetectedLanguage,
          );
        }
      });
      assistantOptions.appendChild(btn);
    });
    assistantOptions.hidden = false;
    return;
  }

  assistantOptions.hidden = true;
}

async function sendToAssistant(message, languageCode = null) {
  const cleaned = (message || "").trim();
  if (!cleaned || isSendingChat) return;

  const gen = chatGeneration;
  isSendingChat = true;
  assistantState.textContent = "THINKING";
  setStatus("Checking railway information…", "busy");

  activeRequestController?.abort();
  const controller = new AbortController();
  activeRequestController = controller;

  try {
    const response = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        session_id: sessionId,
        message: cleaned,
        language_code: languageCode,
        synthesize_speech: true,
      }),
      signal: controller.signal,
    });

    const payload = await response.json();
    if (gen !== chatGeneration) return;
    if (!response.ok) {
      throw new Error(payload.detail || "Assistant request failed.");
    }

    sessionId = payload.session_id || sessionId;

    // Render display: show conversational spoken text first (short), then structured schema below
    const displayText = payload.display_response || payload.response || "No response received.";
    assistantReply.innerHTML = "";

    if (payload.data && (payload.data.type === "train_options" || payload.data.type === "later_trains") && payload.data.trains && payload.data.trains.length > 0) {
      // Short spoken line at top
      const spokenLine = document.createElement("p");
      spokenLine.className = "assistant-spoken-line";
      spokenLine.textContent = payload.spoken_response || displayText;
      assistantReply.appendChild(spokenLine);

      // Structured schema table
      const table = buildTrainTable(payload.data.trains, payload.data.type === "later_trains");
      assistantReply.appendChild(table);
    } else if (payload.data && payload.data.type === "live_status" && payload.data.live_status) {
      // Short spoken line at top
      const spokenLine = document.createElement("p");
      spokenLine.className = "assistant-spoken-line";
      spokenLine.textContent = payload.spoken_response || displayText;
      assistantReply.appendChild(spokenLine);

      // Live status schema
      const statusEl = buildLiveStatusCard(payload.data.live_status);
      assistantReply.appendChild(statusEl);
    } else {
      // Plain conversational reply (greetings, clarifications, errors)
      assistantReply.textContent = displayText;
    }

    assistantReply.classList.remove("empty");
    const toolsText =
      Array.isArray(payload.tools_used) && payload.tools_used.length > 0
        ? ` · MCP: ${payload.tools_used.join(", ")}`
        : " · MCP: none";
    assistantState.textContent =
      (payload.requires_clarification ? "CLARIFY" : "ANSWERED") + toolsText;

    renderAssistantOptions(payload.data);

    if (payload.audio_base64) {
      const mime = payload.audio_mime_type || "audio/wav";
      assistantAudio.src = `data:${mime};base64,${payload.audio_base64}`;
      audioControls.hidden = false;
      setStatus("Speaking response… tap mic anytime to interrupt.", "success");
      assistantAudio.play().catch(() => {
        setStatus("Response ready. Tap play to listen.", "success");
      });
    } else {
      audioControls.hidden = true;
      setStatus("Response ready.", "success");
      if (voiceLoopActive && payload.requires_clarification && !isRecording) {
        clearTimeout(clarifyAutoRecordTimer);
        clarifyAutoRecordTimer = setTimeout(() => {
          if (gen === chatGeneration && voiceLoopActive && !isRecording && !isSendingChat) {
            resetResult();
            startRecording();
          }
        }, 500);
      }
    }

    resetInactivityTimer();
  } catch (error) {
    if (error?.name === "AbortError" || gen !== chatGeneration) return;
    assistantState.textContent = "ERROR";
    if (isMissingKeyError(error.message)) {
      setStatus(noKeyMessage("NVIDIA Nemotron"), "error");
    } else {
      setStatus(error.message || "Could not reach assistant.", "error");
    }
  } finally {
    if (activeRequestController === controller) {
      activeRequestController = null;
    }
    if (gen === chatGeneration) {
      isSendingChat = false;
    }
  }
}

assistantAudio.addEventListener("ended", () => {
  resetInactivityTimer();
  if (voiceLoopActive && !isRecording && !isSendingChat) {
    setStatus("Listening for your follow-up…", "busy");
    resetResult();
    startRecording();
  }
});

async function resetConversation(statusMessage = "Started a new chat.") {
  chatGeneration += 1;
  voiceLoopActive = false;
  isSendingChat = false;
  clearTimeout(inactivityTimer);
  clearTimeout(clarifyAutoRecordTimer);

  if (activeRequestController) {
    activeRequestController.abort();
    activeRequestController = null;
  }

  stopAssistantAudio();

  if (isRecording && mediaRecorder?.state === "recording") {
    cancelRecordingOnStop = true;
    clearTimeout(stopTimer);
    clearInterval(countdownTimer);
    mediaRecorder.stop();
  }
  if (stream) {
    stream.getTracks().forEach((track) => track.stop());
    stream = null;
  }
  isRecording = false;
  updateRecordingUI(false);
  recordButton.disabled = false;

  const oldSessionId = sessionId;
  sessionId =
    (window.crypto?.randomUUID && window.crypto.randomUUID()) ||
    `kiosk-${Date.now()}-${Math.random().toString(16).slice(2)}`;
  lastDetectedLanguage = null;
  assistantReply.textContent =
    "Tap the microphone and ask your railway question.";
  assistantReply.classList.add("empty");
  assistantState.textContent = "READY";
  assistantOptions.innerHTML = "";
  assistantOptions.hidden = true;
  audioControls.hidden = true;
  assistantAudio.removeAttribute("src");
  resetResult();
  setStatus(statusMessage, "success");

  try {
    await fetch("/api/session/reset", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session_id: oldSessionId }),
    });
  } catch {
    // Ignore network errors on reset since local session ID is already rotated
  }
}

resetSessionButton.addEventListener("click", async () => {
  await resetConversation("Started a new chat.");
});

// Check API key configuration on startup
(async function checkHealthOnStartup() {
  try {
    const res = await fetch("/api/health");
    if (!res.ok) return;
    const data = await res.json();
    const c = data?.components || {};
    const missing = [];
    if (!c.sarvam_stt_configured) missing.push("Sarvam");
    if (!c.nvidia_nemotron_configured) missing.push("NVIDIA Nemotron");
    if (missing.length > 0) {
      setStatus(
        `🔑 ${missing.join(" & ")} API key not set — <a href="${LIVE_DEMO_URL}" target="_blank" rel="noopener" style="color:inherit;font-weight:700;text-decoration:underline;">try the Live Demo ↗</a> to use all features.`,
        "error",
      );
    }
  } catch {
    // Ignore health check errors on startup
  }
})();
