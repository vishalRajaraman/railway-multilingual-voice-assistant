const recordButton = document.getElementById("recordButton");
const recordLabel = document.getElementById("recordLabel");
const timerLabel = document.getElementById("timer");
const statusLine = document.getElementById("status");
const indicator = document.getElementById("recordingIndicator");

const transcriptBox = document.getElementById("transcript");
const languageLabel = document.getElementById("language");
const confidenceLabel = document.getElementById("confidence");
const resultState = document.getElementById("resultState");
const copyButton = document.getElementById("copyButton");

const MAX_SECONDS = 20;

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

  copyButton.disabled = true;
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
  setStatus("Sending audio to Sarvam…", "busy");

  resultState.textContent = "PROCESSING";

  recordButton.disabled = true;

  try {
    const extension = blob.type.includes("mp4") ? "m4a" : "webm";

    const formData = new FormData();

    formData.append("audio", blob, `railway-query.${extension}`);

    const response = await fetch("/api/transcribe", {
      method: "POST",
      body: formData,
    });

    const result = await response.json();

    if (!response.ok) {
      const detail =
        typeof result.detail === "string"
          ? result.detail
          : result.detail?.message || JSON.stringify(result.detail || result);

      throw new Error(detail || "Transcription request failed.");
    }

    // Display recognized text
    transcriptBox.textContent =
      result.transcript || "No speech was recognised.";

    transcriptBox.classList.toggle("empty", !result.transcript);

    // Display detected language
    languageLabel.textContent = result.language_code || "Not detected";

    // Display language confidence
    confidenceLabel.textContent = Number.isFinite(result.language_probability)
      ? `${(result.language_probability * 100).toFixed(1)}%`
      : "Not provided";

    resultState.textContent = "COMPLETE";

    copyButton.disabled = !result.transcript;

    setStatus("Transcription complete.", "success");
  } catch (error) {
    resultState.textContent = "ERROR";

    setStatus(error.message, "error");
  } finally {
    recordButton.disabled = false;

    recordLabel.textContent = "Tap to speak";

    timerLabel.textContent = "Your recording can be up to 20 seconds";
  }
}

// Microphone button click handler
recordButton.addEventListener("click", () => {
  if (recordButton.disabled) return;

  if (isRecording) {
    stopRecording();
  } else {
    resetResult();

    startRecording();
  }
});

// Copy recognized transcript
copyButton.addEventListener("click", async () => {
  try {
    await navigator.clipboard.writeText(transcriptBox.textContent);

    setStatus("Transcript copied.", "success");
  } catch {
    setStatus("Could not copy the transcript in this browser.", "error");
  }
});
