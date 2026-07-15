const videoInput = document.getElementById("videoFile");
const uploadBtn = document.getElementById("uploadBtn");
const uploadStatus = document.getElementById("uploadStatus");

const startLiveBtn = document.getElementById("startLive");
const stopLiveBtn = document.getElementById("stopLive");
const liveStatus = document.getElementById("liveStatus");
const liveVideo = document.getElementById("liveVideo");

const predictionText = document.getElementById("predictionText");
const predictionMeta = document.getElementById("predictionMeta");

let stream = null;
let liveInterval = null;

function setPrediction(data) {
  predictionText.textContent = data.text;
  predictionMeta.textContent = `confidence: ${data.confidence} | model: ${data.model} | mode: ${data.mode}`;
}

async function uploadInference() {
  const file = videoInput.files?.[0];
  if (!file) {
    uploadStatus.textContent = "Please choose a video first.";
    return;
  }

  uploadStatus.textContent = "Running inference...";

  const formData = new FormData();
  formData.append("file", file, file.name);

  try {
    const response = await fetch("/predict/video", {
      method: "POST",
      body: formData,
    });

    const payload = await response.json();
    if (!response.ok) {
      throw new Error(payload.detail || "Upload inference failed.");
    }

    setPrediction(payload);
    uploadStatus.textContent = "Done.";
  } catch (error) {
    uploadStatus.textContent = error.message;
  }
}

async function ensureCamera() {
  if (stream) {
    return stream;
  }

  stream = await navigator.mediaDevices.getUserMedia({
    video: {
      width: { ideal: 640 },
      height: { ideal: 360 },
      facingMode: "user",
    },
    audio: false,
  });

  liveVideo.srcObject = stream;
  return stream;
}

async function recordClipAndInfer() {
  if (!stream) {
    return;
  }

  const recorder = new MediaRecorder(stream, { mimeType: "video/webm" });
  const chunks = [];

  recorder.ondataavailable = (event) => {
    if (event.data.size > 0) {
      chunks.push(event.data);
    }
  };

  const done = new Promise((resolve) => {
    recorder.onstop = resolve;
  });

  recorder.start();
  liveStatus.textContent = "Capturing clip...";

  setTimeout(() => recorder.stop(), 2500);
  await done;

  const blob = new Blob(chunks, { type: "video/webm" });
  const formData = new FormData();
  formData.append("file", blob, "live.webm");

  liveStatus.textContent = "Predicting...";

  try {
    const response = await fetch("/predict/live", {
      method: "POST",
      body: formData,
    });

    const payload = await response.json();
    if (!response.ok) {
      throw new Error(payload.detail || "Live inference failed.");
    }

    setPrediction(payload);
    liveStatus.textContent = "Live running";
  } catch (error) {
    liveStatus.textContent = error.message;
  }
}

async function startLive() {
  try {
    await ensureCamera();
    liveStatus.textContent = "Live running";

    if (liveInterval) {
      clearInterval(liveInterval);
    }

    await recordClipAndInfer();
    liveInterval = setInterval(recordClipAndInfer, 3200);
  } catch (error) {
    liveStatus.textContent = `Camera error: ${error.message}`;
  }
}

function stopLive() {
  if (liveInterval) {
    clearInterval(liveInterval);
    liveInterval = null;
  }

  if (stream) {
    for (const track of stream.getTracks()) {
      track.stop();
    }
    stream = null;
    liveVideo.srcObject = null;
  }

  liveStatus.textContent = "Camera off";
}

uploadBtn.addEventListener("click", uploadInference);
startLiveBtn.addEventListener("click", startLive);
stopLiveBtn.addEventListener("click", stopLive);
