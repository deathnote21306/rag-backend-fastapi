const apiKeyInput = document.getElementById("apiKey");
const rememberKeyInput = document.getElementById("rememberKey");
const clearKeyBtn = document.getElementById("clearKeyBtn");
const pdfFileInput = document.getElementById("pdfFile");
const uploadBtn = document.getElementById("uploadBtn");
const uploadStatus = document.getElementById("uploadStatus");
const questionInput = document.getElementById("questionInput");
const sendBtn = document.getElementById("sendBtn");
const chatStatus = document.getElementById("chatStatus");
const chatHistory = document.getElementById("chatHistory");
const resetBtn = document.getElementById("resetBtn");
const backendUrlInput = document.getElementById("backendUrl");
const saveBackendBtn = document.getElementById("saveBackendBtn");

const STORAGE_KEY = "pdf_rag_api_key";
const BACKEND_KEY = "pdf_rag_backend_url";
let sessionId = null;

function getApiBase() {
  const value = backendUrlInput.value.trim();
  return value.replace(/\/$/, "");
}

function apiUrl(path) {
  const base = getApiBase();
  if (!base) {
    return path;
  }
  return `${base}${path}`;
}

function appendMessage(role, text) {
  const message = document.createElement("div");
  message.className = `msg ${role}`;

  const roleLabel = document.createElement("div");
  roleLabel.className = "role";
  roleLabel.textContent = role === "user" ? "You" : "Assistant";

  const body = document.createElement("div");
  body.textContent = text;

  message.appendChild(roleLabel);
  message.appendChild(body);
  chatHistory.appendChild(message);
  chatHistory.scrollTop = chatHistory.scrollHeight;
}

function setUploadStatus(message) {
  uploadStatus.textContent = message;
}

function setChatStatus(message) {
  chatStatus.textContent = message;
}

function loadStoredValues() {
  const saved = localStorage.getItem(STORAGE_KEY);
  if (saved) {
    apiKeyInput.value = saved;
    rememberKeyInput.checked = true;
  }

  const backend = localStorage.getItem(BACKEND_KEY);
  if (backend) {
    backendUrlInput.value = backend;
  }
}

function saveOrClearStoredKey() {
  if (rememberKeyInput.checked && apiKeyInput.value.trim()) {
    localStorage.setItem(STORAGE_KEY, apiKeyInput.value.trim());
  } else {
    localStorage.removeItem(STORAGE_KEY);
  }
}

function saveBackendUrl() {
  const url = getApiBase();
  if (!url) {
    localStorage.removeItem(BACKEND_KEY);
    setChatStatus("Backend URL cleared.");
    return;
  }
  localStorage.setItem(BACKEND_KEY, url);
  setChatStatus("Backend URL saved.");
}

apiKeyInput.addEventListener("input", saveOrClearStoredKey);
rememberKeyInput.addEventListener("change", saveOrClearStoredKey);
saveBackendBtn.addEventListener("click", saveBackendUrl);

clearKeyBtn.addEventListener("click", () => {
  apiKeyInput.value = "";
  rememberKeyInput.checked = false;
  localStorage.removeItem(STORAGE_KEY);
  setChatStatus("API key cleared.");
});

uploadBtn.addEventListener("click", async () => {
  const file = pdfFileInput.files?.[0];
  if (!file) {
    setUploadStatus("Please choose a PDF file.");
    return;
  }

  if (!file.name.toLowerCase().endsWith(".pdf")) {
    setUploadStatus("Only PDF files are supported.");
    return;
  }

  const backend = getApiBase();
  if (!backend) {
    setUploadStatus("Set backend URL first.");
    return;
  }

  const formData = new FormData();
  formData.append("file", file);

  setUploadStatus("Uploading...");
  uploadBtn.disabled = true;

  try {
    const response = await fetch(apiUrl("/api/upload"), {
      method: "POST",
      body: formData,
    });

    if (!response.ok) {
      const err = await response.json().catch(() => ({}));
      throw new Error(err.detail || "Upload failed.");
    }

    setUploadStatus("Indexing...");
    const data = await response.json();
    sessionId = data.session_id;
    setUploadStatus(`Ready. Indexed ${data.chunks_indexed} chunks from ${data.file_name}.`);
    setChatStatus("Document ready. Ask your question.");
    chatHistory.innerHTML = "";
  } catch (error) {
    setUploadStatus(error.message || "Upload/indexing failed.");
  } finally {
    uploadBtn.disabled = false;
  }
});

sendBtn.addEventListener("click", async () => {
  const question = questionInput.value.trim();
  if (!sessionId) {
    setChatStatus("Upload and index a PDF first.");
    return;
  }
  if (!question) {
    setChatStatus("Question cannot be empty.");
    return;
  }

  const backend = getApiBase();
  if (!backend) {
    setChatStatus("Set backend URL first.");
    return;
  }

  const apiKey = apiKeyInput.value.trim();
  if (!apiKey) {
    setChatStatus("Enter your API key before chatting.");
    return;
  }

  appendMessage("user", question);
  questionInput.value = "";
  setChatStatus("Thinking...");
  sendBtn.disabled = true;

  try {
    const response = await fetch(apiUrl("/api/chat"), {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Authorization: `Bearer ${apiKey}`,
      },
      body: JSON.stringify({
        session_id: sessionId,
        question,
      }),
    });

    if (!response.ok) {
      const err = await response.json().catch(() => ({}));
      throw new Error(err.detail || "Chat failed.");
    }

    const data = await response.json();
    appendMessage("assistant", data.answer || "No response.");
    setChatStatus("Ready for next question.");
  } catch (error) {
    appendMessage("assistant", `Error: ${error.message || "Chat failed."}`);
    setChatStatus("Chat failed. See message above.");
  } finally {
    sendBtn.disabled = false;
  }
});

resetBtn.addEventListener("click", async () => {
  if (!sessionId) {
    chatHistory.innerHTML = "";
    setUploadStatus("No active session.");
    setChatStatus("Upload and index a PDF to start chatting.");
    return;
  }

  try {
    await fetch(apiUrl(`/api/reset/${encodeURIComponent(sessionId)}`), {
      method: "POST",
    });
  } catch (_) {
    // Ignore reset errors and clear client-side state anyway.
  }

  sessionId = null;
  pdfFileInput.value = "";
  chatHistory.innerHTML = "";
  setUploadStatus("Session cleared. Upload a new PDF.");
  setChatStatus("Upload and index a PDF to start chatting.");
});

questionInput.addEventListener("keydown", (event) => {
  if (event.key === "Enter") {
    event.preventDefault();
    sendBtn.click();
  }
});

loadStoredValues();
