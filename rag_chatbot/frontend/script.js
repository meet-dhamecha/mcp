/**
 * RAG Chatbot Client Logic
 */

// Derive API and WS base URLs dynamically so the frontend works in any
// deployment without code changes (fixes hardcoded localhost issue).
const API_BASE = window.location.origin;
const WS_BASE = `${window.location.protocol === 'https:' ? 'wss' : 'ws'}://${window.location.host}`;

const chatHistory = document.getElementById("chat-history");
const messageInput = document.getElementById("message-input");
const sendBtn = document.getElementById("send-btn");
const chatForm = document.getElementById("chat-form");
const statusDot = document.querySelector(".dot");
const statusText = document.getElementById("status-indicator");
const themeToggleBtn = document.getElementById("theme-toggle");
const themeIcon = document.getElementById("theme-icon");
const clearBtn = document.getElementById("clear-btn");
const uploadBtn = document.getElementById("upload-btn");
const fileInput = document.getElementById("file-input");
const streamToggle = document.getElementById("stream-toggle");

let ws = null;
let sessionId = crypto.randomUUID();
let pendingRequests = new Map();
let isConnected = false;

// ──────────────────────────────────────────────
// Initialization
// ──────────────────────────────────────────────
function init() {
    initTheme();
    connectWebSocket();
    initClearBtn();
    initUploadBtn();

    chatForm.addEventListener("submit", async (e) => {
        e.preventDefault();
        const text = messageInput.value.trim();
        if (!text) return;
        await handleSendQuestion(text);
    });
}

function updateStatus(connected) {
    isConnected = connected;
    if (connected) {
        statusDot.className = "dot connected";
        statusText.innerHTML = '<span class="dot connected"></span> Connected';
        messageInput.disabled = false;
        sendBtn.disabled = false;
        messageInput.focus();
    } else {
        statusDot.className = "dot disconnected";
        statusText.innerHTML = '<span class="dot disconnected"></span> Disconnected';
        messageInput.disabled = true;
        sendBtn.disabled = true;
    }
}

// ──────────────────────────────────────────────
// Theme Handling
// ──────────────────────────────────────────────
function initTheme() {
    const savedTheme = localStorage.getItem("theme") || "dark";
    setTheme(savedTheme);

    themeToggleBtn.addEventListener("click", () => {
        const currentTheme = document.documentElement.getAttribute("data-theme") || "dark";
        const newTheme = currentTheme === "dark" ? "light" : "dark";
        setTheme(newTheme);
    });
}

function setTheme(theme) {
    document.documentElement.setAttribute("data-theme", theme);
    localStorage.setItem("theme", theme);

    if (theme === "light") {
        // Moon icon for switching to dark mode
        themeIcon.innerHTML = `
            <path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"></path>
        `;
    } else {
        // Sun icon for switching to light mode
        themeIcon.innerHTML = `
            <circle cx="12" cy="12" r="5"></circle>
            <line x1="12" y1="1" x2="12" y2="3"></line>
            <line x1="12" y1="21" x2="12" y2="23"></line>
            <line x1="4.22" y1="4.22" x2="5.64" y2="5.64"></line>
            <line x1="18.36" y1="18.36" x2="19.78" y2="19.78"></line>
            <line x1="1" y1="12" x2="3" y2="12"></line>
            <line x1="21" y1="12" x2="23" y2="12"></line>
            <line x1="4.22" y1="19.78" x2="5.64" y2="18.36"></line>
            <line x1="18.36" y1="5.64" x2="19.78" y2="4.22"></line>
        `;
    }
}

// ──────────────────────────────────────────────
// WebSocket Handling
// ──────────────────────────────────────────────

/** Active streaming message element, if any */
let streamingEl = null;
let streamingContent = "";

function connectWebSocket() {
    ws = new WebSocket(`${WS_BASE}/ws/${sessionId}`);

    ws.onopen = () => {
        console.log("[WS] Connected, session:", sessionId);
        updateStatus(true);
    };

    ws.onmessage = (event) => {
        const msg = JSON.parse(event.data);

        // Handle keep-alive ping
        if (msg.type === "ping") {
            ws.send(JSON.stringify({ type: "pong" }));
            return;
        }

        // ── Streaming: token chunk ──────────────
        if (msg.type === "stream_chunk") {
            if (!streamingEl) {
                // Create the streaming bubble on first chunk
                const typingId = "streaming-" + msg.request_id;
                removeMessage(typingId.replace("streaming-", "typing-"));
                streamingEl = createStreamingBubble();
                streamingContent = "";
            }
            streamingContent += msg.chunk;
            renderStreamingContent(streamingEl, streamingContent);
            scrollToBottom();
            return;
        }

        // ── Streaming: all chunks received ──────
        if (msg.type === "stream_end") {
            const requestId = msg.request_id;
            const handlers = pendingRequests.get(requestId);
            if (handlers) {
                pendingRequests.delete(requestId);
                // Finalise the streaming bubble with sources/meta
                if (streamingEl && msg.payload) {
                    finaliseStreamingBubble(streamingEl, msg.payload);
                }
                streamingEl = null;
                streamingContent = "";
                handlers.resolve(null); // null = already displayed
            }
            return;
        }

        // ── Status update (retrying) ────────────
        if (msg.type === "status") {
            console.log("[WS] Status:", msg.payload);
            return;
        }

        if (msg.type === "answer" || msg.type === "error") {
            const requestId = msg.request_id;
            const handlers = pendingRequests.get(requestId);
            if (!handlers) return;

            pendingRequests.delete(requestId);

            if (msg.type === "answer") {
                handlers.resolve(msg.payload);
            } else {
                handlers.reject(new Error(msg.payload?.error || "Unknown error"));
            }
        }
    };

    ws.onerror = (err) => {
        console.error("[WS] Error:", err);
    };

    ws.onclose = () => {
        console.log("[WS] Closed. Reconnecting in 2s...");
        updateStatus(false);
        setTimeout(connectWebSocket, 2000);
    };
}

// ──────────────────────────────────────────────
// API Requests
// ──────────────────────────────────────────────
async function askQuestion(question) {
    const useStream = streamToggle ? streamToggle.checked : false;
    const response = await fetch(`${API_BASE}/api/ask`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
            question,
            session_id: sessionId,
            metadata_filter: null,
            top_k: null,
            stream: useStream,
        }),
    });

    if (!response.ok) {
        throw new Error(`HTTP ${response.status}: ${await response.text()}`);
    }

    const data = await response.json();
    const requestId = data.request_id;

    // Wait for WS to deliver answer
    return new Promise((resolve, reject) => {
        pendingRequests.set(requestId, { resolve, reject });

        // Fallback polling if WS doesn't respond in 30s
        setTimeout(async () => {
            if (!pendingRequests.has(requestId)) return;
            pendingRequests.delete(requestId);
            console.warn("[WS] Timeout — falling back to polling");

            try {
                const answer = await pollStatus(requestId);
                resolve(answer);
            } catch (e) {
                reject(e);
            }
        }, 90000);
    });
}

async function pollStatus(requestId, maxAttempts = 30, intervalMs = 1000) {
    for (let i = 0; i < maxAttempts; i++) {
        await new Promise(r => setTimeout(r, intervalMs));
        const res = await fetch(`${API_BASE}/api/status/${requestId}`);
        const data = await res.json();

        if (data.status === "completed" || data.status === "cached") return data.result;
        if (data.status === "failed") throw new Error(data.error || "Task failed");
    }
    throw new Error("Polling timeout");
}

// ──────────────────────────────────────────────
// UI Updates
// ──────────────────────────────────────────────
async function handleSendQuestion(question) {
    // 1. Add User Message
    appendMessage(question, "user");
    messageInput.value = "";
    messageInput.disabled = true;
    sendBtn.disabled = true;

    // 2. Add Typing Indicator (will be removed on first stream chunk or on answer)
    const typingId = "typing-" + Date.now();
    showTypingIndicator(typingId);
    scrollToBottom();

    try {
        const start = performance.now();
        // 3. Send request
        const rawAnswer = await askQuestion(question);

        // 4. Remove typing indicator & show result
        //    (for streaming, the bubble was already created inline)
        removeMessage(typingId);

        if (rawAnswer !== null) {
            const latency = (performance.now() - start).toFixed(0);
            appendAnswer(rawAnswer, latency);
        }

    } catch (e) {
        removeMessage(typingId);
        appendSystemMessage("Sorry, an error occurred: " + e.message);
    } finally {
        messageInput.disabled = false;
        sendBtn.disabled = false;
        messageInput.focus();
        scrollToBottom();
    }
}

function appendMessage(text, role, id = null) {
    const el = document.createElement("div");
    el.className = `message ${role}`;
    if (id) el.id = id;

    const content = document.createElement("div");
    content.className = "message-content";
    content.textContent = text;

    el.appendChild(content);
    chatHistory.appendChild(el);
}

function appendSystemMessage(text) {
    appendMessage(text, "system");
}

/**
 * Render a finished AI answer with Markdown + source score badges.
 * @param {object} payload - AnswerPayload from the server
 * @param {string|number} localLatency - client-side measured latency in ms
 */
function appendAnswer(payload, localLatency) {
    const el = document.createElement("div");
    el.className = `message ai`;

    const content = document.createElement("div");
    content.className = "message-content";

    // ── Render Markdown safely (4.3 + 4.4 fix) ─────────────────
    const rawHtml = marked.parse(payload.answer);
    const safeHtml = DOMPurify.sanitize(rawHtml);

    // Meta section
    let metaHtml = `<div class="meta-info">`;
    metaHtml += `<span>⏱ ${localLatency}ms</span>`;

    if (payload.from_cache) {
        metaHtml += `<span class="badge">⚡ Cached (CAG)</span>`;
    }

    if (payload.sources && payload.sources.length > 0) {
        metaHtml += `<div class="sources"><span class="sources-label">📚 Sources:</span>`;
        payload.sources.forEach(s => {
            const score = s.score ?? 0;
            const scoreClass = score >= 0.85 ? 'score-high' : score >= 0.7 ? 'score-mid' : 'score-low';
            const docName = DOMPurify.sanitize(s.document_name || "Unknown");
            metaHtml += `<span class="source-chip">`;
            metaHtml += `${docName}`;
            if (s.page) metaHtml += ` p.${s.page}`;
            metaHtml += ` <span class="score-badge ${scoreClass}">${(score * 100).toFixed(0)}%</span>`;
            metaHtml += `</span>`;
        });
        metaHtml += `</div>`;
    }

    metaHtml += `</div>`;
    content.innerHTML = safeHtml + metaHtml;

    el.appendChild(content);
    chatHistory.appendChild(el);
}

// ── Streaming helpers ──────────────────────────────────────────

function createStreamingBubble() {
    const el = document.createElement("div");
    el.className = "message ai streaming";
    const content = document.createElement("div");
    content.className = "message-content";
    el.appendChild(content);
    chatHistory.appendChild(el);
    return el;
}

function renderStreamingContent(el, text) {
    const content = el.querySelector(".message-content");
    const rawHtml = marked.parse(text);
    content.innerHTML = DOMPurify.sanitize(rawHtml);
}

function finaliseStreamingBubble(el, payload) {
    el.classList.remove("streaming");
    const content = el.querySelector(".message-content");
    const rawHtml = marked.parse(payload.answer || "");
    let metaHtml = `<div class="meta-info">`;
    if (payload.from_cache) {
        metaHtml += `<span class="badge">⚡ Cached (CAG)</span>`;
    }
    if (payload.sources && payload.sources.length > 0) {
        metaHtml += `<div class="sources"><span class="sources-label">📚 Sources:</span>`;
        payload.sources.forEach(s => {
            const score = s.score ?? 0;
            const scoreClass = score >= 0.85 ? 'score-high' : score >= 0.7 ? 'score-mid' : 'score-low';
            const docName = DOMPurify.sanitize(s.document_name || "Unknown");
            metaHtml += `<span class="source-chip">${docName}`;
            if (s.page) metaHtml += ` p.${s.page}`;
            metaHtml += ` <span class="score-badge ${scoreClass}">${(score * 100).toFixed(0)}%</span></span>`;
        });
        metaHtml += `</div>`;
    }
    metaHtml += `</div>`;
    content.innerHTML = DOMPurify.sanitize(rawHtml) + metaHtml;
}

// ── Clear chat ──────────────────────────────────────────────────

function initClearBtn() {
    if (!clearBtn) return;
    clearBtn.addEventListener("click", async () => {
        if (!confirm("Clear all chat history for this session?")) return;
        try {
            await fetch(`${API_BASE}/api/session/${sessionId}`, { method: "DELETE" });
        } catch (e) {
            console.warn("[Clear] Could not clear server history:", e);
        }
        // Generate a new session ID so next question has fresh history
        sessionId = crypto.randomUUID();
        // Clear DOM
        chatHistory.innerHTML = `<div class="message system"><div class="message-content"><p>Chat cleared. New session started.</p></div></div>`;
    });
}

// ── Document Upload ─────────────────────────────────────────────

function initUploadBtn() {
    if (!uploadBtn || !fileInput) return;
    uploadBtn.addEventListener("click", () => fileInput.click());
    fileInput.addEventListener("change", async () => {
        const file = fileInput.files[0];
        if (!file) return;
        fileInput.value = ""; // reset so same file can be re-uploaded

        appendSystemMessage(`📄 Uploading "${file.name}"…`);
        const formData = new FormData();
        formData.append("file", file);

        try {
            const res = await fetch(`${API_BASE}/api/documents/upload`, {
                method: "POST",
                body: formData,
            });
            if (!res.ok) throw new Error(await res.text());
            const data = await res.json();
            appendSystemMessage(`✅ "${data.document_name}" is being indexed in the background.`);
        } catch (e) {
            appendSystemMessage(`❌ Upload failed: ${e.message}`);
        }
    });
}

function showTypingIndicator(id) {
    const el = document.createElement("div");
    el.className = "message ai";
    el.id = id;

    const indicator = document.createElement("div");
    indicator.className = "typing-indicator";
    indicator.innerHTML = `
        <div class="typing-dot"></div>
        <div class="typing-dot"></div>
        <div class="typing-dot"></div>
    `;

    el.appendChild(indicator);
    chatHistory.appendChild(el);
}

function removeMessage(id) {
    const el = document.getElementById(id);
    if (el) el.remove();
}

function scrollToBottom() {
    chatHistory.scrollTop = chatHistory.scrollHeight;
}

// Start
init();
