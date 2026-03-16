/**
 * RAG Chatbot — Browser Client Example
 * ─────────────────────────────────────
 * Shows the complete request → WebSocket answer flow.
 * Copy this into your frontend framework of choice.
 */

const API_BASE = "http://localhost:8000";
const WS_BASE  = "ws://localhost:8000";

class RAGChatClient {
  constructor(sessionId) {
    this.sessionId = sessionId || crypto.randomUUID();
    this.ws = null;
    this.pendingRequests = new Map();   // requestId → { resolve, reject }
    this._connect();
  }

  // ──────────────────────────────────────────────
  // WebSocket connection
  // ──────────────────────────────────────────────
  _connect() {
    this.ws = new WebSocket(`${WS_BASE}/ws/${this.sessionId}`);

    this.ws.onopen = () => {
      console.log("[WS] Connected, session:", this.sessionId);
    };

    this.ws.onmessage = (event) => {
      const msg = JSON.parse(event.data);

      if (msg.type === "ping") {
        // Reply with pong
        this.ws.send(JSON.stringify({ type: "pong" }));
        return;
      }

      if (msg.type === "answer" || msg.type === "error") {
        const requestId = msg.request_id;
        const handlers = this.pendingRequests.get(requestId);
        if (!handlers) return;

        this.pendingRequests.delete(requestId);

        if (msg.type === "answer") {
          handlers.resolve(msg.payload);
        } else {
          handlers.reject(new Error(msg.payload?.error || "Unknown error"));
        }
      }
    };

    this.ws.onerror = (err) => console.error("[WS] Error:", err);

    this.ws.onclose = () => {
      console.log("[WS] Closed. Reconnecting in 2s...");
      setTimeout(() => this._connect(), 2000);
    };
  }

  // ──────────────────────────────────────────────
  // Ask a question — returns a Promise<AnswerPayload>
  // ──────────────────────────────────────────────
  async ask(question, options = {}) {
    const response = await fetch(`${API_BASE}/api/ask`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        question,
        session_id: this.sessionId,
        metadata_filter: options.metadataFilter || null,
        top_k: options.topK || null,
      }),
    });

    if (!response.ok) {
      throw new Error(`HTTP ${response.status}: ${await response.text()}`);
    }

    const { request_id } = await response.json();
    console.log("[API] Question queued. request_id:", request_id);

    // Wait for WS to deliver the answer
    return new Promise((resolve, reject) => {
      this.pendingRequests.set(request_id, { resolve, reject });

      // Timeout fallback — poll REST if WS is slow
      setTimeout(async () => {
        if (!this.pendingRequests.has(request_id)) return;
        this.pendingRequests.delete(request_id);

        console.warn("[WS] Timeout — falling back to polling");
        try {
          const answer = await this._pollStatus(request_id);
          resolve(answer);
        } catch (e) {
          reject(e);
        }
      }, 30_000);
    });
  }

  // ──────────────────────────────────────────────
  // REST polling fallback
  // ──────────────────────────────────────────────
  async _pollStatus(requestId, maxAttempts = 30, intervalMs = 1000) {
    for (let i = 0; i < maxAttempts; i++) {
      await new Promise(r => setTimeout(r, intervalMs));
      const res  = await fetch(`${API_BASE}/api/status/${requestId}`);
      const data = await res.json();

      if (data.status === "completed" || data.status === "cached") {
        return data.result;
      }
      if (data.status === "failed") {
        throw new Error(data.error || "Task failed");
      }
    }
    throw new Error("Polling timeout");
  }
}

// ──────────────────────────────────────────────
// Usage Example
// ──────────────────────────────────────────────
async function demo() {
  const client = new RAGChatClient();

  // Wait for WS connection
  await new Promise(r => setTimeout(r, 500));

  console.log("Asking question...");
  const t0 = performance.now();

  const answer = await client.ask("What are the main risks in the Q3 financial report?", {
    metadataFilter: { category: "finance" },
  });

  console.log(`✅ Answer received in ${(performance.now() - t0).toFixed(0)}ms`);
  console.log(`📝 Answer: ${answer.answer}`);
  console.log(`📚 Sources (${answer.sources.length}):`, answer.sources.map(s => s.document_name));
  console.log(`⚡ From cache: ${answer.from_cache}`);
}

demo().catch(console.error);