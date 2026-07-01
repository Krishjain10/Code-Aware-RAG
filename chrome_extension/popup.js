/**
 * popup.js — Code-RAG Chrome Extension sidebar logic (Extension Stage 4)
 *
 * State machine:
 *   INIT → NO_REPO          (no repo detected on current page)
 *   INIT → CHECKING         (repo detected, calling /repos/check)
 *   CHECKING → READY        (already indexed)
 *   CHECKING → NOT_INDEXED  (needs indexing, show file count)
 *   CHECKING → BACKEND_ERR  (backend unreachable)
 *   NOT_INDEXED → INDEXING   (user clicked "Index this repo")
 *   INDEXING → READY         (polling status → complete)
 *   INDEXING → INDEX_ERROR   (polling status → failed)
 *   INDEX_ERROR → INDEXING   (user clicked "Retry")
 *   BACKEND_ERR → CHECKING   (user clicked "Retry")
 */

(() => {
  "use strict";

  // ═══════════════════════════════════════════════════════════════════
  // Constants
  // ═══════════════════════════════════════════════════════════════════

  const POLL_INTERVAL_MS = 2000;

  // ═══════════════════════════════════════════════════════════════════
  // DOM references
  // ═══════════════════════════════════════════════════════════════════

  const $ = (id) => document.getElementById(id);

  const dom = {
    repoBadge:       $("repo-badge"),
    repoName:        $("repo-name"),

    // States
    stateNoRepo:     $("state-no-repo"),
    stateChecking:   $("state-checking"),
    stateBackendErr: $("state-backend-error"),
    stateNotIndexed: $("state-not-indexed"),
    stateIndexing:   $("state-indexing"),
    stateIndexError: $("state-index-error"),
    stateReady:      $("state-ready"),

    fileCountMsg:    $("file-count-msg"),
    indexingDetail:  $("indexing-detail"),
    indexErrorDetail:$("index-error-detail"),

    // Buttons
    btnRetryConn:    $("btn-retry-connection"),
    btnIndex:        $("btn-index"),
    btnRetryIndex:   $("btn-retry-index"),

    // Tabs
    tabBar:          $("tab-bar"),
    tabPanels:       $("tab-panels"),

    // Q&A
    qaMessages:      $("qa-messages"),
    qaForm:          $("qa-form"),
    qaInput:         $("qa-input"),
    qaSend:          $("qa-send"),
    btnClearChat:    $("btn-clear-chat"),

    // Suggest
    suggestCode:     $("suggest-code"),
    suggestLang:     $("suggest-lang"),
    btnSuggest:      $("btn-suggest"),
    suggestResult:   $("suggest-result"),

    // Docs
    btnDocs:         $("btn-docs"),
    docsStatus:      $("docs-status"),
    docsResult:      $("docs-result"),
  };

  // ═══════════════════════════════════════════════════════════════════
  // App state
  // ═══════════════════════════════════════════════════════════════════

  let backendUrl = "http://127.0.0.1:8000";  // overwritten from background
  let currentRepo = null;   // { owner, repo, full_url }
  let collectionName = null;
  let pollTimer = null;
  let chatHistory = [];     // conversation memory for Q&A tab

  // ═══════════════════════════════════════════════════════════════════
  // Helpers
  // ═══════════════════════════════════════════════════════════════════

  /** Hide all state cards. */
  function hideAllStates() {
    dom.stateNoRepo.classList.add("hidden");
    dom.stateChecking.classList.add("hidden");
    dom.stateBackendErr.classList.add("hidden");
    dom.stateNotIndexed.classList.add("hidden");
    dom.stateIndexing.classList.add("hidden");
    dom.stateIndexError.classList.add("hidden");
    dom.stateReady.classList.add("hidden");
  }

  /** Show a specific state card by its DOM element. */
  function showState(stateEl) {
    hideAllStates();
    stateEl.classList.remove("hidden");
  }

  /** Enable or disable the tab bar and panels. */
  function setTabsEnabled(enabled) {
    if (enabled) {
      dom.tabBar.classList.remove("disabled");
      dom.tabPanels.classList.remove("disabled");
    } else {
      dom.tabBar.classList.add("disabled");
      dom.tabPanels.classList.add("disabled");
    }
  }

  /** Fetch wrapper with backend-unreachable detection. */
  async function apiFetch(path, options = {}) {
    const url = `${backendUrl}${path}`;
    let response;
    try {
      response = await fetch(url, {
        ...options,
        headers: {
          "Content-Type": "application/json",
          ...(options.headers || {}),
        },
      });
    } catch (err) {
      // Network error — backend is unreachable
      throw new BackendUnreachableError(err.message);
    }

    if (!response.ok) {
      const body = await response.json().catch(() => ({}));
      const detail = body.detail || body.error || response.statusText;
      throw new ApiError(response.status, detail);
    }

    return response.json();
  }

  class BackendUnreachableError extends Error {
    constructor(msg) {
      super(msg);
      this.name = "BackendUnreachableError";
    }
  }

  class ApiError extends Error {
    constructor(status, detail) {
      super(detail);
      this.name = "ApiError";
      this.status = status;
    }
  }

  /** Very basic Markdown → HTML for rendering answers and docs. */
  function renderMarkdown(text) {
    if (!text) return "";
    let html = text;

    // Code blocks (```lang ... ```)
    // We escape the code content itself so it doesn't get parsed as markdown or HTML
    html = html.replace(
      /```(\w*)\n([\s\S]*?)```/g,
      (_, lang, code) => `<pre><code>${escapeHtml(code.trim())}</code></pre>`
    );

    // Inline code
    html = html.replace(/`([^`]+)`/g, (_, code) => `<code>${escapeHtml(code)}</code>`);

    // Bold
    html = html.replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>");

    // Italic
    html = html.replace(/(?<!\*)\*([^*]+)\*(?!\*)/g, "<em>$1</em>");

    // Headers
    html = html.replace(/^### (.+)$/gm, "<h3>$1</h3>");
    html = html.replace(/^## (.+)$/gm, "<h2>$1</h2>");
    html = html.replace(/^# (.+)$/gm, "<h1>$1</h1>");

    // Horizontal rules
    html = html.replace(/^---$/gm, "<hr/>");

    // Unordered lists (simple, single-level)
    html = html.replace(/^[*-] (.+)$/gm, "<li>$1</li>");
    html = html.replace(/(<li>.*<\/li>\n?)+/g, (match) => `<ul>${match}</ul>`);

    // Paragraphs (double newline)
    html = html.replace(/\n\n+/g, "</p><p>");
    html = `<p>${html}</p>`;

    // Clean up empty paragraphs
    html = html.replace(/<p>\s*<\/p>/g, "");

    // Single newlines within paragraphs → <br/>
    html = html.replace(/([^>])\n([^<])/g, "$1<br/>$2");

    // Finally, sanitize the resulting HTML to prevent XSS
    return DOMPurify.sanitize(html);
  }

  function escapeHtml(text) {
    const div = document.createElement("div");
    div.textContent = text;
    return div.innerHTML;
  }

  function stopPolling() {
    if (pollTimer) {
      clearInterval(pollTimer);
      pollTimer = null;
    }
  }

  // ═══════════════════════════════════════════════════════════════════
  // State transitions
  // ═══════════════════════════════════════════════════════════════════

  /** Transition: show backend-unreachable error. */
  function goBackendError() {
    showState(dom.stateBackendErr);
    setTabsEnabled(false);
  }

  /** Transition: check if repo is indexed. */
  async function goChecking() {
    showState(dom.stateChecking);
    setTabsEnabled(false);

    try {
      const fullUrl = `https://github.com/${currentRepo.owner}/${currentRepo.repo}`;
      const data = await apiFetch(
        `/repos/check?github_url=${encodeURIComponent(fullUrl)}`
      );

      collectionName = data.collection_name;

      if (data.indexed) {
        goReady();
      } else {
        goNotIndexed(data.file_count_estimate);
      }
    } catch (err) {
      if (err instanceof BackendUnreachableError) {
        goBackendError();
      } else {
        // Unexpected API error during check
        dom.indexErrorDetail.textContent = err.message;
        showState(dom.stateIndexError);
      }
    }
  }

  /** Transition: show "not indexed" with file count. */
  function goNotIndexed(fileCount) {
    const count = fileCount ?? "an unknown number of";
    dom.fileCountMsg.textContent =
      `This repository has ~${count} source file${fileCount !== 1 ? "s" : ""} to process.`;
    showState(dom.stateNotIndexed);
    setTabsEnabled(false);
  }

  /** Transition: start indexing. */
  async function goIndexing() {
    showState(dom.stateIndexing);
    dom.indexingDetail.textContent =
      "This may take a minute. Please keep this panel open.";
    setTabsEnabled(false);

    try {
      const fullUrl = `https://github.com/${currentRepo.owner}/${currentRepo.repo}`;
      const data = await apiFetch("/repos/ingest", {
        method: "POST",
        body: JSON.stringify({ github_url: fullUrl }),
      });

      collectionName = data.collection_name;
      startPollingStatus();
    } catch (err) {
      if (err instanceof BackendUnreachableError) {
        goBackendError();
      } else {
        goIndexError(err.message);
      }
    }
  }

  /** Start polling /repos/{name}/status every 2 seconds. */
  function startPollingStatus() {
    stopPolling();
    pollTimer = setInterval(async () => {
      try {
        const data = await apiFetch(
          `/repos/${encodeURIComponent(collectionName)}/status`
        );

        if (data.status === "complete") {
          stopPolling();
          goReady();
        } else if (data.status === "failed") {
          stopPolling();
          goIndexError(data.error || "Indexing failed. Check backend logs.");
        }
        // else: still in_progress, keep polling
      } catch (err) {
        stopPolling();
        if (err instanceof BackendUnreachableError) {
          goBackendError();
        } else {
          goIndexError(err.message);
        }
      }
    }, POLL_INTERVAL_MS);
  }

  /** Transition: show index error with detail. */
  function goIndexError(detail) {
    dom.indexErrorDetail.textContent = detail;
    showState(dom.stateIndexError);
    setTabsEnabled(false);
  }

  /** Transition: ready — enable tabs. */
  function goReady() {
    showState(dom.stateReady);
    setTabsEnabled(true);

    // Auto-hide the "ready" card after a moment so it doesn't take space
    setTimeout(() => {
      dom.stateReady.classList.add("hidden");
    }, 1500);
  }

  // ═══════════════════════════════════════════════════════════════════
  // Tab switching
  // ═══════════════════════════════════════════════════════════════════

  dom.tabBar.addEventListener("click", (e) => {
    const tab = e.target.closest(".tab");
    if (!tab || dom.tabBar.classList.contains("disabled")) return;

    const tabName = tab.dataset.tab;

    // Update tab bar
    dom.tabBar.querySelectorAll(".tab").forEach((t) => t.classList.remove("active"));
    tab.classList.add("active");

    // Update panels
    dom.tabPanels.querySelectorAll(".panel").forEach((p) => p.classList.remove("active"));
    const panel = document.getElementById(`panel-${tabName}`);
    if (panel) panel.classList.add("active");
  });

  // ═══════════════════════════════════════════════════════════════════
  // Q&A tab logic
  // ═══════════════════════════════════════════════════════════════════

  dom.qaForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    const question = dom.qaInput.value.trim();
    if (!question) return;

    // Clear empty-state placeholder
    const emptyState = dom.qaMessages.querySelector(".empty-state");
    if (emptyState) emptyState.remove();

    // Show the Clear Chat button
    dom.btnClearChat.classList.remove("hidden");

    // Append user message
    appendMessage("user", question);
    dom.qaInput.value = "";
    dom.qaSend.disabled = true;

    // Show loading indicator
    const loadingEl = appendLoading();

    try {
      const response = await fetch(`${API_BASE_URL}/qa/ask/stream`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          collection_name: collectionName,
          question: question,
          chat_history: chatHistory.length > 0 ? chatHistory : null,
        }),
      });

      if (!response.ok) {
        throw new Error(`HTTP error! status: ${response.status}`);
      }

      loadingEl.remove();
      
      const answerEl = document.createElement("div");
      answerEl.className = "msg msg-assistant";
      dom.qaMessages.appendChild(answerEl);
      
      const textDiv = document.createElement("div");
      textDiv.className = "result-text";
      answerEl.appendChild(textDiv);
      
      dom.qaMessages.scrollTop = dom.qaMessages.scrollHeight;

      const reader = response.body.getReader();
      const decoder = new TextDecoder("utf-8");
      
      let fullAnswer = "";
      let sources = [];
      let buffer = "";
      
      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        
        const lines = buffer.split("\n\n");
        buffer = lines.pop(); // Keep incomplete chunk in buffer
        
        for (const line of lines) {
          if (line.startsWith("data: ")) {
            const dataStr = line.slice(6);
            if (!dataStr.trim()) continue;
            try {
                const data = JSON.parse(dataStr);
                if (data.type === "sources") {
                    sources = data.sources;
                } else if (data.type === "chunk") {
                    fullAnswer += data.content;
                    textDiv.innerHTML = renderMarkdown(fullAnswer);
                    dom.qaMessages.scrollTop = dom.qaMessages.scrollHeight;
                } else if (data.type === "done") {
                    // done
                } else if (data.type === "error") {
                    throw new Error(data.content);
                }
            } catch (e) {
                console.warn("Could not parse SSE chunk:", dataStr);
            }
          }
        }
      }
      
      // Append sources block if any
      if (sources && sources.length > 0) {
        let sourcesHtml = `<div class="msg-sources"><details><summary>Sources (${sources.length})</summary><ul>`;
        for (const s of sources) {
          sourcesHtml += `<li>${escapeHtml(s.name)} — ${escapeHtml(s.relative_path)}, lines ${s.start_line}–${s.end_line}</li>`;
        }
        sourcesHtml += "</ul></details></div>";
        answerEl.insertAdjacentHTML("beforeend", sourcesHtml);
        dom.qaMessages.scrollTop = dom.qaMessages.scrollHeight;
      }

      // Track conversation history
      chatHistory.push({ role: "user", content: question });
      chatHistory.push({ role: "assistant", content: fullAnswer });
    } catch (err) {
      if (loadingEl.parentNode) loadingEl.remove();
      if (err.message && err.message.includes("Failed to fetch")) {
        appendMessage(
          "assistant",
          "⚠️ Can't reach the local backend. Make sure it's running " +
            "(see README_LOCAL_USE.md)."
        );
      } else {
        appendMessage("assistant", `❌ Error: ${err.message}`);
      }
    } finally {
      dom.qaSend.disabled = false;
      dom.qaInput.focus();
    }
  });

  function appendMessage(role, text) {
    const el = document.createElement("div");
    el.className = `msg msg-${role}`;
    el.textContent = text;
    dom.qaMessages.appendChild(el);
    dom.qaMessages.scrollTop = dom.qaMessages.scrollHeight;
    return el;
  }

  function appendAnswer(answer, sources) {
    const el = document.createElement("div");
    el.className = "msg msg-assistant";

    let html = `<div class="result-text">${renderMarkdown(answer)}</div>`;

    if (sources && sources.length > 0) {
      html += `<div class="msg-sources"><details><summary>Sources (${sources.length})</summary><ul>`;
      for (const s of sources) {
        html += `<li>${escapeHtml(s.name)} — ${escapeHtml(s.relative_path)}, lines ${s.start_line}–${s.end_line}</li>`;
      }
      html += "</ul></details></div>";
    }

    el.innerHTML = html;
    dom.qaMessages.appendChild(el);
    dom.qaMessages.scrollTop = dom.qaMessages.scrollHeight;
  }

  function appendLoading() {
    const el = document.createElement("div");
    el.className = "msg-loading";
    el.innerHTML = '<div class="spinner spinner-small"></div> Thinking…';
    dom.qaMessages.appendChild(el);
    dom.qaMessages.scrollTop = dom.qaMessages.scrollHeight;
    return el;
  }

  // ═══════════════════════════════════════════════════════════════════
  // Suggest tab logic
  // ═══════════════════════════════════════════════════════════════════

  dom.btnSuggest.addEventListener("click", async () => {
    const code = dom.suggestCode.value.trim();
    const lang = dom.suggestLang.value;

    if (!code) {
      dom.suggestResult.classList.remove("hidden");
      dom.suggestResult.innerHTML =
        '<div class="inline-error">Enter some code or a description first.</div>';
      return;
    }

    dom.btnSuggest.disabled = true;
    dom.btnSuggest.textContent = "Generating…";
    dom.suggestResult.classList.remove("hidden");
    dom.suggestResult.innerHTML =
      '<div class="msg-loading"><div class="spinner spinner-small"></div> Generating suggestion…</div>';

    try {
      const data = await apiFetch("/suggestions/generate", {
        method: "POST",
        body: JSON.stringify({
          collection_name: collectionName,
          partial_code: code,
          language: lang,
        }),
      });

      let html = "";

      // Suggestion code
      html += '<div class="result-section">';
      html += '<div class="result-section-title">Suggested Code</div>';
      html += `<div class="result-code">${escapeHtml(data.suggestion_code)}</div>`;
      html += "</div>";

      // Pattern notes
      if (data.pattern_notes) {
        html += '<div class="result-section">';
        html += '<div class="result-section-title">Pattern Notes</div>';
        html += `<div class="result-text">${renderMarkdown(data.pattern_notes)}</div>`;
        html += "</div>";
      }

      // Based on chunks
      if (data.based_on_chunks && data.based_on_chunks.length > 0) {
        html += '<div class="result-section">';
        html += '<div class="result-section-title">Based on</div>';
        html += '<ul class="based-on-list">';
        for (const c of data.based_on_chunks) {
          html += `<li>${escapeHtml(c.name)} — ${escapeHtml(c.relative_path)}, lines ${c.start_line}–${c.end_line}</li>`;
        }
        html += "</ul></div>";
      }

      dom.suggestResult.innerHTML = html;
    } catch (err) {
      if (err instanceof BackendUnreachableError) {
        dom.suggestResult.innerHTML =
          '<div class="inline-error">Can\'t reach the local backend. ' +
          "Make sure it's running (see README_LOCAL_USE.md).</div>";
      } else {
        dom.suggestResult.innerHTML =
          `<div class="inline-error">Error: ${escapeHtml(err.message)}</div>`;
      }
    } finally {
      dom.btnSuggest.disabled = false;
      dom.btnSuggest.textContent = "Generate";
    }
  });

  // ═══════════════════════════════════════════════════════════════════
  // Docs tab logic
  // ═══════════════════════════════════════════════════════════════════

  let docsPolling = null;

  dom.btnDocs.addEventListener("click", async () => {
    dom.btnDocs.disabled = true;
    dom.docsStatus.classList.remove("hidden");
    dom.docsResult.classList.add("hidden");
    dom.docsResult.innerHTML = "";

    try {
      await apiFetch("/docs/generate", {
        method: "POST",
        body: JSON.stringify({
          collection_name: collectionName,
        }),
      });

      // Start polling docs status
      startDocsPolling();
    } catch (err) {
      dom.docsStatus.classList.add("hidden");
      dom.docsResult.classList.remove("hidden");
      if (err instanceof BackendUnreachableError) {
        dom.docsResult.innerHTML =
          '<div class="inline-error">Can\'t reach the local backend. ' +
          "Make sure it's running (see README_LOCAL_USE.md).</div>";
      } else {
        dom.docsResult.innerHTML =
          `<div class="inline-error">Error: ${escapeHtml(err.message)}</div>`;
      }
      dom.btnDocs.disabled = false;
    }
  });

  function startDocsPolling() {
    stopDocsPolling();
    docsPolling = setInterval(async () => {
      try {
        const data = await apiFetch(
          `/docs/${encodeURIComponent(collectionName)}/status`
        );

        if (data.status === "complete") {
          stopDocsPolling();
          dom.docsStatus.classList.add("hidden");
          dom.docsResult.classList.remove("hidden");

          let html = "";

          // Copy button toolbar
          html += '<div class="result-toolbar">';
          html += '<button class="btn btn-secondary btn-copy" id="btn-copy-docs">Copy Markdown</button>';
          html += "</div>";

          // Rendered docs
          html += '<div class="result-text">';
          html += renderMarkdown(data.markdown_content || "(No content)");
          html += "</div>";

          dom.docsResult.innerHTML = html;

          // Wire up copy button
          const btnCopy = document.getElementById("btn-copy-docs");
          if (btnCopy) {
            btnCopy.addEventListener("click", () => {
              navigator.clipboard
                .writeText(data.markdown_content || "")
                .then(() => {
                  btnCopy.textContent = "Copied!";
                  setTimeout(() => {
                    btnCopy.textContent = "Copy Markdown";
                  }, 1500);
                });
            });
          }

          dom.btnDocs.disabled = false;
        } else if (data.status === "failed") {
          stopDocsPolling();
          dom.docsStatus.classList.add("hidden");
          dom.docsResult.classList.remove("hidden");
          dom.docsResult.innerHTML =
            `<div class="inline-error">Documentation generation failed: ${escapeHtml(data.error || "Unknown error")}</div>`;
          dom.btnDocs.disabled = false;
        }
        // else: still in_progress
      } catch (err) {
        stopDocsPolling();
        dom.docsStatus.classList.add("hidden");
        dom.docsResult.classList.remove("hidden");
        if (err instanceof BackendUnreachableError) {
          dom.docsResult.innerHTML =
            '<div class="inline-error">Lost connection to backend during generation.</div>';
        } else {
          dom.docsResult.innerHTML =
            `<div class="inline-error">Error: ${escapeHtml(err.message)}</div>`;
        }
        dom.btnDocs.disabled = false;
      }
    }, POLL_INTERVAL_MS);
  }

  function stopDocsPolling() {
    if (docsPolling) {
      clearInterval(docsPolling);
      docsPolling = null;
    }
  }

  // ═══════════════════════════════════════════════════════════════════
  // Button wiring
  // ═══════════════════════════════════════════════════════════════════

  dom.btnRetryConn.addEventListener("click", () => {
    if (currentRepo) goChecking();
  });

  dom.btnIndex.addEventListener("click", () => {
    goIndexing();
  });

  dom.btnRetryIndex.addEventListener("click", () => {
    goIndexing();
  });

  dom.btnClearChat.addEventListener("click", () => {
    chatHistory = [];
    dom.qaMessages.innerHTML = '<div class="empty-state">Ask a question about this codebase</div>';
    dom.btnClearChat.classList.add("hidden");
  });

  // ═══════════════════════════════════════════════════════════════════
  // Initialization
  // ═══════════════════════════════════════════════════════════════════

  async function init() {
    setTabsEnabled(false);
    showState(dom.stateChecking);

    // Ask background.js for the current repo and backend URL
    chrome.runtime.sendMessage({ type: "GET_CURRENT_REPO" }, (response) => {
      if (chrome.runtime.lastError) {
        console.warn("[Code-RAG Popup] Error getting repo:", chrome.runtime.lastError);
        showState(dom.stateNoRepo);
        return;
      }

      if (response && response.backendUrl) {
        backendUrl = response.backendUrl;
      }

      if (!response || !response.repo) {
        // No repo detected — user is on a non-repo page
        showState(dom.stateNoRepo);
        return;
      }

      currentRepo = response.repo;

      // Show repo badge
      dom.repoName.textContent = `${currentRepo.owner}/${currentRepo.repo}`;
      dom.repoBadge.classList.remove("hidden");

      // Check indexing status
      goChecking();
    });
  }

  init();
})();
