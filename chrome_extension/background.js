/**
 * background.js — Code-RAG Chrome Extension service worker (Extension Stage 3)
 *
 * Responsibilities:
 *   1. Receive REPO_DETECTED / REPO_CLEARED messages from content.js.
 *   2. Store the currently detected repo for the sidebar UI to query.
 *   3. Respond to GET_CURRENT_REPO requests from the (not-yet-built) popup/sidebar.
 *   4. Define the backend base URL in exactly one place.
 */

// ─────────────────────────────────────────────────────────────────────
// Backend URL — single source of truth
// ─────────────────────────────────────────────────────────────────────
// If you ever need to change the port or host, update ONLY this line.

const BACKEND_BASE_URL = "http://127.0.0.1:8000";

// ─────────────────────────────────────────────────────────────────────
// In-memory state
// ─────────────────────────────────────────────────────────────────────

/**
 * Most recently detected repo, or null if the user is on a non-repo page.
 * Shape: { owner: string, repo: string, full_url: string } | null
 */
let currentRepo = null;

// ─────────────────────────────────────────────────────────────────────
// Session storage helpers (resilience against service worker unload)
// ─────────────────────────────────────────────────────────────────────
// Manifest V3 service workers can be unloaded after ~30 s of inactivity.
// We persist the current repo to chrome.storage.session so it survives
// brief unloads.  On reload, we restore from storage before handling
// any messages.

async function persistRepo(repo) {
  try {
    await chrome.storage.session.set({ currentRepo: repo });
  } catch (err) {
    // storage.session may not be available in very old Chrome versions;
    // fall back silently — in-memory state still works for active sessions.
    console.warn("[Code-RAG BG] Failed to persist repo to session storage:", err);
  }
}

async function restoreRepo() {
  try {
    const result = await chrome.storage.session.get("currentRepo");
    if (result.currentRepo !== undefined) {
      currentRepo = result.currentRepo;
      console.log(
        "[Code-RAG BG] Restored repo from session storage:",
        currentRepo
          ? `${currentRepo.owner}/${currentRepo.repo}`
          : "null"
      );
    }
  } catch (err) {
    console.warn("[Code-RAG BG] Failed to restore repo from session storage:", err);
  }
}

// Restore immediately on service worker start
restoreRepo();

// ─────────────────────────────────────────────────────────────────────
// Message handler
// ─────────────────────────────────────────────────────────────────────

chrome.runtime.onMessage.addListener((message, sender, sendResponse) => {
  switch (message.type) {

    // ── From content.js: a repo page was detected ──────────────────
    case "REPO_DETECTED":
      currentRepo = {
        owner: message.owner,
        repo: message.repo,
        full_url: message.full_url,
      };
      console.log(
        `[Code-RAG BG] Repo detected: ${currentRepo.owner}/${currentRepo.repo}`
      );
      persistRepo(currentRepo);
      sendResponse({ ok: true });
      break;

    // ── From content.js: user navigated away from a repo page ──────
    case "REPO_CLEARED":
      currentRepo = null;
      console.log("[Code-RAG BG] Repo cleared (non-repo page).");
      persistRepo(null);
      sendResponse({ ok: true });
      break;

    // ── From popup / sidebar: what repo is currently detected? ─────
    case "GET_CURRENT_REPO":
      console.log(
        "[Code-RAG BG] GET_CURRENT_REPO →",
        currentRepo
          ? `${currentRepo.owner}/${currentRepo.repo}`
          : "null"
      );
      sendResponse({
        repo: currentRepo,
        backendUrl: BACKEND_BASE_URL,
      });
      break;

    // ── From popup / sidebar: what is the backend URL? ──────────────
    case "GET_BACKEND_URL":
      sendResponse({ backendUrl: BACKEND_BASE_URL });
      break;

    // ── Unknown message type ────────────────────────────────────────
    default:
      console.warn("[Code-RAG BG] Unknown message type:", message.type);
      sendResponse({ error: "unknown_message_type" });
      break;
  }

  // Return true to indicate we will respond synchronously via sendResponse.
  // (For async responses in future stages, return true and call sendResponse later.)
  return true;
});

// ─────────────────────────────────────────────────────────────────────
// Service worker lifecycle logging
// ─────────────────────────────────────────────────────────────────────

console.log(
  `[Code-RAG BG] Service worker started. Backend URL: ${BACKEND_BASE_URL}`
);
