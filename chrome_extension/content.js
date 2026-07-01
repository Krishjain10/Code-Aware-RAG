/**
 * content.js — Code-RAG Chrome Extension (Extension Stage 3)
 *
 * Injected on every github.com page. Detects whether the current page
 * belongs to a GitHub repository, extracts owner/repo, and notifies the
 * background service worker via chrome.runtime.sendMessage.
 *
 * Re-runs detection on SPA navigations (GitHub uses Turbo / pjax for
 * most in-site navigation, so full page reloads are rare).
 */

(() => {
  "use strict";

  // ───────────────────────────────────────────────────────────────────
  // GitHub system paths — top-level path segments that belong to the
  // platform itself, NOT to an {owner}/{repo}.  If the first segment
  // of the pathname matches any of these, the URL is not a repo page.
  // ───────────────────────────────────────────────────────────────────

  const GITHUB_SYSTEM_PATHS = new Set([
    // Navigation / discovery
    "explore",
    "trending",
    "topics",
    "collections",
    "events",
    "sponsors",
    "marketplace",
    "search",

    // User account & settings
    "settings",
    "notifications",
    "login",
    "signup",
    "join",
    "sessions",
    "password_reset",
    "account",

    // Creation / management
    "new",
    "organizations",
    "orgs",
    "codespaces",
    "issues",
    "pulls",
    "projects",
    "dashboard",

    // Marketing / docs
    "features",
    "security",
    "enterprise",
    "pricing",
    "about",
    "customer-stories",
    "readme",
    "team",
    "site",
    "contact",

    // Legal / misc
    "site-policy",
    "github-copilot",
    "copilot",
  ]);

  // ───────────────────────────────────────────────────────────────────
  // Repo detection
  // ───────────────────────────────────────────────────────────────────

  /**
   * Parse the current page URL and extract repo information if this
   * is a repository page.
   *
   * GitHub repo URLs always follow the pattern:
   *   https://github.com/{owner}/{repo}[/tree/…][/blob/…][/pull/…][/…]
   *
   * Returns { owner, repo, full_url } or null if not a repo page.
   */
  function detectRepo() {
    const url = new URL(window.location.href);

    // Only care about github.com (should always be true since the
    // content script is only injected there, but be defensive).
    if (
      url.hostname !== "github.com" &&
      url.hostname !== "www.github.com"
    ) {
      return null;
    }

    // Split pathname into non-empty segments.
    // "/pallets/flask/tree/main/src" → ["pallets", "flask", "tree", "main", "src"]
    const segments = url.pathname
      .split("/")
      .filter((s) => s.length > 0);

    // Need at least 2 segments: {owner}/{repo}
    if (segments.length < 2) {
      return null;
    }

    const firstSegment = segments[0].toLowerCase();

    // Exclude known GitHub system paths
    if (GITHUB_SYSTEM_PATHS.has(firstSegment)) {
      return null;
    }

    const owner = segments[0];
    const repo = segments[1];

    // Sanity check: owner and repo should look like valid GitHub names
    // (alphanumeric, hyphens, underscores, dots — no spaces or specials).
    const validName = /^[a-zA-Z0-9._-]+$/;
    if (!validName.test(owner) || !validName.test(repo)) {
      return null;
    }

    return {
      owner,
      repo,
      full_url: `https://github.com/${owner}/${repo}`,
    };
  }

  // ───────────────────────────────────────────────────────────────────
  // Messaging
  // ───────────────────────────────────────────────────────────────────

  /** Last repo we notified the background about, to avoid duplicates. */
  let lastNotified = null;

  /**
   * Detect the current repo and send a message to the background worker
   * if the repo changed (or if we moved to a non-repo page).
   */
  function detectAndNotify() {
    const repo = detectRepo();

    // Build a comparable key (null → "none")
    const key = repo ? `${repo.owner}/${repo.repo}` : null;

    if (key === lastNotified) {
      return; // No change — don't spam the background worker.
    }

    lastNotified = key;

    if (repo) {
      console.log(
        `[Code-RAG] Detected repository: ${repo.owner}/${repo.repo}`
      );
      chrome.runtime.sendMessage({
        type: "REPO_DETECTED",
        owner: repo.owner,
        repo: repo.repo,
        full_url: repo.full_url,
      });
    } else {
      console.log("[Code-RAG] Not a repository page.");
      chrome.runtime.sendMessage({
        type: "REPO_CLEARED",
      });
    }
  }

  // ───────────────────────────────────────────────────────────────────
  // SPA navigation detection
  // ───────────────────────────────────────────────────────────────────
  // GitHub uses Turbo (formerly Turbolinks / pjax) for most navigation.
  // A full page reload is NOT guaranteed when the user clicks a link
  // within GitHub. We use multiple strategies to catch URL changes:
  //
  //   1. Listen for the 'turbo:load' custom event (GitHub-specific).
  //   2. Listen for the 'popstate' event (back/forward buttons).
  //   3. Observe <title> mutations as a fallback — GitHub updates the
  //      document title on every navigation.
  // ───────────────────────────────────────────────────────────────────

  // Strategy 1: Turbo navigation events
  document.addEventListener("turbo:load", () => {
    detectAndNotify();
  });

  // Also listen for turbo:render which fires on cached page restorations
  document.addEventListener("turbo:render", () => {
    detectAndNotify();
  });

  // Strategy 2: History API (back / forward)
  window.addEventListener("popstate", () => {
    detectAndNotify();
  });

  // Strategy 3: MutationObserver on <title> as a catch-all fallback.
  // GitHub always updates document.title on navigation. Watching this
  // is lighter than observing the entire DOM and catches navigations
  // that neither Turbo events nor popstate cover.
  let lastObservedUrl = window.location.href;

  const titleObserver = new MutationObserver(() => {
    const currentUrl = window.location.href;
    if (currentUrl !== lastObservedUrl) {
      lastObservedUrl = currentUrl;
      detectAndNotify();
    }
  });

  // The <title> element is always present on GitHub pages.
  const titleElement = document.querySelector("title");
  if (titleElement) {
    titleObserver.observe(titleElement, {
      childList: true,
      subtree: true,
      characterData: true,
    });
  }

  // ───────────────────────────────────────────────────────────────────
  // Initial detection on script load
  // ───────────────────────────────────────────────────────────────────

  detectAndNotify();
})();
