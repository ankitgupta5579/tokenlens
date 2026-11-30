/* Shared live API helpers for all TokenLens Stitch pages */
window.TokenLensUI = (function () {
  const MODEL_STORAGE_KEY = "tokenlens.selectedModel";
  const PROMPT_STORAGE_KEY = "tokenlens.activePrompt";
  const BUDGET_STORAGE_KEY = "tokenlens.budgetTokens";
  const LAST_OPTIMIZE_KEY = "tokenlens.lastOptimize";
  const USER_EMAIL_KEY = "tokenlens.userEmail";

  let cachedModels = [];
  let previewAbortController = null;

  function showToast(message, variant = "info") {
    let container = document.getElementById("tokenlens-toast-container");
    if (!container) {
      container = document.createElement("div");
      container.id = "tokenlens-toast-container";
      container.className = "fixed bottom-5 right-5 z-50 flex flex-col gap-2 pointer-events-none max-w-sm";
      document.body.appendChild(container);
    }
    const palette = {
      success: "bg-success-container text-on-success-container border-primary",
      warning: "bg-warning-container text-on-warning-container border-warning",
      error: "bg-error-container text-on-error-container border-error",
      info: "bg-surface-container-lowest text-on-surface border-outline-variant",
    };
    const toast = document.createElement("div");
    toast.className = `pointer-events-auto px-4 py-2.5 rounded-lg border shadow-lg font-body text-body-sm backdrop-blur-md transition-opacity duration-200 ${palette[variant] || palette.info}`;
    toast.textContent = String(message || "");
    container.appendChild(toast);
    setTimeout(() => {
      toast.style.opacity = "0";
      setTimeout(() => toast.remove(), 220);
    }, 2600);
  }

  function getUserEmail() {
    return localStorage.getItem(USER_EMAIL_KEY) || "";
  }

  function setUserEmail(email) {
    if (email) {
      localStorage.setItem(USER_EMAIL_KEY, email);
    } else {
      localStorage.removeItem(USER_EMAIL_KEY);
    }
  }

  function escapeHtml(str) {
    return String(str || "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function getSelectedModel() {
    return localStorage.getItem(MODEL_STORAGE_KEY) || "default";
  }

  function setSelectedModel(modelId) {
    localStorage.setItem(MODEL_STORAGE_KEY, modelId || "default");
  }

  function getActivePrompt(fallback = "") {
    const saved = sessionStorage.getItem(PROMPT_STORAGE_KEY);
    return saved !== null && saved.trim() ? saved : fallback;
  }

  function setActivePrompt(prompt) {
    sessionStorage.setItem(PROMPT_STORAGE_KEY, prompt || "");
  }

  function getBudgetLimit(fallback = 0) {
    const raw = sessionStorage.getItem(BUDGET_STORAGE_KEY);
    if (raw === null) return fallback;
    const n = Number(raw);
    return Number.isFinite(n) && n >= 0 ? n : fallback;
  }

  function setBudgetLimit(limit) {
    sessionStorage.setItem(BUDGET_STORAGE_KEY, String(Math.max(0, Number(limit || 0))));
  }

  function saveLastOptimize(data) {
    try {
      sessionStorage.setItem(LAST_OPTIMIZE_KEY, JSON.stringify(data));
    } catch (_) {}
  }

  function getLastOptimize() {
    try {
      const raw = sessionStorage.getItem(LAST_OPTIMIZE_KEY);
      return raw ? JSON.parse(raw) : null;
    } catch (_) {
      return null;
    }
  }

  async function initHealthBadge() {
    const email = getUserEmail();
    const authLinks = document.querySelectorAll('a[href="/signin"]');
    if (email) {
      authLinks.forEach((a) => {
        const span = a.querySelector("span:last-child");
        if (span) span.textContent = email.split("@")[0];
        a.title = `Signed in as ${email} (click to switch)`;
      });
    }
    try {
      const res = await fetch("/health");
      const ok = res.ok && (await res.json()).status === "ok";
      document.querySelectorAll('[data-component-id="badge-success"]').forEach((el) => {
        const label = el.querySelector('[data-design-text-token="label-sm"]');
        if (label) {
          label.textContent = ok
            ? (label.textContent.includes("Gateway") ? "Gateway Online" : "Online")
            : "Offline";
        }
      });
    } catch (_) {}
  }

  async function populateModelSelect(selectEl, onChange) {
    if (!selectEl) return [];
    try {
      const res = await fetch("/v1/models");
      if (!res.ok) return [];
      cachedModels = await res.json();
      selectEl.innerHTML = "";

      const groups = new Map();
      cachedModels.forEach((m) => {
        if (!groups.has(m.provider)) groups.set(m.provider, []);
        groups.get(m.provider).push(m);
      });

      groups.forEach((items, provider) => {
        const optgroup = document.createElement("optgroup");
        optgroup.label = provider;
        optgroup.className = "bg-surface-container text-on-surface-variant";
        items.forEach((m) => {
          const opt = document.createElement("option");
          opt.value = m.id;
          opt.className = "bg-surface-container text-on-surface";
          opt.textContent = m.id === "default"
            ? "Target: Auto Router"
            : `${m.name} ($${m.input_price_per_1k}/1K)`;
          optgroup.appendChild(opt);
        });
        selectEl.appendChild(optgroup);
      });

      const saved = getSelectedModel();
      if (cachedModels.some((m) => m.id === saved)) {
        selectEl.value = saved;
      }

      selectEl.addEventListener("change", () => {
        setSelectedModel(selectEl.value);
        if (typeof onChange === "function") onChange(selectEl.value);
      });
    } catch (_) {}
    return cachedModels;
  }

  function findModel(modelId) {
    return cachedModels.find((m) => m.id === modelId) || null;
  }

  function getCachedModels() {
    return cachedModels;
  }

  async function fetchAnalytics() {
    const res = await fetch("/v1/analytics");
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    return res.json();
  }

  async function postOptimize({ prompt, model, budget_tokens = 0, fit_budget = false, track = true }) {
    let signal;
    if (!track && typeof AbortController !== "undefined") {
      if (previewAbortController) previewAbortController.abort();
      previewAbortController = new AbortController();
      signal = previewAbortController.signal;
    }
    const res = await fetch("/v1/optimize", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ prompt, model, budget_tokens, fit_budget, track }),
      signal,
    });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    saveLastOptimize({ prompt, model, budget_tokens, data });
    return data;
  }

  async function postGenerate({ prompt, tier = null }) {
    const res = await fetch("/v1/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ prompt, tier }),
    });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    return res.json();
  }

  async function postCompare({ prompt }) {
    const res = await fetch("/v1/compare", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ prompt }),
    });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    return res.json();
  }

  async function postContextTrim({ messages, max_tokens = 60, model = "default" }) {
    const res = await fetch("/v1/context/trim", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ messages, max_tokens, model }),
    });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    return res.json();
  }

  return {
    escapeHtml,
    getSelectedModel,
    setSelectedModel,
    getActivePrompt,
    setActivePrompt,
    getBudgetLimit,
    setBudgetLimit,
    getLastOptimize,
    initHealthBadge,
    getUserEmail,
    setUserEmail,
    showToast,
    populateModelSelect,
    findModel,
    getCachedModels,
    fetchAnalytics,
    postOptimize,
    postGenerate,
    postCompare,
    postContextTrim,
  };
})();
