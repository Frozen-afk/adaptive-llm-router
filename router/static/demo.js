(function () {
  "use strict";

  const SAMPLES = [
    { label: "Capital of France", tag: "factual", tagClass: "tag-factual", prompt: "What is the capital of France?" },
    { label: "Paraphrase (watch the cache)", tag: "cache", tagClass: "tag-cache", prompt: "What's the capital city of France?" },
    { label: "Germany (guard check)", tag: "factual", tagClass: "tag-factual", prompt: "What is the capital of Germany?" },
    { label: "Python list comprehension", tag: "coding", tagClass: "tag-coding", prompt: "Explain what a Python list comprehension is, with a short example." },
    { label: "Two-sum function", tag: "coding", tagClass: "tag-coding", prompt: "Write a Python function that returns the two indices in a list that add up to a target. Discuss time and space complexity." },
    { label: "Train speed problem", tag: "math", tagClass: "tag-math", prompt: "Solve: A train travels 240 km in 2.5 hours. It then speeds up by 20% for the next 3 hours. How far does it travel in total?" },
    { label: "Rate limiter design", tag: "systems", tagClass: "tag-systems", prompt: "Design a rate limiter for a public API that allows 100 requests per minute per user across three servers. Compare token bucket and sliding window, and explain the trade-offs." },
    { label: "Review request email", tag: "writing", tagClass: "tag-writing", prompt: "Write a short email to a teammate asking them to review a pull request." },
  ];

  const state = { busy: false, health: null, stats: null, toastTimer: null };
  const $ = (id) => document.getElementById(id);

  function make(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }

  function fmtUsd(value) {
    if (value === null || value === undefined) return "—";
    return "$" + Number(value).toFixed(6);
  }

  function fmtMs(value) {
    if (value === null || value === undefined) return "—";
    const number = Number(value);
    if (number >= 100) return number.toFixed(1) + " ms";
    if (number >= 10) return number.toFixed(2) + " ms";
    return number.toFixed(2) + " ms";
  }

  function fmtPct(value) {
    return (Number(value || 0) * 100).toFixed(1) + "%";
  }

  function showToast(message) {
    const toast = $("toast");
    toast.textContent = message;
    toast.classList.add("is-visible");
    if (state.toastTimer) window.clearTimeout(state.toastTimer);
    state.toastTimer = window.setTimeout(() => toast.classList.remove("is-visible"), 2800);
  }

  async function api(path, options, withResponse) {
    const response = await fetch(path, options);
    let payload = null;
    try {
      payload = await response.json();
    } catch (error) {
      payload = null;
    }
    if (!response.ok) {
      const message = payload && payload.error && payload.error.message
        ? payload.error.message
        : "Request failed with HTTP " + response.status;
      throw new Error(message);
    }
    return withResponse ? { payload: payload, response: response } : payload;
  }

  function buildSamples() {
    const grid = $("sample-grid");
    grid.replaceChildren();
    SAMPLES.forEach((sample) => {
      const button = make("button", "sample");
      button.type = "button";
      const top = make("span", "sample-top");
      top.append(make("span", "tag " + sample.tagClass, sample.tag));
      top.append(make("span", "sample-go", "→"));
      button.append(top);
      button.append(make("span", "sample-label", sample.label));
      button.append(make("span", "sample-prompt", sample.prompt));
      button.setAttribute("aria-label", "Send sample prompt: " + sample.label);
      button.addEventListener("click", () => sendPrompt(sample.prompt));
      grid.append(button);
    });
  }

  function setBusy(busy) {
    state.busy = busy;
    document.querySelectorAll(".sample").forEach((button) => { button.disabled = busy; });
    $("send-button").disabled = busy;
    $("send-label").textContent = busy ? "Working..." : "Run request";
    $("response-region").setAttribute("aria-busy", busy ? "true" : "false");
  }

  async function loadHealth() {
    try {
      const health = await api("/health");
      state.health = health;
      $("badge-provider").textContent = health.offline ? "Offline mock provider" : "Provider: " + health.provider;
      $("badge-router").textContent = "Router: " + health.router_backend;
    } catch (error) {
      $("badge-provider").textContent = "Proxy unreachable";
      $("badge-provider").className = "badge badge-warn";
    }
  }

  async function loadStats() {
    try {
      const stats = await api("/stats");
      state.stats = stats;
      $("mini-total").textContent = String(stats.total_requests);
      $("mini-saved").textContent = fmtUsd(stats.cost_saved_usd);
      $("mini-cache").textContent = fmtPct(stats.cache_hit_rate);
      $("mini-routing").textContent = fmtMs(stats.routing_p50_ms);

      const cacheBadge = $("badge-cache");
      cacheBadge.textContent = stats.cache_enabled
        ? "Cache: on · " + stats.cache.entries + " / " + stats.cache.capacity + " entries"
        : "Cache: off";
      cacheBadge.className = "badge " + (stats.cache_enabled ? "badge-soft" : "badge-warn");

      const provider = stats.provider;
      const latencies = provider.simulated_latency_ms;
      const providerBits = [
        provider.offline ? "Offline mode: deterministic mock answers, no API key." : "Real provider: " + provider.name + ".",
        "Small model: " + provider.small_model + (latencies ? " (simulated " + latencies.small + " ms)" : "") + ".",
        "Strong model: " + provider.strong_model + (latencies ? " (simulated " + latencies.strong + " ms)" : "") + ".",
        "Router: " + stats.router.backend + ", threshold " + Number(stats.router.threshold).toFixed(2) + " (" + stats.router.threshold_source + ").",
      ];
      $("provider-note").textContent = providerBits.join(" ");

      const prices = Object.entries(stats.pricing || {});
      if (prices.length) {
        $("pricing-note").textContent = "Assumed prices per 1M tokens: " +
          prices.map(([model, price]) => model + " $" + Number(price.input_per_million).toFixed(2) + " in / $" + Number(price.output_per_million).toFixed(2) + " out").join(" · ") +
          ". Savings are estimates, not invoices.";
      } else {
        $("pricing-note").textContent = "No prices are configured for these model names, so cost estimates are zero. Add entries to config/prices.json.";
      }
    } catch (error) {
      // Keep the previous totals visible if a background refresh fails.
    }
  }

  function statTile(label, value) {
    const tile = make("div", "stat-tile");
    tile.append(make("span", "stat-label", label));
    tile.append(make("span", "stat-value", value));
    return tile;
  }

  function renderLoading(prompt) {
    const region = $("response-region");
    region.replaceChildren();
    const empty = make("div", "empty-state");
    empty.append(make("strong", "", "Sending request..."));
    empty.append(make("p", "", prompt));
    region.append(empty);
  }

  function renderError(prompt, message) {
    const region = $("response-region");
    region.replaceChildren();
    const top = make("div", "response-top");
    top.append(make("span", "badge badge-warn", "REQUEST FAILED"));
    region.append(top);
    region.append(make("p", "response-question", "You asked: " + prompt));
    region.append(make("p", "explanation is-error", message));
  }

  function renderResponse(data, prompt, serverMs, clientMs) {
    const region = $("response-region");
    const router = data.router || {};
    const cacheHit = Boolean(router.cache_hit);
    const route = router.route || "unknown";
    region.replaceChildren();

    const top = make("div", "response-top");
    if (cacheHit) {
      top.append(make("span", "badge badge-hit", "CACHE HIT"));
    } else if (route === "passthrough") {
      top.append(make("span", "badge badge-bypass", "CACHE BYPASS"));
    } else {
      top.append(make("span", "badge badge-miss", "CACHE MISS"));
    }
    if (route === "cache") {
      top.append(make("span", "badge badge-cache", "served from cache"));
    } else if (route === "small") {
      top.append(make("span", "badge badge-small", "routed · small model"));
    } else if (route === "strong") {
      top.append(make("span", "badge badge-strong", "routed · strong model"));
    } else {
      top.append(make("span", "badge badge-bypass", "explicit model"));
    }
    if (router.domain) top.append(make("span", "badge", router.domain));
    if (router.difficulty) {
      const probability = Number(router.hard_probability).toFixed(2);
      top.append(make("span", "badge " + (router.difficulty === "hard" ? "badge-strong" : "badge-small"),
        router.difficulty + " · p=" + probability));
    }
    region.append(top);
    region.append(make("p", "response-question", "You asked: " + prompt));
    const content = data.choices && data.choices[0] && data.choices[0].message
      ? data.choices[0].message.content
      : "";
    region.append(make("pre", "answer", content));

    let explanationClass = "explanation";
    let explanation = "";
    if (cacheHit) {
      explanationClass += " is-cache";
      explanation = "Cache hit: cosine similarity " + Number(router.cache_similarity).toFixed(3) +
        " with an earlier prompt (age " + Number(router.cache_age_seconds).toFixed(1) + " s). No model was called, so this request cost $0. " +
        "The stored answer came from " + router.routed_model + ".";
    } else if (route === "passthrough") {
      explanation = "Explicit model " + router.routed_model + ": routing and cache were bypassed for this request.";
    } else {
      const isHard = router.difficulty === "hard";
      if (isHard) explanationClass += " is-strong";
      explanation = "Cache miss. Hard probability " + Number(router.hard_probability).toFixed(3) + " is " +
        (isHard ? "at or above" : "below") + " threshold " + Number(router.threshold).toFixed(2) +
        ", so the router chose the " + (isHard ? "strong" : "small") + " model (" + router.routed_model + ").";
    }
    region.append(make("p", explanationClass, explanation));

    const usage = data.usage || {};
    const grid = make("div", "stat-grid");
    grid.append(statTile("Server latency", fmtMs(serverMs)));
    grid.append(statTile("Est. cost", fmtUsd(router.estimated_cost_usd)));
    grid.append(statTile("Saved vs frontier", fmtUsd(router.cost_saved_usd)));
    grid.append(statTile("Routing overhead", fmtMs(router.routing_ms)));
    grid.append(statTile("Tokens in / out", (usage.prompt_tokens ?? "—") + " / " + (usage.completion_tokens ?? "—")));
    region.append(grid);

    region.append(make("p", "composer-hint",
      "client round trip: " + fmtMs(clientMs) + " · router backend: " + router.router_backend +
      " · threshold: " + (router.threshold ?? "n/a") + " · provider: " + router.provider + " · request " + data.id));
  }

  async function sendPrompt(rawPrompt) {
    const prompt = String(rawPrompt || "").trim();
    if (!prompt) {
      showToast("Type a prompt first.");
      return;
    }
    if (state.busy) return;
    $("prompt-input").value = prompt;
    setBusy(true);
    renderLoading(prompt);
    const started = performance.now();
    try {
      const autoModel = state.health && state.health.models ? state.health.models.auto : "auto";
      const body = {
        model: autoModel,
        messages: [{ role: "user", content: prompt }],
        temperature: 0,
      };
      const result = await api("/v1/chat/completions", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      }, true);
      const data = result.payload;
      const clientMs = performance.now() - started;
      const serverMs = Number(result.response.headers.get("x-router-latency-ms"));
      const latencyShown = Number.isFinite(serverMs) && serverMs > 0 ? serverMs : clientMs;
      renderResponse(data, prompt, latencyShown, clientMs);
      const router = data.router || {};
      if (router.cache_hit) {
        showToast("Cache hit: " + (router.cache_similarity || 0).toFixed(3) + " similarity, $0 model cost.");
      } else if (router.route === "strong") {
        showToast("Routed to the strong model (p=" + Number(router.hard_probability).toFixed(2) + ").");
      } else {
        showToast("Routed to the small model (p=" + Number(router.hard_probability).toFixed(2) + ").");
      }
      await loadStats();
    } catch (error) {
      renderError(prompt, error.message || "Something went wrong.");
      showToast("Request failed: " + (error.message || "unknown error"));
    } finally {
      setBusy(false);
    }
  }

  async function clearCache() {
    if (state.busy) return;
    try {
      await api("/admin/cache/clear", { method: "POST" });
      await loadStats();
      showToast("Cache cleared. The next request will miss.");
    } catch (error) {
      showToast("Could not clear the cache: " + (error.message || "unknown error"));
    }
  }

  function bindEvents() {
    $("send-button").addEventListener("click", () => sendPrompt($("prompt-input").value));
    $("prompt-input").addEventListener("keydown", (event) => {
      if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
        event.preventDefault();
        sendPrompt($("prompt-input").value);
      }
    });
    $("clear-cache").addEventListener("click", clearCache);
  }

  async function init() {
    buildSamples();
    bindEvents();
    await Promise.all([loadHealth(), loadStats()]);
    window.setInterval(loadStats, 5000);
  }

  init();
})();
