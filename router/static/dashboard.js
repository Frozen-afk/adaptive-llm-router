(function () {
  "use strict";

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
    return number >= 100 ? number.toFixed(1) + " ms" : number.toFixed(2) + " ms";
  }

  function fmtPct(value) {
    return (Number(value || 0) * 100).toFixed(1) + "%";
  }

  async function api(path, options) {
    const response = await fetch(path, options);
    let payload = null;
    try { payload = await response.json(); } catch (error) { payload = null; }
    if (!response.ok) {
      const message = payload && payload.error && payload.error.message
        ? payload.error.message
        : "Request failed with HTTP " + response.status;
      throw new Error(message);
    }
    return payload;
  }

  function emptyChart(container, text) {
    container.replaceChildren(make("p", "chart-empty", text));
  }

  function chartRow(label, count, maxCount, valueText, fillClass) {
    const row = make("div", "chart-row");
    const labelNode = make("span", "chart-label", label);
    labelNode.title = label;
    const track = make("div", "chart-track");
    const fill = make("div", "chart-fill" + (fillClass ? " " + fillClass : ""));
    fill.style.width = Math.max(3, Math.round((count / Math.max(1, maxCount)) * 100)) + "%";
    track.append(fill);
    row.append(labelNode, track, make("span", "chart-value", valueText));
    return row;
  }

  function renderRoutes(items) {
    const container = $("chart-routes");
    if (!items || !items.length) {
      emptyChart(container, "No requests logged yet. Open the live demo and click a sample prompt.");
      return;
    }
    const labels = { small: "Small model", strong: "Strong model", cache: "Cache hit", passthrough: "Explicit model" };
    const classes = { small: "", strong: "is-strong", cache: "is-cache", passthrough: "is-neutral" };
    const maxCount = Math.max(...items.map((item) => item.count));
    container.replaceChildren();
    items.forEach((item) => {
      container.append(chartRow(
        labels[item.route] || item.route,
        item.count,
        maxCount,
        item.count + " · avg " + fmtMs(item.avg_latency_ms),
        classes[item.route] || "is-neutral"
      ));
    });
  }

  function renderSimpleBars(containerId, items, labelKey, emptyText, fillClass) {
    const container = $(containerId);
    if (!items || !items.length) {
      emptyChart(container, emptyText);
      return;
    }
    const maxCount = Math.max(...items.map((item) => item.count));
    container.replaceChildren();
    items.forEach((item) => {
      container.append(chartRow(item[labelKey] || "unknown", item.count, maxCount, String(item.count) + " req", fillClass));
    });
  }

  function renderCost(stats) {
    const container = $("cost-compare");
    if (!stats.total_requests || !(stats.always_frontier_cost_usd > 0)) {
      container.replaceChildren(make("div", "chart-empty", "Cost comparison appears after the first request."));
      return;
    }
    const frontier = Number(stats.always_frontier_cost_usd);
    const actual = Number(stats.total_cost_usd);
    const actualWidth = Math.max(2, Math.min(100, (actual / frontier) * 100));
    container.replaceChildren();
    [
      ["Always-frontier baseline", frontier, 100, "is-frontier"],
      ["Actual spend (routed + cached)", actual, actualWidth, "is-actual"],
    ].forEach(([label, amount, width, className]) => {
      const line = make("div", "cost-line");
      const head = make("div", "cost-line-head");
      head.append(make("span", "", label));
      head.append(make("span", "", fmtUsd(amount)));
      const track = make("div", "cost-track");
      const fill = make("div", "cost-fill " + className);
      fill.style.width = width + "%";
      track.append(fill);
      line.append(head, track);
      container.append(line);
    });
    $("cost-note").textContent = "You spent " + fmtUsd(actual) + " instead of " + fmtUsd(frontier) + ", a saving of " +
      fmtUsd(stats.cost_saved_usd) + " (" + Number(stats.savings_pct || 0).toFixed(1) + "%). " +
      "Explicit-model requests count as zero savings; savings come from small-model routes and cache hits.";
  }

  function configItem(key, value) {
    const item = make("div", "config-item");
    item.append(make("span", "config-key", key));
    item.append(make("span", "config-val", value));
    return item;
  }

  function renderConfig(stats) {
    const container = $("config-grid");
    const provider = stats.provider || {};
    const router = stats.router || {};
    const cache = stats.cache || {};
    const models = stats.models || {};
    const latencies = provider.simulated_latency_ms;
    const prices = Object.entries(stats.pricing || {}).map(([model, price]) =>
      model + ": $" + Number(price.input_per_million).toFixed(2) + " in / $" + Number(price.output_per_million).toFixed(2) + " out"
    ).join(" · ");
    container.replaceChildren(
      configItem("Provider", provider.name + (provider.offline ? " (offline mock" + (latencies ? ", simulated " + latencies.small + " / " + latencies.strong + " ms" : "") + ")" : "")),
      configItem("Router", router.backend + " · threshold " + Number(router.threshold).toFixed(2) + " (" + router.threshold_source + ")"),
      configItem("Models", "small " + models.small + " · strong " + models.strong),
      configItem("Cache", (stats.cache_enabled ? "enabled" : "disabled") + " · " + Number(cache.threshold).toFixed(2) + " cosine threshold · " + cache.dim + " dims"),
      configItem("Cache state", cache.entries + " / " + cache.capacity + " entries · " + cache.hits + " hits · " + cache.evictions + " evictions · " + cache.expirations + " expiries"),
      configItem("Cache TTL", Number(cache.ttl_seconds).toFixed(0) + " seconds, LRU eviction"),
      configItem("Prices per 1M tokens", prices || "No prices configured"),
      configItem("Cost baseline", "Always strong model: " + models.strong)
    );
  }

  function cell(content, className) {
    const td = make("td", className || "");
    if (content instanceof Node) td.append(content); else td.textContent = content === null || content === undefined ? "—" : String(content);
    return td;
  }

  function routeBadge(route) {
    const map = {
      cache: ["badge badge-hit", "cache hit"],
      strong: ["badge badge-strong", "strong"],
      small: ["badge badge-small", "small"],
      passthrough: ["badge badge-bypass", "explicit"],
    };
    const [className, label] = map[route] || ["badge", route || "unknown"];
    return make("span", className, label);
  }

  function cacheBadge(row) {
    if (row.cache_hit) return make("span", "badge badge-hit", "HIT");
    if (row.route === "passthrough") return make("span", "badge badge-bypass", "BYPASS");
    return make("span", "badge badge-miss", "MISS");
  }

  function renderRecent(rows) {
    const body = $("recent-body");
    body.replaceChildren();
    if (!rows || !rows.length) {
      const tr = make("tr");
      const td = make("td", "td-empty", "No requests logged yet. Open the live demo and click a sample prompt.");
      td.colSpan = 11;
      tr.append(td);
      body.append(tr);
      return;
    }
    rows.forEach((row) => {
      const tr = make("tr");
      const time = row.created_at ? new Date(row.created_at * 1000).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" }) : "—";
      const routing = row.route === "passthrough" ? "—" : fmtMs(row.routing_ms);
      const difficulty = row.difficulty
        ? row.difficulty + (row.hard_probability !== null && row.hard_probability !== undefined ? " · " + Number(row.hard_probability).toFixed(2) : "")
        : "—";
      tr.append(
        cell(time),
        cell(routeBadge(row.route)),
        cell(row.routed_model),
        cell(cacheBadge(row)),
        cell(difficulty),
        cell(row.domain || "—"),
        cell(routing, "num"),
        cell(fmtMs(row.latency_ms), "num"),
        cell(row.prompt_tokens + " / " + row.completion_tokens, "num"),
        cell(fmtUsd(row.cost_usd), "num"),
        cell(fmtUsd(row.cost_saved_usd), "num")
      );
      body.append(tr);
    });
  }

  function render(stats) {
    $("kpi-total").textContent = String(stats.total_requests);
    if (stats.total_requests) {
      $("kpi-total-sub").textContent = stats.auto_requests + " auto-routed · " + stats.passthrough_requests + " explicit-model requests";
    } else {
      $("kpi-total-sub").textContent = "No requests yet";
    }

    $("kpi-cache").textContent = fmtPct(stats.cache_hit_rate);
    $("kpi-cache-sub").textContent = stats.cache_hits + (stats.cache_hits === 1 ? " hit / " : " hits / ") + stats.auto_requests + " auto-routed requests";

    $("kpi-saved").textContent = fmtUsd(stats.cost_saved_usd);
    $("kpi-saved-sub").textContent = stats.total_requests
      ? Number(stats.savings_pct || 0).toFixed(1) + "% of the always-frontier baseline"
      : "Against an always-frontier baseline";

    $("kpi-spend").textContent = fmtUsd(stats.total_cost_usd);
    $("kpi-spend-sub").textContent = "Always-frontier baseline: " + fmtUsd(stats.always_frontier_cost_usd);

    $("kpi-routing").textContent = fmtMs(stats.routing_p50_ms);
    $("kpi-routing-sub").textContent = "p95: " + fmtMs(stats.routing_p95_ms) + " · cache lookup + classifier";
    $("kpi-latency").textContent = fmtMs(stats.latency_p50_ms);
    $("kpi-latency-sub").textContent = "p95: " + fmtMs(stats.latency_p95_ms) + " · server-side request time";

    const provider = stats.provider || {};
    const router = stats.router || {};
    $("badge-system").textContent = "Provider: " + provider.name + (provider.offline ? " (offline mock)" : "") +
      " · Router: " + router.backend + " · threshold " + Number(router.threshold).toFixed(2);

    renderRoutes(stats.by_route);
    renderSimpleBars("chart-models", stats.by_model, "model", "No model data yet.", "");
    renderSimpleBars("chart-domains", stats.by_domain, "domain", "No domain data yet.", "is-neutral");
    renderCost(stats);
    renderConfig(stats);
    renderRecent(stats.recent);
  }

  async function loadStats() {
    try {
      const stats = await api("/stats");
      render(stats);
      $("live-dot").classList.remove("is-off");
      $("refresh-status").textContent = "Live · updated " + new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
    } catch (error) {
      $("live-dot").classList.add("is-off");
      $("refresh-status").textContent = "Refresh failed; retrying...";
    }
  }

  async function manualRefresh() {
    $("refresh-button").disabled = true;
    $("refresh-status").textContent = "Refreshing...";
    await loadStats();
    $("refresh-button").disabled = false;
  }

  function init() {
    $("refresh-button").addEventListener("click", manualRefresh);
    loadStats();
    window.setInterval(() => {
      if (!document.hidden) loadStats();
    }, 3000);
  }

  init();
})();
