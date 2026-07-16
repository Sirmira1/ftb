/* QuantBot dashboard logic. Talks to the local FastAPI backend only. */
(function () {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const fmtUsd = (v) => (v == null ? "—" : v.toLocaleString("en-US", { style: "currency", currency: "USD" }));
  const fmtNum = (v, d = 2) => (v == null ? "—" : Number(v).toFixed(d));
  const fmtPct = (v, d = 1) => (v == null ? "—" : (v * 100).toFixed(d) + "%");
  const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

  // ---------------- API ----------------
  async function api(path, opts = {}) {
    const headers = Object.assign({ "Content-Type": "application/json" }, opts.headers || {});
    const token = localStorage.getItem("qb_token");
    if (token) headers["X-API-Key"] = token;
    const res = await fetch(path, Object.assign({}, opts, { headers }));
    if (res.status === 401) {
      showBanner("API token required. Click the ⚿ button and paste the QB_API_TOKEN value from your .env file.");
      throw new Error("unauthorized");
    }
    if (!res.ok) {
      let msg = res.statusText;
      try { msg = (await res.json()).detail || msg; } catch (e) { /* keep statusText */ }
      throw new Error(msg);
    }
    return res.json();
  }

  function showBanner(text) { const b = $("banner"); b.textContent = text; b.hidden = false; }
  function hideBanner() { $("banner").hidden = true; }

  $("btn-token").onclick = () => {
    const t = prompt("Paste your QB_API_TOKEN (stored only in this browser):",
      localStorage.getItem("qb_token") || "");
    if (t !== null) { localStorage.setItem("qb_token", t.trim()); hideBanner(); refreshStatus(); }
  };

  // ---------------- charts ----------------
  const equityChart = timeChart($("chart-equity"), { label: "equity", format: (v) => "$" + v.toFixed(0), fill: true });
  const ddChart = timeChart($("chart-drawdown"), {
    label: "drawdown", color: getComputedStyle(document.documentElement).getPropertyValue("--dd-red").trim(),
    fill: true, zeroBased: true, format: (v) => (v * 100).toFixed(1) + "%",
  });
  const pnlChart = pnlBars($("chart-pnl"), { format: (v) => "$" + v.toFixed(0) });
  const btEquityChart = timeChart($("chart-bt-equity"), { label: "equity", format: (v) => "$" + v.toFixed(0), fill: true });
  const btDdChart = timeChart($("chart-bt-dd"), {
    label: "drawdown", color: getComputedStyle(document.documentElement).getPropertyValue("--dd-red").trim(),
    fill: true, zeroBased: true, format: (v) => (v * 100).toFixed(1) + "%",
  });

  // ---------------- tabs ----------------
  const loaders = { overview: loadOverview, markets: loadMarkets, trades: loadTrades, backtest: initBacktest, risk: loadRisk };
  document.querySelectorAll(".tab").forEach((tab) => {
    tab.onclick = () => {
      document.querySelectorAll(".tab").forEach((t) => t.classList.remove("active"));
      tab.classList.add("active");
      document.querySelectorAll(".page").forEach((p) => (p.hidden = true));
      const page = tab.dataset.page;
      $("page-" + page).hidden = false;
      loaders[page]().catch(console.error);
    };
  });

  // ---------------- status / header ----------------
  let running = false;
  async function refreshStatus() {
    try {
      const s = await api("/api/status");
      hideBanner();
      $("version").textContent = s.version;
      running = s.bot_running;
      $("bot-dot").className = "dot " + (running ? "dot-on" : "dot-off");
      $("bot-chip").innerHTML = `<span class="dot ${running ? "dot-on" : "dot-off"}" id="bot-dot"></span> bot ${running ? "running" : "stopped"}`;
      $("btn-start").hidden = running;
      $("btn-stop").hidden = !running;
      if (s.warning) showBanner(s.warning);
      const acct = s.account;
      if (acct) {
        $("risk-chip").textContent = "risk: " + acct.risk.state;
        $("risk-chip").style.color = acct.risk.state === "active" ? "" : "var(--warning)";
        renderAccount(acct);
      }
      $("t-bot").textContent = running ? "running" : "stopped";
      $("t-bot-sub").textContent = s.last_step ? `last scan ${new Date(s.last_step.ts + "Z").toLocaleTimeString()}` :
        (s.last_error ? "error — see logs" : "start it from the header");
      return s;
    } catch (e) {
      if (e.message !== "unauthorized") showBanner("Cannot reach the QuantBot API: " + e.message);
      return null;
    }
  }

  $("btn-start").onclick = async () => {
    $("btn-start").disabled = true;
    try {
      await api("/api/bot/start", { method: "POST", body: JSON.stringify({ poll_seconds: 300 }) });
      await refreshStatus();
    } catch (e) { alert("Start failed: " + e.message); }
    $("btn-start").disabled = false;
  };
  $("btn-stop").onclick = async () => {
    $("btn-stop").disabled = true;
    try { await api("/api/bot/stop", { method: "POST" }); await refreshStatus(); }
    catch (e) { alert("Stop failed: " + e.message); }
    $("btn-stop").disabled = false;
  };

  // ---------------- overview ----------------
  function renderAccount(acct) {
    $("t-equity").textContent = fmtUsd(acct.equity);
    $("t-equity-sub").textContent = `cash ${fmtUsd(acct.cash)}`;
    const d = acct.daily_pnl;
    $("t-daily").textContent = (d >= 0 ? "+" : "") + fmtUsd(d).replace("$-", "-$");
    $("t-daily").className = "tile-value " + (d > 0 ? "pos" : d < 0 ? "neg" : "");
    $("t-daily-sub").textContent = fmtNum(acct.daily_pnl_pct, 2) + "% today";
    $("t-positions").textContent = acct.open_positions.length;
    $("t-risk").textContent = acct.risk.state.replace(/_/g, " ");
    $("t-risk").className = "tile-value " + (acct.risk.state === "active" ? "" : "warn-text");
    $("t-risk-sub").textContent = `per-trade risk ${fmtPct(acct.risk.current_risk_fraction, 2)}`;

    const tbody = $("tbl-positions").querySelector("tbody");
    tbody.innerHTML = "";
    for (const p of acct.open_positions) {
      const tr = document.createElement("tr");
      tr.innerHTML = `
        <td><b>${esc(p.symbol)}</b></td>
        <td class="${p.direction === 1 ? "side-long" : "side-short"}">${p.direction === 1 ? "LONG" : "SHORT"}</td>
        <td>${esc(p.strategy)}</td>
        <td class="num">${fmtNum(p.qty, 4)}</td>
        <td class="num">${fmtNum(p.entry_price, 5)}</td>
        <td class="num">${fmtNum(p.stop_loss, 5)}</td>
        <td class="num">${fmtNum(p.take_profit, 5)}</td>
        <td class="num ${p.unrealized >= 0 ? "pos" : "neg"}">${fmtUsd(p.unrealized)}</td>
        <td class="num">${p.bars_held}/${p.max_holding_bars} bars</td>`;
      tbody.appendChild(tr);
    }
    $("positions-empty").hidden = acct.open_positions.length > 0;
  }

  async function loadOverview() {
    const s = await refreshStatus();
    try {
      const eq = await api("/api/equity");
      const pts = eq.points.map((p) => ({ t: new Date(p.ts + "Z"), v: p.equity }));
      equityChart.setData(pts);
      ddChart.setData(eq.points.map((p) => ({ t: new Date(p.ts + "Z"), v: -Math.abs(p.drawdown) })));
      $("equity-meta").textContent = pts.length ? `${pts.length} snapshots (run #${eq.run_id})` : "";
    } catch (e) { console.warn(e); }
    if (!s || !s.account) $("positions-empty").hidden = false;
  }

  // ---------------- markets ----------------
  async function loadMarkets() {
    const tbody = $("tbl-scan").querySelector("tbody");
    $("scan-empty").hidden = false; $("scan-empty").textContent = "Scanning markets…";
    tbody.innerHTML = "";
    try {
      const rows = await api("/api/scan");
      $("scan-empty").hidden = true;
      for (const r of rows) {
        const tr = document.createElement("tr");
        if (r.error) {
          tr.innerHTML = `<td><b>${esc(r.symbol)}</b></td><td colspan="7" class="muted">data error: ${esc(r.error)}</td>`;
        } else {
          const sig = r.signal;
          const sigCell = sig
            ? `<span class="badge ${sig.direction === "long" ? "badge-good" : "badge-crit"}">${sig.direction.toUpperCase()} · ${esc(sig.strategy)} · R:R ${sig.risk_reward}</span>`
            : '<span class="badge badge-mut">no signal</span>';
          tr.innerHTML = `
            <td><b>${esc(r.symbol)}</b></td>
            <td class="muted">${esc(r.description || "")}</td>
            <td>${esc(r.regime || "—")}</td>
            <td class="num">${fmtNum(r.adx, 1)}</td>
            <td class="num">${r.volatility_percentile != null ? fmtPct(r.volatility_percentile, 0) : "—"}</td>
            <td class="muted">${esc(r.preferred_strategy || "—")}</td>
            <td>${sigCell}</td>
            <td class="num">${fmtNum(r.score, 3)}</td>`;
          if (sig) {
            tr.className = "clickable";
            tr.onclick = () => {
              $("scan-detail").hidden = false;
              $("scan-detail-title").textContent = `${r.symbol} ${sig.direction.toUpperCase()} — why?`;
              $("scan-detail-reasons").innerHTML = sig.reasons.map((x) => `<li>${esc(x)}</li>`).join("");
            };
          }
        }
        tbody.appendChild(tr);
      }
    } catch (e) {
      $("scan-empty").textContent = "Scan failed: " + e.message;
    }
  }
  $("btn-rescan").onclick = loadMarkets;

  // ---------------- trades ----------------
  function tradeRow(t, idx, cols) {
    const tr = document.createElement("tr");
    tr.className = "clickable";
    tr.innerHTML = cols;
    tr.onclick = () => {
      const next = tr.nextElementSibling;
      if (next && next.classList.contains("detail-row")) { next.remove(); return; }
      const dr = document.createElement("tr");
      dr.className = "detail-row";
      dr.innerHTML = `<td colspan="10"><b>Why this trade?</b><ul class="reasons">${
        (t.reasons || []).map((x) => `<li>${esc(x)}</li>`).join("") || "<li>(no explanation recorded)</li>"
      }</ul></td>`;
      tr.after(dr);
    };
    return tr;
  }

  async function loadTrades() {
    const tbody = $("tbl-trades").querySelector("tbody");
    tbody.innerHTML = "";
    const trades = await api("/api/trades?limit=200");
    $("trades-empty").hidden = trades.length > 0;
    trades.forEach((t, i) => {
      const closed = t.pnl != null;
      const r = t.risk_amount > 0 && closed ? t.pnl / t.risk_amount : null;
      tbody.appendChild(tradeRow(t, i, `
        <td class="muted">${t.id}</td>
        <td class="muted">${t.entry_time ? new Date(t.entry_time + "Z").toLocaleString() : "—"}</td>
        <td><b>${esc(t.symbol)}</b></td>
        <td class="${t.direction === 1 ? "side-long" : "side-short"}">${t.direction === 1 ? "LONG" : "SHORT"}</td>
        <td>${esc(t.strategy)}</td>
        <td class="num">${fmtNum(t.entry_price, 5)}</td>
        <td class="num">${closed ? fmtNum(t.exit_price, 5) : '<span class="badge badge-info">open</span>'}</td>
        <td class="muted">${esc(t.exit_reason || "—")}</td>
        <td class="num ${closed ? (t.pnl >= 0 ? "pos" : "neg") : ""}">${closed ? fmtUsd(t.pnl) : "—"}</td>
        <td class="num">${r != null ? (r >= 0 ? "+" : "") + r.toFixed(2) + "R" : "—"}</td>`));
    });
    const closed = trades.filter((t) => t.pnl != null).slice(0, 60).reverse();
    pnlChart.setData(closed.map((t) => ({ label: `#${t.id} ${t.symbol} ${t.strategy}`, v: t.pnl })));
  }

  // ---------------- backtest ----------------
  let btInit = false;
  async function initBacktest() {
    if (btInit) return;
    btInit = true;
    const strategies = await api("/api/strategies").catch(() => []);
    $("bt-strategy").innerHTML = strategies.map((s) =>
      `<option value="${esc(s.name)}" title="${esc(s.description)}">${esc(s.name)}</option>`).join("");
    const status = await api("/api/status").catch(() => null);
    const symbols = status ? status.symbols : ["XAUUSD", "EURUSD", "GBPUSD", "USDJPY", "BTCUSD", "SPY"];
    $("bt-symbol").innerHTML = symbols.map((s) => `<option>${esc(s)}</option>`).join("");
  }

  $("bt-form").onsubmit = async (ev) => {
    ev.preventDefault();
    const btn = $("bt-run");
    btn.disabled = true;
    $("bt-status").textContent = "Running backtest (realistic fills, next-bar execution)…";
    try {
      const res = await api("/api/backtest", {
        method: "POST",
        body: JSON.stringify({
          symbol: $("bt-symbol").value, strategy: $("bt-strategy").value,
          bars: parseInt($("bt-bars").value, 10),
          provider: $("bt-provider").value || null,
        }),
      });
      renderBacktest(res);
      $("bt-status").textContent = "";
    } catch (e) {
      $("bt-status").textContent = "Failed: " + e.message;
    }
    btn.disabled = false;
  };

  function metricTile(label, value, cls = "", sub = "") {
    return `<div class="tile"><div class="tile-label">${label}</div>
      <div class="tile-value ${cls}">${value}</div><div class="tile-sub">${sub}</div></div>`;
  }

  function renderBacktest(res) {
    $("bt-results").hidden = false;
    const m = res.metrics;
    const inf = (v) => (v == null ? "∞" : fmtNum(v, 2));
    $("bt-tiles").innerHTML =
      metricTile("Total return", fmtPct(m.total_return, 1), m.total_return >= 0 ? "pos" : "neg", `CAGR ${fmtPct(m.cagr, 1)}`) +
      metricTile("Max drawdown", fmtPct(m.max_drawdown, 1), m.max_drawdown > 0.08 ? "neg" : "", `recovery ${fmtNum(m.longest_recovery_days, 0)} d`) +
      metricTile("Sharpe", fmtNum(m.sharpe, 2), "", `Sortino ${inf(m.sortino)}`) +
      metricTile("Win rate", fmtPct(m.win_rate, 0), "", `${m.num_trades} trades`) +
      metricTile("Profit factor", inf(m.profit_factor), "", `avg R ${fmtNum(m.avg_r_multiple, 2)}`) +
      metricTile("Risk of ruin", m.risk_of_ruin_50pct == null ? "n/a" : fmtPct(m.risk_of_ruin_50pct, 1),
        m.risk_of_ruin_50pct > 0.05 ? "neg" : "pos", "P(-50%) in 500 trades") +
      metricTile("Costs paid", fmtUsd(m.total_fees), "", `${m.rejected_signals} signals rejected by risk`);
    $("bt-range").textContent = `${res.start} → ${res.end} (${res.bars} bars)`;
    btEquityChart.setData(res.equity.map((p) => ({ t: new Date(p.ts), v: p.equity })));
    btDdChart.setData(res.equity.map((p) => ({ t: new Date(p.ts), v: -Math.abs(p.drawdown) })));

    const tbody = $("tbl-bt-trades").querySelector("tbody");
    tbody.innerHTML = "";
    res.trades.slice().reverse().forEach((t, i) => {
      tbody.appendChild(tradeRow(t, i, `
        <td class="muted">${res.trades.length - i}</td>
        <td class="muted">${esc(t.entry_time)}</td>
        <td class="${t.direction === 1 ? "side-long" : "side-short"}">${t.direction === 1 ? "LONG" : "SHORT"}</td>
        <td>${esc(t.strategy)}</td>
        <td class="num">${fmtNum(t.entry_price, 5)}</td>
        <td class="num">${fmtNum(t.exit_price, 5)}</td>
        <td class="muted">${esc(t.exit_reason)}</td>
        <td class="num ${t.pnl >= 0 ? "pos" : "neg"}">${fmtUsd(t.pnl)}</td>
        <td class="num">${(t.r_multiple >= 0 ? "+" : "") + fmtNum(t.r_multiple, 2)}R</td>`));
    });
  }

  // ---------------- risk ----------------
  async function loadRisk() {
    const limits = await api("/api/risk/limits");
    const rows = [
      ["Risk per trade (base)", fmtPct(limits.risk_per_trade, 2)],
      ["Risk per trade (hard cap)", fmtPct(limits.max_risk_per_trade, 2)],
      ["Daily loss limit → halt", fmtPct(limits.daily_loss_limit, 0)],
      ["Max drawdown → suspend", fmtPct(limits.max_drawdown, 0)],
      ["Max open positions", limits.max_open_positions],
      ["Max total open risk", fmtPct(limits.max_total_open_risk, 1)],
      ["Losing streak → halve risk", limits.losing_streak_threshold + " losses"],
      ["Minimum risk/reward", fmtNum(limits.min_risk_reward, 1) + ":1"],
    ];
    $("tbl-limits").querySelector("tbody").innerHTML =
      rows.map(([k, v]) => `<tr><td class="muted">${k}</td><td class="num"><b>${v}</b></td></tr>`).join("");

    const events = await api("/api/risk/events?limit=100");
    const tbody = $("tbl-risk-events").querySelector("tbody");
    tbody.innerHTML = "";
    $("risk-empty").hidden = events.length > 0;
    for (const e of events) {
      const badge = e.severity === "critical" ? "badge-crit" : e.severity === "warning" ? "badge-warn" : "badge-info";
      const tr = document.createElement("tr");
      tr.innerHTML = `<td class="muted">${new Date(e.ts + "Z").toLocaleString()}</td>
        <td><span class="badge ${badge}">${esc(e.severity)}</span></td>
        <td>${esc(e.type)}</td><td style="white-space:normal">${esc(e.message)}</td>`;
      tbody.appendChild(tr);
    }

    const status = await api("/api/status").catch(() => null);
    $("btn-reset-suspension").hidden =
      !(status && status.account && status.account.risk.state === "suspended_drawdown");

    await loadReadiness();
  }

  async function loadReadiness() {
    try {
      const r = await api("/api/readiness");
      $("readiness-verdict").innerHTML = r.ready_for_live
        ? '<span class="check-pass">READY for live consideration</span>'
        : '<span class="check-fail">NOT READY for live trading</span>';
      $("tbl-readiness").querySelector("tbody").innerHTML = r.checks.map((c) => `
        <tr><td>${c.passed ? '<span class="check-pass">✓</span>' : '<span class="check-fail">✗</span>'}</td>
        <td>${esc(c.name)}</td><td class="num">${esc(c.actual)}</td><td class="num muted">${esc(c.required)}</td></tr>`).join("");
      $("readiness-reco").textContent = r.recommendation;
    } catch (e) {
      $("readiness-reco").textContent = "Readiness evaluation failed: " + e.message;
    }
  }
  $("btn-readiness").onclick = loadReadiness;

  $("btn-reset-suspension").onclick = async () => {
    const actor = prompt("Type your name to confirm you reviewed the drawdown and accept resuming:");
    if (!actor) return;
    try {
      await api("/api/risk/reset-suspension", { method: "POST", body: JSON.stringify({ actor }) });
      await loadRisk(); await refreshStatus();
    } catch (e) { alert(e.message); }
  };

  // ---------------- boot ----------------
  loadOverview().catch(console.error);
  setInterval(() => {
    refreshStatus().catch(() => {});
    if (!$("page-overview").hidden) loadOverview().catch(() => {});
  }, 15000);
})();
