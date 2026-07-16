/* Minimal canvas charts: time-series line/area with crosshair tooltip,
   and a win/loss bar chart. No external libraries. */
(function () {
  "use strict";

  const CSS = getComputedStyle(document.documentElement);
  const C = (name) => CSS.getPropertyValue(name).trim();

  const tooltip = document.createElement("div");
  tooltip.className = "viz-tooltip";
  document.body.appendChild(tooltip);

  function niceTicks(min, max, count) {
    if (!isFinite(min) || !isFinite(max)) return [];
    if (min === max) { min -= 1; max += 1; }
    const span = max - min;
    const step0 = span / Math.max(count, 1);
    const mag = Math.pow(10, Math.floor(Math.log10(step0)));
    let step = mag;
    for (const m of [1, 2, 2.5, 5, 10]) if (step0 <= m * mag) { step = m * mag; break; }
    const ticks = [];
    for (let v = Math.ceil(min / step) * step; v <= max + 1e-9; v += step) ticks.push(v);
    return ticks;
  }

  function fmtTime(d, spanMs) {
    const p = (n) => String(n).padStart(2, "0");
    if (spanMs > 90 * 86400e3) return `${d.getFullYear()}-${p(d.getMonth() + 1)}`;
    if (spanMs > 3 * 86400e3) return `${p(d.getMonth() + 1)}-${p(d.getDate())}`;
    return `${p(d.getMonth() + 1)}-${p(d.getDate())} ${p(d.getHours())}:00`;
  }

  function setupCanvas(canvas) {
    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.parentElement.getBoundingClientRect();
    canvas.width = Math.max(1, rect.width * dpr);
    canvas.height = Math.max(1, rect.height * dpr);
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx, w: rect.width, h: rect.height };
  }

  /* points: [{t: Date, v: number}] */
  window.timeChart = function (canvas, opts) {
    opts = Object.assign({ color: C("--series-1"), fill: false, format: (v) => v.toFixed(2), label: "value" }, opts);
    let points = [];
    let layout = null;

    function render() {
      const { ctx, w, h } = setupCanvas(canvas);
      ctx.clearRect(0, 0, w, h);
      if (points.length < 2) {
        ctx.fillStyle = C("--muted"); ctx.font = "12px system-ui";
        ctx.textAlign = "center";
        ctx.fillText("no data yet", w / 2, h / 2);
        layout = null;
        return;
      }
      const padL = 56, padR = 10, padT = 10, padB = 22;
      const x0 = padL, x1 = w - padR, y0 = padT, y1 = h - padB;
      const t0 = points[0].t.getTime(), t1 = points[points.length - 1].t.getTime();
      let vmin = Infinity, vmax = -Infinity;
      for (const p of points) { if (p.v < vmin) vmin = p.v; if (p.v > vmax) vmax = p.v; }
      const vpad = (vmax - vmin) * 0.08 || Math.abs(vmax) * 0.01 || 1;
      vmin -= vpad; vmax += vpad;
      if (opts.zeroBased) vmax = Math.max(vmax, 0);

      const X = (t) => x0 + ((t - t0) / Math.max(t1 - t0, 1)) * (x1 - x0);
      const Y = (v) => y1 - ((v - vmin) / (vmax - vmin)) * (y1 - y0);

      // gridlines + y labels
      ctx.font = "11px system-ui"; ctx.textAlign = "right"; ctx.textBaseline = "middle";
      for (const tick of niceTicks(vmin, vmax, 4)) {
        const y = Y(tick);
        if (y < y0 - 1 || y > y1 + 1) continue;
        ctx.strokeStyle = C("--grid"); ctx.lineWidth = 1;
        ctx.beginPath(); ctx.moveTo(x0, y); ctx.lineTo(x1, y); ctx.stroke();
        ctx.fillStyle = C("--muted");
        ctx.fillText(opts.format(tick), x0 - 8, y);
      }
      // x labels
      ctx.textAlign = "center"; ctx.textBaseline = "top";
      const nx = Math.max(2, Math.floor((x1 - x0) / 130));
      for (let i = 0; i <= nx; i++) {
        const t = t0 + ((t1 - t0) * i) / nx;
        ctx.fillStyle = C("--muted");
        ctx.fillText(fmtTime(new Date(t), t1 - t0), X(t), y1 + 6);
      }
      // baseline
      ctx.strokeStyle = C("--baseline");
      ctx.beginPath(); ctx.moveTo(x0, y1); ctx.lineTo(x1, y1); ctx.stroke();

      // area fill
      if (opts.fill) {
        ctx.beginPath();
        ctx.moveTo(X(points[0].t.getTime()), Y(points[0].v));
        for (const p of points) ctx.lineTo(X(p.t.getTime()), Y(p.v));
        const yBase = opts.zeroBased ? Math.min(Y(0), y1) : y1;
        ctx.lineTo(X(t1), yBase); ctx.lineTo(X(t0), yBase); ctx.closePath();
        ctx.globalAlpha = 0.18; ctx.fillStyle = opts.color; ctx.fill(); ctx.globalAlpha = 1;
      }
      // line
      ctx.strokeStyle = opts.color; ctx.lineWidth = 2; ctx.lineJoin = "round";
      ctx.beginPath();
      ctx.moveTo(X(points[0].t.getTime()), Y(points[0].v));
      for (const p of points) ctx.lineTo(X(p.t.getTime()), Y(p.v));
      ctx.stroke();

      layout = { X, Y, x0, x1, y0, y1, t0, t1 };
    }

    function onMove(ev) {
      if (!layout || points.length < 2) return;
      const rect = canvas.getBoundingClientRect();
      const mx = ev.clientX - rect.left;
      if (mx < layout.x0 || mx > layout.x1) { tooltip.style.display = "none"; render(); return; }
      // nearest point by time
      const t = layout.t0 + ((mx - layout.x0) / (layout.x1 - layout.x0)) * (layout.t1 - layout.t0);
      let lo = 0, hi = points.length - 1;
      while (hi - lo > 1) { const mid = (lo + hi) >> 1; (points[mid].t.getTime() < t) ? lo = mid : hi = mid; }
      const p = (t - points[lo].t.getTime() < points[hi].t.getTime() - t) ? points[lo] : points[hi];

      render();
      const { ctx } = { ctx: canvas.getContext("2d") };
      const px = layout.X(p.t.getTime()), py = layout.Y(p.v);
      ctx.strokeStyle = C("--baseline"); ctx.setLineDash([3, 3]);
      ctx.beginPath(); ctx.moveTo(px, layout.y0); ctx.lineTo(px, layout.y1); ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = opts.color;
      ctx.beginPath(); ctx.arc(px, py, 4, 0, Math.PI * 2); ctx.fill();
      ctx.strokeStyle = C("--surface"); ctx.lineWidth = 2; ctx.stroke();

      tooltip.innerHTML = `<div class="tt-time">${p.t.toLocaleString()}</div><div>${opts.label}: <b>${opts.format(p.v)}</b></div>`;
      tooltip.style.display = "block";
      tooltip.style.left = Math.min(ev.clientX + 14, window.innerWidth - 180) + "px";
      tooltip.style.top = (ev.clientY - 10) + "px";
    }

    canvas.addEventListener("mousemove", onMove);
    canvas.addEventListener("mouseleave", () => { tooltip.style.display = "none"; render(); });
    new ResizeObserver(render).observe(canvas.parentElement);

    return {
      setData(pts) { points = pts; render(); },
    };
  };

  /* bars: [{label, v}] — win/loss bars around a zero baseline */
  window.pnlBars = function (canvas, opts) {
    opts = Object.assign({ format: (v) => v.toFixed(2) }, opts);
    let bars = [];
    let layout = null;

    function render() {
      const { ctx, w, h } = setupCanvas(canvas);
      ctx.clearRect(0, 0, w, h);
      if (!bars.length) {
        ctx.fillStyle = C("--muted"); ctx.font = "12px system-ui"; ctx.textAlign = "center";
        ctx.fillText("no closed trades yet", w / 2, h / 2);
        layout = null; return;
      }
      const padL = 56, padR = 10, padT = 10, padB = 16;
      const x0 = padL, x1 = w - padR, y0 = padT, y1 = h - padB;
      let vmin = 0, vmax = 0;
      for (const b of bars) { vmin = Math.min(vmin, b.v); vmax = Math.max(vmax, b.v); }
      const vpad = (vmax - vmin) * 0.1 || 1; vmin -= vpad; vmax += vpad;
      const Y = (v) => y1 - ((v - vmin) / (vmax - vmin)) * (y1 - y0);

      ctx.font = "11px system-ui"; ctx.textAlign = "right"; ctx.textBaseline = "middle";
      for (const tick of niceTicks(vmin, vmax, 4)) {
        const y = Y(tick);
        ctx.strokeStyle = C("--grid"); ctx.beginPath(); ctx.moveTo(x0, y); ctx.lineTo(x1, y); ctx.stroke();
        ctx.fillStyle = C("--muted"); ctx.fillText(opts.format(tick), x0 - 8, y);
      }
      const zero = Y(0);
      ctx.strokeStyle = C("--baseline"); ctx.beginPath(); ctx.moveTo(x0, zero); ctx.lineTo(x1, zero); ctx.stroke();

      const slot = (x1 - x0) / bars.length;
      const bw = Math.max(2, Math.min(slot - 2, 26)); // 2px surface gap between bars
      layout = { Y, x0, slot, bw, zero };
      bars.forEach((b, i) => {
        const x = x0 + i * slot + (slot - bw) / 2;
        const y = Y(b.v);
        ctx.fillStyle = b.v >= 0 ? C("--good") : C("--critical");
        const top = Math.min(y, zero), bh = Math.max(Math.abs(y - zero), 1);
        const r = Math.min(4, bw / 2, bh);
        // rounded end away from the baseline, flat at the baseline
        ctx.beginPath();
        if (b.v >= 0) {
          ctx.moveTo(x, top + r); ctx.arcTo(x, top, x + bw, top, r); ctx.arcTo(x + bw, top, x + bw, top + r, r);
          ctx.lineTo(x + bw, zero); ctx.lineTo(x, zero);
        } else {
          ctx.moveTo(x, zero); ctx.lineTo(x + bw, zero); ctx.lineTo(x + bw, top + bh - r);
          ctx.arcTo(x + bw, top + bh, x + bw - r, top + bh, r); ctx.arcTo(x, top + bh, x, top + bh - r, r);
        }
        ctx.closePath(); ctx.fill();
      });
    }

    function onMove(ev) {
      if (!layout || !bars.length) return;
      const rect = canvas.getBoundingClientRect();
      const i = Math.floor((ev.clientX - rect.left - layout.x0) / layout.slot);
      if (i < 0 || i >= bars.length) { tooltip.style.display = "none"; return; }
      const b = bars[i];
      tooltip.innerHTML = `<div class="tt-time">${b.label}</div><div>P/L: <b>${opts.format(b.v)}</b></div>`;
      tooltip.style.display = "block";
      tooltip.style.left = Math.min(ev.clientX + 14, window.innerWidth - 180) + "px";
      tooltip.style.top = (ev.clientY - 10) + "px";
    }

    canvas.addEventListener("mousemove", onMove);
    canvas.addEventListener("mouseleave", () => { tooltip.style.display = "none"; });
    new ResizeObserver(render).observe(canvas.parentElement);

    return { setData(bs) { bars = bs; render(); } };
  };
})();
