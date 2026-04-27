"""Dashboard view-model builder and HTML endpoint.

The dashboard HTML is served from this module for now.  A future phase
will move it into templates/ and static/ for XSS hardening.
"""

from __future__ import annotations

import html
import json
import logging
from typing import Any, Dict

from fastapi import APIRouter, Query, Request as FastAPIRequest
from fastapi.responses import HTMLResponse, JSONResponse

from app.metrics import DashboardQueryService

router = APIRouter()
logger = logging.getLogger("ollama-router.dashboard")


# ---------------------------------------------------------------------------
# Metrics JSON API
# ---------------------------------------------------------------------------

@router.get("/api/dashboard/metrics")
async def api_dashboard_metrics(
    request: FastAPIRequest,
    window_minutes: int = Query(default=60, ge=1, le=10080),
):
    metrics = getattr(request.app.state, "metrics", None)
    if not metrics or not metrics.db_enabled:
        return JSONResponse(status_code=400, content={"error": "ROUTER_METRICS_DB_ENABLED=0"})

    query_svc = DashboardQueryService(
        db_path=metrics.db_path,
        db_timeout=metrics.db_timeout,
    )
    try:
        payload = query_svc.get_metrics(window_minutes=window_minutes)

        # Add backend health info
        health_store = getattr(request.app.state, "health_store", None)
        config = getattr(request.app.state, "config", None)
        if health_store and config:
            from app.config import model_api_base_map as _model_api_base_map
            local_models = config.local_backend_models if hasattr(config, "local_backend_models") else []
            api_base_map = _model_api_base_map(config)
            payload["backend_health"] = health_store.dashboard_snapshot(local_models, api_base_map)
            cloud_status = getattr(request.app.state, "cloud_status", None)
            payload["cloud_model"] = cloud_status.snapshot() if cloud_status and hasattr(cloud_status, "snapshot") else {}

        return JSONResponse(content=payload)
    except Exception as e:
        logger.exception("dashboard_error endpoint=/api/dashboard/metrics")
        return JSONResponse(status_code=500, content={"error": html.escape(str(e))})


# ---------------------------------------------------------------------------
# Dashboard HTML
# ---------------------------------------------------------------------------

_DASHBOARD_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>Router Dashboard</title>
<style>
:root{
  --bg:#f3f7fb;--card:#ffffff;--ink:#122033;--muted:#5b708a;--accent:#0f766e;--warn:#b91c1c;--line:#d6e2ef;
}
*{box-sizing:border-box}
body{margin:0;font-family:ui-sans-serif,system-ui,-apple-system,Segoe UI,Roboto,sans-serif;background:linear-gradient(160deg,#eef5ff,#f8fcff);color:var(--ink)}
.wrap{max-width:1100px;margin:0 auto;padding:20px}
.top{display:flex;gap:12px;align-items:center;justify-content:space-between;flex-wrap:wrap}
.title{font-size:22px;font-weight:700}
.controls{display:flex;gap:8px;align-items:center}
select,button{padding:8px 10px;border:1px solid var(--line);border-radius:10px;background:#fff}
button{background:var(--accent);color:#fff;border-color:var(--accent);cursor:pointer}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(180px,1fr));gap:12px;margin-top:16px}
.card{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:12px}
.k{font-size:12px;color:var(--muted)}
.v{font-size:24px;font-weight:700;margin-top:4px}
.row{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-top:12px}
.panel{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:12px;overflow:auto}
table{width:100%;border-collapse:collapse;font-size:13px}
th,td{text-align:left;padding:8px;border-bottom:1px solid var(--line);white-space:nowrap}
.err{color:var(--warn);font-size:12px;white-space:normal}
@media(max-width:900px){.row{grid-template-columns:1fr}}
</style>
</head>
<body>
<div class="wrap">
  <div class="top">
    <div class="title">Router Metrics Dashboard</div>
    <div class="controls">
      <label for="win">Window</label>
      <select id="win">
        <option value="1">1m</option>
        <option value="5">5m</option>
        <option value="15">15m</option>
        <option value="60" selected>60m</option>
        <option value="240">4h</option>
        <option value="1440">24h</option>
      </select>
      <button id="refresh">Refresh</button>
    </div>
  </div>
  <div id="stamp" class="k" style="margin-top:8px"></div>
  <div id="cloud_warning" class="panel" style="display:none;margin-top:12px;border-color:#f3caca;background:#fff6f6"></div>
  <div class="grid" id="cards"></div>
  <div class="row">
    <div class="panel"><h3>Model Mix</h3><table id="model_mix"></table></div>
    <div class="panel"><h3>Route Mix</h3><table id="route_mix"></table></div>
  </div>
  <div class="row">
    <div class="panel"><h3>Model Outcomes</h3><table id="model_outcomes"></table></div>
    <div class="panel"><h3>Classifier Sources</h3><table id="classifier"></table></div>
  </div>
  <div class="row">
    <div class="panel"><h3>Trend</h3><table id="trend"></table></div>
    <div class="panel"><h3>Recent Errors</h3><table id="errors"></table></div>
  </div>
  <div class="row">
    <div class="panel"><h3>Backend Health</h3><table id="backend_health"></table></div>
    <div class="panel"><h3>Backend Notes</h3><div id="backend_notes" class="k" style="white-space:normal;line-height:1.5"></div></div>
  </div>
</div>
<script>
const esc = (s) => {
  if (s === null || s === undefined) return "-";
  const str = String(s);
  const div = document.createElement("div");
  div.appendChild(document.createTextNode(str));
  return div.innerHTML;
};
const fmt = (x, d=2) => (x===null || x===undefined) ? "-" : Number(x).toFixed(d);
const pct = (x) => (x===null || x===undefined) ? "-" : (Number(x) * 100).toFixed(1) + "%";
const secs = (x) => (x===null || x===undefined) ? "-" : Number(x).toFixed(1) + "s";
function makeTable(el, headers, rows){
  const h = "<tr>"+headers.map(x=>"<th>"+esc(x)+"</th>").join("")+"</tr>";
  const b = rows.length ? rows.map(r => "<tr>"+r.map(c=>"<td>"+esc(c)+"</td>").join("")+"</tr>").join("") : '<tr><td colspan="'+headers.length+'">No data</td></tr>';
  el.innerHTML = h+b;
}
function cards(m){
  const items = [
    ["Requests", m.totals.requests],
    ["Completed", m.totals.completed],
    ["Errors", m.totals.errors],
    ["Truncations", m.totals.truncations],
    ["Escalations", m.totals.escalations],
    ["Success Rate", pct(m.rates.success_rate)],
    ["Error Rate", pct(m.rates.error_rate)],
    ["Latency p95 (s)", fmt(m.latency.p95_s,3)],
    ["TTFT p95 (s)", fmt(m.ttft.p95_s,3)],
    ["Latency avg (s)", fmt(m.latency.avg_s,3)],
    ["Avg tok/s", fmt(m.throughput.avg_tokens_per_second,1)],
    ["Classifier Cache Hit", pct(m.classifier_sources.cache_hit_rate)],
  ];
  return items.map(([k,v])=>'<div class="card"><div class="k">'+esc(k)+'</div><div class="v">'+esc(v)+'</div></div>').join("");
}
async function load(){
  try {
  const w = document.getElementById("win").value;
  const r = await fetch("/api/dashboard/metrics?window_minutes="+w+"&_cb="+Date.now());
  if (!r.ok) { document.getElementById("stamp").textContent = "HTTP " + r.status + " " + r.statusText; return; }
  const m = await r.json();
  if (m.error) { document.getElementById("stamp").textContent = "API error: " + esc(m.error); return; }
  document.getElementById("stamp").textContent = "Updated " + esc(m.generated_at) + " (last " + m.window_minutes + "m)";
  const cloud = m.cloud_model || {};
  if (!cloud.ok && cloud.checked_at) {
    document.getElementById("cloud_warning").style.display = "block";
    document.getElementById("cloud_warning").innerHTML = "Cloud model unavailable: " + esc(cloud.error || "unknown");
  } else {
    document.getElementById("cloud_warning").style.display = "none";
  }
  document.getElementById("cards").innerHTML = cards(m);
  makeTable(document.getElementById("model_mix"), ["Model","Count"], (m.model_mix||[]).map(r=>[r.model,r.count]));
  makeTable(document.getElementById("route_mix"), ["Domain","Reason","Count"], (m.route_mix||[]).map(r=>[r.domain,r.reason,r.count]));
  makeTable(document.getElementById("model_outcomes"), ["Model","Successes","Errors"], (m.model_outcomes||[]).map(r=>[r.model,r.successes,r.errors]));
  makeTable(document.getElementById("classifier"), ["Source","Count"], [
    ["Preclassify", m.classifier_sources.preclassify],
    ["LLM Classifier", m.classifier_sources.llm_classifier],
    ["Cache Hit", m.classifier_sources.classifier_cache_hit],
  ]);
  makeTable(document.getElementById("trend"), ["Time","Requests","Completed","Errors","Latency"],
    (m.trend||[]).map(r=>[r.ts,r.requests,r.completed,r.errors,secs(r.avg_latency_s)]));
  makeTable(document.getElementById("errors"), ["Time","Event","Model","Endpoint","Error"],
    (m.recent_errors||[]).map(r=>[r.timestamp,r.event,r.model,r.endpoint,r.error]));
  makeTable(document.getElementById("backend_health"), ["Model","Mode","Healthy","Active","Fails","Cooldown"],
    (m.backend_health||[]).map(r=>[r.model,r.mode,r.healthy?"✓":"✗",r.active,r.fail_count,secs(r.cooldown_remaining_s)]));
  } catch(e) { document.getElementById("stamp").textContent = "Load error: " + e.message; }
}
document.getElementById("refresh").addEventListener("click", load);
document.getElementById("win").addEventListener("change", load);
load();
setInterval(load, 30000);
</script>
</body>
</html>"""


@router.get("/dashboard", response_class=HTMLResponse)
async def dashboard_page():
    """Serve the dashboard HTML.  All dynamic content is fetched via /api/dashboard/metrics."""
    return HTMLResponse(content=_DASHBOARD_HTML)


__all__ = ["router"]
