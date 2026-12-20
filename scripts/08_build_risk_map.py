"""
08_build_risk_map.py
Builds an interactive map of vessel risk in and around Kenya's EEZ as ONE html file
(outputs\\map\\kenya_vessel_risk_map.html). Open it in Chrome/Edge - no server needed
(internet is needed only for the background map tiles and the Leaflet library).

What it shows
  - Kenya EEZ boundary (data\\external\\kenya_eez.geojson from 00b; bounding box if absent)
  - one dot per vessel at its latest event position (inside Kenya's EEZ where possible),
    coloured by the REPORTED risk band (frozen model + 06c stratification + 06f flag)
  - hover: identity, risk score and band, activity counts, IOTC register status, case tags
  - click: vessel panel, event list, monthly activity, a pseudo-track of its events
    (AIS gaps drawn as dashed off->on lines) and a link to the vessel on the GFW map
  - filters: period, vessel class (buoys hidden by default), band, Kenya-EEZ-only,
    register status, case vessels, search, month range; a ranked list view

It reads only files the pipeline already produced; nothing is changed or re-scored.

Rank in view: besides the model score (fixed, from the frozen model), each vessel with sufficient
data gets its position among the vessels currently shown (e.g. 3 of 21, top third). This changes
with the filters and only orders the vessels on screen; it does not re-score anything.

Vessels are drawn as triangles (pointing north: the data hold no course or heading); events stay circles.

Location facts first: for fishing vessels the tooltip leads with what the vessel did (protected-area,
no-take, within-12-nm fishing hours; GFW potential-risk fishing/encounters); the Ranked list can be ordered by
these facts, and a filter shows only vessels with any of them. The fishing-vessel score (12) failed its
pre-declared confirmatory test (13), so it is labelled "exploratory, not confirmed".

Fishing-vessel score (exploratory, from 12_location_indicators.py): where regional\run_2025 / run_2026 hold
risk_scores_test_location.csv, fishing vessels also get the regional fishing-vessel score with location
indicators, and location tags (protected area, within 12 nm, GFW potential-risk fishing / encounters).
A "Risk score shown" switch colours the map, band counts, filters and Ranked list by either score;
the frozen model (default) is unchanged.

The page template is built into this script (08_map_template.html is optional).

Run from project root (not ext), one line at a time:
    python scripts\\08_build_risk_map.py > outputs\\08_log.txt
    type outputs\\08_log.txt
Options:  --split test | dev | both   (default: both, if the dev scores exist)
          With 'both', the latest "since study" run of 09 (live\\LATEST.txt) is added as a third
          period tab with the recent months; --no-live leaves it out (study record only).
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

TEMPLATE = r'''<!doctype html>
<html lang="en-GB">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Kenya EEZ Vessel Risk</title>
<link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/leaflet/1.9.4/leaflet.min.css">
<script src="https://cdnjs.cloudflare.com/ajax/libs/leaflet/1.9.4/leaflet.min.js"></script>
<style>
:root{
  color-scheme:light;
  --bg:#f4f4f2; --surface:#fcfcfb; --surface-2:#efeeea; --line:#dcdad3;
  --text:#0b0b0b; --text-2:#52514e; --muted:#7a7873; --accent:#2a78d6;
  --band-low:#eea36c; --band-med:#e06a2e; --band-high:#b8381f; --band-vh:#6e1414; --band-na:#9b9993;
  --ev-gap:#2a78d6; --ev-loit:#1baf7a; --ev-enc:#4a3aa7; --ev-port:#7a7873;
  --warn-bg:#fff4d6; --warn-text:#5c4300;
}
@media (prefers-color-scheme: dark){
  :root:where(:not([data-theme="light"])){
    color-scheme:dark;
    --bg:#121211; --surface:#1a1a19; --surface-2:#242422; --line:#383835;
    --text:#ffffff; --text-2:#c3c2b7; --muted:#9a998f; --accent:#3987e5;
    --warn-bg:#3a3019; --warn-text:#f3dc9e;
  }
}
:root[data-theme="dark"]{
  color-scheme:dark;
  --bg:#121211; --surface:#1a1a19; --surface-2:#242422; --line:#383835;
  --text:#ffffff; --text-2:#c3c2b7; --muted:#9a998f; --accent:#3987e5;
  --warn-bg:#3a3019; --warn-text:#f3dc9e;
}
*{box-sizing:border-box}
.leaflet-tooltip.cntlab{background:transparent;border:0;box-shadow:none;color:var(--text-2);font-weight:650;letter-spacing:.18em;font-size:11px;opacity:.8}
.leaflet-tooltip.cntlab::before{display:none}
.refresh{display:inline-flex;align-items:center;gap:6px}
.refresh[hidden]{display:none}
.refresh select{width:auto;font:inherit;font-size:12px;padding:3px 4px;border:1px solid var(--line);border-radius:6px;background:var(--surface);color:var(--text)}
.refresh button{white-space:nowrap}
#rstat{margin-left:0;max-width:300px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.refresh button:disabled{opacity:.55;cursor:progress}
html,body{margin:0;height:100%;background:var(--bg);color:var(--text);
  font:14px/1.4 system-ui,-apple-system,"Segoe UI",Roboto,Arial,sans-serif}
.app{display:grid;grid-template-rows:auto auto 1fr;height:100vh}
header{display:flex;align-items:center;gap:16px;padding:10px 16px;background:var(--surface);border-bottom:1px solid var(--line);flex-wrap:wrap}
header h1{font-size:16px;margin:0;font-weight:650}
header .sub{color:var(--text-2);font-size:12px}
.seg{display:inline-flex;border:1px solid var(--line);border-radius:8px;overflow:hidden}
.seg button{border:0;background:transparent;color:var(--text-2);padding:5px 10px;font:inherit;font-size:13px;cursor:pointer}
.seg button[aria-pressed="true"]{background:var(--accent);color:#fff}
.count{margin-left:auto;font-variant-numeric:tabular-nums;color:var(--text-2);font-size:13px}
.iconbtn{border:1px solid var(--line);background:var(--surface);color:var(--text-2);border-radius:8px;padding:5px 9px;cursor:pointer;font:inherit;font-size:13px}
.notice{background:var(--warn-bg);color:var(--warn-text);font-size:12px;padding:6px 16px;border-bottom:1px solid var(--line)}
main{display:grid;grid-template-columns:260px 1fr 370px;min-height:0}
aside{background:var(--surface);overflow:auto;min-height:0}
aside.left{border-right:1px solid var(--line);padding:12px 14px}
aside.right{border-left:1px solid var(--line);display:flex;flex-direction:column}
#map{min-height:0;height:100%}
fieldset{border:0;margin:0 0 14px;padding:0}
legend,.lab{font-size:11px;text-transform:uppercase;letter-spacing:.04em;color:var(--muted);margin-bottom:6px;font-weight:600}
label.ck{display:flex;align-items:center;gap:7px;padding:2px 0;font-size:13px;cursor:pointer}
label.ck .n{margin-left:auto;color:var(--muted);font-size:12px;font-variant-numeric:tabular-nums}
.tri{display:inline-block;flex:none;clip-path:polygon(50% 0,100% 100%,0 100%)}
.dot{width:10px;height:10px;border-radius:50%;display:inline-block;flex:none;border:1.5px solid var(--surface);box-shadow:0 0 0 1px rgba(0,0,0,.15)}
input[type=search],select{width:100%;padding:6px 8px;border:1px solid var(--line);border-radius:8px;background:var(--surface);color:var(--text);font:inherit;font-size:13px}
.row2{display:grid;grid-template-columns:1fr 1fr;gap:6px}
.tabs{display:flex;border-bottom:1px solid var(--line)}
.tabs button{flex:1;border:0;background:transparent;padding:10px;color:var(--text-2);font:inherit;cursor:pointer;border-bottom:2px solid transparent}
.tabs button[aria-selected="true"]{color:var(--text);border-bottom-color:var(--accent);font-weight:600}
.pane{overflow:auto;padding:12px 14px;flex:1;min-height:0}
.pane[hidden]{display:none}
.empty{color:var(--muted);font-size:13px}
.vname{font-size:17px;font-weight:650;margin:0 0 2px}
.meta{color:var(--text-2);font-size:12px;margin-bottom:10px}
.kv{display:grid;grid-template-columns:auto 1fr;gap:4px 12px;font-size:13px;margin:8px 0 12px}
.kv dt{color:var(--text-2)} .kv dd{margin:0;font-variant-numeric:tabular-nums}
.drv{margin:4px 0 4px 18px;padding:0;font-size:13px} .drv li{margin:2px 0}
.badge{display:inline-block;font-size:11px;padding:2px 7px;border-radius:999px;border:1px solid var(--line);margin:0 4px 4px 0;color:var(--text)}
.badge.loc{border-color:var(--accent);color:var(--accent)}
.band{display:inline-flex;align-items:center;gap:6px;font-weight:600}
.score{font-size:28px;font-weight:650;font-variant-numeric:tabular-nums;line-height:1}
h3{font-size:12px;text-transform:uppercase;letter-spacing:.04em;color:var(--muted);margin:16px 0 6px}
table{border-collapse:collapse;width:100%;font-size:12px}
th,td{text-align:left;padding:4px 6px;border-bottom:1px solid var(--line);font-variant-numeric:tabular-nums}
th{color:var(--text-2);font-weight:600;position:sticky;top:0;background:var(--surface)}
tr.click{cursor:pointer} tr.click:hover{background:var(--surface-2)}
a{color:var(--accent)}
.tt b{font-size:13px} .tt{font-size:12px;line-height:1.45}
.leaflet-tooltip.tt{background:var(--surface);color:var(--text);border:1px solid var(--line);box-shadow:0 2px 8px rgba(0,0,0,.18);border-radius:8px;padding:8px 12px;width:400px;max-width:calc(100vw - 40px);white-space:normal}
.tt .badge{margin:0 4px 2px 0}
/* map credits collapsed to a small (c) - hover or tap to read them (required by the base-map providers) */
.leaflet-container .leaflet-control-attribution{font-size:0;line-height:18px;padding:0 6px;border-radius:9px 0 0 0;background:var(--surface);color:var(--muted);opacity:.85;cursor:default}
.leaflet-container .leaflet-control-attribution::before{content:"\00A9";font-size:12px}
.leaflet-container .leaflet-control-attribution:hover{font-size:11px;opacity:1}
.leaflet-container .leaflet-control-attribution:hover::before{content:""}
.leaflet-tooltip.tt:before{display:none}
.leaflet-tooltip.portlab{background:transparent;border:0;box-shadow:none;padding:0 2px;font-size:11px;color:#52514e;text-shadow:0 0 3px #fff,0 0 3px #fff}
.leaflet-tooltip.portlab:before{display:none}
td.nw{white-space:nowrap}
.maplegend{background:var(--surface);color:var(--text);padding:8px 10px;border-radius:8px;border:1px solid var(--line);font-size:12px;line-height:1.7}
.maplegend .it{display:flex;align-items:center;gap:7px}
.bars{display:flex;align-items:flex-end;gap:2px;height:46px;margin-top:4px}
.bars span{flex:1;background:var(--accent);border-radius:2px 2px 0 0;min-height:1px}
.bars span.z{background:var(--line)}
.axis{display:flex;justify-content:space-between;color:var(--muted);font-size:10px}
@media (max-width:900px){
  .app{height:auto}
  main{grid-template-columns:1fr;grid-template-rows:auto 60vh auto}
  aside.left,aside.right{border:0;border-bottom:1px solid var(--line)}
  aside.right{min-height:50vh}
}
</style>
</head>
<body>
<div class="app">
<header>
  <div><h1>Vessel risk in and around Kenya's EEZ</h1>
  <div class="sub" id="sub"></div></div>
  <div class="seg" id="period" role="group" aria-label="Period"></div>
  <span class="count" id="count"></span>
  <span class="refresh" id="refreshbox" hidden>
    <select id="rend" aria-label="Update up to" title="How far the update should reach">
      <option value="month">to end of last month</option><option value="recent">to 3 days ago</option></select>
    <button class="iconbtn" id="refresh" title="Pull recent months from GFW and score them with the frozen model (runs script 09)">Update recent data</button>
    <span class="count" id="rstat" role="status"></span>
  </span>
  <button class="iconbtn" id="theme" title="Switch light/dark">Theme</button>
</header>
<div class="notice"><b>Behavioural anomaly ranking, not evidence of IUU fishing.</b> Scores rank how unusual a vessel's AIS-recorded behaviour was compared with other vessels observed for a similar time. Register status comes from the IOTC Record of Authorised Vessels. <b>Rank in view</b> orders only the vessels currently shown (useful when most of them are High or Very High). State and naval vessels are not shown. Vessel and event data: Powered by <a href="https://globalfishingwatch.org" target="_blank" rel="noopener">Global Fishing Watch</a> (CC BY-NC 4.0, non-commercial use only). Research prototype for academic assessment - not for redistribution.</div>
<div class="notice" id="pwarn" role="alert" style="display:none;background:#fde2e1;color:#8a1c1c;font-weight:600"></div>
<main>
<aside class="left" aria-label="Filters">
  <fieldset><input type="search" id="q" placeholder="Search name or MMSI" aria-label="Search name or MMSI"></fieldset>
  <fieldset><legend>View</legend>
    <select id="view" aria-label="Which vessels to show" style="width:100%">
      <option value="pp">Fishing-related vessels active in Kenya's EEZ (primary population)</option>
      <option value="fish">Fishing, carrier and bunker vessels (GFW class)</option>
      <option value="all">All traffic (model benchmark)</option>
      <option value="custom" hidden>Custom selection</option>
    </select>
    <div id="viewnote" style="font-size:11px;color:var(--muted);margin-top:4px"></div>
  </fieldset>
  <fieldset><legend>Risk score shown</legend>
    <select id="scoresel" aria-label="Which risk score colours the map" style="width:100%">
      <option value="s">Model score (frozen, primary)</option>
      <option value="ls">Fishing-vessel score (exploratory, not confirmed)</option>
    </select>
    <div id="scorenote" style="font-size:11px;color:var(--muted);margin-top:4px"></div>
  </fieldset>
  <fieldset><legend id="bandlegend">Reported risk band</legend><div id="bands"></div>
    <div style="font-size:11px;color:var(--muted);margin-top:4px">Triangle = a vessel at its latest at-sea event; it points north (the data hold no heading). Small circles = recorded events.</div></fieldset>
  <fieldset><legend>Vessel class (GFW)</legend><div id="classes"></div></fieldset>
  <fieldset><legend>Where</legend>
    <label class="ck"><input type="checkbox" id="keonly" checked> Active inside Kenya's EEZ</label>
    <label class="ck"><input type="checkbox" id="pponly"> Primary population only (fishing-related, active in EEZ)</label>
    <label class="ck"><input type="checkbox" id="flagsonly"> Only vessels with location facts (protected area, within 12 nm, GFW risk)</label>
  </fieldset>
  <fieldset><legend>IOTC register (fishing in EEZ)</legend>
    <select id="reg"><option value="all">All vessels</option><option value="not">Not on IOTC RAV</option><option value="on">On IOTC RAV</option><option value="any">Any fishing recorded in EEZ</option></select>
  </fieldset>
  <fieldset><legend>Case vessels</legend>
    <label class="ck"><input type="checkbox" id="cases"> Only vessels with registry or media notes</label>
  </fieldset>
  <fieldset><legend>Months</legend>
    <div class="row2"><select id="m1" aria-label="From month"></select><select id="m2" aria-label="To month"></select></div>
  </fieldset>
  <fieldset><legend>Event layers (filtered vessels)</legend>
    <label class="ck"><input type="checkbox" class="lay" value="G"><span class="dot" style="background:var(--ev-gap)"></span> AIS gap starts</label>
    <label class="ck"><input type="checkbox" class="lay" value="L"><span class="dot" style="background:var(--ev-loit)"></span> Loitering</label>
    <label class="ck"><input type="checkbox" class="lay" value="E"><span class="dot" style="background:var(--ev-enc)"></span> Encounters</label>
  </fieldset>
  <button class="iconbtn" id="reset">Reset filters</button>
</aside>
<div id="map" role="region" aria-label="Map"></div>
<aside class="right" aria-label="Details">
  <div class="tabs" role="tablist">
    <button role="tab" id="t-v" aria-selected="true">Vessel</button>
    <button role="tab" id="t-l" aria-selected="false">Ranked list</button>
  </div>
  <div class="pane" id="p-v"><p class="empty">Hover over a vessel to see its rating; click it for details, its events and a track of its recorded activity.</p></div>
  <div class="pane" id="p-l" hidden></div>
</aside>
</main>
</div>
<script>
const D = /*__DATA__*/null;
const V = D.vessels, E = D.events;
const DAY0 = Date.parse(D.day0 + "T00:00:00Z");
const BANDS = ["Very High","High","Medium","Low","Insufficient data","Not scored"];
const BCOL = {"Very High":"--band-vh","High":"--band-high","Medium":"--band-med","Low":"--band-low","Insufficient data":"--band-na","Not scored":"--band-na"};
const BRAD = {"Very High":8,"High":6.5,"Medium":5.5,"Low":4.5,"Insufficient data":4,"Not scored":3.5};
// band used for colours, counts and filters: frozen model, or the exploratory fishing-vessel score (12)
const EB = v => S.sortBy==="ls" ? (v.ls!=null ? v.lb : "Not scored") : v.b;
const FAINT = b => b==="Insufficient data" || b==="Not scored";
const CLS = [["FISHING","Fishing"],["CARRIER|BUNKER","Carrier / bunker"],["CARGO","Cargo"],["PASSENGER","Passenger"],["OTHER|UNKNOWN|SEISMIC_VESSEL","Other / unknown"],["GEAR","Gear (AIS buoys)"]];
const EVN = {G:"AIS gap",L:"Loitering",E:"Encounter",P:"Port visit"};
const EVC = {G:"--ev-gap",L:"--ev-loit",E:"--ev-enc",P:"--ev-port"};
const css = v => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const ym = d => new Date(DAY0 + d*86400000).toISOString().slice(0,7);
const dstr = d => new Date(DAY0 + d*86400000).toISOString().slice(0,10);
const clsKey = c => (CLS.find(([k]) => k.split("|").includes(c)) || CLS[4])[0];
const fmt = (x,d=0) => x==null ? "–" : Number(x).toLocaleString("en-GB",{maximumFractionDigits:d,minimumFractionDigits:d});

// index events by vessel, chronological
const byV = V.map(() => []);
for (const e of E) byV[e[0]].push(e);
byV.forEach(a => a.sort((x,y) => x[2]-y[2]));
V.forEach((v,i) => { v.i = i; v.ck = clsKey(v.c); v.cnt = {G:0,L:0,E:0,P:0}; for (const e of byV[i]) v.cnt[e[1]]++; });

const ORDER = {live:0, test:1, dev:2};
const periods = [...new Set(V.map(v => v.p))].sort((a,b) => ORDER[a]-ORDER[b]);
const PNAME = {live: D.live_label || "Since study (recent)", test: D.label || "2025 (test)", dev:"2021–2024 (development)"};
const S = {period: periods[0], bands:new Set(BANDS), cls:new Set(CLS.map(c=>c[0]).filter(k=>k!=="GEAR")),
           ke:true, pp:false, reg:"all", cases:false, q:"", m1:null, m2:null, layers:new Set(), sel:null, sortBy:"s", flags:false, listBy:"score"};

// ---------- map
const map = L.map("map", {preferCanvas:true, zoomControl:true, worldCopyJump:false});
// base maps that need no API key (CARTO now requires one)
const ESRI = n => `https://server.arcgisonline.com/ArcGIS/rest/services/${n}/MapServer/tile/{z}/{y}/{x}`;
map.attributionControl.setPrefix('Powered by <a href="https://globalfishingwatch.org" target="_blank" rel="noopener">Global Fishing Watch</a>');       // drop the "Leaflet" link (optional); tile credits stay, collapsed
const light = L.tileLayer(ESRI("Canvas/World_Light_Gray_Base"),{attribution:"Esri, HERE, Garmin, © OpenStreetMap contributors",maxZoom:16});
const dark = L.tileLayer(ESRI("Canvas/World_Dark_Gray_Base"),{attribution:"Esri, HERE, Garmin, © OpenStreetMap contributors",maxZoom:16});
const osm = L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png",{attribution:"© OpenStreetMap contributors",maxZoom:18});
const ocean = L.tileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/Ocean/World_Ocean_Base/MapServer/tile/{z}/{y}/{x}",{attribution:"Esri, GEBCO, NOAA",maxZoom:10});
light.addTo(map);
L.control.scale({imperial:false}).addTo(map);
const rend = L.canvas({padding:0.3, tolerance:4});
// Vessels are drawn as triangles (as on vessel-tracking sites); events stay as small circles.
// The data hold no course or heading, so every triangle points north: orientation does NOT show direction.
L.Canvas.include({_updateTriangle(layer){
  if (!this._drawing || layer._empty()) return;
  const p = layer._point, r = layer._radius * 1.3, ctx = this._ctx;
  ctx.beginPath(); ctx.moveTo(p.x, p.y - r); ctx.lineTo(p.x + r * 0.85, p.y + r * 0.8); ctx.lineTo(p.x - r * 0.85, p.y + r * 0.8);
  ctx.closePath(); this._fillStroke(ctx, layer);
}});
const TriangleMarker = L.CircleMarker.extend({_updatePath(){ this._renderer._updateTriangle(this); }});
let eezLayer, landLayer;
const overlays = {};
if (D.land) {   // Kenya's land boundary (and neighbours, faint) to show where the EEZ begins
  landLayer = L.geoJSON(D.land,{interactive:false, style:f => f.properties.kenya
      ? {color:css("--text"),weight:1.6,opacity:0.85,fill:true,fillColor:css("--text-2"),fillOpacity:0.06}
      : {color:css("--muted"),weight:1,opacity:0.7,dashArray:"4 4",fill:false}}).addTo(map);
  const labs = L.layerGroup([[-1.3,38.9,"KENYA"],[0.6,42.4,"SOMALIA"],[-4.9,38.7,"TANZANIA"]].map(([a,b,t]) =>
      L.tooltip({permanent:true,direction:"center",className:"cntlab",interactive:false}).setLatLng([a,b]).setContent(t)));
  landLayer.addLayer(labs);
  overlays["Kenya land boundary"] = landLayer;
}
if (D.eez) {
  eezLayer = L.geoJSON(D.eez,{style:{color:css("--accent"),weight:2,fill:true,fillOpacity:0.04,dashArray:null},interactive:false}).addTo(map);
  map.fitBounds(eezLayer.getBounds(),{padding:[10,10]});
} else {
  eezLayer = L.rectangle(D.bbox,{color:css("--muted"),weight:1.5,dashArray:"6 6",fill:false,interactive:false}).addTo(map)
    .bindTooltip("Study bounding box (Kenya EEZ boundary file not supplied)");
  map.fitBounds(D.bbox);
}
overlays[D.eez ? "Kenya EEZ" : "Study area"] = eezLayer;
L.control.layers({"Light":light,"Dark":dark,"Ocean (bathymetry)":ocean,"OpenStreetMap":osm}, overlays, {position:"topright"}).addTo(map);
for (const p of D.ports) L.circleMarker([p.lat,p.lon],{radius:3,color:css("--text-2"),weight:1,fillColor:css("--surface"),fillOpacity:1,renderer:rend,interactive:false}).addTo(map)
  .bindTooltip(p.n,{permanent:true,direction:"left",className:"portlab",offset:[-4,0]});
const vLayer = L.layerGroup().addTo(map), evLayer = L.layerGroup().addTo(map), trackLayer = L.layerGroup().addTo(map);

const leg = L.control({position:"bottomleft"});
leg.onAdd = () => { const d = L.DomUtil.create("div","maplegend");
  d.innerHTML = '<b id="legtitle">Reported risk band</b>' + BANDS.map(b => `<div class="it" data-lb="${b}"><span class="tri" style="background:var(${BCOL[b]});width:${BRAD[b]*2.2}px;height:${BRAD[b]*2}px"></span>${b}</div>`).join("")
    + `<div style="color:var(--muted);margin-top:4px">Triangle = latest at-sea event<br>(points north; no heading in the data)</div>`; return d; };
// (map legend not added: the band filters on the left act as the legend)

// ---------- controls
const $ = id => document.getElementById(id);
$("sub").textContent = `Frozen primary model · built ${D.built}`;
function showWarn(){ const w = D.warn && D.warn[S.period]; $("pwarn").textContent = w ? `Data warning: ${w}` : ""; $("pwarn").style.display = w ? "" : "none"; }
showWarn();
$("period").innerHTML = periods.map(p => `<button data-p="${p}" aria-pressed="${p===S.period}">${PNAME[p]}</button>`).join("");
$("period").onclick = e => { const p = e.target.dataset.p; if (!p) return; S.period = p;
  [...$("period").children].forEach(b => b.setAttribute("aria-pressed", b.dataset.p===p)); fillMonths(); S.sel=null; showWarn(); update(); };
$("bands").innerHTML = BANDS.map(b => `<label class="ck"><input type="checkbox" data-b="${b}" checked><span class="tri" style="background:var(${BCOL[b]});width:12px;height:11px"></span>${b}<span class="n" id="nb-${b.replace(/ /g,"")}"></span></label>`).join("");
$("scoresel").onchange = e => { S.sortBy = e.target.value; update(); };
$("bands").onchange = e => { const b = e.target.dataset.b; e.target.checked ? S.bands.add(b) : S.bands.delete(b); update(); };
$("classes").innerHTML = CLS.map(([k,n]) => `<label class="ck"><input type="checkbox" data-c="${k}" ${S.cls.has(k)?"checked":""}>${n}<span class="n" id="nc-${k.split("|")[0]}"></span></label>`).join("");
$("classes").onchange = e => { const c = e.target.dataset.c; e.target.checked ? S.cls.add(c) : S.cls.delete(c); update(); };
$("keonly").onchange = e => { S.ke = e.target.checked; update(); };
$("pponly").onchange = e => { S.pp = e.target.checked; update(); };
$("flagsonly").onchange = e => { S.flags = e.target.checked; update(); };
if (!V.some(v => v.pp)) { $("pponly").disabled = true; $("pponly").parentElement.title = "Run 06k to define the primary population"; }
// ---- view presets: the analyst's focus is fishing; other traffic is kept as context and benchmark
const VIEWS = {pp:  {cls:CLS.map(c=>c[0]), pp:true,  note:"Fishing, carrier or bunker by GFW type, or any recorded fishing effort, with activity inside the EEZ."},
               fish:{cls:["FISHING","CARRIER|BUNKER"], pp:false, note:"Carriers and bunkers are included because transshipment and refuelling at sea support fishing."},
               all: {cls:CLS.map(c=>c[0]).filter(k=>k!=="GEAR"), pp:false, note:"Everything the model scored: the benchmark against which fishing vessels are ranked."}};
function applyView(k){
  if (k==="pp" && !V.some(v => v.pp && v.p===S.period)) k = "fish";     // period without a primary population
  const w = VIEWS[k]; if (!w) return;
  S.cls = new Set(w.cls); S.pp = w.pp; $("pponly").checked = w.pp; $("view").value = k; $("viewnote").textContent = w.note;
  $("classes").querySelectorAll("input").forEach(i => i.checked = S.cls.has(i.dataset.c));
}
let wanted = "pp";
$("view").onchange = e => { wanted = e.target.value; applyView(wanted); update(); };
const toCustom = () => { $("view").value = "custom"; $("viewnote").textContent = "Filters changed by hand."; };
$("classes").addEventListener("change", toCustom); $("pponly").addEventListener("change", toCustom);
$("period").addEventListener("click", () => { if ($("view").value!=="custom") { applyView(wanted); update(); } });
applyView("pp");
$("reg").onchange = e => { S.reg = e.target.value; update(); };
$("cases").onchange = e => { S.cases = e.target.checked; update(); };
let qt; $("q").oninput = e => { clearTimeout(qt); qt = setTimeout(() => { S.q = e.target.value.trim().toLowerCase(); update(); }, 200); };
document.querySelectorAll(".lay").forEach(c => c.onchange = () => { c.checked ? S.layers.add(c.value) : S.layers.delete(c.value); update(); });
$("m1").onchange = e => { S.m1 = e.target.value; update(); };
$("m2").onchange = e => { S.m2 = e.target.value; update(); };
$("reset").onclick = () => location.reload();
$("theme").onclick = () => { const r = document.documentElement;
  const isDark = r.dataset.theme ? r.dataset.theme==="dark" : matchMedia("(prefers-color-scheme: dark)").matches;
  r.dataset.theme = isDark ? "light" : "dark"; update(); };
$("t-v").onclick = () => tab("v"); $("t-l").onclick = () => tab("l");
function tab(t){ $("t-v").setAttribute("aria-selected",t==="v"); $("t-l").setAttribute("aria-selected",t==="l"); $("p-v").hidden = t!=="v"; $("p-l").hidden = t!=="l"; }
function fillMonths(){
  const ms = (D.pm && D.pm[S.period]) ? D.pm[S.period] : D.months.filter(m => S.period==="dev" ? m<"2025" : m>="2025");
  const opt = ms.map(m => `<option>${m}</option>`).join("");
  $("m1").innerHTML = opt; $("m2").innerHTML = opt;
  S.m1 = ms[0]; S.m2 = ms[ms.length-1]; $("m1").value = S.m1; $("m2").value = S.m2;
}

// ---------- filtering
function regOK(v){
  if (S.reg==="all") return true;
  if (S.reg==="not") return v.r.startsWith("Not on");
  if (S.reg==="on") return v.r.startsWith("On IOTC RAV");
  return v.r!=="";
}
function evsInRange(v){ return byV[v.i].filter(e => { const m = ym(e[2]); return m>=S.m1 && m<=S.m2; }); }
function fishInRange(v){ return Object.entries(v.fm).filter(([m]) => m>=S.m1 && m<=S.m2).reduce((a,[,h]) => a+h, 0); }
function position(evs){            // latest at-sea event inside Kenya's EEZ, then any at-sea event, then a port visit
  const pick = f => { for (let k=evs.length-1;k>=0;k--) if (f(evs[k])) return evs[k]; return null; };
  return pick(e => e[5] && e[1]!=="P") || pick(e => e[1]!=="P") || pick(e => e[5]) || (evs.length ? evs[evs.length-1] : null); }

let shown = [];
function update(){
  vLayer.clearLayers(); evLayer.clearLayers();
  const cntB = {}, cntC = {}; shown = []; let noPos = 0;
  for (const v of V){
    if (v.p!==S.period) continue;
    if (S.q && !(v.n.toLowerCase().includes(S.q) || v.m.includes(S.q))) continue;
    if (!regOK(v)) continue;
    if (S.cases && !v.tg.length) continue;
    if (S.pp && !v.pp) continue;
    if (S.flags && !(v.lt||[]).length) continue;
    const evs = evsInRange(v), fh = fishInRange(v);
    if (!evs.length && !fh) continue;
    if (S.ke && !evs.some(e => e[5]) && !fh) continue;
    cntC[v.ck] = (cntC[v.ck]||0)+1;
    if (!S.cls.has(v.ck)) continue;
    cntB[EB(v)] = (cntB[EB(v)]||0)+1;
    if (!S.bands.has(EB(v))) continue;
    const pos = position(evs);
    shown.push({v, evs, pos, fh});
    if (!pos) noPos++;
  }
  rankInView();
  shown.sort((a,b) => BANDS.indexOf(EB(b.v))-BANDS.indexOf(EB(a.v)) || (SCOREOF(a.v)??-1)-(SCOREOF(b.v)??-1));   // draw high bands last (on top)
  for (const it of shown){
    if (!it.pos) continue;
    const v = it.v, sel = S.sel===v.i;
    const m = new TriangleMarker([it.pos[3], it.pos[4]], {renderer:rend, radius:BRAD[EB(v)]+(sel?3:0),
      color: sel ? css("--text") : css("--surface"), weight: sel?2.5:1.5,
      fillColor: css(BCOL[EB(v)]), fillOpacity: FAINT(EB(v)) ? .55 : .95});
    m.bindTooltip(() => tip(v, it), {className:"tt", sticky:true, direction:"auto", offset:[12,0], opacity:1});
    m.on("click", () => select(v.i));
    m.addTo(vLayer);
  }
  if (S.layers.size){
    let k = 0;
    for (const it of shown) for (const e of it.evs){
      if (!S.layers.has(e[1]) || (S.ke && !e[5])) continue;
      if (++k > 40000) break;
      L.circleMarker([e[3],e[4]],{renderer:rend,radius:2.5,weight:0,fillColor:css(EVC[e[1]]),fillOpacity:.6,interactive:false}).addTo(evLayer);
    }
  }
  BANDS.forEach(b => { const el = $("nb-"+b.replace(/ /g,"")); if (el) el.textContent = fmt(cntB[b]||0); });
  // score switch: labels, legend and the 'Not scored' row
  const ls = S.sortBy==="ls", avail = V.some(v => v.p===S.period && v.ls!=null);
  $("scoresel").value = S.sortBy;
  $("bandlegend").textContent = ls ? "Fishing-vessel band (exploratory)" : "Reported risk band";
  const lt = document.getElementById("legtitle"); if (lt) lt.textContent = ls ? "Fishing-vessel band" : "Reported risk band";
  document.querySelectorAll('[data-lb="Not scored"]').forEach(el => el.style.display = ls ? "" : "none");
  const nsl = $("bands").querySelector('input[data-b="Not scored"]'); if (nsl) nsl.closest("label").style.display = ls ? "" : "none";
  $("scorenote").innerHTML = !ls ? "Frozen primary model: unusual compared with ALL traffic in the study box."
    : avail ? "Exploratory (12): unusual compared with FISHING vessels of the Western Indian Ocean. It did <b>not</b> pass its blind confirmatory test (13), so use it as context, not as a ranking. Vessels outside that run are 'Not scored'."
    : '<b>Not available for this period</b> - all vessels are "Not scored". Use 2025 or the Since-study tab.';
  CLS.forEach(([k]) => { const el = $("nc-"+k.split("|")[0]); if (el) el.textContent = fmt(cntC[k]||0); });
  $("count").textContent = `${fmt(shown.length)} vessels shown` + (noPos ? ` · ${fmt(noPos)} without a position (fishing effort only)` : "");
  renderList();
  if (S.sel!=null) renderVessel(S.sel, false); else trackLayer.clearLayers();
}

// ---------- rank in view: position among the vessels currently shown (sufficient data only)
// It re-orders the filtered vessels by the frozen model score; it does not change the score or band.
const KEY = {s: v => v.b!=="Insufficient data" ? v.s : null,
             ls: v => v.ls!=null && v.lb!=="Insufficient data" ? v.ls : null};
const val = v => KEY[S.sortBy](v);
const BANDOF = v => EB(v);
const SCOREOF = v => S.sortBy==="ls" ? v.ls : v.s;
function rankInView(){
  const ok = shown.filter(it => val(it.v)!=null).sort((a,b) => val(b.v)-val(a.v));
  const n = ok.length;
  shown.forEach(it => it.rv = null);
  ok.forEach((it,k) => {
    const r = k>0 && val(it.v)===val(ok[k-1].v) ? ok[k-1].rv.r : k+1;      // ties share a rank
    const t = n<3 ? "" : r<=Math.ceil(n/3) ? "top third" : r<=Math.ceil(2*n/3) ? "middle third" : "bottom third";
    it.rv = {r, n, t};
  });
  rvMap = new Map(shown.map(it => [it.v.i, it.rv]));
}
let rvMap = new Map();
function rvHTML(rv, long){
  if (!rv) return `<span style="color:var(--muted)">${long ? "not ranked" : "–"}</span>`;
  const t = rv.t ? (long ? rv.t : rv.t.split(" ")[0]) : "";
  const tier = t ? (rv.t==="top third" ? `<b>${t}</b>` : `<span style="color:var(--text-2)">${t}</span>`) : "";
  return long ? `${rv.r} of ${rv.n}${tier ? " · " + tier : ""}` : `${rv.r}/${rv.n}${tier ? " " + tier : ""}`;
}

// ---------- tooltip / panel
const locTags = v => (v.lt||[]).map(t => `<span class="badge loc">${esc(t)}</span>`).join("");
function locLine(v){
  if (v.ls==null) return "";
  return `<div style="color:var(--text-2)">Fishing-vessel score (exploratory, not confirmed): ${fmt(v.ls,1)} (${esc(v.lb)})</div>`;
}
function bandHTML(b){ return `<span class="band"><span class="dot" style="background:var(${BCOL[b]})"></span>${esc(b)}</span>`; }
function regHTML(v){ const r = v.r || "No fishing recorded in the EEZ"; return esc(r) + (v.gi ? " · IOTC-authorised in GFW records" : ""); }
function tip(v, it){
  const c = {G:0,L:0,E:0,P:0}; it.evs.forEach(e => c[e[1]]++);
  return `<div><b>${esc(v.n)}</b> ${v.f?"· "+esc(v.f):""}</div>
  <div style="color:var(--text-2)">${esc(v.c.toLowerCase())}${v.g && v.g!==v.c ? " · "+esc(v.g.toLowerCase().replace(/_/g," ")) : ""}${v.m?" · MMSI "+esc(v.m):""}</div>
  ${v.lh ? `<div style="margin:5px 0"><b>What it did:</b> ${(v.lt||[]).length ? locTags(v) : '<span style="color:var(--text-2)">no protected-area, inshore or GFW-risk fishing recorded</span>'}</div>` : ""}
  <div style="margin:5px 0">Model score (frozen, vs all traffic): ${bandHTML(v.b)} ${fmt(v.s,1)}${v.b==="Insufficient data" ? ` <span style="color:var(--muted)">(model band: ${esc(v.bm)})</span>` : ""}</div>
  ${v.fs!=null ? `<div>Among fishing vessels: ${fmt(v.fs,1)} (${esc(v.fb)})</div>` : ""}
  ${locLine(v)}
  <div>Rank in view${S.sortBy==="ls" ? " (fishing-vessel score)" : ""}: ${rvHTML(it.rv, true)}</div>
  <div>Active months: ${fmt(v.am)} · in range: ${c.G} gaps, ${c.L} loitering, ${c.E} encounters, ${c.P} port visits${it.fh?`, ${fmt(it.fh)} h fishing`:""}</div>
  <div>Register: ${regHTML(v)}</div>
  ${v.tg.length ? `<div style="margin-top:4px">${v.tg.map(t => `<span class="badge">${esc(t)}</span>`).join("")}</div>` : ""}
  <div style="color:var(--muted);margin-top:3px">Click for details and track</div>`;
}
function select(i){ S.sel = i; tab("v"); update(); renderVessel(i, true); }
function renderVessel(i, fly){
  const v = V[i], evs = evsInRange(v), fh = fishInRange(v);
  trackLayer.clearLayers();
  const pts = evs.map(e => [e[3],e[4]]);
  if (pts.length > 1) L.polyline(pts,{color:css("--text-2"),weight:1.5,opacity:.6,renderer:rend,interactive:false}).addTo(trackLayer);
  for (const e of evs){
    if (e[1]==="G" && e[7]) L.polyline([[e[3],e[4]], e[7]],{color:css("--ev-gap"),weight:2,dashArray:"5 5",renderer:rend}).addTo(trackLayer)
      .bindTooltip(`AIS off ${dstr(e[2])} for ${fmt(e[6],1)} h`,{className:"tt",sticky:true});
    L.circleMarker([e[3],e[4]],{renderer:rend,radius:5,color:css("--surface"),weight:1.5,fillColor:css(EVC[e[1]]),fillOpacity:1})
      .bindTooltip(`${EVN[e[1]]} · ${dstr(e[2])}${e[6]?` · ${fmt(e[6],1)} h`:""}${e[1]!=="G" && e[7] ? " · "+esc(e[7]) : ""}${e[5]?" · Kenya EEZ":""}`,{className:"tt",sticky:true})
      .addTo(trackLayer);
  }
  if (fly && pts.length) map.fitBounds(L.latLngBounds(pts).pad(0.4), {maxZoom:8});
  // monthly activity
  const ms = D.months.filter(m => m>=S.m1 && m<=S.m2);
  const perM = Object.fromEntries(ms.map(m => [m,0])); evs.forEach(e => perM[ym(e[2])]++);
  const mx = Math.max(1, ...Object.values(perM));
  const bars = ms.length <= 72 ? `<div class="bars" role="img" aria-label="Events per month">${ms.map(m => `<span class="${perM[m]?"":"z"}" style="height:${Math.max(2, perM[m]/mx*100)}%" title="${m}: ${perM[m]} events${v.fm[m]?`, ${v.fm[m]} h fishing`:""}"></span>`).join("")}</div><div class="axis"><span>${ms[0]}</span><span>${ms[ms.length-1]}</span></div>` : "";
  const gfw = `https://globalfishingwatch.org/map/vessel/${encodeURIComponent(v.id)}`;
  $("p-v").innerHTML = `
    <p class="vname">${esc(v.n)}</p>
    <div class="meta">${esc(v.f||"flag unknown")} · ${esc(v.c.toLowerCase())}${v.g?" · "+esc(v.g.toLowerCase().replace(/_/g," ")):""} · ${PNAME[v.p]}</div>
    <div style="display:flex;align-items:flex-end;gap:14px"><div class="score">${fmt(v.s,1)}</div><div>${bandHTML(v.b)}<div style="color:var(--muted);font-size:12px">percentile within exposure group</div></div></div>
    ${v.b==="Insufficient data" ? `<p style="font-size:12px;color:var(--text-2)">Seen in ≤ 1 month with ≤ 2 events, so no band is reported. The model's band would have been <b>${esc(v.bm)}</b>.</p>` : ""}
    ${v.dr ? `<h3>Most unusual indicators</h3>${v.dr.length ? `<ul class="drv">${v.dr.map(d => `<li>${esc(d[0])} <b>${d[1] > 0 ? "high" : "low"}</b> <span style="color:var(--muted)">(z = ${d[1] > 0 ? "+" : ""}${fmt(d[1],1)})</span></li>`).join("")}</ul>` : `<p style="font-size:13px">No single indicator is far from typical; the score reflects an unusual combination of values.</p>`}<div style="font-size:12px;color:var(--text-2);margin-bottom:8px">Compared with the typical 2021–2024 vessel after the model's own scaling (z = 1 is one interquartile range). These are the inputs that make the vessel unusual, not an exact breakdown of its score, and not evidence of wrongdoing.</div>` : ""}
    <dl class="kv">
      <dt>MMSI</dt><dd>${esc(v.m||"–")}</dd><dt>IMO</dt><dd>${esc(v.imo||"–")}</dd>
      ${v.ls!=null ? `<dt>Fishing-vessel score</dt><dd><b>${fmt(v.ls,1)}</b> ${bandHTML(v.lb)}<div style="color:var(--muted);font-size:12px">exploratory: compared with fishing vessels of the Western Indian Ocean (12); did not pass its blind confirmatory test (13)</div></dd>` : (v.p!=="dev" ? `<dt>Fishing-vessel score</dt><dd><span style="color:var(--muted)">not scored (not a fishing vessel in the regional data)</span></dd>` : "")}
      ${v.lh ? `<dt>Where it fished</dt><dd>${(v.lt||[]).length ? locTags(v) : "no protected-area, inshore or risk flags"}<div style="color:var(--muted);font-size:12px">${fmt(v.lh.f,0)} h apparent fishing in the region over the period</div></dd>` : ""}
      <dt>Rank in view</dt><dd>${rvMap.has(i) ? rvHTML(rvMap.get(i), true) + ' <span style="color:var(--muted);font-size:12px">among the vessels currently shown</span>' : '<span style="color:var(--muted)">not in the current view</span>'}</dd>
      ${v.fs!=null ? `<dt>Among fishing vessels</dt><dd>${fmt(v.fs,1)} (${esc(v.fb)})</dd>` : ""}
      <dt>Active months</dt><dd>${fmt(v.am)}</dd>
      <dt>Events (all)</dt><dd>${v.cnt.G} gaps · ${v.cnt.L} loitering · ${v.cnt.E} encounters · ${v.cnt.P} port visits</dd>
      <dt>Fishing in EEZ</dt><dd>${fh ? fmt(fh)+" h in range" : "none recorded"}</dd>
      <dt>IOTC register</dt><dd>${regHTML(v)}</dd>
      ${v.ra ? `<dt>RFMO authorisations</dt><dd>${esc(v.ra)}</dd>` : ""}
      ${v.idf.length ? `<dt>Identity flags</dt><dd>${v.idf.map(esc).join(", ")}</dd>` : ""}
    </dl>
    ${v.tg.length ? `<div>${v.tg.map(t => `<span class="badge">${esc(t)}</span>`).join("")}</div>` : ""}
    <p><a href="${gfw}" target="_blank" rel="noopener">Open on the Global Fishing Watch map</a> <span style="color:var(--muted);font-size:12px">(if it doesn't open, search the MMSI there)</span></p>
    <h3>Activity per month</h3>${bars || '<p class="empty">Narrow the month range to see the chart.</p>'}
    <h3>Events in range (${evs.length})</h3>
    <div style="font-size:12px;color:var(--text-2);margin-bottom:6px">On the map: grey line joins events in time order (not an AIS track); dashed blue = AIS switched off → back on.</div>
    <table><thead><tr><th>Date</th><th>Event</th><th>Hours</th><th>Kenya EEZ</th></tr></thead><tbody>
    ${evs.slice().reverse().slice(0,300).map(e => `<tr><td class="nw">${dstr(e[2])}</td><td><span class="dot" style="background:var(${EVC[e[1]]});width:8px;height:8px"></span> ${EVN[e[1]]}${e[1]==="E"&&e[7]?" with "+esc(e[7]):""}${e[1]==="P"&&e[7]?" · "+esc(e[7]):""}</td><td>${fmt(e[6],1)}</td><td>${e[5]?"yes":"–"}</td></tr>`).join("")}
    </tbody></table>`;
}
function renderList(){
  const rk = it => val(it.v)==null ? 1 : 0;
  const sc = it => SCOREOF(it.v) ?? -1;
  // location facts: protected area in Kenya's EEZ, then no-take, any protected area, within 12 nm, GFW risk
  const fk = v => v.lh ? [v.lh.mpak, v.lh.nt, v.lh.mpa, v.lh.i12, v.lh.rs, v.lh.er] : null;
  const byFacts = (a,b) => { const x = fk(a.v), y = fk(b.v);
    if (!x || !y) return (x?0:1) - (y?0:1);
    for (let i = 0; i < x.length; i++) if (y[i] !== x[i]) return y[i] - x[i];
    return sc(b) - sc(a); };
  const order = (a,b) => S.listBy==="flags" ? byFacts(a,b) : (rk(a)-rk(b) || sc(b)-sc(a));
  const rows = shown.slice().sort(order).slice(0,250);
  $("p-l").innerHTML = `<div style="font-size:12px;color:var(--text-2);margin-bottom:6px">Top ${rows.length} of ${fmt(shown.length)} filtered vessels, ordered by ${S.listBy==="flags" ? "location facts: hours fishing inside a protected area in Kenya's EEZ first, then no-take areas, any protected area, within 12 nm and GFW risk; vessels without regional data last" : (S.sortBy==="ls" ? "fishing-vessel score (exploratory, not confirmed)" : "model score") + "; unranked vessels last"}. <b>In view</b> = position by the selected score, in thirds. Click a row to view it.</div>
  <div style="display:flex;gap:8px;align-items:center;margin-bottom:8px"><label style="font-size:12px">Order by <select id="listby" style="width:auto;display:inline-block;padding:2px 6px">
    <option value="score"${S.listBy==="score"?" selected":""}>Score</option><option value="flags"${S.listBy==="flags"?" selected":""}>Location facts</option></select></label>
  <span style="flex:1"></span><button class="iconbtn" id="csv" title="Download all filtered vessels as a CSV file (opens in Excel)">Download CSV</button></div>
  <table><thead><tr><th>#</th><th>Vessel</th><th>Flag</th><th>Band</th><th>Score<div style="font-weight:400;color:var(--muted)">in view</div></th></tr></thead><tbody>
  ${rows.map((it,k) => `<tr class="click" data-i="${it.v.i}"><td>${k+1}</td><td>${esc(it.v.n)}${it.v.tg.length?` <span class="badge">${it.v.tg.length>1?it.v.tg.length+" tags":esc(it.v.tg[0])}</span>`:""}${(it.v.lt||[]).length?` <span class="badge loc" title="${esc(it.v.lt.join("; "))}">${it.v.lt.length} location</span>`:""}</td><td>${esc(it.v.f)}</td><td>${BANDOF(it.v) ? bandHTML(BANDOF(it.v)) : "–"}</td><td class="nw">${SCOREOF(it.v)!=null ? fmt(SCOREOF(it.v),1) : "–"}<div style="font-size:11px;color:var(--text-2)">${rvHTML(it.rv, false)}</div></td></tr>`).join("")}
  </tbody></table>`;
  $("p-l").querySelectorAll("tr.click").forEach(r => r.onclick = () => select(+r.dataset.i));
  $("listby").onchange = e => { S.listBy = e.target.value; renderList(); };
  $("csv").onclick = () => {
    const all = shown.slice().sort(order);
    const q = x => `"${String(x ?? "").replace(/"/g,'""')}"`;
    const head = ["rank","name","mmsi","imo","flag","gfw_class","reported_band","model_band","risk_score","rank_in_view","ranked_in_view","third_in_view","active_months","events","primary_population","iotc_register","tags","unusual_indicators","fishing_score_location","fishing_band_location","fish_hours_region","mpa_hours","mpa_hours_kenya_eez","notake_hours","within_12nm_hours","gfw_risk_fishing_share","gfw_risk_encounters","location_tags","sorted_by","gfw_vessel_id","period"];
    const lines = all.map((it,k) => { const v = it.v; return [k+1,v.n,v.m,v.imo,v.f,v.c,v.b,v.bm,v.s,it.rv?it.rv.r:"",it.rv?it.rv.n:"",it.rv?it.rv.t:"",v.am,v.ne,v.pp?"yes":"",v.r,v.tg.join("; "),(v.dr||[]).map(d => `${d[0]} ${d[1]>0?"high":"low"} (z=${d[1]})`).join("; "),v.ls??"",v.ls!=null?v.lb:"",v.lh?v.lh.f:"",v.lh?v.lh.mpa:"",v.lh?v.lh.mpak:"",v.lh?v.lh.nt:"",v.lh?v.lh.i12:"",v.lh?v.lh.rs:"",v.lh?v.lh.er:"",(v.lt||[]).join("; "),S.listBy==="flags"?"location facts":(S.sortBy==="ls"?"fishing-vessel score (not confirmed)":"model score"),v.id,PNAME[v.p]].map(q).join(","); });
    const blob = new Blob(["\ufeff" + [head.join(","), ...lines].join("\r\n")], {type:"text/csv;charset=utf-8"});
    const a = document.createElement("a"); a.href = URL.createObjectURL(blob);
    a.download = `kenya_vessel_shortlist_${S.period}_${new Date().toISOString().slice(0,10)}.csv`; a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  };
}
fillMonths(); update();

// ---- "Update recent data": only when the page is opened through 10_map_server.py (http://127.0.0.1)
if (["127.0.0.1", "localhost"].includes(location.hostname)) {   // never on a hosted copy
  const box = $("refreshbox"), rb = $("refresh"), rs = $("rstat"), LOADED = Date.now();
  box.hidden = false;
  const show = j => {
    if (j.state === "running") { rb.disabled = true; rs.textContent = `Updating… ${j.step || "starting"} (${j.elapsed})`; return true; }
    rb.disabled = false;
    if (j.state === "done" && j.finished > LOADED) { rs.textContent = "Updated – reloading"; setTimeout(() => location.reload(), 800); return false; }
    rs.textContent = j.state === "failed" ? "Last update failed – see outputs\\09_log.txt"
                   : (j.last ? `Recent data to ${j.last}` : "No recent data yet");
    return false;
  };
  const poll = async () => { try { const j = await (await fetch("/status", {cache:"no-store"})).json();
    if (show(j)) setTimeout(poll, 4000); } catch (e) { rs.textContent = "Server not reachable"; rb.disabled = false; } };
  rb.onclick = async () => {
    rb.disabled = true; rs.textContent = "Starting…";
    try { const r = await fetch("/refresh", {method:"POST", headers:{"Content-Type":"application/json", "X-Refresh":"1"},
                                             body: JSON.stringify({to: $("rend").value})});
          const j = await r.json(); if (!r.ok) { rs.textContent = j.error || "Could not start"; rb.disabled = false; return; }
    } catch (e) { rs.textContent = "Server not reachable"; rb.disabled = false; return; }
    poll();
  };
  poll();
}
</script>
</body>
</html>
'''

BASE = Path(__file__).resolve().parent.parent
if BASE.name.lower() == "ext":
    raise SystemExit("Run this from the project root, not from ext.")
FEAT, PROC, EXTERNAL = BASE / "data" / "features", BASE / "data" / "processed", BASE / "data" / "external"
OUT = BASE / "outputs" / "map"
OUT.mkdir(parents=True, exist_ok=True)
KENYA_EEZ = "8349"
# State and naval vessels are not shown on the map (supervisor comment, 3 Dec 2026). Matched by MMSI or by name.
STATE_MMSI = {"634145000": "KNS SHUPAVU (Kenya Navy)", "369999999": "US GOV VESSEL"}
STATE_NAME_RE = re.compile(r"^(KNS|KCGS|USNS|HMS|INS)\s|\bNAVY\b|\bCOAST\s*GUARD\b|\bGOV(ERNMENT)?\s+VESSEL\b", re.I)
DAY0 = pd.Timestamp("2015-01-01", tz="UTC")
# Most unusual indicators per vessel (supervisor review, Dec 2026) - same deviation profile as 06l: robust z of each
# of the frozen model's 21 indicators after its own log transform and robust scaling (|z| = 1 is one IQR of the
# 2021-2024 development fleet). Shows what makes a vessel unusual; it is not an exact attribution of the score.
NICE = {"gap_max_duration_hours": "longest AIS gap", "gap_avg_duration_hours": "average AIS gap",
        "loitering_max_hours": "longest loitering", "loitering_avg_speed_knots": "loitering speed",
        "loitering_avg_shore_dist_km": "loitering distance from shore (avg)",
        "loitering_min_shore_dist_km": "loitering distance from shore (min)",
        "fishing_hours_max_month": "busiest fishing month", "fishing_hours_per_month": "fishing hours per month",
        "flag_is_known": "flag known", "is_fishing_vessel": "fishing vessel", "gap_count_per_month": "AIS gaps per month",
        "gap_total_hours_per_month": "AIS gap hours per month", "gap_total_distance_km_per_month": "distance dark per month",
        "gap_near_eez_count_per_month": "gaps near EEZ per month", "loitering_total_hours_per_month": "loitering hours per month",
        "loitering_total_distance_km_per_month": "loitering distance per month",
        "port_visit_count_per_month": "port visits per month", "fishing_hours_total_per_month": "fishing hours (total) per month",
        "encounter_count_per_month": "encounters per month", "encounter_total_hours_per_month": "encounter hours per month",
        "fishing_month_share": "share of months fishing"}
try:
    import joblib
    _B = joblib.load(BASE / "outputs" / "models" / "06_frozen_primary_model.joblib")
except Exception as _e:                                    # map still builds without the drivers
    print(f"  (frozen model not loaded - no indicator profile on the map: {_e})")
    _B = None


def driver_map(fd, key, k=3, min_z=0.5):
    """vessel_id -> [[indicator, z], ...] for the k indicators furthest from the typical development vessel."""
    f = fd / f"vessel_features_{key}_v2.csv"
    if _B is None or not f.exists():
        return {}
    d = pd.read_csv(f, low_memory=False, dtype={"vessel_id": str})
    feat, med = _B["features"], _B["medians"]
    X = d[feat].astype(float).fillna(med)
    for c in feat:
        if (X[c] >= 0).all() or (X[c].min() > -1):
            X[c] = np.log1p(X[c].clip(lower=0))
    Z = np.clip(_B["scaler"].transform(X), -50, 50)
    out = {}
    for vid, z in zip(d["vessel_id"], Z):
        idx = np.argsort(-np.abs(z))[:k]
        out[vid] = [[NICE.get(feat[j], feat[j]), round(float(z[j]), 1)] for j in idx if abs(z[j]) >= min_z]
    return out


BBOX = [[-5.5, 38.5], [-0.5, 47.5]]   # study area of 01_data_acquisition.py
PORTS = {"Mombasa": (-4.06, 39.67), "Lamu": (-2.27, 40.90), "Malindi": (-3.22, 40.12),
         "Kilifi": (-3.63, 39.85), "Shimoni": (-4.65, 39.38), "Vanga": (-4.66, 39.22)}

arg = sys.argv[sys.argv.index("--split") + 1] if "--split" in sys.argv else "both"
SPLITS = ["test", "dev"] if arg == "both" else [arg]
SPLITS = [s for s in SPLITS if (FEAT / f"risk_scores_{s}_final_flagged.csv").exists()]
# Each period: (features folder, processed folder, file key). The study periods come from data\;
# the most recent "since study" run of 09 (recorded in live\LATEST.txt) is added as a third period.
SRC = {s: (FEAT, PROC, s) for s in SPLITS}
LIVE_LABEL = None
latest = BASE / "live" / "LATEST.txt"
if arg == "both" and "--no-live" not in sys.argv and latest.exists():
    tag, _, LIVE_LABEL = latest.read_text(encoding="utf-8").strip().partition("|")
    lf = BASE / "live" / tag.strip() / "data"
    if (lf / "features" / "risk_scores_test_final_flagged.csv").exists():
        SRC = {"live": (lf / "features", lf / "processed", "test"), **SRC}
        SPLITS = ["live"] + SPLITS
    else:
        print(f"live\\LATEST.txt points to {tag} but its scores were not found - recent period skipped.")
if not SPLITS:
    raise SystemExit("No risk_scores_*_final_flagged.csv in data\\features - run 06f first.")
WARN = {}
def _status_warning(folder):
    f = folder / "data_status.json"
    try:
        return json.loads(f.read_text(encoding="utf-8")).get("warning", "") if f.exists() else ""
    except Exception:
        return ""
if "live" in SRC:                                # main map: the recent period's status
    WARN["live"] = _status_warning(BASE / "live" / tag.strip())
if "--label" in sys.argv and "test" in SRC:      # map built inside a live\<period> folder by 09
    WARN["test"] = _status_warning(BASE)
WARN = {k: v for k, v in WARN.items() if v}
for k, v in WARN.items():
    print(f"WARNING for period '{k}': {v}")
PNAME_PY = {"live": LIVE_LABEL or "Since study (recent)", "test": "2025 (test)", "dev": "2021-2024 (development)"}
print("Periods included:", ", ".join(PNAME_PY[s] for s in SPLITS))


def read(path, **kw):
    return pd.read_csv(path, low_memory=False, **kw) if path.exists() else None


def txt(x):
    return "" if x is None or (isinstance(x, float) and np.isnan(x)) else str(x).strip()


def mmsi_str(*vals):
    for v in vals:
        try:
            f = float(v)
            if f > 0:
                return str(int(f))
        except (TypeError, ValueError):
            continue
    return ""


EEZ_RE = re.compile(r"'eez':\s*\[([^\]]*)\]")


def in_kenya(regions):
    m = EEZ_RE.search(str(regions))
    return 1 if m and KENYA_EEZ in m.group(1) else 0


def day(ts):
    return ((pd.to_datetime(ts, utc=True, errors="coerce") - DAY0).dt.total_seconds() // 86400).astype("Int64")


# ---------------------------------------------------------------- shared labels
rav_m = read(FEAT / "rav_vessel_months.csv", dtype=str)
rav_l = read(FEAT / "rav_labels.csv", dtype=str)
osl = read(FEAT / "open_source_labels.csv", dtype=str)
iuu = read(FEAT / "iuu_positive_labels.csv", dtype=str)
# Registry labels (supervisor review, Dec 2026): "IUU-listed" only for a verified identity match;
# other list matches are shown as unresolved. Register gaps are shown as unverified, and vessels
# found on the IOTC register by manual search are not labelled.
VERIFIED_IUU_NAMES = {"PHOENIX"}
RAV_FOUND_MANUALLY = {"fd8f1a641-15f8-b4e6-db0f-ee4df39cf4a6"}   # FV GOLDEN FULL NO168 (on the RAV; name formatting)
# Manual registry checks reported in the thesis (Dec 2026). These override the automated 05c/05d labels so the
# map says the same as the text: vessel_id -> (IOTC register text or None to keep, list of registry tags).
REGISTRY_OVERRIDES = {
    "fd8f1a641-15f8-b4e6-db0f-ee4df39cf4a6": ("On IOTC RAV (found by manual search)", []),        # FV GOLDEN FULL NO168
    "89f34d8d5-5511-4d7a-5925-48455050c92d": ("IOTC register match unresolved",                    # MARINE ACE 1HO
                                              ["IOTC register match unresolved"]),
    "2d26aa452-2d4f-4cae-2ec4-377f85e88dcb": (None,                                                # COMARCO SWIFT
                                              ["IUU-list match disputed (shared IMO only)"]),
}
REGISTRY_TAGS = ("IUU-listed", "IUU-list match", "Not matched to IOTC", "IOTC register match")
iuu_verified = set()
iuu_ids = set()
if iuu is not None:
    for _, r in iuu[iuu["tier"].isin(["A", "B"])].iterrows():
        ids = {x.strip() for x in str(r.get("vessel_ids", "")).split(";") if x.strip()}
        iuu_ids |= ids
        if str(r.get("iuu_name", "")).strip().upper() in VERIFIED_IUU_NAMES:
            iuu_verified |= ids
alleged = set(osl["vessel_id"]) if osl is not None else set()


def register_status(split):
    """IOTC RAV status per vessel for this split, from 05c."""
    out = {}
    fdir, _, key = SRC[split]
    rm = rav_m if fdir == FEAT else read(fdir / "rav_vessel_months.csv", dtype=str)
    if rm is None:
        return out
    m = rm[rm["split"] == key]
    for vid, g in m.groupby("vessel_id"):
        st = set(g["status"])
        conf = set(g["confidence"].fillna(""))
        if "ON_RAV" in st:
            out[vid] = "On IOTC RAV"
        elif "NOT_ON_RAV" in st:
            out[vid] = ("Not on IOTC RAV" if "standard" in conf
                        else "Not on IOTC RAV (generic gear - lower confidence)")
        elif "NOT_ASSESSED_GEAR" in st:
            out[vid] = "Not assessed (non-IOTC gear)"
        else:
            out[vid] = "Not assessed (flag unknown / not searchable)"
    return out


# ---------------------------------------------------------------- fishing-vessel score with location (12)
LOCF = {"test": BASE / "regional" / "run_2025" / "data" / "features" / "risk_scores_test_location.csv",
        "live": BASE / "regional" / "run_2026" / "data" / "features" / "risk_scores_test_location.csv"}


def hrs(x):
    return f"{x:.0f} h" if x >= 1 else f"{x:.1f} h"


def loc_tags(r):
    t = []
    mk, m = float(r.get("fish_mpa_kenya_hours", 0) or 0), float(r.get("fish_mpa_hours", 0) or 0)
    if mk > 0:
        t.append(f"Protected area, Kenya EEZ · {hrs(mk)}")
    if m - mk > 0.05:
        t.append(f"Protected area, elsewhere · {hrs(m - mk)}")
    nt = float(r.get("fish_notake_hours", 0) or 0)
    if nt > 0:
        t.append(f"No-take area · {hrs(nt)}")
    i12 = float(r.get("fish_12nm_hours", 0) or 0)
    if i12 > 0:
        t.append(f"Within 12 nm · {hrs(i12)}")
    rs = float(r.get("fish_risk_share", 0) or 0)
    if rs > 0:
        t.append(f"GFW risk fishing · {100 * rs:.0f}%")
    er = int(float(r.get("encounter_risk_count", 0) or 0))
    if er > 0:
        t.append(f"Risk encounter × {er}")
    return t


def loc_scores(split):
    f = LOCF.get(split)
    d = read(f, dtype={"vessel_id": str}) if f is not None else None
    if d is None:
        return {}
    print(f"  [{split}] fishing-vessel score with location: {len(d):,} vessels ({f.relative_to(BASE)})")
    return {r["vessel_id"]: r for r in d.to_dict("records")}


# ---------------------------------------------------------------- build per split
vessels, events, months_all, months_by = [], [], set(), {}
for split in SPLITS:
    FD, PD_, key = SRC[split]
    s = pd.read_csv(FD / f"risk_scores_{key}_final_flagged.csv", low_memory=False, dtype={"vessel_id": str})
    idt = read(FD / f"vessel_identity_{key}.csv", dtype={"vessel_id": str})
    if idt is None and split != "live":
        idt = read(BASE / "ext" / "data" / "features" / f"vessel_identity_{split}.csv", dtype={"vessel_id": str})
    fish = read(FD / f"risk_scores_{key}_fishing.csv", dtype={"vessel_id": str})
    if idt is not None:
        keep = [c for c in ["vessel_id", "ais_name", "ais_flag", "mmsi", "ais_imo", "reg_imo", "reg_flag",
                            "gfw_geartype", "id_iotc_auth_any", "id_rfmo_auths", "id_flag_change_in_period",
                            "id_overlapping_identities", "id_ais_registry_flag_mismatch",
                            "id_owner_changes_in_period", "id_n_identities"] if c in idt.columns]
        s = s.merge(idt[keep].rename(columns={"mmsi": "id_mmsi"}), on="vessel_id", how="left")
    if fish is not None and "risk_score_fishing" in fish.columns:
        s = s.merge(fish[["vessel_id", "risk_score_fishing", "risk_band_fishing"]], on="vessel_id", how="left")
    reg = register_status(split)
    LS = loc_scores(split)
    DRV = driver_map(FD, key)
    pp_f = FD / f"eez_primary_population_{key}.csv"
    pp_ids = set(pd.read_csv(pp_f, dtype={"vessel_id": str})["vessel_id"]) if pp_f.exists() else set()
    unauth_std = set()
    rl = rav_l if FD == FEAT else read(FD / "rav_labels.csv", dtype=str)
    if rl is not None and "split" in rl.columns:
        r = rl[(rl["split"] == key) & rl["confidence"].str.contains("standard", na=False)]
        unauth_std = set(r["vessel_id"])

    # ---- events
    ev_frames, names = [], {}
    spec = {"gaps": "G", "loitering": "L", "encounters": "E", "port_visits": "P"}
    for stem, code in spec.items():
        p = PD_ / f"{stem}_{key}.csv"
        if not p.exists() and split == "test":
            p = BASE / "ext" / "data" / "processed" / f"{stem}_{split}.csv"   # test set is identical in ext
        d = read(p, dtype={"vessel_id": str})
        if d is None:
            print(f"  [{split}] {stem}: file not found - layer skipped")
            continue
        e = pd.DataFrame({"vessel_id": d["vessel_id"], "t": code, "d": day(d["start"]),
                          "lat": d["lat"].round(4), "lon": d["lon"].round(4),
                          "ke": d["regions"].map(in_kenya) if "regions" in d.columns else 0})
        e["h"] = 0.0
        e["x"] = None
        if code == "G":
            e["h"] = d.get("gap_duration_hours", 0)
            if "gap_on_position.lat" in d.columns:
                e["x"] = [[round(a, 4), round(b, 4)] if pd.notna(a) and pd.notna(b) else None
                          for a, b in zip(d["gap_on_position.lat"], d["gap_on_position.lon"])]
                e["lat"] = d.get("gap_off_position.lat", d["lat"]).round(4)
                e["lon"] = d.get("gap_off_position.lon", d["lon"]).round(4)
        elif code == "L":
            e["h"] = d.get("loitering_total_time_hours", 0)
        elif code == "E":
            e["h"] = (pd.to_datetime(d["end"], utc=True) - pd.to_datetime(d["start"], utc=True)).dt.total_seconds() / 3600
            e["x"] = d.get("encounter_vessel.name", pd.Series("", index=d.index)).map(txt)
        elif code == "P":
            e["h"] = d.get("port_visit_duration_hrs", 0)
            e["x"] = d.get("port_visit_start_anchorage.name", pd.Series("", index=d.index)).map(txt)
        e["h"] = pd.to_numeric(e["h"], errors="coerce").fillna(0).round(1)
        for vid, nm, fl in zip(d["vessel_id"], d.get("vessel_name", ""), d.get("vessel_flag", "")):
            if vid not in names and txt(nm):
                names[vid] = (txt(nm), txt(fl))
        ev_frames.append(e.dropna(subset=["d", "lat", "lon"]))
        print(f"  [{split}] {stem}: {len(e):,} events, {int(e['ke'].sum()):,} inside Kenya's EEZ")
    ev = pd.concat(ev_frames, ignore_index=True) if ev_frames else pd.DataFrame(
        columns=["vessel_id", "t", "d", "lat", "lon", "ke", "h", "x"])

    fe = read(PD_ / f"fishing_{key}.csv", dtype={"vessel_id": str})
    if fe is None and split == "test":
        fe = read(BASE / "ext" / "data" / "processed" / f"fishing_{split}.csv", dtype={"vessel_id": str})
    fish_months, pm = {}, set()
    if fe is not None and len(fe):
        fe["ym"] = pd.to_datetime(fe["date"], errors="coerce").dt.strftime("%Y-%m")
        for (vid, ym), h in fe.groupby(["vessel_id", "ym"])["hours"].sum().items():
            fish_months.setdefault(vid, {})[ym] = round(float(h), 1)
            months_all.add(ym)
            pm.add(ym)
        for vid, nm, fl in zip(fe["vessel_id"], fe.get("ship_name", ""), fe.get("flag", "")):
            if vid not in names and txt(nm):
                names[vid] = (txt(nm), txt(fl))

    # ---- vessels
    offset = len(vessels)
    index = {}
    hidden = []
    for _, r in s.iterrows():
        vid = r["vessel_id"]
        nm, fl = names.get(vid, ("", ""))
        name = txt(r.get("ais_name")) or nm or "(no name)"
        mm = mmsi_str(r.get("id_mmsi"), r.get("ssvid"), r.get("mmsi"))
        # MMSIs can be reused (634145000 was LUQINGYUANYU159 before KNS SHUPAVU), so the MMSI list is used
        # only when no name is recorded; otherwise the name decides.
        unnamed = name in ("", "(no name)") and not nm
        if STATE_NAME_RE.search(name) or STATE_NAME_RE.search(nm) or (unnamed and mm in STATE_MMSI):
            hidden.append(f"{name} ({mm or 'no MMSI'})")
            continue
        flag = txt(r.get("ais_flag")) or fl or txt(r.get("reg_flag"))
        idflags = [lab for col, lab in (("id_flag_change_in_period", "flag change"),
                                         ("id_overlapping_identities", "overlapping AIS identities"),
                                         ("id_ais_registry_flag_mismatch", "AIS/registry flag mismatch"),
                                         ("id_owner_changes_in_period", "owner change"))
                   if str(r.get(col, "")).lower() in ("true", "1", "1.0") or
                   (col == "id_owner_changes_in_period" and pd.to_numeric(r.get(col), errors="coerce") > 0)]
        tags = []
        if vid in iuu_verified:
            tags.append("IUU-listed (verified identity)")
        elif vid in iuu_ids or str(r.get("iuu_listed", "")).lower() == "true":
            tags.append("IUU-list match unresolved")
        if vid in alleged:
            tags.append("Named in 2021 media report")
        if vid in unauth_std and vid not in RAV_FOUND_MANUALLY:
            tags.append("Not matched to IOTC register (unverified)")
        reg_text = reg.get(vid, "")
        if vid in REGISTRY_OVERRIDES:
            o_reg, o_tags = REGISTRY_OVERRIDES[vid]
            tags = [t for t in tags if not t.startswith(REGISTRY_TAGS)] + o_tags
            if o_reg is not None:
                reg_text = o_reg
        cls = txt(r.get("gfw_shiptype")) or "UNKNOWN"
        rec = {"id": vid, "p": split, "n": name, "f": flag,
               "m": mmsi_str(r.get("id_mmsi"), r.get("ssvid"), r.get("mmsi")),
               "imo": mmsi_str(r.get("reg_imo"), r.get("ais_imo")),
               "c": cls, "g": txt(r.get("gfw_geartype")),
               "s": round(float(r["risk_score_stratified"]), 1), "b": txt(r["band_reported"]),
               "bm": txt(r["risk_band_stratified"]),
               "am": int(r["active_months"]) if pd.notna(r.get("active_months")) else None,
               "ne": int(r["n_events"]) if pd.notna(r.get("n_events")) else None,
               "fs": round(float(r["risk_score_fishing"]), 1) if pd.notna(r.get("risk_score_fishing")) else None,
               "fb": txt(r.get("risk_band_fishing")),
               "r": reg_text, "gi": str(r.get("id_iotc_auth_any", "")).lower() == "true",
               "ra": txt(r.get("id_rfmo_auths")), "idf": idflags, "tg": tags,
               "fm": fish_months.get(vid, {}), "pp": vid in pp_ids,
               "dr": DRV.get(vid)}
        lr = LS.get(vid)
        if lr is not None and pd.notna(lr.get("loc")):
            rec["ls"], rec["lb"] = round(float(lr["loc"]), 1), txt(lr.get("loc_band"))
            rec["lt"] = loc_tags(lr)
            rec["lh"] = {k: round(float(lr.get(c, 0) or 0), 1) for k, c in (
                ("f", "fish_event_hours"), ("mpa", "fish_mpa_hours"), ("mpak", "fish_mpa_kenya_hours"),
                ("nt", "fish_notake_hours"), ("i12", "fish_12nm_hours"))}
            rec["lh"]["rs"] = round(float(lr.get("fish_risk_share", 0) or 0), 3)
            rec["lh"]["er"] = int(float(lr.get("encounter_risk_count", 0) or 0))
        index[vid] = offset + len(index)
        vessels.append(rec)
    ev["vi"] = ev["vessel_id"].map(index)
    missing = int(ev["vi"].isna().sum())
    ev = ev.dropna(subset=["vi"])
    for row in ev.itertuples(index=False):
        events.append([int(row.vi), row.t, int(row.d), float(row.lat), float(row.lon), int(row.ke),
                       float(row.h), row.x if row.x not in ("", None) else None])
    ev_months = (DAY0 + pd.to_timedelta(ev["d"].astype(int), unit="D")).dt.strftime("%Y-%m")
    months_all |= set(ev_months)
    months_by[split] = sorted(m for m in (pm | set(ev_months)) if isinstance(m, str))
    print(f"  [{split}] vessels: {len(index):,} | events kept: {len(ev):,} (events of unscored or hidden vessels dropped: {missing:,})")
    if hidden:
        print(f"  [{split}] state/naval vessels not shown: {', '.join(sorted(set(hidden)))}")

# ---------------------------------------------------------------- EEZ boundary
eez = None
gj = next(iter(sorted([*EXTERNAL.glob("*eez*.geojson"), *EXTERNAL.glob("*eez*.json")])), None) if EXTERNAL.exists() else None
if gj is not None:
    geo = json.loads(gj.read_text(encoding="utf-8"))

    def rnd(c):
        return [rnd(x) for x in c] if isinstance(c[0], list) else [round(c[0], 4), round(c[1], 4)]
    for f in geo.get("features", []):
        f["geometry"]["coordinates"] = rnd(f["geometry"]["coordinates"])
        f["properties"] = {"name": f.get("properties", {}).get("geoname", "Kenyan EEZ")}
    eez = geo
    print(f"EEZ boundary: {gj.name}")
else:
    print("EEZ boundary: not found in data\\external - the study bounding box is drawn instead. "
          "Run 00b_get_kenya_eez.py and re-run this script for the real boundary.")

land = None
lf = EXTERNAL / "kenya_land.geojson"
if lf.exists():
    land = json.loads(lf.read_text(encoding="utf-8"))
    print(f"Land boundary: {lf.name} ({', '.join(f['properties'].get('name', '') for f in land.get('features', []))})")
else:
    print("Land boundary: data\\external\\kenya_land.geojson not found - land outline not drawn.")

data = {"land": land, "vessels": vessels, "events": events, "months": sorted(m for m in months_all if isinstance(m, str)),
        "day0": "2015-01-01", "eez": eez, "bbox": BBOX,
        "ports": [{"n": k, "lat": v[0], "lon": v[1]} for k, v in PORTS.items()],
        "built": pd.Timestamp.now().strftime("%d %B %Y"),
        "label": sys.argv[sys.argv.index("--label") + 1] if "--label" in sys.argv else None,
        "live_label": LIVE_LABEL, "pm": months_by, "warn": WARN}
def clean(o):
    """Replace NaN/inf with None so the page data is valid JSON."""
    if isinstance(o, float):
        return o if np.isfinite(o) else None
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return clean(float(o))
    return o


blob = json.dumps(clean(data), separators=(",", ":"), ensure_ascii=False).replace("</", "<\\/")
tpl_file = BASE / "scripts" / "08_map_template.html"
html = tpl_file.read_text(encoding="utf-8") if tpl_file.exists() else TEMPLATE
out = OUT / "kenya_vessel_risk_map.html"
out.write_text(html.replace("/*__DATA__*/null", blob), encoding="utf-8")
print(f"\nVessels: {len(vessels):,} | events: {len(events):,} | page size: {out.stat().st_size / 1e6:.1f} MB")
print(f"Saved {out.relative_to(BASE)} - double-click it to open in your browser.")
print("Done.")

