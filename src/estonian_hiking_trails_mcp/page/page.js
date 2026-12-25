"use strict";
/* The page on which the owner looks at all loops and says what they think. It gets the loops from the program on this computer and
   sends every change back at once. What could not be sent stays in the browser until the program answers again. */

const $ = (id) => document.getElementById(id);
const make = (tag, set = {}, ...inside) => {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(set)) if (k in e) e[k] = v; else e.setAttribute(k, v);
  e.append(...inside.filter((v) => v !== null && v !== undefined && v !== ""));
  return e;
};
const keep = {  // small things that the browser remembers; it may refuse
  get(key, other) { try { return JSON.parse(localStorage.getItem(key)) ?? other; } catch { return other; } },
  set(key, value) { try { localStorage.setItem(key, JSON.stringify(value)); } catch { /* then not */ } },
  drop(key) { try { localStorage.removeItem(key); } catch { /* then not */ } },
  all(begin) { try { return Object.keys(localStorage).filter((k) => k.startsWith(begin)); } catch { return []; } },
};

const VERDICTS = { good: ["✓", "Good"], maybe: ["?", "Maybe"], no: ["✕", "No"] };
const COLOURS = { good: "#12813a", maybe: "#8a2fc9", no: "#7c838a", "": "#0b57d0" };  // of the loops on the map
const WHICH = {
  todo: ["To do", (l) => !isSaid(l)], good: ["Good", (l) => said(l).verdict === "good"], maybe: ["Maybe", (l) => said(l).verdict === "maybe"],
  no: ["No", (l) => said(l).verdict === "no"], mended: ["Mended", (l) => Boolean(l.was)], all: ["All", () => true],
};
const BASES = { map: "Map", photo: "Photo", relief: "Relief", trees: "Trees" };

let data, loops, remarks = {}, old = true, now = null, set = 0, which = "todo", span = null, words = "", sent = "", version = null;
const LAND = { id: "land" };  // what is said about places where no loop runs
const said = (loop) => remarks[loop.id] ?? { verdict: "", comment: "", spots: [] };
const isSaid = (loop) => { const s = said(loop); return Boolean(s.verdict || s.comment.trim() || s.spots.length); };
const inSet = (loop) => loop.set === set;
const within = (loop, [from, to]) => loop.km >= from && loop.km < to;
const inSpan = (loop) => !span || within(loop, span);
const found = (loop) => !words || words.split(/\s+/).every((w) => ` ${loop.n} ${plain(`${loop.name} ${said(loop).comment} ${said(loop).spots.map((s) => s.words).join(" ")}`)}`.includes(/^\d+$/.test(w) ? ` ${w} ` : w));
const listed = (loop) => (words ? found(loop) : inSet(loop)) && inSpan(loop);  // a word finds loops of every set
const shown = () => loops.filter((l) => l === now || (WHICH[which][1](l) && listed(l)));
const plain = (text) => text.toLowerCase().normalize("NFD").replace(/[\u0300-\u036f]/g, "");
const metres = (m) => (m >= 950 ? `${(m / 1000).toFixed(1)} km` : `${Math.round(m)} m`);

/* ------------------------------------------------------------------ the map: easting and northing, as the Estonian tiles are cut */

const CORNER = { x: 40500, y: 5993000, side: 1024000 };  // south-west corner of the only tile of level 0, and its side in metres
const crs = L.extend({}, L.CRS.Simple, {
  transformation: new L.Transformation(1 / 4000, -CORNER.x / 4000, -1 / 4000, (CORNER.y + CORNER.side) / 4000),
});
const at = ([x, y]) => L.latLng(y, x);
const Tiles = L.TileLayer.extend({
  getTileUrl({ x, y, z }) {
    const { name, ext } = this.options;
    if (name) return `https://tiles.maaamet.ee/tm/tms/1.0.0/${name}@LEST/${z}/${x}/${2 ** z - 1 - y}.${ext}`;
    const side = CORNER.side / 2 ** z, west = CORNER.x + x * side, north = CORNER.y + CORNER.side - y * side;
    return "https://kaart.maaamet.ee/wms/fotokaart?service=WMS&version=1.1.1&request=GetMap&layers=nDSM&styles=&srs=EPSG:3301" +
      `&bbox=${west},${north - side},${west + side},${north}&width=256&height=256&format=image/png`;
  },
});
const tiles = (more) => new Tiles("", { maxZoom: 14, maxNativeZoom: 14, keepBuffer: 3, referrerPolicy: "no-referrer", attribution: `Maa- ja Ruumiamet ${new Date().getFullYear()}`, ...more });
const bases = {
  map: tiles({ name: "epk_vv", ext: "png" }), photo: tiles({ name: "foto", ext: "jpg" }),
  relief: tiles({ name: "reljeef", ext: "png", maxNativeZoom: 13 }), trees: tiles({ minZoom: 10 }),
};
const map = L.map("map", { crs, minZoom: 5, maxZoom: 14, keyboard: false, doubleClickZoom: false, zoomControl: true, attributionControl: false, wheelPxPerZoomLevel: 90 });
L.control.attribution({ prefix: false }).addTo(map);
L.control.scale({ imperial: false, maxWidth: 160 }).addTo(map);
for (const [k, name] of ["zones", "trails", "others", "glow", "under", "line"].entries()) {
  map.createPane(name).style.zIndex = 350 + 10 * k;
  if (name !== "zones") map.getPane(name).style.pointerEvents = "none";
}
const drawn = Object.fromEntries(["trails", "zones", "others", "loop", "glow", "spots"].map((k) => [k, L.layerGroup().addTo(map)]));
const canvas = L.canvas({ pane: "others", padding: 0.4 });

function setBase(name) {
  for (const b of Object.values(bases)) b.remove();
  bases[name].addTo(map);
  if (name === "trees" && map.getZoom() < 10) map.setZoom(10);
  for (const b of $("base").children) b.setAttribute("aria-pressed", b.name === name);
  keep.set("base", name);
  legend();
}

function legend() {
  const key = (colour, text, area) => { const k = make("i", { className: `key${area ? " area" : ""}` }); k.style.background = colour; return make("span", {}, k, text); };
  const out = now ? [] : [key(COLOURS[""], "to do"), key(COLOURS.good, "good"), key(COLOURS.maybe, "maybe"), key(COLOURS.no, "no")];
  out.push(key("#c81414", "closed zone", true), key("#f08200", "marked trail"));
  if (keep.get("base") === "trees") out.push(make("span", {}, "White: under 2 m, green: 2 to 9 m, yellow to red: forest"));
  $("legend").replaceChildren(...out);
}

/* What lies where on a loop. The parts of the line follow each other. */
function shape(loop) {
  if (loop.shape) return loop.shape;
  const points = loop.parts.flatMap(([, p], i) => (i ? p.slice(1) : p)), along = [0];
  for (let i = 1; i < points.length; i++) along.push(along[i - 1] + Math.hypot(points[i][0] - points[i - 1][0], points[i][1] - points[i - 1][1]));
  return (loop.shape = { points, along, box: L.latLngBounds(points.map(at)), long: along[along.length - 1] });
}
function stretch(loop, from, to) {
  const { points, along, long } = shape(loop), f = long / loop.metres * 1000, a = Math.min(from * f, long), b = Math.min(to * f, long);
  const spot = (m) => {
    const i = Math.max(1, along.findIndex((v) => v >= m)), t = (m - along[i - 1]) / (along[i] - along[i - 1] || 1);
    return [0, 1].map((k) => points[i - 1][k] + t * (points[i][k] - points[i - 1][k]));
  };
  return [spot(a), ...points.filter((_, i) => along[i] > a && along[i] < b), spot(b)];
}
function nearest(loop, { lat: y, lng: x }) {
  const { points, along, long } = shape(loop);
  let best = { metres: Infinity, km: 0 };
  for (let i = 1; i < points.length; i++) {
    const [ax, ay] = points[i - 1], dx = points[i][0] - ax, dy = points[i][1] - ay;
    const t = Math.max(0, Math.min(1, ((x - ax) * dx + (y - ay) * dy) / (dx * dx + dy * dy || 1))), d = Math.hypot(x - ax - t * dx, y - ay - t * dy);
    if (d < best.metres) best = { metres: d, km: (along[i - 1] + t * Math.hypot(dx, dy)) / long * loop.metres / 1000 };
  }
  return best;
}

function drawAll() {
  drawn.others.clearLayers();
  tags = [];
  if (now && !$("others").firstChild.checked) return;
  for (const l of shown()) if (l !== now) {
    const verdict = said(l).verdict, color = COLOURS[verdict];
    L.polygon(shape(l).points.map(at), { renderer: canvas, color, weight: now ? 2 : 2.5, opacity: verdict === "no" ? 0.6 : 0.9, fillOpacity: now ? 0 : 0.07, interactive: false }).addTo(drawn.others);
    const tag = L.marker(at(middle(l)), { icon: L.divIcon({ className: `tag ${verdict || "todo"}`, html: String(l.n), iconSize: null }), title: `${l.name}, ${l.km} km`, riseOnHover: true });
    tag.on("click", () => open(l)).addTo(drawn.others);
    tags.push([tag, 5 + 4 * String(l.n).length]);
  }
  thin();
}
/* Of numbers that would lie on each other only the first one shows. The others come when one looks closer. */
let tags = [];
function thin() {
  const there = [];
  for (const [tag, half] of tags) {
    const sign = tag.getElement();
    if (!sign) return;  // the map is not there yet
    const { x, y } = map.latLngToContainerPoint(tag.getLatLng()), free = there.every(([a, b, w]) => Math.abs(x - a) >= half + w || Math.abs(y - b) >= 15);
    sign.style.visibility = free ? "" : "hidden";
    if (free) there.push([x, y, half]);
  }
}
map.on("zoomend", thin);
map.on("load", () => setTimeout(thin));
/* Where the number of a loop stands: on its line, at the point nearest to its middle, so that it is clear whose it is. */
function middle(loop) {
  const { points } = shape(loop), [x, y] = [0, 1].map((k) => points.reduce((sum, p) => sum + p[k], 0) / points.length);
  return (loop.middle ??= points.reduce((best, p) => (Math.hypot(p[0] - x, p[1] - y) < Math.hypot(best[0] - x, best[1] - y) ? p : best)));
}
function hint(loop) {  // the row under the mouse, on the map of all loops
  if (now) return;
  drawn.glow.clearLayers();
  if (loop) L.polygon(shape(loop).points.map(at), { pane: "glow", color: "#ffd900", weight: 12, opacity: 0.9, fill: false, interactive: false }).addTo(drawn.glow);
}

function drawLoop() {
  for (const k of ["loop", "glow"]) drawn[k].clearLayers();
  drawSpots();
  if (!now) return;
  const add = (points, style) => L.polyline(points.map(at), { interactive: false, lineCap: "butt", ...style }).addTo(drawn.loop);
  if (now.was && old) add(now.was.line, { pane: "under", color: "#111", weight: 2, dashArray: "1 5", lineCap: "round" });
  add(shape(now).points, { pane: "under", color: "#fff", weight: 9, opacity: 0.9, lineCap: "round" });
  for (const [ground, points] of now.parts) {
    const none = data.wild.includes(ground);  // no way is mapped there
    if (none) add(points, { pane: "line", color: "#fff", weight: 5 });
    add(points, { pane: "line", color: data.ground[ground]?.[0] ?? "#3c3c3c", weight: 5, dashArray: none ? "8 6" : null });
  }
  const mark = (where, text, look, size) => L.marker(at(where), { interactive: false, icon: L.divIcon({ className: look, html: text, iconSize: [size, size] }) }).addTo(drawn.loop);
  for (let km = 1; km < now.metres / 1000 - 0.2; km++) mark(stretch(now, km, km)[0], String(km), "km-mark", 20);
  mark(shape(now).points[0], "S", "start-mark", 24);
  for (const s of now.sights) L.circleMarker(at(s.at), { radius: 6, color: "#fff", weight: 2, fillColor: "#0b57d0", fillOpacity: 1 }).bindTooltip(`${s.name}, ${s.what}`).addTo(drawn.loop);
}

function hideLine() {
  for (const pane of ["under", "line"]) map.getPane(pane).style.display = now && $("bare").firstChild.checked ? "none" : "";
}

function drawSpots() {
  drawn.spots.clearLayers();
  for (const [i, s] of said(now ?? LAND).spots.entries()) {
    const pin = L.marker(at([s.x, s.y]), { icon: L.divIcon({ className: "spot-mark", html: String(i + 1), iconSize: [24, 24] }), zIndexOffset: 500 });
    if (s.words) pin.bindTooltip(make("span", {}, s.words));
    pin.addTo(drawn.spots);
  }
}

/* ------------------------------------------------------------------ a click on the map */

function popup(where, ...inside) {
  L.popup({ minWidth: 240, maxWidth: 320 }).setLatLng(where).setContent(make("div", { className: "popup" }, ...inside)).openOn(map);
}
function loopsAt(where) {
  const reach = 9 * 4000 / 2 ** map.getZoom();
  return shown().filter((l) => l !== now && shape(l).box.pad(0.02).contains(where)).map((l) => [nearest(l, where).metres, l]).filter(([m]) => m <= reach).sort((a, b) => a[0] - b[0]).map(([, l]) => l);
}
const picks = (some) => make("div", { className: "many" }, ...some.slice(0, 15).map((l) => make("button", { className: "pick", onclick: () => open(l) }, `${l.n} · ${l.name}, ${l.km} km`)));

map.on("click", ({ latlng }) => {
  const others = !now || $("others").firstChild.checked ? loopsAt(latlng) : [], loop = now ?? LAND;
  if (!now && others.length === 1) return open(others[0]);
  const near = now ? nearest(now, latlng) : { metres: Infinity }, ask = now ? "What about this spot?" : "What about this place?";
  const input = make("input", { placeholder: ask, "aria-label": ask, maxLength: 2000 });
  const form = make("form", { onsubmit(e) {
    e.preventDefault();
    if (!input.value.trim()) return input.focus();
    say(loop, { spots: [...said(loop).spots, { x: latlng.lng, y: latlng.lat, km: near.metres <= 100 ? near.km : null, words: input.value.trim() }] });
    map.closePopup();
    if (loop === (now ?? LAND)) { drawSpots(); if (now) spotList(); else welcome(); }
  } }, input, make("button", { className: "main" }, "Add"));
  const where = !now ? (others.length ? `${others.length} loops here` : "No loop here") : near.metres <= 100 ? `km ${near.km.toFixed(2)} of this loop` : `${metres(near.metres)} from this loop`;
  popup(latlng, make("p", {}, where), others.length ? picks(others) : "", form);
  if ((now || !others.length) && matchMedia("(hover: hover)").matches) input.focus();  // on a phone the keyboard would jump up
});

/* ------------------------------------------------------------------ the list */

const icon = (loop) => {
  const p = shape(loop).points, step = Math.ceil(p.length / 60), some = p.filter((_, i) => i % step === 0);
  const xs = some.map((v) => v[0]), ys = some.map((v) => v[1]), x0 = Math.min(...xs), y1 = Math.max(...ys), f = 26 / Math.max(Math.max(...xs) - x0, y1 - Math.min(...ys));
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg"), line = document.createElementNS("http://www.w3.org/2000/svg", "polygon");
  svg.setAttribute("viewBox", "-2 -2 30 30"); svg.setAttribute("aria-hidden", "true");
  line.setAttribute("points", some.map(([x, y]) => `${((x - x0) * f).toFixed(1)},${((y1 - y) * f).toFixed(1)}`).join(" "));
  svg.append(line);
  return svg;
};
const mark = (loop) => {
  const s = said(loop), [sign, name] = VERDICTS[s.verdict] ?? (isSaid(loop) ? ["•", "commented"] : loop.was ? ["↻", "mended"] : ["", ""]);
  return make("span", { className: `mark ${s.verdict || "said"}`, title: name, "aria-label": name }, sign);
};
function row(loop) {
  loop.row ??= make("button", { className: "row", onclick: () => open(loop), onmouseenter: () => hint(loop), onmouseleave: () => hint(null) }, make("span", { className: "n" }, String(loop.n)), icon(loop),
    make("span", { className: "name", title: loop.name }, loop.name.replace(/^.*? loop( by )?/, "").replace(/^./, (c) => c.toUpperCase()) || "Loop"), make("span", { className: "km" }, `${loop.km.toFixed(1)} km`), make("span"));
  loop.row.lastChild.replaceWith(mark(loop));
  loop.row.setAttribute("aria-current", loop === now);
  return loop.row;
}
function list() {
  const some = shown(), out = [];
  let place = null, head = null, n = 0;
  for (const l of some) {
    if (l.place !== place) { place = l.place; n = 0; head = make("span"); out.push(make("h2", {}, place, head)); }
    head.textContent = String(++n);
    out.push(row(l));
  }
  $("rows").replaceChildren(...(out.length ? out : [make("p", { className: "none" }, which === "todo" && !words ? "Nothing left to do here." : "No loop fits.")]));
  counts();
}
function counts() {
  const mine = loops.filter(inSet), done = mine.filter(isSaid).length, inside = loops.filter(listed);
  $("done").firstChild.style.width = `${100 * done / mine.length}%`;
  $("count").textContent = `${done} of ${mine.length} loops done`;
  $("which").replaceChildren(...Object.entries(WHICH).map(([k, [name, fits]]) =>
    make("button", { "aria-pressed": k === which, onclick: () => { which = k; list(); drawAll(); } }, `${name} `, make("b", {}, String(inside.filter(fits).length)))));
}

/* The loops come in sets, by length: the long ones run over the ground of the shorter ones again. */
function turn(to) {
  if (to !== set) span = null;
  set = to;
  keep.set("set", set);
  if (which === "todo" && !loops.some((l) => inSet(l) && !isSaid(l))) which = "all";
  const many = data.sets.map((_, i) => loops.filter((l) => l.set === i).length), press = (on, act, ...inside) => make("button", { "aria-pressed": on, onclick: act }, ...inside);
  $("sets").hidden = many.filter(Boolean).length < 2;
  $("sets").replaceChildren(...data.sets.map(([a, b], i) => press(i === set, () => { turn(i); open(null); }, `${a}–${b} km`, make("b", {}, String(many[i])))));
  const km = loops.filter((l) => l.set === set).map((l) => l.km), low = Math.min(data.sets[set][0], ...km.map(Math.floor)), high = Math.max(data.sets[set][1], ...km.map((v) => Math.floor(v) + 1));
  const cuts = [low, ...[5, 7, 10].filter((v) => v > low && v < high), high];
  const spans = cuts.slice(1).map((b, i) => [cuts[i], b]).filter((s) => loops.some((l) => inSet(l) && within(l, s)));
  $("length").hidden = spans.length < 2;
  $("length").replaceChildren(...[null, ...spans].map((s) => press(String(s) === String(span), () => { span = s; turn(set); list(); drawAll(); if (!now) fitAll(); }, s ? `${s[0]}–${s[1]} km` : "Any length")));
}

/* ------------------------------------------------------------------ the loop */

function open(loop) {
  const before = now;
  now = loop;
  document.body.classList.toggle("one", Boolean(loop));
  if (loop && !inSet(loop)) turn(loop.set);
  $("bare").hidden = !loop;
  $("bare").firstChild.checked = false;
  hideLine();
  map.closePopup();
  history.replaceState(null, "", loop ? `#${loop.n}` : location.pathname);
  document.title = loop ? `${loop.n} · ${loop.name}` : $("title").textContent;
  if (before) row(before);
  list();
  drawAll(); drawLoop(); legend();
  if (loop) show(loop); else welcome();
  scrollTo(0, 0);
  (loop ?? before)?.row?.scrollIntoView({ block: "nearest" });
  $("loop").scrollTop = 0;
  if (loop) map.fitBounds(shape(loop).box, { padding: [50, 50], maxZoom: 12, animate: false }); else fitAll();
}
function fitAll() {
  map.options.zoomSnap = 0.25;  // the map of all loops may be a little soft, so that it fills the window
  map.fitBounds(whole(), { paddingTopLeft: [24, 56], paddingBottomRight: [24, 40], animate: false });
  map.options.zoomSnap = 1;
}
const whole = () => { const some = shown(); return (some.length ? some : loops.filter(inSet)).reduce((b, l) => b.extend(shape(l).box), L.latLngBounds([])); };
function step(by) {
  const some = shown(), i = some.indexOf(now);
  const to = now ? some[i + by] : some[by > 0 ? 0 : some.length - 1];
  if (to) open(to);
}

function welcome() {
  const mine = loops.filter(inSet), left = mine.filter((l) => !isSaid(l)).length, [short, long] = ["min", "max"].map((f) => Math[f](...mine.map((l) => l.km))), keys = [["1 2 3", "good, maybe, no"], ["→ ←", "next and previous loop"], ["C", "write a comment, Esc to leave it"], ["M P R T", "map, photo, relief, trees"], ["A", "show all loops on the map"], ["H", "hide the line, to see the ground under it"], ["Esc", "back to all loops"]];
  $("loop").replaceChildren(make("div", { className: "welcome" }, make("h2", {}, `${mine.length} loops`),
    make("p", {}, `${short.toFixed(1)} to ${long.toFixed(1)} km long, ${data.area}. ${set ? "They are a set of their own: part of the way they run where shorter loops run too. " : ""}Pick one in the list or on the map, say what you think of it, and go on to the next.`),
    make("p", {}, "Click on the map to say something about a spot: of the open loop, or of land where no loop runs. Every word is saved on this computer as you type."),
    make("p", {}, make("button", { className: "main", onclick: () => step(1) }, left === mine.length ? "Start with the first one" : left ? "Go on" : "Look again")),
    ...(said(LAND).spots.length ? [make("h3", {}, "What you said about other places"), make("ul", { className: "spots", id: "spots" })] : []),
    make("p", { className: "state" }, make("span"), make("span", { id: "state", role: "status" }, sent)),
    make("h3", { className: "keys-head" }, "Keys"), make("div", { className: "keys" }, ...keys.flatMap(([k, text]) => [make("span", {}, ...k.split(" ").flatMap((v) => [make("kbd", {}, v), " "])), make("span", {}, text)])),
    make("p", { className: "sum" }, `Map data of ${data.data_date}: Maa- ja Ruumiamet, Keskkonnaagentuur, RMK; © OpenStreetMap contributors. Nobody has walked these loops.`)));
  if (said(LAND).spots.length) spotList();
}

function show(loop) {
  const s = said(loop), some = shown(), i = some.indexOf(loop);
  const text = make("textarea", { id: "comment", value: s.comment, placeholder: "What do you think of this loop?", "aria-label": "Comment", maxLength: 20000, oninput: () => say(loop, { comment: text.value }) });
  const verdict = make("div", { className: "verdict", role: "group", "aria-label": "Verdict" }, ...Object.entries(VERDICTS).map(([k, [sign, name]], n) =>
    make("button", { className: k, name: k, "aria-pressed": s.verdict === k, onclick: () => judge(k) }, `${sign} ${name}`, make("kbd", {}, String(n + 1)))));
  const ground = Object.entries(loop.ground).filter(([, v]) => v > 0).sort((a, b) => b[1] - a[1]), bar = make("div", { className: "bar", "aria-hidden": "true" });
  const kinds = ground.map(([k, v]) => {
    const colour = data.ground[k]?.[0] ?? "#3c3c3c", dash = data.wild.includes(k) ? " dashes" : "", piece = make("i", { className: dash.trim(), title: `${data.ground[k]?.[1] ?? k} ${Math.round(100 * v)} %` }), sw = make("i", { className: `sw${dash}` });
    for (const v of [piece, sw]) { v.style.background = colour; v.style.setProperty("--ground", colour); }
    piece.style.flex = String(v);
    bar.append(piece);
    return make("li", {}, sw, data.ground[k]?.[1] ?? k, make("span", { className: "num" }, `${Math.round(100 * v)} %`));
  });
  const facts = [
    loop.along_ridges >= 0.05 && `${Math.round(100 * loop.along_ridges)} % along ridges and edges`,
    loop.walked_before >= 0.02 && `You have walked ${Math.round(100 * loop.walked_before)} % of it`,
    loop.on_marked_trails >= 0.02 && `${Math.round(100 * loop.on_marked_trails)} % on marked trails`,
    loop.unsure_km >= 0.05 && `${metres(1000 * loop.unsure_km)} on ways that only one map shows; they may be gone`,
    loop.private_parcels && `Over ${loop.private_parcels} private ${loop.private_parcels === 1 ? "parcel" : "parcels"}`,
  ].filter(Boolean);
  const others = (some, first, between, last = "") => (some.length ? [some.flatMap(([n, m], i) => {  // which loops use the same way, with what was said of them
    const sign = VERDICTS[said(loops.find((l) => l.n === n)).verdict]?.[0];
    return [i ? ", " : first, `${metres(m)} ${between} `, make("a", { href: `#${n}` }, String(n)), sign ? ` ${sign}` : ""];
  }).concat(last)] : []);
  facts.push(...others(loop.shares, "Shares ", "with loop"), ...others(loop.over, "Uses ", "of loop", ` in the set of ${data.sets[0].join("–")} km`));
  const note = ({ on, words }) => {
    if (!on.length) return make("li", {}, make("p", {}, words));
    const b = make("button", { onclick: () => glow(loop, on, b) }, make("span", { className: "num" }, `km ${on.map(([a, z]) => (a === z ? a : `${a}–${z}`)).join(", ")}`), ` ${words}`);
    return make("li", {}, b);
  };
  $("loop").replaceChildren(
    make("div", { className: "steps" }, make("button", { className: "plain back", onclick: () => open(null) }, "All loops"),
      make("button", { className: "plain", disabled: i <= 0, onclick: () => step(-1), title: "Previous loop (←)" }, "← Previous"), make("button", { className: "plain", disabled: i >= some.length - 1, onclick: () => step(1), title: "Next loop (→)" }, "Next →")),
    make("h2", {}, make("span", { className: "num" }, `${loop.n} `), loop.name),
    make("p", { className: "sum num" }, make("b", {}, `${loop.km.toFixed(1)} km`), ` · about ${clock(loop.walking_hours)} · ${loop.climb_m} m up`),
    ...before(loop), verdict, text,
    make("p", { className: "state" }, make("span", {}, "Click the map to comment on a spot"), make("span", { id: "state", role: "status" }, sent)),
    make("ul", { className: "spots", id: "spots" }),
    ...loop.zones.map((z) => make("p", { className: "shut" }, make("b", {}, `Closed ${z.closed}`), `: ${z.name}, ${metres(z.metres)} of the loop from km ${z.on[0]}`)),
    make("h3", {}, "Ground"), bar, make("ul", { className: "kinds" }, ...kinds),
    make("h3", {}, "About it"), make("ul", { className: "facts" }, ...facts.map((f) => make("li", {}, ...[f].flat())), make("li", {}, `Start ${loop.start}: ${loop.start_place}`)),
    ...(loop.sights.length ? [make("h3", {}, "On the way"), make("p", {}, [...new Set(loop.sights.map((v) => `${v.name} (${v.what})`))].join(", "))] : []),
    ...(loop.notes.length ? [make("h3", {}, "To look at on site"), make("ul", { className: "notes" }, ...loop.notes.map(note))] : []),
    make("p", { className: "foot" }, make("a", { className: "plain", href: `gpx/${loop.id}.gpx`, download: "" }, "GPX file"), make("span", {}, loop.id)));
  spotList();
}
/* What a mended loop was, what was said of it then, and what has come of that. */
function before(loop) {
  if (!loop.was) return [];
  const { comment, spots } = said(loop.was), verdict = said(loop.was).verdict || loop.was.verdict, sign = VERDICTS[verdict];
  const met = ({ x, y }) => loop.was.wishes.find(({ at: [a, b] }) => Math.hypot(a - x, b - y) < 1)?.met;
  return [make("section", { className: "was" },
    make("p", {}, make("b", {}, "Mended"), `: it was ${loop.was.km.toFixed(1)} km, and ${Math.round(100 * loop.was.left)} % of that is still the same. Then you said`, sign ? make("b", { className: verdict }, ` ${sign[0]} ${sign[1]}`) : "", comment.trim() ? `: “${comment.trim()}”` : sign ? "." : ":"),
    make("ul", {}, ...spots.map((s) => {
      const [look, sayso] = { true: ["yes", "✓ done"], false: ["not", "✗ not done"] }[met(s)] ?? ["", ""];
      return make("li", {}, make("button", { onclick: () => map.setView(at([s.x, s.y]), Math.max(12, map.getZoom())), title: "Show it on the map" }, s.words || "a spot"), sayso ? make("span", { className: look }, ` ${sayso}`) : "");
    })),
    make("label", {}, make("input", { type: "checkbox", checked: old, onchange: (e) => { old = e.target.checked; drawLoop(); } }), " show how it was, as dots"))];
}
const clock = (hours) => { const m = Math.max(10, Math.round(hours * 6) * 10); return m < 60 ? `${m} min` : `${Math.floor(m / 60)} h${m % 60 ? ` ${m % 60} min` : ""}`; };

function spotList() {
  const loop = now ?? LAND, change = (i, words) => say(loop, { spots: said(loop).spots.flatMap((s, k) => (k !== i ? [s] : words === null ? [] : [{ ...s, words }])) });
  $("spots").replaceChildren(...said(loop).spots.map((s, i) => make("li", {},
    make("button", { className: "pin", title: "Show it on the map", onclick: () => map.setView(at([s.x, s.y]), Math.max(12, map.getZoom())) }, String(i + 1)),
    make("span", { className: "where", title: s.at ?? "" }, s.km === null || s.km === undefined ? (now ? "beside" : "place") : `km ${s.km.toFixed(2)}`),
    make("input", { value: s.words, "aria-label": `Spot ${i + 1}`, maxLength: 2000, oninput: (e) => change(i, e.target.value), onchange: drawSpots }),
    make("button", { className: "off", title: "Remove this spot", "aria-label": `Remove spot ${i + 1}`, onclick: () => { change(i, null); drawSpots(); spotList(); } }, "×"))));
}

function glow(loop, on, button) {
  const was = button.getAttribute("aria-pressed") === "true";
  for (const b of $("loop").querySelectorAll(".notes button")) b.removeAttribute("aria-pressed");
  drawn.glow.clearLayers();
  if (was) return;
  button.setAttribute("aria-pressed", "true");
  const box = L.latLngBounds([]);
  for (const [a, b] of on) {
    const points = stretch(loop, Math.max(0, a - 0.02), b + 0.02).map(at);
    L.polyline(points, { pane: "glow", color: "#ffd900", weight: 22, opacity: 0.85, interactive: false }).addTo(drawn.glow);
    points.forEach((p) => box.extend(p));
  }
  map.fitBounds(box, { padding: [120, 120], maxZoom: 13 });
}

function judge(verdict) {
  if (!now) return;
  say(now, { verdict: said(now).verdict === verdict ? "" : verdict });
  for (const b of $("loop").querySelectorAll(".verdict button")) b.setAttribute("aria-pressed", b.name === said(now).verdict);
}

/* ------------------------------------------------------------------ saving */

/* What the program has not confirmed yet is kept in the browser, each remark under a name of its own: the part of the park, the loop, and
   the window in which it was typed. So no other window and no other part of the park can take its place. Only what was changed here is sent,
   and if it had to wait, how long ago that was: the program puts it together with what other windows say, and answers what counts now. */
const waiting = new Map();  // by these names: the loop's id, what was changed, and when each of that was typed
const me = `${Date.now().toString(36)}${Math.random().toString(36).slice(2, 7)}`;  // this window
let timer = 0, sending = false, typed = 0, seen = "";  // how often something was said here; which remarks of the program this window has
const nameOf = (id, window = me) => `unsent/${data.area}/${id}/${window}`;
const isWaiting = (id) => [...waiting.values()].some((v) => v.id === id);
function hold(name, one) { waiting.set(name, one); keep.set(name, one); }
/* How many milliseconds ago each part was typed. An older version of this page kept one time for all of them. */
const ago = (when) => (typeof when === "number" ? Math.max(1, Date.now() - when) : Object.fromEntries(Object.entries(when).map(([part, at]) => [part, ago(at)])));
const newest = (one) => (typeof one.when === "number" ? one.when : Math.max(...Object.values(one.when)));
const news = (reply) => { const v = reply.headers.get("X-Loops"); if (v && version && v !== version) $("news").hidden = false; return reply; };

function say(loop, change) {
  remarks[loop.id] = { ...said(loop), ...change };
  const one = waiting.get(nameOf(loop.id)), when = Object.fromEntries(Object.keys(change).map((part) => [part, Date.now()]));
  hold(nameOf(loop.id), { ...one, id: loop.id, said: { ...one?.said, ...change }, when: { ...one?.when, ...when } });
  typed += 1;
  state("Saving …");
  if (loop !== LAND) { row(loop); counts(); }
  clearTimeout(timer);
  timer = setTimeout(send, 350);
}
async function send() {
  if (sending) return;
  sending = true;
  clearTimeout(timer);
  let fault = null;
  for (const [name, one] of waiting) {
    try {
      const body = JSON.stringify({ ...one.said, area: data.area, ...(one.waited && { ago: ago(one.when) }) });
      const small = new Blob([body]).size < 60000;  // the browser finishes only so much for a window that is closed, and refuses more
      const reply = await fetch(`remarks/${one.id}`, { method: "PUT", headers: { "Content-Type": "application/json" }, body, keepalive: small });
      if (!reply.ok) throw new Error((await reply.json().catch(() => ({}))).error ?? `answer ${reply.status}`);
      const kept = await news(reply).json();
      if (waiting.get(name) !== one) continue;  // more was typed meanwhile
      waiting.delete(name);
      if (JSON.stringify(keep.get(name, {}).when) === JSON.stringify(one.when)) keep.drop(name);
      if (isWaiting(one.id)) continue;
      const before = remarks[one.id];
      remarks[one.id] = kept;
      if (one.id === (now ?? LAND).id) freshen(before);
    } catch (e) {
      fault ??= e;
      if (e instanceof TypeError) break;  // nobody answers; else it is about this remark alone, and the others go on
    }
  }
  sending = false;
  $("alarm").hidden = !fault;
  if (fault) {
    for (const one of waiting.values()) one.waited = true;
    state("Not saved yet");
    $("alarm").replaceChildren(...(fault instanceof TypeError ? ["Not saved: the program behind this page does not answer. Your words are kept in this browser and are saved as soon as it runs again: ", make("code", {}, "uv run estonian-hiking-trails-mcp review")] : [`Not saved: ${fault.message}. Your words are kept in this browser; the page tries again.`]));
    timer = setTimeout(send, 3000);
  } else if (waiting.size) timer = setTimeout(send, 50);
  else state(`Saved ${new Date().toLocaleTimeString("en-GB", { hour: "2-digit", minute: "2-digit" })}`);
}
function state(text) { sent = text; if ($("state")) $("state").textContent = text; }

async function refresh() {  // what was said in another window meanwhile
  if (waiting.size || sending || !loops) return;
  const before = typed;
  try {
    const reply = news(await fetch("remarks.json", seen ? { headers: { "If-None-Match": seen } } : {}));
    if (!reply.ok || decodeURIComponent(reply.headers.get("X-Area") ?? "") !== data.area) return;  // nothing new; or it shows another part of the park now
    const fresh = await reply.json();
    if (typed !== before || sending) return;  // what is typed here meanwhile is newer
    seen = reply.headers.get("ETag") ?? "";
    if (JSON.stringify(fresh) === JSON.stringify(remarks)) return;
    const was = said(now ?? LAND);
    remarks = fresh;
    list(); drawAll(); freshen(was);
  } catch { /* the next change tells */ }
}
/* The fields of what is shown, if another window has changed it. All that was typed here is saved by then, and the cursor stays. */
function freshen(was) {
  const one = said(now ?? LAND), box = $("comment"), spots = (v) => JSON.stringify(v?.spots ?? []);
  if (box && box.value !== one.comment) box.value = one.comment;
  for (const b of $("loop").querySelectorAll(".verdict button")) b.setAttribute("aria-pressed", b.name === one.verdict);
  if (spots(was) === spots(one)) return;
  const fields = () => [...document.querySelectorAll("#spots input")], i = fields().indexOf(document.activeElement);
  drawSpots();
  if (now) spotList(); else welcome();
  fields()[i]?.focus();
}
document.addEventListener("visibilitychange", () => (document.hidden ? waiting.size && send() : refresh()));
setInterval(() => document.hidden || refresh(), 3000);  // a phone may lie beside the laptop, both with the page open
addEventListener("pagehide", () => waiting.size && send());

/* ------------------------------------------------------------------ keys, and the start */

document.addEventListener("keydown", (e) => {
  const typing = e.target.closest?.("input:not([type=checkbox]), textarea");
  if (e.key === "Escape") {
    if (document.querySelector(".leaflet-popup")) map.closePopup();
    else if (typing) typing.blur();
    else if (now) open(null);
    return;
  }
  if (e.key === "Enter" && (e.ctrlKey || e.metaKey) && now) { e.preventDefault(); return step(1); }
  if (typing || e.ctrlKey || e.metaKey || e.altKey) return;
  const does = {
    ArrowRight: () => step(1), ArrowDown: () => step(1), ArrowLeft: () => step(-1), ArrowUp: () => step(-1),
    1: () => judge("good"), 2: () => judge("maybe"), 3: () => judge("no"), c: () => $("comment")?.focus(),
    m: () => setBase("map"), p: () => setBase("photo"), r: () => setBase("relief"), t: () => setBase("trees"), a: () => $("others").firstChild.click(), h: () => now && $("bare").firstChild.click(),
  }[e.key.length === 1 ? e.key.toLowerCase() : e.key];
  if (does) { e.preventDefault(); does(); }
});
addEventListener("hashchange", () => { const l = loops.find((v) => `#${v.n}` === location.hash); if (l && l !== now) open(l); });

(async () => {
  try {
    const got = await Promise.all(["loops.json", "remarks.json"].map((f) => fetch(f)));
    version = got[0].headers.get("X-Loops");
    [data, remarks] = await Promise.all(got.map((reply) => reply.json()));
  } catch {
    return $("loop").replaceChildren(make("p", {}, "The loops could not be read. Is the program running?"));
  }
  loops = data.loops;
  // Words that were not sent when a window was closed, the oldest first; and those that an older version of this page kept. Of a loop that
  // this program does not know they stay where they are, for the one that does.
  const known = new Set([LAND, ...loops, ...(data.before ?? [])].map((l) => l.id));  // a loop may have gone from the page since
  const before = keep.get("unsent", {}), others = {};
  for (const [id, one] of Object.entries(before)) if (known.has(id)) keep.set(nameOf(id, "before"), { id, said: one, when: Date.now() }); else others[id] = one;
  if (Object.keys(others).length) keep.set("unsent", others); else keep.drop("unsent");
  const left = keep.all(`unsent/${data.area}/`).map((name) => [name, keep.get(name, null)]).filter(([, one]) => one && known.has(one.id));
  for (const [name, one] of left.sort((a, b) => newest(a[1]) - newest(b[1]))) waiting.set(name, { ...one, waited: true });  // the program keeps every version, and tells what counts
  $("news").lastElementChild.onclick = () => location.reload();
  $("title").textContent = document.title = `Loops ${data.area}`;
  $("base").replaceChildren(...Object.entries(BASES).map(([k, name]) => make("button", { name: k, onclick: () => setBase(k) }, name)));
  $("others").firstChild.onchange = drawAll;
  $("bare").firstChild.onchange = hideLine;
  $("find").oninput = (e) => { words = plain(e.target.value.trim()); list(); drawAll(); };
  const last = keep.get("set", 0);
  turn(loops.some((l) => l.set === last) ? last : loops[0].set);
  for (const z of data.zones) L.polygon(z.rings.map((r) => r.map(at)), { pane: "zones", color: "#c81414", weight: 2, fillOpacity: 0.18 }).bindTooltip(`${z.name}: closed ${z.closed}`, { sticky: true }).addTo(drawn.zones);
  for (const t of data.trails) L.polyline(t.map(at), { pane: "trails", color: "#f08200", weight: 2.5, opacity: 0.8, interactive: false }).addTo(drawn.trails);
  setBase(keep.get("base", "map") in bases ? keep.get("base", "map") : "map");
  open(loops.find((l) => `#${l.n}` === location.hash) ?? null);
  if (waiting.size) send();
})();
