from __future__ import annotations

import json
import importlib
import shutil
import sqlite3
import sys
import uuid
from datetime import date, timedelta
from email.parser import BytesParser
from email.policy import HTTP
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
	sys.path.insert(0, str(PROJECT_ROOT))

from configs.settings import OUTPUT_DIR  # noqa: E402

UPLOAD_DIR = PROJECT_ROOT / "data" / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

MIME = {
	".jpg": "image/jpeg",
	".jpeg": "image/jpeg",
	".png": "image/png",
	".gif": "image/gif",
}

HISTORY_DB = PROJECT_ROOT / "data" / "history.db"

INDEX_HTML = r"""<!doctype html>
<html lang="zh-Hant">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>BAIFCNE Dietary Analysis</title>
<style>
	:root{
		--bg:#f6f7f9;
		--card:#ffffff;
		--ink:#1f2430;
		--muted:#6b7280;
		--accent:#0f766e;
		--accent2:#f0fdfa;
		--border:#e5e7eb;
		--warn:#b45309;
	}
	*{
		box-sizing:border-box
	}
	body{
		margin:0;
		font-family:"Segoe UI","Microsoft JhengHei",sans-serif;background:var(--bg);
		color:var(--ink);line-height:1.55
	}
	.wrap{
		max-width:1040px;
		margin:0 auto;
		padding:24px
	}
	h1{
		font-size:1.5rem;
		margin:0 0 4px
	}
	.sub{
		color:var(--muted);
		margin:0 0 20px
	}
	.card{
		background:var(--card);
		border:1px solid var(--border);
		border-radius:12px;
		padding:20px;
		margin-bottom:18px;
		box-shadow:0 1px 2px rgba(0,0,0,.04)
	}
	.row{
		display:flex;
		gap:16px;
		flex-wrap:wrap
	}
	.field{
		flex:1 1 240px
	}
	label{
		display:block;
		font-weight:600;
		margin-bottom:8px
	}
	input[type=file]{
		width:100%;
		padding:10px;
		border:1px dashed var(--border);
		border-radius:8px;
		background:#fafafa;color:var(--muted)
	}
	button{
		margin-top:16px;
		background:var(--accent);
		color:#fff;border:none;
		padding:12px 24px;
		border-radius:8px;
		font-size:1rem;
		cursor:pointer
	}
	button:disabled{
		opacity:.55;
		cursor:not-allowed
	}
	# status{
	# 	margin-top:14px;
	# 	color:var(--muted);
	# 	min-height:1.4em;
	# 	white-space:pre-wrap
	# }
	.hidden{
		display:none
	}
	.cards{
		display:grid;
		grid-template-columns:repeat(auto-fit,minmax(130px,1fr));
		gap:12px;margin-top:6px
	}
	.kpi{
		background:var(--accent2);
		border:1px solid #ccfbf1;
		border-radius:10px;
		padding:14px
	}
	.kpi .v{
		font-size:1.45rem;
		font-weight:700;
		color:var(--accent)
	}
	.kpi .k{
		color:var(--muted);
		font-size:.85rem
	}
	.meta{
		color:var(--muted);
		font-size:.9rem;
		margin-bottom:10px
	}
	.grid2{
		display:grid;
		grid-template-columns:1fr 1fr;
		gap:14px
	}
	@media(max-width:720px){
		.grid2{
			grid-template-columns:1fr
		}
	}
	.shot img{
		width:100%;
		border-radius:10px;
		border:1px solid var(--border);
		display:block
	}
	.shot .cap{
		font-weight:600;
		margin:8px 0 4px
	}
	.masks{
		display:flex;
		gap:10px;
		flex-wrap:wrap;
		margin-top:12px
	}
	.masks img{
		width:120px;
		border-radius:8px;
		border:1px solid var(--border)
	}
	.masks figure{
		margin:0;
		text-align:center;
		font-size:.78rem;
		color:var(--muted)
	}
	table{
		width:100%;
		border-collapse:collapse;
		margin-top:10px;
		font-size:.92rem
	}
	th,td{
		padding:8px 10px;
		border-bottom:1px solid var(--border);
		text-align:right
	}
	th:first-child,td:first-child{
		text-align:left
	}
	th{
		color:var(--muted);
		font-weight:600;
		background:#fafafa
	}
	.report{
		margin-top:10px;
		white-space:pre-wrap
	}
	.caveats{
		margin-top:10px
	}
	.caveats li{
		color:var(--warn)
	}
	.src{
		margin-top:10px;
		color:var(--muted);
		font-size:.85rem
	}
	.src div{
		padding:2px 0
	}
	.bars{
		display:flex;
		align-items:flex-end;
		gap:10px;
		height:190px;
		margin-top:14px;
		border-bottom:1px solid var(--border);padding:0 6px
	}
	.barcol{
		flex:1;
		display:flex;
		flex-direction:column;
		align-items:center;
		justify-content:flex-end;
		height:100%
	}
	.bar{
		width:100%;
		max-width:42px;
		background:var(--accent);
		border-radius:4px 4px 0 0;
		min-height:2px
	}
	.bar.over{
		background:var(--warn)
	}
	.barval{
		font-size:.76rem;color:var(--muted);
		margin-bottom:4px
	}
	.barlab{
		font-size:.72rem;
		color:var(--muted);
		margin-top:6px
	}
</style>
</head>
<body>
<div class="wrap">
	<h1>BAIFCNE Dietary Analysis</h1>
	<p class="sub">Upload pre-meal and post-meal photos to estimate actual calorie and nutrition intake (photos must include a HK$1 coin as a scale).</p>

	<div class="card">
		<form id="form">
			<div class="row">
				<div class="field">
					<label for="before">Pre-Meal Photo</label>
					<input type="file" id="before" accept="image/*" required>
				</div>
				<div class="field">
					<label for="after">Post-Meal Photo</label>
					<input type="file" id="after" accept="image/*" required>
				</div>
				<div class="field">
					<label for="dish">Dish (optional, e.g. fried_rice)</label>
					<input type="text" id="dish" placeholder="fried_rice">
				</div>
			</div>
			<button type="submit" id="btn">Start Analysis</button>
		</form>
		<div id="status"></div>
	</div>

	<div id="results" class="hidden">
		<div class="card">
			<div class="meta" id="meta"></div>
			<div class="cards" id="summary"></div>
			<div class="meta" id="geoRef" style="margin-top:10px"></div>
		</div>

		<div class="card">
			<div class="grid2">
				<div class="shot"><div class="cap">Pre-Meal (Labeled)</div><img id="img_before" alt="before"></div>
				<div class="shot"><div class="cap">Post-Meal (Labeled)</div><img id="img_after" alt="after"></div>
			</div>
			<div class="masks" id="masks"></div>
		</div>

		<div class="card">
			<h2 style="margin-top:0">Itemized Details</h2>
			<p class="meta" id="tableNote"></p>
			<table id="table">
				<thead><tr>
					<th>Food</th>
					<th class="geo-col">Pre-Meal g</th>
					<th class="geo-col">Post-Meal g</th>
					<th>Intake g</th>
					<th>Calories kcal</th><th>Protein g</th><th>Carbs g</th><th>Fat g</th>
				</tr></thead>
				<tbody></tbody>
			</table>
		</div>

		<div class="card">
			<h2 style="margin-top:0">Dietary Report</h2>
			<div class="report" id="report"></div>
			<ul class="caveats" id="caveats"></ul>
			<div class="src" id="sources"></div>
		</div>
	</div>
</div>

<script>
const $ = (id) => document.getElementById(id);
const fmt = (x, d=1) => (x === null || x === undefined || isNaN(x)) ? "—" : Number(x).toFixed(d);

$("form").addEventListener("submit", async (e) => {
	e.preventDefault();
	const before = $("before").files[0];
	const after = $("after").files[0];
	if (!before || !after) return;

	$("btn").disabled = true;
	$("status").textContent = "Analyzing, please wait… The first execution will load the model and build the nutritional index, which may take 10–30 seconds.";
	$("results").classList.add("hidden");

	const fd = new FormData();
	fd.append("before", before);
	fd.append("after", after);
	const dish = $("dish").value.trim();
	if (dish) fd.append("dish", dish);

	try {
		const res = await fetch("/analyze", { method: "POST", body: fd });
		const data = await res.json();
		if (!res.ok) throw new Error(data.error || ("HTTP " + res.status));
		render(data);
		$("status").textContent = "Analysis complete.";
	} catch (err) {
		$("status").textContent = "Error: " + err.message;
	} finally {
		$("btn").disabled = false;
	}
});

function render(d) {
	const meta = [];
	if (d.rectified !== undefined) meta.push(d.rectified ? "Perspective Corrected" : "Not Corrected");
	if (d.tilt_before !== null && d.tilt_before !== undefined) meta.push("Before tilt " + fmt(d.tilt_before, 1) + "°");
	if (d.tilt_after !== null && d.tilt_after !== undefined) meta.push("After tilt " + fmt(d.tilt_after, 1) + "°");
	else if (d.tilt_deg !== null && d.tilt_deg !== undefined) meta.push("Camera Tilt " + fmt(d.tilt_deg, 1) + "°");
	meta.push("Primary: " + (d.format === "llm" ? "LLM estimate" : "Geometric estimate"));
	$("meta").textContent = meta.join("  ·  ");

	const s = d.summary || {};
	$("summary").innerHTML = [
		kpi("Intake weight", fmt(s.intake_g) + " g"),
		kpi("Calories", fmt(s.intake_kcal) + " kcal"),
		kpi("Protein", fmt(s.protein_g) + " g"),
		kpi("Carbs", fmt(s.carbs_g) + " g"),
		kpi("Fat", fmt(s.fat_g) + " g")
	].join("");
	const g = d.geometric_summary || {};
	$("geoRef").textContent = (d.format === "llm" && g.intake_kcal !== undefined)
		? ("Geometric pipeline reference: " + fmt(g.intake_kcal) + " kcal")
		: "";

	const beforeUrl = d.images && d.images["before_result.jpg"] ? d.images["before_result.jpg"] : "";
	const afterUrl = d.images && d.images["after_result.jpg"] ? d.images["after_result.jpg"] : "";
	$("img_before").src = beforeUrl;
	$("img_after").src = afterUrl;

	const maskOrder = [
		["before_food_mask.png", "Pre-Meal Food Mask"],
		["after_food_mask.png", "Post-Meal Food Mask"],
		["before_coin_mask.png", "Pre-Meal Coin Mask"],
		["after_coin_mask.png", "Post-Meal Coin Mask"]
	];
	$("masks").innerHTML = maskOrder.map(([k, label]) => {
		const url = d.images && d.images[k];
		return url ? "<figure><img src='" + url + "'><figcaption>" + label + "</figcaption></figure>" : "";
	}).join("");

	const isLlm = d.format === "llm";
	$("tableNote").textContent = isLlm
		? "Food, intake weight and nutrition below are the same per-item values used in the LLM-based dietary report. Pre/post geometric estimates are kept separately as a reference."
		: "The LLM was unavailable, so this table shows the deterministic geometric estimate.";

	const rows = (d.items || []).map((it) =>
		"<tr><td>" + esc(it.name) + "</td><td class='geo-col'>" + fmt(it.before_g) +
		"</td><td class='geo-col'>" + fmt(it.after_g) +
		"</td><td>" + fmt(it.intake_g) + "</td><td>" + fmt(it.intake_kcal) + "</td><td>" +
		fmt(it.protein_g, 2) + "</td><td>" + fmt(it.carbs_g, 2) + "</td><td>" + fmt(it.fat_g, 2) + "</td></tr>"
	).join("");
	$("table").querySelector("tbody").innerHTML = rows || "<tr><td colspan='8'>No food detected</td></tr>";
	$("table").querySelectorAll(".geo-col").forEach((el) => {
		el.classList.toggle("hidden", isLlm);
	});

	$("report").textContent = d.report || "";
	$("caveats").innerHTML = (d.caveats || []).map((c) => "<li>" + esc(c) + "</li>").join("");
	$("sources").innerHTML = (d.sources || []).map((s) =>
		"<div>" + esc(s.name) + "：<span>" + esc(s.description || "—") + "</span>（fdc_id " + (s.fdc_id ?? "—") + "）</div>"
	).join("");

	$("results").classList.remove("hidden");
	window.scrollTo({ top: 0, behavior: "smooth" });
}

function kpi(k, v) {
	return "<div class='kpi'><div class='v'>" + v + "</div><div class='k'>" + k + "</div></div>";
}

function esc(s) {
	return String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&":"&amp;", "<":"&lt;", ">":"&gt;", '"':"&quot;", "'":"&#39;" }[c]));
}
</script>
<div class="wrap" style="padding-top:0;padding-bottom:0">
<div class="card">
	<h2 style="margin-top:0">Weekly Tracking</h2>
	<div class="row" style="align-items:flex-end">
		<div class="field">
			<label for="target">Daily Calorie Target (kcal)</label>
			<input type="number" id="target" value="2000" min="500" step="50" style="width:100%;padding:10px;border:1px solid var(--border);border-radius:8px">
		</div>
		<div class="field" style="flex:0 0 auto">
			<button id="saveTarget" style="margin-top:0">Save Target</button>
		</div>
	</div>
	<div id="weekChart"></div>
	<div class="cards" id="todayTotals" style="margin-top:14px"></div>
</div>
</div>

<script>
function refreshHistory(){
	fetch("/api/history").then(function(r){ return r.json(); }).then(function(h){
		$("target").value = h.target;
		renderWeek(h.days, h.target);
		var t = h.days[h.days.length - 1];
		$("todayTotals").innerHTML = [
			kpi("Today kcal", fmt(t ? t.kcal : 0)),
			kpi("Protein", fmt(t ? t.protein : 0) + " g"),
			kpi("Carbs", fmt(t ? t.carbs : 0) + " g"),
			kpi("Fat", fmt(t ? t.fat : 0) + " g")
		].join("");
	});
}
function renderWeek(days, target){
	var vals = days.map(function(d){ return d.kcal; });
	var max = Math.max(target, Math.max.apply(null, vals), 1);
	$("weekChart").innerHTML = "<div class='bars'>" + days.map(function(d){
		var h = Math.round(d.kcal / max * 100);
		var over = d.kcal > target;
		return "<div class='barcol'><div class='barval'>" + Math.round(d.kcal) + "</div><div class='bar " + (over ? "over" : "") + "' style='height:" + h + "%'></div><div class='barlab'>" + d.date.slice(5) + "</div></div>";
	}).join("") + "</div>";
}
$("saveTarget").addEventListener("click", async function(){
	var kcal = Number($("target").value);
	await fetch("/api/target", {method:"POST", headers:{"Content-Type":"application/json"}, body: JSON.stringify({kcal: kcal})});
	refreshHistory();
});
var _origRender = render;
render = function(d){ _origRender(d); refreshHistory(); };
refreshHistory();
</script>
</body>
</html>
"""


_pipeline = None
_report_gen = None


def check_runtime() -> bool:
	"""Fail early with an actionable message when the wrong Python is used."""
	required = ("cv2", "numpy", "yaml", "PIL", "pandas", "torch", "ultralytics")
	for module in required:
		try:
			importlib.import_module(module)
		except Exception as exc:
			print(
				f"ERROR: cannot import {module!r} with {sys.executable}.\n"
				f"  {type(exc).__name__}: {exc}\n"
				"Activate the environment that contains the project dependencies, "
				"then verify it with:\n"
				"  where.exe python\n"
				"  python -c \"import cv2; print(cv2.__version__)\"",
				file=sys.stderr,
			)
			return False
	return True


def get_pipeline():
	global _pipeline
	if _pipeline is None:
		from src.meal_session import MealSessionPipeline

		_pipeline = MealSessionPipeline(coin_mode="auto")
	return _pipeline


def get_report_gen():
	global _report_gen
	if _report_gen is None:
		from src.report import DietaryReportGenerator

		_report_gen = DietaryReportGenerator()
	return _report_gen


def _db():
	conn = sqlite3.connect(HISTORY_DB)
	conn.execute(
		"CREATE TABLE IF NOT EXISTS daily ("
		"day TEXT PRIMARY KEY, kcal REAL, protein REAL, carbs REAL, fat REAL)"
	)
	conn.execute(
		"CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT)"
	)
	return conn


def record_intake(kcal, protein, carbs, fat):
	today = date.today().isoformat()
	conn = _db()
	conn.execute(
		"INSERT INTO daily(day, kcal, protein, carbs, fat) "
		"VALUES(?,?,?,?,?) "
		"ON CONFLICT(day) DO UPDATE SET "
		"kcal = kcal + excluded.kcal, "
		"protein = protein + excluded.protein, "
		"carbs = carbs + excluded.carbs, "
		"fat = fat + excluded.fat",
		(today, kcal, protein, carbs, fat),
	)
	conn.commit()
	conn.close()


def get_target():
	conn = _db()
	row = conn.execute(
		"SELECT value FROM meta WHERE key='daily_target_kcal'"
	).fetchone()
	conn.close()
	return float(row[0]) if row else 2000.0


def set_target(kcal):
	conn = _db()
	conn.execute(
		"INSERT INTO meta(key, value) VALUES('daily_target_kcal', ?) "
		"ON CONFLICT(key) DO UPDATE SET value = excluded.value",
		(str(kcal),),
	)
	conn.commit()
	conn.close()


def get_history(days=7):
	conn = _db()
	today = date.today()
	rows = {
		(today - timedelta(days=d)).isoformat(): {
			"date": (today - timedelta(days=d)).isoformat(),
			"kcal": 0.0, "protein": 0.0, "carbs": 0.0, "fat": 0.0,
		}
		for d in range(days - 1, -1, -1)
	}
	for day, kcal, protein, carbs, fat in conn.execute(
		"SELECT day, kcal, protein, carbs, fat FROM daily"
	):
		if day in rows:
			rows[day] = {
				"date": day,
				"kcal": round(kcal, 1),
				"protein": round(protein, 1),
				"carbs": round(carbs, 1),
				"fat": round(fat, 1),
			}
	conn.close()
	return list(rows.values())


class Handler(BaseHTTPRequestHandler):
	server_version = "BAIFCNE/0.1"

	# plumbing
	def _send(self, code: int, body: bytes, ctype: str) -> None:
		self.send_response(code)
		self.send_header("Content-Type", ctype)
		self.send_header("Content-Length", str(len(body)))
		self.send_header("Cache-Control", "no-store")
		self.end_headers()
		self.wfile.write(body)

	def _json(self, code: int, obj) -> None:
		body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
		self._send(code, body, "application/json; charset=utf-8")

	# routes
	def do_GET(self):
		path = urlparse(self.path).path
		if path in ("/", "/index.html"):
			self._send(200, INDEX_HTML.encode("utf-8"), "text/html; charset=utf-8")
		elif path == "/health":
			self._json(200, {"ok": True})
		elif path == "/api/history":
			self._json(200, {"target": get_target(), "days": get_history()})
		elif path.startswith("/output/"):
			self._serve_output(path[len("/output/") :])
		else:
			self._json(404, {"error": "not found"})

	def do_POST(self):
		path = urlparse(self.path).path
		if path == "/api/target":
			length = int(self.headers.get("Content-Length", 0) or 0)
			body = self.rfile.read(length).decode("utf-8", "replace")
			try:
				payload = json.loads(body)
				set_target(float(payload.get("kcal", 2000.0)))
				self._json(200, {"ok": True, "target": get_target()})
			except Exception as exc:
				self._json(400, {"error": str(exc)})
			return
		if path != "/analyze":
			self._json(404, {"error": "not found"})
			return

		files, fields = self._parse_multipart()
		before = files.get("before")
		after = files.get("after")
		if not before or not after:
			self._json(
				400, {"error": "Both pre-meal and post-meal photos are required"}
			)
			return

		sid = uuid.uuid4().hex
		before_path = UPLOAD_DIR / f"{sid}_before.jpg"
		after_path = UPLOAD_DIR / f"{sid}_after.jpg"
		before_path.write_bytes(before)
		after_path.write_bytes(after)
		dish = fields.get("dish") or None

		try:
			result = self._analyze(before_path, after_path, sid, dish=dish)
			self._json(200, result)
		except Exception as exc:  # surface a readable message to the browser
			self._json(500, {"error": f"Analysis failed: {exc}"})

	def _serve_output(self, rel: str) -> None:
		candidate = (OUTPUT_DIR / rel).resolve()
		root = OUTPUT_DIR.resolve()
		if root not in candidate.parents or not candidate.is_file():
			self._json(404, {"error": "not found"})
			return
		self._send(
			200,
			candidate.read_bytes(),
			MIME.get(candidate.suffix.lower(), "application/octet-stream"),
		)

	def _parse_multipart(self) -> tuple[dict, dict]:
		ctype = self.headers.get("Content-Type", "")
		length = int(self.headers.get("Content-Length", 0) or 0)
		body = self.rfile.read(length)
		msg = BytesParser(policy=HTTP).parsebytes(
			b"Content-Type: " + ctype.encode("utf-8") + b"\r\n\r\n" + body
		)
		files = {}
		fields = {}
		if not msg.is_multipart():
			return files, fields
		for part in msg.iter_parts():
			name = part.get_param("name", header="content-disposition")
			filename = part.get_param("filename", header="content-disposition")
			if name and filename:
				files[name] = part.get_payload(decode=True)
			elif name:
				fields[name] = part.get_payload(decode=True).decode("utf-8", "replace")
		return files, fields

	def _analyze(self, before_path: Path, after_path: Path, sid: str,
				 dish: str | None = None) -> dict:
		from src.web_analysis import analyze
		result = analyze(str(before_path), str(after_path), sid)
		_sum = result.get("summary") or {}
		record_intake(
			float(_sum.get("intake_kcal", 0.0)),
			float(_sum.get("protein_g", 0.0)),
			float(_sum.get("carbs_g", 0.0)),
			float(_sum.get("fat_g", 0.0)),
		)
		return result


def main(argv) -> int:
	import argparse

	parser = argparse.ArgumentParser(description="BAIFCNE web UI")
	parser.add_argument("--host", default="127.0.0.1")
	parser.add_argument("--port", type=int, default=8765)
	args = parser.parse_args(argv)

	if not check_runtime():
		return 2

	server = ThreadingHTTPServer((args.host, args.port), Handler)
	print(f"BAIFCNE web UI: http://{args.host}:{args.port}")
	print("Press Ctrl+C to stop.")
	try:
		server.serve_forever()
	except KeyboardInterrupt:
		pass
	finally:
		server.server_close()
	return 0


if __name__ == "__main__":
	sys.exit(main(sys.argv[1:]))
