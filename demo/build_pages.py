#!/usr/bin/env python3
"""Generate the HTML pages that the demo recording plays back.

The terminal segments are not re-enactments: every line was captured from the
tool running inside a Linux container (see demo/Dockerfile) and is replayed
verbatim, colours and all. The only thing this file invents is the timing.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ansi2html import load

# Each chapter: capture file, the command as typed, the heading, and the single
# line of context that tells a viewer why the output matters. Dwell is how long
# the finished output stays on screen before moving on.
CHAPTERS = [
    dict(file="01-doctor.ansi", cmd="storageiq doctor",
         n="01", title="What this machine supports",
         note="Reads /proc/mounts. The mount is relatime, so atime is only refreshed once a day — "
              "that becomes a confidence weight, not an assumption.",
         dwell=5.0),
    dict(file="02-scan.ansi", cmd="storageiq scan ~/storageiq-demo",
         n="02", title="Scan, analyse, recommend",
         note="Metadata only — no file contents are read. Duplicates, dormancy, growth and a "
              "capacity deadline in one pass.",
         dwell=7.5, scroll=True),
    dict(file="03-ask.ansi", cmd='storageiq ask "videos bigger than 5mb I have not watched in a year"',
         n="03", title="Ask the disk a question",
         note="Parsed locally by rules — no model required. The interpretation is always shown, "
              "because the next button deletes things.",
         dwell=5.0),
    dict(file="04-caches.ansi", cmd="storageiq caches",
         n="04", title="The space a file walk cannot see",
         note="APT's package cache and pip's wheel cache. Deleting these files by hand corrupts "
              "the package index — so the correct command is given instead.",
         dwell=5.5),
    dict(file="05-plan.ansi", cmd="storageiq plan --duplicates",
         n="05", title="Plan first — nothing is touched",
         note="Destructive work needs --commit. The safe mode is the one you get by forgetting.",
         dwell=5.0, scroll=True),
    dict(file="06-clean.ansi", cmd="storageiq clean --duplicates --commit",
         n="06", title="Staged is not freed",
         note="A move to the trash on the same filesystem is a rename. The bytes have not gone "
              "anywhere, and the report says so.",
         dwell=7.0, scroll=True),
    dict(file="08-undo.ansi", cmd="storageiq undo 20260825T160855-dcc319",
         n="07", title="Every batch is reversible",
         note="The journal is written before the action, not after, so an interrupted cleanup "
              "still knows what it was doing.",
         dwell=4.5),
]

PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>StorageIQ demo</title>
<style>
* { box-sizing: border-box; }
:root {
  --bg:#0b0e13; --panel:#141a22; --panel2:#1b232d; --border:#26313d;
  --text:#e6edf3; --muted:#8b97a5; --accent:#35d29a; --blue:#59a5f5; --amber:#f2b544;
  --mono: "SF Mono", Menlo, Monaco, "DejaVu Sans Mono", "Liberation Mono", monospace;
}
html,body { margin:0; height:100%; background:var(--bg); color:var(--text);
  font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;
  overflow:hidden; -webkit-font-smoothing:antialiased; }
#stage { position:absolute; inset:0; display:flex; align-items:center; justify-content:center; }

/* ---- title card ---- */
.card { text-align:center; opacity:0; transition:opacity .7s ease; }
.card.on { opacity:1; }
.card h1 { font-size:64px; margin:0 0 6px; letter-spacing:-.035em; font-weight:700; }
.card .sub { font-size:21px; color:var(--muted); margin-bottom:26px; }
.card .rule { width:120px; height:3px; background:var(--accent); margin:0 auto 26px; border-radius:2px; }
.card .meta { font-family:var(--mono); font-size:13.5px; color:var(--accent); }
.card .meta span { color:var(--muted); }
.card .team { margin-top:20px; font-size:14px; color:var(--muted); }

/* ---- chapter ---- */
#chapter { position:absolute; inset:0; padding:26px 34px; display:none; flex-direction:column; }
#chapter.on { display:flex; }
.head { display:flex; align-items:flex-start; gap:14px; margin-bottom:12px; }
.num { font-family:var(--mono); font-size:12px; color:#07160f; background:var(--accent);
  padding:3px 8px; border-radius:5px; font-weight:700; margin-top:3px; }
.htext h2 { margin:0; font-size:23px; letter-spacing:-.02em; font-weight:650; }
.htext p { margin:4px 0 0; font-size:13.5px; color:var(--muted); max-width:1050px; line-height:1.5; }

.term { flex:1; background:var(--panel); border:1px solid var(--border); border-radius:10px;
  overflow:hidden; display:flex; flex-direction:column; box-shadow:0 12px 40px rgba(0,0,0,.35); }
.bar { display:flex; align-items:center; gap:7px; padding:8px 12px; background:var(--panel2);
  border-bottom:1px solid var(--border); }
.dot { width:10px; height:10px; border-radius:50%; }
.bar .t { margin-left:8px; font-family:var(--mono); font-size:11.5px; color:var(--muted); }
.body { flex:1; overflow:hidden; padding:12px 16px; font-family:var(--mono);
  font-size:12.6px; line-height:1.48; white-space:pre; }
.body .ln { display:block; min-height:1.48em; }
.prompt .u { color:var(--accent); } .prompt .p { color:var(--blue); } .prompt .s { color:var(--muted); }
.cursor { display:inline-block; width:8px; height:15px; background:var(--accent);
  vertical-align:-2px; animation:blink 1s steps(1) infinite; }
@keyframes blink { 50% { opacity:0; } }
.badge { position:absolute; right:34px; top:26px; font-family:var(--mono); font-size:11.5px;
  color:var(--accent); border:1px solid #1b6e56; background:#0e2a20; padding:4px 10px; border-radius:999px; }
</style></head><body>
<div id="stage"><div class="card" id="card"></div></div>
<div id="chapter">
  <div class="badge" id="badge">Linux 6.10 container · real output</div>
  <div class="head"><div class="num" id="num"></div>
    <div class="htext"><h2 id="ctitle"></h2><p id="cnote"></p></div></div>
  <div class="term"><div class="bar">
      <div class="dot" style="background:#f2686c"></div>
      <div class="dot" style="background:#f2b544"></div>
      <div class="dot" style="background:#35d29a"></div>
      <div class="t" id="tbar">root@linux — storageiq</div></div>
    <div class="body" id="body"></div></div>
</div>
<script>
const CHAPTERS = __DATA__;
const sleep = ms => new Promise(r => setTimeout(r, ms));
const $ = id => document.getElementById(id);

function showCard(html, hold) {
  return new Promise(async res => {
    $("stage").style.display = "flex"; $("chapter").classList.remove("on");
    const c = $("card"); c.innerHTML = html; c.classList.remove("on");
    await sleep(60); c.classList.add("on"); await sleep(hold);
    c.classList.remove("on"); await sleep(700); res();
  });
}

async function typeCmd(el, cmd) {
  const line = document.createElement("span");
  line.className = "ln prompt";
  line.innerHTML = '<span class="u">root@linux</span><span class="s">:</span>' +
                   '<span class="p">~</span><span class="s">$ </span>';
  const out = document.createElement("span");
  line.appendChild(out);
  const cur = document.createElement("span"); cur.className = "cursor";
  line.appendChild(cur);
  el.appendChild(line);
  for (const ch of cmd) { out.textContent += ch; await sleep(26 + Math.random()*26); }
  await sleep(420); cur.remove();
}

async function runChapter(ch) {
  $("stage").style.display = "none"; $("chapter").classList.add("on");
  $("num").textContent = ch.n; $("ctitle").textContent = ch.title; $("cnote").textContent = ch.note;
  const body = $("body"); body.innerHTML = "";
  await sleep(500);
  await typeCmd(body, ch.cmd);
  await sleep(260);
  for (const l of ch.lines) {
    const s = document.createElement("span"); s.className = "ln"; s.innerHTML = l || "&nbsp;";
    body.appendChild(s);
    if (ch.scroll) body.scrollTop = body.scrollHeight;
    await sleep(ch.lines.length > 30 ? 26 : 46);
  }
  await sleep(ch.dwell * 1000);
}

(async () => {
  await showCard(
    '<h1>StorageIQ</h1><div class="sub">AI-Powered Intelligent Storage Optimizer for Linux</div>' +
    '<div class="rule"></div>' +
    '<div class="meta">recorded on <span>Linux 6.10.14 · overlayfs + tmpfs · relatime</span></div>' +
    '<div class="team">Ojas Bayas · Sakshi Doifode</div>', 4600);
  for (const ch of CHAPTERS) await runChapter(ch);
  $("chapter").classList.remove("on"); $("stage").style.display = "flex";
  window.__demoDone = true;
})();
</script></body></html>
"""

OUTRO = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>StorageIQ</title>
<style>
:root { --bg:#0b0e13; --text:#e6edf3; --muted:#8b97a5; --accent:#35d29a; --border:#26313d;
  --mono:"SF Mono",Menlo,Monaco,"DejaVu Sans Mono",monospace; }
*{box-sizing:border-box}
html,body{margin:0;height:100%;background:var(--bg);color:var(--text);overflow:hidden;
  font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;
  -webkit-font-smoothing:antialiased;}
.wrap{position:absolute;inset:0;display:flex;flex-direction:column;align-items:center;
  justify-content:center;opacity:0;transition:opacity .8s ease}
.wrap.on{opacity:1}
h1{font-size:44px;margin:0 0 8px;letter-spacing:-.03em}
.sub{color:var(--muted);font-size:17px;margin-bottom:30px}
.grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px;max-width:1020px;width:100%}
.c{border:1px solid var(--border);border-radius:10px;padding:14px 16px;background:#141a22}
.c h3{margin:0 0 6px;font-size:13px;color:var(--accent);letter-spacing:.03em;text-transform:uppercase}
.c p{margin:0;font-size:13px;color:var(--muted);line-height:1.55}
.cmd{margin-top:26px;font-family:var(--mono);font-size:14px;color:var(--accent);
  border:1px solid #1b6e56;background:#0e2a20;padding:10px 18px;border-radius:8px}
.foot{margin-top:22px;font-size:13px;color:var(--muted)}
</style></head><body>
<div class="wrap" id="w">
  <h1>Everything you just saw ran locally</h1>
  <div class="sub">No accounts, no API keys, no network calls · 149 hermetic tests, ~9 seconds</div>
  <div class="grid">
    <div class="c"><h3>Kernel-native</h3><p>/proc/mounts · atime policy as a confidence weight ·
      FICLONE reflink dedup · inotify telemetry · systemd user units</p></div>
    <div class="c"><h3>Real machine learning</h3><p>Cold-file prediction with a leakage guard that
      refuses to train when it should · forecast chosen by holdout backtest</p></div>
    <div class="c"><h3>Safe by construction</h3><p>Dry run by default · a deny-list that can only
      say no · XDG trash · undo journal written before the action</p></div>
  </div>
  <div class="cmd">./install.sh &nbsp;&#8226;&nbsp; storageiq scan ~ &nbsp;&#8226;&nbsp; storageiq serve</div>
  <div class="foot">Ojas Bayas · Sakshi Doifode — MIT licensed</div>
</div>
<script>setTimeout(()=>document.getElementById("w").classList.add("on"),120);</script>
</body></html>
"""


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--captures", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    captures = Path(args.captures)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    data = []
    for chapter in CHAPTERS:
        path = captures / chapter["file"]
        if not path.is_file():
            print(f"  skip (missing): {chapter['file']}")
            continue
        entry = {k: v for k, v in chapter.items() if k != "file"}
        entry["lines"] = load(str(path))
        data.append(entry)
        print(f"  {chapter['n']} {chapter['title']:38} {len(entry['lines']):3} lines")

    (out / "demo.html").write_text(
        PAGE.replace("__DATA__", json.dumps(data, ensure_ascii=False)), encoding="utf-8")
    (out / "outro.html").write_text(OUTRO, encoding="utf-8")
    print(f"\nwrote {out/'demo.html'} and {out/'outro.html'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
