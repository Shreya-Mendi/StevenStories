"""
Shotcheck, anime extension: the labeling page Shreya uses for the anime test set.

    python -m scripts.shotcheck.anime_label_app            # http://127.0.0.1:8540, test split
    python -m scripts.shotcheck.anime_label_app --split val

One frame at a time, in the split's fixed random order (anime_dataset.py). Keys: 1-5 set the class
(ECS CS MS FS LS) and move on, D drops the frame, U flags the current frame unsure before you press
its class, Left arrow goes back, Right arrow skips. Every keypress is appended to
data/processed/anime/labels_<labeler>.csv with a timestamp and the seconds spent on the frame; the
latest row for a frame wins, so going back and relabeling is safe and nothing is ever overwritten.

Blind by design: the page never reads Claude's labels, so the agreement measured later is honest.
Serves only on 127.0.0.1, and only frame files named <digits>.jpg from data/raw/sakuga/frames.
"""

import argparse
import csv
import html
import json
import re
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pandas as pd

from scripts.shotcheck.anime_catalog import OUT as ANIME_DIR
from scripts.shotcheck.anime_frames import FRAMES_DIR
from scripts.shotcheck.labels import SCALE5
from src.almighty.runlog import ROOT

GUIDE = ROOT / "docs" / "anime_label_guide.md"
LABEL_FIELDS = ["post_id", "label", "unsure", "labeler", "split", "seconds_on_frame", "time"]
CHOICES = SCALE5 + ["DROP"]


def labels_path(labeler: str) -> Path:
    if not re.fullmatch(r"[a-z0-9_]+", labeler):
        raise ValueError("labeler name: lowercase letters, digits, underscore")
    return ANIME_DIR / f"labels_{labeler}.csv"


def append_label(path: Path, row: dict) -> None:
    if row["label"] not in CHOICES:
        raise ValueError(f"label must be one of {CHOICES}")
    new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, LABEL_FIELDS)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in LABEL_FIELDS})


def latest_labels(path: Path) -> dict[int, dict]:
    """post_id -> the most recent row for it."""
    if not path.exists():
        return {}
    df = pd.read_csv(path)
    return {int(r.post_id): {"label": r.label, "unsure": bool(r.unsure)}
            for r in df.drop_duplicates("post_id", keep="last").itertuples()}


def guide_html(md: str) -> str:
    """Just enough markdown for the guide: headings, a table, bullets, bold, inline code."""
    def inline(s):
        s = html.escape(s)
        s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
        return re.sub(r"`(.+?)`", r"<code>\1</code>", s)
    out, in_table, in_list, in_para = [], False, False, False
    for line in md.splitlines():
        if not line.strip() or line.startswith(("|", "#", "- ")):
            in_para = False
        if line.startswith("|"):
            cells = [c.strip() for c in line.strip("|").split("|")]
            if set("".join(cells)) <= set("-: "):
                continue
            if not in_table:
                out.append("<table>")
                in_table = True
            out.append("<tr>" + "".join(f"<td>{inline(c)}</td>" for c in cells) + "</tr>")
            continue
        if in_table:
            out.append("</table>")
            in_table = False
        if line.startswith("- "):
            if not in_list:
                out.append("<ul>")
                in_list = True
            out.append(f"<li>{inline(line[2:])}")
            continue
        if line.startswith("  ") and in_list:
            out[-1] += " " + inline(line.strip())
            continue
        if in_list:
            out.append("</ul>")
            in_list = False
        if line.startswith("#"):
            level = len(line) - len(line.lstrip("#"))
            out.append(f"<h{level + 1}>{inline(line.lstrip('#').strip())}</h{level + 1}>")
        elif line.strip():
            if in_para:   # a hard-wrapped line continues the paragraph above it
                out[-1] = out[-1][:-len("</p>")] + " " + inline(line) + "</p>"
            else:
                out.append(f"<p>{inline(line)}</p>")
            in_para = True
            continue
        in_para = False
    out.append("</table>" if in_table else "")
    out.append("</ul>" if in_list else "")
    return "\n".join(out)


PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>Anime shot size: __SPLIT__</title>
<style>
body{margin:0;font:14px/1.45 -apple-system,system-ui,sans-serif;display:flex;height:100vh;color:#222}
#main{flex:1;display:flex;flex-direction:column;align-items:center;justify-content:center;background:#111}
#main img{max-width:96%;max-height:78vh;object-fit:contain}
#bar{color:#eee;margin-top:12px;font-size:16px;text-align:center}
#bar .keys span{display:inline-block;margin:6px 4px;padding:4px 9px;border:1px solid #666;border-radius:5px}
#bar .keys span.on{background:#3a7;border-color:#3a7;color:#fff}
#unsure.on{color:#fc5}
#side{width:420px;overflow:auto;padding:8px 18px;background:#fafafa;border-left:1px solid #ddd;font-size:13px}
table{border-collapse:collapse}td{border:1px solid #ddd;padding:3px 6px;vertical-align:top}
</style></head><body>
<div id="main"><img id="img"><div id="bar">
<div id="pos"></div>
<div class="keys" id="keys"></div>
<div>U = unsure <span id="unsure"></span> &nbsp; Left = back &nbsp; Right = skip</div>
</div></div>
<div id="side">__GUIDE__</div>
<script>
const SPLIT="__SPLIT__", CHOICES=__CHOICES__, KEYS={"1":"ECS","2":"CS","3":"MS","4":"FS","5":"LS","d":"DROP"};
let frames=[], labels={}, i=0, unsure=false, shownAt=Date.now();
async function load(){
  const r=await fetch("/api/state?split="+SPLIT); const s=await r.json();
  frames=s.frames; labels=s.labels;
  i=frames.findIndex(f=>!(f in labels)); if(i<0) i=frames.length-1; show();
}
function show(){
  const id=frames[i], cur=labels[id];
  document.getElementById("img").src="/frame/"+id+".jpg";
  const done=Object.keys(labels).filter(k=>frames.includes(+k)).length;
  document.getElementById("pos").textContent=`frame ${i+1} of ${frames.length}  |  ${done} labeled  |  post ${id}`;
  document.getElementById("keys").innerHTML=Object.entries(KEYS).map(([k,v])=>
    `<span class="${cur&&cur.label===v?'on':''}">${k.toUpperCase()} ${v}</span>`).join("");
  unsure=cur?cur.unsure:false; markUnsure(); shownAt=Date.now();
}
function markUnsure(){const u=document.getElementById("unsure"); u.textContent=unsure?"(on)":"(off)"; u.className=unsure?"on":"";}
async function save(label){
  const id=frames[i];
  const body={post_id:id,label,unsure,split:SPLIT,seconds_on_frame:(Date.now()-shownAt)/1000};
  const r=await fetch("/api/label",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)});
  if(!r.ok){alert("save failed: "+await r.text());return;}
  labels[id]={label,unsure}; if(i<frames.length-1) i++; show();
}
document.addEventListener("keydown",e=>{
  const k=e.key.toLowerCase();
  if(k in KEYS){save(KEYS[k]);}
  else if(k==="u"){unsure=!unsure;markUnsure();}
  else if(e.key==="ArrowLeft"&&i>0){i--;show();}
  else if(e.key==="ArrowRight"&&i<frames.length-1){i++;show();}
});
load();
</script></body></html>"""


def make_handler(split: str, labeler: str):
    frames = [int(x) for x in pd.read_csv(ANIME_DIR / f"frames_{split}.csv")["shot"]]
    out = labels_path(labeler)
    page = (PAGE.replace("__SPLIT__", split).replace("__CHOICES__", json.dumps(CHOICES))
            .replace("__GUIDE__", guide_html(GUIDE.read_text())))

    class Handler(BaseHTTPRequestHandler):
        def _send(self, code, body: bytes, ctype="text/plain; charset=utf-8"):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/":
                return self._send(200, page.encode(), "text/html; charset=utf-8")
            if self.path.startswith("/api/state"):
                labs = {k: v for k, v in latest_labels(out).items() if k in set(frames)}
                return self._send(200, json.dumps({"frames": frames, "labels": labs}).encode(), "application/json")
            m = re.fullmatch(r"/frame/(\d+)\.jpg", self.path)
            if m and int(m.group(1)) in set(frames):
                return self._send(200, (FRAMES_DIR / f"{m.group(1)}.jpg").read_bytes(), "image/jpeg")
            self._send(404, b"not found")

        def do_POST(self):
            if self.path != "/api/label":
                return self._send(404, b"not found")
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                if int(body["post_id"]) not in set(frames):
                    raise ValueError("unknown frame")
                append_label(out, {"post_id": int(body["post_id"]), "label": body["label"],
                                   "unsure": int(bool(body.get("unsure"))), "labeler": labeler, "split": split,
                                   "seconds_on_frame": round(float(body.get("seconds_on_frame", 0)), 1),
                                   "time": time.strftime("%Y-%m-%dT%H:%M:%S")})
            except (ValueError, KeyError, TypeError) as e:
                return self._send(400, str(e).encode())
            self._send(200, b"ok")

        def log_message(self, *args):
            pass

    return Handler


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["test", "val", "train"])
    ap.add_argument("--labeler", default="shreya")
    ap.add_argument("--port", type=int, default=8540)
    args = ap.parse_args(argv)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(args.split, args.labeler))
    print(f"Labeling {args.split} as {args.labeler}: http://127.0.0.1:{args.port}  (Ctrl+C to stop)")
    server.serve_forever()


if __name__ == "__main__":
    main()
