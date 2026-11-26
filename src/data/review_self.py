"""Tạo trang duyệt ảnh tự chụp: data/raw/self/review/index.html (mở bằng trình duyệt, không cần mạng).

Ảnh xếp theo giờ chụp, mỗi sản phẩm một màu. Người duyệt:
  - bấm "Tách từ đây" để bắt đầu sản phẩm mới từ ảnh đó, "Gộp nhóm trước" để bỏ đường tách,
  - gõ mã vạch vào ô đầu mỗi nhóm (nhóm NOBC-... là chưa đọc được mã),
  - đổi loại ảnh bằng ô chọn ("bỏ" = không dùng ảnh này),
  - bấm "Tải file sửa" -> review_fix.csv (lưu vào data/raw/self/), rồi chạy
        python -m src.data.organize_self --apply-review
Trang tự lưu nháp trong trình duyệt nên đóng mở lại không mất.

    python -m src.data.review_self
"""
from __future__ import annotations

import json
from pathlib import Path, PureWindowsPath

import pandas as pd
from PIL import Image, ImageOps

from src.data.organize_self import MANIFEST, SELF

try:
    import pillow_heif
    pillow_heif.register_heif_opener()
except ImportError:
    pass

OUT = SELF / "review"
TYPES = ["front", "label", "ingredients", "nutrition", "barcode", "extra", "bỏ"]

HTML = r"""<!doctype html>
<html lang="vi"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Duyệt ảnh tự chụp</title>
<style>
:root{--bg:#f6f6f4;--fg:#1d1d1b;--muted:#6b6b66;--card:#fff;--line:#ddd}
@media (prefers-color-scheme:dark){:root{--bg:#1b1b1a;--fg:#eee;--muted:#a3a39d;--card:#262624;--line:#3a3a38}}
body{margin:0;font:14px/1.4 system-ui,sans-serif;background:var(--bg);color:var(--fg)}
header{position:sticky;top:0;z-index:5;background:var(--bg);border-bottom:1px solid var(--line);padding:10px 16px;display:flex;gap:12px;align-items:center;flex-wrap:wrap}
header b{font-size:16px} header .s{color:var(--muted)}
button{font:inherit;padding:6px 12px;border-radius:6px;border:1px solid var(--line);background:var(--card);color:var(--fg);cursor:pointer}
button.p{background:#1f6feb;color:#fff;border-color:#1f6feb}
main{padding:12px 16px;display:flex;flex-wrap:wrap;gap:8px}
.card{width:168px;background:var(--card);border:4px solid var(--c);border-radius:8px;overflow:hidden;position:relative}
.card.start{margin-left:18px}
.card.start::before{content:"";position:absolute;left:-14px;top:0;bottom:0;width:4px;background:var(--fg);border-radius:2px}
.card img{width:100%;height:200px;object-fit:cover;display:block;cursor:zoom-in;background:#888}
.meta{padding:5px 6px;display:grid;gap:4px}
.row{display:flex;gap:4px;align-items:center;justify-content:space-between}
.n{font-weight:600} .bc{color:var(--muted);font-size:11px}
.cut{padding:2px 6px;font-size:12px;white-space:nowrap}
.card.hide{display:none}
.gap{flex-basis:100%;color:var(--muted);font-size:12px;text-align:center}
input.pid{width:100%;box-sizing:border-box;font:inherit;padding:3px 5px;border:1px solid var(--line);border-radius:4px;background:var(--bg);color:var(--fg)}
input.pid.nobc{border-color:#c62828;background:#c628281a}
select{font:inherit;width:100%}
.warn{font-size:12px;color:#c62828}
#zoom{position:fixed;inset:0;background:#000d;display:none;align-items:center;justify-content:center;z-index:9}
#zoom img{max-width:96vw;max-height:96vh}
.help{color:var(--muted);font-size:13px;flex-basis:100%}
#out{position:fixed;inset:5vh 5vw;background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px;display:none;flex-direction:column;gap:8px;z-index:10;box-shadow:0 10px 40px #0006}
#out textarea{flex:1;font:12px monospace;background:var(--bg);color:var(--fg)}
</style></head><body>
<header><b>Duyệt ảnh tự chụp</b><span class="s" id="stat"></span>
<button class="p" onclick="download()">Tải file sửa (review_fix.csv)</button>
<label><input type="checkbox" id="only" checked onchange="render()"> Chỉ hiện nhóm cần xem</label>
<button onclick="if(confirm('Bỏ mọi chỉnh sửa, quay về kết quả của script?')){localStorage.removeItem(KEY);location.reload()}">Làm lại từ đầu</button>
<span class="help">"Tách từ đây" = ảnh này và các ảnh sau là sản phẩm khác. "Gộp nhóm trước" = nhóm này với nhóm ngay trước là cùng một sản phẩm. Ô đầu nhóm: mã vạch (đỏ = chưa có mã, gõ dãy số dưới mã vạch).
Cùng một sản phẩm chụp ở 2 chỗ khác nhau: gõ cùng mã cho cả 2 nhóm. Bấm ảnh để phóng to.</span></header>
<div id="out"><b>Kết quả duyệt</b><span class="s">Nếu file không tự tải về: bấm "Chép", rồi trong VS Code tạo file <code>data/raw/self/review_fix.csv</code>, dán vào và lưu (Ctrl+S).</span><textarea readonly id="csv"></textarea><div class="row"><button class="p" onclick="copyCsv()">Chép</button><button onclick="document.getElementById('out').style.display='none'">Đóng</button></div></div>
<main id="m"></main><div id="zoom" onclick="this.style.display='none'"><img></div>
<script>
const DATA = __DATA__, TYPES = __TYPES__, KEY = "labelwise-review-v1";
let st = JSON.parse(localStorage.getItem(KEY) || "null");
if (!st || st.n !== DATA.length) st = {n: DATA.length, start: DATA.map(d => d.start), pid: {}, type: DATA.map(d => d.type)};
DATA.forEach((d, i) => { if (d.start && st.pid[i] === undefined) st.pid[i] = d.pid; });
const save = () => localStorage.setItem(KEY, JSON.stringify(st));
const COLORS = ["#1f77b4","#ff7f0e","#2ca02c","#d62728","#9467bd","#8c564b","#e377c2","#17becf","#bcbd22","#7f7f7f"];
function groups(){ const g=[]; let cur=-1; DATA.forEach((d,i)=>{ if(st.start[i]||cur<0){cur=i;} g.push(cur); }); st.start[0]=true; return g; }
function render(){
  const m=document.getElementById("m"); m.innerHTML=""; const g=groups(); const col={}; let k=0;
  const flag=new Set(); DATA.forEach((d,i)=>{ if(d.flag||/^NOBC/.test(st.pid[g[i]]||"")) flag.add(g[i]); });
  const only=document.getElementById("only").checked; let hidden=false;
  DATA.forEach((d,i)=>{
    const pk=st.pid[g[i]]||("#"+g[i]); if(col[pk]===undefined) col[pk]=k++;
    const hide=only&&!flag.has(g[i]);
    if(hide){ hidden=true; return; }
    if(hidden){ const s=document.createElement("div"); s.className="gap"; s.textContent="··· các nhóm không có cảnh báo đã ẩn ···"; m.appendChild(s); hidden=false; }
    const c=document.createElement("div"); c.className="card"+(g[i]===i?" start":""); c.style.setProperty("--c",COLORS[col[pk]%COLORS.length]);
    const head = g[i]===i ? `<input class="pid ${/^NOBC/.test(st.pid[i]||"")?"nobc":""}" value="${st.pid[i]||""}" placeholder="mã vạch"
        onchange="st.pid[${i}]=this.value.trim();save();render()">${d.warn?`<div class="warn">${d.warn}</div>`:""}` : "";
    c.innerHTML=`<img loading="lazy" src="thumbs/${d.thumb}" onclick="zoom('${d.thumb}')">
      <div class="meta">${head}
      <div class="row"><span class="n">${d.name}</span>${d.code?`<span class="bc" title="Số máy đọc được trên riêng ảnh này, có thể sai. Mã dùng thật là ô ở đầu nhóm.">${d.code}</span>`:""}
        ${i===0?"":`<button class="cut" onclick="st.start[${i}]=!st.start[${i}];if(st.start[${i}]&&!st.pid[${i}])st.pid[${i}]='${d.code||"NOBC-"+d.name}';save();render()">${g[i]===i?"Gộp nhóm trước":"Tách từ đây"}</button>`}</div>
      <select onchange="st.type[${i}]=this.value;save()">${TYPES.map(t=>`<option ${t===st.type[i]?"selected":""}>${t}</option>`).join("")}</select></div>`;
    m.appendChild(c);
  });
  const n=new Set(g.map(i=>st.pid[i])).size, nobc=[...new Set(g)].filter(i=>/^NOBC/.test(st.pid[i]||"")).length;
  document.getElementById("stat").textContent=`${DATA.length} ảnh · ${n} sản phẩm · ${nobc} nhóm chưa có mã`;
}
function zoom(t){const z=document.getElementById("zoom");z.querySelector("img").src="thumbs/"+t.replace(".jpg","_big.jpg");z.style.display="flex"}
function download(){
  const g=groups(); const rows=[["src_file","product_id","type"]];
  DATA.forEach((d,i)=>rows.push([d.src, st.pid[g[i]]||"", st.type[i]]));
  const csv="﻿"+rows.map(r=>r.map(x=>`"${String(x).replace(/"/g,'""')}"`).join(",")).join("\n");
  try{ const a=document.createElement("a"); a.href=URL.createObjectURL(new Blob([csv],{type:"text/csv"})); a.download="review_fix.csv"; a.click(); }catch(e){}
  document.getElementById("csv").value=csv.slice(1); document.getElementById("out").style.display="flex";
}
function copyCsv(){ const t=document.getElementById("csv"); t.select();
  (navigator.clipboard?navigator.clipboard.writeText(t.value):Promise.reject()).catch(()=>document.execCommand("copy"))
    .finally(()=>alert("Đã chép. Dán vào file data/raw/self/review_fix.csv rồi lưu.")); }
render();
</script></body></html>
"""


def main() -> None:
    man = pd.read_csv(MANIFEST, dtype=str).sort_values("time").reset_index(drop=True)
    thumbs = OUT / "thumbs"
    thumbs.mkdir(parents=True, exist_ok=True)
    data, prev = [], None
    pid_all = man.product_id.where(man.product_id.notna(), None)
    flagged = set(pid_all[man.warning.notna()]) | {None}   # nhóm có cảnh báo hoặc chưa có mã
    for r in man.itertuples():
        src = SELF / Path(*PureWindowsPath(r.src_file).parts)
        stem = src.parent.name + "_" + src.stem
        small, big = thumbs / f"{stem}.jpg", thumbs / f"{stem}_big.jpg"
        if not big.exists():
            im = ImageOps.exif_transpose(Image.open(src)).convert("RGB")
            im.thumbnail((1400, 1400))
            im.save(big, quality=82)
            im.thumbnail((400, 400))
            im.save(small, quality=80)
        pid = r.product_id if isinstance(r.product_id, str) else "NOBC-" + src.stem
        data.append({
            "src": r.src_file, "name": src.stem.replace("IMG_", ""), "thumb": small.name,
            "code": r.barcode_in_image if isinstance(r.barcode_in_image, str) else "",
            "pid": pid, "start": pid != prev, "type": r.type if isinstance(r.type, str) else "extra",
            "warn": r.warning if isinstance(r.warning, str) else "",
            "flag": (r.product_id if isinstance(r.product_id, str) else None) in flagged,
        })
        prev = pid
    html = HTML.replace("__DATA__", json.dumps(data, ensure_ascii=False)).replace(
        "__TYPES__", json.dumps(TYPES, ensure_ascii=False))
    (OUT / "index.html").write_text(html, encoding="utf-8")
    print(f"{len(data)} ảnh -> {OUT / 'index.html'}")


if __name__ == "__main__":
    main()
