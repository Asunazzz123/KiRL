"""Build a portable, network-free HTML viewer for the third GSM8K step."""

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

RUNS = {
    "kirl_grpo": ("KiRL", "GRPO", "vLLM"),
    "verl_grpo": ("verl", "GRPO", "vLLM"),
    "slime_grpo": ("slime", "GRPO", "SGLang"),
    "kirl_ppo": ("KiRL", "PPO", "vLLM"),
    "verl_ppo": ("verl", "PPO", "vLLM"),
    "slime_ppo": ("slime", "PPO", "SGLang"),
}
METRICS = ("kernel", "nccl", "copy")


def lanes(events, processes, start, end):
    """Keep NVTX intervals separate by process, placing nested ranges in subrows."""
    pid_to_gpu = {p["pid"]: p["gpu"] for p in processes}
    tracks = defaultdict(list)
    for e in events:
        label = e["label"]
        if not label.startswith(("stage/", "worker/")) or label == "stage/step":
            continue
        lo, hi = max(start, e["start_ns"]), min(end, e["end_ns"])
        if hi <= lo:
            continue
        pid = e["pid"]
        gpu = pid_to_gpu.get(pid)
        role = "驱动" if gpu is None else "训练"
        if label.startswith(("worker/actor/", "worker/critic/")):
            role = label.split("/")[1].title()
        key = (gpu if gpu is not None else -1, role, pid)
        tracks[key].append({"lo": (lo - start) / 1e6, "hi": (hi - start) / 1e6, "name": label})
    for (gpu, role, pid), intervals in sorted(tracks.items()):
        rows = []
        for event in sorted(intervals, key=lambda r: (r["lo"], -r["hi"])):
            for row in rows:
                if row[-1]["hi"] <= event["lo"]:
                    row.append(event)
                    break
            else:
                rows.append([event])
        yield {"title": role if gpu < 0 else f"{role} · {gpu}", "pid": pid, "rows": rows}


def load_run(path, d):
    name = path.parent.name
    t, step = d["timeline"], d["step"]
    if step["step"] != 3 or step.get("run", name) != name:
        raise ValueError(f"{path} does not match the third step of {name}")
    lo, hi, n = t["start_ns"], t["end_ns"], t["bins"]
    devices = sorted(t["devices"], key=lambda x: x["gpu"])
    if hi <= lo or not isinstance(n, int) or n <= 0 or [g["gpu"] for g in devices] != [0, 1]:
        raise ValueError(f"Invalid capture window or GPUs in {path}")
    for device in devices:
        for m in METRICS:
            values = device[m]
            if len(values) != n or not all(math.isfinite(v) and 0 <= v <= 100 for v in values):
                raise ValueError(f"Invalid {m} bins in {path}")
    switches = path.with_name("switches.csv")
    switch_rows = []
    if name == "slime_ppo" and switches.exists():
        with switches.open() as f:
            switch_rows = [r for r in csv.DictReader(f) if r["stage"] == "union"]
    return {
        "name": name,
        "switches": switch_rows,
        "title": RUNS[name],
        "duration": (hi - lo) / 1e6,
        "bins": n,
        "devices": devices,
        "lanes": list(lanes(d["nvtx"], d["processes"], lo, hi)),
        "processes": [{k: p[k] for k in ("gpu", "pid", "name", "kernels")} for p in d["processes"]],
        "seconds": step["seconds"],
        "actorScoring": "old_logp_s" in step,
        "tokens": step["tokens"],
        "sequences": step["sequences"],
        "kernels": d["kernel_count"],
    }


def build(root, output):
    runs = []
    for key in RUNS:
        path = root / key / "verification.json"
        if path.is_file():
            record = json.loads(path.read_text(encoding="utf-8"))
            if "timeline" in record:
                runs.append(load_run(path, record))
    if not runs:
        raise ValueError(f"No verification.json containing a timeline under {root}")
    data = json.dumps(runs, separators=(",", ":"), ensure_ascii=False, allow_nan=False).replace("<", r"\u003c")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(TEMPLATE.replace("__TRACES__", data), encoding="utf-8")


TEMPLATE = r"""<!doctype html>
<html lang="zh-CN">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'">
<title>GSM8K 第 3 步 · 双 A800 时间线</title>
<style>
:root{--ink:#142e40;--muted:#536979;--line:#dce5ea;--navy:#102e41;--green:#087d77;
 --label:108px;--value:86px;--kernel:#137f77;--nccl:#5f5cc5;--copy:#c26821;--row:34px}
*{box-sizing:border-box}
body{margin:0;background:#f2f6f8;color:var(--ink);font:14px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC","Microsoft Yahei",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1240px;margin:auto;padding:30px 4vw 44px}
h1,h2,p,dl,dd{margin:0}
h1{font-size:clamp(23px,3vw,32px);font-weight:670;letter-spacing:-.03em;line-height:1.35}
h2{font-size:20px;font-weight:650}
header,.toolbar,.tabs,.section,.hint,.readout,.metric,.gputitle,.ticks{display:flex;align-items:center;gap:10px}
header,.section,.hint,.readout,.gputitle,.metric,.ticks{justify-content:space-between}
header{flex-wrap:wrap;gap:5px 16px}
header p,.note,small,dt,.hint,.ticks,summary,.pid{color:var(--muted)}
small,.note,.hint{font-size:13px}
.kicker{font:600 12px/1.5 ui-monospace,monospace;letter-spacing:.11em;color:var(--green);margin-bottom:6px}
.toolbar{margin:21px 0 15px;flex-wrap:wrap;gap:12px 24px}
.tabs{gap:5px;flex-wrap:wrap}
button,summary{cursor:pointer;font:inherit}
button{border:1px solid var(--line);background:white;color:var(--ink);padding:7px 13px;border-radius:7px;font-size:13px;font-weight:570;line-height:1.35}
button:hover{border-color:#87a6b3}
button[aria-pressed="true"]{background:var(--navy);border-color:var(--navy);color:white}
#single button[aria-pressed="true"]{background:#6b4b1b;border-color:#6b4b1b}
button:focus-visible,summary:focus-visible,[role="slider"]:focus-visible{outline:3px solid #337ead;outline-offset:3px}
.group{font:650 12px/1.4 ui-monospace,monospace;letter-spacing:.03em;color:var(--muted);margin-right:4px}
#single .group{color:#8b541e}
.panel{border-radius:14px;overflow:hidden;background:white;border:1px solid var(--line);box-shadow:0 3px 10px #17344306;padding:20px 24px}
.section{gap:5px 10px;flex-wrap:wrap}
#model{font-weight:500;color:var(--muted);font-size:13px}
dl{display:grid;grid-template-columns:repeat(4,1fr);margin:18px 0;gap:12px}
dl>div{padding-left:18px;border-left:1px solid var(--line)}
dl>div:first-child{padding:0;border:0}
dt{font-size:12px}
dd{font-size:clamp(20px,2vw,25px);line-height:1.45;font-weight:620;letter-spacing:-.025em}
dd small{font-size:.6em;letter-spacing:0}
#step{color:#087770}
.hint{border-top:1px solid var(--line);padding:15px 0 7px;gap:2px 10px;flex-wrap:wrap}
.hint strong{color:var(--ink);font-size:14px}
#graph{cursor:crosshair;position:relative;outline-offset:4px;touch-action:pan-y}
#graph>*{user-select:none;-webkit-user-select:none}
.r{display:grid;grid-template-columns:var(--label) minmax(0,1fr) var(--value);align-items:center}
.ticks{height:26px;position:relative;font-size:11px;font-weight:500}
.ticks span{position:absolute;transform:translateX(-50%)}
.ticks span:first-child{transform:none}
.ticks span:last-child{transform:translateX(-100%)}
.pid{font:11px/1.35 ui-monospace,monospace;display:block}
.scope{font-size:13px;font-weight:560}
.phase{height:25px;background:#f0f4f7;display:block;position:relative;overflow:hidden;border-radius:3px;margin:2px 0}
.bar{position:absolute;height:100%;text-align:center;line-height:25px;font-size:12px;color:white;white-space:nowrap;overflow:hidden}
.a{background:#245a83}.b{background:#167973}.c{background:#765398}.d{background:#9d552e}.e{background:#607687}
.gputitle{position:relative;z-index:1;background:white;margin:14px 0 3px;gap:8px;font:650 12px/1.7 ui-monospace,monospace;letter-spacing:.04em}
.gputitle:after{content:"";flex:1;height:1px;background:var(--line)}
.gputitle span{font:12px/1.5 -apple-system,BlinkMacSystemFont,sans-serif;color:var(--muted);order:3;letter-spacing:0;text-align:right}
.metric{font-size:12px;justify-content:flex-start;gap:7px;font-weight:560}
.dot{display:inline-block;background:var(--tone);border-radius:3px;width:9px;height:9px;flex-shrink:0}
.cell{height:var(--row);margin:1px 0;background:#eff4f6;border-radius:2px;overflow:hidden}
.cell svg{display:block;width:100%;height:100%;fill:var(--tone)}
.value{text-align:right;font-weight:600;font-size:13px}
.cursor{pointer-events:none;position:absolute;left:var(--label);right:var(--value);top:27px;bottom:1px}
.cursor i{position:absolute;top:0;bottom:0;border-left:1px solid #102a3ade;box-shadow:1px 0 0 #fff9}
.cursor i:after{content:"";position:absolute;top:-2px;left:-4px;border:4px solid transparent;border-top:6px solid var(--ink)}
.grid{background-image:linear-gradient(to right,#627f921f 1px,transparent 1px);background-size:var(--spacing) 100%}
.readout{margin:12px 0 10px;font-size:13px;align-items:flex-start;background:#ebf3f6;padding:10px 13px;border-radius:6px;gap:5px 15px}
#when{white-space:nowrap;font-weight:650;font-family:ui-monospace,monospace}
#where{text-align:right;overflow-wrap:anywhere}
.note{line-height:1.65}
#scoring{border-left:3px solid var(--green);padding:4px 12px;margin-bottom:16px;background:#f3f8f9}
#scoring button{font-size:12px;padding:4px 8px;margin:3px 6px 3px 0}
details{border-top:1px solid var(--line);margin-top:14px;padding-top:11px}
summary{color:var(--ink);font-size:13px;font-weight:600}
table{font-size:12px;width:100%;border-collapse:collapse;table-layout:fixed}
td,th{text-align:right;padding:7px 2px;overflow-wrap:anywhere;border-bottom:1px solid #e6edf0}
th{color:var(--muted);font-weight:500}
th:first-child,td:first-child{text-align:left;width:46%}
td:first-child{font-family:ui-monospace,monospace}
td button{font:inherit;border:0;padding:2px 0;text-align:left;color:#235e8b;background:none;max-width:100%;overflow-wrap:anywhere}
td button:hover{text-decoration:underline}
footer{margin-top:13px}
@media(max-width:740px){
 :root{--label:84px;--value:54px;--row:29px}
 main{padding:17px 10px 24px}.panel{padding:16px 12px}
 .toolbar{margin:14px 0;gap:8px}.tabs{gap:4px}.group{margin:0 2px 0 0;font-size:11px}
 button{padding:8px 9px;font-size:12px}
 dl{grid-template-columns:1fr 1fr;margin:12px 0}
 dl>div:nth-child(3){border:0;padding:0}
 .metric,.scope,.value,.hint,.note,.readout{font-size:12px}
 .readout{flex-wrap:wrap}.pid{font-size:10px}
 .ticks{font-size:10px}.bar{font-size:11px}#where{text-align:left}
 .metric{gap:4px}.dot{width:7px;height:7px}#where{display:block}
 table{font-size:11px}th:first-child,td:first-child{width:37%}
}
@media(max-width:420px){:root{--label:73px;--value:46px}.toolbar{display:grid;grid-template-columns:1fr}
 .metric{font-size:11px}.scope{font-size:11px}.gputitle span{font-size:11px}.readout{display:block}
 .gputitle{flex-wrap:wrap;gap:3px}.gputitle span{flex-basis:100%;text-align:left}}
@media print{.toolbar,.cursor,.readout,details{display:none}body{background:white}*{print-color-adjust:exact}main{padding:0}}
</style>
<main>
<div class="kicker">NSIGHT SYSTEMS　/　GSM8K</div>
<header><h1>双 A800 单步时间线</h1><p>Qwen3.5-4B-Base　·　2 × A800 80 GB</p></header>
<nav class="toolbar" aria-label="切换训练任务">
  <div class="tabs" id="grpo" role="group" aria-label="GRPO"><span class="group">GRPO</span></div>
  <div class="tabs" id="ppo" role="group" aria-label="PPO"><span class="group">PPO</span></div>
  <div class="tabs" id="single" role="group" aria-label="Megatron 单测"><span class="group">独立单测</span></div>
</nav>
<article class="panel">
  <div class="section"><h2 id="run"></h2><span id="model"></span></div>
  <dl>
    <div><dt>第 3 步用时</dt><dd id="step"></dd></div>
    <div><dt>回答 tokens</dt><dd id="tokens"></dd></div>
    <div><dt>CUDA Kernel 次数</dt><dd id="kernels"></dd></div>
    <div><dt>时间轴跨度</dt><dd id="span"></dd></div>
  </dl>
  <div id="scoring" hidden></div>
  <div class="hint"><strong>NVTX 阶段与 GPU 活动</strong><span id="scale"></span></div>
  <div id="graph" role="slider" tabindex="0" aria-label="选择时间格" aria-valuemin="1" aria-describedby="hint"></div>
  <div class="readout"><span id="when"></span><span id="where"></span></div>
  <p class="note" id="hint">移动指针、点按或使用方向键查看时间格。柱高与右侧读数表示格内活动时间占比，纵轴为 0–100%，读数取整。同类事件按时间并集计算。NCCL 已计入内核，拷贝可与内核重叠，三行不可相加。时间占比不代表 SM 利用率。</p>
  <details><summary id="stages"></summary><table><thead><tr><th>NVTX 标签</th><th>PID</th><th>起点 ms</th><th>时长 ms</th></tr></thead><tbody id="stageRows"></tbody></table></details>
  <details><summary id="pids"></summary><table><thead><tr><th>进程</th><th>PID</th><th>物理 GPU</th><th>内核次数</th></tr></thead><tbody id="processRows"></tbody></table></details>
  <div id="switches" hidden>
    <h2 style="margin-top:20px">Actor 和 Critic 切换时的主机内存开销</h2>
    <div style="overflow:auto"><table><thead><tr><th>GPU</th><th>切换时长</th><th>cudaMallocHost</th><th>cudaFreeHost</th><th>分配及释放占比</th></tr></thead><tbody id="switchRows"></tbody></table></div>
    <p class="note">切换包括两个角色的休眠与唤醒。按物理卡分别合并重叠区间，主机 API 时长包含调用内部等待，无法直接视为可以节省的时间。</p>
  </div>
</article>
<footer class="note">第 1、2 步预热，只采集第 3 步。步时取训练日志，横轴从时间窗起点开始。NVTX 只显示已记录的区间，空白处仍可能有 GPU 活动。Nsight 跟踪会引入额外开销，性能比较请使用此前未开启 Nsight 的 20 步实验结果。</footer>
</main>
<script type="application/json" id="records">__TRACES__</script>
<script>
"use strict";
const runs=JSON.parse(document.getElementById('records').textContent);
const $=id=>document.getElementById(id), graph=$('graph'), pretty=n=>n.toLocaleString("en-US");
const metrics={kernel:'全部内核',nccl:'NCCL',copy:'拷贝'};
const phases={
  rollout:'生成',gen:'生成',train:'训练','train.microstep':'前向与反传','train.optimizer':'优化器',
  reward:'评分',advantages:'优势',adv:'优势',values:'估值',old_values:'估值',policy_forward:'策略前向',
  reference_forward:'参考前向',ref:'参考前向',old_log_prob:'旧策略',ref_logprob_s:'参考前向',
  no_grad:'Actor 无梯度前向',grad:'Actor 训练前向',
  old_logprob_s:'旧策略',logprob_s:'旧策略',actor_update_s:'策略更新',critic_update_s:'价值更新',
  update_critic:'价值更新',update_actor:'策略更新',values_s:'估值',weight_sync:'权重发布',
  publish:'权重发布',update_weights:'权重发布',clear:'清理',sleep:'休眠',wake_up:'唤醒',
  reload_process_groups:'重建通信组',destroy_process_groups:'销毁通信组',release_rollout:'释放推理',
  restore_weights:'恢复权重',restore_kv:'恢复 KV'
};
const key=name=>name.split('/').pop().replace(/^(grpo|ppo)\./,'');
const label=name=>phases[key(name)] || key(name);
function tone(name){
 const k=key(name);
 if (k==='gen'||k==='rollout') return 'a';
 if (/sync|publish|update_weights|restore|release|clear|sleep|wake|process_groups/.test(k)) return 'd';
 if (/values|critic|ref|old_log/.test(k)) return 'c';
 return /reward|adv|optimizer/.test(k)?'e':'b';
}
function node(parent,tag,cls,text){
 const x=document.createElement(tag);
 if(cls) x.className=cls;
 if(text!==undefined) x.textContent=text;
 parent.append(x);
 return x;
}
let run,idx=0,values=[],marker,axis,stages=[],frameWidth=0;
for (const r of runs){
 const solo=r.name==='slime_ppo';
 const button=node($(solo?'single':r.title[1].toLowerCase()),'button','',solo?'slime PPO · Megatron':r.title[0]);
 button.dataset.run=r.name;
 button.onclick=()=>{if(run!==r) select(r)};
}
for(const group of document.querySelectorAll('.tabs')) if(!group.querySelector('button'))group.remove();
function select(r){
 run=r;
 document.querySelectorAll('nav button').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.run===r.name)));
 $('run').textContent=r.title[0]+' · '+r.title[1];
 $('model').textContent=(r.name==='slime_ppo'?'Megatron 单测，不纳入对照':'FSDP2')+'　·　'+r.title[2]+'　·　'+r.sequences+' 条回答'+(r.actorScoring?'　·　Actor 重算旧概率':'');
 $('step').textContent=r.seconds.toFixed(3)+' s';
 $('tokens').textContent=pretty(r.tokens);
 $('switches').hidden=!r.switches.length;
 $('switchRows').replaceChildren();
 for(const v of r.switches){
   const tr=node($('switchRows'),'tr');
   for(const value of [v.gpu,...[v.window_s,v.cudaMallocHost_s,v.cudaFreeHost_s].map(x=>Number(x).toFixed(3)+' s'),v.pinned_pct+'%']) node(tr,'td','',value);
 }
 $('kernels').textContent=pretty(r.kernels);
 $('span').textContent=(r.duration/1000).toFixed(3)+' s';
 $('scale').textContent=r.bins+' 格　·　每格 '+(r.duration/r.bins).toFixed(2)+' ms';
 const proc=$('processRows');
 proc.replaceChildren();
 $('pids').textContent='CUDA 进程明细（'+new Set(r.processes.map(p=>p.pid)).size+' 个进程）';
 for(const p of [...r.processes].sort((a,b)=>a.gpu-b.gpu||a.pid-b.pid)){
   const tr=node(proc,'tr');
   for(const value of [p.name,p.pid,p.gpu,pretty(p.kernels)]) node(tr,'td','',value);
 }
 stages=r.lanes.flatMap(l=>l.rows.flatMap(row=>row.map(e=>({...e,pid:l.pid,track:l.title})))).sort((a,b)=>a.lo-b.lo);
 const focus=$('scoring');
 focus.replaceChildren();
 focus.hidden=!r.actorScoring;
 if(r.actorScoring){
   const ppo=r.name==='kirl_ppo';
   node(focus,'div','note',ppo?'PPO 在估值时完成无梯度 Actor 前向，随后从同一份 logits 提取旧概率。':'GRPO 的旧概率阶段包含一次无梯度 Actor 前向。');
   node(focus,'span','note','定位 GPU 0 的训练进程　');
   for(const k of [...(ppo?['old_values']:[]),'no_grad','old_log_prob','grad']){
     const e=stages.find(s=>s.track==='训练 · 0' && key(s.name)===k);
     if(!e) continue;
     const title=k==='old_log_prob'?(ppo?'提取旧概率':'旧概率阶段'):label(e.name);
     const b=node(focus,'button','',title+' '+(e.hi-e.lo).toFixed(2)+' ms');
     b.onclick=()=>{inspect(Math.floor((e.lo+e.hi)/2/r.duration*r.bins));graph.focus({preventScroll:true})};
   }
 }
 $('stages').textContent='NVTX 区间明细（'+stages.length+' 段，点按标签定位）';
 const body=$('stageRows');
 body.replaceChildren();
 for(const e of stages){
   const tr=node(body,'tr'), b=node(node(tr,'td'),'button','',e.name);
   b.onclick=()=>{inspect(Math.floor((e.lo+e.hi)/2/r.duration*r.bins));graph.focus({preventScroll:true});graph.scrollIntoView({block:'nearest'})};
   for(const value of [e.pid,e.lo.toFixed(3),(e.hi-e.lo).toFixed(3)]) node(tr,'td','',value);
 }
 idx=Math.floor(r.bins/2);
 draw();
}
function draw(){
 graph.replaceChildren();
 frameWidth=graph.clientWidth;
 graph.setAttribute('aria-valuemax',run.bins);
 const row=node(graph,'div','r');
 node(row,'span','pid','时间 / s');
 axis=node(row,'div','ticks');
 node(row,'span','pid value','格内占比');
 const w=axis.clientWidth, n=w>=600?8:w>=315?4:2;
 graph.style.setProperty('--spacing',100/n+'%');
 for(let i=0;i<=n;i++)node(axis,'span','',i===0?'0':(i/n*run.duration/1000).toFixed(2)).style.left=i/n*100+'%';
 for(const l of run.lanes){
   const outer=node(graph,'div','r'), caption=node(outer,'div','scope',l.title);
   node(caption,'span','pid','PID '+l.pid);
   const rows=node(outer,'div');
   for(const line of l.rows){
     const band=node(rows,'div','phase grid');
     for(const e of line){
       const width=(e.hi-e.lo)/run.duration;
       const x=node(band,'div','bar '+tone(e.name),width*w>14*label(e.name).length+5?label(e.name):'');
       x.style.left=e.lo/run.duration*100+'%';
       x.style.width=width*100+'%';
     }
   }
 }
 values=[];
 for(const d of run.devices){
   const title=node(graph,'div','gputitle','GPU '+d.gpu);
   const duration=ms=>ms>=1000?(ms/1000).toFixed(3)+' s':ms.toFixed(1)+' ms';
   const totals=Object.keys(metrics).filter(k=>Number.isFinite(d[k+'_ms'])).map(k=>metrics[k]+' '+duration(d[k+'_ms']));
   if(totals.length) node(title,'span','',totals.join('　·　'));
   for(const [key,desc] of Object.entries(metrics)){
     const row=node(graph,'div','r'), cap=node(row,'div','metric');
     row.style.setProperty('--tone','var(--'+key+')');
     node(cap,'i','dot');node(cap,'span','',desc);
     const el=node(row,'div','cell grid');
     const svg=document.createElementNS('http://www.w3.org/2000/svg','svg');
     svg.setAttribute('viewBox','0 0 '+run.bins+' 100');
     svg.setAttribute('preserveAspectRatio','none');
     const path=document.createElementNS(svg.namespaceURI,'path');
     path.setAttribute('d',d[key].map((y,i)=>y?'M'+i+' 100v-'+y+'h1v'+y+'z':'').join(''));
     svg.append(path); el.append(svg);
     values.push([node(row,'span','value'),d[key]]);
   }
 }
 marker=node(node(graph,'div','cursor'),'i');
 inspect(idx);
}
function inspect(i){
 idx=Math.min(run.bins-1,Math.max(0,i));
 const start=run.duration*idx/run.bins, end=run.duration*(idx+1)/run.bins;
 const fmt=v=>(v/1000).toFixed(3);
 marker.style.left=(idx+.5)*100/run.bins+'%';
 for(const [x,v] of values) x.textContent=v[idx]+'%';
 const active=stages.filter(e=>e.lo<end && e.hi>start);
 const info=run.lanes.map(l=>{
   const terms=[...new Set(active.filter(e=>e.pid===l.pid).map(e=>label(e.name)))];
   return terms.length?l.title+'　'+terms.join(' / '):'';
 }).filter(Boolean);
 $('when').textContent=fmt(start)+' – '+fmt(end)+' s';
 $('where').textContent=info.join('　·　')||'此时间格没有 NVTX 阶段标签';
 graph.setAttribute('aria-valuenow',idx+1);
 graph.setAttribute('aria-valuetext',[$('when').textContent,$('where').textContent,...run.devices.map(d=>'GPU '+d.gpu+' '+Object.keys(metrics).map(k=>metrics[k]+d[k][idx]+'%').join(' '))].join('，'));
}
function point(event){
 const box=axis.getBoundingClientRect();
 if(event.clientX>=box.left && event.clientX<=box.right) inspect(Math.floor((event.clientX-box.left)*run.bins/box.width));
}
graph.addEventListener('pointermove',point);
graph.addEventListener('pointerdown',point);
graph.addEventListener('keydown',e=>{
 const i={ArrowRight:idx+1,ArrowLeft:idx-1,ArrowUp:idx+1,ArrowDown:idx-1,Home:0,End:run.bins-1}[e.key];
 if(i!==undefined){e.preventDefault();inspect(i)}
});
select(runs[0]);
new ResizeObserver(()=>{if(graph.clientWidth!==frameWidth)draw()}).observe(graph);
</script>
</html>"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw_root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build(args.raw_root, args.output)
