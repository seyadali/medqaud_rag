from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

TEMPLATE = r"""<meta charset="utf-8">
<title>__TITLE__</title>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap">
<style>
/* Layout: summary tiles → judge-probability strips → agreement matrices → per-trace ledger. Clinical slate + cobalt, monospace for numbers. */
:root{
  --bg:#f3f5f8; --surface:#ffffff; --fg:#17202b; --muted:#5b6878; --line:#d7dde6;
  --accent:#1f5fd6; --accent-soft:#dde8fb;
  --good:#1f8a5b; --good-soft:#dcf3e8; --bad:#c43d3d; --bad-soft:#f9dede; --warn:#b7791f; --warn-soft:#fbeccf; --none:#8a94a3; --none-soft:#e8ebf0;
  --sans:"IBM Plex Sans",system-ui,-apple-system,"Segoe UI",sans-serif;
  --mono:"IBM Plex Mono",ui-monospace,SFMono-Regular,Menlo,monospace;
}
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){
  --bg:#0f141b; --surface:#171e27; --fg:#e6ebf2; --muted:#98a4b5; --line:#2a3441;
  --accent:#6f9cf5; --accent-soft:#1c2a45;
  --good:#4cc08a; --good-soft:#163526; --bad:#ef7676; --bad-soft:#3f1d1d; --warn:#e0a94a; --warn-soft:#3b2d12; --none:#7d8795; --none-soft:#232b36; color-scheme:dark}}
:root[data-theme="dark"]{
  --bg:#0f141b; --surface:#171e27; --fg:#e6ebf2; --muted:#98a4b5; --line:#2a3441;
  --accent:#6f9cf5; --accent-soft:#1c2a45;
  --good:#4cc08a; --good-soft:#163526; --bad:#ef7676; --bad-soft:#3f1d1d; --warn:#e0a94a; --warn-soft:#3b2d12; --none:#7d8795; --none-soft:#232b36; color-scheme:dark}
*{box-sizing:border-box}
body{background:var(--bg);color:var(--fg);font-family:var(--sans);font-size:15px;line-height:1.5;padding-inline:clamp(16px,4vw,40px);padding-block:28px 56px}
h1,h2,h3{margin:0;text-wrap:balance;font-weight:600}
h1{font-size:clamp(1.5rem,3vw,2rem);letter-spacing:-.01em}
h2{font-size:1.05rem}
.eyebrow{font-family:var(--mono);font-size:.72rem;letter-spacing:.08em;text-transform:uppercase;color:var(--muted)}
.wrap{max-width:1180px;margin:0 auto;display:grid;gap:28px}
header{display:grid;gap:6px}
header p{margin:0;color:var(--muted);max-width:70ch}
.num{font-family:var(--mono);font-variant-numeric:tabular-nums}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px}
.tile{background:var(--surface);border:1px solid var(--line);border-radius:10px;padding:14px 16px;display:grid;gap:4px;min-width:0}
.tile .v{font-family:var(--mono);font-size:1.7rem;line-height:1.1;font-variant-numeric:tabular-nums}
.tile .s{font-size:.8rem;color:var(--muted)}
.tile.good .v{color:var(--good)} .tile.bad .v{color:var(--bad)} .tile.warn .v{color:var(--warn)} .tile.accent .v{color:var(--accent)}
.note{border-left:3px solid var(--warn);background:var(--warn-soft);padding:12px 16px;border-radius:0 8px 8px 0;display:grid;gap:4px}
.note p{margin:0}
section{display:grid;gap:12px}
.card{background:var(--surface);border:1px solid var(--line);border-radius:10px;padding:16px;min-width:0}
.two{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:16px}
.strip{display:grid;gap:10px}
.strip svg{width:100%;height:auto;display:block}
.legend{display:flex;flex-wrap:wrap;gap:14px;font-size:.8rem;color:var(--muted)}
.legend span::before{content:"";display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:6px;vertical-align:-1px;background:var(--c)}
.cm{display:grid;grid-template-columns:auto 1fr 1fr;gap:6px;align-items:stretch;font-size:.85rem}
.cm .h{color:var(--muted);font-size:.75rem;text-align:center;align-self:end;padding-bottom:4px}
.cm .r{color:var(--muted);font-size:.75rem;display:flex;align-items:center;justify-content:flex-end;padding-right:6px}
.cm .c{border-radius:8px;padding:14px 10px;text-align:center;font-family:var(--mono);font-size:1.4rem;background:var(--none-soft)}
.cm .c small{display:block;font-family:var(--sans);font-size:.72rem;color:var(--muted)}
.cm .c.agree{background:var(--good-soft);color:var(--good)} .cm .c.dis{background:var(--bad-soft);color:var(--bad)}
.bars{display:grid;gap:8px;font-size:.85rem}
.bar{display:grid;grid-template-columns:110px 1fr 44px;align-items:center;gap:10px}
.bar .t{height:14px;border-radius:4px;background:var(--accent);min-width:2px}
.bar .t.miss{background:var(--bad)} .bar .t.none{background:var(--none)}
.bar .lab{color:var(--muted)}
.toolbar{display:flex;flex-wrap:wrap;gap:8px;align-items:center}
.toolbar button{font:inherit;font-size:.82rem;padding:6px 12px;border-radius:999px;border:1px solid var(--line);background:var(--surface);color:var(--fg);cursor:pointer}
.toolbar button[aria-pressed="true"]{background:var(--accent);border-color:var(--accent);color:#fff}
.toolbar button:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
.tablewrap{overflow-x:auto;border:1px solid var(--line);border-radius:10px;background:var(--surface)}
table{border-collapse:collapse;width:100%;font-size:.85rem;min-width:720px}
th,td{padding:9px 12px;text-align:left;border-bottom:1px solid var(--line);vertical-align:top}
th{font-size:.72rem;letter-spacing:.06em;text-transform:uppercase;color:var(--muted);font-weight:500;position:sticky;top:0;background:var(--surface)}
tr:last-child td{border-bottom:0}
.pill{display:inline-flex;align-items:center;gap:6px;padding:2px 9px;border-radius:999px;font-size:.75rem;font-weight:500;white-space:nowrap}
.pill.t{background:var(--good-soft);color:var(--good)} .pill.f{background:var(--bad-soft);color:var(--bad)} .pill.n{background:var(--none-soft);color:var(--none)}
.pill .p{font-family:var(--mono);font-weight:400;opacity:.85}
.pill.band{box-shadow:inset 0 0 0 1.5px var(--warn)}
td.tid{font-family:var(--mono);font-size:.78rem;color:var(--muted)}
tr.dis td{background:color-mix(in srgb,var(--bad-soft) 35%,transparent)}
details{margin-top:6px}
details summary{cursor:pointer;color:var(--accent);font-size:.78rem}
details div{margin-top:6px;display:grid;gap:6px;font-size:.8rem;color:var(--muted);max-width:70ch}
details b{color:var(--fg);font-weight:500}
.foot{color:var(--muted);font-size:.8rem}
@media (prefers-reduced-motion:no-preference){.tile,.card{transition:border-color .15s}}
</style>

<div class="wrap">
<header>
  <div class="eyebrow">__EYEBROW__</div>
  <h1>__TITLE__</h1>
  <p>__INTRO__</p>
</header>

<div class="tiles" id="tiles"></div>

<div class="note" id="dq"></div>

<section>
  <h2>Jev decision probabilities</h2>
  <div class="card strip">
    <div class="legend"><span style="--c:var(--good)">Jev and text judge agree</span><span style="--c:var(--bad)">disagree</span><span style="--c:var(--none)">text judge missing</span><span style="--c:var(--warn)">__BAND_LOW__-__BAND_HIGH__ routing band</span></div>
    <div id="strips"></div>
  </div>
</section>

<section>
  <h2>Agreement with the text judge</h2>
  <div class="two" id="cms"></div>
</section>

<section>
  <h2>Retrieval</h2>
  <div class="two">
    <div class="card"><div class="eyebrow" style="margin-bottom:10px">Rank of the gold context among top-5</div><div class="bars" id="ranks"></div></div>
    <div class="card"><div class="eyebrow" style="margin-bottom:10px">Judge pass rates (scored traces only)</div><div class="bars" id="passrates"></div></div>
  </div>
</section>

<section>
  <h2>Per-trace ledger</h2>
  <div class="toolbar" id="filters"></div>
  <div class="tablewrap"><table>
    <thead><tr><th>Trace</th><th>Gold rank</th><th>No contradiction · Jev</th><th>No contradiction · text</th><th>Coverage · Jev</th><th>Coverage · text</th></tr></thead>
    <tbody id="rows"></tbody>
  </table></div>
  <p class="foot">Rationales come from the text judge; Jev emits only the probability. Highlighted rows are Jev–text disagreements.</p>
</section>
</div>

<script id="data" type="application/json">__DATA__</script>
<script>
const rows = JSON.parse(document.getElementById('data').textContent);
const BAND=[__BAND_LOW__,__BAND_HIGH__];
const scored = rows.filter(r=>r.jev_no_contradiction!==null);
const cnt=(arr,f)=>arr.filter(f).length;
const pct=(a,b)=>b?Math.round(100*a/b)+'%':'–';
const pairs=[["jev_no_contradiction","llm_no_contradiction","No contradiction"],["jev_coverage","llm_coverage","Coverage"]];

function agreement(j,l){
  const both=rows.filter(r=>r[j]!==null&&r[l]!==null);
  const agree=cnt(both,r=>r[j]===r[l]);
  const band=both.filter(r=>r[j+'_prob']>=BAND[0]&&r[j+'_prob']<=BAND[1]);
  const routed=cnt(both,r=>(band.includes(r)?r[l]:r[j])===r[l]);
  return {both,agree,band,routed,tt:cnt(both,r=>r[j]&&r[l]),tf:cnt(both,r=>r[j]&&!r[l]),ft:cnt(both,r=>!r[j]&&r[l]),ff:cnt(both,r=>!r[j]&&!r[l])};
}
const A={}; pairs.forEach(([j,l])=>A[j]=agreement(j,l));

const tiles=[
  ['Scored traces',`${scored.length}<span style="font-size:1rem;color:var(--muted)">/${rows.length}</span>`,'with any judge output','warn'],
  ['Jev · no contradiction',pct(cnt(scored,r=>r.jev_no_contradiction),scored.length),`${cnt(scored,r=>r.jev_no_contradiction)} of ${scored.length} pass`,'good'],
  ['Jev · coverage',pct(cnt(scored,r=>r.jev_coverage),scored.length),`${cnt(scored,r=>r.jev_coverage)} of ${scored.length} pass`,'accent'],
  ['Gold context retrieved',pct(cnt(scored,r=>r.retrieval_hit),scored.length),`${cnt(scored,r=>r.retrieval_rank===1)} at rank 1`,'good'],
  ['Agreement · contradiction',pct(A.jev_no_contradiction.agree,A.jev_no_contradiction.both.length),`${A.jev_no_contradiction.agree}/${A.jev_no_contradiction.both.length} · ${A.jev_no_contradiction.routed}/${A.jev_no_contradiction.both.length} after routing`,'accent'],
  ['Agreement · coverage',pct(A.jev_coverage.agree,A.jev_coverage.both.length),`${A.jev_coverage.agree}/${A.jev_coverage.both.length} · ${A.jev_coverage.routed}/${A.jev_coverage.both.length} after routing`,'accent'],
];
document.getElementById('tiles').innerHTML=tiles.map(([k,v,s,c])=>`<div class="tile ${c}"><div class="eyebrow">${k}</div><div class="v">${v}</div><div class="s">${s}</div></div>`).join('');

const unscored=rows.length-scored.length, noLLM=cnt(scored,r=>r.llm_no_contradiction===null||r.llm_coverage===null);
document.getElementById('dq').innerHTML=`<div class="eyebrow" style="color:var(--warn)">Data quality</div>
<p><b>${unscored} of ${rows.length} traces carry no scores at all</b> (no judge or retrieval value), so every rate on this page is computed over the ${scored.length} scored traces, not 50. On ${noLLM} scored traces the gemma3 text judge returned nothing for at least one criterion, which shrinks the agreement sample to ${A.jev_no_contradiction.both.length} and ${A.jev_coverage.both.length}. Every record also has a null <span class="num">id</span>: the question-to-id mapping in the analyzer did not resolve, so rows are keyed by trace id.</p>`;

function strip(j,l,label){
  const W=900,H=96,L=70,R=30,y=52;
  const x=p=>L+(W-L-R)*p;
  const pts=rows.filter(r=>r[j+'_prob']!==undefined&&r[j+'_prob']!==null).map(r=>({p:r[j+'_prob'],c:r[l]===null?'var(--none)':(r[j]===r[l]?'var(--good)':'var(--bad)'),r}));
  const dots=pts.map(d=>`<circle cx="${x(d.p).toFixed(1)}" cy="${y}" r="7" fill="${d.c}" fill-opacity=".75" stroke="var(--surface)" stroke-width="1.5"><title>${d.r.trace_id.slice(3,11)} · p=${d.p}</title></circle>`).join('');
  const ticks=[0,.25,.5,.75,1].map(t=>`<line x1="${x(t)}" x2="${x(t)}" y1="${y-16}" y2="${y+16}" stroke="var(--line)"/><text x="${x(t)}" y="${y+34}" text-anchor="middle" font-size="11" fill="var(--muted)" font-family="var(--mono)">${t}</text>`).join('');
  return `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${label} probabilities">
   <rect x="${x(BAND[0])}" y="${y-22}" width="${x(BAND[1])-x(BAND[0])}" height="44" fill="var(--warn)" fill-opacity=".14" rx="4"/>
   <line x1="${x(0)}" x2="${x(1)}" y1="${y}" y2="${y}" stroke="var(--line)" stroke-width="2"/>
   ${ticks}
   <line x1="${x(.5)}" x2="${x(.5)}" y1="${y-24}" y2="${y+24}" stroke="var(--fg)" stroke-dasharray="3 3"/>
   <text x="8" y="${y+4}" font-size="12" fill="var(--fg)" font-weight="600">${label}</text>
   <text x="8" y="${y+18}" font-size="10" fill="var(--muted)">n=${pts.length}</text>
   ${dots}</svg>`;
}
document.getElementById('strips').innerHTML=pairs.map(([j,l,n])=>strip(j,l,n)).join('');

document.getElementById('cms').innerHTML=pairs.map(([j,l,n])=>{const a=A[j];return `<div class="card"><div class="eyebrow" style="margin-bottom:10px">${n} · ${a.both.length} traces with both verdicts · ${a.band.length} in routing band</div>
<div class="cm"><div></div><div class="h">text judge: pass</div><div class="h">text judge: fail</div>
<div class="r">Jev: pass</div><div class="c agree">${a.tt}<small>both pass</small></div><div class="c dis">${a.tf}<small>Jev accepts, text rejects</small></div>
<div class="r">Jev: fail</div><div class="c dis">${a.ft}<small>Jev rejects, text accepts</small></div><div class="c agree">${a.ff}<small>both fail</small></div></div></div>`}).join('');

const rk=[['Rank 1',cnt(rows,r=>r.retrieval_rank===1),''],['Rank 2',cnt(rows,r=>r.retrieval_rank===2),''],['Rank 3',cnt(rows,r=>r.retrieval_rank===3),''],['Missed',cnt(rows,r=>r.retrieval_rank===0),'miss'],['Unscored',cnt(rows,r=>r.retrieval_rank===null),'none']];
const mx=Math.max(...rk.map(x=>x[1]));
document.getElementById('ranks').innerHTML=rk.map(([k,v,c])=>`<div class="bar"><span class="lab">${k}</span><div class="t ${c}" style="width:${100*v/mx}%"></div><span class="num">${v}</span></div>`).join('');
const pr=[['Jev · no contr.',cnt(scored,r=>r.jev_no_contradiction),scored.length],['Text · no contr.',cnt(rows,r=>r.llm_no_contradiction===true),cnt(rows,r=>r.llm_no_contradiction!==null)],['Jev · coverage',cnt(scored,r=>r.jev_coverage),scored.length],['Text · coverage',cnt(rows,r=>r.llm_coverage===true),cnt(rows,r=>r.llm_coverage!==null)]];
document.getElementById('passrates').innerHTML=pr.map(([k,v,n])=>`<div class="bar"><span class="lab">${k}</span><div class="t" style="width:${n?100*v/n:0}%"></div><span class="num">${v}/${n}</span></div>`).join('');

const pill=(v,p)=>{if(v===null)return `<span class="pill n">none</span>`;const band=p!==undefined&&p!==null&&p>=BAND[0]&&p<=BAND[1];return `<span class="pill ${v?'t':'f'}${band?' band':''}">${v?'pass':'fail'}${p!==undefined&&p!==null?`<span class="p">${p.toFixed(2)}</span>`:''}</span>`};
const isDis=r=>pairs.some(([j,l])=>r[j]!==null&&r[l]!==null&&r[j]!==r[l]);
const views={all:r=>true,scored:r=>r.jev_no_contradiction!==null,disagree:isDis,band:r=>pairs.some(([j])=>r[j+'_prob']>=BAND[0]&&r[j+'_prob']<=BAND[1]),unscored:r=>r.jev_no_contradiction===null};
const labels={all:'All',scored:'Scored',disagree:'Disagreements',band:'In routing band',unscored:'Unscored'};
let view='scored';
function render(){
  document.getElementById('filters').innerHTML=Object.keys(views).map(k=>`<button id="f-${k}" aria-pressed="${k===view}" data-v="${k}">${labels[k]} <span class="num">${cnt(rows,views[k])}</span></button>`).join('');
  document.querySelectorAll('#filters button').forEach(b=>b.onclick=()=>{view=b.dataset.v;render();});
  const list=rows.filter(views[view]).sort((a,b)=>(a.jev_no_contradiction===null)-(b.jev_no_contradiction===null)||(a.jev_no_contradiction_prob??2)-(b.jev_no_contradiction_prob??2));
  document.getElementById('rows').innerHTML=list.map(r=>{
    const rk=r.retrieval_rank===null?'<span class="pill n">none</span>':r.retrieval_rank===0?'<span class="pill f">miss</span>':`<span class="num">${r.retrieval_rank}</span>`;
    const rat=(k,t)=>r[k]?`<details><summary>rationale</summary><div><b>${t}</b>${r[k]}</div></details>`:'';
    return `<tr class="${isDis(r)?'dis':''}"><td class="tid">${r.trace_id.slice(3,13)}</td><td>${rk}</td>
      <td>${pill(r.jev_no_contradiction,r.jev_no_contradiction_prob)}</td><td>${pill(r.llm_no_contradiction)}${rat('llm_no_contradiction_rationale','Text judge · no contradiction')}</td>
      <td>${pill(r.jev_coverage,r.jev_coverage_prob)}</td><td>${pill(r.llm_coverage)}${rat('llm_coverage_rationale','Text judge · coverage')}</td></tr>`}).join('')||`<tr><td colspan="6" style="color:var(--muted)">No traces match this view.</td></tr>`;
}
render();
</script>
"""

FIELDS = (
    "id",
    "trace_id",
    "retrieval_hit",
    "retrieval_rank",
    "jev_no_contradiction",
    "jev_no_contradiction_prob",
    "llm_no_contradiction",
    "llm_no_contradiction_rationale",
    "jev_coverage",
    "jev_coverage_prob",
    "llm_coverage",
    "llm_coverage_rationale",
)


@dataclass(frozen=True)
class ReportConfig:
    input_path: Path
    output_path: Path
    title: str
    eyebrow: str
    band_low: float
    band_high: float

    @classmethod
    def from_args(cls) -> "ReportConfig":
        load_dotenv()
        p = argparse.ArgumentParser(
            description="Build an HTML evaluation report from an eval_results JSONL file."
        )
        p.add_argument(
            "input",
            nargs="?",
            default=os.getenv("RESULTS_PATH", "data/eval_results.jsonl"),
        )
        p.add_argument("-o", "--output")
        p.add_argument(
            "--title", default=os.getenv("REPORT_TITLE", "Jev Judge Evaluation")
        )
        p.add_argument(
            "--eyebrow",
            default=os.getenv(
                "REPORT_EYEBROW",
                f"MLflow · {os.getenv('MLFLOW_EXPERIMENT', 'experiment')} · {os.getenv('OLLAMA_LLM_MODEL', 'LLM')} over Qdrant hybrid retrieval",
            ),
        )
        p.add_argument(
            "--band-low", type=float, default=float(os.getenv("JEV_BAND_LOW", "0.2"))
        )
        p.add_argument(
            "--band-high", type=float, default=float(os.getenv("JEV_BAND_HIGH", "0.8"))
        )
        a = p.parse_args()
        inp = Path(a.input)
        return cls(
            input_path=inp,
            output_path=Path(a.output) if a.output else inp.with_suffix(".html"),
            title=a.title,
            eyebrow=a.eyebrow,
            band_low=a.band_low,
            band_high=a.band_high,
        )


class EvalReport:
    def __init__(self, config: ReportConfig) -> None:
        self.config = config

    def load(self) -> list[dict]:
        rows = [
            json.loads(line)
            for line in self.config.input_path.open(encoding="utf-8")
            if line.strip()
        ]
        return [{k: r.get(k) for k in FIELDS} for r in rows]

    def intro(self, rows: list[dict]) -> str:
        scored = sum(1 for r in rows if r["jev_no_contradiction"] is not None)
        return (
            f"{len(rows)} traces in {self.config.input_path.name}, {scored} with judge output. "
            f"Each answer is scored by two Jev decision judges (no-contradiction, coverage) and two text judges on the same criteria. "
            f"Jev returns a probability; the pass threshold is 0.5 and the {self.config.band_low}-{self.config.band_high} band marks verdicts that would be routed for a second opinion."
        )

    def render(self, rows: list[dict]) -> str:
        return (
            TEMPLATE.replace(
                "__DATA__",
                json.dumps(rows, ensure_ascii=False, separators=(",", ":")).replace(
                    "</", "<\\/"
                ),
            )
            .replace("__TITLE__", self.config.title)
            .replace("__EYEBROW__", self.config.eyebrow)
            .replace("__INTRO__", self.intro(rows))
            .replace("__BAND_LOW__", str(self.config.band_low))
            .replace("__BAND_HIGH__", str(self.config.band_high))
        )

    def run(self) -> Path:
        rows = self.load()
        self.config.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.config.output_path.write_text(self.render(rows), encoding="utf-8")
        print(f"{len(rows)} rows -> {self.config.output_path}")
        return self.config.output_path


if __name__ == "__main__":
    EvalReport(ReportConfig.from_args()).run()
