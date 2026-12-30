// Compact time plots as on Enzyme-JAX's benchmarks page. Keep the portable
// dashboard self-contained and render all user-supplied labels as text.
const published = sortedRuns.filter(run=>run.vtc_commit && run.profile==="quick");
function element(parent,tag,cls,title) {
  const e=document.createElement(tag);
  e.className=cls;
  if (title!==undefined) e.textContent=title;
  parent.appendChild(e);
  return e;
}

function timePlot(parent,title,series) {
  const card=element(parent,"div","chart-container");
  element(card,"h4","chart-title",title);
  const box=element(card,"div","chartCard"), keys=element(box,"div","keys");
  const ns="http://www.w3.org/2000/svg";
  const svg=document.createElementNS(ns,"svg");
  svg.setAttribute("aria-label",title+" · time by VTC commit");
  box.appendChild(svg);
  const lines=[
    {name:"handwritten",field:"ref_us",color:"#00add8",show:true},
    {name:"vtc",field:"vtc_us",color:"#a270ba",show:true}
  ];
  for (const l of lines) {
    const key=element(keys,"button","key",l.name);
    key.style.setProperty("--series",l.color);
    key.setAttribute("aria-pressed","true");
    key.onclick=()=>{
      l.show=!l.show;
      key.setAttribute("aria-pressed",String(l.show));
      drawTime();
    };
  }
  function add(tag,attrs,content,parent=svg) {
    const node=document.createElementNS(ns,tag);
    for (const [key,value] of Object.entries(attrs)) node.setAttribute(key,value);
    if (content!==undefined) node.textContent=content;
    parent.appendChild(node);
    return node;
  }
  const tip=$("chart-tip");
  function drawTime() {
    const {width:w,height:h}=svg.getBoundingClientRect();
    if (w<120 || h<100) return;
    svg.replaceChildren();
    const grid=(x1,y1,x2,y2)=>add("line",{x1,y1,x2,y2,stroke:"#0002"});
    const label=(x,y,value,anchor="middle",angle=0)=>add("text",
      {x,y,"text-anchor":anchor,transform:"rotate("+angle+","+x+","+y+")"},value);
    const visible=lines.filter(l=>l.show);
    const values=series.flatMap(({r})=>(visible.length?visible:lines).map(l=>r[l.field]*1e-6));
    const lo=Math.min(...values), hi=Math.max(...values);
    const padding=Math.max((hi-lo)*.05,hi*.015);
    const rough=(hi-lo+2*padding)/4, unit=10**Math.floor(Math.log10(rough));
    const step=[1,2,2.5,5,10].map(v=>v*unit).find(v=>v>=rough);
    const low=Math.floor(Math.max(0,lo-padding)/step)*step;
    const high=Math.ceil((hi+padding)/step)*step;
    const start=76, end=w-12, top=13, bottom=h-(series.length>3?69:47);
    const x=i=>series.length===1?(start+end)/2:start+(end-start)*i/(series.length-1);
    const y=t=>bottom-(bottom-top)*(t-low)/(high-low);
    label(13,(top+bottom)/2,"Time (s)","middle",-90);
    label((start+end)/2,h-5,"commit");
    for (let i=0;i<=Math.round((high-low)/step);i++) {
      const tick=low+i*step;
      grid(start,y(tick),end,y(tick));
      label(start-7,y(tick)+4,tick===0?"0":tick.toExponential(2),"end");
    }
    const stride=Math.max(1,Math.ceil(series.length*24/(end-start)));
    series.forEach(({run},i)=>{
      const xx=x(i);
      grid(xx,top,xx,bottom);
      if ((series.length-1-i)%stride) return;
      const rotated=series.length>3;
      label(xx,bottom+(rotated?12:17),short(run),rotated?"end":
        series.length===1?"middle":i===series.length-1?"end":i===0?"start":"middle",rotated?-48:0);
    });
    for (const l of visible) {
      const points=series.map(({r},i)=>[x(i),y(r[l.field]*1e-6)]);
      add("polyline",{points:points.map(p=>p.join(",")).join(" "),stroke:l.color,fill:"none","stroke-width":3});
      series.forEach(({run,r},i)=>{
        const [cx,cy]=points[i];
        const info=[short(run)+" · "+(run.subject||ver(run)),run.committed || run.date,
          "handwritten  "+micros(r.ref_us)+" µs","vtc  "+micros(r.vtc_us)+" µs",
          "speedup  "+fmt(ratio(r)),"vtc-bench "+run.commit.slice(0,7)+" · "+r.config].join("\n");
        const a=add("a",{href:commitLink(run).href,target:"_blank",rel:"noopener noreferrer",
          "aria-label":l.name+" · "+title+" · "+info,style:"color:"+l.color});
        add("circle",{cx,cy,r:3,stroke:l.color,fill:l.color,"fill-opacity":.25},undefined,a);
        add("rect",{x:cx-5,y:cy-5,width:10,height:10,fill:"transparent"},undefined,a);
        function reveal() {
          tip.textContent=info;
          tip.hidden=false;
          const p=a.getBoundingClientRect();
          tip.style.left=Math.max(4,Math.min(innerWidth-tip.offsetWidth-6,p.right+5))+"px";
          tip.style.top=Math.max(4,Math.min(innerHeight-tip.offsetHeight-6,p.top-12))+"px";
        }
        a.onpointerenter=a.onfocus=reveal;
        a.onpointerleave=a.onblur=()=>{tip.hidden=true;};
      });
    }
  }
  new ResizeObserver(drawTime).observe(svg);
}

function sources(section,run,suite) {
  const repo={
    liger:["liger","Liger-Kernel"],
    jvp:["reward-hacking-propensity","reward-hacking-propensity"],
    nemo:["nemo","Speech"],
    fla:["fla","flash-linear-attention"]
  }[suite];
  if (!repo) return;
  const [module,name]=repo;
  const source="https://github.com/vimarsh6739/"+name;
  const row=element(section,"div","source-pair");
  element(row,"a","",name).href=source;
  for (const [suffix,label] of [["ref","handwritten"],["vtc","VTC"]]) {
    const pin=run.pins[module+"-"+suffix];
    if (!/^[0-9a-f]{40}$/.test(pin)) continue;
    row.append(" · ");
    element(row,"a","",label+" "+pin.slice(0,7)).href=source+"/tree/"+pin;
  }
}

function renderGroups() {
  const current=published.at(-1);
  if (!current) return;
  $("last-update").textContent=current.measured?new Date(current.measured).toString():current.date;
  const suites=unique(current.rows.map(r=>r.suite));
  for (const suite of suites) {
    const section=element($("benchmarks"),"section","benchmark-section");
    section.id="benchmark-"+suite;
    element($("groups"),"a","toc-item",names[suite]).href="#"+section.id;
    element(section,"h3","benchmark-header",suite==="fla"?"Flash Linear Attention (FLA)":names[suite]);
    sources(section,current,suite);
    const group=element(section,"div","device-section");
    element(group,"div","device-header",current.pool||current.gpu);
    const charts=element(group,"div","device-charts");
    const rows=current.rows.filter(r=>r.suite===suite);
    const order=unique(rows.map(r=>r.scope)).sort((a,b)=>Number(b==="kernel")-Number(a==="kernel"));
    for (const scope of order) {
      for (const r of rows.filter(r=>r.scope===scope).sort((a,b)=>a.op.localeCompare(b.op))) {
        const points=cases.get(caseId(current,r)).slice(-20);
        const title=opLabel(r)+" / "+scopeLabel(scope);
        timePlot(charts,title,points);
      }
    }
  }
  element($("groups"),"a","toc-item","Speedups").href="#speedups";
  $("dl-button").onclick=()=>{
    const link=document.createElement("a");
    link.href=URL.createObjectURL(new Blob([JSON.stringify(published,null,2)],{type:"application/json"}));
    link.download="benchmark_data.json";
    link.click();
    setTimeout(()=>URL.revokeObjectURL(link.href),1000);
  };
  addEventListener("scroll",()=>{$("chart-tip").hidden=true;},{passive:true});
}
renderGroups();
