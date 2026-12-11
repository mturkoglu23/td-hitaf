import fs from "node:fs";
import path from "node:path";
import { createRequire } from "node:module";
import { fileURLToPath } from "node:url";

const require = createRequire(import.meta.url);
const sharp = require(path.join(process.env.CODEX_NODE_MODULES, "sharp"));
const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const out = path.join(root, "output", "manuscript", "figures");
fs.mkdirSync(out, { recursive: true });

const C = { navy: "#17324D", teal: "#148A8A", blue: "#4C78A8", orange: "#E58B37", coral: "#D95D5D", gray: "#6B7785", pale: "#EAF2F8", grid: "#D9E1E8" };
const esc = (s) => String(s).replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;");
const text = (x,y,s,size=24,anchor="middle",weight=400,color=C.navy) => `<text x="${x}" y="${y}" font-family="Arial, sans-serif" font-size="${size}" text-anchor="${anchor}" font-weight="${weight}" fill="${color}">${esc(s)}</text>`;
const line = (x1,y1,x2,y2,color=C.grid,width=2,dash="") => `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="${color}" stroke-width="${width}" ${dash ? `stroke-dasharray="${dash}"` : ""}/>`;

function parseCsv(file) {
  const rows = fs.readFileSync(file, "utf8").trim().split(/\r?\n/).map(r => r.split(","));
  const header = rows[0];
  return rows.slice(1).map(row => Object.fromEntries(header.map((h,i)=>[h,row[i]])));
}

async function writePng(name, svg, width, height) {
  await sharp(Buffer.from(svg)).png().resize(width, height).toFile(path.join(out, name));
}

// Complete branch matrix.
const summary = parseCsv(path.join(root,"results","ca_hitaf_factorial","summary.csv"));
const byModel = Object.fromEntries(summary.map(r=>[r.model,r]));
const comp = [
  ["Global + task", "+ descriptor", "ca_hitaf_full", C.gray],
  ["Global + task", "", "no_descriptor", C.orange],
  ["Global +", "descriptor", "no_task", C.coral],
  ["Task + descriptor", "TD-HiTAF", "no_global", C.teal],
  ["Task only", "", "task_only", "#6C8EAD"],
  ["Descriptor only", "", "descriptor_only", C.blue],
];
{
  const W=1600,H=780,left=120,right=45,top=120,bottom=160,min=.94,max=.985;
  const pw=W-left-right, ph=H-top-bottom, gap=34, bw=(pw-gap*(comp.length-1))/comp.length;
  let s=`<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}"><rect width="100%" height="100%" fill="white"/>`;
  s+=text(W/2,55,"Complete branch-component analysis on DARWIN",38,"middle",700);
  for(let v=.94;v<=.981;v+=.01){const y=top+(max-v)/(max-min)*ph;s+=line(left,y,W-right,y);s+=text(left-18,y+8,v.toFixed(2),21,"end",400,C.gray)}
  s+=text(35,top+ph/2,"ROC-AUC",25,"middle",600,C.navy).replace("<text ",`<text transform="rotate(-90 35 ${top+ph/2})" `);
  comp.forEach((d,i)=>{const v=Number(byModel[d[2]].roc_auc_mean),x=left+i*(bw+gap),y=top+(max-v)/(max-min)*ph,h=top+ph-y;s+=`<rect x="${x}" y="${y}" width="${bw}" height="${h}" rx="6" fill="${d[3]}"/>`;s+=text(x+bw/2,y-14,v.toFixed(3),22,"middle",700);s+=text(x+bw/2,top+ph+42,d[0],21,"middle",600);if(d[1])s+=text(x+bw/2,top+ph+70,d[1],19,"middle",400,C.gray)});
  s+="</svg>"; await writePng("fig4_ablation.png",s,W,H);
}

// Essential controls: random distribution and structured comparators.
const perf = parseCsv(path.join(root,"results","essential_controls","participant_level_performance.csv"));
const random = perf.filter(r=>r.model.startsWith("random_partition_"));
const pmap = Object.fromEntries(perf.map(r=>[r.model,r]));
function distributionPanel(x0,w,metric,min,max,title,label,semantic){
  const top=145,bottom=610,ph=bottom-top,cx=x0+w/2; let s=text(x0+10,100,title,25,"start",700);
  for(let k=0;k<5;k++){const v=min+(max-min)*k/4,y=bottom-(v-min)/(max-min)*ph;s+=line(x0+65,y,x0+w-25,y);s+=text(x0+55,y+7,v.toFixed(metric==="roc_auc"?2:2),18,"end",400,C.gray)}
  const vals=random.map(r=>Number(r[metric])).sort((a,b)=>a-b); const med=(vals[9]+vals[10])/2;
  vals.forEach((v,i)=>{const jitter=((i*37)%17-8)*3.1,y=bottom-(v-min)/(max-min)*ph;s+=`<circle cx="${cx+jitter}" cy="${y}" r="9" fill="${C.blue}" fill-opacity=".78" stroke="white" stroke-width="2"/>`});
  const my=bottom-(med-min)/(max-min)*ph;s+=line(cx-70,my,cx+70,my,C.navy,5);
  const sy=bottom-(semantic-min)/(max-min)*ph;s+=line(x0+65,sy,x0+w-25,sy,C.teal,5);s+=text(x0+w-30,sy-10,"Semantic TD-HiTAF",18,"end",700,C.teal);s+=text(cx,670,label,20,"middle",600);return s;
}
{
  const W=1900,H=760; let s=`<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}"><rect width="100%" height="100%" fill="white"/>`;
  s+=text(W/2,45,"Essential controls support the structured two-branch representation",36,"middle",700);
  s+=distributionPanel(20,520,"roc_auc",.94,.986,"A  Random grouping control","Participant-level ROC-AUC",Number(pmap.no_global.roc_auc));
  s+=distributionPanel(550,520,"accuracy",.85,.93,"B  Accuracy control","Participant-level accuracy",Number(pmap.no_global.accuracy));
  const models=[["Generic","stack","generic_tuned_stack",C.gray],["Task","only","task_only","#6C8EAD"],["Descriptor","only","descriptor_only",C.blue],["TD-HiTAF","","no_global",C.teal],["Full","fusion","ca_hitaf_full",C.orange]];
  const x0=1100,w=770,top=145,bottom=610,min=.93,max=.987,ph=bottom-top,gap=24,bw=(w-100-gap*4)/5;
  s+=text(x0+10,100,"C  Structured and generic comparators",25,"start",700);
  for(let k=0;k<5;k++){const v=min+(max-min)*k/4,y=bottom-(v-min)/(max-min)*ph;s+=line(x0+65,y,x0+w-15,y);s+=text(x0+55,y+7,v.toFixed(2),18,"end",400,C.gray)}
  models.forEach((d,i)=>{const v=Number(pmap[d[2]].roc_auc),x=x0+75+i*(bw+gap),y=bottom-(v-min)/(max-min)*ph;s+=`<rect x="${x}" y="${y}" width="${bw}" height="${bottom-y}" rx="5" fill="${d[3]}"/>`;s+=text(x+bw/2,y-10,v.toFixed(3),18,"middle",700);s+=text(x+bw/2,650,d[0],18,"middle",600);if(d[1])s+=text(x+bw/2,674,d[1],17,"middle",400,C.gray)});
  s+=text(x0+w/2,720,"Participant-level ROC-AUC",20,"middle",600); s+="</svg>"; await writePng("fig5_essential_controls.png",s,W,H);
}

console.log(`Created updated control figures in ${out}`);
