"""Export height-conditioned full joint support as figures and an HTML viewer."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .plot_joint_support import draw_joint_support
from .validation import validate_bundle


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--previous',type=Path)
    ap.add_argument('--table',type=Path,help='Plot an isolated, validated candidate bundle')
    args=ap.parse_args();out=args.output;out.mkdir(parents=True,exist_ok=True)
    table=args.table or Path(__file__).resolve().parent.parent/'stance_distribution.npz'
    manifest=validate_bundle(table)
    with np.load(table) as f:data={k:f[k] for k in f.files}
    old=None
    if args.previous:
        with np.load(args.previous) as f:old=f['rates'].copy()
    rates=data['rates'];eligible=rates>=.95-1e-7
    x,y,yaw=(data[k] for k in ('x','y','yaw'))
    counts=eligible.sum((2,3,4));summary=[]
    for mode,motion in enumerate(data['motions']):
        fig,axes=plt.subplots(3,3,figsize=(13,11),layout='constrained',sharex=True,sharey=True)
        for hi,(ax,height) in enumerate(zip(axes.flat,data['heights'])):
            support=eligible[hi,mode]
            indices=np.argwhere(support)
            points=np.column_stack([axis[indices[:,j]] for j,axis in enumerate((x,y,yaw))])
            draw_joint_support(ax,points,stage='approach')
            ax.set_title(f'h={height:.2f} m | {support.sum()} joint tuples')
            ax.set_xlim(x[0]-.05,x[-1]+.05);ax.set_ylim(y[0]-.05,y[-1]+.05)
            inds=np.argwhere(support)
            bounds={name:([float(axis[inds[:,j]].min()),float(axis[inds[:,j]].max())] if len(inds) else None)
                    for j,(name,axis) in enumerate(zip(('x','y','yaw'),(x,y,yaw)))}
            summary.append(dict(motion=str(motion),height=float(height),eligible_tuples=int(support.sum()),
                                xy_union_cells=int(support.any(-1).sum()),bounds=bounds,
                                previous_eligible_tuples=None if old is None else int((old[hi,mode]>=.95-1e-7).sum()),
                                kept=None if old is None else int((support&(old[hi,mode]>=.95-1e-7)).sum())))
        fig.suptitle(f'{str(motion).upper()}: feasible XY with all feasible robot headings\n>=24/25 references; arrows indicate orientation, not travel distance',fontsize=14)
        fig.savefig(out/f'{motion}_xy_yaw_arrows.png',dpi=170)
        # Preserve existing report links while replacing the projection plot.
        fig.savefig(out/f'{motion}_xy_union.png',dpi=170);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4),layout='constrained')
    for mode,ax in enumerate(axes):
        ax.plot(data['heights'],counts[:,mode],'o-',label='current')
        if old is not None:ax.plot(data['heights'],(old[:,mode]>=.95-1e-7).sum((1,2,3)),'s--',label='previous')
        ax.set_title(str(data['motions'][mode]));ax.set_xlabel('handle height (m)');ax.set_ylabel('eligible joint tuples');ax.grid(alpha=.3);ax.legend()
    fig.savefig(out/'support_counts.png',dpi=170);plt.close(fig)
    (out/'summary.json').write_text(json.dumps(dict(fingerprint=manifest['fingerprint'],rows=summary),indent=2)+'\n')
    # A self-contained viewer exposes holes and correlations without a rectangle
    # or reconstruction from independent X/Y/yaw marginal ranges.
    packed=json.dumps({k:data[k].tolist() for k in ('heights','motions','x','y','yaw','rates')})
    html='''<!doctype html><meta charset="utf-8"><title>站位表联合分布</title>
<style>body{font:16px sans-serif;max-width:1100px;margin:25px auto;background:#f4f6f8}canvas{background:white;border:1px solid #ccc}label{margin:12px}p{line-height:1.6}</style>
<h2>站位表：完整 x / y / yaw 联合分布</h2>
<p>X 指向机器人，X=0 通过把手中心；Y 和 yaw 按门轴侧镜像归一化，正方向均朝门轴侧。箭头表示至少24/25个参考样本通过当前运动学预计算。只显示可行XY；每根箭头表示该位置的一种可行机身朝向，同一位置保留全部可行yaw。箭头长度仅用于显示，运行时始终采样完整三元组。</p>
<label>方向 <select id="m"><option>push</option><option>pull</option></select></label>
<label>高度 <select id="h"></select></label><label>yaw <select id="a"><option value="-1">全部可行朝向</option></select></label>
<p id="info"></p><canvas id="c" width="800" height="560"></canvas><p>悬停可查看该XY下可行yaw及通过率。yaw=0时机器狗朝−X，正yaw朝归一化+Y偏转。</p><pre id="detail"></pre>
<script>const d=DATA; const h=document.querySelector('#h'),a=document.querySelector('#a'),m=document.querySelector('#m'),c=document.querySelector('#c'),ctx=c.getContext('2d');
d.heights.forEach((v,i)=>h.add(new Option(v.toFixed(2)+' m',i)));d.yaw.forEach((v,i)=>a.add(new Option(v+'°',i)));h.value=4;
const ox=80,oy=30,w=660,hh=450;
function draw(){ctx.clearRect(0,0,c.width,c.height);let total=0,xy=0;const r=d.rates[+h.value][m.selectedIndex];
const scale=Math.min(w/(d.x.at(-1)-d.x[0]+.1),hh/(d.y.at(-1)-d.y[0]+.1));
const px=x=>ox+(x-d.x[0]+.05)*scale,py=y=>oy+hh-(y-d.y[0]+.05)*scale;
for(let i=0;i<d.x.length;i++)for(let j=0;j<d.y.length;j++){
const choices=d.yaw.map((v,k)=>k).filter(k=>r[i][j][k]>=.95-1e-7);total+=choices.length;
const shown=choices.filter(k=>+a.value<0||k===+a.value);if(!shown.length)continue;xy++;
const x=px(d.x[i]),y=py(d.y[j]);ctx.fillStyle='#263747';ctx.beginPath();ctx.arc(x,y,2,0,Math.PI*2);ctx.fill();
shown.forEach(k=>{const angle=Math.PI-d.yaw[k]*Math.PI/180,length=.034*scale,ex=x+length*Math.cos(angle),ey=y-length*Math.sin(angle),head=4;
ctx.strokeStyle='#176eaa';ctx.lineWidth=1.2;ctx.beginPath();ctx.moveTo(x,y);ctx.lineTo(ex,ey);ctx.moveTo(ex-head*Math.cos(angle-.45),ey+head*Math.sin(angle-.45));ctx.lineTo(ex,ey);ctx.lineTo(ex-head*Math.cos(angle+.45),ey+head*Math.sin(angle+.45));ctx.stroke();});}
ctx.fillStyle='#222';ctx.font='13px sans-serif';d.x.forEach(v=>ctx.fillText(v.toFixed(2),px(v)-12,oy+hh+22));d.y.forEach(v=>ctx.fillText(v.toFixed(2),ox-45,py(v)+4));ctx.fillText('X (m), toward robot',320,530);ctx.fillText('Y (m)',15,18);
document.querySelector('#info').textContent='本高度共 '+total+' 个合格完整三元组；当前显示 '+xy+' 个可行XY，箭头为可行朝向。';
c.onmousemove=e=>{const rect=c.getBoundingClientRect(),x=((e.clientX-rect.left)*c.width/rect.width-ox)/scale+d.x[0]-.05,y=(oy+hh-(e.clientY-rect.top)*c.height/rect.height)/scale+d.y[0]-.05;
const i=d.x.reduce((best,v,k)=>Math.abs(v-x)<Math.abs(d.x[best]-x)?k:best,0),j=d.y.reduce((best,v,k)=>Math.abs(v-y)<Math.abs(d.y[best]-y)?k:best,0);
const choices=d.yaw.map((v,k)=>({yaw:v,rate:r[i][j][k]})).filter(v=>v.rate>=.95-1e-7);
document.querySelector('#detail').textContent='x='+d.x[i]+' m, y='+d.y[j]+' m\\n'+(choices.length?choices.map(v=>v.yaw+'°: '+(100*v.rate).toFixed(0)+'%').join(' | '):'没有合格yaw');};}
[h,a,m].forEach(e=>e.onchange=draw);draw();</script>'''
    (out/'joint_distribution.html').write_text(html.replace('const d=DATA;',f'const d={packed};'))


if __name__=='__main__':main()
