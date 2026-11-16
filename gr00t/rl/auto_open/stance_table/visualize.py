"""Export height-conditioned full joint support as figures and an HTML viewer."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from .validation import validate_bundle


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--previous',type=Path)
    args=ap.parse_args();out=args.output;out.mkdir(parents=True,exist_ok=True)
    table=Path(__file__).resolve().parent.parent/'stance_distribution.npz'
    manifest=validate_bundle(table)
    with np.load(table) as f:data={k:f[k] for k in f.files}
    old=None
    if args.previous:
        with np.load(args.previous) as f:old=f['rates'].copy()
    rates=data['rates'];eligible=rates>=.95-1e-7
    x,y,yaw=(data[k] for k in ('x','y','yaw'))
    extent=[x[0]-.025,x[-1]+.025,y[0]-.025,y[-1]+.025]
    counts=eligible.sum((2,3,4));summary=[]
    for mode,motion in enumerate(data['motions']):
        fig,axes=plt.subplots(3,3,figsize=(13,11),layout='constrained',sharex=True,sharey=True)
        for hi,(ax,height) in enumerate(zip(axes.flat,data['heights'])):
            support=eligible[hi,mode]
            im=ax.imshow(support.sum(-1).T,origin='lower',extent=extent,vmin=0,vmax=len(yaw),cmap='YlGnBu',aspect='auto')
            ax.set_title(f'h={height:.2f} m | {support.sum()} joint tuples')
            ax.set_xlabel('x: distance toward robot (m)');ax.set_ylabel('y: hinge-normalized lateral (m)')
            ax.axhline(0,color='gray',ls=':',lw=.8)
            if old is not None:
                mask=(old[hi,mode]>=.95-1e-7).any(-1)
                if mask.any() and not mask.all():ax.contour(x,y,mask.T.astype(float),levels=[.5],colors=['darkorange'],linewidths=1)
            inds=np.argwhere(support)
            bounds={name:([float(axis[inds[:,j]].min()),float(axis[inds[:,j]].max())] if len(inds) else None)
                    for j,(name,axis) in enumerate(zip(('x','y','yaw'),(x,y,yaw)))}
            summary.append(dict(motion=str(motion),height=float(height),eligible_tuples=int(support.sum()),
                                xy_union_cells=int(support.any(-1).sum()),bounds=bounds,
                                previous_eligible_tuples=None if old is None else int((old[hi,mode]>=.95-1e-7).sum()),
                                kept=None if old is None else int((support&(old[hi,mode]>=.95-1e-7)).sum())))
        fig.colorbar(im,ax=axes,label='Number of eligible yaw values at each XY (union > 0)',shrink=.75)
        fig.suptitle(f'{str(motion).upper()}: XY union over all yaw | >=24/25 doors (96%)\nOrange outline: previous XY projection (different target/qualification version)',fontsize=14)
        fig.savefig(out/f'{motion}_xy_union.png',dpi=170);plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(15,8),layout='constrained')
    for mode in range(2):
        for col,hi in enumerate([1,4,7]):
            ax=axes[mode,col];support=eligible[hi,mode]
            im=ax.imshow(support.sum(0),origin='lower',extent=[yaw[0]-5,yaw[-1]+5,y[0]-.025,y[-1]+.025],
                         vmin=0,vmax=len(x),aspect='auto',cmap='YlGnBu')
            ax.set_title(f'{data["motions"][mode]} h={data["heights"][hi]:.2f}m')
            ax.set_xlabel('yaw (degrees)');ax.set_ylabel('normalized y (m)')
    fig.colorbar(im,ax=axes,label='Number of eligible x values at this (y,yaw)',shrink=.8)
    fig.savefig(out/'y_yaw_joint.png',dpi=170);plt.close(fig)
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
<p>X 指向机器人，X=0 通过把手中心；Y 和 yaw 按门轴侧镜像归一化，正方向均朝门轴侧。绿色表示至少24/25个样本门通过当前运动学预计算。俯视图中 yaw 并集仅用于投影展示，运行时始终采样完整三元组。</p>
<label>方向 <select id="m"><option>push</option><option>pull</option></select></label>
<label>高度 <select id="h"></select></label><label>yaw <select id="a"><option value="-1">所有 yaw 取并集</option></select></label>
<p id="info"></p><canvas id="c" width="800" height="560"></canvas><p>任意格可悬停查看该 XY 下各 yaw 的通过率。并集有色并不意味着所有 yaw 可用。</p><pre id="detail"></pre>
<script>const d=DATA; const h=document.querySelector('#h'),a=document.querySelector('#a'),m=document.querySelector('#m'),c=document.querySelector('#c'),ctx=c.getContext('2d');
d.heights.forEach((v,i)=>h.add(new Option(v.toFixed(2)+' m',i)));d.yaw.forEach((v,i)=>a.add(new Option(v+'°',i)));h.value=4;
const ox=80,oy=30,w=660,hh=450,dx=w/d.x.length,dy=hh/d.y.length;
function draw(){ctx.clearRect(0,0,c.width,c.height);let total=0,xy=0;const r=d.rates[+h.value][m.selectedIndex];for(let i=0;i<d.x.length;i++)for(let j=0;j<d.y.length;j++){const q=r[i][j].filter(v=>v>=.95-1e-7).length;total+=q;const v=+a.value<0?q:(r[i][j][+a.value]>=.95-1e-7?1:0);if(v)xy++;ctx.fillStyle=v?'hsl(150,55%,'+(80-40*v/(+a.value<0?d.yaw.length:1))+'%)':'#eceff2';ctx.fillRect(ox+i*dx,oy+(d.y.length-1-j)*dy,dx-1,dy-1);}ctx.fillStyle='#222';ctx.font='13px sans-serif';d.x.forEach((v,i)=>ctx.fillText(v.toFixed(2),ox+i*dx,oy+hh+22));d.y.forEach((v,j)=>ctx.fillText(v.toFixed(2),ox-45,oy+(d.y.length-j-.5)*dy));ctx.fillText('X (m), toward robot',320,530);ctx.fillText('Y (m)',15,18);document.querySelector('#info').textContent='本高度共 '+total+' 个合格完整三元组；当前投影 '+xy+' 个 XY 格。';}
[h,a,m].forEach(e=>e.onchange=draw);c.onmousemove=e=>{const rect=c.getBoundingClientRect(),i=Math.floor(((e.clientX-rect.left)*c.width/rect.width-ox)/dx),j=d.y.length-1-Math.floor(((e.clientY-rect.top)*c.height/rect.height-oy)/dy);if(i<0||j<0||i>=d.x.length||j>=d.y.length)return;document.querySelector('#detail').textContent='x='+d.x[i]+' m, y='+d.y[j]+' m\\n'+d.yaw.map((v,k)=>v+'°: '+(100*d.rates[+h.value][m.selectedIndex][i][j][k]).toFixed(0)+'%').join(' | ');};draw();</script>'''
    (out/'joint_distribution.html').write_text(html.replace('const d=DATA;',f'const d={packed};'))


if __name__=='__main__':main()
