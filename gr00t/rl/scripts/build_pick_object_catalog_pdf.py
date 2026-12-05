"""Build the searchable Chinese object ledger from textured views and reviewed pose renders.

Host dependencies: Pillow, reportlab, a Chinese TrueType font. All review classes
are shown, with a manifest recording exact object pages and pose IDs for validation.
"""
import argparse
import csv
import hashlib
import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path
from PIL import Image
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A3
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

ROOT = Path(__file__).resolve().parents[3]
INK = HexColor('#20323e'); MUTED = HexColor('#5d6e79'); BORDER = HexColor('#dbe3e8')
GREEN = HexColor('#197c68'); RED = HexColor('#af623b')


def build(manifest_path, output, font, sampling_path=None, report_date=None):
    today=(datetime.strptime(report_date,'%Y-%m-%d').date().isoformat() if report_date
           else datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d"))
    manifest_path=Path(manifest_path); manifest=json.loads(manifest_path.read_text())
    image_root=manifest_path.parent
    sampling_path=Path(sampling_path or ROOT/'gr00t/rl/config/pick/settled_pose_v1/sampling.json')
    sampling=json.loads(sampling_path.read_text())
    objects=sorted(manifest['objects'],key=lambda a:(not a['admitted'],a['name']))
    if len({o['name'] for o in objects})!=len(objects):raise ValueError('Duplicate source asset')
    for obj in objects:
        review=sampling['assets'][obj['name']]
        if review['catalog_id']!=obj['catalog_id']:raise ValueError('Stale sampling policy for rendered object')
        obj['sampling_groups']=review['groups']
        obj['sampling_id']=review['sampling_id']
        membership={cid:g for g in review['groups'] for cid in g['class_ids']}
        if len(membership)!=obj['class_count']:raise ValueError('Incomplete sampling partition')
        for pose in obj['poses']:
            group=membership[pose['class_id']]
            pose['sampling_group_id']=group['group_id'];pose['sampling_label']=group['label']
            pose['sampling_probability']=group['probability']/len(group['class_ids'])
            pose['group_member_count']=len(group['class_ids'])
        order={g['group_id']:i for i,g in enumerate(review['groups'])}
        obj['poses'].sort(key=lambda p:(order[p['sampling_group_id']],p['class_id']))
        if len(obj['poses'])!=obj['class_count']:raise ValueError('Missing pose image')
        if len({p['class_id'] for p in obj['poses']})!=obj['class_count']:raise ValueError('Duplicate class')
        for item in obj['views']+obj['poses']:
            with Image.open(image_root/item['image']) as im:im.verify()
    pdfmetrics.registerFont(TTFont('CJK',str(font)))
    pdfmetrics.registerFont(TTFont('Latin','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'))
    output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
    temporary=output.with_suffix('.building.pdf')
    W,H=A3;c=canvas.Canvas(str(temporary),pagesize=A3,pageCompression=1)
    c.setTitle('抓取物体台账与全部落稳姿态');c.setAuthor('GR00T-VisualSim2Real')
    def runs(value):
        result=[]
        for char in str(value):
            face='CJK' if ord(char)>0x2e80 else 'Latin'
            if result and result[-1][0]==face:result[-1]=(face,result[-1][1]+char)
            else:result.append((face,char))
        return result
    def width(value,size):return sum(pdfmetrics.stringWidth(t,f,size) for f,t in runs(value))
    def text(x,y,value,size=10,color=INK):
        c.setFillColor(color)
        for face,part in runs(value):
            c.setFont(face,size);c.drawString(x,H-y-size,part)
            x+=pdfmetrics.stringWidth(part,face,size)
    def fit(x,y,value,maxwidth,size=10,color=INK):
        while width(value,size)>maxwidth and size>5:size-=.25
        text(x,y,value,size,color)
    def rule(y):c.setStrokeColor(BORDER);c.line(36,H-y,W-36,H-y)
    def footer():
        rule(H-42);text(36,H-34,'物体台账 · 实测落稳姿态目录 · '+today,8,MUTED)
        text(W-100,H-34,'第 %d 页'%c.getPageNumber(),8,MUTED);c.showPage()
    def heading(title,subtitle):
        text(36,28,title,22);text(36,66,subtitle,10,MUTED);rule(91)
    def bar(x,y,iw,ih,frame):
        length=max(v for v in [.001,.002,.005,.01,.02,.05,.1,.2] if v<=frame*.24)
        points=length/frame*ih
        c.setStrokeColor(INK);c.setLineWidth(.9)
        c.line(x+8,H-y-ih+12,x+8+points,H-y-ih+12)
        c.line(x+8,H-y-ih+9,x+8,H-y-ih+15)
        c.line(x+8+points,H-y-ih+9,x+8+points,H-y-ih+15)
        text(x+8,y+ih-29,'%g mm'%(length*1000),6)
    def picture(item,x,y,iw,frame):
        ih=iw*.8
        c.drawImage(ImageReader(str(image_root/item['image'])),x,H-y-ih,width=iw,height=ih)
        bar(x,y,iw,ih,frame)
        return ih
    n=len(objects);eligible=sum(o['admitted'] for o in objects);poses=sum(o['class_count'] for o in objects)
    counts=[sum(o['admitted']==flag for o in objects) for flag in (True,False)]
    index_pages=sum(math.ceil(count/44) for count in counts if count)
    first_object_page=2+index_pages
    for i,obj in enumerate(objects):obj['pdf_page']=first_object_page+i;obj['number']=i+1
    heading('抓取物体台账与落稳姿态','当前资产、准入状态、物体四视图，以及每一类审核落稳姿态')
    for i,(label,value,color) in enumerate([('已审核物体',n,INK),('准入物体',eligible,GREEN),('未准入物体',n-eligible,RED)]):
        x=36+i*258;c.setFillColor(HexColor('#f0f4f6'));c.roundRect(x,H-204,246,92,8,fill=1,stroke=0)
        text(x+16,125,label,13,MUTED);text(x+16,150,str(value),30,color)
    text(36,235,'全部 %d 个细分姿态均展示，按主要落姿组均分采样概率。'%poses,17)
    text(36,280,'准入规则',15)
    for i,line in enumerate(['原始三维尺寸至少两个位于 1.2–9 cm 闭区间。','已审核细分落稳姿态至少 4 个；采样组数不参与准入。','筛选基准的完整抓取、持有与转移成功率至少 85%。']):text(48,311+i*30,line,12)
    text(36,425,'怎样看这本台账',15)
    notes=['先列准入物体，再列未准入物体；目录可以点击跳转，每个物体单独一页。',
           '先等概率抽主要落姿组，再在组内等概率抽细分姿态；分组只改变权重，不改变准入。',
           '每幅图标注组名及最终抽中概率；灰色平面表示支撑面，姿态来自审核实测旋转。',
           '右下角红 X、绿 Y、蓝 Z 表示原始模型方向，用于区分球形等外观相近姿态。',
           '同一物体的姿态缩略图采用相同展示窗；不同物体按展示窗缩放，图中附毫米比例尺。',
           '球类只有一个采样组；记号笔立放/平放各50%；圆罐正立/倒立/侧躺各1/3。',
           '抓取分数来自物体筛选基准，分母是合格实际抓取尝试；具体姿态覆盖以各物体审核计划为准。']
    for i,line in enumerate(notes):text(36,460+i*29,line,11,MUTED)
    text(36,710,'审核目录与运行时',15)
    text(36,745,'运行时读取已审核分组，每组总概率相同；同组细分朝向较多不会增加该组概率。',11)
    text(36,774,'具体尺寸、成功分子／分母、准入结果、细分姿态数与采样组数均标在物体页。',11)
    text(36,804,'形状规则初分组并逐物体核对；概率为候选抽样权重，表中百分比四舍五入。',11)
    text(36,838,'数据来源',13)
    text(36,868,'gr00t/rl/config/pick/settled_pose_v1/registry.json',10,MUTED)
    text(36,894,'gr00t/rl/config/pick/object_benchmark_v1/admission.csv',10,MUTED)
    text(36,920,'gr00t/rl/config/pick/settled_pose_v1/sampling.json',10,MUTED)
    text(36,960,'姿态目录指纹：'+manifest['review_sha256'][:32],9,MUTED)
    if any(o.get('mass_status') == 'placeholder_not_measured' for o in objects):
        text(36,990,'本轮照片重建物体使用50g占位质量；落稳和抓取结果针对该仿真质量，不代表实物称重。',10,MUTED)
    footer()
    for admitted in (True,False):
        group=[o for o in objects if o['admitted']==admitted]
        for offset in range(0,len(group),44):
            heading(('准入物体' if admitted else '未准入物体')+' · 目录',
                    '共 %d 个 · 本页 %d–%d · 点击条目跳转到物体页'%(len(group),offset+1,min(offset+44,len(group))))
            text(36,105,'编号 / 物体 / 资产ID',10);text(535,105,'姿态/组',10);text(620,105,'完整成功',10);text(742,105,'页码',10)
            for row,obj in enumerate(group[offset:offset+44]):
                y=132+row*22.5;number=obj['number'];key='object_%03d'%number
                fit(36,y,'%03d %s'%(number,obj['object_zh']),175,10)
                fit(215,y,obj['name'],305,8,MUTED)
                text(552,y,'%d/%d'%(obj['class_count'],len(obj['sampling_groups'])),10)
                text(620,y,'%d/%d'%(obj['successes'],obj['attempts']),9)
                text(750,y,str(obj['pdf_page']),10,GREEN if admitted else RED)
                c.linkRect('',key,(36,H-y-20,W-36,H-y+2),relative=0,thickness=0)
            footer()
    assert c.getPageNumber()==first_object_page
    summaries=[]
    view_labels=['正视（−Y）','右视（+X）','俯视（+Z）','三维等轴视图']
    for obj in objects:
        assert obj['pdf_page']==c.getPageNumber()
        key='object_%03d'%obj['number'];c.bookmarkPage(key)
        title='%03d %s · %d个姿态 / %d个采样组'%(obj['number'],obj['object_zh'],obj['class_count'],len(obj['sampling_groups']))
        c.addOutlineEntry(title,key,level=0,closed=False)
        fit(36,24,title,W-215,21);fit(36,57,obj['name'],W-250,10,MUTED)
        text(W-158,30,'准入' if obj['admitted'] else '未准入',18,GREEN if obj['admitted'] else RED)
        dims=' × '.join('%.1f'%(v*1000) for v in obj['size_m'])
        rate='%d/%d = %.1f%%'%(obj['successes'],obj['attempts'],100*obj['successes']/obj['attempts']) if obj['attempts'] else '无合格尝试'
        basis={'explicit':'按支撑方式核对分组，左右对称姿态合并','continuous':'连续滚转外形：同组覆盖不同朝向','axial_unsigned':'沿长轴区分端部支撑与侧面支撑','axial_signed':'沿主轴区分两端支撑与侧面支撑','flat_signed':'区分正反平放与侧立，绕边朝向合并','support_faces':'非旋转对称外形：按不同主要支撑面分组'}
        text(36,73,'采样依据：'+basis[sampling['assets'][obj['name']]['template']],8,MUTED)
        text(36,86,'原始 X×Y×Z：'+dims+' mm     质量：%.1f g'%(obj['mass_kg']*1000)+('（占位，未称重）' if obj.get('mass_status')=='placeholder_not_measured' else ''),10)
        text(36,106,'完整抓取、持有与转移：'+rate,10)
        reasons=[]
        if obj['class_count']<4:reasons.append('细分落稳姿态少于4个')
        if obj.get('reason')=='object_benchmark_missing':reasons.append('抓取准入评测尚未完成')
        elif not obj['attempts']:reasons.append('没有合格实际抓取尝试')
        elif obj['successes']*100<obj['attempts']*85:reasons.append('完整成功率低于85%')
        if not obj['admitted']:text(420,106,'未准入原因：'+'；'.join(reasons),10,RED)
        if obj['name'].startswith('photo_'):
            note='尺寸为入库原始模型包围盒；名称中的尺寸为实拍目录标注。'
            if obj['name']=='photo_product_bottle':note+='透明瓶采用USD预览透明度，未显示真实折射。'
            text(36,120,note,7,MUTED)
        rule(129)
        text(36,140,'物体四视图',11);text(490,141,'展示窗高 %.1f mm，同组视角等比例'%(obj['frame_height_m']*1000),9,MUTED)
        for i,(view,label) in enumerate(zip(obj['views'],view_labels)):
            x=36+i*(W-72)/4;picture(view,x+2,163,(W-72)/4-8,obj['frame_height_m']);text(x+10,315,label,9,MUTED)
        rule(340)
        text(36,352,'全部 %d 个细分姿态 · %d 个等概率采样组'%(obj['class_count'],len(obj['sampling_groups'])),14)
        fit(36,378,'； '.join(g['label']+' %.2f%%'%(100*g['probability'])+'（%d个）'%len(g['class_ids']) for g in obj['sampling_groups']),W-72,9,MUTED)
        count=obj['class_count'];cols=2 if count<3 else 3 if count<=6 else 4 if count<=12 else 5 if count<=24 else 6
        while math.ceil(count/cols)*(((W-72)/cols-10)*.8+27)>H-50-405:
            cols+=1
        cell_w=(W-72)/cols;iw=cell_w-10;ih=iw*.8;cell_h=ih+27
        for i,pose in enumerate(obj['poses']):
            x=36+(i%cols)*cell_w;y=405+(i//cols)*cell_h
            if y+ih+18>H-50:raise ValueError('Pose grid would overflow the page')
            c.setStrokeColor(BORDER);c.setLineWidth(.5);c.rect(x,H-y-ih-22,cell_w-5,ih+22,fill=0,stroke=1)
            picture(pose,x+2,y+2,iw,obj['frame_height_m'])
            text(x+7,y+ih+4,'ID %d · 抽中 %.2f%%'%(pose['class_id'],100*pose['sampling_probability']),7)
            text(x+7,y+ih+13,pose['sampling_label']+' · 组内1/%d'%pose['group_member_count'],6.5,MUTED)
        summaries.append({k:v for k,v in obj.items() if k not in ['views','poses']})
        footer()
    page_count=c.getPageNumber()-1;c.save();temporary.replace(output)
    summary=dict(sampling_policy=sampling['policy'],sampling_sha256=hashlib.sha256(sampling_path.read_bytes()).hexdigest(),sampling_group_count=sum(len(o['sampling_groups']) for o in objects),object_count=n,admitted_count=eligible,excluded_count=n-eligible,pose_count=poses,page_count=page_count,review_sha256=manifest['review_sha256'],admission_sha256=manifest['admission_sha256'],render_manifest=str(manifest_path),pdf_sha256=hashlib.sha256(output.read_bytes()).hexdigest(),objects=summaries)
    output.with_suffix('.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False)+'\n')
    with output.with_suffix('.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.writer(stream);writer.writerow(['编号','物体','资产ID','准入','细分姿态数','采样组数','成功','合格尝试','PDF页码'])
        for obj in objects:writer.writerow([obj['number'],obj['object_zh'],obj['name'],'准入' if obj['admitted'] else '未准入',obj['class_count'],len(obj['sampling_groups']),obj['successes'],obj['attempts'],obj['pdf_page']])
    print(json.dumps({k:summary[k] for k in ['object_count','admitted_count','excluded_count','pose_count','page_count']},ensure_ascii=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--sampling',type=Path)
    parser.add_argument('--date',dest='report_date',help='Explicit YYYY-MM-DD batch date')
    parser.add_argument('--font',type=Path,default='/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf')
    args=parser.parse_args();build(args.manifest.resolve(),args.output.resolve(),args.font,args.sampling,args.report_date)
