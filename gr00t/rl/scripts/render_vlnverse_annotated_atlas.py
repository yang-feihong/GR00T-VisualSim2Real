"""Annotate all original 262 atlas pages with auditable per-door evidence."""
import argparse
import csv
import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path
from gr00t.rl.vlnverse_doors.atlas_rules import opening_evidence


def room_text(row):
    status=row['classification']
    selected=row.get('selected_sides',{})
    def side_text(sign):
        p=selected.get(sign,{})
        if p.get('rooms'):return '/'.join(r['id']+':'+r['type'] for r in p['rooms'])
        if p.get('building_region'):return p['building_region']+'(墙围分区)'
        if p.get('geometry_region'):return p['geometry_region']+'(几何分区)'
        if p.get('outside_building_enclosure') and status=='exterior':return '室外'
        old=row.get('prior_evidence',{}).get('sides',{}).get(sign,[])
        names=sorted({f"R{r['index']+1}:{r['type']}" for p in old for r in p.get('rooms',[]) if p.get('all_samples_have_native_physics') and p.get('all_samples_have_native_render_geometry')})
        return '/'.join(names) or '不确定'
    if status=='interior_enclosure':return ('两侧为室内分区；静态通道另待核验' if row.get('static_doorway_route_unverified') else '是（建筑内部两个墙围分区）'),side_text('-1')+' <-> '+side_text('1')
    if status=='inside_building_partition_uncertain':return '两侧均在室内；房间分隔未确认',side_text('-1')+' <-> '+side_text('1')
    if status=='interior_metadata':return '是（房间元数据＋原生几何）',side_text('-1')+' <-> '+side_text('1')
    if status=='interior_geometry_inferred':return '推断是（原生地面／顶面／墙分区）',side_text('-1')+' <-> '+side_text('1')
    if status=='exterior':return '否：连接室外',side_text('-1')+' <-> '+side_text('1')
    supported={sign:[p for p in samples if p['all_samples_have_native_physics'] and p['all_samples_have_native_render_geometry']] for sign,samples in row.get('sides',{}).items()}
    if len(supported)==2 and all(supported.values()) and any(not any(p.get('no_intervening_native_wall',True) for p in ps) for ps in supported.values()):
        return '不确定','两侧有地面，但有效测点到门被墙遮挡，连接未确认'
    reasons={'native_floor_both_sides_but_distinct_indoor_rooms_unproven':'两侧有原生地面；两个独立室内房间未证实',
             'native_floor_support_unproven_on_one_side':'一侧原生物理／可见地面未证实',
             'native_floor_support_unproven_on_both_sides':'两侧原生物理／可见地面未证实',
             'insufficient_evidence':'原门几何或测量方向不足'}
    return '不确定',reasons.get(row['classification_basis'],row['classification_basis'])


def motion_evidence(root,row,output=None):
    scene,name=row['asset_id'].split(':')
    path=root/'frame_motion_evidence'/scene/(name+'.json')
    if output and (output/'frame_motion_evidence'/scene/(name+'.json')).exists():
        path=output/'frame_motion_evidence'/scene/(name+'.json')
    data=json.loads(path.read_text()) if path.exists() else {}
    probe=data.get('frame_probe',{});signs=probe.get('signs',{})
    blocked=[int(sign) for sign,s in signs.items() if s.get('sampled_angles_with_increased_solid_overlap')]
    result=dict(evidence_path=str(path) if path.exists() else None,authored_motion_status=data.get('authored_motion_evidence',{}).get('status','unavailable'),
                probe_status=probe.get('status','unavailable'),verified=False,sign=None)
    hinges=row.get('passage_hinges',row.get('hinges',[]))
    sign,details=opening_evidence(probe,hinges[0]['world_position_m'][:2] if len(hinges)==1 else None)
    result['curve_evidence']=details
    if sign is not None:
        residual=details.get('residual_overlap_angles_deg',[])
        basis='实体重叠面积及开放表面穿入门框的长度' if details.get('metric')=='combined_area_and_line' else '实体截面重叠面积'
        result.update(sign=sign,label='推断'+('逆时针(+Z)' if sign>0 else '顺时针(-Z)')+'（未验证全行程）',reason='依据'+basis+'：反向连续采样干涉；正向起步无干涉、整体干涉显著较小'+('；局部仍有干涉，非全程无碰撞' if residual else ''))
    else:
        reasons={'both_directions_have_sampled_frame_interference':'两个方向均有采样干涉',
                 'neither_direction_stopped_in_sampled_sections':'两向采样均未识别止挡',
                 'source_has_no_separate_frame_stop_geometry':'缺少独立门框止挡',
                 'multi_leaf_out_of_scope':'多扇未逐扇核验',
                 'leaf_structure_needs_review':'结构未解析'}
        result.update(label='不确定',reason=reasons.get(probe.get('status'),'缺少足够原始开向证据'))
    return result


def main():
    import fitz
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('datasets/auto_open/vlnverse'))
    p.add_argument('--output',type=Path,default=Path('datasets/auto_open/vlnverse/annotated_atlas_20261109'))
    p.add_argument('--scenes',nargs='*');a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    base=a.root/'collision_atlas/vlnverse_collision_atlas.pdf';index=json.loads((a.root/'collision_atlas/index.json').read_text());source=fitz.open(base);doc=fitz.open()
    assert len(source)==len(index)==262
    if not a.scenes:
        inspection=json.loads((a.output/'enclosure_evidence/summary.json').read_text())
        assert inspection['scenes']==262 and not any('error' in r for r in inspection['results']), 'Incomplete scene inspection'
    # Redact before grafting any pages, then reopen the sanitized document.
    # Modifying source xrefs after grafting starts invalidates MuPDF graft maps.
    for original in source:
        for span in original.get_texttrace():
            value=''.join(chr(c[0]) for c in span['chars'])
            for match in re.finditer(r'D\d+',value):
                chars=span['chars'][match.start():match.end()]
                bounds=fitz.Rect(chars[0][3])
                for char in chars[1:]:bounds |= fitz.Rect(char[3])
                original.add_redact_annot(bounds,fill=None,cross_out=False)
        original.apply_redactions(images=0,graphics=0,text=0)
        assert not any(re.search(r'D\d+',''.join(chr(c[0]) for c in span['chars'])) for span in original.get_texttrace()), 'Original labels survived removal'
    clean_source=source.tobytes(garbage=4,deflate=True)
    source.close();source=fitz.open(stream=clean_source,filetype='pdf')
    rows_all=[];page_index=[];toc=[]
    cjk='AtlasSong'
    font_path=a.root/'annotated_atlas_20261109/fonts/NotoSerifCJKsc-Regular.otf'
    song_font=fitz.Font(fontfile=str(font_path))
    def text(page,xy,value,size=10,color=(.12,.15,.18)):
        page.insert_text(xy,str(value),fontsize=size,fontname=cjk,color=color)
    def wrap(value,width,size):
        lines=[];current=''
        for character in value:
            if character=='\n' or song_font.text_length(current+character,fontsize=size)>width:
                lines.append(current);current='' if character=='\n' else character
            else:current+=character
        if current:lines.append(current)
        return lines or ['']
    for info in index:
        scene=info['scene']
        if a.scenes and scene not in a.scenes:continue
        evidence_path=a.output/'enclosure_evidence'/(scene+'.json')
        if not evidence_path.exists():raise RuntimeError('Missing per-scene evidence: '+str(evidence_path))
        evidence=json.loads(evidence_path.read_text());rows=evidence['assets']
        inventory=json.loads((a.root/'all_assets_v2/scenes'/(scene+'.json')).read_text())['assets']
        lookup={x['asset_id']:x for x in inventory}
        assert len(rows)==len(inventory)==len(info.get('doors',[])),scene
        columns=[(24,44,'门框'),(68,114,'单扇／多扇'),(182,330,'是否连接两个室内房间／房间编号'),(512,268,'原始门轴标记 XYZ（米）'),(780,385,'开向（俯视；颜色区分证据）')]
        rendered=[]
        for row in rows:
            row['motion']=motion_evidence(a.root,row,a.output)
            scope=row['scope'];leaf='初判单扇' if scope=='single_leaf' else (f"初判多扇({row.get('leaf_count','?')})" if scope=='multi_leaf_out_of_scope' else '不确定')
            if row.get('upper_panel_groups'):leaf+='\n另有上部板件；其运动未确认'
            status,rooms=room_text(row)
            primary={h['path'] for h in row.get('passage_hinges',[])}
            hinge='；'.join(('主门板' if h['path'] in primary else ('上部板件' if row.get('upper_panel_groups') else f'H{i+1}'))+f"({h['world_position_m'][0]:.3f},{h['world_position_m'][1]:.3f},{h['world_position_m'][2]:.3f})" for i,h in enumerate(row['hinges'])) or '不确定：无门轴标记'
            cells=[row['label'],leaf,status+'\n'+rooms,hinge,row['motion']['label']+'\n'+row['motion']['reason']]
            wrapped=[wrap(value,width-12,9.5) for value,(_,width,_) in zip(cells,columns)]
            height=max(34,12*max(len(x) for x in wrapped)+10)
            rendered.append((row,wrapped,height))
        original=source[info['page']-1];w=original.rect.width;h=original.rect.height
        height=max(h+180,h+130+sum(r[2] for r in rendered))
        page=doc.new_page(width=w,height=height);page.insert_font(fontname=cjk,fontfile=str(font_path));page.show_pdf_page(fitz.Rect(0,0,w,h),source,info['page']-1)
        # Exact transforms of the original Matplotlib equal-aspect axes.
        lo,hi=info.get('plot_bounds',[[0,0],[1,1]])
        lower=[lo[0]-.5,lo[1]-.5];upper=[hi[0]+.5,hi[1]+.5];dx=upper[0]-lower[0];dy=upper[1]-lower[1]
        panel_width=(.9-.125)/2.16
        def projector(panel):
            allocated_x=(.125+panel*panel_width*1.16)*w;allocated_y=(1-.86)*h
            aw=panel_width*w;ah=(.86-.14)*h;scale=min(aw/dx,ah/dy)
            x0=allocated_x+(aw-dx*scale)/2;y0=allocated_y+(ah-dy*scale)/2
            return lambda point:fitz.Point(x0+(point[0]-lower[0])*scale,y0+(upper[1]-point[1])*scale)
        # Add source room IDs to the section view; geometry-only regions use G.
        project=projector(1)
        for room in evidence['rooms']:
            polygon=room['polygon'];center=[sum(p[k] for p in polygon)/len(polygon) for k in (0,1)]
            pt=project(center);text(page,(pt.x,pt.y-7),room['id'],8,(.05,.35,.65))
        used_regions={p.get('building_region') or p.get('geometry_region') for row in rows for p in row.get('selected_sides',{}).values() if not p.get('rooms') and (p.get('building_region') or p.get('geometry_region'))}
        for region in evidence.get('building_regions',[])+evidence.get('geometry_regions',[]):
            if region['id'] not in used_regions:continue
            outline=[project(point) for point in region['outline_xy']]
            if len(outline)>2:page.draw_polyline(outline+[outline[0]],color=(.55,.36,.7),width=.45,dashes='[2 2] 0',stroke_opacity=.55)
            pt=project(region['center_xy']);text(page,(pt.x,pt.y),region['id']+'*',8,(.4,.2,.65))
        for row in rows:
            rows_all.append(row)
            asset=lookup[row['asset_id']];bounds=asset.get('world_bounds_m');measurement=row.get('measurement')
            if bounds:center=[(bounds[0][k]+bounds[1][k])/2 for k in (0,1)]
            elif measurement:center=measurement['center'][:2]
            else:continue
            status=row['classification'];color=(.08,.5,.24) if status in ('interior_metadata','interior_enclosure','inside_building_partition_uncertain') else ((.45,.25,.7) if status=='interior_geometry_inferred' else ((.8,.18,.13) if status=='exterior' else (.7,.43,.04)))
            for panel in (0,1):
                pr=projector(panel);pt=pr(center)
                if not page.rect.contains(pt):continue
                page.draw_circle(pt,5,color=color,width=1.1)
                label_point=fitz.Point(pt.x+6,pt.y-3)
                label=row['label'];rect=fitz.Rect(label_point.x-1,label_point.y-8,label_point.x+7*len(label),label_point.y+2)
                page.draw_rect(rect,color=None,fill=(1,1,1),fill_opacity=.85,overlay=True)
                page.insert_text(label_point,label,fontname='helv',fontsize=8,color=color)
                for hinge in row['hinges']:
                    xy=hinge['world_position_m'][:2];hp=pr(xy)
                    page.draw_circle(hp,2.3,color=(0,.42,.55),fill=(0,.65,.72),width=.6)
                sign=row['motion']['sign']
                passage_hinges=row.get('passage_hinges',row['hinges'])
                leaf_measurement=row.get('leaf_measurement',measurement)
                if len(passage_hinges)==1 and leaf_measurement and row['scope']=='single_leaf':
                    pivot=passage_hinges[0]['world_position_m'][:2]
                    tangent=leaf_measurement['tangent'];delta=[leaf_measurement['center'][k]-pivot[k] for k in (0,1)]
                    free=1 if sum(delta[k]*tangent[k] for k in (0,1))>=0 else -1
                    mesh=next((m for m in asset.get('meshes',[]) if m['path']==leaf_measurement['evidence_mesh']),None)
                    parts=[m for m in asset.get('meshes',[]) if mesh and m.get('group')==mesh.get('group')]
                    projections=[x*tangent[0]+y*tangent[1] for m in parts for x in (m['world_bounds_m'][0][0],m['world_bounds_m'][1][0]) for y in (m['world_bounds_m'][0][1],m['world_bounds_m'][1][1])]
                    tip_projection=(max(projections) if free>0 else min(projections)) if projections else sum(pivot[k]*tangent[k] for k in (0,1))+free*measurement['width']
                    normal=leaf_measurement['normal'];plane=sum(leaf_measurement['center'][k]*normal[k] for k in (0,1))
                    endpoint=[tip_projection*tangent[k]+plane*normal[k] for k in (0,1)]
                    radius=[endpoint[k]-pivot[k] for k in (0,1)]
                    page.draw_line(pr(pivot),pr(endpoint),color=(.05,.25,.7),width=1.8)
                    if sign:
                        angle=sign*math.radians(40);c,s=math.cos(angle),math.sin(angle)
                        opened=[pivot[0]+c*radius[0]-s*radius[1],pivot[1]+s*radius[0]+c*radius[1]]
                        page.draw_line(pr(pivot),pr(opened),color=(.9,.4,.02),width=1.4,dashes='[3 2] 0')
                    else:
                        unknown=pr(endpoint);text(page,(unknown.x+2,unknown.y-2),'?',9)
                # Draw source panel geometry even when classification/direction
                # is unresolved. Upper panels overlap in plan: use a separate
                # dotted style and retain their height distinction in the table.
                for group in asset.get('groups',[]):
                    if not re.fullmatch(r'group_\d+',group['path'].rsplit('/',1)[-1]) or group['path'].endswith('/group_0000'):continue
                    if row['scope']=='single_leaf' and group['path']==row.get('structure_evidence',{}).get('leaf_group'):continue
                    parts=[m for m in asset.get('meshes',[]) if m.get('group')==group['path']]
                    if not parts:continue
                    body=max(parts,key=lambda m:m['world_dimensions_m'][2]*max(m['principal_horizontal_dimensions_m']))
                    t=body['principal_tangent_xy'];n=body['principal_normal_xy'];lo,hi=body['world_bounds_m']
                    plane=sum((lo[k]+hi[k])*.5*n[k] for k in (0,1))
                    projections=[x*t[0]+y*t[1] for x in (lo[0],hi[0]) for y in (lo[1],hi[1])]
                    ends=[[value*t[k]+plane*n[k] for k in (0,1)] for value in (min(projections),max(projections))]
                    is_upper=group['path'] in row.get('upper_panel_groups',[])
                    page.draw_line(pr(ends[0]),pr(ends[1]),color=(.55,.2,.65) if is_upper else (.05,.25,.7),width=.8 if is_upper else 1.4,dashes='[1 2] 0' if is_upper else None)
                if sign and len(passage_hinges)==1 and leaf_measurement and row['scope']=='single_leaf':
                    pivot=passage_hinges[0]['world_position_m'][:2]
                    radial=radius
                    points=[]
                    for step in range(17):
                        angle=sign*math.radians(40)*step/16;c,s=math.cos(angle),math.sin(angle)
                        points.append(pr([pivot[0]+c*radial[0]-s*radial[1],pivot[1]+s*radial[0]+c*radial[1]]))
                    page.draw_polyline(points,color=(.9,.4,.02),width=1.1,dashes='[3 2] 0')
                    tip=points[-1];previous=points[-3];vx=tip.x-previous.x;vy=tip.y-previous.y;length=math.hypot(vx,vy)
                    if length>1e-6:
                        vx/=length;vy/=length
                        page.draw_polyline([fitz.Point(tip.x-5*vx+2.5*vy,tip.y-5*vy-2.5*vx),tip,fitz.Point(tip.x-5*vx-2.5*vy,tip.y-5*vy+2.5*vx)],color=(.9,.4,.02),width=1.)
        y=h-12
        text(page,(24,y),'新增标注：绿圈＝建筑内部；紫圈＝其他室内推断；红圈＝连接室外；黄圈＝不确定（圈为编号锚点，非碰撞体）。青点＝原始门轴标记；蓝实线＝原门板。',10)
        text(page,(24,y+17),'橙虚线＝推断开向的40度门板示意及自由边扫掠箭头（未确认，非最大角度）；问号＝开向不确定。B*/G*＝墙围／地面推断分区。',10)
        text(page,(24,y+34),'紫点线＝上部板件投影（与主门板可能重合）；单／多扇按通行门板的空间关系区分。原始 USD 无有效转动关节；坐标为原场景米制、Z 向上。',9)
        y+=51
        page.draw_rect(fitz.Rect(24,y,w-24,y+23),fill=(.9,.93,.96),color=None)
        for x,width,title in columns:text(page,(x+4,y+15),title,10)
        y+=23
        for row,wrapped,row_height in rendered:
            if row['classification']=='uncertain':page.draw_rect(fitz.Rect(24,y,w-24,y+row_height),fill=(1.,.98,.91),color=None)
            for (x,width,_),lines in zip(columns,wrapped):
                for line_index,line in enumerate(lines):text(page,(x+4,y+14+12*line_index),line,9.5)
            page.draw_line(fitz.Point(24,y+row_height),fitz.Point(w-24,y+row_height),color=(.8,.83,.86),width=.4)
            y+=row_height
        text(page,(24,height-15),f"{scene} | 原地图册第 {info['page']}/262 页 | 门框 {len(rows)} 个 | 表格 D 编号对应两幅原始碰撞图",9)
        toc.append([1,f"{info['page']:03d} {scene} ({len(rows)} doors)",len(doc)])
        page_index.append(dict(scene=scene,page=len(doc),original_page=info['page'],door_count=len(rows),evidence=str(evidence_path)))
        if len(doc)%25==0:print('rendered',len(doc),flush=True)
    doc.set_toc(toc);doc.set_metadata(dict(title='VLNVerse 全场景门框证据地图册',author='GR00T-VisualSim2Real',subject='262 original collision pages; single leaf, indoor rooms, hinge markers and inferred opening directions'))
    output=a.output/'vlnverse_all_doors_annotated_262pages_songti_v8.pdf';doc.save(output,garbage=4,deflate=True);doc.close();source.close()
    summary=dict(pages=len(page_index),doors=len(rows_all),scope_counts=dict(Counter(r['scope'] for r in rows_all)),room_connection_counts=dict(Counter(r['classification'] for r in rows_all)),
                 opening_inferred=sum(r['motion']['sign'] is not None for r in rows_all),opening_verified=sum(r['motion']['verified'] for r in rows_all),doors_with_hinge_markers=sum(bool(r['hinges']) for r in rows_all),
                 source_pdf=str(base),output_pdf=str(output),sha256=hashlib.sha256(output.read_bytes()).hexdigest(),bytes=output.stat().st_size)
    summary['single_leaf_room_counts']=dict(Counter(r['classification'] for r in rows_all if r['scope']=='single_leaf'))
    previous_pending=[r for r in rows_all if r['scope']=='single_leaf' and r.get('prior_classification')=='unclassified']
    summary['previous_562_pending_recheck_counts']=dict(Counter(r['classification'] for r in previous_pending))
    (a.output/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n');(a.output/'page_index.json').write_text(json.dumps(page_index,indent=2)+'\n')
    # Compact per-door lookup: retain per-scene files for raw geometric evidence.
    with (a.output/'doors.csv').open('w') as stream:
        writer=csv.writer(stream);writer.writerow(['asset_id','D_label','single_leaf_scope','indoor_connection','evidence_basis','hinge_xy','opening','opening_reason'])
        for r in rows_all:writer.writerow([r['asset_id'],r['label'],r['scope'],r['classification'],r['classification_basis'],json.dumps([h['world_position_m'][:2] for h in r['hinges']]),r['motion']['label'],r['motion']['reason']])
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)

if __name__=='__main__':main()
