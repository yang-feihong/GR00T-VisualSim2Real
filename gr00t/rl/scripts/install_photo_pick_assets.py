"""Install all reviewed appearance variants of the authored photo-model batch."""
import json
from pathlib import Path
from gr00t.rl.pick.authored_assets import install
from gr00t.rl.pick.assets import ASSET_ROOT
import argparse
p=argparse.ArgumentParser(description='Install the 2026-12-04 authored photo-model batch with compound collision intact.');p.add_argument('--source-root',type=Path,default=Path('/mnt/data2/yangfeihong'));p.add_argument('--output',type=Path,required=True);args=p.parse_args();OUT=args.output;OUT.mkdir(parents=True,exist_ok=True);records=[]
base=args.source_root/'simple_base_models_20261204';meta=json.loads((base/'manifest.json').read_text())
categories={'u_arch':'U-shaped block','half_cylinder':'semicylindrical block',
 'large_cylinder':'cylinder','small_cylinder':'cylinder','large_box':'rectangular block',
 'small_box':'rectangular block','right_triangle':'right triangular prism',
 'isosceles_right_triangle':'isosceles right triangular prism'}
for r in meta['all_models']:
 color='black' if r['color']=='黑' else 'camo';suffix='' if r['relative_path']==r['source_id'] else '_'+Path(r['relative_path']).name
 name='photo_base_'+r['family']+'_'+color+suffix
 category='tube' if r.get('geometry_parameters',{}).get('open_both_ends') else categories[r['family']]
 records.append(install(name,base/r['relative_path'],ASSET_ROOT,r,category=category,family='regular_geometry',object_zh=r['source_id']+((' · '+r['style']) if suffix else ''),source_group='base',appearance=r['style']))
fruit=args.source_root/'smooth_fruit_models_20261204';meta=json.loads((fruit/'manifest.json').read_text())
for r in meta['models']:
 category='apple' if 'apple' in r['kind'] else r['kind']
 records.append(install('photo_fruit_'+r['kind'],fruit/r['source_id'],ASSET_ROOT,r,category=category,family='produce',object_zh=r['source_id'],source_group='fruit',appearance='photo_color'))
props=args.source_root/'photo_objects_models_20261204';meta=json.loads((props/'manifest.json').read_text())
for r in meta['models']:
 records.append(install('photo_product_'+r['kind'],props/r['source_id'],ASSET_ROOT,r,category={'can':'milk can','bottle':'water bottle','toy':'toy handle'}[r['kind']],family='photo_products',object_zh={'can':'旺仔牛奶白族罐','bottle':'百岁山348mL水瓶','toy':'玩具长柄'}[r['kind']],source_group='products',appearance='photo_packaging'))
(OUT/'installed_batch.json').write_text(json.dumps({'count':len(records),'source_objects':len(set((r['source_group'],r['authored_source_id']) for r in records)),'asset_root':str(ASSET_ROOT),'assets':records},ensure_ascii=False,indent=2))
print('INSTALLED_BATCH',len(records),flush=True)
