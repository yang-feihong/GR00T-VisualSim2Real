"""Measure native doorways without starting a simulator or modifying source USD."""
import argparse,json,os
from pathlib import Path
os.environ.setdefault('PXR_WORK_THREAD_LIMIT','1')
os.environ.setdefault('USDC_USE_PREAD','1')
from gr00t.rl.vlnverse_doors.catalog import SCHEMA,build_scene


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path('/datasets/vlnverse_scenes'))
    p.add_argument('--scenes',nargs='+',required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--resolution',type=float,default=.02)
    a=p.parse_args(); a.output.parent.mkdir(parents=True,exist_ok=True)
    records=[];rejected=[]
    for scene in a.scenes:
        try:
            good,bad=build_scene(a.root/scene,a.output.parent/'grids',a.resolution)
        except (ValueError,RuntimeError) as e:
            good=[];bad=[dict(scene_id=scene,reason=str(e))]
        records.extend(good);rejected.extend(bad)
        result=dict(schema=SCHEMA,source_root=str(a.root),doorways=records,rejected=rejected)
        a.output.write_text(json.dumps(result,indent=2))
        print(scene,'accepted',len(good),'rejected',len(bad),flush=True)
    print('Catalog:',a.output,'usable:',len(records),flush=True)

if __name__=='__main__': main()
