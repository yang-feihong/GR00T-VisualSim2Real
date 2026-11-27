"""Publish existing offline semantic assets beside USDs; no geometry generation."""
import argparse
import json
import os
import shutil
from pathlib import Path


def publish(source, scene_directory):
    index=json.loads((source/'semantic_index.json').read_text())
    scene=index['scene'];assert scene_directory.name==scene
    destination=scene_directory/'support_semantics'
    names=['pilot_rules.json','rooms.json','doors.json','entities_geometry.json',
           f'geometry/{scene}.json',f'support_grids/{scene}.json',f'support_grids/{scene}.npz']
    names += sorted({e['region_file'] for e in index['semantics']})
    names += ['semantic_index.json']  # The index becomes visible only after its files.
    for name in names:
        src=source/name;dst=destination/name;dst.parent.mkdir(parents=True,exist_ok=True)
        if dst.exists() and os.path.samefile(src,dst):continue
        temporary=dst.with_name(dst.name+f'.publish-{os.getpid()}')
        try:
            os.link(src,temporary)
        except OSError:
            shutil.copy2(src,temporary)
        temporary.replace(dst)
    metadata=json.loads((source/'geometry'/f'{scene}.json').read_text())
    (destination/'publication.json').write_text(json.dumps(dict(scene=scene,source_sha256=metadata['source_sha256'],relations=json.loads((source/'pilot_rules.json').read_text())['relations']),indent=2))
    return len(index['semantics'])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root',type=Path,required=True)
    parser.add_argument('--scenes-root',type=Path,required=True)
    parser.add_argument('--architecture-examples-root',type=Path)
    parser.add_argument('--scenes',nargs='+')
    args=parser.parse_args()
    scenes=args.scenes or sorted(p.parent.name for p in args.scenes_root.glob('kujiale_*/start_result_navigation.usd'))
    for scene in scenes:
        source=args.source_root/scene
        if args.architecture_examples_root and (args.architecture_examples_root/scene/'semantic_index.json').is_file():source=args.architecture_examples_root/scene
        count=publish(source,args.scenes_root/scene)
        print(scene,count,flush=True)
    print('Published cached scene assets:',len(scenes),'(no new geometry generation)',flush=True)


if __name__=='__main__':main()
