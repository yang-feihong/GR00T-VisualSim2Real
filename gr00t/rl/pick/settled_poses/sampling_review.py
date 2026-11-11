"""Publish reviewed per-object sampling groups; no physics or runtime discovery.

Profiles are reviewed against native textured views and measured resting normals.
Unreviewed or new objects need an explicit profile before publication.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from gr00t.rl.pick.settled_poses.catalog import REGISTRY
from gr00t.rl.pick.settled_poses.sampling import PATH,POLICY,validate_partition

PROFILES=PATH.with_name('sampling_profiles.json')


def group_classes(entry,profile):
    if profile['template']=='explicit':
        groups=[{**g,'class_ids':list(g['class_ids']),'probability':1./len(profile['groups'])} for g in profile['groups']]
        validate_partition(entry,groups)
        return groups
    buckets={};template=profile['template'];axis=profile.get('axis',2)
    for c in entry['classes']:
        n=c['up_native'];value=n[axis]
        if template=='continuous':key='all';label='连续落姿'
        elif template=='axial_unsigned':
            key='end' if abs(value)>=2**-.5 else 'side'
            label='立放' if key=='end' else '平放'
        elif template=='axial_signed':
            key='positive' if value>=2**-.5 else 'negative' if value<=-2**-.5 else 'side'
            label={'positive':'正立','negative':'倒立','side':'侧躺'}[key]
        elif template=='flat_signed':
            key='positive' if value>=2**-.5 else 'negative' if value<=-2**-.5 else 'side'
            label={'positive':'正放','negative':'翻面','side':'侧立'}[key]
        elif template=='support_faces':
            direction=max(range(3),key=lambda d:abs(n[d]));positive=n[direction]>=0
            key='XYZ'[direction]+('+' if positive else '-')
            label={'Z+':'正放','Z-':'倒放','X+':'侧放A','X-':'侧放B','Y+':'侧放C','Y-':'侧放D'}[key]
        else:raise ValueError(f'Unknown posture template: {template}')
        if key not in buckets:buckets[key]={'group_id':key,'label':profile.get('labels',{}).get(key,label),'class_ids':[]}
        buckets[key]['class_ids'].append(c['class_id'])
    order=['all','positive','negative','end','side','Z+','Z-','X+','X-','Y+','Y-']
    groups=sorted(buckets.values(),key=lambda g:order.index(g['group_id']))
    for g in groups:g['probability']=1./len(groups)
    validate_partition(entry,groups)
    return groups


def publish(profiles_path=PROFILES,output=PATH):
    profiles=json.loads(Path(profiles_path).read_text());registry=json.loads(REGISTRY.read_text());assets={}
    if set(profiles['assets'])!=set(registry['assets']):raise ValueError('Every audited object requires an explicit sampling profile')
    for name,entry in registry['assets'].items():
        p=profiles['assets'][name]
        if p['review_status']!='reviewed' or p['source_fingerprint']!=entry['source_fingerprint']:
            raise ValueError(f'{name}: profile must be reviewed against the current native object')
        result={'source_fingerprint':entry['source_fingerprint'],'catalog_id':entry['catalog_id'],
                'review_status':'reviewed','template':p['template'],'review_note':p['review_note'],
                'groups':group_classes(entry,p)}
        result['sampling_id']=hashlib.sha256(json.dumps(result,sort_keys=True).encode()).hexdigest()[:20]
        assets[name]=result
    data={'policy':POLICY,'rule':'uniform major posture group, then uniform measured class within that group',
          'admission_unchanged':True,'profiles_sha256':hashlib.sha256(Path(profiles_path).read_bytes()).hexdigest(),'assets':assets}
    output=Path(output);temporary=output.with_suffix('.tmp');temporary.write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n');temporary.replace(output)
    with output.with_suffix('.csv').open('w',newline='') as stream:
        writer=csv.writer(stream);writer.writerow(['asset','group_id','group_label','group_probability','class_count_in_group','class_id','class_probability','sampling_id'])
        for name,result in assets.items():
            for g in result['groups']:
                for cid in g['class_ids']:writer.writerow([name,g['group_id'],g['label'],g['probability'],len(g['class_ids']),cid,g['probability']/len(g['class_ids']),result['sampling_id']])
    print('PUBLISHED_SAMPLING',len(assets),'assets',sum(len(a['groups']) for a in assets.values()),'groups')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--profiles',type=Path,default=PROFILES);parser.add_argument('--output',type=Path,default=PATH)
    args=parser.parse_args();publish(args.profiles,args.output)
