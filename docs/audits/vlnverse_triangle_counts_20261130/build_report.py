"""Render the complete scene inventory without loading USD or using a GPU."""
import csv
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from statistics import mean, median


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
ASSETS = Path('/mnt/data2/yangfeihong/vlnverse_scenes')


def percentile(values, q):
    ordered = sorted(values)
    position = (len(ordered)-1)*q
    low = int(position)
    high = min(low+1, len(ordered)-1)
    return ordered[low]+(ordered[high]-ordered[low])*(position-low)


def main():
    payload = json.loads((HERE/'scene_triangle_counts.json').read_text())
    rows = payload['rows']
    errors = [r for r in rows if r['status'] != 'ok']
    if errors:
        raise RuntimeError(f'Incomplete inventory: {errors}')
    catalog = json.loads((ASSETS/'door_assets/runtime_doorways.json').read_text())['doorways']
    policy = json.loads((REPO/'gr00t/rl/config/vlnverse/task_sampling_policy.json').read_text())['motions']
    by_scene = {}
    for door in catalog:
        entry = by_scene.setdefault(door['scene_id'], dict(formal_doors=0, push_pool_doors=0, pull_pool_doors=0))
        entry['formal_doors'] += 1
        for motion in ('push', 'pull'):
            entry[motion+'_pool_doors'] += int(door['asset_id'] in policy[motion]
                and motion in door.get('enabled_motions', ('push','pull')))
    for row in rows:
        row.update(by_scene.get(row['scene'], dict(formal_doors=0, push_pool_doors=0, pull_pool_doors=0)))
        assert 0 <= row['collision_triangles'] <= row['triangles']
        assert row['inherited_collision_meshes'] <= row['collision_meshes'] <= row['meshes']
    ranked = sorted(rows, key=lambda row: (-row['collision_triangles'], row['scene']))
    csv_fields = ['scene','formal_doors','push_pool_doors','pull_pool_doors',
                  'collision_triangles','triangles','collision_meshes','meshes',
                  'collision_vertices','vertices','enabled_collision_prims',
                  'inherited_collision_meshes','source','status']
    with (HERE/'scene_triangle_counts.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=csv_fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(ranked)
    subsets = [('资产库全部场景', rows), ('正式门目录中的场景', [r for r in rows if r['formal_doors']])]
    summary = {}
    for label, subset in subsets:
        values = [r['collision_triangles'] for r in subset]
        summary[label] = dict(scenes=len(subset), total=sum(values), mean=mean(values),
                              p50=median(values), p90=percentile(values,.9),
                              p95=percentile(values,.95), p99=percentile(values,.99), max=max(values))
    (HERE/'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    now = datetime.now(timezone(timedelta(hours=8))).strftime('%Y-%m-%d %H:%M:%S')
    n=len(rows)
    collision_total=sum(r['collision_triangles'] for r in rows)
    all_total=sum(r['triangles'] for r in rows)
    inherited=sum(r['inherited_collision_meshes'] for r in rows)
    outside=', '.join(r['scene'] for r in rows if not r['formal_doors'])
    lines=['# VLNVerse 全场景三角面统计', '', f'统计时间：{now}（北京时间）。', '',
           f'已成功读取资产库全部 **{n} 个场景**；其中 **{len(by_scene)} 个**属于当前正式 1187 门目录。源场景碰撞 Mesh 共 **{collision_total:,}** 个三角面；全部 Mesh 共 **{all_total:,}** 个三角面。', '',
           '## 统计口径', '',
           '- 范围：`/mnt/data2/yangfeihong/vlnverse_scenes/kujiale_*/start_result_navigation.usd`。本次“全部场景”指 VLNVerse 资产库，不包括程序生成的 Doorman 门和其他抓取数据集。',
           '- 读取 USD 默认时间、默认变体下的已组合场景，遍历活动且已加载的 Mesh，并展开实例代理；同一几何的多个场景实例分别计数。',
           '- 每个 n 边形按 `max(n-2, 0)` 个三角面计数，与规划几何的扇形三角化数量一致；不去重，不简化。',
           '- **碰撞三角面**使用共享场景读取规则：从 Mesh 向父节点查找最近的 `CollisionAPI`，仅计入其 `collisionEnabled` 不为 false 的网格。不能只检查 Mesh 自身，否则会漏掉父节点赋予碰撞属性的子网格。',
           f'- 本次包含 **{inherited:,} 个**通过父节点获得碰撞属性的 Mesh。',
           '- **全部三角面**指全部活动 Mesh 的面数，包含非碰撞和不可见网格，不等于渲染器实际绘制面数。Box、Capsule 等非 Mesh 碰撞形状不折算三角面。',
           '- 统计源资产，不应用某个 seed 的家具移除、目标门排除、地面过滤和动态门变体选择。因此用于比较资产复杂度，不能直接当作运行时 BVH 面数、PhysX cooked 面数或显存字节数。',
           '- 相同场景可以进入推门和拉门两个采样池；流程不决定场景的固有面数。表中的推／拉池门数是当前策略允许的门数量，不是实验次数。',
           f'- `{outside}` 不在正式门目录中，但仍属于本地资产库，因此保留统计。', '',
           '## 碰撞三角面分布', '',
           '分位数按场景等权、线性插值计算，不按实验 seed 数加权。', '',
           '| 范围 | 场景数 | 总面数 | 平均 | P50 | P90 | P95 | P99 | 最大 |',
           '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for label, values in summary.items():
        lines.append('| '+label+' | '+str(values['scenes'])+' | '+' | '.join(f"{values[k]:,.0f}" for k in ('total','mean','p50','p90','p95','p99','max'))+' |')
    lines += ['', f'最高的 10 个场景占全部碰撞三角面的 **{sum(r["collision_triangles"] for r in ranked[:10])/collision_total:.1%}**。', '',
              '## 逐场景明细', '', '按碰撞三角面从多到少排序；三角面数量均为整数。', '',
              '| 排名 | 场景 | 碰撞三角面 | 全部三角面 | 碰撞 Mesh 数 | 正式门数 | 推门池门数 | 拉门池门数 |',
              '|---:|---|---:|---:|---:|---:|---:|---:|']
    for index, row in enumerate(ranked, 1):
        lines.append(f'| {index} | {row["scene"]} | '+ ' | '.join(f'{row[k]:,}' for k in ('collision_triangles','triangles','collision_meshes','formal_doors','push_pool_doors','pull_pool_doors'))+' |')
    lines += ['', '## 原始数据与复算', '',
              '- [完整 CSV](audits/vlnverse_triangle_counts_20261130/scene_triangle_counts.csv)：按碰撞面数排序，额外包含顶点数、父节点碰撞 Mesh 数和源路径。',
              '- [原始 JSON](audits/vlnverse_triangle_counts_20261130/scene_triangle_counts.json)：每场景原始统计及读取耗时。',
              '- [汇总 JSON](audits/vlnverse_triangle_counts_20261130/summary.json)。',
              '- [USD 统计脚本](audits/vlnverse_triangle_counts_20261130/count_scene_triangles.py)与[文档生成脚本](audits/vlnverse_triangle_counts_20261130/build_report.py)。', '',
              f'统计使用 4 个 CPU 进程，耗时 {payload["elapsed_s"]:.1f} 秒；未申请 GPU，未修改场景资产或运行中的实验。', '']
    report=REPO/'docs/vlnverse_scene_triangle_counts_20261130_zh.md'
    report.write_text('\n'.join(lines))
    print(report)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
