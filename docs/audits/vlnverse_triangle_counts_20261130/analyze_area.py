"""Relate source collision triangles to available room-polygon area metadata."""
import csv
import json
import math
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent


def correlation(a, b):
    am, bm = mean(a), mean(b)
    return sum((x-am)*(y-bm) for x,y in zip(a,b)) / math.sqrt(
        sum((x-am)**2 for x in a)*sum((y-bm)**2 for y in b))


def ranks(values):
    result = [0]*len(values)
    order = sorted(range(len(values)), key=values.__getitem__)
    begin = 0
    while begin < len(values):
        end = begin+1
        while end < len(values) and values[order[end]] == values[order[begin]]:
            end += 1
        for index in range(begin,end):
            result[order[index]] = (begin+end-1)/2
        begin = end
    return result


def main():
    scenes = json.loads((HERE/'scene_triangle_counts.json').read_text())['rows']
    rows, missing = [], []
    for scene in scenes:
        path = Path('/mnt/data2/yangfeihong/vlnverse_scenes')/scene['scene']/'rooms.json'
        if not path.is_file():
            missing.append(scene['scene'])
            continue
        area = 0.
        for room in json.loads(path.read_text()):
            points = room.get('polygon', [])
            if len(points) >= 3:
                area += abs(sum(a[0]*b[1]-a[1]*b[0]
                                for a,b in zip(points,points[1:]+points[:1])))/2
        if area <= 0:
            raise ValueError('Nonpositive room polygon area: '+scene['scene'])
        rows.append(dict(scene=scene['scene'], room_polygon_area_m2=area,
                         collision_triangles=scene['collision_triangles'],
                         triangles_per_m2=scene['collision_triangles']/area))
    area = [r['room_polygon_area_m2'] for r in rows]
    triangles = [r['collision_triangles'] for r in rows]
    pearson = correlation(area,triangles)
    spearman = correlation(ranks(area),ranks(triangles))
    result = dict(area_definition='Sum of absolute rooms.json XY polygon shoelace areas; no polygon union or cadastral-area claim.',
                  available_scenes=len(rows), missing_scenes=missing,
                  pearson=pearson, spearman=spearman,
                  univariate_linear_r_squared=pearson**2, rows=rows)
    (HERE/'area_relationship.json').write_text(json.dumps(result, indent=2))
    with (HERE/'area_relationship.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lookup = {row['scene']:row for row in rows}
    examples = ['kujiale_0293','kujiale_0062','kujiale_0194','kujiale_0195']
    section = ['## 与场景面积的关系', '',
               f'在全部 262 个场景中，**{len(rows)} 个**有 `rooms.json`；另外 **{len(missing)} 个**缺少该文件，本节不推算其面积。面积口径为各房间 XY 轮廓的鞋带公式面积之和，单位平方米；未做多边形并集，不代表产权建筑面积，也不使用导航栅格外接矩形代替房间面积。', '',
               f'- 面积与碰撞三角面数的 Pearson 相关系数：**{pearson:.3f}**。',
               f'- Spearman 秩相关系数：**{spearman:.3f}**。',
               f'- 两者呈中等正相关；仅用面积做带截距的一元线性拟合，样本内 R² 为 **{pearson**2:.3f}**。这不表示其余差异全部由“精细程度”单独造成，物件数量、种类和建模方式也有影响。', '',
               '| 场景 | 房间轮廓面积（m²） | 碰撞三角面 | 每平方米碰撞面数 |',
               '|---|---:|---:|---:|']
    for name in examples:
        row = lookup[name]
        section.append(f'| {name} | {row["room_polygon_area_m2"]:.2f} | {row["collision_triangles"]:,} | {row["triangles_per_m2"]:,.0f} |')
    ratio = lookup['kujiale_0293']['collision_triangles']/lookup['kujiale_0062']['collision_triangles']
    section += ['', f'`0293` 与 `0062` 面积相差不到 1%，碰撞面数却相差 **{ratio:.1f} 倍**；`0194` 面积小于 `0195`，面数却高约 **{lookup["kujiale_0194"]["collision_triangles"]/lookup["kujiale_0195"]["collision_triangles"]:.2f} 倍**。因此不能单凭面积判断场景的几何或显存负担。', '',
                '[面积与面数明细 CSV](audits/vlnverse_triangle_counts_20261130/area_relationship.csv) · [相关性原始 JSON](audits/vlnverse_triangle_counts_20261130/area_relationship.json) · [分析脚本](audits/vlnverse_triangle_counts_20261130/analyze_area.py)', '',
                '此统计检验的是有面积元数据的 176 个场景，不能无条件推广为全部 262 个场景的精确相关性；三角面密度也不是显存的线性换算系数。', '']
    report = HERE.parents[1]/'vlnverse_scene_triangle_counts_20261130_zh.md'
    text = report.read_text()
    start = text.find('## 与场景面积的关系')
    end = text.index('## 原始数据与复算')
    if start >= 0:
        text = text[:start]+text[end:]
    text = text.replace('## 原始数据与复算', '\n'.join(section)+'\n## 原始数据与复算')
    report.write_text(text)
    print(json.dumps({key:value for key,value in result.items() if key not in ('rows','missing_scenes')},ensure_ascii=False))


if __name__ == '__main__':
    main()
