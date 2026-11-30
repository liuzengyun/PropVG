"""Render BASE Top-1 with CURRENT BIRS geometry retrieval, never random text attention.

First extract an archived BASE with visualize_decoder_clusters.py --stage extract.
This CPU-only stage reuses production retrieval methods, not a duplicate algorithm.
"""
import argparse
import csv
import hashlib
import html
import json
import math
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
import warnings

warnings.filterwarnings('ignore')
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from propvg.models.heads.binding_residual import BindingInteractionResidualScoring, pairwise_iou
from propvg.models.heads.binding_residual_v5 import LocalBindingResidualScoring

FONT = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
COLORS = ['#00c9e8','#ffbd26','#ae76ff','#ef73c3','#58d9a3','#ff8752','#72a8ff','#cee45b']

def font(size):
    return ImageFont.truetype(FONT,size)

def wrap(draw,text,width,size=23):
    lines,line=[],''
    for word in text.split():
        new=(line+' '+word).strip()
        if line and draw.textlength(new,font=font(size))>width:
            lines.append(line);line=word
        else:line=new
    return lines+[line]

def retrieve(raw,classes,features,scores,meta,policy):
    """Match v6/v5 selection validity, confidence, suppression, distance and ties."""
    boxes,box_valid = BindingInteractionResidualScoring.clipped_boxes(raw[None],[meta])
    valid = box_valid.clone()
    valid &= torch.isfinite(features[None]).all(-1) & torch.isfinite(scores[None])
    ids=valid[0].nonzero(as_tuple=True)[0]
    # Same CPU probability argsort as the standard BASE box evaluator.
    top=int(ids[scores[ids].cpu().argsort(descending=True)[0]])
    ref_valid=box_valid & torch.isfinite(features[None]).all(-1)
    bank,keep,picked,conf=BindingInteractionResidualScoring.select_references(policy,boxes,classes[None],ref_valid)
    legal=keep[:,None] & (bank[:,None]!=top)
    threshold = getattr(policy,'confidence_threshold',None)
    if threshold is not None:
        legal &= conf[:,None] > threshold
    aspect=boxes.new_tensor([[meta['img_shape'][1]/min(meta['img_shape'][:2]),meta['img_shape'][0]/min(meta['img_shape'][:2])]])
    local,mask,distance=LocalBindingResidualScoring.select_local_references(policy,boxes[:,top:top+1],picked,legal,aspect)
    refs=bank[:,None].expand(-1,1,-1).gather(-1,local)[mask].tolist()
    assert top not in refs
    assert not len(refs) or bool((pairwise_iou(boxes[:,top:top+1],boxes[:,refs])==0).all())
    return top,refs,distance[mask].tolist(),bank[keep].tolist(),conf[keep].tolist()

def render(record,output):
    image=Image.open(record['filename']).convert('RGB')
    width=1600
    probe=ImageDraw.Draw(Image.new('RGB',(width,1)))
    lines=wrap(probe,record['expression'],width-44)
    header=98+30*len(lines)
    view_h=620
    page=Image.new('RGB',(width,header+view_h+140),'#f5f7fa')
    draw=ImageDraw.Draw(page)
    limit=record.get('reference_limit',8)
    threshold=record.get('confidence_threshold')
    suffix='' if threshold is None else f' | det > {threshold:g}'
    draw.text((20,12),f"Test #{record['index']:04d} | Top-1 q{record['top1_query']} | references={len(record['references'])} / max {limit}"+suffix,font=font(27),fill='#162436')
    for i,line in enumerate(lines):draw.text((20,52+30*i),line,font=font(23),fill='#162436')
    draw.text((20,header-30),'Red: CRS Top-1 | Green: refer GT (drawing only) | Other colors: nearest legal references',font=font(19),fill='#273d50')
    boxes=np.asarray(record['boxes'])
    top=record['top1_query'];refs=record['references'];gt=np.asarray(record['gt_box']).reshape(4)
    relevant=np.concatenate((boxes[[top]+refs],gt[None]))
    lo=relevant[:,:2].min(0);hi=relevant[:,2:].max(0)
    margin=np.maximum((hi-lo)*.15,35)
    crop=(max(0,math.floor(lo[0]-margin[0])),max(0,math.floor(lo[1]-margin[1])),min(image.width,math.ceil(hi[0]+margin[0])),min(image.height,math.ceil(hi[1]+margin[1])))
    for col,window in enumerate(((0,0,image.width,image.height),crop)):
        view=image.crop(window)
        scale=min(790/view.width,(view_h-32)/view.height)
        size=(max(1,round(view.width*scale)),max(1,round(view.height*scale)))
        view=view.resize(size,Image.Resampling.LANCZOS);pen=ImageDraw.Draw(view)
        def xy(box):return (np.asarray(box)-np.array([window[0],window[1]]*2))*np.array([size[0]/(window[2]-window[0]),size[1]/(window[3]-window[1])]*2)
        tc=xy(boxes[top]).reshape(2,2).mean(0)
        for k,r in enumerate(refs):
            rc=xy(boxes[r]).reshape(2,2).mean(0)
            pen.line((tuple(tc),tuple(rc)),fill=COLORS[k],width=2)
        annotations=[(gt,'GT','#00c46b'),(boxes[top],f'Top1 q{top}','#ff3434')]+[(boxes[r],f'R{k+1} q{r}',COLORS[k]) for k,r in enumerate(refs)]
        for box,label,color in annotations:
            b=xy(box);pen.rectangle(tuple(b),outline=color,width=3)
            x=max(0,min(float(b[0]),size[0]-pen.textlength(label,font=font(16))-8))
            y=max(0,min(float(b[1])-21,size[1]-22))
            pen.rectangle((x,y,x+pen.textlength(label,font=font(16))+6,y+21),fill='#142130')
            pen.text((x+3,y),label,font=font(16),fill=color)
        page.paste(view,(col*800+(800-size[0])//2,header+30))
        draw.text((col*800+20,header+2),'Full image' if col==0 else 'Top-1 and reference neighborhood',font=font(19),fill='#162436')
    y=header+view_h+7
    draw.text((20,y),f"Top1 CRS={record['top1_score']:.5f} | IoU(GT)={record['top1_iou']:.3f} | deduplicated foreground bank={len(record['bank'])}",font=font(21),fill='#162436')
    for k,r in enumerate(refs):
        col=k%4;row=k//4
        draw.text((20+400*col,y+33+row*30),f"R{k+1}: det={record['foreground'][r]:.3f}  d={record['distances'][k]:.3f}",font=font(19),fill=COLORS[k])
    page.save(output,quality=93)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cache')
    parser.add_argument('--output',required=True)
    parser.add_argument('--neighbours',type=int,default=8)
    parser.add_argument('--confidence-threshold',type=float,default=None)
    parser.add_argument('--no-html',action='store_true',help='Write JPG files and contact sheets only, no webpage')
    args=parser.parse_args()
    if not 1 <= args.neighbours <= len(COLORS):parser.error('neighbours must be between 1 and 8')
    if args.confidence_threshold is not None and not 0 <= args.confidence_threshold <= 1:
        parser.error('confidence-threshold must be within [0,1]')
    torch.set_num_threads(2)
    source=Path(args.cache).resolve();out=Path(args.output).resolve()
    out.mkdir(parents=True,exist_ok=False);(out/'images').mkdir()
    metadata=json.loads((source/'metadata.json').read_text())
    if metadata['split']!='test':raise ValueError('Expected test cache')
    records=json.loads((source/'samples.json').read_text())
    policy=SimpleNamespace(reference_topk=64,duplicate_iou=.8,neighbour_topk=args.neighbours,
                           confidence_threshold=args.confidence_threshold)
    results=[];rows=[]
    for record in records:
        with np.load(source/record['cache']) as arrays:
            arrays={k:arrays[k].copy() for k in arrays.files}
        meta={'img_shape':record['img_shape']}
        raw=torch.from_numpy(arrays['normalized_boxes']);classes=torch.from_numpy(arrays['class_logits'])
        features=torch.from_numpy(arrays['features']);scores=torch.from_numpy(arrays['crs_scores'])
        top,refs,dist,bank,conf=retrieve(raw,classes,features,scores,meta,policy)
        result=dict(record,top1_query=top,references=refs,distances=dist,bank=bank,
                    boxes=arrays['boxes_xyxy'].tolist(),foreground=arrays['foreground'].tolist(),
                    reference_limit=args.neighbours,confidence_threshold=args.confidence_threshold,
                    top1_score=float(scores[top]),top1_iou=float(arrays['ious'][top]))
        assert len(refs)<=args.neighbours
        if args.confidence_threshold is not None:
            assert all(result['foreground'][r]>args.confidence_threshold for r in refs)
        result['visualization']=f"images/{record['index']:04d}.jpg"
        render(result,out/result['visualization']);results.append(result)
        rows.append(dict(index=record['index'],top1_query=top,top1_score=float(scores[top]),top1_iou=result['top1_iou'],
                         reference_count=len(refs),bank_count=len(bank),reference_query_ids=' '.join(map(str,refs)),expression=record['expression']))
    histogram=dict(sorted(Counter(len(r['references']) for r in results).items()))
    report=dict(samples=len(results),reference_count_histogram=histogram,
                mean_reference_count=float(np.mean([len(r['references']) for r in results])),
                top1_accuracy=100*float(np.mean([r['top1_iou']>=.5 for r in results])),
                cache_metadata=metadata,policy=vars(policy),
                current_selector_sha256={name:hashlib.sha256((ROOT/'propvg/models/heads'/name).read_bytes()).hexdigest()
                                         for name in ('binding_residual.py','binding_residual_v5.py')},
                learned_text_filter=False,gt_usage='drawing and offline IoU only')
    (out/'summary.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    (out/'samples.json').write_text(json.dumps(results,ensure_ascii=False,indent=2))
    with (out/'per_sample.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    gallery=['<!doctype html><meta charset="utf-8"><title>BASE Top1 references</title><style>body{background:#18212b;color:white;font-family:sans-serif}img{width:100%;max-width:1600px}article{margin:24px 0}</style>',
             '<h1>BASE Test Top-1: current geometry reference pool</h1>',
             f'<p>Top64 detector → NMS IoU≥0.8 → exclude self / any target overlap → confidence &gt; {args.confidence_threshold} → nearest at most {args.neighbours}. No learned text filtering in BASE.</p>']
    for result in results:
        gallery.append(f'<article><h3>#{result["index"]} | {len(result["references"])} references</h3><p>{html.escape(result["expression"])}</p><a href="{result["visualization"]}"><img loading="lazy" src="{result["visualization"]}"></a></article>')
    if not args.no_html:
        (out/'index.html').write_text('\n'.join(gallery))
    for start in range(0,len(results),25):
        part=results[start:start+25];sheet=Image.new('RGB',(1600,math.ceil(len(part)/4)*250),'white')
        for k,r in enumerate(part):
            image=Image.open(out/r['visualization']);image.thumbnail((398,248))
            sheet.paste(image,((k%4)*400,(k//4)*250))
        sheet.save(out/f'contact_sheet_{start//25+1:02d}.jpg',quality=91)
    (out/'README.md').write_text('# BASE Top-1 参考池可视化\n\n测试集均匀随机抽取100条，无GT/预测质量筛选。红色为Top1，绿色为GT，其他颜色为参考，右侧为局部放大。\n\n'
        f'调用生产检索函数：检测Top64后IoU≥0.8去重、不回填，排除自身和与Top1正面积重叠的框，再过滤检测置信度≤{args.confidence_threshold}的框（None表示不过滤），最后按中心距离选最近最多{args.neighbours}个。参考之间允许IoU<0.8的重叠。\n\n'
        f'数量上限{args.neighbours}，不足不补齐；没有距离半径阈值。BASE不含训练后的BIRS，不能提供有意义的文本稀疏选择权重，本次不使用随机网络冒充该结果。只是离线筛选可视化，不修改训练代码或配置。\n\n'
        f'实际数量分布：{histogram}；平均{report["mean_reference_count"]:.2f}。\n\n'
        'VSCode直接打开images中的100张JPG；contact_sheet为每25条一张总览。完整坐标/query编号/检测分见samples.json，简表见per_sample.csv。当前源码与归档checkpoint来源见summary.json。\n')
    print(json.dumps({k:report[k] for k in ('samples','reference_count_histogram','mean_reference_count','top1_accuracy')},indent=2),flush=True)
    print(out if args.no_html else out/'index.html',flush=True)

if __name__=='__main__':main()
