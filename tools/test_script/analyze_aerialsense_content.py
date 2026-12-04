"""Read cached subset predictions and visualize source-specific failure cases.

No model inference, edits to input images, external models or label changes.
Selection is deterministic, stratified by outcome, unique images per source.
"""
import argparse
import collections
import json
import math
from pathlib import Path
import re

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


def lines(draw,text,width,size):
    font=ImageFont.truetype(FONT,size)
    result=[];line=""
    for word in text.split():
        candidate=(line+" "+word).strip()
        if line and draw.textlength(candidate,font=font)>width:
            result.append(line);line=word
        else:line=candidate
    return result+[line]


def render(row,image_root,destination):
    with Image.open(image_root/row["filename"]) as handle:image=handle.convert("RGB")
    boxes=[row["gt_bbox_xyxy"],row["top5_boxes_xyxy"][0]]
    labels=["GT","Top-1"]
    colors=["#00e079","#ff4444"]
    best=int(np.argmax(row["top5_ious"]))
    if best>0:
        boxes.append(row["top5_boxes_xyxy"][best]);labels.append("Top-"+str(best+1));colors.append("#249cff")
    width=1200;overview_h=round(width*image.height/image.width)
    probe=ImageDraw.Draw(Image.new("RGB",(width,1)))
    text_lines=lines(probe,row["caption"],width-40,23)
    header=104+30*len(text_lines)
    page=Image.new("RGB",(width,header+overview_h+340),"#f3f5f8")
    draw=ImageDraw.Draw(page)
    draw.text((18,10),"{} | sample #{} | Top-1 IoU={:.3f} | {}".format(
        row["source"],row["sample_id"],row["top1_iou"],row["selection_stratum"]),font=ImageFont.truetype(FONT,24),fill="#182534")
    for i,text in enumerate(text_lines):draw.text((18,45+30*i),text,font=ImageFont.truetype(FONT,23),fill="#182534")
    draw.text((18,header-32),"GT=green | Top-1=red | best-overlap Top-2..5=blue (diagnostic GT-selected)",font=ImageFont.truetype(FONT,19),fill="#182534")
    view=image.resize((width,overview_h),Image.Resampling.LANCZOS)
    pen=ImageDraw.Draw(view);scale=np.array([width/image.width,overview_h/image.height]*2)
    for box,label,color in zip(boxes,labels,colors):
        b=np.asarray(box)*scale;pen.rectangle(tuple(b),outline=color,width=3)
        x=min(max(0,b[0]),width-100);y=max(0,b[1]-25)
        pen.rectangle((x,y,x+90,y+24),fill="#101820");pen.text((x+3,y+1),label,font=ImageFont.truetype(FONT,19),fill=color)
    page.paste(view,(0,header))
    # Individual local crops expose appearance, without moving any box in the overview.
    for k,(box,label,color) in enumerate(zip(boxes,labels,colors)):
        x1,y1,x2,y2=box;side=max(x2-x1,y2-y1)*2
        side=max(side,64);cx=(x1+x2)/2;cy=(y1+y2)/2
        crop=(max(0,math.floor(cx-side/2)),max(0,math.floor(cy-side/2)),
              min(image.width,math.ceil(cx+side/2)),min(image.height,math.ceil(cy+side/2)))
        detail=image.crop(crop);detail.thumbnail((380,285),Image.Resampling.LANCZOS)
        pen=ImageDraw.Draw(detail)
        s=np.asarray([detail.width/(crop[2]-crop[0]),detail.height/(crop[3]-crop[1])]*2)
        pen.rectangle(tuple((np.asarray(box)-[crop[0],crop[1],crop[0],crop[1]])*s),outline=color,width=3)
        x=k*400;top=header+overview_h
        draw.text((x+10,top+8),label+" local crop",font=ImageFont.truetype(FONT,22),fill="#182534")
        page.paste(detail,(x+(400-detail.width)//2,top+43))
    page.save(destination,quality=93)


def pick(rows,source):
    candidates=[r for r in rows if r["source"]==source]
    chosen=[];used=set()
    for name,count,predicate in [
        ("Top-1 wrong / Top-5 correct",6,lambda r:not r["top1_correct"] and r["top5_correct"]),
        ("Top-5 wrong",2,lambda r:not r["top5_correct"]),
        ("Top-1 correct",2,lambda r:r["top1_correct"])]:
        pool=[];seen=set(used)
        for row in candidates:
            if predicate(row) and row["filename"] not in seen:pool.append(row);seen.add(row["filename"])
        ids=np.linspace(0,len(pool)-1,min(count,len(pool)),dtype=int) if pool else []
        for i in ids:
            row=dict(pool[i],selection_stratum=name);chosen.append(row);used.add(row["filename"])
    return chosen


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("analysis")
    parser.add_argument("--output",required=True)
    parser.add_argument("--data-root",default="data/AerialSense")
    args=parser.parse_args()
    source=Path(args.analysis);output=Path(args.output);data=Path(args.data_root)
    if output.exists():raise FileExistsError(output)
    rows=[json.loads(x) for x in (source/"samples.jsonl").read_text().splitlines() if x.strip()]
    image_meta={}
    for path in (data/"question").glob("visual_grounding_*.json"):
        row=json.loads(path.read_text());match=re.match(r"visual_grounding_(\d+)",path.stem)
        key="visual_grounding_"+match.group(1)+".jpg";value=(row["dataset"],row["old_image_name"])
        if key in image_meta and image_meta[key]!=value:raise ValueError("Conflicting image origin")
        image_meta[key]=value
    lighting={}
    for split in ("train","test"):
        count=collections.Counter()
        for line in (data/"annotation"/("vg_"+split+"_odvg_source75.jsonl")).read_text().splitlines():
            ann=json.loads(line);origin,old=image_meta[ann["filename"]]
            if origin=="CODrone":
                tags=re.split(r"[_\s]+",Path(old).stem.lower())
                label="night" if "night" in tags else "day" if "day" in tags else "unknown"
                count[label]+=1
        lighting[split]=dict(count)
    stats={}
    for s in sorted({r["source"] for r in rows}):
        group=[r for r in rows if r["source"]==s]
        with_clause=[r for r in group if re.search(r"\bwith\b",r["caption"],re.I)]
        stats[s]=dict(samples=len(group),images=len({r["filename"] for r in group}),
                      mean_tokens=float(np.mean([r["tokens_before_truncation"] for r in group])),
                      median_resized_short_side=float(np.median([r["resized_target_short_side"] for r in group])),
                      targets_below_16px=sum(r["resized_target_short_side"]<16 for r in group),
                      explicit_with_clause=len(with_clause),
                      with_clause_top1=100*np.mean([r["top1_correct"] for r in with_clause]) if with_clause else None,
                      size_strata={size:dict(n=len(g),top1=100*np.mean([r["top1_correct"] for r in g]))
                          for size in ("<16 px","16-32 px","32-64 px",">=64 px")
                          if (g:=[r for r in group if r["size_bin"]==size])})
    selected=pick(rows,"CODrone")+pick(rows,"AerialVG")
    # Two correct VisDrone controls, evenly distributed over distinct images.
    control=[r for r in pick(rows,"VisDrone") if r["selection_stratum"]=="Top-1 correct"]
    selected+=control
    output.mkdir(parents=True);(output/"images").mkdir()
    for row in selected:
        name="{}_{:04d}.jpg".format(row["source"],row["sample_id"])
        render(row,data/"images",output/"images"/name);row["visualization"]="images/"+name
    (output/"selected_samples.json").write_text(json.dumps(selected,ensure_ascii=False,indent=2))
    result=dict(cached_analysis=str(source),CODrone_lighting_from_original_filenames=lighting,source_statistics=stats,
                selection="Per source: 6 Top1-wrong/Top5-right, 2 Top5-wrong, 2 Top1-right; uniform within unique-image cached order; VisDrone correct controls",
                visualization_samples=len(selected),reran_model=False)
    (output/"content_statistics.json").write_text(json.dumps(result,ensure_ascii=False,indent=2))
    for s in ("CODrone","AerialVG","VisDrone"):
        subset=[r for r in selected if r["source"]==s]
        if not subset:continue
        sheet=Image.new("RGB",(1600,math.ceil(len(subset)/2)*500),"white")
        for i,row in enumerate(subset):
            with Image.open(output/row["visualization"]) as im:
                im.thumbnail((790,470));sheet.paste(im,((i%2)*800+(800-im.width)//2,(i//2)*500+25))
        sheet.save(output/(s+"_contact_sheet.jpg"),quality=92)
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=="__main__":main()
