"""Compare factual/control/drop discrimination on identical cached v5 candidates."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.stats import rankdata


def corr(a,b):
    a=np.asarray(a,dtype=float);b=np.asarray(b,dtype=float)
    a=a-a.mean();b=b-b.mean();den=np.linalg.norm(a)*np.linalg.norm(b)
    return float(a@b/den) if den>0 else None


def win(a,b):
    return float(a>b)+.5*float(a==b)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('audit');p.add_argument('--output',required=True)
    args=p.parse_args();source=Path(args.audit).resolve();out=Path(args.output).resolve()
    if out.exists():raise FileExistsError(out)
    meta=json.loads((source/'summary.json').read_text())
    names=('crs','factual','control','drop')
    pairs={s:{k:[] for k in names} for s in ('all','crs_correct','crs_wrong')}
    macro={s:{k:[] for k in names} for s in ('all','crs_correct','crs_wrong')}
    outcomes={k:[] for k in names};repairs={k:[] for k in names};safety={k:[] for k in names}
    similarity={k:[] for k in ('factual_control_pearson','factual_control_spearman',
                               'factual_crs_spearman','control_crs_spearman','drop_crs_spearman',
                               'factual_std','control_std','drop_std','std_drop_over_factual')}
    aggregates={k:[] for k in names}
    top_matches={k:0 for k in ('factual_control','factual_crs','control_crs','drop_crs')}
    count=0;available=0;oldgoodcount=0
    for path in sorted((source/'details').glob('*.npz')):
        with np.load(path,allow_pickle=False) as z:
            iou=z['ious'];valid=z['valid'] & z['output_mask'];eligible=valid & z['eligible']
            order=z['crs_order'];pool=order[eligible[order]]
            old=int(order[0]);good=bool(iou[old]>=.5);oldgoodcount+=good;count+=1
            scores=dict(crs=z['final_logits'].reshape(-1)-z['delta'],factual=z['paired'],
                        control=z['null'],drop=z['raw_binding'])
            positive=pool[iou[pool]>=.5];negative=pool[iou[pool]==0]
            if len(positive) and len(negative):
                for k,v in scores.items():
                    w=win(v[positive[0]],v[negative[0]])
                    aw=(v[positive,None]>v[negative][None]).astype(float)+.5*(v[positive,None]==v[negative][None])
                    for subset in ('all','crs_correct' if good else 'crs_wrong'):
                        pairs[subset][k].append(w);macro[subset][k].append(float(aw.mean()))
            if len(positive) and eligible[old] and not good:
                for k,v in scores.items():repairs[k].append(win(v[positive[0]],v[old]))
            wrong=pool[iou[pool]<.5]
            if good and eligible[old] and len(wrong):
                for k,v in scores.items():safety[k].append(win(v[old],v[wrong[0]]))
            if not len(pool):continue
            available+=1;tops={}
            for k,v in scores.items():
                ranked=pool[np.argsort(-v[pool],kind='stable')];tops[k]=int(ranked[0])
                outcomes[k].append([iou[ranked[0]]>=.5,np.any(iou[ranked[:5]]>=.5),float(iou[ranked[0]])])
                aggregates[k].extend(v[pool].astype(float).tolist())
            for key in top_matches:
                a,b=key.split('_');top_matches[key]+=tops[a]==tops[b]
            if len(pool)>1:
                a,b=scores['factual'][pool],scores['control'][pool]
                c=scores['crs'][pool];d=scores['drop'][pool]
                values=dict(factual_control_pearson=corr(a,b),factual_control_spearman=corr(rankdata(a),rankdata(b)),
                            factual_crs_spearman=corr(rankdata(a),rankdata(c)),
                            control_crs_spearman=corr(rankdata(b),rankdata(c)),
                            drop_crs_spearman=corr(rankdata(d),rankdata(c)),
                            factual_std=float(np.std(a)),control_std=float(np.std(b)),drop_std=float(np.std(d)),
                            std_drop_over_factual=float(np.std(d)/np.std(a)) if np.std(a)>0 else None)
                for k,v in values.items():
                    if v is not None:similarity[k].append(v)
    assert count==meta['samples']
    def summarize(data):
        return {k:dict(images=len(v),win_pct=100*float(np.mean(v)) if v else None) for k,v in data.items()}
    result=dict(source=str(source),epoch=meta['checkpoint_epoch'],samples=count,eligible_nonempty_images=available,
                original_crs_top1=100*oldgoodcount/count,
                pair_win={s:summarize(pairs[s]) for s in pairs},all_pairs_macro_win={s:summarize(macro[s]) for s in macro},
                repair_direction=summarize(repairs),safety_direction=summarize(safety),
                eligible_only_ranking={k:dict(zip(('top1','top5','miou'),(100*np.mean(v,axis=0)).tolist())) for k,v in outcomes.items()},
                top1_agreement_pct={k:100*v/available for k,v in top_matches.items()},
                within_image_similarity={k:dict(images=len(v),mean=float(np.mean(v)),median=float(np.median(v))) for k,v in similarity.items()},
                pooled_supports={k:dict(mean=float(np.mean(v)),std=float(np.std(v))) for k,v in aggregates.items()},
                limitations=['Factual/control absolute scores were not directly trained as standalone grounding logits.',
                             'Control is the mean of two controls: per-control sensitivity or cancellation cannot be inferred.',
                             'Eligible-only ranking uses exactly the same candidate pool for all four scores; not original deployment ranking.',
                             'Correlations measured per image, not across unrelated scene offsets.',
                             'Cached observations cannot establish network capacity limits or causal semantic validity.'])
    out.mkdir(parents=True);(out/'summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    labels=dict(crs='原CRS',factual='真实支持A',control='打乱支持均值C',drop='分差A-C')
    lines=['# 真实支持、打乱支持和分差：同候选公平比较','',
           f"epoch {meta['checkpoint_epoch']}，test {count}条；复用缓存，不训练、不推理。",'',
           '## 同图正负代表候选的区分能力','',
           '每图取原CRS排名最高的有效正确候选（IoU≥0.5）和明确错误候选（IoU=0）；胜率平局计半。',
           '| 分数 | 全部 | 原CRS正确 | 原CRS错误 |','|---|---:|---:|---:|']
    for k in names:
        row=[f"{result['pair_win'][s][k]['win_pct']:.2f}% (N={result['pair_win'][s][k]['images']})" for s in ('all','crs_correct','crs_wrong')]
        lines.append('| '+labels[k]+' | '+' | '.join(row)+' |')
    lines+=['','## 只用该分数排序（共同eligible集合，非正式部署指标）','',
            '| 分数 | Top1 | Top5 | mIoU |','|---|---:|---:|---:|']
    for k in names:
        r=result['eligible_only_ranking'][k]
        lines.append(f"| {labels[k]} | {r['top1']:.2f} | {r['top5']:.2f} | {r['miou']:.2f} |")
    lines+=['','## 结论边界','',
            'A/C在当前训练中只通过差值参与最终监督，没有独立定位BCE，不能把A单独排序差直接归因于网络容量不足。',
            'A、C高度一致且差值没有区分力，支持当前干预/训练没有提取可靠关系判别信号；不能证明任何关系网络都做不到。','',
            '```json',json.dumps(result,ensure_ascii=False,indent=2),'```','']
    (out/'report.md').write_text('\n'.join(lines),encoding='utf-8');print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
