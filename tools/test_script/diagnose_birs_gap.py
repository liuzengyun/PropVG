"""Offline v5 intervention/gap diagnosis from an existing audited test cache."""
import argparse
import csv
import json
import os
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR', '/tmp/propvg_matplotlib')
import numpy as np


def distribution(values):
    a = np.asarray(values, dtype=float)
    if not a.size:
        return {'count': 0}
    return dict(count=int(a.size), mean=float(a.mean()), std=float(a.std()),
                median=float(np.median(a)), mean_abs=float(np.abs(a).mean()),
                abs_p90=float(np.quantile(np.abs(a), .9)),
                abs_p99=float(np.quantile(np.abs(a), .99)),
                exact_zero_pct=float(100*np.mean(a == 0)),
                abs_le_1e_6_pct=float(100*np.mean(np.abs(a) <= 1e-6)))


def compare(a, b):
    return 1. if a > b else .5 if a == b else 0.


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('audit')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    source, output = Path(args.audit).resolve(), Path(args.output).resolve()
    if output.exists():
        raise FileExistsError(output)
    meta = json.loads((source/'summary.json').read_text())
    config = meta['configuration']['birs']
    if config['version'] != 'v5':
        raise ValueError('Only audited v5 logit-residual caches supported')
    beta = float(meta['strength'])
    files = sorted((source/'details').glob('*.npz'))
    assert len(files) == meta['samples']
    rows, paired_rows = [], []
    gaps, pos_gaps, neg_gaps, supports, controls, all_pair_wins = [], [], [], [], [], []
    ref_counts = []
    totals = dict(selected=0, eligible=0, correct=0, wrong=0, wrong_reachable=0,
                  wrong_unreachable=0, wrong_reachable_no_eligible_positive=0,
                  wrong_reachable_top1_ineligible=0, eligible_reference_count_mismatches=0)
    for path in files:
        with np.load(path, allow_pickle=False) as z:
            valid = z['valid']; selected = valid & z['output_mask']
            eligible = selected & z['eligible']
            iou = z['ious']; d = z['raw_binding']; a = z['paired']; c = z['null']
            base = z['final_logits'].reshape(-1)-z['delta']
            order = z['crs_order']; pool = order[selected[order]]
            old = int(order[0]); good = bool(iou[old] >= .5)
            positives = pool[iou[pool] >= .5]
            p = pool[eligible[pool] & (iou[pool] >= .5)]
            n = pool[eligible[pool] & (iou[pool] == 0)]
            # Global-bank IDs refer to the original, unpruned decoder queries.
            refs = z['reference_indices'][z['reference_valid']]
            boxes = z['boxes']; target = boxes[pool]; reference = boxes[refs]
            inter = np.maximum(0, np.minimum(target[:,None,2:],reference[None,:,2:])-
                               np.maximum(target[:,None,:2],reference[None,:,:2])).prod(-1)
            legal = (inter == 0) & (pool[:,None] != refs[None,:])
            counts = np.minimum(legal.sum(-1), config.get('neighbour_topk', 8))
            ref_counts.extend(counts.tolist())
            reconstructed = counts >= 2
            # No-null v5: eligible means exactly >=2 local references.
            if not config.get('allow_null', False):
                totals['eligible_reference_count_mismatches'] += int(np.sum(reconstructed != eligible[pool]))
            np.testing.assert_allclose(d[eligible], (a-c)[eligible], rtol=0, atol=0)
            np.testing.assert_allclose(z['delta'], np.float32(beta)*d, rtol=0, atol=0)
            gaps.extend(d[eligible].tolist()); supports.extend(a[eligible].tolist()); controls.extend(c[eligible].tolist())
            pos_gaps.extend(d[p].tolist()); neg_gaps.extend(d[n].tolist())
            totals['selected'] += len(pool); totals['eligible'] += int(eligible.sum())
            totals['correct' if good else 'wrong'] += 1
            if not good:
                totals['wrong_reachable' if len(positives) else 'wrong_unreachable'] += 1
                if len(positives) and not len(p):
                    totals['wrong_reachable_no_eligible_positive'] += 1
                if len(positives) and not eligible[old]:
                    totals['wrong_reachable_top1_ineligible'] += 1
            row = dict(cache_id=path.stem, crs_correct=good, selected=len(pool), eligible=int(eligible.sum()),
                       reference_count_mean=float(counts.mean()), reachable=bool(len(positives)),
                       eligible_positive_count=len(p), eligible_zero_iou_negative_count=len(n),
                       top1_eligible=bool(eligible[old]))
            if len(p) and len(n):
                wins = (d[p,None] > d[n][None]).astype(float)+.5*(d[p,None] == d[n][None])
                all_pair_wins.append(float(wins.mean()))
                pair = dict(cache_id=path.stem, crs_correct=good, positive_query=int(p[0]),
                            negative_query=int(n[0]), positive_drop=float(d[p[0]]),
                            negative_drop=float(d[n[0]]), drop_advantage=float(d[p[0]]-d[n[0]]),
                            pair_win=compare(d[p[0]], d[n[0]]),
                            crs_negative_lead=float(base[n[0]]-base[p[0]]),
                            per_image_pair_win=float(wins.mean()))
                paired_rows.append(pair)
            # Selected representative positive: highest CRS rank, not GT-picked max drop.
            row.update(compare_available=bool(len(p) and eligible[old]),
                       comparison_drop_advantage=float(d[p[0]]-d[old]) if len(p) and eligible[old] else '',
                       comparison_base_gap=float(base[old]-base[p[0]]) if len(p) and eligible[old] else '')
            if good:
                alternatives = pool[eligible[pool] & (iou[pool] < .5)]
                if eligible[old] and len(alternatives):
                    # Highest CRS wrong alternative, including partial-overlap wrong boxes.
                    row['safety_comparable'] = True
                    row['safety_drop_advantage'] = float(d[old]-d[alternatives[0]])
                else:
                    row['safety_comparable'] = False; row['safety_drop_advantage'] = ''
            else:
                row['safety_comparable'] = False; row['safety_drop_advantage'] = ''
            for factor in (1, 10, 50):
                scores = base[pool]+np.float32(beta*factor)*d[pool]
                final = pool[np.argsort(-scores,kind='stable')]
                if factor == 1:
                    np.testing.assert_array_equal(final, z['final_order'])
                row['corrected_x'+str(factor)] = bool(not good and iou[final[0]] >= .5)
                row['harmed_x'+str(factor)] = bool(good and iou[final[0]] < .5)
            # Standalone drop ranking is diagnostic only; no new deployment setting.
            drop_order = pool[np.argsort(-d[pool],kind='stable')]
            row['drop_only_correct'] = bool(iou[drop_order[0]] >= .5)
            rows.append(row)
    assert totals['eligible_reference_count_mismatches'] == 0
    repairs = [r for r in rows if not r['crs_correct'] and r['compare_available']]
    safety = [r for r in rows if r['safety_comparable']]
    pair_summary = {}
    for name, subset in [('all', paired_rows), ('crs_wrong', [r for r in paired_rows if not r['crs_correct']]),
                         ('crs_correct', [r for r in paired_rows if r['crs_correct']])]:
        pair_summary[name] = dict(images=len(subset),
            representative_pair_win_pct=100*float(np.mean([r['pair_win'] for r in subset])) if subset else None,
            all_pairs_image_macro_win_pct=100*float(np.mean([r['per_image_pair_win'] for r in subset])) if subset else None,
            advantage=distribution([r['drop_advantage'] for r in subset]))
    repair_summary = dict(comparable=len(repairs),
        direction_correct=sum(r['comparison_drop_advantage'] > 0 for r in repairs),
        direction_tie=sum(r['comparison_drop_advantage'] == 0 for r in repairs),
        direction_wrong=sum(r['comparison_drop_advantage'] < 0 for r in repairs))
    for factor in (1,10,50):
        repair_summary['pair_can_overtake_x'+str(factor)] = sum(
            beta*factor*r['comparison_drop_advantage'] > r['comparison_base_gap'] for r in repairs)
    repair_summary['crs_logit_gap'] = distribution([r['comparison_base_gap'] for r in repairs])
    repair_summary['beta_times_drop_advantage'] = distribution([beta*r['comparison_drop_advantage'] for r in repairs])
    repair_summary['absolute_correction_to_crs_gap_ratio_median'] = float(np.median([
        abs(beta*r['comparison_drop_advantage'])/r['comparison_base_gap'] for r in repairs
        if r['comparison_base_gap'] > 0])) if repairs else None
    result = dict(source=str(source), checkpoint=meta['checkpoint'], epoch=meta['checkpoint_epoch'],
        samples=len(rows), beta=beta, totals=totals, eligible_selected_pct=100*totals['eligible']/totals['selected'],
        eligible_drop=distribution(gaps), eligible_factual=distribution(supports), eligible_control_mean=distribution(controls),
        positive_drop=distribution(pos_gaps), zero_iou_negative_drop=distribution(neg_gaps),
        reference_count_histogram={str(i):int(np.sum(np.asarray(ref_counts)==i)) for i in range(config.get('neighbour_topk',8)+1)},
        pair_comparisons=pair_summary, repair=repair_summary,
        safety=dict(comparable=len(safety), direction_safe=sum(r['safety_drop_advantage'] > 0 for r in safety),
                    direction_tie=sum(r['safety_drop_advantage'] == 0 for r in safety),
                    direction_unsafe=sum(r['safety_drop_advantage'] < 0 for r in safety)),
        fusion={str(f):dict(corrected=sum(r['corrected_x'+str(f)] for r in rows),
                           harmed=sum(r['harmed_x'+str(f)] for r in rows)) for f in (1,10,50)},
        standalone_drop_top1_pct=100*float(np.mean([r['drop_only_correct'] for r in rows])),
        limitations=['Only averaged control scores cached: cannot compare C1/C2 separately.',
                     'Reference counts reconstructed and checked against eligible; individual geometries/control attention not cached.',
                     'IoU>=0.5 and IoU==0 are offline diagnostic labels, not a change to Hungarian training labels.',
                     'Reference eligibility is structural, not proof of semantic intervention validity.',
                     'Per-image comparisons prevent unrelated scene score offsets from driving conclusions.',
                     'Test analysis is diagnostic, not a selection of new trained hyperparameters.'])
    output.mkdir(parents=True)
    (output/'summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    for name, records in [('per_sample.csv',rows),('positive_negative_pairs.csv',paired_rows)]:
        if records:
            with (output/name).open('w',newline='',encoding='utf-8-sig') as f:
                w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    lines=['# BIRS v5反事实分差离线诊断','',
           f"第{meta['checkpoint_epoch']}轮；test {len(rows)}条；β={beta:.8f}。不训练、不重新推理、不修改模型。",'',
           '## 核心结果','',
           f"所选候选共{totals['selected']}个，其中{totals['eligible']}个可干预（{result['eligible_selected_pct']:.2f}%）。不是参考不足导致大部分候选失效。",
           f"仅有效候选的平均绝对分差={result['eligible_drop']['mean_abs']:.6f}；平均绝对残差={beta*result['eligible_drop']['mean_abs']:.6f}。",'',
           '| 正负比较子集 | 图像数 | 代表正候选分差大于代表明确负候选（平局半分） |',
           '|---|---:|---:|']
    for name,title in [('all','全部可比较图像'),('crs_wrong','原CRS错误'),('crs_correct','原CRS正确')]:
        s=pair_summary[name]
        lines.append(f"| {title} | {s['images']} | {s['representative_pair_win_pct']:.2f}% |")
    lines += ['',
           f"原CRS错误{totals['wrong']}条，正确候选仍在Top-N中{totals['wrong_reachable']}条；没有正确候选{totals['wrong_unreachable']}条。",
           f"直接与原错误Top1比较的{len(repairs)}条中，分差方向正确{repair_summary['direction_correct']}条、错误{repair_summary['direction_wrong']}条、平局{repair_summary['direction_tie']}条。",
           f"原CRS正确且可做安全比较的{len(safety)}条中，方向保留正确候选{result['safety']['direction_safe']}条，倾向高分错误候选{result['safety']['direction_unsafe']}条。",'',
           '## 口径与完整结果','',
           '正确候选IoU≥0.5，明确负候选IoU=0；只统计实际eligible候选，候选不重复加权到图像比较中。',
           '正负代表对分别取该图原CRS最高分的有效正/负候选，不按GT挑分差最大者。',
           '纠错比较使用最高CRS有效正候选与原Top1；只超过原Top1不保证超过所有其他候选。','',
           '完整统计如下；分差分布以候选计，配对胜率以图像计。','',
           '```json',json.dumps(result,ensure_ascii=False,indent=2),'```','']
    (output/'report.md').write_text('\n'.join(lines),encoding='utf-8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(15,4),constrained_layout=True)
    bins=np.linspace(min(pos_gaps+neg_gaps),max(pos_gaps+neg_gaps),65)
    axes[0].hist(pos_gaps,bins=bins,density=True,histtype='step',label='IoU >= 0.5')
    axes[0].hist(neg_gaps,bins=bins,density=True,histtype='step',label='IoU = 0')
    axes[0].set_xlabel('Factual - mean control (eligible only)');axes[0].set_ylabel('Density');axes[0].legend()
    axes[1].hist([r['drop_advantage'] for r in paired_rows],bins=55,color='steelblue')
    axes[1].axvline(0,color='black',ls='--');axes[1].set_xlabel('Positive drop - hard-negative drop');axes[1].set_ylabel('Images')
    axes[2].bar(['Repair +','Repair -','Safety +','Safety -'],
                [repair_summary['direction_correct'],repair_summary['direction_wrong'],
                 result['safety']['direction_safe'],result['safety']['direction_unsafe']],color=['seagreen','salmon','seagreen','salmon'])
    axes[2].set_ylabel('Comparable images');axes[2].tick_params(axis='x',rotation=20)
    fig.savefig(output/'gap_diagnosis.png',dpi=180);plt.close(fig)
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
