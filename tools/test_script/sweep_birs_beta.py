"""Offline fixed-checkpoint beta sensitivity, NOT unbiased test-set selection.

Reuse audited BIRS v5 query caches: z_final = z_CRS + beta * raw_binding.
GT is consulted only after ranking, for metrics and exploratory selection.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import warnings
import os

os.environ.setdefault('MPLCONFIGDIR','/tmp/propvg_matplotlib')
warnings.filterwarnings('ignore')
import numpy as np


def rank_prefix(base,drop,pool,beta):
    if beta==0:
        return pool.copy()
    delta=np.float32(beta)*drop[pool]
    if not np.any(delta!=0):
        return pool.copy()
    final=base[pool]+delta
    return pool[np.argsort(-final,kind='stable')]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('audit',help='Split folder containing summary.json and details/*.npz')
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    source=Path(args.audit).resolve();output=Path(args.output).resolve()
    if output.exists():raise FileExistsError(output)
    metadata=json.loads((source/'summary.json').read_text())
    if metadata.get('configuration',{}).get('birs',{}).get('version')!='v5':
        raise ValueError('This tool verifies v5 logit residual caches only')
    original_beta=float(metadata['strength'])
    factors=[0,.5,1,2,3,5,8,10,15,20,30,50,100,200,500]
    betas=sorted(set([original_beta*factor for factor in factors]+np.arange(.05,2.001,.05).tolist()))
    files=sorted((source/'details').glob('*.npz'))
    if len(files)!=metadata['samples']:raise ValueError('Incomplete query cache')
    records=[];roundtrip_error=0.;checks=0
    for path in files:
        with np.load(path,allow_pickle=False) as z:
            mask=z['valid'].astype(bool)&z['output_mask'].astype(bool)
            before=z['crs_order'].copy();pool=before[mask[before]]
            final=z['final_logits'].reshape(-1).copy();delta=z['delta'].reshape(-1).copy()
            base=final-delta;drop=z['raw_binding'].reshape(-1).copy()
            iou=z['ious'].copy();cached_order=z['final_order'].copy()
        if not len(pool):raise ValueError('Unexpected empty candidate pool')
        np.testing.assert_allclose(delta,np.float32(original_beta)*drop,rtol=0,atol=0)
        rebuilt=base+delta
        roundtrip_error=max(roundtrip_error,float(np.max(np.abs(rebuilt-final))))
        order=rank_prefix(base,drop,pool,original_beta)
        np.testing.assert_array_equal(order,cached_order)
        checks+=1
        records.append(dict(id=path.stem,base=base,drop=drop,pool=pool,iou=iou,before=before))
    baseline=np.asarray([[r['iou'][r['before'][0]]>=.5,np.any(r['iou'][r['before'][:5]]>=.5),r['iou'][r['before'][0]]]
                         for r in records],dtype=float)
    baseline_metrics=dict(zip(('top1','top5','miou'),(100*baseline.mean(0)).tolist()))
    for key in baseline_metrics:np.testing.assert_allclose(baseline_metrics[key],metadata['crs'][key],rtol=0,atol=1e-8)
    rows=[];best_orders=None;best_top1=-1
    for beta in betas:
        old_good=baseline[:,0].astype(bool);good=[];good5=[];ious=[];changed=0;orders=[]
        for r in records:
            order=rank_prefix(r['base'],r['drop'],r['pool'],beta)
            good.append(r['iou'][order[0]]>=.5);good5.append(np.any(r['iou'][order[:5]]>=.5))
            ious.append(float(r['iou'][order[0]]));changed+=int(order[0]!=r['before'][0]);orders.append(order)
        good=np.asarray(good);good5=np.asarray(good5)
        corrected=int((~old_good&good).sum());harmed=int((old_good&~good).sum())
        row=dict(multiplier=beta/original_beta,beta=beta,top1=100*float(good.mean()),
                 top5=100*float(good5.mean()),miou=100*float(np.mean(ious)),corrected=corrected,
                 harmed=harmed,net=corrected-harmed,rank_changed=changed,
                 top5_corrected=int((~baseline[:,1].astype(bool)&good5).sum()),
                 top5_harmed=int((baseline[:,1].astype(bool)&~good5).sum()))
        assert abs(row['top1']-baseline_metrics['top1']-100*row['net']/len(records))<1e-8
        if beta==original_beta:
            for key in ('top1','top5','miou'):np.testing.assert_allclose(row[key],metadata['final'][key],rtol=0,atol=1e-8)
            assert corrected==metadata['corrected'] and harmed==metadata['harmed']
        if row['top1']>best_top1:
            best_top1=row['top1'];best_orders=orders
        rows.append(row)
    # Smallest beta wins ties; this is exploratory TEST selection, not a reportable validation choice.
    best=max(rows,key=lambda row:(row['top1'],-row['beta']))
    output.mkdir(parents=True)
    with (output/'beta_sweep.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    samples=[]
    for r,order in zip(records,best_orders):
        old,new=int(r['before'][0]),int(order[0]);a=bool(r['iou'][old]>=.5);b=bool(r['iou'][new]>=.5)
        samples.append(dict(cache_id=r['id'],crs_query=old,new_query=new,crs_iou=float(r['iou'][old]),
                            new_iou=float(r['iou'][new]),corrected=not a and b,harmed=a and not b))
    with (output/'best_exploratory_per_sample.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(samples[0]));writer.writeheader();writer.writerows(samples)
    result=dict(source=str(source),checkpoint=metadata['checkpoint'],checkpoint_epoch=metadata['checkpoint_epoch'],
                split=metadata['split'],samples=len(records),original_beta=original_beta,crs=baseline_metrics,
                original=next(row for row in rows if row['beta']==original_beta),
                best_exploratory_test_setting=best,settings=len(rows),
                no_model_inference=True,no_training=True,
                cache_reproduction_checks=checks,max_float32_base_roundtrip_error=roundtrip_error,
                audit_summary_sha256=hashlib.sha256((source/'summary.json').read_bytes()).hexdigest(),
                warning='TEST sensitivity analysis: beta chosen on test is test-set tuning, not unbiased evaluation. Validate on val before formal use.',
                ranking='same fixed adaptive candidate prefix; GT-free beta * factual-control drop added to recovered CRS logits; stable ties')
    (output/'summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    lines=['# 固定v5模型的β敏感性分析（测试集探索，不能作为无偏正式结果）','',
           f"样本{len(records)}，checkpoint第{metadata['checkpoint_epoch']}轮，原β={original_beta:.8f}。",
           '固定所有网络参数、参考、候选前缀与事实/对照分数，仅修改logit残差系数；复用全部缓存，不重跑模型。',
           f'原β下全部{checks}条候选顺序、整体指标及改对改错数与既有审计一致。',
           'CRS logit由cached_final−cached_delta以float32恢复，其他β为缓存级重评分；没有重训或改变参考规则。','',
           '| 倍数 | β | Top1 | Top5 | mIoU | 改对 | 改错 | 净变化 |',
           '|---:|---:|---:|---:|---:|---:|---:|---:|']
    for factor in factors:
        row=min(rows,key=lambda r:abs(r['multiplier']-factor))
        lines.append('| {multiplier:g} | {beta:.6f} | {top1:.4f} | {top5:.4f} | {miou:.4f} | {corrected} | {harmed} | {net:+d} |'.format(**row))
    lines+=['',f"本次{len(rows)}个设置中最高Top1对应：β={best['beta']:.6f}（{best['multiplier']:.3f}倍），Top1={best['top1']:.4f}%，净变化{best['net']:+d}条。",
            '这是用测试集标签挑选的探索性设置，不能宣称是泛化最优权重。正式选择应另用val，之后锁定β测试；超出2的β也超过原训练参数上界，仅作敏感性分析。',
            '0倍为原CRS基线（Top5不受至少5个候选的前缀截断影响），改对改错均相对同一模型的原CRS。',
            '完整细网格见beta_sweep.csv；beta_sensitivity.png是静态图片，可在VSCode打开。']
    (output/'report.md').write_text('\n'.join(lines)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    x=np.asarray([row['beta'] for row in rows])
    fig,axes=plt.subplots(1,2,figsize=(13,4.5),constrained_layout=True)
    for key,label in (('top1','Top-1'),('top5','Top-5'),('miou','box mIoU')):
        axes[0].plot(x,[r[key] for r in rows],marker='.',label=label)
    axes[0].set_ylabel('Metric (%)');axes[0].legend()
    for key,label in (('corrected','Corrected'),('harmed','Harmed'),('net','Net')):
        axes[1].plot(x,[r[key] for r in rows],marker='.',label=label)
    axes[1].axhline(0,color='gray',linewidth=.7);axes[1].set_ylabel('Samples vs original CRS');axes[1].legend()
    for ax in axes:
        ax.set_xscale('symlog',linthresh=.1);ax.set_xlabel('Beta (logit residual strength)');ax.grid(alpha=.2)
        ax.axvline(original_beta,color='gray',linestyle='--',linewidth=.8)
    fig.suptitle('Fixed v5 checkpoint: exploratory TEST beta sensitivity (N=4723)')
    fig.savefig(output/'beta_sensitivity.png',dpi=180);plt.close(fig)
    print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)
    print(output/'report.md',flush=True)


if __name__=='__main__':main()
