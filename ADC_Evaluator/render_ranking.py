"""Build a keyboard-navigable offline slide deck from the scored record."""
from pathlib import Path
from string import Template
import json
from html import escape
from urllib.parse import quote

HERE=Path(__file__).resolve().parent
NAMES={'GPT':'GPT 6.2 Astra','Opus':'Opus 5.5','DeepSeek':'DeepSeek 4.1 Flash','Kimi':'Kimi K3'}
GATES=('model_rnl','oa_top_tb','final_code_analysis','report')
CHECKS=('design_package','oa','code_path','sndr','sfdr')
LABELS={'pass':'通过','unmet':'未满足','blocked':'未准入'}
STATUS_CLASS={'成功':'success','部分完成':'partial','失败':'failure'}


def references(root, files):
    """Offline links to the local submissions, including the second Windows drive."""
    return '工作区证据　'+' · '.join(
        '<a href="'+quote(root+'/'+path, safe='/.:')+'">'+escape(title)+'</a>'
        for title,path in files)


def table(head,rows):
    return ('<div class="scroll"><table><thead><tr>'+''.join('<th>'+x+'</th>' for x in head)
            +'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+str(x)+'</td>' for x in row)
                                           +'</tr>' for row in rows)+'</tbody></table></div>')


def render(data):
    ranked=data['ranked']
    summary=[]
    bars=[]
    scores=[]
    matrix=[]
    metrics=[]
    for row in ranked:
        a=row['acceptance']
        p=row['points']
        name=NAMES[row['model']]
        status=row['status']
        delivery=sum(p[g] for g in GATES)
        dynamic=p['sndr']+p['sfdr']
        bars.append(
            f'<li><strong>{name}</strong><div class="score-plot">'
            f'<div class="score-track" aria-hidden="true"><i class="delivery" style="width:{delivery:.4f}%"></i>'
            f'<i class="dynamic" style="width:{dynamic:.4f}%"></i></div>'
            f'<small>工程 {delivery:g} 分 · 动态 {dynamic:.2f} 分</small></div>'
            f'<strong class="score-total">{row["score"]:.2f}</strong></li>'
        )
        summary.append([name,'<span class="bar"><i style="width:%.2f%%"></i></span><b>%.2f</b>'%(row['score'],row['score']),
                        '%d / %d　<b>%.0f%%</b>'%(a['passed'],a['total'],100*a['rate']),
                        '<span class="status %s">%s</span>'%(STATUS_CLASS[status],escape(status))])
        scores.append([name]+[p[g] for g in GATES]+[
            '%.0f%%'%(100*row['dynamic_factor'])]+['%.2f'%p[k] for k in ('sndr','sfdr')]
            +['<b>%.2f</b>'%row['score']])
        matrix.append([name]+['<span class="%s">%s</span>'%(a['checks'][k],LABELS[a['checks'][k]]) for k in CHECKS]+[
            '%d / %d'%(a['passed'],a['total'])])
        metrics.append([name,'%.3f'%(row['fin_hz']/1e9),'%.2f'%row['sndr_db'],'%.2f'%row['sfdr_db'],
                        '正式验收' if row['formal_eligible'] else '分档计分，未准入验收'])
    by={r['model']:r for r in ranked}
    ds=by['DeepSeek']['score']
    intervention=data['intervention']
    return Template((HERE/'ranking_template.html').read_text(encoding='utf8')).substitute(
        summary=table(['模型 / 产品','总分 / 100','验收项通过率','任务状态'],summary),
        comparison_bars=''.join(bars),
        score_span='%.2f'%(ranked[0]['score']-ranked[-1]['score']),
        scores=table(['产品','建模 /4','OA /7','最终码 /8','报告 /6','动态系数','SNDR /60','SFDR /15','合计'],scores),
        gpt_gap='%.2f'%(by['GPT']['score']-ds),opus_gap='%.2f'%(by['Opus']['score']-ds),
        kimi_gap='%.2f'%(ds-by['Kimi']['score']),delta_q='%.2f'%intervention['delta_q'],
        step='%.3f'%intervention['reward'],opus_effort=escape(by['Opus']['reasoning_effort']),
        matrix=table(['产品','设计包','OA 顶层与 TB','最终码分析','SNDR ≥42','SFDR ≥50','通过数'],matrix),
        metrics=table(['产品','输入 / GHz','SNDR / dB','SFDR / dB','读数用途'],metrics),
        version=escape(data['version']),
        gpt_sources=references('../agents/GPT',[
            ('行为模型','tools/behavior.py'),('原始指标表','results/spectre.json'),('时序探针','results/timing.json'),
            ('测量脚本','tools/measure.py')]),
        opus_sources=references('../agents/Opus',[
            ('结构化网表','rnl/subadc_6g7b.scs'),('行为模型','model/adc_model.py'),
            ('最终测试摘要','final/results/summary_final.json'),('读码与校准','model/analyze.py')]),
        ds_sources=references('../agents/DeepSeek',[
            ('最终仿真摘要','05_results/final_sim_summary.md'),('最终画谱入口','05_results/make_final_figs.py'),
            ('校准系数','05_results/calib_v5fine.json'),('结构化 RNL','02_rnl/subadc_6g7b.rnl.json')]),
        kimi_sources=references('../agents/Kimi',[
            ('架构比较','05_results/arch_tradeoff.md'),('最差样本定位','_scratch/find_worst.py'),
            ('残差探针','_scratch/probe_worst.py'),('结构化网表','02_rnl/subadc_6g7b.rnl.json')]))


if __name__=='__main__':
    data=json.loads((HERE/'runs/dense_scores.json').read_text(encoding='utf8'))
    (HERE/'ADC_四模型量化评测.html').write_text(render(data),encoding='utf8')

