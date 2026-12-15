"""Portable analytical notebook in HTML and Markdown, built from output files."""
from html import escape
from pathlib import Path
import base64,json
import numpy as np
import pandas as pd

CSS="""
*{box-sizing:border-box}body{margin:0;color:#15324a;font:16px/1.75 'Microsoft YaHei','PingFang SC',Arial,sans-serif}
main,nav div{max-width:1110px;margin:auto;padding:0 32px}main{padding-bottom:70px}
nav{border-bottom:1px solid #d2e1e7;background:#fff;position:sticky;top:0;z-index:2}
nav div{display:flex;align-items:center;gap:26px;overflow:auto;white-space:nowrap;height:52px;font-size:14px}
nav b{margin-right:auto;color:#007e73;letter-spacing:.1em}a{color:#1a598d;text-decoration:none}
h1{font-size:clamp(26px,4vw,39px);margin:46px 0 10px;line-height:1.25;letter-spacing:.01em}
p{margin:10px 0;max-width:59em}h2{font-size:24px;margin:50px 0 19px;border-top:1px solid #bed2db;padding-top:23px;scroll-margin-top:56px}
h3{margin:30px 0 9px;font-size:17px}figure{margin:24px 0 30px;text-align:center}img{width:100%;max-width:990px;display:block;margin:auto}
small,figcaption{color:#547084;font-size:13px;display:block;line-height:1.6}figcaption{margin-top:3px}
aside{background:#f0f8f8;border-left:4px solid #008276;padding:14px 21px;margin:18px 0}
.scroll{overflow:auto;margin:0 0 9px}table{width:100%;border-collapse:collapse;white-space:nowrap;font-size:14px;
font-variant-numeric:tabular-nums;border-top:2px solid #193c51;border-bottom:2px solid #193c51}
th,td{padding:7px 10px;text-align:right}th{border-bottom:1px solid #3f596d;color:#1e5060}
td:first-child,th:first-child{text-align:left}tbody tr:nth-child(even){background:#f3f7f9}
tbody tr:hover{background:#e0f1ef}section{display:grid;grid-template-columns:repeat(4,1fr);gap:18px;margin:26px 0 20px}
section div{border-top:2px solid #008276;padding-top:9px}section strong{display:block;font-size:28px;font-variant-numeric:tabular-nums}
@media(max-width:700px){main,nav div{padding:0 16px}section{grid-template-columns:1fr 1fr}section strong{font-size:24px}nav div{gap:14px}}
@media print{nav{display:none}figure,.scroll,aside{break-inside:avoid}h2,h3{break-after:avoid}main{padding:0}body{font-size:11pt}table{font-size:8pt}th,td{padding:4px}img{max-height:71vh;object-fit:contain}}
"""

def generate(out,titles,files):
    read=lambda n:pd.read_csv(out/(n+'.csv'))
    obj=lambda n:json.loads((out/(n+'.json')).read_text(encoding='utf8'))
    audit,env,case,valid=map(obj,['data_audit','environment','case_study','validation'])
    a=audit['totals']
    main=read('main_results_summary').set_index('model')
    rows=read('main_results_per_machine')
    tab=read('threshold_ablation').set_index(['model','rule'])
    hr=read('root_cause_summary').set_index(['model','metric'])
    intervals=read('root_cause_intervals')
    bench=read('scalability_benchmark').merge(read('latency_percentiles'),on=['model','workers'])
    win=read('sensitivity_window')
    diag=obj('random_diagnostic')
    name='云服务器多维监控时序异常检测实验记录'
    html=['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">',
          '<title>'+name+'</title><style>'+CSS+'</style><body><nav><div><b>SMD / 实验记录</b>']
    sections=['设计','数据','主结果','阈值与窗口','性能与案例','复核']
    html+= [f'<a href="#s{i}">{t}</a>' for i,t in enumerate(sections,1)]
    html+=['</div></nav><main><h1>'+name+'</h1>']
    md=['# '+name]
    def header(i,t):
        md.append(f'## {i}　{t}')
        html.append(f'<h2 id="s{i}">{i:02d}　{t}</h2>')
    def para(t,tag='p'):
        md.append(('> ' if tag=='aside' else '')+t)
        html.append(f'<{tag}>{escape(t)}</{tag}>')
    def table(title,columns,data,source):
        html.append('<h3>'+title+'</h3><div class="scroll"><table><thead><tr>'+
                    ''.join('<th>'+escape(c)+'</th>' for c in columns)+'</tr></thead><tbody>')
        lines=[' | '.join(columns),' | '.join([':---']+['---:']*(len(columns)-1))]
        for row in data:
            assert len(row)==len(columns)
            html.append('<tr>'+''.join('<td>'+escape(str(v))+'</td>' for v in row)+'</tr>')
            lines.append(' | '.join(str(v) for v in row))
        html.append('</tbody></table></div>')
        md.extend(['### '+title,'\n'.join('| '+l+' |' for l in lines)])
        para('来源　'+source,'small')
    def figure(i):
        file='figures/'+files[i-1]+'.png'
        cn,en=titles[i-1]
        caption=f'图 {i}　{cn}　/　{en}'
        img=base64.b64encode((out/file).read_bytes()).decode()
        md.append(f'![{cn}]({file})\n\n{caption}')
        html.append(f'<figure><img loading="lazy" alt="{cn}" src="data:image/png;base64,{img}"><figcaption>{caption}</figcaption></figure>')
    def val(v):return f'{v:.4f}'
    def pct(v):return f'{v:.2%}'
    def pm(r,k):return val(r[k+'_macro'])+' ± '+val(r[k+'_sd'])
    def label(m):return {'Conv1D':'Conv1D-AE','RollingZ':'Rolling Z'}.get(m,m)
    para(f"{out.name}　·　{env['cpu']}　·　按机器独立训练和校准　·　主实验 W = 30，POT q = 0.001",'small')
    best=main.raw_f1_macro.idxmax()
    top=main.ap_macro.idxmax()
    micro=main.raw_f1_micro.idxmax()
    cards=[('测试记录',f"{a['test']:,}"),('异常点占比',pct(a['rate'])),
           (label(best)+' / 宏平均 Raw F1',val(main.loc[best].raw_f1_macro)),
           (label(top)+' / 宏平均 AP',val(main.loc[top].ap_macro))]
    html.append('<section>'+''.join(f'<div><small>{t}</small><strong>{v}</strong></div>' for t,v in cards)+'</section>')
    para(f"按每台机器等权计算，{label(best)} 的逐点 F1 最高（{val(main.loc[best].raw_f1_macro)}），{label(top)} 的平均精度 AP 最高（{val(main.loc[top].ap_macro)}）。合并各台机器的混淆计数后，{label(micro)} 的微平均逐点 F1 最高（{val(main.loc[micro].raw_f1_micro)}）。三种比较回答的问题不同。",'aside')
    para(f"随机基线从 Raw F1 {val(diag['raw_macro'])} 升到 PA-F1 {val(diag['pa_macro'])}。点调整会把一次命中扩展到整段，因此主比较保留未经调整的结果。")
    header(1,'模型和实验设计')
    para('同一台机器的训练文件按时间切分。前 80% 用于训练，后 20% 用于拟合阈值。校准与测试窗口均可回看之前的记录。阈值在测试期固定，POT 在这里按机器校准，没有在线更新。')
    figure(1)
    table('表 1　模型配置与主要计算量 / Model settings',
        ['方法','得分或输入','参数','主要时间量级','模型或工作空间'],[
        ['Random','均匀随机得分','按机器分配种子','O(T)','O(1)'],
        ['Rolling Z','历史中位数、MAD，偏差的 L2 范数','W = 30','O(TWD)','O(BWD)'],
        ['PCA','重构均方误差','累计方差 95%，最多 37 维','O(TD²) 拟合，O(TDk) 评分','O(Dk) 权重'],
        ['iForest','当前值、历史均值和标准差','100 棵树，每棵 256 条','O(TL log ψ) 评分','O(Lψ) 树结构'],
        ['Conv1D-AE','窗口末点重构均方误差','38 → 32 → 16 → 32 → 38','O(NWC²) 每轮','O(BWC + C²)'],
        ['USAD','两路整窗重构误差各占 0.5','隐藏层 64，瓶颈 16','O(NWDH) 每轮','O(WDH + BWD)']],
        'src/models.py。T 为时间步数，W 为窗口长，D 为维数，B 为批量，k 为主成分数，L 为树数，ψ 为每棵树样本数，N 为训练窗口数，C、H 为通道与隐藏层宽度。空间列不含输入和输出。')
    header(2,'数据审计和运行环境')
    data=[]
    for g in ['1','2','3','合计']:
        ms=[v for m,v in audit['machines'].items() if g=='合计' or m.split('-')[1]==g]
        total=lambda k:sum(v[k] for v in ms)
        data.append([g,len(ms),f"{total('train'):,}",f"{total('test'):,}",f"{total('positives'):,}",
                     pct(total('positives')/total('test')),total('events'),total('constants_fit')])
    table('表 2　SMD 分组统计 / Data audit',['组','机器','训练行','测试行','异常点','异常率','事件','常量列合计'],data,
        'NetManAIOps / ServerMachineDataset，data_audit.json。常量列以各机器拟合段标准差小于 1e-8 判定，保留全部 38 维。')
    para(f"共 {a['rows']:,} 行，包含 {a['rows']*38:,} 个标量。官方文件附 MIT 许可。逐点事件与解释区间各有 {a['events']} 段，其中 {len(audit['interval_differences'])} 台机器的边界或数量不一致。检测按逐点标签计算，维度定位按解释文件独立计算。")
    figure(2)
    pkg=env['packages']
    table('表 3　环境及复现参数 / Execution settings',['项目','记录'],[
        ['CPU 与内存',f"{env['cpu']}，{env['physical_cores']} 核，{env['logical_cpus']} 线程，{env['ram_bytes']/2**30:.2f} GiB"],
        ['系统与 Python',env['os']+'，Python '+env['python'].split()[0]],
        ['依赖','，'.join(k+' '+pkg[k] for k in ['numpy','scipy','torch','scikit-learn'])],
        ['主实验',f"{env['workers']} 进程，每进程 1 线程，种子 42，训练窗口步长 5，推理步长 1"],
        ['神经网络',f"Adam，学习率 0.001，{env['epochs']} 轮，批量 256，CPU，按时序训练"],
        ['校准',f"拟合 {a['fit']:,} 行，校准 {a['cal']:,} 行，初始分位数 98%，风险参数 0.001"]],
        'environment.json、data_audit.json、src/models.py。系统版本沿用 Python 检测结果。')
    header(3,'检测、排序与维度定位')
    table('表 4a　POT 主实验，机器等权均值 ± 样本标准差 / Macro results',
          ['方法','AP','ROC-AUC','Raw F1','PA%50','PA%20','PA-F1'],
          [[label(m)]+[pm(r,k) for k in ['ap','auc','raw_f1','pa50','pa20','pa_f1']] for m,r in main.iterrows()],
          'main_results_summary.csv。AP 采用平均精度定义。命中率达到 50% 或 20% 后补全该异常段，未达标保留逐点预测。PA 命中一次即补全。')
    figure(3)
    random=read('pa_tests').query("model=='Random'").iloc[0]
    para(f"随机基线的宏平均 AP 为 {val(diag['ap_macro'])}，宏平均异常率为 {pct(diag['prevalence_macro'])}。固定每台机器的告警数后，随机预测的期望 Raw F1 为 {val(diag['expected_raw'])}。观察值 {val(diag['raw_macro'])} 落在该期望附近，未达到原方案预设的 0.04–0.08。")
    para(f"按机器重采样 10,000 次，随机基线 PA-F1 与 Raw F1 的平均差为 {val(random.mean_gap)}，95% 区间为 [{val(random.boot_lo)}, {val(random.boot_hi)}]。差值按定义非负，区间用于描述幅度。")
    table('表 4b　微平均与逐机平均耗时 / Micro results and runtime',
          ['方法','AP','ROC-AUC','Raw F1','PA%50','PA%20','PA-F1','训练秒/台','推理秒/台'],
          [[label(m)]+[val(r[k+'_micro']) for k in ['ap','auc','raw_f1','pa50','pa20','pa_f1']]+[val(r.train_s_mean),val(r.infer_s_mean)] for m,r in main.iterrows()],
          'main_results_summary.csv。微平均 AP、AUC 直接拼接不同机器的原始得分，受分值尺度影响。F1 按机器完成段处理后再合并计数。')
    figure(4)
    data=[]
    for m,r in main.iterrows():
        hit=lambda k:val(hr.loc[(m,k),'macro']) if m in hr.index.get_level_values(0) else '—'
        data.append([label(m)]+[val(r[k+'_macro']) for k in ['precision','recall','event_recall','fpr']]+[hit('hit100'),hit('hit150')])
    table('表 4c　告警与维度定位宏平均 / Alerts and dimension coverage',
          ['方法','精确率','召回率','事件召回率','误报率','Hit@100%','Hit@150%'],data,
          'main_results_summary.csv、root_cause_summary.csv。事件内任一点命中即计入事件召回。无逐维误差的方法用破折号标识。')
    saturated=int((intervals[intervals.model=='PCA'].k>=25).sum())
    para(f"维度定位按区间内逐维平均误差排序。真实维度数 k 达到 25 时，向上取整的 1.5k 已覆盖全部 38 维。共有 {saturated} 个解释区间满足此条件。定位分数表示标注维度的覆盖率，不能证明故障因果关系。")
    header(4,'阈值、窗口长度与平滑')
    data=[]
    for m in main.index:
        z=tab.loc[m]
        data.append([label(m)]+[val(z.loc[k,'raw_f1_macro']) for k in ['sigma3','q99','pot0.001','oracle']]+
                    [pct(z.loc[k,'fpr_macro']) for k in ['sigma3','q99','pot0.001']])
    table('表 5a　阈值对照的宏平均 / Threshold comparison',
          ['方法','3σ F1','Q99 F1','POT F1','Oracle F1','3σ 误报率','Q99 误报率','POT 误报率'],data,
          'threshold_ablation.csv。前四个数值列均为 Raw F1。Oracle 对测试标签遍历所有不同得分，只给出事后上界。')
    i=tab.loc['iForest']
    para(f"iForest 的 POT 与 3σ 宏平均 Raw F1 分别为 {val(i.loc['pot0.001'].raw_f1_macro)} 和 {val(i.loc['sigma3'].raw_f1_macro)}，误报率分别为 {pct(i.loc['pot0.001'].fpr_macro)} 和 {pct(i.loc['sigma3'].fpr_macro)}。校准风险参数 q 不保证测试误报率等于 q。")
    p=read('paired_threshold_tests').query("model=='iForest' and ref=='sigma3'").iloc[0]
    para(f"与 3σ 相比，iForest 使用 POT 时有 {int(p.greater)} 台机器 Raw F1 更高，{int(p.lower)} 台更低。双侧配对符号检验经 12 项 Holm 校正后 p = {val(p.holm_p)}，没有显示一致的提升。")
    figure(5)
    wc=win[win.model=='Conv1D'].set_index('window')
    para(f"第 1 组 8 台机器上，Conv1D-AE 的窗口从 10 扩到 100，单机平均推理时间从 {wc.loc[10].infer_s:.3f} 秒增至 {wc.loc[100].infer_s:.3f} 秒，AP 从 {val(wc.loc[10].ap)} 变为 {val(wc.loc[100].ap)}。该网络仅用末点误差，末点只依赖最后 6 个输入。更长窗口仍影响训练损失及权重。")
    figure(6)
    header(5,'并行吞吐、延迟与故障片段')
    table('表 5b　并行回放的三轮中位数 / Replay performance',
          ['方法','进程','总秒数','行/秒','加速比','P50 毫秒','P95 毫秒','P99 毫秒'],
          [[label(r.model),r.workers,val(r.seconds),f'{r.rows_s:,.0f}',f'{r.speedup:.2f}×',val(r.p50_ms),val(r.p95_ms),val(r.p99_ms)] for r in bench.itertuples()],
          'scalability_benchmark.csv、latency_percentiles.csv。每轮全量回放 1,416,825 行，独立采样 28 × 64 个单窗口。')
    para('吞吐量计时含进程间分发、读取缓存数组及权重、输入检查、窗口构造与批量评分，不含进程启动、训练、原始文本转换和联网。单窗口只计推理。NumPy 仅计算卷积末点所需的中间值，主实验采用 PyTorch 整窗推理，两者耗时不可直接混用。')
    for m,sub in bench.groupby('model',sort=False):
        r=sub.loc[sub.rows_s.idxmax()]
        para(f"{label(m)} 在 {int(r.workers)} 个进程时吞吐量最高，达到 {r.rows_s:,.0f} 行/秒，较单进程加速 {r.speedup:.2f} 倍。此时单窗口 P99 为 {r.p99_ms:.4f} 毫秒。")
    figure(7)
    ep=obj('case_study_machine_1_1')
    d=ep[1]
    para(f"machine-1-1 第二段故障覆盖 [{case['start']}, {case['stop']}) 共 {case['stop']-case['start']} 步。PCA 命中 {d['models']['PCA']['hit_points']} 步，Conv1D-AE 命中 {d['models']['Conv1D']['hit_points']} 步。两者都在第一步告警，后续覆盖不完整。此段有 {d['k']} 个标注维度，Hit@150% 必然为 1。")
    d=ep[2]
    para(f"同一台机器的第三段故障 [{d['start']}, {d['stop']}) 只标注了 {d['k']} 维。PCA 与 Conv1D-AE 的 Hit@100% 分别为 {val(d['models']['PCA']['hit100'])} 和 {val(d['models']['Conv1D']['hit100'])}。全部 8 段的排序与命中情况见 case_study_machine_1_1.json。")
    header(6,'复核记录与适用范围')
    para(f"112 个文件通过固定清单校验。对 {valid['threshold_rows']} 行阈值结果独立复算逐点 F1，最大误差为 {valid['max_raw_f1_error']:.2g}。首台机器按相同种子重跑，得分最大误差为 {max(obj('repeat_errors').values()):.2g}。并行测试与原校准、测试得分的最大绝对差为 {max(valid['max_inference_error'].values()):.3g}。")
    para('原方案中随机 Raw F1 预期区间不成立。sanity_checks.json 的随机基线项采用给定告警数的期望值，并检查 AP 与异常率及点调整变化。原假设的实际判定保留在 random_diagnostic.json。','aside')
    para('适用范围限于本次 SMD 数据、随机种子和本机批量回放。未测网络、消息队列或跨节点容错，不能据此推算可保障的在线服务器数量。窗口实验只覆盖第 1 组，敏感性对照使用测试指标作描述，未回写主配置。')
    para('本次使用 OpenAI Codex 辅助实现、调试并在本机运行实验、生成统计表和图形。此记录供复跑与检查，未代替课程要求的作者独立实验和核验。')
    source='https://github.com/NetManAIOps/OmniAnomaly/tree/'+audit['commit']+'/ServerMachineDataset'
    md.append('[SMD 数据与许可]('+source+') · [独立检查](validation.json) · [逐机结果](main_results_per_machine.csv) · [复现说明](../../README.md)')
    html.append(f'<a href="{source}">SMD 数据与许可</a>　<a href="validation.json">独立检查</a>　<a href="main_results_per_machine.csv">逐机结果</a>　<a href="../../README.md">复现说明</a></main></body></html>')
    (out/'REPORT.md').write_text('\n\n'.join(md)+'\n',encoding='utf8')
    (out/'REPORT.html').write_text('\n'.join(html),encoding='utf8')
