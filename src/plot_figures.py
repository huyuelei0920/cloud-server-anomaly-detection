"""Rebuild all displays from recorded measurements, with no model training."""
from pathlib import Path
import json,os
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt, font_manager
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch
from matplotlib.ticker import PercentFormatter,MaxNLocator
from matplotlib.colors import LogNorm
import numpy as np
import pandas as pd

ink='#142E46'; muted='#536D81'; blue='#275BA7'; teal='#008276'; orange='#BC511A'
purple='#7950A2'; pale='#CEE0ED'; grey='#7B91A1'
COL=[grey,orange,blue,teal,purple,'#A83B5E']
names=['Random','RollingZ','PCA','iForest','Conv1D','USAD']
labels=['Random','Rolling Z','PCA','iForest','Conv1D-AE','USAD']
titles=[
 ('按机器划分的训练、校准和评估流程','Training, calibration and evaluation by machine'),
 ('监控样本量、异常率和事件长度','Record counts, anomaly rates and event lengths'),
 ('评估规则对模型得分的影响','Detection performance by evaluation protocol'),
 ('排序精度与推理耗时','Ranking quality and inference time'),
 ('四种阈值下的逐点 F1 和误报率','Point-wise F1 and false positive rates by threshold'),
 ('窗口长度、尾部风险和平滑系数','Window size, tail risk and smoothing'),
 ('并行扩展性与单机异常案例','Parallel scaling and a machine-level case study')]
files=['01_pipeline','02_distribution','03_metrics','04_tradeoff','05_thresholds','06_sensitivity','07_scaling_case']

def configure():
    fonts={f.name for f in font_manager.fontManager.ttflist}
    font=next((s for s in ['Microsoft YaHei','SimHei','Noto Sans CJK SC','Source Han Sans CN'] if s in fonts),None)
    if not font:
        raise ValueError('Install a CJK font, e.g. Microsoft YaHei')
    plt.rcParams.update({'font.family':font,'font.size':11,'axes.unicode_minus':False,
        'legend.frameon':False,'axes.spines.top':False,'axes.spines.right':False,
        'axes.spines.left':False,'axes.edgecolor':pale,'axes.labelcolor':muted,
        'axes.titleweight':'bold','axes.titlelocation':'left','axes.titlepad':13,
        'text.color':ink,'xtick.color':muted,'ytick.color':muted,
        'xtick.major.size':0,'ytick.major.size':0,'lines.linewidth':2.1,
        'axes.axisbelow':True,'grid.color':'#DFE8EF','grid.linewidth':.8})

def grid(a,title=None):
    a.grid(axis='y')
    if title: a.set_title(title,fontsize=12)

def save(fig,out,i,note):
    fig.text(.065,.958,titles[i-1][0],fontsize=17,weight='bold',va='top')
    fig.text(.95,.95,f'SMD    /    {i:02d}',fontsize=11,ha='right',va='top',color=teal,weight='bold')
    fig.text(.065,.028,note,fontsize=9.3,color=muted,va='bottom')
    fig.savefig(out/'figures'/(files[i-1]+'.png'),dpi=300,facecolor='white')
    plt.close(fig)

def flow(out,audit):
    fig=plt.figure(figsize=(11,5.4))
    ax=fig.add_axes([.035,.105,.93,.72]);ax.set(xlim=(0,100),ylim=(0,45));ax.axis('off')
    def box(x,y,w,h,title,txt,c=blue):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.3,rounding_size=1.2',
                                   facecolor=c+'0D',edgecolor=c+'70',linewidth=1))
        ax.text(x+1.6,y+h-2.3,title,color=c,fontsize=12.2,weight='bold',va='top')
        ax.text(x+1.6,y+h-6.4,txt,fontsize=10.3,va='top',linespacing=1.55)
    def arrow(x,y,X,Y):
        ax.add_patch(FancyArrowPatch((x,y),(X,Y),arrowstyle='-|>',mutation_scale=13,
                                     color=muted,linewidth=1.35))
    t=audit['totals']
    box(1,27,20,16,'01   数据审计',f"{t['machines']} 台服务器，38 维\n{t['rows']:,} 条记录\n校验哈希及区间边界")
    box(26,27,22,16,'02   训练段',f"训练文件前 80%\n{t['fit']:,} 条，按时序拟合\n5 种模型 + 随机基线")
    box(53,27,20,16,'03   校准段',f"训练文件后 20%\n{t['cal']:,} 条，拟合阈值\n3σ、Q99、POT")
    box(78,27,21,16,'04   测试段',f"{t['test']:,} 条独立评分\n固定权重与阈值\n保留逐点原始得分")
    for x in (21,48,73): arrow(x+.3,35,x+4.7,35)
    box(1,2,29,16,'并行基准','已拟合权重，回放训练与测试序列\n1、2、4、8、16 进程，各重复 3 轮\n分别计时批量吞吐和单窗口推理',teal)
    box(35,2,29,16,'评估与定位','以逐点标签计算 F1、AP 和事件召回\n以解释区间计算维度命中率\n按机器宏平均及全局微平均',teal)
    box(69,2,30,16,'事后诊断','仅此环节用测试标签寻找最佳阈值\nOracle 用作逐机 F1 上界\n不得用于拟合、调参或部署',orange)
    arrow(28,26.7,23,18.3);arrow(81,26.7,57,18.3);arrow(89,26.7,89,18.3)
    save(fig,out,1,'来源  SMD 文件审计与实验配置。每台机器独立训练，推理只使用当前和历史观测。')

def distribution(out,audit):
    ms=list(audit['machines'].values()); ids=[m.replace('machine-','') for m in audit['machines']]
    fig,(a,b)=plt.subplots(1,2,figsize=(12,5.65),gridspec_kw={'width_ratios':[2.1,1]})
    fig.subplots_adjust(left=.067,right=.963,bottom=.23,top=.755,wspace=.37)
    x=np.arange(28)
    bars=a.bar(x,[(m['test']+m['train'])/10000 for m in ms],color='#ACC8E6',width=.78,label='记录数')
    a.set_ylim(0,6.6);a.set_xticks(x,ids,rotation=90,fontsize=8.7);a.set_xlim(-.8,27.8)
    a.set_ylabel('训练与测试记录合计（万条）')
    for i in (7.5,16.5):a.axvline(i,color=grey,ls=':',lw=1.2)
    r=a.twinx();r.plot(x,[100*m['rate'] for m in ms],color=orange,marker='o',ms=4,lw=1.7)
    r.set_ylim(bottom=0);r.yaxis.set_major_formatter(PercentFormatter(100,0))
    r.tick_params(axis='y',colors=orange)
    a.set_title('A   各台机器的记录数（柱）与测试异常率（线）',fontsize=12)
    dur=np.concatenate([m['durations'] for m in ms])
    bins=np.array([1,5,10,25,50,100,250,500,1000,100000])
    hist=np.histogram(dur,bins)[0]
    bt=b.bar(np.arange(len(hist)),hist,color=teal)
    b.bar_label(bt,padding=3,fontsize=9)
    b.set_xticks(range(9),['1–4','5–9','10–24','25–49','50–99','100–249','250–499','500–999','≥1000'],rotation=45,ha='right',fontsize=9)
    b.set_ylim(0,hist.max()*1.2)
    b.set_ylabel('事件数');grid(b,'B   持续时间（采样步）')
    save(fig,out,2,f'来源  SMD · data_audit.json     /     每段连续正标签计为一次事件。共 {len(dur)} 段，中位长度 {np.median(dur):.0f} 步，最长 {max(dur)} 步。')

def protocols(out,main):
    fig,a=plt.subplots(figsize=(11.2,5.7))
    fig.subplots_adjust(left=.073,right=.963,top=.735,bottom=.18)
    x=np.arange(len(names))
    for j,(k,l,c) in enumerate(zip(['raw_f1','pa50','pa20','pa_f1','ap'],
               ['Raw F1','PA%50 F1','PA%20 F1','PA-F1','AP'],[blue,'#80ABCC',teal,orange,purple])):
        v=main[k+'_macro']
        rect=a.bar(x+(j-2)*.157,v,.147,color=c,label=l)
        if j in (0,3,4):
            a.bar_label(rect,fmt='%.3f',fontsize=8.4,rotation=90,padding=4,color=c)
    a.set_xticks(x,labels);a.set_ylim(0,.75);a.set_xlim(-.55,5.55)
    a.set_ylabel('28 台机器的宏平均');grid(a)
    a.legend(ncol=5,loc='lower left',bbox_to_anchor=(0,1),borderaxespad=0)
    save(fig,out,3,'来源  SMD · main_results_summary.csv     /     F1 采用 POT（q = 0.001）。AP 为平均精度，与阈值无关。')

def tradeoff(out,main):
    fig,a=plt.subplots(figsize=(10,5.7))
    fig.subplots_adjust(left=.10,right=.955,top=.81,bottom=.22)
    for i,(_,r) in enumerate(main.iterrows()):
        x=r.infer_s_mean*1000;y=r.ap_macro
        size=70+480*np.sqrt(r.train_s_mean/main.train_s_mean.max())
        a.scatter(x,y,s=size,color=COL[i],edgecolor='white',lw=1.4,zorder=3)
        off=[(10,9),(-2,22),(9,6),(-12,6),(-12,-17),(-28,-17)][i]
        a.annotate(labels[i],(x,y),xytext=off,textcoords='offset points',
                   ha='right' if i in (3,4,5) else 'left',color=COL[i],weight='bold')
    a.set_xscale('log');a.set_xlim(.075,3000);a.set_ylim(0,.515)
    grid(a);a.set_ylabel('宏平均 AP');a.set_xlabel('每台机器的平均测试推理耗时（毫秒，对数轴）',labelpad=8)
    save(fig,out,4,'来源  SMD · 主实验逐机计时。气泡越大，平均训练用时越长。推理计时不含训练、校准与计算指标。')

def thresholds(out,tab):
    fig,axes=plt.subplots(2,1,figsize=(10.8,7.5))
    fig.subplots_adjust(left=.08,right=.955,top=.78,bottom=.12,hspace=.46)
    for a,k,title in zip(axes,['raw_f1','fpr'],['A   逐点 F1','B   正常时段的逐点误报率']):
        for i,(rule,l,c) in enumerate(zip(['sigma3','q99','pot0.001','oracle'],
                        ['3σ','Q99','POT','Oracle（事后上界）'],[grey,blue,teal,orange])):
            x=np.arange(6)+(i-1.5)*.2
            m=tab[tab.rule==rule].pivot(index='machine',columns='model',values=k)[names].to_numpy()
            means=m.mean(0)
            b=np.random.default_rng(42).integers(0,len(m),(10000,len(m)))
            lo,hi=np.quantile(m[b].mean(1),[.025,.975],axis=0)
            a.bar(x,means,.18,label=l,color=c,yerr=np.maximum([means-lo,hi-means],0),
                  error_kw={'ecolor':ink,'capsize':2,'elinewidth':.85,'capthick':.85})
        a.set_xticks(np.arange(6),labels);a.set_xlim(-.6,5.6)
        a.set_ylim(0,a.get_ylim()[1]*1.05);grid(a,title)
        if k=='fpr':a.yaxis.set_major_formatter(PercentFormatter(1,0))
    axes[0].legend(ncol=4,loc='lower center',bbox_to_anchor=(.55,1.2))
    save(fig,out,5,'来源  SMD · threshold_per_machine.csv     /     误差线为按机器重采样 10,000 次的 95% 区间。Oracle 在测试集上最大化 Raw F1。')

def sensitivity(out,w,g):
    fig,axes=plt.subplots(2,2,figsize=(11,7))
    fig.subplots_adjust(left=.085,right=.945,top=.795,bottom=.15,hspace=.68,wspace=.24)
    for j,(a,k) in enumerate(zip(axes[0],['raw_f1','infer_s'])):
        for m,col,marker in [('PCA',blue,'s'),('RollingZ',orange,'^'),('Conv1D',teal,'o')]:
            f=w[w.model==m]
            a.plot(f.window,f[k],label={'Conv1D':'Conv1D-AE','PCA':'PCA 参照'}.get(m,m),marker=marker,color=col)
        a.set_xticks([10,30,60,100]);a.set_ylim(bottom=0)
        grid(a,['A   窗口长度与 Raw F1','B   窗口长度与推理时间（秒 / 台）'][j])
    axes[0,0].legend(ncol=3,loc='lower left',bbox_to_anchor=(.45,1.24),fontsize=10)
    for j,(a,k) in enumerate(zip(axes[1],['raw_f1','fpr'])):
        for b,col,marker in [(0,blue,'s'),(.2,orange,'^'),(.5,teal,'o')]:
            f=g[(g.model=='iForest')&(g.beta==b)]
            a.plot(np.arange(3),f[k],marker=marker,color=col,label=f'β = {b}' if b else '不平滑')
        a.set_xticks(range(3),['0.0001','0.001','0.01'])
        a.margins(x=.08,y=.16)
        if j:a.yaxis.set_major_formatter(PercentFormatter(1,1))
        grid(a,['C   iForest 的风险参数 q 与 Raw F1','D   iForest 的风险参数 q 与误报率'][j])
    axes[1,0].legend(ncol=3,bbox_to_anchor=(.54,-.16),loc='upper left',fontsize=10)
    save(fig,out,6,'来源  SMD · 上排用第 1 组 8 台机器，PCA 不依赖窗口。下排用全量 28 台机器，β 为当前得分的权重。')

def scaling_case(out,bench,case):
    fig=plt.figure(figsize=(11.4,10.2))
    g=fig.add_gridspec(5,2,height_ratios=[1.65,.72,1.18,.91,.91],left=.085,right=.945,bottom=.10,top=.86,
                       hspace=.65,wspace=.23)
    for j,k in enumerate(['seconds','speedup']):
        a=fig.add_subplot(g[0,j])
        for name,c,marker in [('PCA',blue,'o'),('Conv1D',teal,'s')]:
            q=bench[bench.model==name]
            a.plot(np.arange(5),q[k],marker=marker,color=c,label=name if name=='PCA' else 'Conv1D-AE')
        a.set_xticks(range(5),['1','2','4','8','16'])
        a.set_ylim(bottom=0)
        grid(a,['A   进程数与批量总耗时（秒）','B   相对单进程的加速比（倍）'][j])
        if j==0: a.legend(ncol=2,bbox_to_anchor=(.78,1.25),loc='lower left')
    lo,hi=case['left'],case['right']
    tt=np.arange(lo,hi)
    a=fig.add_subplot(g[1,:])
    a.plot(tt,case['kpi'],color=ink,lw=1.2)
    grid(a,'C   machine-1-1 的第 1 维观测值与标注区间')
    b=fig.add_subplot(g[2,:])
    for name,c in [('PCA',blue),('Conv1D',teal)]:
        info=case['models'][name]
        b.plot(tt,np.array(info['scores'])/info['threshold'],color=c,lw=1.15)
    b.axhline(1,color=orange,ls='--',lw=1.5)
    b.set_yscale('log')
    b.set_title('D   异常得分 / POT 阈值（虚线为告警边界）',fontsize=12)
    for ax in (a,b):
        ax.axvspan(case['start'],case['stop'],color='#FBE6CD',alpha=.68,zorder=0)
        ax.set_xlim(lo,hi);ax.tick_params(labelbottom=False)
    with np.load(out/'scores'/'machine-1-1.npz') as f:
        for i,name in enumerate(['PCA','Conv1D']):
            a=fig.add_subplot(g[3+i,:])
            err=f[name+'_errors'][lo:hi].T
            img=a.imshow(np.maximum(err,1e-6),aspect='auto',extent=(lo,hi,38.5,.5),
                         interpolation='nearest',cmap='magma',norm=LogNorm(vmin=1e-6,vmax=1.))
            for x in [case['start'],case['stop']]:
                a.axvline(x,color='white',lw=1.15,ls='--')
            a.set_yticks([1,10,20,30,38]);a.tick_params(axis='y',labelsize=9)
            a.set_title(['E   PCA 逐维平方误差','F   Conv1D-AE 逐维平方误差'][i],fontsize=11,pad=5)
            if i==0:
                a.tick_params(labelbottom=False)
                bar_y=a.get_position().y1+.031
            else:a.set_xlabel('测试序列时间步（从 0 开始）')
    cb=fig.colorbar(img,cax=fig.add_axes([.71,bar_y,.22,.008]),orientation='horizontal',ticks=[1e-6,1e-4,.01,1])
    cb.ax.tick_params(labelsize=8,pad=1)
    save(fig,out,7,'来源  SMD · 计时取 3 轮中位数。浅橙色为真实故障段，热图纵轴为维度编号，白色虚线标示同一区间。')

def run(out):
    configure()
    (out/'figures').mkdir(exist_ok=True)
    read=lambda n:pd.read_csv(out/(n+'.csv'))
    audit=json.loads((out/'data_audit.json').read_text())
    main=read('main_results_summary').set_index('model').loc[names]
    case=json.loads((out/'case_study.json').read_text())
    flow(out,audit);distribution(out,audit)
    protocols(out,main);tradeoff(out,main);thresholds(out,read('threshold_per_machine'))
    sensitivity(out,read('sensitivity_window'),read('sensitivity_joint'))
    scaling_case(out,read('scalability_benchmark'),case)
    from report import generate
    generate(out,titles,files)

if __name__=='__main__':
    import sys
    run(Path(sys.argv[1]))
