# 服务器监控时序异常检测实验

本项目在 Windows 和 CPU 上运行。先打开 [离线图文记录](results/full-20261215-153428/REPORT.html) 或 [Markdown 记录](results/full-20261215-153428/REPORT.md)。结果目录中的 CSV 为 UTF-8 BOM 编码或纯英文，可直接用 Excel 查看。报告里的 7 张图均另存为 300 DPI PNG。

## 复核与重跑

本次运行使用 Python 3.11.9。原电脑已安装依赖，解压后的独立副本需要先进入项目根目录。全包内有原始数据和许可，无需再次联网取数。新环境可运行 `python -m pip install -r requirements.txt` 安装依赖，绘图需微软雅黑、黑体或 Noto Sans CJK SC。

只复核已有实验用下列命令。它会重建数据缓存，执行单元测试，检查原始文件、评分和基准计时，重算配对检验与 validation.json，不训练模型。

```powershell
python reproduce.py --check results/full-20261215-153428
```

从原始数据开始完整重跑用下列命令。每次创建新目录。每个进程限制为单线程，训练默认 4 进程。扩展性测试固定跑 1、2、4、8、16 进程，建议停止其他高负载程序后复测。计时受机器状态影响。

```powershell
python reproduce.py --workers 4
```

分步命令如下。去掉后续步骤的 `--out` 时会使用最新的 full 目录。再次运行扩展性测试将更新所选结果目录的计时文件。

```powershell
python src/test_protocol.py -v
python src/run_experiments.py --mode smoke --workers 3
python src/run_experiments.py --mode full --workers 4
python src/run_experiments.py --mode ablation --workers 4
python src/run_experiments.py --mode scalability
python src/run_experiments.py --mode plot
```

## 方法与边界

- 数据取自 [NetManAIOps / SMD 固定版本](https://github.com/NetManAIOps/OmniAnomaly/tree/7fb0e0acf89ea49908896bcc9f9e80fcfff6baf4/ServerMachineDataset)，保留 [原始 MIT 许可](data/ServerMachineDataset/LICENSE)。缺文件时从固定提交的压缩包按白名单取文件。112 个文件先按相对路径排序，再按单文件 SHA-256、两个空格、路径、LF 拼接并求 SHA-256。
- 每台机器独立拟合。使用数据集发布的 38 维数值，不用测试集估计归一化参数。按时间将训练文件前 80% 用作拟合段，其余用于校准。分界处继承过去的观测，测试标签仅用于审计、评估和 Oracle。所有时间范围以 0 为起点且右端不含，原解释维度从 1 开始。逐点标签与解释区间在 5 台机器上有差异，详见 data_audit.json 的 interval_differences。
- 随机基线为均匀分布，各机用 42 加清单序号。Rolling Z 用前 W 点的中位数与 1.4826 倍 MAD，分母小于 1e-8 时改用拟合段标准差，常量维改用 1。PCA 按拟合段均值中心化。iForest 使用当前值与过去 W 点的均值、标准差，共 114 维。
- 两个神经网络的训练窗口步长为 5，评分步长为 1。批量 256，Adam 学习率 0.001，正式运行 8 轮，冒烟 2 轮。卷积模型用宽度 3、补零 1、池化 2、最近邻上采样 2，按窗口末点评分。[USAD](https://www.kdd.org/kdd2020/accepted-papers/view/usad-unsupervised-anomaly-detection-on-multivariate-time-series.html) 为轻量实现，两个优化器共享编码器，按第 n 轮权重 1/n 和 1−1/n 交替优化。推理采用第一路与串联重构的整窗均方误差，等权合并。本研究比较选定配置，未声称复现原论文排名。
- 阈值按机器从校准段估计，测试期冻结。采用严格大于，POT 对 98% 分位数以上超额使用零位置 GPD，尾样本不足 20 个或拟合失效则回退到经验 1−q 分位数。默认 q = 0.001。Oracle 的测试集阈值按全部唯一得分枚举，标记为不可部署。精确复算时使用 float64，pandas 读 CSV 建议指定 float_precision='round_trip'。
- AP 采用 average_precision_score，不作梯形插值。按方案在 [Kim 等人的点调整框架](https://cdn.aaai.org/ojs/20680/20680-13-24693-1-2-20220628.pdf)上使用包含等号的 20% 与 50% 边界。未达比例时保留原预测。先逐机调整再合并计数，绝不跨机器拼接事件。空告警的精确率记为 0。机器等权标准差使用样本分母 n−1。
- 解释维度按区间内平均误差降序，平分时维度编号小者优先。Hit@150% 用 ceil(1.5k) 并限制在 38 维以内。被标维度多时会天然偏高。此指标不用于证明因果关系。
- 原方案预计随机 Raw F1 在 0.04–0.08。随机预测下若一台机器有 n 个测试点、p 个真实正例、h 次告警，则条件期望 TP = ph/n，故期望 F1 = 2ph/[n(p+h)]。保留 random_diagnostic.json 中原区间是否成立的标记。sanity_checks.json 第四项检查宏平均 AP 与异常率差小于 0.01、宏平均 Raw F1 落在条件期望的 5 个标准误以内，且 PA-F1 高于 Raw F1。未改变主阈值来追求预设结果。
- 主实验保存校准和测试得分。阈值、q 和 EWMA 在原得分上计算，平滑系数为当前点权重，测试期接续校准期最后一个平滑值。窗口扫描用第 1 组 8 台，W 为 10、30、60、100。PCA 不使用滑窗，各长度复用同一参照。Rolling Z 重新评分，卷积模型按新窗口独立训练。窗口缓存仅在同一运行目录内复用。敏感性结果为事后描述，未反向选择主参数。
- 并行测试回放所有训练与测试行，只用于测速度。预热完成后计时，含进程调度、NumPy 缓存和权重加载、拼接、数值检查、窗口构造与批推理，批量 512。开头缺少历史时复制首行。单窗口另外计时，每轮每机等距采 64 点。NumPy 卷积只展开末点所依赖的激活，逐机核对所有校准、测试得分，误差上限 1e-5。吞吐量不能直接换算生产容量。

## 结果文件索引

| 目的 | 文件 |
| --- | --- |
| 追踪数据与配置 | environment.json、data_audit.json、timing.csv |
| 主实验原始记录 | scores/*.npz、weights/*.npz、main_results_per_machine.csv、main_results_summary.csv |
| 阈值及统计比较 | threshold_per_machine.csv、threshold_ablation.csv、paired_threshold_tests.csv、pa_tests.csv |
| 定位与案例 | root_cause_intervals.csv、root_cause_summary.csv、case_study.json、case_study_machine_1_1.json |
| 敏感性 | windows/*.npz、sensitivity_window、sensitivity_pot_q、ablation_smoothing、sensitivity_joint 的汇总和逐机 CSV |
| 性能 | scalability_benchmark.csv、latency_percentiles.csv、benchmark_trials.csv、latency_trials.csv、latency_samples_ms.npy、benchmark_equivalence.json |
| 核验 | sanity_checks.json、repeat_errors.json、random_diagnostic.json、validation.json |

paired_threshold_tests.csv 为逐机配对符号检验，去掉相等值，使用双侧二项检验和 12 组 Holm 校正。pa_tests.csv 为按机器重采样 10,000 次的均值差区间。原始计时样本数组按 latency_trials.csv 的行序、机器清单、时间步采样顺序排列。公开数据未提供可据此断言的具体业务字段名称，图中保留维度编号。

## 使用记录

本次由 OpenAI Codex 根据所给方案辅助编程、调试、在本机运行实验和汇总图表。当前材料为实验记录。课程要求学生独立完成实验，使用者应自行理解、复跑、核验并如实披露工具与用途。没有提交课程作业或进行知网检测。
