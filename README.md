# ADC Agent Benchmark

**同一道 6 GS/s、7 位 ADC 设计题，四个 Agent 的五项验收通过数从 5 项到 0 项。** 这道题要求 Agent 选架构、写网表、搭测试台，再从电路输出中证明设计达到指标。现在你可以拿到四份设计样例和每组 1,024 个最终输出码，在普通电脑上重算结果。

| 本次交付 | 推理配置 | 验收通过 | 得分 / 100 | 最能解释差距的一步 |
|---|---|---:|---:|---|
| [GPT 6.2 Astra](agents/GPT/) | High | **5/5** | **88.62** | 从七根输出引脚读码，另做步长收敛检查 |
| [Opus 5.5](agents/Opus/) | Medium | **4/5** | **80.96** | 校准后冻结权重，走通最终码测量；近奈奎斯特 SNDR 为 41.78 dB，接近 42 dB 门槛 |
| [DeepSeek 4.1 Flash](agents/DeepSeek/) | MAX | **1/5** | **22.94** | 找到有效的时序修改，提交的频谱却取自最终量化之前 |
| [Kimi K3](agents/Kimi/) | MAX | **0/5** | **15.48** | 将异常定位到单个样本，预算中止时仍缺定版验收 |

**一次 8 ps 的改动值多少？** DeepSeek 延后关闭源极跟随器。在固定其他条件的独立对照中，最终 7 位码的 SNDR 从 39.46 升至 41.22 dB。它仍低于 42 dB，但连续评分捕捉到了这 1.76 dB 的进步。对于训练工程 Agent，这同时提供了两种反馈：哪一步有效，以及整项设计能否交付。[查看两组干预记录](ADC_Evaluator/runs/sf_timing_v2/result.json)

### 从这里开始

- **看发布演示**　[下载完整项目 ZIP](https://github.com/dd-catalyst/adc-agent-benchmark-open/archive/refs/heads/main.zip)，解压后在浏览器打开 [23 页 HTML 演示报告](ADC_Evaluator/ADC_四模型量化评测.html)。第 3 页看分差，第 7 页对照五项工程能力。
- **亲手复算**　在装有 Python 3 和 NumPy 的环境中，从仓库根目录运行下面的命令。程序读取四份最终码，计算 SNDR、SFDR，再按公开的交付证据档位还原得分。该步骤在本地离线运行，无需 EDA 许可证。

```sh
cd ADC_Evaluator
python replay_public.py
python -m unittest discover -q
```

### 这次比较的边界

每个模型对应一次真实任务记录。表中的通过数是同一次交付通过的验收项数。GPT 的码来自电路引脚，Opus 的码来自冻结权重的编码器；DeepSeek 与 Kimi 的最终码由评测者依据归档波形补做量化。公开回放重算电气指标，工程证据档位沿用本次归档审查。[评分明细](ADC_Evaluator/runs/dense_scores.json) · [评分代码](ADC_Evaluator/dense_reward.py)

公开版保留四份设计的网表或模型、测量与诊断代码、最终码和实验摘要。原始实验室环境、私有完整归档与参考资料独立保存。公开版支持从最终码开始复算，完整的实验室仿真需要另行配置。

### 一起做下一轮测评

欢迎 Fork、修改并提交 Pull Request。可以从一个能检出误评分的测试、一条可重放的工程假设，或一个在固定 Abstract PDK 下挑战基线的新结构开始。请在 PR 中写出预期变化、复现命令和实际读数。[贡献指南](CONTRIBUTING.md) · [MIT 许可证](LICENSE)
