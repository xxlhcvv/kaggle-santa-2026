# Kaggle Santa 2026 — The Elf Calculator 求解器

Kaggle 比赛 [Santa 2026 - The Elf Calculator](https://www.kaggle.com/competitions/santa-2026)
的自研求解器，从 v1 迭代到 v7。所有版本均从零自研，
未使用公开提交文件或他人程序。

## 比赛规则摘要

- 1000 道正式题；每题给 1–8 个起始值、最多 32 个目标值
  （共 26,902 个目标），另有 200 道练习题（分 independent / mixed /
  shared / multiplicative / tiny 五族）。
- 有 48 个寄存器，起始值预置在前几个寄存器。每步选两个寄存器做
  一次加 / 减 / 乘 / 整除，结果写入任意寄存器；中间结果必须为
  正整数且不超过该题的 value_limit（最高约 10^18）。
- 一个目标值只要在某个寄存器中出现过一次即视为覆盖，之后可被覆盖。
- 评分 = 1000 题总步数，越少越好；每题最多 4096 步；
  一题不合法（缺目标 / 超限 / 非正）整份提交作废。
- 无私榜，公开榜即最终榜。报名截止 2027-01-21，提交截止
  2027-01-28（UTC）。奖金池 5 万美元，获奖须在论坛公开解法复盘。

## 成绩表（全部回放校验合法）

| 版本 | 练习题 200 题 | 正式题 1000 题 | 平均/题（正式） | 最差/题（正式） |
|---|---|---|---|---|
| 官方 sample | — | 1,490,379 | 1490.4 | — |
| v1 | 85,543 | — | — | — |
| v2 | 66,102 | 323,697 | 323.7 | 661 |
| v3 | 52,113 | 257,310 | 257.3 | 503 |
| v4 | 51,106 | 251,964 | 252.0 | 501 |
| v5 | 47,172 | 233,001 | 233.0 | 464 |
| v6 | 45,233 | 221,357 | 221.4 | 462 |
| v7 | 42,724 | 208,900 | 208.9 | 450 |
| 排行榜第一（2026-12-29） | — | 约 118,117 | 约 118 | — |

## 各版本方法

### v1 `solver.py`
基础构造：带符号二进制（NAF）逐位拼目标，2 的幂链预建。

### v2 `solver_v2.py`
每目标在多种表示中选最便宜：NAF（首步合并最高两位省复制步）、
任意切分 `hi*2^s ± lo`、`q*(2^s±1)+r`、起始值作乘数 `q*a+r`、
上一目标加差值、精确因数分解、池内两数和/差/积；
中间值超 value_limit 的候选直接淘汰。含回放校验器 `verify()`。

### v3 `solver_v3.py`
- 稀疏乘数搜索 `t = q*M + r`：M 为带符号数字权重 ≤3 及结构化
  权重 4 的数（约 4.4 万个），numpy 向量化 shortlist；
- 子值递归计划：q/r/hi/lo 用自己的最优表示构建，不只 NAF；
- 寄存器缓存保留已建目标和大子值，后续目标可用池组合、
  与任意缓存值的差值、比值 `t = q*p + r` 复用；
- Pollard rho 精确因数分解候选；贪心选下一个目标。
- 每题同时算 v2 取更短，保证不差于 v2。4 进程并行。

### v4 `solver_v4.py`
- 共享中间值前瞻（SharedSolver）：为全部目标预计算宽候选分解，
  提取子值复用权重，贪心评分按未来复用折扣，价值感知缓存淘汰；
- 池内 MITM 两步/三步组合 `(a op b) op c`、`(a op b) op (c op d)`；
- 近因数分解 `t = a*b ± r`（r 为稀疏数）；
- 死代码消除；快速乘数 shortlist（权重代理 + 缓存）。
- 每题跑 3 个配置取最短（共享前瞻 / 宽参数 / v3 默认），
  保证不差于 v3。练习分族增益：multiplicative -4.7%、
  shared -2.5%、mixed -1.4%、independent -0.7%、tiny -17.3%。

### v5 `solver_v5.py`
- 多配置轨迹合并：每题跑 6 个配置（Solver5 三档 + v4 三配置），
  全部程序的推导（value -> (op,a,b)）汇成推导池，ILP
  （scipy/HiGHS，Σy_d=x_v、y_d≤x_u、层级变量防环）提取覆盖
  全部目标的最小 DAG，再做 48 寄存器活跃调度（轨迹序/DFS/层级/
  随机顺序多试，淘汰最远下次使用者、按需 rematerialize），
  与最佳单配置取短——多输出电路的公共子表达式消除由此落地，
  成本与执行器一致（真实程序轨迹），避开 beam 原型的抽象计费误差。
- Solver5 本体：常驻 2 的幂封顶 P=24（省建幂链、扩大值 cache）；
  pool-aware 逆向计划（子值由池中值逆运算构建，中间值近共享）；
  depth3 递归计划；噪声重启增加轨迹多样性。
- 练习 -7.7%（分族 shared -8.5%、multiplicative -8.2%、
  independent -7.5%、mixed -7.1%），正式 -7.5%，
  939/1000 题优于 v4、0 题退步（v4 配置在池内保证）。

### v6 `solver_v6.py`
- 推导池合成丰富化：从最佳轨迹的值池建一步配对闭包
  （a+b/a-b/a*b/a/b），已有值获得池配对替代推导；新中间值 w
  在「目标 t 距 w 一步（t=w op a）且 w 距池一步」时引入。
  cap（新值 ≤300、每值推导 ≤6）控制 ILP 规模——对全部轨迹池
  丰富化实测 ILP 过大、限时 incumbent 反而变差，故先普通轨迹
  合并、只对单条最佳轨迹丰富化，合并后再丰富化一轮。
- ILP 提取加最短推导深度层级下界，限时 30s 取 incumbent
  （层级变量防环必需：无层级时目标会互相 ±小量循环推导）。
- 轨迹来源：v5 提交程序作 prior 复用（逐题保证不退步）+
  4 个新噪声 depth2 配置（pcap 22/24/26、alpha 0.15–0.5、
  noise 1.5–3.0）增多样性；断点续跑 `*.partial`。
- 练习 -4.1%（multiplicative -10.3%、shared -6.5%、mixed -2.3%、
  independent -1.4%、tiny -20.9%，179/200 题优于 v5、0 退步），
  正式 -5.0%（938/1000 题优于 v5、0 退步）。

### v7 `solver_v7.py`
- 最小 DAG 提取从 HiGHS ILP 换 CP-SAT（OR-Tools）：v6 丰富化
  ILP 撞 30s 上限只有 incumbent（gap 约 2%），CP-SAT 同模型
  <1s 证最优。据此丰富化 cap 放大（新值 ≤800、每值推导 ≤10、
  closure cap 6），候选按「服务目标数 / 操作数复用」排序保留
  而非先到先得；prior / plain 合并 / 最优配置三条种子轨迹
  分别丰富化（全轨迹合并池实测 CP 也爆，弃用），再对当前最优
  迭代丰富化至不动点（≤3 轮）。
- 8 个噪声配置（新增 depth3 等），每配置 180s 超时保护。
- 寄存器调度改 rematerialize 成本感知淘汰 + 钉住 fanout 前 8
  的值 + 多随机重启（independent 的 DAG 在旧调度下损失约 10%）。
- 无 ortools 时回退 v6 的 scipy/HiGHS 提取。
- 先验证了 M1 起点闭包 / M3 小偏移 gcd 两条外部建议：闭包命中
  目标近零、小偏移 gcd 命中率仅略高于随机，均不落地。
- 练习 -5.5%（shared -7.4%、mixed -6.8%、independent -4.4%、
  multiplicative -2.5%，166/200 题优于 v6、0 退步），
  正式 -5.6%（848/1000 题优于 v6、0 退步）。

## 结构探针诊断（`probes.py`，练习分族 + 正式前 200）

先诊断再选算法，结论：**没有隐藏公式可挖，收益只能来自多输出
算术电路联合优化。**

- 无多项式/等差结构：排序后二阶差分 bit 数与目标同量级；
  全体差分 gcd 恒为 1。
- 分桶共享弱：`t>>16` 去重率中位 0.96，`t mod 2^k` 几乎全不同。
- 目标对 gcd>1 比例约 0.49（正式），与随机数预期接近，
  无隐藏共同因子簇。
- 共享系数 ρ = median cost(Ti−Tj) / median cost(Ti)：
  independent 0.97、mixed 1.08、shared 1.15、multiplicative 1.17、
  正式前 200 为 1.10 —— 差值并不比目标本身便宜，
  目标关系图最小生成树路线收益有限。
- 种子分解强：mixed/shared/multiplicative 用起始值 a 做
  `t = q*a + r` 后余数/商中位仅 1–2 bit（v3/v4 已利用）；
  independent 中位 8 bit，接近随机大整数。
- 平滑度：正式题目标素因子（≤1000）解释约 28% bit 数，
  multiplicative 达 43%。
- 初始池（起始值 + 2 的幂）1-op 命中率约 1%，热池必须靠构建。

## 三家 AI 建议共识与 v5 路线

GPT、豆包、TRAE 三家独立建议高度一致：榜首约 118 步/题来自
**多输出算术电路联合优化**，不是单目标公式；单目标公式已到头。
共识路线（v5 按此做）：

1. 多样化候选：每目标保留按类型/根运算/结构区分的 top-K 候选 DAG；
2. 全局共享规划：关系图（差值/比值/共同枢纽值 H 使 Ti=H*qi+ri）
   + 联合 beam 搜索，按新增不同指令数计费（公共子表达式消除）；
   或覆盖式选池：选热池 P 使每目标距 P 只有 1–2 步，
   逆向枚举父候选建索引碰撞，贪心最大覆盖；
3. 小窗口 LNS：抽 2–6 个目标，钉住边界值，移除窗口专属节点，
   生成 1–3 层 helper 联合重建，只接受全图成本下降；
4. 48 寄存器调度：目标出现即可覆盖，活跃区间分析释放 helper，
   必要时 rematerialize。
5. 备选：e-graph 等式饱和 + 共享 DAG 提取 ILP、共同基数 B/B²/B⁴、
   加法链共享系数池、目标图 Steiner 树。

预期阶梯（TRAE 估计）：210 → 150 → 120 → 115 步/题。

## 文件清单

- `solver.py` / `solver_v2.py` / `solver_v3.py` / `solver_v4.py` /
  `solver_v5.py` / `solver_v6.py` / `solver_v7.py`：
  各版本求解器（后版 import 前版的校验器/计划器，须同目录）。
- `probes.py`：目标集结构探针诊断脚本。
- 官方数据（`puzzles.csv`、`sample_submission.csv`）和所有提交
  文件（`submission*.csv`）不进仓库，见 `.gitignore`，
  需从 Kaggle 比赛页自行下载。

## 复现

```bash
pip install numpy scipy ortools  # ortools 供 v7 的 CP-SAT 提取
# 练习题（practice_puzzles.csv 需自行准备，格式同 puzzles.csv）
python3 solver_v5.py practice_puzzles.csv practice_submission_v5.csv
# 正式题
python3 solver_v5.py puzzles.csv submission_v5.csv
# v6（第三个参数为上一版提交，作 prior 轨迹保证不退步）
python3 solver_v6.py practice_puzzles.csv practice_submission_v6.csv practice_submission_v5.csv
python3 solver_v6.py puzzles.csv submission_v6.csv submission_v5.csv
# v7（prior 为 v6 提交）
python3 solver_v7.py practice_puzzles.csv practice_submission_v7.csv practice_submission_v6.csv
python3 solver_v7.py puzzles.csv submission_v7.csv submission_v6.csv
```

输出会打印总步数、平均、最差和全部回放校验结果。
v7 正式题 4 进程约 5.5 小时、练习约 75 分钟；v6 正式题约 4 小时、
练习约 50 分钟（均带断点续跑文件 `*.partial`，中断后重跑同一
命令续跑）；v5 正式题约 1–3 小时；v4 约 1 小时；v3 约 12 分钟。

## 状态

- 尚未提交 Kaggle，提交前先确认总步数。
- v7 已完成（CP-SAT 提取 + 丰富化扩容多轮 + 调度改进）；
  后续方向：DAG 目标函数加寄存器压力惩罚、窗口 LNS、
  丰富化二阶闭包、CP 多 worker、lazy powers。
