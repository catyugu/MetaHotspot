# 批量研究

在 playground/thermoelasticity 下运行，使用 Python 3.10+ 标准库。默认两个算例、两个阶次、1M/2M/4M，4 线程，每组一次。每次启动独立进程，串行执行。Windows 自动查找 build/Release 下的可执行文件。

```sh
python benchmark/run.py
python benchmark/run.py --case plate --size 10K --nx 12 --ny 10 --nz 2 --refine 1 2 4
python benchmark/run.py --case package --order 1 --size 1M 2M --threads 8 --repeat 3 --exe base=old/thermoelasticity new=build/thermoelasticity --out build/compare
```

同一轮各版本依次运行，均须支持当前 JSON 接口。每次执行覆盖输出目录中的 runs.jsonl 和 summary.csv，默认写入 build/results。前者记录每次的参数、配置 CMake 时的 Git 版本、可执行文件 SHA-256、实际网格、各层规模和物理量。后者按组取中位数，百分比为相对第一个版本的变化，耗时下降为负值。中途失败返回非零，已写入的记录保留。多轴完全指定时只传一个 size，避免重复运行。

- setup_s 含有限元系统、预条件和最粗层分解。solve_s 含 PCG 和真实残差复核。total_s 为二者之和，不含算例生成、报告统计、应力恢复与 VTU。峰值内存取进程峰值工作集或 RSS，单位 MiB，无法读取时为 0。
- levels 从实际细层到直接求解层。grid_complexity 和 operator_complexity 分别为各层自由度或结构非零元之和除以首层值。细层按自由分量共享单元的节点对去重，无需装配。粗层按完整对称结构计数，SA 块只计有效秩的标量槽。延拓另列，不计入算子复杂度。结构计数不等于实际存储字节数。
- 同误差比较时，用独立加密结果作为参考，按位移容差筛选满足要求的最低成本网格。封装逐网格重新采样温度，误差包含温度插值贡献。尖角处峰值应力对网格敏感。
