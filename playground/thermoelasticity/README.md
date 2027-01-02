# Q1 / Q2 三维热弹性实验

在本目录独立构建。需要 CMake 3.20+ 和 C++20，OpenMP 可选。Eigen 5.0.0 优先使用本地安装，缺失时由 CPM 获取。离线可传入 `-DCPM_Eigen3_SOURCE=/path/to/eigen-5.0.0`。保留仓库相对目录以复用热应力应用的平滑器与聚合代码，无需构建 MetaHotspot 主库。

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release --parallel
export OMP_NUM_THREADS=4
./build/thermoelasticity plate --order 1 --size 100K
./build/thermoelasticity package --order 2 --nx 48 --ny 40 --nz 8 --vtu package.vtu
python benchmark/run.py --size 10K 100K --threads 4
```

Visual Studio 使用 `build/Release/thermoelasticity.exe`。PowerShell 用 `$env:OMP_NUM_THREADS=4`。默认单次求解 Q2、1M、相对容差 1e-7。用 `--tol` 调整，`--json` 输出单条机器可读记录，显式传入 `--vtu PATH` 才写文件。

## 网格与比较口径

- `--size 10K|100K|500K|1M|2M|4M|10M` 按算例和阶次预设目标自由度。实际规模看 dofs。原 Q2 coarse、mid、fine、finer 分别对应最后四档。
- `--nx 48 --ny 40 --nz 8` 精确指定包围盒三轴单元数。先在所有层边缘切分，按累计长度分配，每段至少一个单元。plate 最小为 1×1×2，package 为 9×9×5。留空区域不参与求解。
- `--x 8 --y 6 --z 10` 按每毫米单元数设置密度，每段独立四舍五入。可单独覆盖任一轴，同一轴不可同时指定密度和总数。
- `--refine 2` 将以上分配的每段单元数翻倍。要比较同一单元网格的 Q1/Q2，请明确指定全部三轴。要比较相近自由度，保留档位默认密度。收敛研究应固定初始网格，逐级加密。
- 两例参考温度为 25 °C，在 x=0 端面约束三向位移，双层板夹紧两层，封装在该端面只夹紧基板。封装另在整个底面 z=0 约束竖向位移，夹持端以外的底面节点可沿 x、y 滑动。其余外表面自由。

## 批量运行与指标定义

在本目录运行 `benchmark/run.py`，使用 Python 3.10+ 标准库。默认两个算例、两个阶次、1M/2M/4M，4 线程，每组一次。每次启动独立进程，串行执行。Windows 自动查找 build/Release 下的可执行文件。

```sh
python benchmark/run.py
python benchmark/run.py --case plate --size 10K --nx 12 --ny 10 --nz 2 --refine 1 2 4
python benchmark/run.py --case package --order 1 --size 1M 2M --threads 8 --repeat 3 --exe base=old/thermoelasticity new=build/thermoelasticity --out build/compare
```

同一轮各版本依次运行，均须支持当前 JSON 接口。每次执行覆盖输出目录中的 runs.jsonl 和 summary.csv，默认写入 build/results。前者记录每次的参数、配置 CMake 时的 Git 版本、可执行文件 SHA-256、实际网格、各层规模和物理量。后者按组取中位数，百分比为相对第一个版本的变化，耗时下降为负值。中途失败返回非零，已写入的记录保留。多轴完全指定时只传一个 size，避免重复运行。

- setup_s 含有限元系统、预条件和最粗层分解。solve_s 含 PCG 和真实残差复核。total_s 为二者之和，不含算例生成、报告统计、应力恢复与 VTU。峰值内存取进程峰值工作集或 RSS，单位 MiB，无法读取时为 0。
- levels 从实际细层到直接求解层。grid_complexity 和 operator_complexity 分别为各层自由度或结构非零元之和除以首层值。细层按自由分量共享单元的节点对去重，无需装配。粗层按完整对称结构计数，SA 块只计有效秩的标量槽。延拓另列，不计入算子复杂度。结构计数不等于实际存储字节数。
- 同误差比较时，用独立加密结果作为参考，按位移容差筛选满足要求的最低成本网格。封装逐网格重新采样温度，误差包含温度插值贡献。尖角处峰值应力对网格敏感。

[实验台账](RECORDS.md)

## 代码导航

| 文件                           | 修改内容                               |
| ------------------------------ | -------------------------------------- |
| cases/plate.hpp、package.hpp   | 层尺寸、材料、温度载荷                 |
| cases/stack.hpp                | 切分、网格和约束                       |
| src/model.hpp、element.hpp     | 模型、求解结果与单元基函数             |
| src/elasticity.cpp             | 积分、矩阵自由算子、首层接口、应力恢复 |
| src/pcg.hpp                    | PCG 和真实残差复核                     |
| src/aggregation.cpp            | 对称块行、共享 SA-AMG 接口及统计       |
| src/multigrid.cpp              | Q2 降阶、首层校验与 V 循环             |
| src/statistics.hpp、report.hpp | 非零元计数与报告                       |
| benchmark/run.py               | 串行批量运行和多版本比较               |

## 物理模型

- plate 为 8 × 6 mm 铝硅双层板，各厚 0.5 mm，均匀升到 100 °C。
- package 自下而上为温变各向异性基板、等效底填层、硅、导热界面层和铜盖。
  居中尺寸依次为 14×12×0.60、10×8×0.08、8×6×0.35、6×4×0.06、12×10×0.50 mm。
  层间重叠处完全粘结，铜盖外伸部分悬空。给定偏心高斯热点，峰值 110 °C。

在 ParaView 中用 Displacement 做 Warp By Vector，按 Temperature 或 Stress
的分量着色。位置和位移为 m，温度为 °C，应力为 Pa。VTU 的 Hex8 或 Hex27
按单元独立写点，保留应力跳变。求解时相邻实体单元仍共享位移节点。
应力是单元内位移梯度导出的九分量对称张量，夹持边缘和尖角附近峰值对网格敏感。

## 输入与离散

见 [model.hpp](src/model.hpp) 和 [stack.hpp](cases/stack.hpp)。
Model 使用三条严格递增的共形笛卡尔坐标轴。temperature 按顶点存储，
region 按单元存储，均为 x 最快，随后 y、z。region 用材料下标，−1 留空。
输入要求已知顶点温度，未连接 PTA 或主库控制体温度重建。
prescribed 在每个位移节点返回三个位移分量，NaN 表示自由。
未约束表面零牵引。调用方需消除每个独立实体的刚体模式。

材料直接给出参考温度、刚度函数 C(T) 和瞬时热膨胀系数函数 α(T)（1/K）。
全局分量顺序为 xx, yy, zz, yz, xz, xy。应变及膨胀系数用工程剪切，应力用物理剪切。
各向同性材料从 E、ν 生成常刚度。基板取 x = T / 150（T 用 °C 数值），
刚度相对 0 °C 的倍率为 1 − 17x/120 − 5x²/24，膨胀系数倍率为 1 + 0.15x + 0.25x²。
两者均通过原 0、60、150 °C 三个采样点，仅用于该温区的合成算例。
组装时在积分点检查刚度对称正定。热应变采用两点 Gauss 积分，对三次及以下多项式精确。

三维小应变准静态单向耦合。八角点 Q1 温度直接插值至 Q1 的 8 个或 Q2 的 27 个高斯点及相应输出节点。先插值温度，再取 C(T)，从参考温度到当前温度积分 α 得到 εth。积分点缓存带权刚度，计算 BᵀC(Bu) 和 BᵀCεth。
温度插值只用于给定热载荷与材料参数。位移系统在所选有限元空间中求解。
预置给定位移后，双精度 PCG 仅更新自由分量。外层算子直接在积分点计算刚度作用。
返回前重算真实残差。节点应力按所在材料重新求值 C(T)(Bu−εth)。

## 统一的 Q1 粗空间

Q1 直接进入平滑聚合，Q2 先用三线性形函数降阶到 Q1。若某个细节点分量固定，
其插值支撑内所有角点对应分量都从校正空间中消去。限制取延拓的转置。
两条路径都在原单元的高斯点上积分 Q1 刚度，保留原材料、温度和映射。
设置 `Q1_VERIFY=1` 可对 Q2 检查三个向量上的 A₁x 与 PᵀA₂Px。

预条件器存储 Q1 刚度的一个块三角和反向索引，
供强连接、延拓平滑、Galerkin 投影和残差更新共用。
Q1 还用它计算 PCG 搜索方向的矩阵乘积和复核残差。组装前将给定位移 g 的贡献
从右端扣除，自由分量求解 A_ff u_f = b_f − (Ag)_f，组装后释放积分点刚度与映射。
Q2 的细层刚度作用仍为矩阵自由形式。
按列累加 AᵀP 后再乘延拓行，避免对同一细节点的每个相邻块重复乘整行 P。
每个线程只缓存当前块列和索引。应用仍按需产生块行，与实验共用
[SA-AMG](../../apps/thermoelasticity/smoothed_aggregation.hpp) 的投影实现。

Q1 首层以强连接平方图做 MIS 聚合，后续使用普通图。将六个刚体模态限制到自由分量，
每个聚合用列主元 QR 确定局部秩。一次阻尼块 Jacobi 平滑延拓。
每个代数层使用对称前后块 Jacobi，最粗层用稀疏 LDLᵀ。
阻尼来自 D⁻¹A 的最大 Ritz 值 θ，S = 4D⁻¹/(3θ)。θ 只是估计，
PCG 仍检查预条件内积和方向曲率，并在退出前复核真实残差。

Q2 顶层使用 [Lottes 的第四类 Chebyshev 平滑](https://arxiv.org/abs/2202.08830)。
令 D 为节点块对角矩阵，θ 为 D⁻¹A 的最大 Ritz 值，S = 4D⁻¹/(3θ)。
前平滑依次用 1.5(1 − 1/√5) 和 1.5(1 + 1/√5) 作为系数 α，执行 x ← x + αS(b − Ax)，后平滑按相反顺序执行。
对应的二阶误差多项式为 1 − 4t + 16t²/5，其中 t 为 D⁻¹A 的特征值除以 θ。

参考 [Vaněk、Mandel 和 Brezina 的平滑聚合方法](https://ntrs.nasa.gov/citations/19970006617)
及 [PETSc GAMG 的平方图粗化和弹性近核接口](https://petsc.org/main/manualpages/PC/PCGAMGAGG/)。
