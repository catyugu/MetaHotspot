# C++20 三维热应力演示

在本目录独立构建。需要 CMake 3.20+、C 和 C++20 编译器。仓库内的 CPM 首次配置时下载并校验 单精度 hypre 2.32.0，静态链接，无需 MPI。外层 Q2 算子可选 OpenMP。主库无需配置或链接。

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release --parallel
export OMP_NUM_THREADS=4
./build/examples
./build/examples package
./build/scale plate 2
python benchmark/run.py
```

Visual Studio 多配置构建使用 `build/Release/examples.exe` 和
`build/Release/scale.exe`，PowerShell 中用 `$env:OMP_NUM_THREADS=4`。
离线构建时在配置命令后追加 `-DCPM_hypre_SOURCE=/path/to/hypre-2.32.0`，路径指向包含 `src/CMakeLists.txt` 的解压目录。

## 算例

[examples/main.cpp](examples/main.cpp) 默认运行全部算例，也可指定一个或多个名字。
输出到当前目录的同名 VTU，重复执行会覆盖。几何和材料为合成数据。

两例都以 25 °C 为参考温度，底面三个角点分别约束 xyz、yz、z，其他表面自由。
输出的翘曲为底面 Q2 节点竖向位移扣除最小二乘平面后的峰谷差（µm）。
两个演示均保留每层一个厚度单元，分别加密面内网格，使自由度接近 50 万。

| 算例 | 每毫米面内单元数 | 有效 Q2 单元数 | 自由度（扣除约束） |
|---|---:|---:|---:|
| plate | 13 | 16,224 | 492,189 |
| package | 6 | 15,840 | 502,083 |

- plate 为 8 × 6 mm 铝硅双层板，各厚 0.5 mm，均匀升到 100 °C。
- package 自下而上为温变各向异性基板、等效底填层、硅、导热界面层和铜盖。
  居中尺寸依次为 14×12×0.60、10×8×0.08、8×6×0.35、6×4×0.06、12×10×0.50 mm。
  层间重叠处完全粘结，铜盖外伸部分悬空。给定偏心高斯热点，峰值 110 °C。

在 ParaView 中用 Displacement 做 Warp By Vector，按 Temperature 或 Stress
的分量着色。位置和位移为 m，温度为 °C，应力为 Pa。VTU 的 Hex27
按单元独立写点，保留应力跳变。求解时相邻实体单元仍共享位移节点。
应力是单元内位移梯度导出的九分量对称张量，约束点和尖角附近峰值对网格敏感。

## 输入与离散

见 [thermo.hpp](thermo.hpp) 和 [examples/models.hpp](examples/models.hpp)。
Model 使用三条严格递增的共形笛卡尔坐标轴。temperature 按顶点存储，
region 按单元存储，均为 x 最快，随后 y、z。region 用材料下标，−1 留空。
输入要求已知顶点温度，未连接 PTA 或主库控制体温度重建。
prescribed 在每个二阶节点返回三个位移分量，NaN 表示自由。
未约束表面零牵引。调用方需消除每个独立实体的刚体模式。

每种材料给出参考温度和至少两个严格递增的采样温度，覆盖参考温度及实际温度。
每行给出全局轴下完整对称正定 6×6 刚度（21 个独立参数）和六分量瞬时
热膨胀系数（1/K）。顺序为 xx, yy, zz, yz, xz, xy。应变及膨胀系数用工程剪切，
应力用物理剪切。局部材料需预先旋转到全局坐标。刚度和膨胀系数逐项分段线性插值。
各向同性示例从 E、ν 生成刚度，温变表插值对象为刚度。

三维小应变准静态单向耦合。八角点 Q1 温度直接插值至 27 个高斯点和
27 个 Q2 输出节点。先插值温度，再取 C(T)，逐段精确积分 α 从参考温度到
当前温度得到 εth。积分点缓存带权刚度，计算 BᵀC(Bu) 和 BᵀCεth。
Q2 算子、PCG 和真实残差核验使用双精度。每次预处理在入口将残差转为单精度，
Q2 平滑、限制与延拓、Q1 组装及 BoomerAMG V 循环均使用单精度，输出校正转回双精度。
预置给定位移后只在自由分量上用矩阵自由 Q2 PCG 求解。Q1 辅助空间使用同一网格的角点，
三线性延拓 P 在受约束分量上置零，逐单元组装 PᵀKP。每次预处理先以 0.26、1.05
做两步加权 Jacobi 平滑，将残差通过 Pᵀ 限制到角点。用一个零初值 BoomerAMG V 循环
求校正，延拓后按相反顺序平滑。没有自由角点时仅做平滑。
hypre 使用三个交错位移分量，按未知量做 HMIS 粗化，强连接阈值 0.75，
Extended+i 插值每行至多 4 项，每层一次对称混合 Gauss-Seidel，最粗层高斯消元。
返回前重算真实残差。节点应力按所在材料重新求值 C(T)(Bu−εth)。

[规模实验与限制](benchmark/README.md)
