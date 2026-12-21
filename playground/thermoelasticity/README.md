# C++20 三维热应力演示

在本目录独立构建。需要 CMake 3.20+、C 和 C++20 编译器。仓库内的 CPM 首次配置时下载并校验 hypre 2.32.0，静态链接，无需 MPI。外层 Q2 算子可选 OpenMP。主库无需配置或链接。

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release --parallel
export OMP_NUM_THREADS=4
./build/examples
./build/examples package cooling
./build/scale plate 32
python benchmark/run.py
```

Visual Studio 多配置构建使用 `build/Release/examples.exe` 和
`build/Release/scale.exe`，PowerShell 中用 `$env:OMP_NUM_THREADS=4`。
离线构建时在配置命令后追加 `-DCPM_hypre_SOURCE=/path/to/hypre-2.32.0`，路径指向包含 `src/CMakeLists.txt` 的解压目录。

## 算例

[examples/main.cpp](examples/main.cpp) 默认运行全部算例，也可指定一个或多个名字。
输出到当前目录的同名 VTU，重复执行会覆盖。几何和材料为合成数据。

| 名称     | 设置与观察量                                                                          |
| -------- | ------------------------------------------------------------------------------------- |
| free     | 非均匀网格，各向同性，25 → 100 °C，三点约束。解析位移为 195×10⁻⁶ 倍坐标，解析应力为零 |
| fixed    | 全节点固定，温变各向异性，分段积分跨越 60 °C，均匀应力为 −C(100) εth                  |
| cooling  | 125 → 15 °C，自由收缩。刚度所有耦合项和六个热膨胀分量非零                             |
| shear    | 参考温度下固定底面，顶面沿 x 平移 2 µm，侧面自由                                      |
| laminate | 温度沿厚度和面内变化的双层悬臂板，左端固支                                            |
| package  | 非均匀厚度基板、局部立方晶体裸片、外围空单元，局部热点，三点约束                      |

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
预置给定位移后只在自由分量上用矩阵自由 Q2 PCG 求解。Q1 辅助空间使用同一网格的角点，
三线性延拓 P 在受约束分量上置零，逐单元组装 PᵀKP。每次预处理先以 0.26、1.05
做两步加权 Jacobi 平滑，将残差通过 Pᵀ 限制到角点。用一个零初值 BoomerAMG V 循环
求校正，延拓后按相反顺序平滑。没有自由角点时仅做平滑。
hypre 使用三个交错位移分量，按未知量做 HMIS 粗化，强连接阈值 0.75，
Extended+i 插值每行至多 4 项，每层一次对称混合 Gauss-Seidel，最粗层高斯消元。
返回前重算真实残差。节点应力按所在材料重新求值 C(T)(Bu−εth)。

[规模实验与限制](benchmark/README.md)
