# C++20 三维热应力演示

在本目录独立构建。需要 CMake 3.20+、C++20 编译器。使用 Eigen 5.0.0，未找到时由 CPM 获取。无需 MPI，可选 OpenMP。主库无需配置或链接。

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
离线构建时在配置命令后追加 `-DCPM_Eigen3_SOURCE=/path/to/eigen-5.0.0`，路径指向包含 `Eigen/Sparse` 的解压目录。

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
温度插值只用于给定热载荷与材料参数。位移系统在完整 Q2 空间中求解。
预置给定位移后，双精度 PCG 仅更新自由分量。外层算子直接在积分点计算刚度作用。
返回前重算真实残差。节点应力按所在材料重新求值 C(T)(Bu−εth)。

## 单前驱块 FSAI 与嵌套 Q1 校正

Q2 算子保持矩阵自由。预处理器构造时，每个单元仅计算 27 个节点对角块和 54 个轴向相邻块。
每条轴向边在该方向恰有一个中点端。以另一端为列、中点端为行计算，必要时转置到统一方向。
按单元八色并行累加双精度块，同色单元无共享节点。无需按材料或尺寸缓存单元矩阵。

令 D_i 为自由分量上的节点对角块。从最多三个轴向前驱中选取使
tr(D_i⁻¹ A_ij D_j⁻¹ A_ji) 最大的正分候选。令 B_i = A_ij D_j⁻¹，
S_i = D_i − B_i A_ji。无前驱时取 B_i = 0、S_i = D_i。
用单位块下三角矩阵 G（非对角块为 −B_i）形成 Gᵀ diag(S_i⁻¹) G。
持久保存的 B_i 和 S_i⁻¹ 使用单精度，临时耦合块在构造 Q1 层之前释放。

PCG 每步将上述细层校正与 P V Pᵀ 校正相加。P 为 Q1 到 Q2 的三线性延拓。
V 是对 Q1 系统的乘性 V 循环。非末层统一做一次前向块 Gauss–Seidel、递归残差校正、
一次反向块 Gauss–Seidel。最粗层用稀疏 LDLᵀ。设置 Q1_VERIFY=1 可检查首层 Galerkin 一致性。

粗化保留外露单元面和约束所在的坐标平面。若保护平面阻止继续粗化且仍超过最粗层阈值，
程序会报告错误。适用范围限于本演示的轴对齐网格。

[规模实验与限制](benchmark/README.md)
