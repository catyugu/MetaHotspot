# PTA 准静态热应力

在仓库根目录构建。启用 MHS_BUILD_APPS 时生成独立可执行文件，命令行依次接收 PTA 工程、力学 XML 和输出目录。

```sh
cmake -S . -B build -G Ninja -DMHS_BUILD_APPS=ON
cmake --build build --target metahotspot-thermoelasticity
build/apps/thermoelasticity/metahotspot-thermoelasticity cases/simple_steady_cases/simple_steady_case1.xml mechanics.xml results
```

上例的 mechanics.xml 可使用以下示例参数。底面三个分量全部固定。

```xml
<Mechanics>
    <Material name="copper" reference="300" E="110e9" nu="0.34" alpha="17e-6"/>
    <Material name="silicon" reference="300" E="130e9" nu="0.28" alpha="2.6e-6"/>
    <Fix min="0 0 0" max="20 20 0" ux="0" uy="0" uz="0"/>
</Mechanics>
```

## 临时 XML 接口

- 每个参与计算的固体材料按 PTA 材料键匹配。流体只参与传热。热材料图按应用映射前的占位材料键指定统一的力学参数。
- reference 为无应力温度（K）。各向同性输入为 E（Pa）、nu 和 alpha（1/K）。XML 适配器将它们转为刚度矩阵与热膨胀向量。所有系数为常数，沿全局坐标轴定义。
- 张量输入见 [tensor.xml](tests/tensor.xml)。以 stiffness 的 36 个行优先数值（Pa，对称正定）替换 E 和 nu，alpha 提供 6 个数值（1/K）。Voigt 顺序为 xx yy zz yz xz xy，应变和热膨胀使用工程剪切分量，应力使用物理剪应力。
- Fix 的 min 和 max 分别是矩形两角在 PTA 热网格上的零基顶点索引，按 x y z 排列，恰有一个方向索引相等。选取矩形内完整的固体单元面，包含边和面中点。可组合多个矩形。ux、uy、uz 单位为 m，省略的分量自由，重叠约束必须一致。每个独立固体都需消除全部刚体运动。其余外表面零牵引。
- 共形固体网格共享位移节点，接触面视为完全粘结。仅支持小变形线弹性，无惯性、接触或力学反馈。

## 求解和输出

先完成热仿真并保留输出快照，再按快照时间调用 PTA 的单元到节点温度插值。单元内温度用 Q1 插值，位移用 Q2 六面体。矩阵自由 PCG 在各帧复用预条件器，先降阶至 Q1，再用块 AMG 和最粗层 LDLT。只重新组装热载荷。

稳态生成 stress_0.vtu。瞬态从 0 起逐帧编号，含初始值和终点，TimeValue 单位为秒。为避免旧帧混入，请使用新的输出目录。同名文件会被覆盖。

VTU 使用 27 节点三重二次（triquadratic）六面体（VTK 类型 29）。PointData 含 Displacement（m）和 VonMises（Pa）。每个单元在自身节点上用弹性应变恢复应力。输出时按单元复制节点，保留材料界面两侧的应力跳变。

启用 MHS_BUILD_TESTS 且检测到 Python 3 时，可运行以下解析对照测试。

```sh
ctest --test-dir build -R '^Thermoelasticity' --output-on-failure
```
