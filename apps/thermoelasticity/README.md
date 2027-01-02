# PTA 准静态热应力

在仓库根目录构建。启用 MHS_BUILD_APPS 时生成独立可执行文件，命令行依次接收 PTA 工程、力学 XML 和输出目录。

```sh
cmake -S . -B build -G Ninja -DMHS_BUILD_APPS=ON
cmake --build build --target metahotspot-thermoelasticity
build/apps/thermoelasticity/metahotspot-thermoelasticity cases/simple_steady_cases/simple_steady_case1.xml mechanics.xml results
```

上例的 mechanics.xml 可使用以下示例参数。底面三个分量全部固定。

```xml
<Mechanics enabled="true" thermalSolver="FVM" order="1" reference_C="25">
    <Material name="copper" E_GPa="110" nu="0.34" alpha_ppm="17"/>
    <Material name="silicon" E_GPa="130" nu="0.28" alpha_ppm="2.6"/>
    <Fix min="0 0 0" max="20 20 0"
         fixX="true" ux_um="0" fixY="true" uy_um="0" fixZ="true" uz_um="0"/>
</Mechanics>
```

## 临时 XML 接口

- 本应用调用 FVM 传热。前端选择 FEM 或 FDM 传热时应调用对应热求解器。本应用拒绝显式指定的非 FVM 热求解器。
- enabled 省略或为 false 时只求解传热，跳过力学设置校验，写出末态 temperature.vtu。开启后必须指定 order（1 或 2）和全局零热应变温度 reference_C（°C）。瞬态初始温度仍由 PTA 工程决定。旧版按材料设置参考温度的 XML 需要迁移。
- Material 按 PTA 材料键匹配，只校验参与结构计算的固体。流体只参与传热。热材料图按映射前的占位材料键指定统一的力学参数。
- 各向同性输入 E_GPa > 1，−1 < nu < 0.5，alpha_ppm 为 ppm/K，可显式填 0。读取时转为 SI 刚度矩阵和热膨胀向量。
- 完整张量输入仍使用 SI 单位，见 [tensor.xml](tests/tensor.xml)。stiffness 为 36 个行优先数值（Pa，对称正定），alpha 为 6 个数值（1/K）。Voigt 顺序为 xx yy zz yz xz xy，应变和热膨胀使用工程剪切分量，应力使用物理剪应力。
- 前端将选面拆成矩形，每个矩形写一个 Fix。min 和 max 是 PTA 热网格上的零基顶点索引，按 x y z 排列，恰有一个方向索引相等。两种阶次使用同一选面。热边界与位移边界可重叠，互不覆盖。
- fixX、fixY、fixZ 分别控制 ux_um、uy_um、uz_um（μm）。勾选后必须写出数值，默认固定写 0，允许负数。未勾选时标志为 false 或省略，忽略缓存值。每个 Fix 至少勾选一个方向。重叠约束必须一致，每个独立固体需消除全部刚体运动。其余外表面零牵引。
- 共形固体网格共享位移节点，接触面视为完全粘结。仅支持小变形线弹性，无惯性、接触或力学反馈。

## 求解和输出

先完成热仿真并保留输出快照，再按快照时间调用 PTA 的单元到节点温度插值。单元内温度用 Q1 插值。位移使用下表中的六面体单元。两种阶次都使用矩阵自由 PCG，各帧复用预条件器，仅重新组装热载荷。块 AMG 最粗层使用 LDLT。

| order | 位移 | 高斯积分 | 预条件 | VTU 类型 |
|---|---|---|---|---|
| 1 | Q1，8 节点 | 2×2×2 | 按自由分量掩码做代数粗化，逐行构造首个 Galerkin 粗矩阵 | 12 |
| 2 | Q2，27 节点 | 3×3×3 | 降阶至 Q1 后使用块 AMG | 29 |

Q1、Q2 顶层共用谱自适应阻尼块 Jacobi。按单元积分累加节点刚度对角块 D，在自由分量上求逆，约束分量的修正为零。每次构造预条件器时用至多 8 步 Lanczos 估计 D⁻¹A 的最大特征值 θ，取 ω = 4/(3θ)。在粗校正前后各作用一次 ωD⁻¹，内层保留对称块 Gauss–Seidel。θ 为 Ritz 估计，不能保证是谱上界，PCG 仍检查正定性。

Q1 首层只在自由分量相同的节点间插值，按节点距离归一化强连接。若所有自由节点都无法合并且自由度不超过最粗层阈值，直接使用块 Jacobi 预条件。超过阈值仍报粗化停滞。

稳态生成 stress_0.vtu。瞬态从 0 起逐帧编号，含初始值和终点，TimeValue 单位为秒。为避免旧帧混入，请使用新的输出目录。同名文件会被覆盖。

PointData 含 Displacement（m）和 VonMises（Pa）。每个单元在自身节点上用弹性应变恢复应力。输出时按单元复制节点，保留材料界面两侧的应力跳变。

启用 MHS_BUILD_TESTS 且检测到 Python 3 时，可运行以下解析对照测试。

```sh
ctest --test-dir build -R '^Thermoelasticity' --output-on-failure
```
