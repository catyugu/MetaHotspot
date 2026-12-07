# 数据流与设计原则

## 核心对象与生命周期

| 对象 | 职责 | 生命周期 |
| --- | --- | --- |
| `FomDefinition` | 几何、材料、热源、边界、探针和参考温度 | 可变输入；由 XML reader 或 C/Python 构造接口填充 |
| `mhs::model::Fom` | 共形网格、材料与积分数据、编译表达式和冻结流场 | `compile_fom` 的独立结果；供重复装配和求解使用 |
| `Operators {K, C, f}` | 当前状态和时刻的线性化系统 `C dx/dt + K x = f` | 热求解工作区持有；重复装配只刷新数值，单次导出独立拥有 |
| `Erom` | 模态算子、局部 AABB、可连接 Surface/Facet、热源及输出 | XML v3 读取后不可变、可共享 |
| `ProjectDefinition` | FOM/EROM 资产实例、平移、源功率与表面条件覆盖、接触热阻 | 可变工程输入 |
| `Project` | 只读实例、自由度偏移、共享面片分割及逐 Facet 索引 | `compiler::compile_project` 的独立结果 |
| `Solution` | 最终混合状态、可选状态历史和 `OutputTrace` | 独立拥有求解结果 |

`compile` 不修改输入；`assemble` 和 `solve` 不修改编译模型。C opaque handle 和 Python wrapper 负责所有权与转换。Python 返回的 NumPy/SciPy 数据在 native handle 销毁后仍有效。

## 编译与装配

| 阶段 | 输入 | 输出与规则 |
| --- | --- | --- |
| PTA 几何解析 | Layer / Block / Rect 和几何变量、算术表达式 | 应用层独立求值为 SI 米下的区域；同层后出现的 Block 覆盖前者，核心仅接收数值几何 |
| 共形网格编译 | Cartesian `MeshSpec` 与物理区域 | 校验坐标轴及盒面对齐，生成 `ConformalMesh` 的双向单元索引、外露面、材料和源项 |
| 边界切分与绑定 | 外露面与热、流体边界区域 | 联合切分矩形，每片保留 owner 和热边界组，流体标签用于预处理，后定义的区域优先 |
| 表达式编译 | 材料、源、边界运行时表达式 | `CompiledExpression`；线程模型见 [expr-api.md](expr-api.md) |
| 流体预处理 | 流体单元、网格邻接和外表面上的流体边界 | 求解压力场，生成冻结密度、流体单元三个正方向及外表面的体积流量、入口温度和流固换热因子 |
| 容量与体热源装配 | 单元几何、材料、状态和时间 | `rho c V` 及逐单元热源积分 |
| 导热与边界装配 | 网格邻接、材料与外边界条件 | 沿三个正方向各装配一次 TPFA 连接，外边界迹由局部方程求解并凝聚 |
| 流体能量装配 | 冻结流量、状态和材料 | 上风对流和入口能量贡献，直接追加到主装配的矩阵条目与 RHS；使用与容量装配一致的冻结密度和当前比热，无中间增量对象 |

当前 TPFA 适用于轴对齐长方体、相邻中心沿面法向对齐及对角导热张量。单元尺寸、中心、体积和六方向邻居直接由坐标轴及索引给出。网格外缘和相邻位置为空的单元侧面均属于外表面。

`SourceTerm` 保存 CellId 和源表索引。当前共形体编译路径要求所有落在网格内部的几何盒面与对应轴顶点平面对齐（容差 `geometry_eps`）；不满足时拒绝编译。每个有效单元按照有序体区域的覆盖关系确定唯一材料与热源，源项在单元中心计算，以单元体积为权重。热与流体边界在共同的几何切分上分别采用后出现条件覆盖前者的绑定，重叠矩形按并集计量；同一单元上的不同入口分别累计质量流量与焓。压力条件施加于投影面积，质量流量按选中面积分配；未指定的入口温度取模型参考温度。

内部面以 `(CellId, Axis)` 标识，沿轴正方向保存唯一的带符号体积流量（m³/s）；`FluidBoundaryFlux` 以原始 `FacetId` 标识外部面，流量沿外法向为正。流率为负时按入口温度向 RHS 加焓，为正时按单元温度出流并贡献矩阵对角项。压力边界的流向由压力解确定。每个水力连通分量使用同一参考密度（参考温度、t=0）；不相容的空间密度在编译时拒绝。冻结密度同时用于流量到质量流率的转换和流体热容量。无压力边界的分量必须满足指定流量平衡，并固定一个压力基准；封闭无驱动腔的流量为零。跨组件接触仅传热，不建立水力连通。

## 求解与输出

应用与 API 层负责编译单组件或多组件工程，求解器不依赖编译器。公开 C++ 入口 `mhs::solver::solve(project, study, initial_state, options)` 位于 `solver/solver.hpp`。内部驱动 `solve_system`（`src/solver/solve.hpp`）通过 `SystemAssembler(state, time)` 刷新调用者持有的 `Operators`，返回引用在下一次装配前有效。热求解的局部 `ThermalAssembler` 绑定只读模型，私有持有算子和缓存，一次建立 `K/C` 的模式和材料求值缓冲区，逐次清零并填充数值。`C` 保留统一稀疏矩阵表示。非线性求解器消费只读 `LinearSystemView`，矩阵及 RHS 由工作区持有。瞬态一次建立 `K/C` 的联合模式，后续通过 `add_scaled_into` 原地更新 `A=K+αC`，支持非对角 `C`；初始联合模式必须覆盖整个求解期间的结构。稳态在 `t=0` 求解；瞬态由私有 AdaptiveTimeStepper 控制自适应 BDF1/2 步长与阶数，`SolveOptions` 同时提供线性、非线性求解参数以及时间容差和最大步长配置。输出时刻独立于求解步，observer 接收稠密插值生成的中间状态及真实积分终点。

探针初始化时定位控制体，记录时由局部邻域重建温度；共享面上的点选择下角坐标按字典序最大的控制体。单元状态按 CellId 访问，FOM 历史保存单元温度，EROM 历史保存模态坐标。应用层由编译后的网格索引计算 VTU 顶点，并在同一网格的顶点上插值 XML 节点温度。

## 混合工程

FOM 的 `ExteriorFacet` 保存几何、所属单元和热边界组。`boundary_offsets` 给出每个有效单元的连续 FacetId 区间。

`ComponentInstance` 保存 `shared_ptr<const Fom/Erom>` variant、平移和稠密可选实例覆盖；组件身份统一为 `components` 数组下标。FOM 的源表达式归资产；EROM 的 `powers` 以 SourceId 指定总功率，未指定的源为零。`boundaries` 以 BoundaryGroupId 指定未被接触覆盖部分的环境条件，FOM 未覆盖的边界沿用资产条件，EROM 未指定的表面绝热，不修改共享资产。

`compile_project` 按轴、平面和切向空间索引匹配相反法向的外表面。`Contact` 保存两侧索引、接触面积和热阻。每个被分割的面保存一份组件局部坐标下的 `FacePatch` 序列，接触面片携带对应的接触下标，供边界装配和探针重建共用。工程对每个接触面片只装配一次。EROM 仅保存可连接表面的 Facet；非训练表面的贡献已固化在降阶算子中，不参与接触匹配或诊断。

`ThermalAssembler` 组装 FOM 内部与剩余外边界，`ProjectAssembler` 合并组件算子并用两侧温度映射装配接触。FOM 外部接触采用法向半单元 `d/k`，内部流固面另用冻结流场的膜阻；跨组件接触不承担水力连通或流固膜模型推断。单 FOM 工程直接返回局部装配结果。全局 CSR 模式用连续缓冲区两遍构建；EROM 使用保存的连续半单元热阻向量 `R`，FOM 保留逐次求值的热阻。

观察量在 `project_output.cpp` 单独计算，不读取装配器上次求值的状态。求解入口将均匀初温填入 FOM 状态，并将 EROM 第一模态坐标设为绝对初温，其余坐标为零。调用者也可给出完整初态。所有 `OutputTrace` 共用 `snapshot_times`，由 `(组件下标, OutputId)` 查询。C++ 的 `SolveOptions::store_snapshot_states=false` 可只保留时间、输出轨迹和最终状态；默认仍保存全状态历史，C/Python 结果契约不变。

## 输入与数组约定

- C++ 的 `MeshSpec`、C 的 `mhs_model_set_cartesian_mesh` 和 Python 的 `Fom.set_cartesian_mesh` 只接收笛卡尔网格顶点规格，坐标使用 SI 米。编译器生成紧凑的单元编号以及分片后的外表面。
- C/Python 的 `facet_count` 统计外表面分片。`facet_owner`、`facet_normal`、`facet_axis` 和 `facet_coordinate` 为 `(facet_count,)`。法向为沿 `facet_axis` 的符号 −1 或 +1。`facet_bounds` 为 `(facet_count, 4)`，每行为 `[a_min, a_max, b_min, b_max]`，按升序切向轴排列（YZ、XZ、XY）。`cell_min` 和 `cell_max` 为 `(cell_count, 3)`。
- 面片面积由切向区间长度相乘得到，单元至面的距离为法向半边长。同一单元侧面可有多个外部 Facet。跨组件非匹配表面按共面矩形交集建立接触面片。
- 几何、材料、`K/C/f`、`state` 和 `state_history` 按 CellId 排列。Python `Solution.state` 和 `state_history` 返回对应数组。
- `FomDefinition::sources` 每项包含名称和体积功率密度表达式。`Compiled.source_operator(state, time)` 按物理源返回稀疏功率列。
- 原生 EROM 提取接收 FOM 热边界组索引及各组 HTC 范围。每个 Surface 记录 HTC 范围及连续 Facet 区间；`facets`、`R` 和 `Vb` 的行共享全局 FacetId。几何坐标以有效网格 AABB 最小角为原点，资产显式保存 AABB 尺寸。训练和装配逐面计算精确 HTC 导通率 $A_f h/(1+R_f h)$。

函数在编译阶段统一构造求值器：分段线性要求至少两个点，按横坐标排序，并拒绝重复横坐标和非有限值；周期分段常数要求非空值和有限正周期。表达式解析失败立即抛出异常，不保存失败求值器。所有探针值共用 `Solution::snapshot_times`；XML 输出显式接收这份时间序列。

Python `Compiled.info` 只获取标量元信息，`Compiled.fields` 在首次访问时复制几何、材料索引与源投影数组。两者独立缓存；`cell_count` 和 `default_state()` 无需复制网格。

## 索引约定

- 数量、循环位置和数组偏移使用 `std::size_t`。
- `core::EntityIndex = uint32_t` 保存实体引用，model 的各类 `Id` 是其语义别名；无效引用显式使用 `core::invalid_id = UINT32_MAX`。
- `core::SparseIndex = int32_t` 用于 CSR 存储，`Triplet` 是聚合类型。第三方索引类型留在实现文件中。
- C ABI 对应 `mhs_index_t`、`mhs_sparse_index_t` 和 `size_t`；Python 索引数组对应 `np.uint32` 和 `np.int32`。

## C API 契约

- PTA XML 网格读取留在 CLI 应用侧，通过独立的 `MeshSpec` 传给编译器；PTA 文件格式与导入逻辑不进入内核或公开 API。
- `mhs_compiled_copy_fields` 导出单元、Facet 及热源投影数据；`mhs_operators_copy_k/c` 直接复制 CSR，布局为 `row_ptr[state_count+1]`、`col_idx[nnz]`、`values[nnz]`；Python `assemble()` 返回 SciPy CSR，需要 CSC 的算法自行转换。
- `mhs_solution_info_t.converged` 和 Python `Solution.converged` 暴露求解收敛结果。API 成功表示调用完成，收敛状态由该字段判断。
- 流体边界与热边界使用相同的区域数组；入口温度用可空指针表示，NULL 取参考温度。Python 保留原有单区域调用和 `None`。删除无操作的流体边界类型；空区域条件报错。
- 输入数组和字符串由库复制；输出数组由调用者分配。四类句柄独立拥有对象，析构允许 NULL。创建句柄的调用在验证参数前将有效的输出地址清零。
- 成功的 status 调用清空当前线程错误；失败调用替换错误，查询和析构保留错误。初始状态仅允许 NULL/0 或完整的逐单元数组。
- 网格规格原子替换，任何坐标轴校验失败均保留先前规格；Python 同时接受数组与可转换为 float64 的一维序列。
