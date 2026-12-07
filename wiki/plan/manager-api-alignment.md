# Manager API 对齐 TODO

## 摘要

本计划跟踪 MotrixLab 与 IsaacLab、mjlab 的 Manager API 对齐工作。目标是在保留 `torch.compile` 性能、backend-neutral 数据依赖和现有环境生命周期的前提下，降低任务声明和迁移成本。

设计边界见 [Manager API 对齐设计](../design/manager/isaaclab-manager-cfg-adapter.md)。完成状态以 TODO 勾选为准，未勾选条目尚未完成。涉及尚未定稿的接口，必须先完成对应设计确认，再进入实现。

## 1. 范围与约束

- 基线：MotrixLab `4a7ea9c7`、IsaacLab `b39481713`、mjlab `a982b2105`。
- 优先对齐声明方式与使用体验，不承诺原样执行上游 `func(env, ...)` 或完整任务源码。
- 保留 typed cfg 工厂、显式 query/write、持久 tensor、固定 mapping key 和编译阶段；不默认新增 registry、动态 Term class 或 foreign env facade。
- `None` 表示结构删除；零权重不默认裁剪，不擅自承诺跳过计算或冻结状态。
- Event 保留现有时机，仅写清文档；不增加 phase 配置，不为对齐移动 prephysics/interval 调度。
- 本计划不是自动执行全部功能的授权。每个阶段按设计和需求推进，后续候选项不阻塞核心对齐交付。

## 2. TODO

### P0：准备与验收基线

- [x] 完成三个本地快照的 Manager 配置、term、执行器和实际任务用法对比。
- [x] 确定 Event 时机差异仅需文档澄清，不作为运行时改造项。
- [x] 建立对齐设计、分阶段 TODO 与索引。
- [ ] 固化修改前的数值/生命周期验收用例与性能测量入口；选择一个小型模型无关 program 和一个真实 Manager 任务，不复制整套任务作为测试 fixture。
- [ ] 记录基线测量的环境、配置和结果，预先确定可接受回退阈值；没有目标硬件时明确标记性能验收待执行。

### P1：配置入口与简单 term（优先交付）

- [x] 确认首块输入范围为现有 dict/原生分组（events 仍为 dict，sim reset 同时支持 dict），不放宽普通 dataclass；定义字段校验与 `None` 过滤规则。
- [x] 实现统一构建期归一化，保持 term 声明顺序，覆盖 events/sim reset；observation 选项显式排除，非法非空值报错。
- [x] 首块验收：配置裁剪/继承隔离、禁用与省略等价、编译追踪和相关行为回归；不以本项代替整体性能验收。
- [x] 移除 termination 按 cfg 类型唯一的限制，保留 metric 名称冲突诊断，支持同类型多个具名实例。
- [x] 确认 `FunctionalRewardCfg` / `FunctionalTerminationCfg`、默认参数复制、positional-only / keyword-only 绑定及具名错误路径。
- [x] 将 `func + params` lowering 到现有 descriptor/call records，复用 query 收集与 resolver，不逐函数注册、不生成专用 Term class。
- [x] 验证 typed/functional 公式输出、term 顺序、query 合并及 fullgraph/Inductor 融合调用；默认 tensor/kernel-data 构建隔离，显式参数保持 native 借用语义。
- [x] Functional CPU 一次性验收：真实 fused evaluate（4 reward + 2 termination），N=2048/8192，每条路径一张图，预热/原地 query 更新/稳态期间图计数不变；中位耗时约 54/103 微秒，与 native 接近但存在调度噪声，不代表 simulator/GPU 吞吐结论。
- [ ] 设计最小公开 manager 查询接口，提供 active terms、cfg/runtime term、输出及 layout；区分 reward 数值与 runtime descriptor，图外格式化调试信息。
- [ ] 实现查询接口并迁移需要它的实际调用方，不仅增加无人使用的 API 门面。
- [ ] 设计运行期 reward weight 更新入口，明确初始化后的 cfg 修改是否生效、持久 tensor 原地更新和结构修改必须 rebuild 的边界。
- [ ] 实现并验证非零/零/重新开启的数值更新不触发重编译；说明零权重计算成本，不引入未经测量的动态条件优化。

### P2：观测与迁移语义

- [ ] 设计并确认通用 observation 后处理字段、顺序及 group corruption 开关，目标为 `compute -> noise -> clip -> scale -> history`。
- [ ] 盘点具体 term 已有 scale/noise，明确物理单位与迁移转换，避免统一处理与 term 内部处理叠加。
- [ ] 实现后处理的固定调度并进入原有 observation group 编译路径；验证 actor/critic 噪声隔离和操作顺序。
- [ ] 验证 history 只按既有 publication 时钟推进，partial reset、sim-only reset、final preview 和借用 buffer 生命周期不退化。
- [ ] 设计 functional Observation 的固定 shape/size 与 return/out 适配；不得执行任意有副作用函数推断 shape。
- [ ] 按确认后的范围实现 functional Observation，保留 out-style term。
- [ ] 设计并确认配置级 selector 的最小字段、正则与 preserve-order 规则，以及 selector 与 signal/query 的组合方式。
- [ ] 实现 selector 的构建期解析与 query 绑定，覆盖未知名称、顺序和等价 query 去重；不泄露 backend ID。
- [ ] 设计并实现 term 级 truncation 分类，与全局 episode cap 合并，验证 terminated/truncated 同时发生和 final observation/bootstrap 所需结果。
- [ ] 明确 observation group 与 RL role 的映射位置，按真实迁移需求支持 actor/critic 命名；验证冲突，避免 core tensor 别名复制。

### P3：生命周期文档与真实任务验收

- [ ] 在 [Manager Runtime](../design/manager/runtime.md) 明确 step/interval event 的执行位置、数据快照和写入生效时点，不改变执行顺序。
- [ ] 以 command resample/wrap 边界核对 reward、下一步 observation、派生缓存及 final observation 的帧语义；发现可复现问题再单独设计修复，不做无证据的生命周期重写。
- [ ] 选择一个实际任务展示声明复用、functional term、selector 和观测处理；只迁移有收益的 term，复杂 typed 工厂继续保留。
- [ ] 更新任务编写指南与迁移说明，列出明确支持和不支持的上游能力；修改双语用户指南前加载对应文档 skill 并安排独立规范审查。
- [ ] 执行相关快速行为测试、真实 Inductor 回归和 simulator 集成，分开记录实际通过、skip 与未执行项。
- [ ] 完成下述性能验收并比较基线；审查最终 diff 和公共接口，不以静态检查替代运行验证。
- [ ] 完整交付后把长期契约留在设计/用户文档，删除本计划并更新索引。

## 3. 后续候选：先明确需求，不直接编码

以下不是首轮核心交付项。只有真实任务需要时才细化设计与计划：

- [ ] 独立 curriculum term：评估 command 中已有课程逻辑的复用需求，先定义 reset 前统计、per-step 更新与可写数值参数。
- [ ] 通用 stateful term：明确 update/reset 时钟、零权重期间状态和额外 observation compute 的纯读要求。
- [ ] 独立 metric 声明与 last/max/mean/sum 回合聚合，优先复用现有 metric 所有权机制。
- [ ] startup/reset event、delay、非拼接高维 observation，仅按具体任务扩展。
- [ ] substep controller：先区分原生 actuator target hold 与每个物理子步重新计算，不默认在 Python 展开 substeps。

## 4. 验收矩阵

| 层次 | 必需证据 | 不可替代项 |
| --- | --- | --- |
| 构建/行为 | 顺序、默认参数、None、同类型多实例、query、shape、错误路径、状态隔离 | 不用固定任务调参数值充当正确性依据 |
| 生命周期 | partial/episode/sim-only reset、history、final obs、term truncation、command 边界 | 不仅验证实例能创建 |
| 追踪 | eager/compiled parity，代表 program 的 fullgraph 可追踪性 | `backend="eager"` 不代表 Inductor 或性能通过 |
| 热更新 | 允许的 tensor 参数修改生效；稳定调用期间图编译计数不增加 | 修改 Python cfg 字段不等于 runtime 已更新 |
| 实际编译 | 真实 Inductor 执行与重编译诊断；reset K 覆盖 1、变化的 K 和全批 | 不要求动态 reset K 与静态热路径拥有相同图数量 |
| 性能 | 冷启动、热稳态、不同 reset 密度、各 manager 阶段与端到端吞吐 | 无实际硬件测量不得声称无性能回退 |

性能记录须包含设备、Torch/编译配置、线程数、num_envs、seed、reset 分布、warmup、重复次数及波动。比较时保持公式、观测布局和 query 集合等价；API 对齐与任务数值迁移分开测量。若有明显回退，先定位 graph break、重编译、额外 tensor 分配、query/write 次数，再决定是否调整实现。
