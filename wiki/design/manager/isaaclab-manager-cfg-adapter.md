# Manager API 对齐设计

## 摘要

本设计定义 MotrixLab 与 IsaacLab、mjlab 在 Manager 任务声明和使用体验上的对齐方向：降低自定义 term 的样板成本，统一配置归一化、观测后处理与参数更新边界，同时保留显式 simulator query/write、状态所有权和 `torch.compile` 融合执行。对齐不等于加载任意上游任务源码，也不要求复制上游 environment object model。

本文描述目标边界，不表示所有能力已经实现。实施与待确认细节见 [Manager API 对齐 TODO](../../plan/manager-api-alignment.md)。现有运行契约仍以 [Manager Runtime](./runtime.md)、[Manager Task API](./task-authoring.md) 和 [Torch 执行器](./torch-executor.md) 为准；具体接口设计先确认，再编码。

## 1. 基线与现状

比较基线为本地 IsaacLab `b39481713`、mjlab `a982b2105`、MotrixLab `4a7ea9c7`，不承诺覆盖所有上游版本。

- IsaacLab/mjlab 的无状态 term 主要采用 `func + params`；MotrixLab 使用 typed cfg 工厂创建 dispatch descriptor。
- MotrixLab 的 Dynamo 直接追踪持久 context、dataclass 属性、固定 key 的 dict 和 tensor 操作，无需为每个函数生成新的 Term class。
- Reward/Termination/Observation 可通过 term 参数自声明 `SimDataQuery`，不只依赖任务集中声明。读侧契约见 [SimDataQuery 编译](./sim-read-program.md)。
- MotrixLab 已支持任意命名 observation group（要求存在 `policy`），以及 term/group history、partial reset 和 final observation preview；RL 消费侧对 `policy`/`value` 有角色约定。
- 两个上游快照都在构建时保留零权重 reward，在 compute 时跳过；`None` 才表示结构删除。MotrixLab 当前仍计算 term，再乘运行时权重。
- MotrixLab event 目前支持 prephysics step 与 interval；sim reset 有独立的 compact write pipeline。

## 2. 保持不变的边界

```text
用户声明（typed cfg / functional cfg）
  -> 构建期归一化、签名绑定、依赖解析
  -> 原生 term descriptor / resolver call records
  -> 持久 ManagerContext、tensor 与固定结构的调度计划
  -> 现有 Torch 编译阶段和 simulator read/write program
```

- 不在热路径解析配置、正则 selector 或反射函数签名。
- 不把完整 environment、任意 simulator callback 或隐式读写依赖引入数值 term。
- 不因表面 API 对齐退回逐 term eager 执行；保留现有 prephysics/evaluate/observation group 编译边界。
- 不以修改 mapping key、替换状态对象或改变 tensor shape 的方式实现数值参数热更新。
- 不增加无具体消费者的 foreign adapter registry、动态类生成器或兼容中间版本的别名层。
- Action/Command 的 typed 构造和显式生命周期继续保留，不伪装成无状态 callback。

## 3. 优先对齐范围

### 3.1 配置归一化

首块实现统一有序 dict 与现有原生 typed 分组的归一化，允许 term 字段为 `None`，在调用工厂前过滤。Events 保持 dict 入口，sim reset 支持 dict 和 `ManagerResetCfg`；observation 的组级选项显式排除，不再静默忽略其他非法字段。声明顺序决定 layout，不得隐式排序。不接受任意普通 dataclass；更宽的结构化 `@configclass` 入口需要单独确认，不属于首块实现范围。

相同 cfg 类型允许以不同名称重复实例化；termination 的类型唯一限制应收敛到实际需要唯一的资源（例如 metric 名称）。配置复用不得导致不同环境共享可变 runtime state。

### 3.2 Functional term

为无状态 Reward/Termination 提供原生 `func + params` 入口。函数首参数仍为 `ManagerContext`，参数值显式提供静态值、tensor、kernel-data 或 simulator query。构建期绑定默认值、位置与 keyword-only 参数，生成固定调用描述，错误包含 group/term/param 路径。

公开配置名为 `FunctionalRewardCfg`（含 `weight`）和 `FunctionalTerminationCfg`。`func` 只接受普通同步 Python 函数，不接受 callable class、bound method、partial、协程、生成器及可变参数签名。`params` 按名称提供，允许 positional-only 参数；未给出的默认值在每次构建时复制，显式 tensor/kernel-data 参数按现有 native 参数契约借用，不承诺 runtime 隔离或热更新。参数沿用现有标量、数值 tuple、tensor、kernel-data 和 `SimDataQuery` 白名单，不接受任意容器或隐式依赖。

构建结果仍为原生 `RewardTerm`/`TerminationTerm`：`args` 保存所有参数值，尾部值按固定 `keyword_names` 对应 keyword-only 参数。Query 收集遍历同一 `args`，resolver 将其解析为 tensor，并在调用记录中保留固定关键字名。Dynamo 追踪固定调用，编译图外不增加逐 term eager 调度，也不生成专用 Term 类。

若直接通过 OmegaConf structured 序列化含 callable 的配置，需显式 `allow_objects=True`；普通 YAML 不能序列化任意 Python 函数。现有训练 CLI 通过 registry 构造环境配置，不把环境 term callable 放入训练控制配置快照，不需要为此改全局 Hydra flags 或引入字符串函数 registry。

不通过 `command_name` 等参数名推断特殊语义；固定字符串 lookup 可由 Dynamo 追踪。复杂模型解析继续使用 typed cfg 工厂。Observation 的 functional 入口需先明确固定输出宽度与 return/out 两种形式的适配，不通过执行任意有副作用函数探测 shape。

### 3.3 参数更新与零权重

区分三类参数：构建期 Python 常量、可原地更新的持久数值 tensor、需要重建 program 的结构参数。公开更新接口应明确支持字段及生效时机，不承诺修改任意 cfg 都自动传播。

`None` 是结构删除，`weight=0` 是数值关闭，不默认按零权重裁剪。零权重是否跳过计算、对有状态项的影响及实现成本，需单独设计和测量；不能用乘零代替状态冻结或安全跳过的承诺。

### 3.4 Observation pipeline

建立通用后处理契约，目标顺序为 `compute -> noise -> clip -> scale -> history`，为 group 提供 corruption 控制。可选 processor/delay 仅在存在具体需求和独立设计后扩展。

将现有具体 term 内部的 scale/noise 迁移时，必须记录噪声单位并转换参数，避免重复处理或改变既有任务分布。保留 publication/history/reset/final preview 的所有权与时钟语义。

### 3.5 Selector、truncation 与可发现性

- Selector 仅表达对象选择：entity、名称/正则、顺序；结合明确 signal 解析成 query 或固定索引。不同 backend 的整数 ID 不作为通用任务契约。
- 支持 term 级 termination/truncation 分类，并与全局 episode cap 合并，复用现有 final observation 和自动 reset 流程。
- 提供一致的 active terms、cfg/runtime term、输出和 layout 查询，调试输出留在图外。
- observation role mapping 在导入/RL adapter 边界设计，不在 core 复制 `actor`/`policy` 或 `critic`/`value` tensor。

## 4. Event 与生命周期

保留 MotrixLab 当前 Event 执行时机。`mode="step"` 在 prephysics 阶段与 action processing 一起编译，合并写入后推进物理；与 mjlab 的时机不同不构成 API 缺陷。

本轮只补充执行顺序、读取快照时点、写入生效时点和迁移注意事项的文档，不新增 phase 配置，不为对齐调整执行顺序。startup/reset 模式仅按真实任务需求另行设计。

Command 的 update/advance 分离、sim-only reset 与 episode reset 的区分继续保留。后续如扩展 curriculum/stateful term，应先定义调用时钟、当前帧/下一帧以及回合统计口径，不能让 observation compute 隐式推进状态。substep controller 不因 process/apply 方法名相似就承诺等价。

## 5. 验收原则

- typed 与 functional 声明具有一致的输出、顺序、query、layout 和 reset 行为。
- 轻量追踪测试检查可编译性；真实 Inductor 与硬件性能验证分层执行，不能以 eager backend 的 fullgraph 测试代替性能验收。
- 可热更新的数值参数确实改变输出且不触发重编译；结构更新明确要求 rebuild。
- 比较基线与改动后的冷启动、热稳态、reset 密度和端到端吞吐，记录设备、线程、批量、重复次数与波动。
- 不将已有 history、任意 group 或 compile 支持列为新完成的功能；不把上游 API 相似视为数值或生命周期等价。
