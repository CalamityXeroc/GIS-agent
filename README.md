# GIS Task CLI

面向 **OpenGeo 零授权地理栈（Windows / Linux / macOS）** 与 **ArcGIS Pro（Windows 可选商业后端）** 的通用 GIS 任务求解平台（Harness v2）。

- **零授权全链路开箱可用**：无 ArcGIS Pro 机器通过 `python install.py --geo`（或 `pip install -e ".[primitives,cartography]"`）即可运行 FastGeo 常驻地理栈 + 模块 C 19 个确定性专家原语 + 模块 D 无头出版级制图 + 合规提示 + 离线成果包 + Web GIS 工作台。
- **ArcGIS Pro 双轨兼容（可选）**：已适配 **ArcGIS Pro 3.7**（Pro 3.7.0.1901 / Python 3.13，真机实测通过），并保留 **3.6** 兼容；解释器与制图样式目录按实际安装自动发现，不写死安装路径（仅 `.aprx` 与 ArcPy 专属配方需要 Pro）。

## 架构概览

单一引擎（Harness v2）：**执行前空间数据体检 + 有界观察-决策-执行循环 + 确定性专家原语/制图闭环 + 物理守恒与溯源门禁**。

```
src/gis_cli/
├── engine/              # 核心引擎：循环 / 工具面 / 验收 / 自修复 / 三车道 TTC
│   ├── loop.py          # 有界循环：观察 → 决策 → 执行，含预算、守卫与按需披露
│   ├── tools.py         # 22 个内置工具（默认 slim 分层工具面，支持全量 full 切换）
│   ├── ttc_config.py    # 三车道 --profile 档位（standard / verified_single / high_assurance）
│   ├── ttc.py           # 多路径 TTC 调度器（high_assurance 车道）
│   ├── llm_client.py    # 模型客户端：流式 / 熔断 / 降级 / 用量统计
│   ├── tool_codec.py    # 工具协议自适应（原生 tool calling ↔ JSON）
│   ├── repair.py        # 代码自修复（traceback 回喂）
│   ├── verifier.py      # 验收：结构断言 + 物理守恒门禁 + 语义核对 + 图面识图
│   ├── project_log.py   # 项目日志（相关性 + 最近 混合检索）
│   └── runner.py        # 装配入口 build_engine()
├── forensics/           # Harness v2 模块 A：执行前强制空间数据体检（CRS/栅格/拓扑/台账）
├── review/              # Harness v2 模块 B + 复核：invariants.py 物理守恒硬门禁 / refutation.py 确定性反证 / hetero_critic.py 异构 Critic
├── primitives/          # Harness v2 模块 C：6 族 19 个确定性 GIS 专家原语（可选延迟导入）
├── cartography/         # Harness v2 模块 D：双后端出版级制图（无头 Python + ArcGIS Pro / H1–H14 硬门禁 / CIEDE2000 / 10 维 VLM 盲评自动重绘）
├── runtime/             # 双引擎运行时与血缘溯源
│   ├── router.py        # DualEngineRunner：FastGeo 主通道 + ArcPy 按需懒启动
│   ├── fast_geo_runner.py # 零 ArcPy 常驻轻量地理栈通道（自动发现 .venv-geo / GIS_FAST_PYTHON）
│   ├── kernel.py        # ArcPy 持久 Jupyter 内核（一次 import，跨步状态）
│   ├── code_runner.py   # 内核优先 + 子进程兜底 + 覆盖前自动备份
│   ├── provenance.py    # AST 执行血缘采集与 decisions.json 溯源绑定（模块 B）
│   ├── error_memory.py  # 常见故障 → 修复建议
│   └── hygiene.py       # 交付卫生（过程文件 / 重做残留）
├── compliance/          # 地图合规提示与阻断闸门（rules.yaml：info / warn / block）
├── report/              # 离线成果包（单文件 HTML ≤20MB / PDF / 溯源卡）
├── datacatalog/         # SQLite 数据目录（字段名 / 坐标系 / 范围 + 后台预热）
├── envcheck/            # 双轨环境自检（doctor.py：OpenGeo 零授权栈 + 可选 ArcGIS Pro）
├── web/                 # 本地 Web 服务（FastAPI）：datasets / profile / rows / distinct / raster bands / raster image / preview
├── recipes/             # 47 个内置 GIS 方法论配方（自带验证断言 + 蒸馏/回放生命周期）
├── templates/           # 模板引擎（配套仓库根 templates/ 下 11 个工作流模板 manifest，其中 7 个支持零授权 GDAL 运行）
├── ingest/              # 底图 / 边界 / CSV 坐标 / 多格式数据接入
├── ui/                  # 终端界面（转录 / 状态行 / 输入框 / 命令）
├── trace/               # 每次 run 的 JSONL + Markdown 报告
├── requirements/        # 需求抽取（任务书 → 可验收清单，slim 下自适应触发）
├── skills/              # SKILL.md 技能（渐进披露，run_skill 读全文）
├── packs/               # 统一扩展包格式（gispack：配方 + 模板 + SKILL.md 静态门禁与安装卸载）
├── mcp/                 # 纯标准库 stdio MCP Server（6 个受控工具）与外部只读 MCP Client
└── agent/               # CLI 入口（chat / loop / mcp / pack / doctor / web / init / resume-run / distill / reload-skills / benchmark-models）
```

Web 控制台前端是独立的 `web/` 工程（Vite + React + MapLibre）：

```
web/
└── src/components/gis/    # 「数据资产」GIS 工作台前端（目录树 / 图层栈 / 地图 / 右 dock / 属性表 / 状态栏）
```

### 一次任务的执行链路

```
用户任务
   ↓
执行前空间数据体检（模块 A：CRS 真伪 / 分类与连续栅格 / 拓扑 / 台账）+ 需求抽取
   ↓
┌─ 有界循环（max_turns / 整跑截止 / slim 或 full 工具面）───┐
│  模型决策 → 执行代码 / 模块 C 原语 / 模块 D 制图 / 配方    │
│    ↑                              ↓                        │
│    └── 代码失败自动修复（traceback 回喂）                  │
└────────────────────────────────────────────────────────────┘
   ↓
强制验收（结构断言 + 模块 B 守恒与溯源硬门禁 + 可选反证/Critic + 语义核对 + 图面识图）
   ↓ 不过 → 带缺口反馈继续修（有次数上限）
交付 + 离线成果包（HTML/PDF）+ trace + 血缘记录 + 项目日志
```

### 设计要点

- **零授权全链路可运行**：Windows / Linux / macOS 无需 ArcGIS Pro 授权即可通过 OpenGeo 地理栈跑通数据处理、19 个专家原语、无头出版级制图、合规提示、离线成果包与 Web 工作台；ArcGIS Pro 为可选商业后端
- **分层工具面（P1-0 瘦身）**：全量内置 **22 个工具**；默认启用 `slim` 精简核心面并按工作区特征条件挂入工具，大幅压低首轮提示词与 schema 占用，可通过 `GIS_AGENT_TOOL_SURFACE=full` 或配置 `engine.tool_surface = "full"` 一键切换全量面
- **有界与可验证**：轮次、诊断次数、修复次数、单步超时与整跑截止时间均有硬上限；验收不通过就不算完成（`completed` ≠ 过验收）
- **可归因与可恢复**：每次 run 均落盘 trace、`provenance.json` 与 `model_proof`，`scripts/latency_report.py --cost` 看耗时与用量；`ask_user` 暂停或中断后可通过 `resume()` / `giscli resume-run` 续跑

## 当前已实现能力

**Harness v2 核心模块（A–D）**
- **模块 A（`forensics/`，执行前空间数据体检）**：在动手计算前自动体检坐标系真伪与偏移（含中国 CRS / GCJ-02 特征指纹）、分类栅格 vs 连续栅格识别、矢量拓扑异常与属性台账异常，避免后续分析建立在错误假设上
- **模块 B（`review/invariants.py` + `runtime/provenance.py`，守恒硬门禁与血缘溯源）**：默认开启的纯确定性零误报硬门禁（0 LLM token），覆盖 5 类阻断规则（`CRS_LIE_UNRESOLVED`、`CATEGORICAL_VALUE_CORRUPTION`、`CONSERVATION_OR_AREA_VIOLATION`、`TOPOLOGY_OVERLAP_UNHANDLED`、`PROVENANCE_DECISION_CONFLICT`）；配套 AST 静态提取与产物实测血缘（`.gis_agent/provenance.json`），自动核验并可回填 `decisions.json` 溯源声明
- **模块 C（`primitives/`，6 族 19 个确定性 GIS 专家原语）**：通过 `run_primitive` 工具或 `gis_cli.primitives` 调用，全部可选延迟导入，缺失依赖时结构化提示而不阻塞核心引擎：
  - **C1 水文地形（4 个）**：`dem_hydro_preprocess` / `snap_pour_and_watershed` / `stream_network_strahler` / `terrain_metric`
  - **C2 3D 立交路网可达性（3 个）**：`build_clean_road_network` / `isochrone_service_area` / `e2sfca_accessibility`
  - **C3 空间统计 / FDR / 克里金（3 个）**：`optimal_spatial_weights` / `moran_gi_fdr` / `kriging_with_diagnostics`
  - **C4 栅格守恒（3 个）**：`align_and_resample_raster` / `landuse_transition_matrix` / `conserved_count_upscale`
  - **C5 中国 CRS / GCJ-02 纠偏（3 个）**：`detect_and_fix_china_crs` / `gcj02_bd09_rectify` / `datum_transform_7param`
  - **C6 异构数据接入（3 个）**：`normalize_netcdf_cf` / `read_gdb_with_domains` / `ingest_cad_dxf`
- **模块 D（`cartography/`，双后端出版级制图）**：支持 **无头 Python 后端（`render_py.py`，零 ArcGIS Pro 依赖）** 与 **ArcGIS Pro 后端（`apply.py`，交付可编辑 `.aprx`）**；统一采用 facts → LayoutSpec → render → qc 管线，内置 **H1–H14** 确定性版面与物理合法性硬门禁、**CIEDE2000（ΔE00 ≥ 15）** 色盲安全色差检验，以及 **10 维 VLM 盲评（`s8_carto_10d`）+ 白名单 `patch_spec` 自动重绘闭环**

**三车道 `--profile` 算力与质量档位**
- `standard`（**A 道**，默认）：主力薄输入档，`best_of_n=1`、`reasoning_effort=low`、不启用反证与异构 Critic，适合日常高效求解与同算力公平对照
- `verified_single`（**B 道**）：与 A 道同算力（`best_of_n=1`、`reasoning_effort=low`），在 `finish` 验收链启用确定性反证（`refutation=True`），不额外增加模型并发开销
- `high_assurance`（**C 道**）：高保障档，`best_of_n=4`、`reasoning_effort=max`，启用多路径 TTC 调度（`TTCScheduler`）、确定性反证与异构 Critic（`hetero_critic=True`），最多 3 轮制图重绘
- 可通过 `giscli loop "..." --profile <档位>`、`giscli chat --profile <档位>`、环境变量 `GIS_AGENT_PROFILE` 或 `config/llm_config.json` 中 `engine.profile` 指定；每次运行均记录 `model_proof` 供审计

**工具面分层与零授权全链路**
- 全量内置 **22 个工具**：`execute_code`、`catalog_query`、`read_file`、`read_document`、`view_image`、`list_recipes`、`run_recipe`、`run_primitive`、`create_map`、`verify_outputs`、`update_tasklist`、`finish`、`ask_user`、`web_search`、`run_skill`、`map_design`、`check_map_project`、`list_templates`、`run_template`、`delegate`、`assertion_check`、`review_result`
- 默认启用 `slim` 精简核心面（无交互空工作区 12 个核心工具，交互会话含 `ask_user`），`run_skill`、`map_design` / `check_map_project`、`list_templates` / `run_template`、`web_search`、`delegate`、`assertion_check` / `review_result` 均按工作区文件或显式配置条件挂入；需要一次性暴露全量工具时设 `GIS_AGENT_TOOL_SURFACE=full` 或在配置里写 `"tool_surface": "full"`
- **合规提示与离线成果包**：`compliance/` 按 `rules.yaml` 提供 `info` / `warn` / `block` 分级提醒（审图号、边界来源、未送审水印等，仅提示/阻断、不做行政合规判定）；`report/` 自动产出断网可开的离线单文件 `成果包.html`（≤20MB）、`成果包.pdf` 与独立溯源卡

**执行与可靠性**
- 双引擎执行通道（`DualEngineRunner`）：默认优先 **FastGeo 常驻轻量地理栈**（零 `import arcpy` 冷启），仅在实际需要 `arcpy` 时按需懒启动 ArcPy 持久 Jupyter 内核（跨步保留变量，每步 ~60ms）
- 有界观察-决策-执行循环，原生 tool calling（不支持的模型自动降级 JSON 协议）
- 代码失败自动修复：traceback + 数据目录 + 配方/原语提示一起回喂
- ZMQ 执行串行化与覆盖写入前自动备份（GDB 成员走 `CopyFeatures` 导出，普通文件走 `shutil`）
- 模型熔断：连续失败进冷却、冷却时长指数升级；`fallback_models` 自动切换

**验收**
- 结构断言：存在性 / 坐标系 WKID / 字段 / 要素数 / 栅格非常量 / 图片非空白
- 确定性硬门禁与反证：模块 B 空间物理守恒与溯源核验（默认开）、B/C 车道确定性反证与异构 Critic
- 语义核对与图面识图：对照需求清单逐条判定（带证据，可 PARTIAL），批量调用识图模型检查地图（中文是否方框、图例是否被裁、图面是否空白）
- 交付卫生：过程文件（`.pkl/.tmp/.bak`）、重做残留（同前缀重复件）、体积比

**数据与方法论**
- SQLite 数据目录：真实字段名 / 坐标系 / 范围 / 要素数（懒扫描 + 后台预热，启动不阻塞）
- 属性表直读 `.dbf` / `.xlsx`：纯标准库（ZIP + XML / 二进制头），不装内核也能看表——
  `.dbf` 编码按 `.cpg` → 头部 LDID → `gbk`/`utf-8` 兜底，用了兜底会在 `notes` 里写明；
  `.xlsx` 按 `numFmt` 把日期还原成 `YYYY-MM-DD`（处理 1900 闰年，不会读成 45000），
  非日期数字保持数值类型（排序不按字符串）；单表 5 万行上限、超出置 `truncated` 并如实标记，
  其余工作表名写进 `notes`；老式 `.xls` 明确提示另存 `.xlsx` 或 `.csv`
- 47 个内置配方与 11 个工作流模板（`templates/`，其中 **7 个支持零授权 GDAL / OpenGeo 冷启动运行**）：
  - **已去 ArcPy 化的 3 大双后端民生模板（`[arcpy, gdal]`）**：`elderly_care_coverage`（社区适老化覆盖）、`green_space_equity`（绿地人均公平性）、`public_service_value_rank`（公共服务价值排序）
  - **基于模块 C + 模块 D 的 3 大零授权垂直产业模板（`[gdal]`）**：`urban_flood_watershed`（城市内涝与流域汇水分析）、`fifteen_min_accessibility`（公共设施 15 分钟 3D 真实路网可达性与 E2SFCA 守恒）、`farmland_change_conservation`（两期耕地/生态红线分类对齐与占补守恒台账），均内置无头出版级专题图（H1–H14 硬门禁）与 `.spec.json`/`.compliance.json` 边车
  - **其余模板**：2 个机制示例模板（`demo_project_then_buffer` `[arcpy, gdal]`、`demo_project_then_zonal` `[arcpy]`）与 3 个 ArcPy/APRX 专属评价模板（`map_quality_eval`、`city_hotspot_aggregate`、`census_indicator_similarity`）
- 配方沉淀：`giscli distill` 把一次成功运行泛化成候选配方（静态门禁 → 回放验证 → 采纳入库），
  采纳后下次启动自动加载并回流进 prompt；UI 里 `/distill` 同样可用
- SKILL.md 技能：启动只注入名字+描述，`run_skill` 读全文（渐进披露）

**可观测**
- 流式输出：首字 2~6s 到屏，状态行显示实时字数
- `[timing]` 分段日志 + `latency_report.py`：模型等待 / 工具执行 / 压缩占比
- token 用量与**前缀缓存命中率**写入 trace，`--cost` 可汇总
- 项目日志：相关性 + 最近混合检索，把"上次同类任务踩过的坑"注入下次

**数据资产（Web GIS 工作台）**
- 布局对齐真实 GIS 软件：左 dock 目录树 + 图层栈、中间地图、右 dock 四 tab、底部属性表、状态栏；dock 可拖宽、可折叠，属性表高度可拖
- 目录树按 文件夹 → `.gdb` → 要素类 逐级展开，行尾带 EPSG 徽标与要素数，双击上图；`.gdb` 内的非空间表标「仅属性表」，双击只开属性表、不进图层栈
- 图层栈：显隐、拖拽排序、逐层缩放到范围、移除
- 地图：仓库内离线底图（零外部请求）、CRS 警告条、图例、比例尺、指北；非 4326 图层经 pyproj 重投影到 4326 再上图
- 栅格上图：服务端 `/api/catalog/raster/image` 现出 PNG 再按范围贴图——`minmax` / `percent`（默认 2–98）/ `stddev`（均值 ±2σ）三档拉伸，单波段走灰度 / `terrain` / `viridis` 色带，`bands=1,2,3` 逐波段拉伸后合成 RGB；NoData 透明；非 4326/3857 的栅格先 `gdal.Warp` 到 4326 再出图（像素级重投影，不再有 350m–1.6km 偏移），源图层样式参数一变就换图；PNG 按「路径 + 修改时间 + 波段 + 拉伸 + 色带 + 尺寸」落缓存，同参数重开命中缓存
- 右 dock 四 tab：常规（名称 / 类型 / 几何类型 / 要素数 / 可见性 / 源路径）、符号化（单色、唯一值逐类改色、描边 / 线宽 / 透明度；栅格 R/G/B 合成 + 拉伸 + 色带）、字段、元数据（空间参考 WKID·投影·基准面·单位·轴序、范围、要素、数据属性）
- 底部属性表：一图层一 tab，分页 / 排序 / 筛选全走服务端，footer 只写服务端给的数字（行缓存截断时明写「仅前 N 行」）
- 状态栏：光标坐标 / 比例尺 / 显示坐标系 / 可见图层数 / 缩放
- **Agent 工作台融合（Phase 4）**：支持将当前地图视口上下文（边界框、可见图层、选中要素）一键带入新任务；新建任务页支持三车道 `--profile` 与权限分层切换；运行详情页内置 Harness v2 质量/审图对比面板（体检、守恒门禁、反证、异构 Critic 与制图质检）及失败诊断指标面板

**Phase 4 新增：云原生数据接入、DAG 编排与无 Pro 并发子代理**
- **云原生与远程只读接入（`ingest/cloud_native.py`、`ingest/remote_sources.py`）**：离线 GeoParquet + DuckDB 查询/转换通道与零 ArcPy 数据目录发现；支持 COG 窗口读取、STAC / OGC API Features 检索、PostGIS 只读直连与境内地理编码（可选依赖见 `[cloud]` extra，全部延迟导入）
- **长任务 DAG 编排（`TaskGraph`）**：`update_tasklist` 支持节点 `depends_on` 前置依赖，写入前自动执行自环/多节点环检（返回 `TaskGraphCycle` 拒写），`digest()` 增量输出 `ready_ids` / `waiting_on_deps` / `dependency_errors`，兼容缺失 `depends_on` 的旧 state
- **无 Pro 并行子代理（`delegate` `subtasks`）**：`SubAgentRunner` 在 `FastGeoRunner` / `DualEngineRunner(fast_geo)` 路径下为每个并发子任务分配独立 `FastGeoRunner` 子进程、`state_dir` 与 `RunRecorder`（零交叉污染，结束后必 `shutdown()`）；ArcPy 路径自动安全降级为顺序执行并标注 `sequential_arcpy_safe`

**界面与工程**
- 交互式终端：转录 / 状态行 / 输入框 / `@` 文件补全 / `/` 命令 / Esc 中断
- 运行中再输入 = 排队，本轮结束自动合并继续
- 会话可续（`--continue` / `--resume`）、导出 Markdown

## 快速开始

### ⚠️ 重要提示

**Agent 默认使用中文交互**：
- 所有响应默认为中文，适合中国用户
- 支持自然语言输入，不需要记忆 GIS 专业术语
- 如需英文，可以说"请用英文回答"或"switch to English"

**工作区说明**：
- Agent 使用 `workspace/` 文件夹作为数据工作区
- 将您的 GIS 数据放入 `workspace/input/` 文件夹
- Agent 会自动识别文件夹中的数据
- 所有处理过程和结果都保存在工作区内
- 文件夹结构：
  - `input/` - 输入数据（用户提供的 GIS 文件）
  - `output/` - 输出结果（最终成果）
  - `temp/` - 临时文件（中间处理文件）

**常见问题**：
- ✅ **"你好，你可以做什么"** → 得到友好的中文功能介绍
- ❌ **返回英文工具列表** → 说明意图识别有误，已在最新版修复
- 💡 **如遇问题**：先跑 `giscli doctor` 看自检输出，命令行选项见 `giscli --help`

### 方式一：装一次，之后在任何目录都能用 `giscli`（推荐）

前置：**Python ≥ 3.10**（不需要管理员权限），**在仓库根目录下执行**。
**无 ArcGIS Pro 也可全链路运行**：加上 `--geo` 一键在仓库根建置独立零授权地理栈 `.venv-geo`（或在 Linux / macOS / Windows 虚拟环境中 `pip install -e ".[primitives,cartography]"`），即可跑通 FastGeo + 模块 C 专家原语 + 模块 D 无头出版级制图 + 合规提示 + 离线成果包 + Web 工作台；ArcGIS Pro 为可选商业后端（仅 `.aprx` 与 ArcPy 专属配方需要）。
完整双轨前置、Linux/macOS 步骤与手动安装见 [`INSTALL.md`](INSTALL.md)。

```powershell
# A. 零授权模式（无 ArcGIS Pro 机器推荐，建置独立 .venv-geo，不碰 Pro）
python install.py --geo --geo-profile full
# 国内网络可用镜像加速：
# python install.py --geo --geo-profile full --pip-index-url https://pypi.tuna.tsinghua.edu.cn/simple

# B. 已有 ArcGIS Pro（或只需基础 shim，不额外建 .venv-geo）
python install.py

# 新开一个终端窗口（PATH 才会生效）
giscli --help
giscli doctor
giscli chat --workspace .\workspace
```

- `install.py` 支持 `--geo`（`--geo-profile minimal|full`，默认 `minimal` 安装 `.[gdal,cartography]`，`full` 安装 `.[primitives,cartography]`）、`--pip-index-url` 与 `--dry-run`；重复跑只更新 shim 内容，不会重复追加 PATH。
- cmd / PowerShell / **Git Bash** / **Linux & macOS** 里都能敲 `giscli`：三份 shim 由同一个模板生成（Windows 落在 `%LOCALAPPDATA%\Programs\giscli`，Linux/macOS 落在 `~/.local/bin`，自动切换 `PYTHONPATH` 分隔符），统一转给 `gis_cli.boot`（优先发现 Pro Python，无 Pro 时自动回退 `.venv-geo` 或当前解释器）。
- 撤销 Windows 用户级 PATH：`python scripts/install_shim.py --remove --scripts-dir "<目录>"`，目录抄 `install.py`
  结尾打印的那行字面路径（cmd / PowerShell / Git Bash 通用）。cmd 里也可写
  `"%LOCALAPPDATA%\Programs\giscli"`，PowerShell 写 `"$env:LOCALAPPDATA\Programs\giscli"`——
  `%LOCALAPPDATA%` 只有 cmd 会展开。
  （`--scripts-dir` 不能省：缺省值是 `scripts\` 自己，删的就不是这次装进去的那一条）。

#### 双轨环境自检（`giscli doctor`）

```powershell
# 双轨体检：OpenGeo 零授权栈 + 可选 ArcGIS Pro / arcpy + 核心依赖 / pyproj / web / src / 工作空间 / token
giscli doctor

# 加 --deep 额外跑一次 ArcPy 持久内核启动检查（约 20 秒）
giscli doctor --deep

# 机器可读 JSON 输出（CI / 脚本集成）
giscli doctor --json

# 仅 ArcGIS Pro 轨道缺核心包时，把本包装进探测到的 arcgispro-py3 并重检
giscli doctor --fix-install
```

**双轨退出码语义**：
- `0`：全部 `pass`/`warn`（含**无 ArcGIS Pro 但 OpenGeo 地理栈 + 9 个核心依赖均就绪**的零授权机器，此时 `pro_installed` 记为 `warn`、`arcpy_importable`/`pro_version` 记为 `skip`）；
- `1`：存在 `fail` 项（如既无 Pro 又无可用 OpenGeo，或核心依赖缺失）；
- `2`：`doctor` 自身执行异常。

#### 启动 Agent

启动交互式 GIS Agent 会话：

```powershell
# 启动 Agent 交互式会话（默认 standard 车道 + slim 工具面）
giscli chat --workspace .\workspace

# 指定三车道算力与质量档位（standard / verified_single / high_assurance）
giscli chat --workspace .\workspace --profile verified_single

# 接续上一次会话
giscli chat --continue

# 示例对话：
# > 你好，你可以做什么？
# Agent 将介绍功能并显示当前工作区状态
#
# > 扫描我的数据
# Agent 将自动扫描 workspace/input/ 文件夹
#
# > 制作专题图
# Agent 将引导你完成专题图制作流程
```

> 启动时会在后台自动拉起 Web 控制台（`pythonw` 无窗口、单实例、日志在 `workspace/.gis_agent/web.log`），地址见启动输出里的 `控制台: http://127.0.0.1:8760/?token=…` 一行；`GIS_NO_WEB=1` 或 `--no-web` 可关掉，`giscli web --stop` 停止后台面板（自己手动 `giscli web` 起的实例同样会落 `workspace/.gis_agent/web.pid`，`--stop` 一样能停）。
>
> CLI 细节（快捷键、斜杠命令、配色、会话续聊）在会话里用 `/help` 查看。

#### 使用工作区

1. **准备数据**：
   ```powershell
   # 将 GIS 数据文件（.shp, .gdb, .tif 等）放入 workspace/input/
   cp your_data.shp workspace/input/
   ```

2. **启动 Agent**：
   ```powershell
   giscli chat
   ```

3. **Agent 会自动识别数据**：
   ```
   📁 工作区状态
   工作区路径: <工作区>\workspace
   
   输入数据 (3 个文件):
   - province.shp (shapefile, 2.5 MB)
   - city.shp (shapefile, 1.2 MB)
   - dem.tif (raster, 15.8 MB)
   ```

4. **开始工作**：
   ```
   You: 合并这些图层并制作地图
   Agent: 明白了！我将执行以下步骤...
   ```

Agent 单次任务执行与常用子命令：

```powershell
# 执行单个任务（不进交互，跑完即退出；--yes 跳过计划卡交互确认）
giscli loop "扫描并合并所有图层" --workspace ./data --yes

# 执行权限分层（read-only / ask / auto；默认 auto 并开启工作区路径监狱）
giscli loop "盘点 input/ 下图层的坐标系与字段" --workspace ./data --permission-mode read-only --yes

# 按三车道档位执行（A 道 standard / B 道 verified_single / C 道 high_assurance）
giscli loop "计算县域人口热点并输出出版级专题图" --workspace ./data --profile verified_single --yes
giscli loop "水文汇水区提取与面积守恒校验" --workspace ./data --profile high_assurance --yes

# MCP 服务端与外部客户端（纯标准库 stdio JSON-RPC 2.0，不暴露 execute_code）
giscli mcp serve --workspace ./data --stdio
giscli mcp install claude --workspace ./data --dry-run
giscli mcp status --workspace ./data
giscli mcp ping <server_name> --workspace ./data

# 断点续跑（网关抖动或撞时限中断后从 .gis_agent/runs 续跑）
giscli resume-run --workspace ./data

# 初始化新项目目录（自动建 workspace/{input,output,temp}）
giscli init ./my_gis_project

# 启动 / 停止只读 Web 控制台
giscli web --workspace ./data --port 8760
giscli web --workspace ./data --stop

# 配方沉淀（把最近一次 completed 运行泛化为可复用配方）
giscli distill --workspace ./data --replay --adopt

# 统一扩展包管理（gispack：配方 + 模板 + SKILL.md，静态门禁校验后安装即生效）
giscli pack init ./my_pack --name my-gis-pack
giscli pack validate ./my_pack --json
giscli pack build ./my_pack --out ./my-gis-pack.gispack.zip
giscli pack install ./my-gis-pack.gispack.zip --workspace ./data --json
giscli pack list --workspace ./data --json
giscli pack remove my-gis-pack --workspace ./data
```

查看可用工具和技能：在交互会话里用斜杠命令

```powershell
/tools      # 列出当前工具面下的工具（默认 slim；GIS_AGENT_TOOL_SURFACE=full 切全量 22 工具）
/skills     # 列出所有技能
/status     # 查看 Agent 状态
```

跨模型基准（跑真实引擎循环，测任务是否真的做完）：

```powershell
giscli benchmark-models --models "gpt-4o-mini,claude-3-5-sonnet-20241022,Qwen/Qwen3.5-32B" --repeats 2
```

**启用 LLM 增强（可选但推荐）：**

Agent 支持通过 LLM API 理解任意自然语言，不局限于 GIS 关键词。

1. 复制配置示例并填入你的 API Key：

```bash
# 复制配置示例
cp config/llm_config.example.json config/llm_config.json

# 编辑配置，填入真实 API Key
```

配置文件示例（支持多种国产模型）：

```json
{
  "model": "Pro/zai-org/GLM-5",
  "api_key": "sk-你的API密钥",
  "api_base": "https://api.siliconflow.cn/v1"
}
```

⚠️ **注意**：`config/llm_config.json` 已被 `.gitignore` 排除，不会上传到 Git，保护你的 API 密钥安全。

### 思考档位（reasoning_effort）

部分推理模型默认不返回思考内容，需要在配置里显式指定档位，否则界面的 `◆ 思考` 块
只会显示"模型自述"占位，看不到真实推理：

```json
{
  "engine": {
    "reasoning_effort": "medium",
    "reasoning_effort_by_task": { "agent": "low" }
  }
}
```

- 可用值：`minimal` / `low` / `medium` / `high` / `xhigh` / `max`（具体支持范围看网关）。
- **留空则不传该字段**。换到不认这个参数的网关时务必留空，否则会因多传参数报错。
- 档位越高思考越充分但越慢，按任务长度取舍。
- `reasoning_effort_by_task` 可按任务类型覆盖（不配则全部走全局值）。
  实测交互轮用 `low`：首字 5.11s→2.37s、总耗时 8.72s→5.80s，输出质量相当；
  规划/验收类任务刻意保留 `medium`。

## 可选依赖组（`pyproject.toml` extras）与零授权地理栈

支持 PyPI 标准包与源码可编辑两种安装方式（如 `pip install "gis-task-cli[geo,web,mcp,cloud]"` 或 `pip install "gis-task-cli[all]"`）；不同场景按需安装对应 extra，全部地理与制图重依赖均在代码内延迟导入，未安装不影响核心引擎启动：

| Extra | 覆盖能力 | 安装命令示例 |
|---|---|---|
| `[geo]` | 聚合零授权地理栈（开源矢量/栅格 + 出版级制图 + scipy/pandas/networkx/duckdb，不含源码版 GDAL） | `pip install "gis-task-cli[geo]"` |
| `[gdal]` | 轻量开源矢量/栅格栈（geopandas / shapely / pyproj / pyogrio / rasterio / matplotlib，wheel 自带 GDAL/PROJ 二进制，无需 OSGeo4W） | `pip install -e ".[gdal]"` |
| `[primitives]` | 模块 C 6 族 19 个专家原语全套依赖（含 scipy / whitebox / networkx / libpysal / esda / statsmodels / pykrige / xarray / netCDF4 / ezdxf / openpyxl / duckdb 等） | `pip install -e ".[primitives]"` |
| `[cartography]` | 模块 D 无头出版级制图依赖（matplotlib / pyproj / cartopy / adjustText；缺失 cartopy/adjustText 时平滑回退纯 matplotlib + 内置避让求解器） | `pip install -e ".[cartography]"` |
| `[cloud]` | 云原生与企业级数据接入（duckdb / pyarrow / httpx / pystac-client / psycopg[binary] / psycopg2-binary；全部按需延迟导入） | `pip install -e ".[cloud]"` |
| `[web]` | 本地 Web 控制台后端（fastapi / uvicorn / pyproj / starlette） | `pip install -e ".[web]"` |
| `[mcp]` | MCP 协议生态可选增强（核心 `giscli mcp` 为纯标准库零依赖） | `pip install "gis-task-cli[mcp]"` |
| `[office]` | Word / PDF 文档读取（python-docx / pypdf） | `pip install -e ".[office]"` |
| `[all]` | 一键聚合 `geo` + `web` + `mcp` + `cloud` + `office` + `extras` | `pip install "gis-task-cli[all]"` |
| `[dev]` | 单元与回归测试（pytest；Python <3.11 附加 tomli） | `pip install -e ".[dev]"` |

组合安装示例：

```bash
pip install "gis-task-cli[geo,web,mcp,cloud]"
```

### 独立零授权环境与 GDAL 后端（`.venv-geo` / `.venv-gdal`）

推荐使用 `python install.py --geo` 在仓库根一键建置独立 `.venv-geo`（绝不触碰 ArcGIS Pro 环境），也支持手动建置 `.venv-gdal` 仅用于 `[gdal]` 配方：

```powershell
# 一键建置 .venv-geo（full = .[primitives,cartography]，minimal = .[gdal,cartography]）
python install.py --geo --geo-profile full

# 官方源慢（pyogrio 实测 <0.3 MB/s）时加国内镜像：
python install.py --geo --geo-profile full --pip-index-url https://pypi.tuna.tsinghua.edu.cn/simple

# 或手动建置最小 GDAL 配方环境（仓库根目录下执行，Python 3.10+ 即可）
py -3.12 -m venv .venv-gdal
.venv-gdal\Scripts\python.exe -m pip install -e ".[gdal]"
# 已经 pip 装过本包、不在仓库里跑：.venv-gdal\Scripts\python.exe -m pip install "gis-task-cli[gdal]"
```

- **不用装 OSGeo4W**：GDAL / PROJ 二进制由各 wheel 自带，装完离线可用。
- **解释器发现与覆盖**：
  - FastGeo 主通道与模块 C/D 探测按 `GIS_FAST_PYTHON` → 仓库根/当前目录 `.venv-geo` / `.venv-gdal` → 用户级现代 Python（3.12/3.13 优先）→ 当前解释器 / `PATH` 顺序自动发现，可用 `GIS_FAST_PYTHON=<解释器路径>` 强制指定。
  - `[gdal]` 配方执行器按 `GIS_GDAL_PYTHON` → 项目根 `.venv-gdal` → 当前目录 `.venv-gdal` 查找。
- 系统里若挂着指向 PostgreSQL 的 `PROJ_LIB` / `PROJ_DATA` / `GDAL_DATA`（那套 `proj.db` 版本过旧，会以 "EPSG 4326 unknown" 炸出来），FastGeo 与 GDAL 执行器会自动剥离指向 venv 之外的这几个变量。
- Web 控制台的栅格影像上图（`/api/catalog/raster/image`）由跑 `giscli web` 的解释器直接读取——有 `osgeo.gdal` 优先使用，无 `osgeo` 时退回 `arcpy`（仅 bbox 级重投影），两者都没有则接口返回 503 并给出提示。

## ArcGIS Pro 后端（Windows 可选）

如果你需要交付可编辑 `.aprx` 工程、运行 ArcPy 专属配方或使用 ArcGIS Pro 渲染后端，可使用 ArcGIS Pro Python 环境。

> **版本说明（3.7 / 3.6）**
>
> - Pro **3.7** 已真机实测通过：`giscli doctor --deep` 全项通过，`CalculateField` / 持久内核 / 制图导出均正常（Pro 3.7 自带 Python 3.13）。
> - 解释器发现是多级回退：注册表四值 → 已知安装目录一层扫描 → `ARCGIS_PRO_PYTHON` 覆盖；`ARCGIS_PRO_PYTHON` 指到 `propy.bat` 时也会先探活再采用，不会把 `.bat` 直接丢给子进程。多版本并存时按版本降序取最高版。
> - 3.7 把图例样式改了名（3.6 的 `图例 1..6` → 3.7 的 `中心标题图例` / `手动列图例` / `透明背景图例` 等），`config/cartography_styles.json` 已按 3.7 重生成，同时**保留 3.6 关键字**，两个版本都能出图。
> - 换机器或重装 Pro 后若遇到 `ERROR 000574: 未安装 Python`，那是 Pro 自身的 Python 运行时注册没跟上（`HKLM\SOFTWARE\ESRI\ArcGISPro` 的 `PythonCondaRoot` 仍指向已删除的旧目录），不是本项目的代码问题：改注册表这两项，或用 `ARCGIS_PRO_PYTHON` 指向 `...\ArcGISPro3.7\bin\Python\envs\arcgispro-py3\python.exe`。

1. 先检查环境（含双轨 OpenGeo 与 ArcPy 持久内核）：

```powershell
giscli doctor --deep
```

2. 跑一个真实任务（跑完即退出，不经交互）：

```powershell
giscli loop "制图并导出广西专题图" --workspace .\workspace --yes
```

3. 输出位置：交付物在 `workspace/output/`，每次 run 的 trace 与血缘在 `workspace/.gis_agent/`（见下一节）。

## 运行产物

每次 run 的产物与记录：

- `workspace/output/`：交付物（GDB / GeoPackage / GeoTIFF / 图片 / 表格 / `.aprx` / 离线 `成果包.html` 与 `成果包.pdf`）
- `workspace/.gis_agent/traces/<run_id>.jsonl`：完整事件流（可回放）
- `workspace/.gis_agent/traces/<run_id>.md`：人读的 Markdown 报告
- `workspace/.gis_agent/runs/<run_id>.json`：任务状态快照（含 `model_proof` 档位证据，可配合 `.messages.json` 断点续跑）
- `workspace/.gis_agent/provenance.json`：模块 B 执行血缘记录（用于 `decisions.json` 溯源核验）
- `workspace/.gis_agent/backups/<时间戳>/`：覆盖写入前的自动备份
- `workspace/.gis_agent/raster_cache/<hash>.png`：栅格出图缓存（按样式参数分键，可随时删）
- `workspace/.gis_agent/project_log.md`：跨任务的项目日志（注入下次提示词）
- `workspace/AGENTS.md`（可选）：工作区级项目指令（严禁向上读取父目录，超 4000 字符截断；不存在时 0 字节开销）
- `workspace/.gis_agent/hooks.json`（可选）：轻量声明式生命周期 Hooks（`pre_tool` / `post_tool` / `on_verify` / `on_finish`；command 钩子超时上限 10s）
- `workspace/.gis_agent/packs/registry.json`（可选）：工作区已安装 `gispack` 扩展包登记表（配方/模板/技能安装后分别落入 `recipes/`、`templates/`、`skills/` 即刻生效）
- `config/mcp_servers.example.json`：外部只读 MCP server 配置示例（复制为 `config/mcp_servers.json` 启用，缺失时零开销）
