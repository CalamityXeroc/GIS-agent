# GIS Agent 快速安装指南

## 前置要求（双轨架构）

- **Python ≥ 3.10**（全平台必需）：用来运行 `install.py`、建置零授权虚拟环境或写 shim，**不需要管理员权限**。
- **轨道一：OpenGeo 零授权模式（Windows / Linux / macOS，无 Pro 推荐）**
  - **不需要 ArcGIS Pro 授权**，通过 `python install.py --geo` 或 `pip install -e ".[primitives,cartography]"` 即可完整运行 FastGeo 常驻地理栈、模块 C 19 个确定性专家原语、模块 D 无头出版级制图（`create_map(backend="python")`）、合规提示、离线成果包（HTML/PDF）与 Web GIS 工作台。
- **轨道二：ArcGIS Pro 模式（Windows 可选商业后端）**
  - 支持 **ArcGIS Pro 3.6 / 3.7**（Pro 3.7 自带 Python 3.13 已真机实测通过）；**仅在需要交付可编辑 `.aprx` 工程、运行 ArcPy 专属配方或使用 Pro 制图渲染后端时需要**。

---

## 🚀 零授权地理栈一键安装（推荐，Windows / Linux / macOS）

在仓库根目录下执行一条命令，即可在仓库根幂等建置独立零授权地理栈 `.venv-geo`（**绝不触碰 ArcGIS Pro 环境**），同时写好 `giscli` shim 并运行双轨自检：

```bash
# 最小地理栈（默认 --geo-profile minimal，等价 pip install -e ".[gdal,cartography]"）
python install.py --geo

# 完整地理栈（含模块 C 19 个专家原语 + 模块 D 无头制图，等价 pip install -e ".[primitives,cartography]"）
python install.py --geo --geo-profile full

# 国内网络使用镜像源加速
python install.py --geo --geo-profile full --pip-index-url https://pypi.tuna.tsinghua.edu.cn/simple

# 先预演，不建目录、不写文件、不联网、不改注册表
python install.py --geo --geo-profile full --dry-run
```

### `.venv-geo` 与 `GIS_FAST_PYTHON` 说明

- **独立隔离**：`install.py --geo` 在 `<仓库>/.venv-geo` 下建立独立 venv（Windows 为 `.venv-geo\Scripts\python.exe`，Linux/macOS 为 `.venv-geo/bin/python`），自带 GDAL/PROJ 二进制 wheel，无需安装 OSGeo4W，也不会污染系统 Python 或 ArcGIS Pro 环境。
- **解释器自动发现与覆盖**：FastGeo 通道按以下优先级查找地理栈解释器：
  1. 环境变量 `GIS_FAST_PYTHON`（显式覆盖，优先级最高）
  2. 仓库根 / 当前目录下的 `.venv-geo`、`.venv-gdal`
  3. 用户级现代 Python（3.12 / 3.13 优先）
  4. 当前解释器与 `PATH`
  - 若已有现成的开源地理栈 venv，直接指定即可：
    ```powershell
    # PowerShell
    $env:GIS_FAST_PYTHON = "D:\envs\my-geo\Scripts\python.exe"
    ```
    ```bash
    # Linux / macOS / Git Bash
    export GIS_FAST_PYTHON="/opt/envs/my-geo/bin/python"
    ```
- **双轨 `giscli doctor` 退出码语义**：
  - `0`：环境可用（**轨道 A**：ArcGIS Pro + 核心依赖通过；或**轨道 B**：未装 Pro 但 OpenGeo 地理栈 + 当前解释器 9 个核心依赖全部通过，此时 `pro_installed` 记为 `warn`、`arcpy_importable`/`pro_version` 记为 `skip`）。
  - `1`：存在 `fail` 项（**轨道 C**：既无 ArcGIS Pro 又无可用 OpenGeo 地理栈，或核心依赖缺失）。
  - `2`：`doctor` 自身发生未预期异常。

---

## 🚀 仅装 `giscli` Shim（已有 ArcGIS Pro 或已有地理栈）

### Windows / Git Bash / PowerShell

```bash
python install.py
```

1. 脚本会：
   - ✅ 探测 ArcGIS Pro 的 Python（若本机已装）
   - ✅ 在临时 venv 里验一次 `pip install -e .` 是否可行（装不上不影响 shim 模式）
   - ✅ 把 `giscli.cmd` / `giscli.ps1` / `giscli` 写进 `%LOCALAPPDATA%\Programs\giscli`
   - ✅ **只**向用户级 PATH（`HKCU\Environment`）追加这一个目录，幂等
   - ✅ 跑一次双轨 `giscli doctor` 并打印结果
2. **后续使用**：新开一个终端，在任何目录敲 `giscli`（不需要管理员权限，不装进 Pro 环境）。

---

## 🐧 Linux / macOS 安装与使用

Linux / macOS 运行在 **OpenGeo 零授权模式**下，完整支持 FastGeo、模块 C 专家原语、模块 D 无头制图、合规提示、离线成果包与 Web 工作台：

```bash
# 方式 A：一键建置 .venv-geo + 安装 ~/.local/bin/giscli shim
python3 install.py --geo --geo-profile full
# 国内镜像：
# python3 install.py --geo --geo-profile full --pip-index-url https://pypi.tuna.tsinghua.edu.cn/simple

# 方式 B：在已有虚拟环境中直接 editable 安装（按需组合 extras）
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[primitives,cartography,web]"
# 最小安装：pip install -e ".[gdal,cartography]"
# 国内镜像：pip install -e ".[primitives,cartography,web]" -i https://pypi.tuna.tsinghua.edu.cn/simple
```

**将 `~/.local/bin` 加入 `PATH`（使用 `install.py` 方式时）**：
`install.py` 在非 Windows 平台不会修改你的 shell 配置文件，会将无扩展名的 `giscli` shim（已自动处理 POSIX `:` 与 Git Bash `;` 的 `PYTHONPATH` 分隔符差异）写入 `~/.local/bin/giscli`。请将其加入 `~/.bashrc` 或 `~/.zshrc`：

```bash
export PATH="$HOME/.local/bin:$PATH"
```

生效后验证（无 Pro 机器通过 OpenGeo 轨道，退出码为 `0`）：

```bash
giscli --help
giscli doctor
giscli doctor --json
```

---

## 📋 手动安装（备选方案）

如果一键安装失败，请按以下步骤手动安装。

### 步骤 1：确认解释器

```bash
python -V          # 需要 ≥ 3.10
```

- **OpenGeo 零授权模式**：使用任意 Python ≥ 3.10 虚拟环境即可，通过 `pip install -e ".[primitives,cartography,web]"` 装齐开源地理栈。
- **ArcGIS Pro 模式（Windows 可选）**：跑 `.aprx` 或 ArcPy 专属配方需要能 `import arcpy` 的 Python（通常位于 `C:\Program Files\ArcGIS\Pro\bin\Python\envs\arcgispro-py3\python.exe`）。`giscli` 默认会自动发现它；装在别处就设 `ARCGIS_PRO_PYTHON` 指过去。

### 步骤 2：安装依赖

在仓库目录里执行（推荐使用独立虚拟环境，不用装进 Pro 环境）：

```bash
# 仅核心 CLI 与引擎
python -m pip install -e .

# 按需组合 pyproject.toml 中的 extras：
# [gdal] 轻量地理栈 | [primitives] 模块 C 全量原语 | [cartography] 模块 D 无头制图
# [web] Web 控制台 | [office] Word/PDF 读取 | [dev] pytest 测试
python -m pip install -e ".[primitives,cartography,web]"
```

`prompt-toolkit` 已包含在依赖里（输入框 / 斜杠命令菜单 / 历史搜索靠它）：
缺了它 CLI 不会崩，但输入框会降级成只有一个 `›` 的纯文本输入，并在启动时打一行警告。
若你的环境装不上它（离线等），可以显式设置 `GIS_AGENT_ALLOW_PLAIN_INPUT=1` 静默该项警告。

`pyproj` 属于 `[web]` / `[gdal]` / `[primitives]` / `[cartography]` 依赖：Web 控制台的数据预览靠它把非 EPSG:4326 的矢量重投影。
缺了它界面照开、4326 数据照看，但 EPSG:32610 / 4548 这类图层只会显示一条
「坐标系未归一，画不上几何」的告警条。`scripts/check_install.py` 会在启动时把缺包与修复命令打出来。

### 步骤 3：启动

```bash
# 交互式 Agent（在哪个目录跑，哪个目录就是工作区根）
python -m gis_cli.agent.cli chat

# 单次任务执行（支持 --profile standard / verified_single / high_assurance）
python -m gis_cli.agent.cli loop "扫描输入数据并生成统计汇总" --workspace ./workspace --yes

# 或 Web 控制台
python -m gis_cli.agent.cli web --port 8760
```

---

## 🧭 用 `giscli` 在任何目录启动（推荐）

一条命令装好，之后任何目录、cmd / PowerShell / **Git Bash** / **Linux & macOS** 里都能敲 `giscli`：

```bash
# 一次性安装：写 shim → 追加用户级 PATH（Windows）→ 跑双轨自检
# 无 Pro 机器加 --geo（或 --geo --geo-profile full）同时建置独立 .venv-geo
python install.py --geo

# 之后（新开一个终端）在任何目录都能用
giscli --help
giscli doctor                        # 双轨体检：OpenGeo + 可选 Pro / arcpy + 依赖 / web / 工作空间
giscli doctor --deep                 # 额外检查 ArcPy 持久内核启动（有 Pro 时）
giscli doctor --json                 # 机器可读 JSON 输出（CI 用）
giscli init D:\giswork\demo          # 建好 demo\workspace\{input,output,temp}
cd /d D:\giswork\demo && giscli chat # 数据丢进 workspace\input

giscli --new-window chat             # 新开一个终端窗口跑同一件事（Windows）

# 撤销 Windows 用户级 PATH 改动（只删这一条，别的条目原样保留）
# --scripts-dir 不能省：缺省值是 scripts\ 自己，删的就不是这次装进去的那一条
# 目录用 install.py 结尾打印的字面路径（cmd / PowerShell / Git Bash 通用）；
# 下面这条是 cmd 写法，PowerShell 换成 "$env:LOCALAPPDATA\Programs\giscli"
python scripts/install_shim.py --remove --scripts-dir "%LOCALAPPDATA%\Programs\giscli"
```

装的是什么：Windows 在 `%LOCALAPPDATA%\Programs\giscli\` 写三份 shim（`giscli.cmd` / `giscli.ps1` / `giscli`），Linux/macOS 在 `~/.local/bin/` 写 `giscli`；它们统一把仓库 `src` 挂进 `PYTHONPATH` 后交给 `python -m gis_cli.boot`——有 Pro 时优先用 Pro 的 python，无 Pro 时自动回退 `.venv-geo` 或当前解释器。
**不装进 Pro 环境、不生成 exe、不动系统 PATH。** 仓库放在中文目录也不影响。

> 旧机器上如果 PATH 里还留着仓库 `scripts\` 目录（老 shim 的装法）且排在前面，
> `giscli` 会先解析到那一份——三份 shim 内容等价，行为一样；不想要旧条目就单独删掉它。

> **已知限制（不修）**：Pro 环境里 pip 生成的
> `...\arcgispro-py3\Scripts\gis-agent.exe` 是坏的（任何参数 rc=1、零输出），
> Pro 环境的 pip 本身也会报 `BuildDependencyInstallError`。两者都不动——`arcpy`
> 与 Pro 安装/许可是绑死的，硬修只会把环境搞得更乱；`giscli` 绕开它们。
> `gis-agent` 这个名字保留为兼容别名。
> **PATH 只改用户级**（`HKCU\Environment`），系统级 PATH 一律不碰；**不需要管理员权限**。

---

## 🔧 常见问题

### Q1: 写用户级 PATH 失败

**不需要管理员权限**：`install.py` 只写 `HKCU\Environment`，不碰系统级 PATH。
如果这一步报错（组策略锁了注册表等），shim 其实已经写好，手动把这一个目录加进用户 PATH 即可：

```
%LOCALAPPDATA%\Programs\giscli
```

### Q2: 找不到 ArcGIS Pro Python

**解决**：指定解释器后重跑

```bash
# cmd
set ARCGIS_PRO_PYTHON=C:\Program Files\ArcGIS\Pro\bin\Python\envs\arcgispro-py3\python.exe
# PowerShell
$env:ARCGIS_PRO_PYTHON="C:\Program Files\ArcGIS\Pro\bin\Python\envs\arcgispro-py3\python.exe"
# Git Bash
export ARCGIS_PRO_PYTHON="/c/Program Files/ArcGIS/Pro/bin/Python/envs/arcgispro-py3/python.exe"

python install.py
```

不知道路径就在 ArcGIS Pro 的 Python 窗口里跑 `import sys; print(sys.executable)`。

### Q3: pip install 超时

**解决**：使用国内镜像

```bash
# 常规 pip 安装
pip install -e ".[primitives,cartography,web]" -i https://pypi.tuna.tsinghua.edu.cn/simple

# 或 install.py --geo 一键建置 .venv-geo
python install.py --geo --geo-profile full --pip-index-url https://pypi.tuna.tsinghua.edu.cn/simple
```

### Q4: 没有 ArcGIS Pro，能用吗？

**完全可以全链路使用（OpenGeo 零授权模式，支持 Windows / Linux / macOS）**：
- ✅ 真实空间分析处理（FastGeo 常驻地理栈：GeoPandas / pyogrio / Shapely / Rasterio / PyProj / DuckDB）
- ✅ 模块 A 执行前空间数据体检（CRS 真伪/偏移、分类/连续栅格、拓扑与台账）与模块 B 物理守恒/溯源硬门禁
- ✅ 模块 C 6 族 **19 个确定性 GIS 专家原语**（水文地形、3D 立交路网、空间统计/FDR/克里金、栅格守恒、中国 CRS/GCJ-02 纠偏、NetCDF/FileGDB/DXF 接入）
- ✅ 模块 D **无头出版级制图**（`create_map(backend="python")`，含 H1–H14 硬门禁、CIEDE2000 色差校验与 10 维 VLM 盲评自动重绘）
- ✅ 地图合规提示闸门、离线单文件 HTML/PDF 成果包、数据浏览 / 属性表 / Web GIS 工作台
- ⚙️ 仅以下**可选商业后端能力**需要 Windows 本机安装 ArcGIS Pro：交付可编辑 `.aprx` 工程、ArcPy 专属配方与 Pro 渲染后端

零授权一键建置或手动安装：

```bash
# 方式 1：一键建置仓库根独立 .venv-geo 并装好 shim（推荐）
python install.py --geo --geo-profile full

# 方式 2：在当前虚拟环境中直接安装
pip install -e ".[primitives,cartography,web]"
```

---

## 📂 目录结构

```
<仓库>/
├── install.py                 # 一键安装：写 shim + 可选建置 .venv-geo + 追加用户级 PATH + 双轨自检
├── .venv-geo/                 # （运行 install.py --geo 后生成）独立零授权地理栈，不进仓库
├── src/gis_cli/               # 本体（engine / forensics / review / primitives / cartography / runtime / compliance / report / datacatalog / envcheck / recipes / templates / web / ui / agent）
├── web/                       # Web 控制台前端源码（Vite + React + MapLibre）
├── config/                    # 配置样例；复制 *.example.json 成实体文件后填 key
├── templates/                 # 运行时工作流模板库（8 个模板 manifest）
└── scripts/                   # giscli 三份 shim / install_shim.py / check_install.py / latency_report.py / verify_map_aprx.py
```

运行时在 `<工作区>/.gis_agent/` 下写 trace、血缘（`provenance.json`）、日志与 token；`workspace/{input,output,temp}`
骨架随仓库自带（说明见 `workspace/README.md`），自己另建项目目录用 `giscli init <目录>`。

---

## 🎯 安装验证

```bash
# 双轨环境自检：OpenGeo 零授权栈 + 可选 ArcGIS Pro / arcpy + 依赖 / pyproj / web / src / 工作空间 / token
# 无 Pro 但 OpenGeo + 核心依赖就绪同样返回退出码 0
giscli doctor

# 机器可读输出（CI 用）
giscli doctor --json

# 额外检查 ArcPy 持久内核启动（仅已装 ArcGIS Pro 时约 20 秒）
giscli doctor --deep

# Web 控制台（端口可自选；启动输出里的地址带 token）
giscli web --port 8760
```

看到下面这段说明 CLI 通了：

```
────────────────────── Welcome ─────────────────────────
│ GIS Agent - AI-powered GIS workflow assistant        │
│ Type your GIS task or question. Type 'exit' to quit. │
╰──────────────────────────────────────────────────────╯

You:
```

---

## 💡 使用建议

1. **首次使用**：
   - 无 Pro 机器运行 `python install.py --geo --geo-profile full`（有 Pro 机器可运行 `python install.py` 或同样加 `--geo` 开启双轨）
   - 新开一个终端，跑 `giscli doctor` 确认退出码为 `0`
   - 把 GIS 数据放进工作区的 `workspace/input/`

2. **日常使用**：
   - `giscli chat`：交互式 Agent（可选 `--profile standard|verified_single|high_assurance`）
   - `giscli web`：Web 控制台（数据资产 GIS 工作台 + trace 查看）
   - `giscli loop "任务描述" --yes`：跑单个任务，跑完即退出（支持 `--profile` 与 `giscli resume-run` 断点续跑）

3. **处理数据**：
   - 将 GIS 数据放入 `workspace/input/`
   - 启动 Agent，说「扫描我的数据」

---

## 🆘 获取帮助

如果遇到问题：

1. 先跑 `giscli doctor`，按它给的「建议」列处理（Pro 环境缺核心包时可跑 `giscli doctor --fix-install`）
2. 参考本指南的「常见问题」
3. 查看项目 README.md
4. 提交 Issue

---

## 🔄 更新

```bash
git pull
python install.py          # 幂等：只更新 shim 内容，不会重复追加 PATH
# 若同步更新了零授权地理栈依赖：
python install.py --geo --geo-profile full
```

---

**祝使用愉快！** 🎉
