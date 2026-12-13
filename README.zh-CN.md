# rein

> 面向 AI 智能体的本地优先、自适应记忆系统，所有 MCP 客户端共用同一份记忆。

<p align="center">
  <a href="README.md">English</a> · <b>中文</b>
</p>

智能体的每个新会话都不带之前会话的上下文，一个智能体学到的东西另一个也看不到。rein 把事实、决定、偏好和会话结论存进同一个本地数据库，任何接入的智能体之后都可以召回。

rein 是一个 Rust 单文件程序，同时提供 MCP 服务（40 个工具）、命令行、REST API、网页界面、智能体 hook 和只记录不改写的代理，所有入口读写的都是你本机上的同一个 SQLite 文件。它会自我调节：排序权重、衰减曲线、去重阈值和冷热分层边界，都根据记忆实际被使用的情况学出来，而不是手工写死。

**当前版本：[`v1.6.0`](https://github.com/lyr1cs/rein/releases/tag/v1.6.0)**（2026-12-13）：多台机器可以把长期记忆上传到你自己运行的 hub（[hub 同步](#7-在自己的服务器上同步hub)），并修复了一次全代码库审查发现的问题。数据库首次打开时会升级到 schema 8，之后 1.5.x 无法再打开，升级前请先备份 `~/.rein`。从源码构建需要 Rust 1.89 或更新。每个版本改了什么见 [CHANGELOG.md](CHANGELOG.md)，以前放在 README 里的长版发布说明移到了 [docs/release-history.md](docs/release-history.md)（英文）。

> 配图和界面截图只放在[英文 README](README.md) 里。详细文档目前以英文为主，见 [docs/manual/](docs/manual/README.md)。

## 目录

- [rein 是怎么工作的](#rein-是怎么工作的)
- [安装](#安装)
- [快速开始](#快速开始)
- [网页界面](#网页界面)
- [常用命令](#常用命令)
- [配置](#配置)
- [智能体集成](#智能体集成)
- [性能与成本](#性能与成本)
- [文档导航](#文档导航)
- [许可证](#许可证)

## rein 是怎么工作的

rein 由六个主要部分组成：记忆写入、召回、所有客户端共用的存储、交叉验证与知识图谱、自适应维护，以及本地优先的安全设计。

### 1. 写入记忆

记忆有三个来源：智能体调用 `rein_store`；Claude Code、Codex 的 hook 捕获工具输出和会话结束事件；只记录的代理旁听模型流量。hook 只做一遍快速的本地模式提取，其余放进队列，LLM 提取由后台 worker 稍后完成，所以不会拖慢智能体。

写入之前，rein 会先判断这件事是不是已经知道了：

- **准入打分**：综合 LLM 置信度、新颖度、记忆类型和时间，把噪音挡在外面。
- **去重**：先做词面相似度比较，再在慢通道里用 embedding 比较。中文、日文、韩文用 `jieba-rs` 分词加字符二元组处理。
- **什么都不丢。** 两条记忆合并时，被合并的那条成为保留下来的 canonical 记忆的证据（evidence），每一次合并决定都写进只追加的账本（`rein dedup-log`）。
- 每个会话还会在知识图谱里留下**概念、关系和一个 episode**。

延伸阅读：[Mechanism → Ingestion](docs/manual/03-mechanism.md#ingestion-lifecycle)、[Storage, canonical and evidence model](docs/manual/03-mechanism.md#storage-canonical-and-evidence-model)、[Deduplication](docs/manual/05-algorithms.md#deduplication)。

### 2. 召回

查询先经过一个基于规则的分类器（不调用 LLM），在六种策略里选一种：情节、时间、偏好、精确关键词、语义、探索。然后三个通道并行检索：

1. **全文**：Tantivy BM25，SQLite FTS5 兜底。
2. **向量**：基于缓存 embedding 的 HNSW 索引。
3. **知识图谱**：概念检索，再沿着关联概念扩展。

结果经过融合（RRF 或凸组合，权重从反馈中学习）、按记忆强度加权、重排，最后折叠成 canonical 记忆：你拿到的是一条带 `evidence_preview` 的记忆，而不是五条近似的副本。查询扩写和 LLM 重排是可选的。`rein_recall` 还支持时间范围（`from` / `to`），也可以返回一段简短的综合叙述（`synthesize=true`）。

<details>
<summary>召回流程图</summary>

```mermaid
flowchart TD
    Q[查询] --> CL[查询分类\n6 种策略 · 规则 · 0 次 LLM 调用]
    CL -->|策略 + alpha| EX[查询扩写\n可选 · 2-3 个变体]
    EX --> P1[通道 1：Tantivy BM25]
    EX --> P2[通道 2：HNSW 向量]
    EX --> P3[通道 3：知识图谱 FTS + BFS]
    P1 --> FU[RRF / CC 融合\n学习得到的 alpha]
    P2 --> FU
    P3 --> FU
    FU --> TF[分层过滤\n非探索类查询排除冷记忆]
    TF --> SW[强度加权\n按簇的生存曲线]
    SW --> RF[多特征重排\n学习得到的权重]
    RF -->|可选| LR[LLM 重排]
    RF --> CC[canonical 折叠\n附带 evidence_preview]
    LR --> CC
    CC --> CV[交叉验证\nSupermemory + auto-memory 文件]
    CV --> RES[带置信度的结果]
```

</details>

延伸阅读：[Recall lifecycle](docs/manual/03-mechanism.md#recall-lifecycle)、[Algorithms → Recall pipeline](docs/manual/05-algorithms.md#recall-pipeline)、[Query classification](docs/manual/05-algorithms.md#query-classification)。

### 3. 在智能体之间共享记忆

只有一个库，所有客户端读的都是它。Claude Code 学到的东西，打开 Codex、Cursor 或 Claude Desktop 时同样在。

- `rein init` 会识别本机装了哪些 MCP 客户端（共支持 10 个），再为你选中的那些配置 rein：Claude Code、Claude Desktop、Cursor / Grok Build（桌面版和终端版）、Windsurf、VS Code（Copilot）、Gemini CLI、Antigravity、Codex 和 OpenCode。
- 本地客户端通过 stdio 连接 `rein serve`。走云端的客户端（Claude Cowork、claude.ai、手机 App）通过 `/mcp` 上的 Streamable HTTP 访问同一个库，见[远程 MCP](#远程-mcpcoworkclaudeai手机)。
- 只支持改 base URL 的智能体，也可以通过只记录的[代理](#智能体集成)把对话喂给 rein。

### 4. 交叉验证与知识图谱

在多个地方都出现过的记忆，比只出现一次的更可信。rein 可以把本地结果和 hook 提取的记忆、Claude Code 的 auto-memory 文件以及 Supermemory 对照，来源越多、彼此一致，置信度越高。

记忆之间也是连着的。**时序知识图谱**把概念组织进 memoir，用 9 种关系连接（`part_of`、`depends_on`、`related_to`、`contradicts`、`refines`、`alternative_to`、`caused_by`、`instance_of`、`superseded_by`），并记录事情是什么时候变的：

- 每次修改概念都会保留一个修订版本（`rein_concept_history`）；
- 每个会话成为一个 episode 节点（`rein_timeline`）；
- 关系带有 `valid_from` / `valid_until`，过期的关系在遍历时跳过；
- 新定义和旧定义矛盾时，旧的关系会被标记过期。

所以像"上周改了什么？"、"三月之前我对 Y 了解多少？"这样的问题，都有真实的答案。

延伸阅读：[Knowledge graph retrieval](docs/manual/05-algorithms.md#knowledge-graph-retrieval)、[MCP tools](docs/reference/mcp-tools.md)。

### 5. 自适应维护

rein 的设计原则是尽量不用手工调的常数。冷启动时有默认值兜底，后台的慢通道会用你自己的数据学出来的值逐步替换它们：

| 模块 | 学什么 |
|---|---|
| **M1** 事件溯源 | 基础：只追加的召回、写入和反馈事件日志 |
| **M2** 融合权重 | 文本和向量各该信多少，分全局、按查询类型、按簇三层，通过回放历史召回学出来 |
| **M3** 生存衰减 | 记忆多快不再有用：每个语义簇一条 Kaplan-Meier 曲线 |
| **M4** 聚类 | 语义邻域（纯 Rust 实现的 HDBSCAN），其他模块在簇内学习 |
| **M5** 分层 | 热 / 温 / 冷的边界；冷记忆移入归档 |
| **M6 / A1** 去重阈值 | 每个簇各自的合并相似度阈值 |

critical 级别的记忆永不衰减；经常用到的记忆衰减更慢；短期记忆在所在簇的生存曲线支持时晋升为长期记忆。显式反馈（`rein_feedback`、网页界面的点赞）和可选的 LLM 评审都进入同一个学习回路。较新的召回融合参数（ARS / A12 策略）先在 shadow 模式运行，真实证据通过发布门槛之前保持 fail-closed。

延伸阅读：[Adaptive slow channel](docs/manual/03-mechanism.md#adaptive-slow-channel)、[Decay and survival](docs/manual/05-algorithms.md#decay-and-survival)、[Adaptive learning](docs/manual/05-algorithms.md#adaptive-learning)。

### 6. 本地优先与安全

记忆留在你自己的机器上。rein 不需要 GPU，默认也不跑本地模型；网络请求只发给你自己配置的 embedding 和 LLM 服务商，以及启用了交叉验证时的 Supermemory。

- HTTP 服务默认只绑定 `127.0.0.1`，对外暴露由显式的 `[server].auth` 策略控制：`loopback_only`（默认）、`bearer_required`（owner token）、`oauth`（内置 OAuth 2.0，支持 PKCE 和动态客户端注册，用于远程 MCP）或 `public`。不在 `allowed_hosts` 里的 `Host` 头一律拒绝。
- API key 可以放在 `~/.rein/secrets.env`（权限 600，用 `rein keys` 管理），不必写进 shell 配置或明文配置文件。所有状态页面都只显示打码后的 key。
- 代理原样转发请求，从不记录认证头。

延伸阅读：[Security](docs/manual/07-security.md)、[Remote MCP deployment](docs/manual/02b-remote-mcp-deployment.md)。

### 7. 在自己的服务器上同步（hub）

v1.6.0 新增，默认关闭。如果你在多台机器上用 rein，每台机器都可以把长期记忆上传到一个 **hub**：它是另一个 rein 数据库，跑在你自己的服务器上，不经过任何第三方服务。

- 在服务器上，`rein hub server enable` 把一个新的空数据库设为 hub，`rein hub device add` 给每台机器发一个 token。hub 通过 `POST /api/sync/push` 接收上传，同一段文本只存一条记忆，并记下每台上传过它的机器；普通写入会被拒绝。hub 只能在 `[server].auth = "bearer_required"` 或 `"oauth"` 下运行。
- 在每台机器上，`rein hub enable --hub <url>` 打开上传（token 放在 `REIN_HUB_TOKEN`，见 `rein keys set`）。修改、替换、删除和遗忘都会同步到 hub；`rein hub status` 和 `rein doctor` 会显示排队情况。
- 遗忘会把文本从 hub 的数据库文件、全文索引、预写日志和 Tantivy 段里删掉。
- 这是第一步：机器可以上传，但召回还不会读 hub，后续版本会补上。

详见（英文）：[Hub Sync](docs/manual/06-operations.md#hub-sync)、[Running A Hub](docs/manual/06-operations.md#running-a-hub)、[Hub device tokens](docs/manual/07-security.md)。

## 安装

| 客户端 | 推荐方式 |
|---|---|
| Claude Desktop **Chat** 标签页，macOS Apple Silicon | [一键安装 DXT](#claude-desktopdxtmacos-apple-silicon) |
| Claude Code（命令行） | [插件市场](#claude-code插件市场) |
| Claude **Cowork**、claude.ai、手机 | [远程 MCP 连接器](#远程-mcpcoworkclaudeai手机) |
| Cursor / Grok Build、Windsurf、VS Code、Gemini CLI、Antigravity、Codex、OpenCode | [从源码安装](#从源码安装)，然后运行 `rein init`（[各客户端配置路径](docs/manual/02-installation.md#mcp-init)） |
| 其他客户端，或想完全自己掌控 | [从源码安装](#从源码安装) |

### 让 coding agent 来装

把下面这段话贴给 Claude Code、Codex、Cursor、Gemini CLI 或其他 coding agent：

```text
在这台机器上安装 rein（https://github.com/lyr1cs/rein）。按
https://raw.githubusercontent.com/lyr1cs/rein/master/docs/INSTALL_FOR_AGENTS.md
一步步执行，每一步做完都运行对应的检查。修改任何配置文件之前，先问我要给
哪些客户端配置；不要让我把 API key 贴到对话里。
```

[docs/INSTALL_FOR_AGENTS.md](docs/INSTALL_FOR_AGENTS.md)（英文）是写给 agent 的：安装二进制、设置模型供应商、列出本机已装的客户端并配置你选中的那些，最后验证。排查已有安装的问题也用这份。自己手动装时遇到问题，看[排错与调试](docs/manual/02-installation.md#troubleshooting-and-debugging)。

embedding 和 LLM 功能需要一个 API key。默认用 Google Gemini（有免费额度），也可以换成 26 个 OpenAI 兼容厂商中的任意一个，见[配置](#配置)。

### Claude Desktop（DXT，macOS Apple Silicon）

一键安装，不需要 Rust 工具链。

1. 下载 [`rein-v1.6.0.mcpb`](https://github.com/lyr1cs/rein/releases/download/v1.6.0/rein-v1.6.0.mcpb)。
2. 清除一次 macOS 隔离标记（安装包没有签名）：

   ```bash
   xattr -d com.apple.quarantine ~/Downloads/rein-v1.6.0.mcpb
   ```

3. 双击文件，Claude Desktop 会弹出安装对话框。
4. 填入 Gemini API key。数据库路径和 Supermemory key 留空即用默认值。
5. 点 **Install**。下一次对话里就能看到 `rein_*` 工具。

升级、卸载和排错见 [docs/manual/02-installation.md → Claude Desktop](docs/manual/02-installation.md#claude-desktop-one-click-via-dxt)；维护者看 [docs/guides/dxt-build.md](docs/guides/dxt-build.md)。这个安装包只支持 macOS Apple Silicon，其他平台请用插件市场或源码安装。

### Claude Code（插件市场）

```text
/plugin marketplace add lyr1cs/rein
/plugin install rein@rein
```

插件只负责注册 MCP 服务条目，`rein` 程序本身还需要在 `PATH` 里：

```bash
# 固定版本（推荐）
cargo install --git https://github.com/lyr1cs/rein --tag v1.6.0 --locked rein

# 最新 master
cargo install --git https://github.com/lyr1cs/rein --locked rein
```

> **一定要带 `--locked`。** 不带的话 Cargo 会忽略仓库里的 `Cargo.lock`，可能拉到需要更新工具链的依赖版本。这条命令编译的是不带网页界面的版本；如果要用内置 OAuth（授权页面在网页界面里），请按 [Recipe E](docs/manual/02b-remote-mcp-deployment.md#recipe-e-built-in-oauth-provider-recommended-for-v030) 做带界面的源码安装。

然后设置 `GEMINI_API_KEY`，或者用 `rein keys set GEMINI_API_KEY` 存起来。

### 远程 MCP（Cowork、claude.ai、手机）

Claude Cowork、claude.ai 和 Claude 手机 App 的 MCP 流量经过 Anthropic 的云端，所以需要一个公网 HTTPS 地址，DXT 和插件方式都用不了。rein 在 `/mcp` 上提供 Streamable HTTP。简要步骤：

1. 在 `~/.rein/config.toml` 里选一个认证策略：`[server].auth = "oauth"`（推荐）、配合 `REIN_HTTP_TOKEN` 的 `"bearer_required"`，或者在不可被猜到的域名后面用 `"public"`。
2. 把公网域名加进 `[server].allowed_hosts`，例如 `allowed_hosts = ["rein.example.com"]`。不加的话 rein 会返回 `403 Host header is not allowed`。
3. 用 `rein serve --sse` 启动监听（默认 `127.0.0.1:8680/mcp`）。
4. 用 Cloudflare Quick Tunnel（`cloudflared tunnel --url http://localhost:8680`，不需要账号）、ngrok、Tailscale Funnel、自有域名的 Cloudflare Tunnel 或 Caddy / nginx 暴露出去。
5. 在 Claude 里：**Customize → Connectors → + → Add custom connector**，填入 `https://<你的域名>/mcp`。

从 v1.4.2 起，会话在空闲或 `rein serve` 重启后都能继续使用。自定义连接器需要 Pro、Max、Team 或 Enterprise 套餐。每种隧道和认证方式的详细步骤见 [docs/manual/02b-remote-mcp-deployment.md](docs/manual/02b-remote-mcp-deployment.md)。

### 从源码安装

需要 Rust 1.89+（网页界面还需要 Node.js + npm）。

```bash
git clone https://github.com/lyr1cs/rein.git
cd rein

# 只要命令行 + MCP 服务
cargo install --path crates/rein --locked

# 带 Neural Wiki 网页界面（推荐）
cd crates/rein/gui && npm ci && npm run build && cd ../../..
cargo install --path crates/rein --locked --features gui
```

也可以运行 `./scripts/install.sh`：有 `npm` 时会自动编译网页界面（`REIN_INSTALL_GUI=0` 只装命令行）。Docker、Docker Compose 和冒烟测试见 [docs/manual/02-installation.md](docs/manual/02-installation.md)。

## 快速开始

```bash
# 1. 给 rein 一个 API key（或者：export GEMINI_API_KEY=...）
rein keys set GEMINI_API_KEY

# 2. 选择要接入 rein 的 coding 软件（会先询问；只想看看用 --list）
rein init

# 3. 检查是否都接好了
rein doctor
```

按客户端选择是 v1.5.6 加入的。v1.5.5 及更早版本（`rein init --help` 里没有 `--list`）运行 `rein init` 会不经询问配置所有找到的客户端，包括 Codex hook：先用 `rein init --dry-run` 看一遍，或者手动添加条目（[agent 安装指南](docs/INSTALL_FOR_AGENTS.md#step-4-connect-mcp-clients)）。

配置完之后要重启每个被配置的应用，大多数客户端只在启动时读取 MCP 配置。`rein doctor` 会列出哪些客户端已经配置了 rein，并指出命令路径已经失效的条目。

MCP 客户端会自己启动 `rein serve`。想手动试一下：

```bash
rein store -t debug -c "worker 的 OOM 是连接池大小导致的" -I high
rein recall "连接池"
```

## 网页界面

rein 的网页界面（Neural Wiki）直接打包在程序里。用 `--features gui` 编译后，运行 `rein gui on`（或 `rein serve --gui`），打开 <http://localhost:8680>。

主要页面：Dashboard（活动趋势、库的总量、正在使用的 AI key、最新记忆）、Memories（按主题或冷热层搜索筛选，查看证据）、Brain View（所有记忆和概念组成的图，带时间滑块）、Knowledge Graph（某个 memoir 的概念和关系）、Timeline（会话和它产生的记忆，按时间排列）、AI Keys（每个 AI 角色用的服务商和模型，key 打码显示）。另外还有 Adaptive Engine、Artifacts、Provenance、Synthesis Lab、Connectors 和 Settings。截图见[英文 README](README.md#the-web-gui)，页面说明和界面认证见 [Integrations → Neural Wiki GUI](docs/manual/integrations.md#neural-wiki-gui)。

## 常用命令

| 命令 | 作用 |
|---|---|
| `rein store` / `recall` / `update` / `forget` | 写入、检索、修改和删除记忆 |
| `rein recent`、`topics`、`stats`、`health` | 浏览记忆库 |
| `rein canonicals`、`evidence <id>`、`dedup-log` | 查看 canonical 记忆、它背后的证据和合并历史 |
| `rein cleanup [topic \| --all] [--dry-run]` | 合并主题变体、去重，然后刷新自适应状态；从不硬删除 |
| `rein gc`、`organize`、`consolidate`、`dedup` | 单独运行某一项维护 |
| `rein init`、`doctor`、`config`、`status` | 配置客户端、诊断、查看配置和服务状态 |
| `rein providers …`、`keys …` | 为每个环节选择模型厂商，管理 API key |
| `rein gui on/off`、`proxy on/off` | 在后台启动或停止网页界面、代理 |
| `rein serve [--sse] [--gui] [--proxy]` | 运行 MCP 服务（默认 stdio） |

更多命令见 [docs/reference/cli.md](docs/reference/cli.md)，具体参数用 `rein <命令> --help` 查看；40 个 MCP 工具见 [docs/reference/mcp-tools.md](docs/reference/mcp-tools.md)，REST API 见 [docs/reference/rest-api.md](docs/reference/rest-api.md)。

## 配置

配置按以下顺序生效（靠前的优先）：环境变量，然后 TOML 文件（`$REIN_CONFIG`，否则取 `~/.rein/config.toml` 和 `~/.config/rein/config.toml` 中第一个存在的），最后是内置默认值。API key 依次从环境变量、`~/.rein/secrets.env`、配置文件里的明文 `api_key` 读取。

常用环境变量：

| 变量 | 用途 |
|---|---|
| `GEMINI_API_KEY` | Google Gemini key（embedding 和 LLM 功能的默认服务商） |
| `OPENAI_API_KEY`、`PERPLEXITY_API_KEY` 等 | 各厂商的 key；`rein providers vendors` 会列出每个厂商读取哪个变量 |
| `REIN_HTTP_TOKEN` | 回环地址以外访问 HTTP 时用的 owner bearer token |
| `REIN_DB`、`REIN_CONFIG` | 覆盖数据库或配置文件路径 |
| `REIN_LOG` | 日志级别（`info`、`debug` 等） |

**服务商。** embedding 和每个 LLM 环节（提取、查询扩写、重排、摘要、评审）都可以单独选择 Google Gemini 或 26 个 OpenAI 兼容预设之一，包括 OpenAI、Anthropic、OpenRouter、DeepSeek、Mistral、Voyage，以及本地的 Ollama / LM Studio / vLLM。例如：

```bash
rein providers vendors                               # 有哪些可选
rein providers set embedding --provider perplexity --model pplx-embed-v1-4b --dimensions 2560
rein keys set PERPLEXITY_API_KEY --stdin < key.txt
rein providers status --probe                        # 逐个调用一次检查
rein warmup --reembed-all                            # 换了 embedding 模型之后需要重新向量化
```

每个数据库同一时间只用一个 embedding 模型。全部配置项见 [docs/reference/config.md](docs/reference/config.md)；服务商、key 和模型迁移见 [Operations → Providers and API keys](docs/manual/06-operations.md#providers-and-api-keys)。在防火墙后面或需要走 API 网关时，见 [Integrations → Endpoint override](docs/manual/integrations.md#endpoint-override)。

## 智能体集成

大部分配置 `rein init` 会帮你写好，完整配置见 [docs/manual/integrations.md](docs/manual/integrations.md)。

- **Claude Code hook。** `PostToolUse`、`PreCompact` 和 `Stop` 把内容送进异步记忆管线。`UserPromptSubmit` 可以在每条提示里注入召回到的上下文（`[hooks.claude] prompt_context_source = "recall"`，默认关闭）。[完整配置](docs/manual/integrations.md#claude-code-hooks)
- **Codex CLI hook。** 六个事件（会话开始、工具调用前、权限请求、工具调用后、提示、结束）；工具调用前和权限请求两个 hook 只会拒绝明显有破坏性的 shell 命令。[完整配置](docs/manual/integrations.md#codex-cli-hooks)
- **其他客户端。** Cursor / Grok Build、Windsurf、VS Code、Gemini CLI、Antigravity 和 OpenCode 目前只通过 MCP 工具使用 rein，rein 还没有为它们提供 hook。其中允许改模型 base URL 的，可以用下面的代理记录会话。
- **只记录的代理。** `rein serve --proxy` 监听 `127.0.0.1:8690`，记录 Claude Code、Codex（API key 或 ChatGPT 登录）、Cursor、Windsurf 以及任何 OpenAI 兼容客户端的对话，请求原样转发。[设置和 shell 别名](docs/manual/integrations.md#record-only-proxy)
- **HTTP / SSE 与网页界面。** `rein serve --sse` 或 `--gui`，端口 8680；绑定非回环地址需要 token。[详情](docs/manual/integrations.md#remote-access-over-httpsse)

## 性能与成本

| 指标 | 目标 |
|---|---|
| BM25、HNSW、FTS5 和已缓存向量的检索 | < 1 ms |
| 需要调用 embedding API 的向量检索 | < 300 ms |
| 带去重的写入 | < 5 ms |
| 内存占用 | 2-5 MB |
| release 二进制 | 约 13 MB（命令行），约 16 MB（带网页界面） |

embedding 用 Gemini 免费额度、存储在本地 SQLite，日常个人使用基本不花钱；规模大了也在每月 0.03 美元以内。Supermemory 是可选的。

## 文档导航

| 想要…… | 去看 |
|---|---|
| 了解整个系统 | [Manual](docs/manual/README.md)：概览、机制、架构、算法 |
| 在一处看到所有功能、默认值和流程图 | [Feature reference](docs/manual/feature-reference.md) |
| 日常运维 | [Operations](docs/manual/06-operations.md) |
| 远程暴露 rein | [Remote MCP deployment](docs/manual/02b-remote-mcp-deployment.md)、[Security](docs/manual/07-security.md) |
| 配置 hook、代理或网页界面 | [Integrations](docs/manual/integrations.md) |
| 查参考资料 | [CLI](docs/reference/cli.md) · [MCP tools](docs/reference/mcp-tools.md) · [REST](docs/reference/rest-api.md) · [Config](docs/reference/config.md) |
| 看改了什么 | [CHANGELOG](CHANGELOG.md) · [Release history](docs/release-history.md) · [GitHub Releases](https://github.com/lyr1cs/rein/releases) |
| 参与贡献 | [CONTRIBUTING.md](CONTRIBUTING.md) · [AGENTS.md](AGENTS.md) |

## 许可证

Copyright (C) 2026 lyr1cs。以 **AGPL-3.0-or-later** 授权，见 [LICENSE](LICENSE)。

rein 是一个服务端程序（MCP / REST / 网页界面）。根据 AGPL 第 13 条，如果你把修改过的 rein 作为网络服务提供给其他人使用，就必须向这些用户提供修改后的源码。个人自托管、组织内部部署，以及通过公开 API 和 rein 通信的工具（Claude Code、Cursor、IDE 插件等）都不受影响。

如果需要非 AGPL 的商业授权，请开一个 issue：版权持有人保留双重授权的权利。
