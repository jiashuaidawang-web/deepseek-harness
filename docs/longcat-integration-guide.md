# LongCat 接入 deepseek-harness 操作手册

本文档说明如何将 LongCat 模型接入 DeepSeek Harness，包括代码结构、配置步骤和使用方法。

## 0. 前置条件

在开始之前，确认以下环境要求：

- **Node.js v22.13+**（项目要求 `^22.19 || >=24`，pnpm 11.7.0 需要 v22.13+）
- **pnpm 11.x**（通过 corepack 安装）

如果 shell 默认是 Node v20，先切换：

```bash
nvm use 22
```

确认版本：

```bash
node --version   # 应显示 v22.x.x 或更高
```

> ⚠️ 如果跳过这一步，`pnpm install` 会报错 `ERR_UNKNOWN_BUILTIN_MODULE: No such built-in module: node:sqlite`。

## 1. 架构概述

LongCat 通过 **OpenAI chat-completions 格式**接入，复用 OpenAI `/v1/chat/completions` 协议。接入方式为新建一个 adapter 包 `packages/llm/llm-longcat/`，仿照 `llm-deepseek` 的实现。

### 文件结构

```
packages/llm/llm-longcat/
├── package.json              # 包元信息，依赖 eventsource-parser + schemastery
├── tsconfig.json             # TypeScript 配置
├── src/
│   ├── index.ts              # 插件入口：Config schema + apply() 注册
│   ├── adapter.ts            # LongCatAdapter：fetch + SSE + 错误处理
│   ├── serialize.ts          # harness 消息 → OpenAI wire format
│   ├── translate.ts          # SSE payloads → StreamChunk
│   ├── sse.ts                # eventsource-parser SSE 分帧
│   ├── types.ts              # OpenAI wire format 类型
│   └── invariant.ts          # 包不变量伴侣
├── tests/
│   ├── adapter.spec.ts       # adapter 单元测试（含 mock server）
│   ├── serialize.spec.ts     # 序列化测试
│   ├── sse.spec.ts           # SSE 解析测试
│   ├── translate.spec.ts     # 翻译层测试
│   ├── loader-composition.spec.ts  # 真实 Loader 组合测试
│   ├── longcat.e2e.ts        # 真实 API 端到端测试
│   ├── mock-server.ts        # mock chat-completions 服务器
│   ├── assemble.ts           # 流式组装测试辅助
│   └── profile-longcat/      # 最小化验证 profile
│       └── cordis.yml
├── README.md                 # 包文档（英文）
├── README.zh.md              # 包文档（中文）
└── README.i18n.yaml          # 双语配对记录
```

## 2. 注册点（Repository Wiring）

LongCat adapter 需要注册到以下几个仓库配置文件中：

| 文件 | 改动 |
|---|---|
| `packages/bundle/base/cordis.patch.yml` | 添加 `id: llm-longcat` 插件行 |
| `packages/bundle/base/package.json` | `dependencies` 添加 `@deepseek-ai/dsh-llm-longcat` |
| `apps/cli/package.json` | `dependencies` 添加 `@deepseek-ai/dsh-llm-longcat` |
| `tsconfig.host.json` | `references` 添加 `{ "path": "./packages/llm/llm-longcat" }` |
| `packages/llm/README.md` | 包表添加 `llm-longcat/` 行 |

> **注意**：新版本（0.1.2-alpha.2）已移除 `knip.json`，无需修改。

## 3. 配置步骤

### 3.1 安装依赖

```bash
pnpm install
```

### 3.2 配置 API Key

LongCat API Key 支持两种配置方式（优先级从高到低）：

#### 方式一：凭证文件（推荐）

编辑 `$DSH_HOME/.credentials.yaml`（默认 `~/.dsh/.credentials.yaml`）：

```yaml
version: 1
records: {}
refs:
  LONGCAT_V2_API_KEY: your_longcat_api_key_here
```

#### 方式二：环境变量

```bash
export LONGCAT_API_KEY=your_longcat_api_key_here
```

然后在 `~/.dsh/settings.yaml` 中配置：

```yaml
llm-longcat:
  apiKeyEnv: LONGCAT_API_KEY   # 或 LONGCAT_V2_API_KEY
```

### 3.3 配置模型（可选）

在 `~/.dsh/settings.yaml` 中添加 `llm-longcat` 节：

```yaml
llm-longcat:
  apiKeyEnv: LONGCAT_V2_API_KEY
  baseURL: https://api.longcat.chat/openai   # 可选，默认即此
  maxTokens: 131072                           # 可选，默认 128K
  defaultContextWindow: 1000000              # 可选，默认 1M
  models:
    - id: LongCat-2.0
      name: LongCat-2.0
      contextWindow: 1000000
      maxTokens: 131072
```

### 3.4 构建

```bash
pnpm run build
```

## 4. 启动与使用

### 4.1 启动 Web 服务

```bash
pnpm dsh web
```

服务启动后，浏览器访问输出的 URL（含 token）。

### 4.2 切换模型到 LongCat

Web UI 默认使用 DeepSeek 模型。切换到 LongCat：

1. 打开聊天界面
2. 点击输入框左上角的**模型名称**（如 `DeepSeek-V4-Flash`）
3. 在模型选择器中选择 **LongCat → LongCat-2.0**
4. 开始对话

> 也可在输入框输入 `/model` 打开模型选择器。

## 5. 核心实现说明

### 5.1 请求流程

```
ctx.llm.stream(options)
  → LlmRuntime 路由到 LongCatAdapter
  → resolveApiKey() 解析凭证
  → serializeRequest() 序列化为 OpenAI format
  → fetch(baseURL + '/chat/completions')
  → parseSse() 解析 SSE 流
  → translate() 转换为 StreamChunk
  → 发出 chunks（text-delta / tool-call-delta / usage / finish）
```

### 5.2 错误处理

| HTTP 状态 | 错误码 | 说明 |
|---|---|---|
| 401/403 | `AUTH` | 认证失败，检查 API Key |
| 429 | `RATE_LIMIT` | 频率限制，自动重试 |
| 400 (context) | `CONTEXT_WINDOW_EXCEEDED` | 上下文超长 |
| 413, 400 | `INVALID_REQUEST` | 请求格式错误 |
| 5xx | `SERVER` | 服务端错误，自动重试 |
| 其他 | `HTTP_<status>` | 原样返回 |

### 5.3 重试策略

默认 `normal` 模式，5 次重试，退避延迟 500ms-10s。可配置：

```yaml
llm-longcat:
  retryPolicy:
    mode: normal
    maxRetries: 5
    backoff:
      initialDelayMs: 500
      maxDelayMs: 10000
      jitterRatio: 0.1
```

## 6. 验证

### 6.1 单元测试

```bash
pnpm vitest run packages/llm/llm-longcat
```

### 6.2 真实 API 测试

```bash
LONGCAT_API_KEY=your_key pnpm run test:e2e -- packages/llm/llm-longcat/tests/longcat.e2e.ts
```

### 6.3 手动验证（headless 模式）

```bash
LONGCAT_API_KEY=your_key node --import tsx/esm \
  packages/test-support/loader-smoke/tests/fixtures/headless-driver.ts \
  packages/llm/llm-longcat/tests/profile-longcat/cordis.yml \
  "What is 2+2? Answer with just the number."
```

## 7.  Tool Calling / MCP / Playwright

LongCat 的 tool calling 能力**自动可用**——只要模型支持函数调用，adapter 会：
1. 将 harness 工具定义序列化为 OpenAI `tools` 格式
2. 解析模型返回的 `tool_calls` 块
3. 执行工具并将结果返回模型继续对话

**MCP 和 Playwright** 是 provider 无关的，走 `mcp-client` 桥接，任何支持 tool calling 的 provider（包括 LongCat）都能用。

## 8. 常见问题

### Q: 模型选择器看不到 LongCat？

1. 确认 `pnpm install` 已运行（创建 workspace symlink）
2. 确认 `packages/bundle/base/cordis.patch.yml` 有 `llm-longcat` 行
3. 重启 `pnpm dsh web`

### Q: 发消息返回 AUTH 错误？

检查 API Key 是否正确配置在 credentials 文件或环境变量中。

### Q: Web 服务启动报 "Cannot find package '@deepseek-ai/dsh-llm-longcat'"？

运行 `pnpm install` 让 pnpm 创建 workspace symlink。

### Q: 默认模型仍是 DeepSeek？

Web 默认模型由 `agent-default-model` 插件配置（base bundle 中）。需要手动切换到 LongCat。

## 9. 支持的配置字段

| 字段 | 默认值 | 说明 |
|---|---|---|
| `apiKeyEnv` | `LONGCAT_API_KEY` | 凭证引用名 |
| `baseURL` | `https://api.longcat.chat/openai` | API 端点 |
| `maxTokens` | `131,072` | 每请求输出上限 |
| `defaultContextWindow` | `1,000,000` | 上下文容量回退 |
| `models` | `[LongCat-2.0]` | 建议模型目录 |
| `streamIdleTimeoutMs` | `300,000` | 流空闲超时（5 分钟） |
| `maxInlineRequestImageBytes` | `20 MiB` | 图片 payload 上限 |
| `maxImagesPerRequest` | `600` | 每请求图片数上限 |
| `inlineImageOffloadByteQuantum` | `10 MiB` | 图片卸载量子 |
| `imageOffloadCountQuantum` | `20` | 图片数卸载量子 |
| `retryPolicy` | normal, 5 retries | 重试策略 |

## 10. 已知限制

- **无 Files API**：LongCat 未声明 Files API，图片仅通过 inline base64 发送
- **无 thinking/reasoning 通道**：LongCat 未声明 thinking 支持，不发送 `reasoning_effort`
- **无图片 token 定价**：`imageRequestPricing` 返回 undefined，token meter 回退中性估算
