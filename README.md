# JEV Router and Safety Service

一个决策推理代理：接收 `state`，按 `config/policy.yaml` 组装问题，并由每次请求的
`backend` 选择本地 **vLLM + autotrust/JEV-27B** 或远程 **TypeSafe AI Jev**。
服务把后端返回的校准概率整理成稳定的 `answers` 结构，不做阈值判断、不解析路由，
也不使用 System 2 生成路径。

`.env` 中的 `ENABLE_LOCAL_MODEL` 控制是否加载本地模型：设为 `false` 时不会启动
本地 vLLM、不占用 GPU，所有请求只走线上 TypeSafe Jev。

```text
client ──> jev27-router :8100 ──> jev27-vllm :8000  (JEV-27B, System 1)
                              └──> api.typesafe.ai   (backend="jev")

# ENABLE_LOCAL_MODEL=false
client ──> jev27-router :8100 ──> api.typesafe.ai   (backend 默认为 "jev")
```

JEV-27B 是 Qwen3.8-27B 上的双模式模型：System 1 用 LoRA + 决策头做一次前向，
返回 `noul` / `choice` / `score` 的校准概率；System 2 是未经改动的 Qwen3.8-27B
文本生成。**本服务只使用 System 1**，请求固定带 `thinking: "off"`。

## 目录

```text
JEV-router-service/
├── app/
│   ├── main.py             # FastAPI 入口、鉴权、健康检查、错误映射
│   ├── config.py           # 环境变量 -> Settings
│   ├── engine.py           # VLLMDecisionEngine + JevDecisionEngine
│   ├── policy.py           # policy.yaml 加载与校验
│   ├── service.py          # 问题组装、后端分派、本地规则扫描
│   ├── schemas.py          # 请求/响应模型
│   └── security_rules.py   # 提示注入等正则规则
├── config/policy.yaml      # 路由候选与安全信号（唯一策略源）
├── scripts/
│   ├── download_model.sh   # 下载 JEV-27B（约 54 GB）
│   ├── smoke_vllm.sh       # 直连 vLLM 的冒烟测试
│   └── smoke_test.sh       # 经 router 的端到端冒烟测试
├── tests/test_service.py   # 40 个单测，不加载模型
├── Dockerfile              # 只包含 router，不包含 torch/vLLM
├── docker-compose.yml      # jev27-vllm + jev27-router
├── requirements.txt
└── .env.example
```

## 部署要求

| 项目 | 要求 |
|---|---|
| 模型 | `autotrust/JEV-27B`，Apache-2.0，Qwen3.8-27B 主干，bf16 |
| 权重 | 约 52 GB + 0.45 GB LoRA，下载目录约 54 GB |
| GPU | 单卡 80 GB（H100/A100/H200）可跑 32K；2×48 GB 可用 TP=2；完整 256K 需约 183 GB（B200） |
| 显存估算 | KV 约 65 KB/token：32K ≈ 2.1 GB，128K ≈ 8.5 GB，256K ≈ 17 GB |
| 软件 | Docker + NVIDIA Container Toolkit；支持 `qwen3_5` 的 vLLM |
| 启动时间 | 加载权重 + CUDA Graph + LoRA 约 3–8 分钟 |
| 语言 | 模型卡标注 `language: en`；中文样例可用，但上线前必须用真实中文流量验证 |

Compose 默认使用 `vllm/vllm-openai:v0.31.0`。`serve_decide.py` 依赖
`vllm.entrypoints.launchers.api_server.entry`、`--logprobs-mode`、
`allowed_token_ids` 和 `lm_head` LoRA，如果该镜像与模型作者测试的开发版不兼容，
用 `VLLM_IMAGE` 换成对应的 nightly/开发版即可。

## 快速开始

### 1. 下载模型

```bash
bash scripts/download_model.sh
# 或手动：
# hf download autotrust/JEV-27B --local-dir models/JEV-27B
```

Windows Git Bash 下如果没有 `python3`，用 `PYTHON=python bash scripts/download_model.sh`。

脚本会保留 `serve_decide.py`、`adapter_vllm/`、`calibration.json` 和权重，
这些是 `/v1/decide` 必需的。模型目录默认 `./models/JEV-27B`。

### 2. 配置

```bash
cp .env.example .env
```

下面的示例默认 `PORT=8100`；如果 `.env` 里改成了别的端口，请把示例中的 8100 一并替换。

至少修改：

```dotenv
SERVICE_API_KEY=replace-with-a-long-random-value
PORT=8100
VLLM_MODEL=autotrust/JEV-27B
VLLM_MAX_MODEL_LEN=32768
```

如果只使用线上模型，不需要下载 54 GB 权重，设置：

```dotenv
ENABLE_LOCAL_MODEL=false
JEV_API_KEY=your-typesafe-api-key
```

如果 `.env` 里已有旧的 `LAYA_*` 变量，可以删掉；新代码不再读取它们。

### 3. 启动

```bash
docker compose up -d --build
docker compose logs -f jev27-vllm
```

`ENABLE_LOCAL_MODEL=false` 时执行同一条命令即可：`jev27-vllm` 容器会打印
`local JEV-27B model disabled; skipping load.` 后以退出码 0 结束，不加载权重，
router 只连接线上 Jev。此时 `/health/ready` 返回的 `backend` 为 `jev`。
如果机器没有 GPU、也不想拉取 vLLM 镜像，可以只启动 router：

```bash
docker compose up -d --build jev27-router
```

启用本地模型时，首次启动会拉取 vLLM 镜像并加载约 54 GB 权重。就绪检查：

```bash
curl http://127.0.0.1:8000/v1/decide/info
curl http://127.0.0.1:8100/health/ready
```

`/v1/decide/info` 会返回 `protocol`、`max_options`、温度等；router 的
`/health/ready` 在 vLLM 健康后才会变成 200。

### 4. 直接验证 vLLM

```bash
bash scripts/smoke_vllm.sh
```

或手动发一个 choice 决策：

```bash
curl -sS http://127.0.0.1:8000/v1/decide \
  -H 'Content-Type: application/json' \
  -d '{
    "kind": "choice",
    "state": "SKU AX-330 stock at 8% of safety level; supplier late twice this quarter.",
    "question": "Supplier response for this scenario.",
    "options": ["issue_warning", "renegotiate", "dual_source", "maintain"]
  }'
```

返回：

```json
{
  "kind": "choice",
  "options": ["issue_warning", "renegotiate", "dual_source", "maintain"],
  "probabilities": [0.2541, 0.1253, 0.6200, 0.0007],
  "choice_index": 2,
  "choice": "dual_source",
  "adaptation": "native",
  "protocol": "jev27-bare-v1",
  "model": "autotrust/JEV-27B"
}
```

`noul` 返回 `[P(false), P(true)]`，`score` 返回 0–5 六档概率。System 2 仍走标准
OpenAI 接口：

```bash
curl -sS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "autotrust/JEV-27B",
    "messages": [{"role": "user", "content": "In one sentence, what is safety stock?"}],
    "max_tokens": 60,
    "chat_template_kwargs": {"enable_thinking": false}
  }'
```

## Router 接口

请求体包含 `state` 和可选的 `backend`：

```json
{
  "request_id": "req-1001",
  "backend": "local",
  "state": {
    "request": "分析这个多线程CUDA程序为什么偶尔发生非法内存访问",
    "context": {"source": "coding-agent"}
  }
}
```

- `backend: "local"`：调用本地 vLLM 的 `/v1/decide`。`ENABLE_LOCAL_MODEL=true`
  时这是默认值；关闭本地模型后显式传 `local` 会返回 503。
- `backend: "jev"`：把同一份 `state` 和 `questions` 转发给 TypeSafe AI Jev。
- `backend` 省略时：本地模型启用则走 `local`，关闭则走 `jev`。
- `request_id`、`backend` 均可省略。

三个业务接口：

- `POST /v1/route`：只问路由问题。
- `POST /v1/safety/check`：只问安全信号，附带本地规则命中。
- `POST /v1/decision`：一次请求同时问路由和安全。

```bash
curl -X POST http://127.0.0.1:8100/v1/decision \
  -H "Content-Type: application/json" \
  -H "X-API-Key: replace-with-a-long-random-value" \
  -d '{
    "request_id": "req-1001",
    "backend": "local",
    "state": {"request": "分析这个多线程CUDA程序为什么偶尔发生非法内存访问"}
  }'
```

响应保持原有结构：

```json
{
  "request_id": "req-1001",
  "policy_version": "1.0",
  "checkpoint": "autotrust/JEV-27B",
  "answers": {
    "routing__target_model": {
      "choice": "reasoning",
      "confidence": 0.82,
      "probabilities": {"fast": 0.03, "general": 0.15, "reasoning": 0.82}
    },
    "safety__prompt_injection": {"noul": 0.03}
  },
  "rule_matches": []
}
```

映射规则：

- `routing__target_model` → `/v1/decide kind=choice`。候选 option 为
  `"<路由名>: <policy 描述>"`，返回按 `choice_index` 映射回路由名。
- `safety__<name>` → `/v1/decide kind=noul`，返回 `{"noul": P(true)}`。
- 一次 `/v1/decision` 会并发发出 1 个路由问题 + 7 个安全问题，共 8 个请求；
  并发数由 `VLLM_MAX_WORKERS` 控制（默认 8）。
- `rule_matches` 只来自本地正则规则，和模型概率相互独立。

## 配置项

| 环境变量 | 默认值 | 含义 |
|---|---:|---|
| `SERVICE_API_KEY` | 空 | 非空时 `/v1` 要求 `X-API-Key` |
| `PORT` | `8100` | router 监听端口 |
| `POLICY_PATH` | `/app/config/policy.yaml` | 策略文件路径；可切到 `/app/config/policy.en.yaml` |
| `MAX_STATE_CHARS` | `4000` | `state` 序列化后的最大字符数，超限 413 |
| `ENABLE_RULE_CHECKS` | `true` | 是否启用本地安全规则 |
| `ENABLE_LOCAL_MODEL` | `true` | 是否启动并加载本地 JEV-27B；`false` 时只走线上 Jev |
| `VLLM_BASE_URL` | `http://127.0.0.1:8000` | vLLM 地址；Compose 内为 `http://jev27-vllm:8000` |
| `VLLM_MODEL` | `autotrust/JEV-27B` | vLLM `--served-model-name`，也用于响应 `checkpoint` |
| `VLLM_TIMEOUT_SECONDS` | `60` | 单次 `/v1/decide` 超时 |
| `VLLM_STARTUP_TIMEOUT_SECONDS` | `900` | 启动时等待 vLLM `/health` 的上限 |
| `VLLM_MAX_WORKERS` | `8` | 每个决策请求的并发 `/v1/decide` 数 |
| `VLLM_IMAGE` | `vllm/vllm-openai:v0.31.0` | vLLM 镜像 |
| `JEV27_MODEL_DIR` | `./models/JEV-27B` | 宿主机模型目录 |
| `VLLM_PORT` | `8000` | 宿主机回环端口 |
| `VLLM_MAX_MODEL_LEN` | `32768` | vLLM 最大上下文 |
| `VLLM_GPU_MEMORY_UTILIZATION` | `0.90` | 显存占用比例 |
| `VLLM_TENSOR_PARALLEL_SIZE` | `1` | 张量并行卡数；2×48 GB 时设为 2 |
| `JEV_API_URL` | 官方 System One URL | 远程 Jev 端点 |
| `JEV_API_KEY` | 空 | 仅 `backend=jev` 需要 |
| `JEV_MODEL` | `jev-latest` | 远程 Jev 模型名 |
| `JEV_TIMEOUT_SECONDS` | `30` | 远程 Jev 超时 |

## 运行与测试

单测不加载模型，也不需要 GPU：

```bash
python -m unittest discover -s tests -t . -v
```

当前覆盖 40 项：策略组装、`state` 透传、choice/noul/score 映射、8 问并批、
健康等待、超时、上游 5xx、Jev 请求契约、本地模型开关和配置校验。

本地只跑 router（已有可用的 vLLM）：

```powershell
pip install -r requirements.txt
$env:POLICY_PATH="./config/policy.yaml"
$env:VLLM_BASE_URL="http://127.0.0.1:8000"
python -m uvicorn app.main:app --host 0.0.0.0 --port 8100 --workers 1
```

只连线上 Jev、不启动本地模型：

```powershell
$env:POLICY_PATH="./config/policy.yaml"
$env:ENABLE_LOCAL_MODEL="false"
$env:JEV_API_KEY="your-typesafe-api-key"
python -m uvicorn app.main:app --host 0.0.0.0 --port 8100 --workers 1
```

端到端：

```bash
bash scripts/smoke_test.sh
```

## 显存与上下文策略

1. **先 32K，再按需上调。** 80 GB 卡上 52 GB 权重 + 32K KV（约 2 GB）+ CUDA
   Graph 余量比较安全；模型卡建议 80 GB 卡最高从 `131072` 起试。
2. **256K 不是 80 GB 能承受的配置。** 权重 52 GB + KV 17 GB + 运行时开销接近
   183 GB B200 的量级；需要长上下文时优先做检索/截断，而不是硬上 256K。
3. **2×48 GB 用 TP=2。** 设置 `VLLM_TENSOR_PARALLEL_SIZE=2` 和
   `CUDA_VISIBLE_DEVICES=0,1`；先用 `VLLM_MAX_MODEL_LEN=32768` 验证。
4. **`MAX_STATE_CHARS` 与 `VLLM_MAX_MODEL_LEN` 要匹配。** 默认 4000 字符只占
   32K 上下文的一小部分；把它调到十万级之前先算 KV 显存。
5. **一次决策 8 个请求。** `--enable-prefix-caching --mamba-cache-mode align`
   会让同类问题复用 `[kind]/[state]` 前缀；并发太高会增加 KV 占用，必要时把
   `VLLM_MAX_WORKERS` 降到 4。

## 策略与校准

- JEV-27B 输出的是校准概率，但模型卡明确提示：**阈值必须在你自己的流量上校准**。
  服务不提供 `allow`/`review`/`block` 判定。
- 模型卡标注语言为英文。当前 `policy.yaml` 的问题是中文；模型在中文 V2EX 样例上
  表现正常，但仍建议用真实中文流量对比英文版 prompt。仓库已提供同结构的
  `config/policy.en.yaml`，在 `.env` 里设 `POLICY_PATH=/app/config/policy.en.yaml`
  即可切换，无需改代码。
- `policy.yaml` 里的 `model_uid`（Qwen3-8B / Qwen3-32B / GLM-5.3）只是下游模型
  目录的标签，服务不会调用它们；JEV-27B 只负责给出选择概率。
- 选项顺序会影响约 7% 的 16 选项答案（模型作者自报）。对顺序敏感的业务可以对
  同一问题跑多个选项顺序并平均。
- 这是 TypeSafe Jev 1.13 的开源蒸馏学生模型，不是 TypeSafe 官方产品；模型卡
  声明与 TypeSafe 无隶属关系。

## 常见问题

| 现象 | 处理 |
|---|---|
| vLLM 启动报找不到 `qwen3_5` / 模型架构不支持 | 换支持 Qwen3.5 的 vLLM 镜像：`VLLM_IMAGE=...` |
| `serve_decide: start vLLM with --lora-modules ...` | 确认 Compose 的 `--lora-modules jev-decision=...` 没被覆盖 |
| `ModuleNotFoundError: vllm.entrypoints.launchers...` | `serve_decide.py` 与镜像版本不匹配，改用作者测试的 nightly |
| 启动 OOM | 降低 `VLLM_MAX_MODEL_LEN` / `VLLM_GPU_MEMORY_UTILIZATION`，或 TP=2 |
| `Free memory on device cuda:N ... less than desired GPU memory utilization` | 该卡已被其他进程占用；把 `VLLM_GPU_MEMORY_UTILIZATION` 降到 `0.65` 左右，或换空闲 GPU / 释放该卡 |
| router 返回 503 `model is not ready` | vLLM 还在加载；看 `docker compose logs -f jev27-vllm` |
| router 返回 503 `local model is disabled` | `.env` 里 `ENABLE_LOCAL_MODEL=false`；改用 `backend: "jev"` 或重新启用本地模型 |
| `ENABLE_LOCAL_MODEL=false` 时 `/health/ready` 返回 503 | 未配置 `JEV_API_KEY`；线上 Jev 必须带 API key |
| router 返回 502 | `/v1/decide` 上游失败；检查 vLLM 日志和 `VLLM_BASE_URL` |
| 中文请求解析失败（Windows Git Bash） | 不要把中文直接放进 `curl -d`，用 `--data-binary @body.json` 或 smoke 脚本 |

## 上游资料

- 模型卡：<https://huggingface.co/autotrust/JEV-27B>
- `serve_decide.py`：<https://huggingface.co/autotrust/JEV-27B/blob/main/serve_decide.py>
- vLLM 支持模型：<https://docs.vllm.ai/en/v0.31.0/models/supported_models/>
- TypeSafe Jev API：<https://docs.typesafe.ai/api.md>
