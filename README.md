# JEV System One Gateway

一个 **TypeSafe Jev 兼容的 System One 决策服务**：客户端提交 `state` 和一组
`choice` / `noul` / `score` 问题，服务返回每个问题的**校准概率**。网关直接提供
JEV 风格的 `POST /v1/systemone`。**启动时只从 `.env` 选择一个后端模型，启动后
不能切换**；请求里的 `model` 字段会被忽略。

```text
client
  │  POST /v1/systemone  {model, state, questions}
  ▼
jev-systemone :8200
  └── 只加载 ACTIVE_MODEL 选中的一个：
      ├── autotrust/JEV-27B              vLLM + serve_decide.py      POST /v1/decide
      ├── PelaAI/KnowLine-26B-A4B-Gen2.5 SGLang + knowline_server    POST /v1/systemone
      ├── openjev/OpenJev-1.1            vLLM + helper/compat.py     POST /v1/systemone
      ├── fastino/GLiDE-27B              glide.server                POST /v1/systemone
      └── jev-latest                     api.typesafe.ai             POST /v1/systemone
```

服务只返回模型给出的概率，不做阈值判断，也不生成文本。`/v1/route`、
`/v1/safety/check`、`/v1/decision` 仍保留，供已有调用方按 `config/policy.yaml`
提问；新接入应直接使用 `/v1/systemone`。

## 支持的模型

| 模型 | 权重 | 推荐 GPU | 上游协议 | 服务方式 | 许可 |
|---|---:|---|---|---|---|
| `autotrust/JEV-27B` | ~54 GB | 1×80 GB，或 2×48 GB TP=2 | `decide` | vLLM + 模型自带 `serve_decide.py` | Apache-2.0 |
| `PelaAI/KnowLine-26B-A4B-Gen2.5` | ~52 GB | 1×80 GB | `systemone` | SGLang 0.5.21 + `knowline_server.py` | Apache-2.0 |
| `openjev/OpenJev-1.1` | ~55 GB (BF16) | 1×80 GB（官方用 fp8 加载）；FP8 仓库约 30 GB | `systemone` | vLLM 0.29.0 + `helper/compat.py` | 权重 **CC-BY-NC-4.0**，helper Apache-2.0 |
| `fastino/GLiDE-27B` | ~52 GB | 1×80 GB（单卡，不能 TP） | `systemone` | `python -m glide.server` | Fastino Community License |

要点：

- **JEV-27B** 是 Qwen3.8-27B 上的双模式决策模型。本服务只用 System 1 的
  `/v1/decide`，请求固定带 `thinking: "off"`。
- **KnowLine-26B** 原生暴露 `/v1/systemone`，官方推荐 SGLang 而不是 vLLM。
  该系列 31B 已从本项目中移除，由 OpenJev 1.1 替代。
- **OpenJev-1.1** 是独立的 27B 开源决策模型（不是 TypeSafe 产品）。官方服务栈是
  vLLM 0.29.0 + `helper/compat.py`，helper 暴露 `/v1/systemone`，健康检查是
  `GET /v1/version`。BF16 仓库约 55 GB，官方实测在 1×80 GB 上用
  `--quantization fp8` 加载；默认上下文 16,384，单请求最多 52 个选项一轮，
  超过会分多轮。**权重许可为 CC-BY-NC-4.0，禁止商业使用**；helper 文件是
  Apache-2.0。商用请改用厂商授权版本或其它模型。
- **GLiDE-27B** 是 Qwen3.8-27B 改造的非生成式决策模型（无 `lm_head`），
  **不能用 vLLM 服务**；官方 `glide.server` 原生暴露 `/v1/systemone`。
  `score` 字段是 argmax 档位，概率加权值在 `expected_level`，网关会统一成
  TypeSafe 的 `score`（期望值）。
- GLiDE 使用 Fastino Community License，年营收超过 1000 万美元的商用需单独
  签约并展示 “Built with Fastino GLiDE”。

## 单活模型

`ACTIVE_MODEL` 是唯一的运行时后端选择，必须在启动前写进 `.env`：

```dotenv
ACTIVE_MODEL=JEV27
```

可选值（也接受模型 id 或别名）：

| 值 | 后端 |
|---|---|
| `JEV27` / `autotrust/JEV-27B` / `jev-27b` | JEV-27B |
| `KNOWLINE_26B` / `PelaAI/KnowLine-26B-A4B-Gen2.5` / `knowline-26b` | KnowLine-26B |
| `OPENJEV_11` / `openjev/OpenJev-1.1` / `openjev` | OpenJev-1.1 |
| `GLIDE_27B` / `fastino/GLiDE-27B` / `glide` | GLiDE-27B |
| `TYPESAFE` / `jev-latest` / `jev` | 远程 TypeSafe API |

启动后网关只注册、只加载这一个模型；`/v1/systemone`、`/v1/decide` 和旧
`/v1/decision` 都不再按请求里的 `model` / `backend` 切换。要换模型只能修改
`.env` 并重启服务。Compose 里的模型容器也会按 `ACTIVE_MODEL` 决定是否加载，
未选中的容器会以退出码 0 跳过。

## 目录

```text
JEV-router-service/
├── app/
│   ├── main.py           # FastAPI 入口：/v1/systemone、/v1/models、/v1/decide
│   ├── config.py         # 环境变量 -> Settings / ModelEndpoint
│   ├── registry.py       # 模型注册表、别名解析、并发加载
│   ├── engine.py         # decide / systemone 双协议客户端
│   ├── validation.py     # System One questions 校验
│   ├── service.py        # 旧 policy 接口的问题组装
│   ├── policy.py         # policy.yaml 加载
│   ├── security_rules.py # 本地安全规则
│   └── schemas.py        # 请求/响应模型
├── config/policy.yaml    # 旧 /v1/decision 的路由与安全信号
├── docker/
│   ├── Dockerfile.knowline
│   ├── Dockerfile.openjev-helper
│   ├── openjev-helper-requirements.txt
│   ├── Dockerfile.glide
│   └── glide-requirements.txt
├── scripts/
│   ├── download_models.sh # 下载四个模型
│   ├── smoke_systemone.sh # 网关端到端冒烟
│   └── smoke_models.sh    # 直连三个 System One 模型
├── tests/test_service.py  # 58 个单测，不加载模型
├── docker-compose.yml     # 1 个网关 + 4 个模型服务定义（只启动选中的一个）
└── .env.example
```

## 快速开始

### 1. 下载模型

```bash
bash scripts/download_models.sh            # 全部（约 210 GB）
bash scripts/download_models.sh knowline   # 只下 KnowLine-26B
bash scripts/download_models.sh openjev    # 只下 OpenJev-1.1
bash scripts/download_models.sh glide      # 只下 GLiDE
```

也可以手动下载到 `.env` 里的 `*_MODEL_DIR`：

```bash
hf download autotrust/JEV-27B --local-dir models/JEV-27B
hf download PelaAI/KnowLine-26B-A4B-Gen2.5 --local-dir models/KnowLine-26B-A4B-Gen2.5
hf download openjev/OpenJev-1.1 --local-dir models/OpenJev-1.1
hf download fastino/GLiDE-27B --local-dir models/GLiDE-27B
```

OpenJev 必须保留整个 `helper/` 目录（`compat.py`、`shim.py`）、`config.json`
和权重；只删 `README.md`、`assets/` 不影响启动。`models/` 已在 `.gitignore` /
`.dockerignore` 中。

### 2. 配置

```bash
cp .env.example .env
```

至少修改：

```dotenv
SERVICE_API_KEY=replace-with-a-long-random-value
PORT=8200
DEFAULT_JEV_MODEL=autotrust/JEV-27B

ACTIVE_MODEL=JEV27

# 每张卡一个模型；按机器实际情况改
JEV27_GPU=0
KNOWLINE_26B_GPU=1
OPENJEV_11_GPU=2
GLIDE_27B_GPU=3
```

启动后只加载 `ACTIVE_MODEL` 选中的模型；要换模型修改该值并重启。
OpenJev 的 API 端口是 `OPENJEV_11_PORT=8081`，其内部 vLLM 端口是
`OPENJEV_11_VLLM_PORT=18000`，只绑定回环用于调试。

### 3. 启动

```bash
python scripts/up.py
docker compose logs -f jev27-router
```

`scripts/up.py` 只启动 `ACTIVE_MODEL` 对应的模型服务和网关，不会去拉取/构建
未选中的模型镜像。直接执行 `docker compose up -d --build` 会解析全部服务，
即使某个模型容器启动后会立即退出，Compose 仍可能先拉取它的镜像。

首次启动需要加载几十 GB 权重（SGLang/vLLM 还要编译 CUDA Graph），
`/health/ready` 变 200 之前属于正常加载。默认 `REQUIRE_ALL_MODELS=true`：
只要有一个启用的模型加载失败，网关就退出，避免“部分可用”被误判为就绪。
调试时可以设 `REQUIRE_ALL_MODELS=false`，让先加载好的模型先服务。

只启动网关（模型在别处或只走远程 Jev）：

```bash
docker compose up -d --build jev27-router
```

此时 `ACTIVE_MODEL` 必须指向一个真实存在的地址：本机只跑网关时通常设
`ACTIVE_MODEL=TYPESAFE` 并配置 `JEV_API_KEY`；或者把 `*_BASE_URL` 指向
外部已经启动的模型服务。

### 4. 本机直接运行网关

```powershell
pip install -r requirements.txt
$env:POLICY_PATH="./config/policy.yaml"
$env:JEV27_BASE_URL="http://127.0.0.1:8000"
$env:KNOWLINE_26B_BASE_URL="http://127.0.0.1:8080"
$env:OPENJEV_11_BASE_URL="http://127.0.0.1:8081"
$env:GLIDE_27B_BASE_URL="http://127.0.0.1:8082"
python -m uvicorn app.main:app --host 0.0.0.0 --port 8200 --workers 1
```

## 离线/内网部署

模型权重不在镜像里，镜像和 `models/` 要分别传输。以下命令在**有外网的构建机**执行。
服务器本身仍需预装 Docker、NVIDIA 驱动和 `nvidia-container-toolkit`；这些不在
应用镜像里。

### 1. 构建/拉取镜像

按 `ACTIVE_MODEL` 只准备需要的那一组；JEV27 为例：

```bash
docker compose build jev27-router
docker compose pull jev27-vllm

# 可选：确认镜像名和 tag
docker compose config --images
```

不同模型需要的镜像：

| ACTIVE_MODEL | 需要传输的镜像 |
|---|---|
| `JEV27` | `vllm/vllm-openai:v0.31.0`、`jev-systemone-gateway:1.0.0` |
| `KNOWLINE_26B` | `jev-knowline:1.0.0`、`jev-systemone-gateway:1.0.0` |
| `OPENJEV_11` | `vllm/vllm-openai:v0.29.0`、`jev-openjev-helper:1.0.0`、`jev-systemone-gateway:1.0.0` |
| `GLIDE_27B` | `jev-glide:1.0.0`、`jev-systemone-gateway:1.0.0` |
| `TYPESAFE` | `jev-systemone-gateway:1.0.0` |

### 2. 导出镜像

```bash
docker save -o jev27-images.tar \
  vllm/vllm-openai:v0.31.0 \
  jev-systemone-gateway:1.0.0
```

OpenJev 示例：

```bash
docker save -o openjev-images.tar \
  vllm/vllm-openai:v0.29.0 \
  jev-openjev-helper:1.0.0 \
  jev-systemone-gateway:1.0.0
```

`docker save` 生成的 tar 可能很大，建议按模型拆分并用 `zstd`/`gzip` 压缩后通过
`scp`、内网文件服务器或移动硬盘传到服务器。

### 3. 传输模型目录

把 `.env` 中对应模型的 `*_MODEL_DIR` 整个目录传到服务器，例如：

```text
/data/models/JEV-27B
/data/models/KnowLine-26B-A4B-Gen2.5
/data/models/OpenJev-1.1
/data/models/GLiDE-27B
```

服务器上的 `.env` 必须改成绝对路径，例如：

```dotenv
JEV27_MODEL_DIR=/data/models/JEV-27B
ACTIVE_MODEL=JEV27
```

### 4. 服务器导入并启动

```bash
docker load -i jev27-images.tar
docker images | grep -E 'vllm-openai|jev-systemone'

python scripts/up.py --offline
```

`--offline` 等价于只启动当前模型服务，并强制：

```text
--no-build --pull never
```

不会访问外网，也不会尝试重新构建。没有 Python 时可直接执行：

```bash
docker compose up -d --no-build --pull never jev27-vllm jev27-router
```

如果服务器上镜像 tag 与 Compose 不一致，`--pull never` 会直接报错；此时只需把
`docker load` 后的 tag 重新 `docker tag` 成 Compose 期望的名称。

## 接口

### `POST /v1/systemone`

与 TypeSafe Jev 相同的请求形状：

```json
{
  "model": "autotrust/JEV-27B",
  "state": "Order #4821 was delivered to the wrong address and the customer wants it re-sent today.",
  "questions": {
    "action": {
      "type": "choice",
      "instructions": "What should support do next?",
      "criteria": {
        "resend": "Re-ship the order",
        "refund": "Refund the order",
        "investigate": "Open a carrier investigation"
      }
    },
    "urgent": {
      "type": "noul",
      "instructions": "Is the request time-sensitive?"
    },
    "priority": {
      "type": "score",
      "instructions": "How urgent is this?",
      "criteria": ["None", "Low", "Medium", "High", "Urgent", "Critical"]
    }
  }
}
```

响应：

```json
{
  "model": "autotrust/JEV-27B",
  "answers": {
    "action": {
      "type": "choice",
      "choice": "investigate",
      "confidence": 0.80,
      "probabilities": {"resend": 0.19, "refund": 0.01, "investigate": 0.80}
    },
    "urgent": {"type": "noul", "noul": 0.99},
    "priority": {
      "type": "score",
      "score": 4.2,
      "confidence": 0.70,
      "legend": {"0": "None", "1": "Low", "2": "Medium", "3": "High", "4": "Urgent", "5": "Critical"},
      "probabilities": {"0": 0.01, "1": 0.02, "2": 0.05, "3": 0.12, "4": 0.60, "5": 0.20}
    }
  },
  "usage": {"input_tokens": 172, "output_tokens": 0}
}
```

约定：

- 请求里的 `model` 字段只用于兼容 JEV 客户端，网关会忽略它，始终使用
  `ACTIVE_MODEL` 选中的模型。
- `state` 可以是字符串、对象或数组；不能是 `null`。序列化后受
  `MAX_STATE_CHARS` 限制。
- `questions` 最多 64 个；`choice` 1–255 个选项；`score` 1–10 档。
- `choice` 返回选项名、`confidence` 和完整概率表；`noul` 只返回
  `{"type":"noul","noul":P(true)}`；`score` 返回 0-based 期望值、
  `legend` 和逐档概率。
- JEV-27B 的 score 固定为 6 档；请求其它档位会返回 400。OpenJev/KnowLine/
  GLiDE 支持请求里给出的档位。
- `usage` 由上游返回；`/v1/decide` 协议没有 token 计数时，网关按字符数
  给出保守估计。
- 响应头带 `x-typesafe-request-id`。
- 当前版本透传文本 `state`；TypeSafe 的 `assets` 图像占位符尚未透传。
  OpenJev 与 GLiDE 的视觉能力可在后续版本按 `assets` 接入。

### `GET /v1/models`

只返回当前启动时选中的那一个模型（同时给出 TypeSafe 与 OpenAI 形状）：

```json
{
  "models": [
    {
      "name": "openjev/OpenJev-1.1",
      "description": "OpenJev 1.1 27B open-weights System One decision model.",
      "release_date": "2026-11-23"
    }
  ],
  "object": "list",
  "data": [{"id": "openjev/OpenJev-1.1", "object": "model", "ready": true, "protocol": "systemone"}]
}
```

### `POST /v1/decide`

兼容 JEV-27B 的裸决策协议，同时也能打到 OpenJev/KnowLine/GLiDE（网关会转换成
System One 请求）。`model` 字段同样被忽略，始终使用当前活动模型：

```json
{
  "model": "openjev/OpenJev-1.1",
  "kind": "choice",
  "state": "SKU AX-330 stock at 8% of safety level.",
  "question": "Supplier response?",
  "options": ["issue_warning", "renegotiate", "dual_source", "maintain"]
}
```

### 健康检查

| 路径 | 说明 |
|---|---|
| `GET /health` | `200 {"status":"ok"}` / `503 {"status":"unavailable"}` |
| `GET /health/live` | 进程存活 |
| `GET /health/ready` | 详细就绪状态、已加载 checkpoint、每个模型的状态 |

OpenJev helper 自身健康检查是 `GET /v1/version`，vLLM 是 `GET /health`；
网关内部会等 `/v1/version`。KnowLine/GLiDE 使用 `GET /health`。

### 旧接口

| 路径 | 说明 |
|---|---|
| `POST /v1/route` | 按 `config/policy.yaml` 问一个路由 choice 问题 |
| `POST /v1/safety/check` | 按 policy 问 7 个安全 noul 问题 |
| `POST /v1/decision` | 一次问路由 + 全部安全信号 |
| `GET /v1/policy` | 返回当前 policy 版本、路由与安全信号 |

这些接口为兼容旧调用方保留；`backend` 字段已废弃并被忽略，始终使用
`ACTIVE_MODEL`。新接入不需要它们。

## 启动选择与别名

`ACTIVE_MODEL` 可以写后端 key、完整模型 id 或别名；启动后不再接受请求级切换：

| 规范名 | 别名 |
|---|---|
| `autotrust/JEV-27B` | `jev-27b`, `jev-local` |
| `PelaAI/KnowLine-26B-A4B-Gen2.5` | `knowline-26b`, `knowline-26b-a4b` |
| `openjev/OpenJev-1.1` | `openjev`, `openjev-1.1`, `openjev-27b`, `open-jev` |
| `fastino/GLiDE-27B` | `glide`, `glide-27b`, `fastino/glide` |
| `jev-latest`（远程） | `jev`, `typesafe` |

远程 `jev-latest` 只有配置了 `JEV_API_KEY` 才能作为 `ACTIVE_MODEL`。
`DEFAULT_JEV_MODEL` 仅在未设置 `ACTIVE_MODEL` 时作为回退值。

## 配置项

| 变量 | 默认 | 说明 |
|---|---|---|
| `SERVICE_API_KEY` | 空 | 非空时 `/v1/*` 需要 `Authorization: Bearer` 或 `X-API-Key` |
| `PORT` | `8100` | 网关端口 |
| `MAX_STATE_CHARS` | `4000` | `state` 序列化后的字符上限，超出 413 |
| `ACTIVE_MODEL` | `JEV27` | 启动时唯一加载的后端；改它必须重启 |
| `DEFAULT_JEV_MODEL` | `autotrust/JEV-27B` | 未设置 `ACTIVE_MODEL` 时的回退值 |
| `REQUIRE_ALL_MODELS` | `true` | 单活模式下即要求当前模型就绪 |
| `ENABLE_LOCAL_MODEL` | `true` | JEV-27B 的总开关 |
| `JEV27_BASE_URL` | `http://127.0.0.1:8000` | vLLM 地址 |
| `JEV27_MODEL` | `autotrust/JEV-27B` | `--served-model-name` |
| `JEV27_GPU` | `0` | `CUDA_VISIBLE_DEVICES` |
| `JEV27_MAX_MODEL_LEN` | `32768` | vLLM 上下文 |
| `JEV27_GPU_MEMORY_UTILIZATION` | `0.90` | vLLM 显存比例；共享卡用 0.65 |
| `JEV27_TENSOR_PARALLEL_SIZE` | `1` | 2×48 GB 时设 2 |
| `JEV27_MAX_WORKERS` | `8` | 单次 System One 扇出的 `/v1/decide` 并发 |
| `KNOWLINE_26B_*` | 见 `.env.example` | 模型 id、目录、端口、GPU、TP、`MEM_FRACTION`、服务并发 |
| `OPENJEV_11_MODEL` | `openjev/OpenJev-1.1` | 网关对外模型 id |
| `OPENJEV_11_MODEL_DIR` | `./models/OpenJev-1.1` | 宿主机模型目录 |
| `OPENJEV_11_BASE_URL` | `http://127.0.0.1:8081` | helper 地址 |
| `OPENJEV_11_PORT` | `8081` | helper 的宿主端口 |
| `OPENJEV_11_VLLM_PORT` | `18000` | 内部 vLLM 的宿主调试端口 |
| `OPENJEV_11_GPU` | `2` | vLLM 使用的 GPU |
| `OPENJEV_11_MAX_MODEL_LEN` | `16384` | vLLM 上下文，可到 65536（需更多显存） |
| `OPENJEV_11_GPU_MEMORY_UTILIZATION` | `0.90` | vLLM 显存比例 |
| `OPENJEV_11_TENSOR_PARALLEL_SIZE` | `1` | 官方单卡；TP>1 未验证 |
| `OPENJEV_11_QUANTIZATION` | `fp8` | BF16 权重按 FP8 在线加载 |
| `OPENJEV_11_READOUT_T` 等 | 见 `.env.example` | helper 校准与 read-twice 参数 |
| `GLIDE_27B_*` | 见 `.env.example` | 模型 id、目录、端口、GPU、超时 |
| `GLIDE_MAX_LEN` | `40000` | GLiDE 每问题最大 token |
| `GLIDE_TOKEN_BUDGET` | `16384` | GLiDE 单次前向 padded token 上限 |
| `GLIDE_MAX_BATCH` | `16` | GLiDE 微批大小；可复现性优先设 1 |
| `JEV_API_URL` | 官方 endpoint | 远程 TypeSafe |
| `JEV_API_KEY` | 空 | 远程 Jev 的 Bearer key |
| `JEV_MODEL` | `jev-latest` | 远程模型别名 |

> `*_ENABLED` 仍可作为强制关闭开关；正常使用只需要 `ACTIVE_MODEL`，不需要为每个模型设置开关。

每个模型还支持 `*_ALIASES`、`*_TIMEOUT_SECONDS`、
`*_STARTUP_TIMEOUT_SECONDS`、`*_HEALTH_PATH`、`*_DESCRIPTION`、
`*_RELEASE_DATE`，便于接入新模型。OpenJev 的 `*_HEALTH_PATH` 默认
`/v1/version`。

## 硬件规划

| 场景 | 可行配置 |
|---|---|
| 单活模式 | 同一时间只加载 `ACTIVE_MODEL` 一个模型，按所选模型准备 GPU |
| 2×48 GB | JEV-27B 可用 TP=2；KnowLine-26B 可用 TP=2（未官方验证）；OpenJev/GLiDE 需 80 GB+ |
| 1×80 GB | 任选 JEV-27B、KnowLine-26B、OpenJev 或 GLiDE 之一 |
| OpenJev | 官方实测 1×80 GB，`--quantization fp8`，默认 16k 上下文 |
| GLiDE | **必须单卡 ≥ 80 GB**；代码没有 TP，2×48 GB 放不下 |

GPU 通过对应模型的 `*_GPU` 指定；未选中的模型容器会跳过加载，不会占用显存。
端口只绑定 `127.0.0.1`，外部只暴露网关端口。`.env.example` 默认给四个模型
分配 0/1/2/3，实际运行时只有 `ACTIVE_MODEL` 对应的那个会被使用。

## 测试

单测不加载模型、不需要 GPU：

```bash
python -m unittest discover -s tests -t . -v
```

当前覆盖：System One 请求/响应、三种 question、模型别名、Bearer/X-API-Key、
`/v1/models` 双形状、`/v1/decide` 转换、双协议引擎、score
`expected_level` 归一化、并发加载、旧 policy 接口。

端到端：

```bash
bash scripts/smoke_models.sh     # 直连三个 System One 模型
bash scripts/smoke_systemone.sh  # 经网关 /v1/models + /v1/systemone
bash scripts/smoke_test.sh       # 旧 /v1/decision 接口
```

## 常见问题

| 现象 | 处理 |
|---|---|
| 网关启动后一直 503 | 看 `docker compose logs -f <模型服务>`；SGLang/vLLM 首次加载可能 10–40 分钟 |
| `missing /models/.../config.json` | `*_MODEL_DIR` 没指向完整模型目录，或模型没下完 |
| KnowLine 报 `gemma4` 不支持 | 用镜像里的固定版本：SGLang 0.5.21 + transformers 5.12.1 |
| OpenJev vLLM 报版本/内核错误 | 用官方 `vllm/vllm-openai:v0.29.0`，保留 `--gdn-prefill-backend triton` 和 `--max-logprobs 64` |
| OpenJev helper 一直等不到 vLLM | 看 `openjev11-vllm` 的 `/health`；helper 只会在 vLLM 健康后启动 |
| GLiDE 启动报缺 `lm_head` | 不要用 vLLM 加载 GLiDE；用 `python -m glide.server` |
| `score` 返回 400 | JEV-27B 只支持 6 档；换 OpenJev/KnowLine/GLiDE 或改成 6 档 |
| 2×48 GB OOM | 降低 `JEV27_GPU_MEMORY_UTILIZATION`、改用 TP=2，或换 80/96 GB 卡 |
| `Free memory ... less than desired` | 该卡被别的进程占用；调低利用率或换卡 |
| 请求 401 | `SERVICE_API_KEY` 已设置；用 `Authorization: Bearer` 或 `X-API-Key` |
| 启动报 `ACTIVE_MODEL ... does not match` | `ACTIVE_MODEL` 必须是某个后端 key、完整模型 id 或别名；远程需 `JEV_API_KEY` |
| 请求 422 | questions 不是对象、type 不是 choice/noul/score、choice 没有 criteria 等 |
| 中文请求解析失败（Windows Git Bash） | 不要把中文直接放进 `curl -d`，用 `--data-binary @body.json` |

## 上游资料

- TypeSafe Jev API：<https://docs.typesafe.ai/api/system-one>
- TypeSafe 错误码：<https://docs.typesafe.ai/api/errors>
- autotrust/JEV-27B：<https://huggingface.co/autotrust/JEV-27B>
- KnowLine-26B-A4B-Gen2.5：<https://huggingface.co/PelaAI/KnowLine-26B-A4B-Gen2.5>
- OpenJev-1.1：<https://huggingface.co/openjev/OpenJev-1.1>
- OpenJev serving guide：<https://huggingface.co/openjev/OpenJev-1.1/blob/main/helper/SERVE.md>
- Fastino GLiDE-27B：<https://huggingface.co/fastino/GLiDE-27B>
- GLiDE 家族说明：<https://fastino.ai/blog/glide-decision-model-family>
