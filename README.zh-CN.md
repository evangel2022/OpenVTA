<div align="center">

![OpenVTA — 面向有限显存 GPU 的视频生成异构加速运行时](assets/hero.png)

# OpenVTA

### 面向有限显存 GPU 的视频生成异构加速运行时

**让大型视频生成模型在有限显存的消费级 GPU 上更容易运行。**

[English](README.md) · [中文](README.zh-CN.md)

`CogVideoX-2B` · `RTX 5050 8 GB` · `720×480` · `49 帧` · `8 FPS` · `10 / 10 次`

**作者与维护者：[Lei Meng](mailto:evangel2022@163.com)** · 邮箱：**[evangel2022@163.com](mailto:evangel2022@163.com)**

仓库：**https://github.com/evangel2022/OpenVTA** · 许可证：**Apache-2.0**（[LICENSE](LICENSE)）

</div>

> **状态：Apache-2.0 开源发布 · P4 工程裁决 `PASS_WITH_RESERVATIONS`**  
> OpenVTA 自有代码采用 **Apache License, Version 2.0** 授权——见 [LICENSE](LICENSE)、[NOTICE](NOTICE) 与 [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md)。第三方组件、模型权重与模型输出仍受各自条款约束。本仓库不包含模型权重、`.venv`、wheel 或缓存。

---

## 为什么需要 OpenVTA

在 8 GB 消费级 GPU 上运行 CogVideoX-2B 这类视频扩散模型，并不只是“把权重放进去”这么简单。Transformer 权重、中间激活与 VAE 解码器争抢同一份显存；权重在 CPU 与 GPU 之间搬运时，传输延迟会让 GPU 空等；外部桌面活动还可能把一张接近满显存的显卡推入 WDDM 停顿；一旦发生 CUDA OOM，常规流程往往直接终止。

OpenVTA 把这些当作**系统问题**来处理——调度、权重驻留、传输编排、显存预算与故障恢复，并在 RTX 5050 8 GB 上用真实的 CogVideoX-2B 生成与故障注入进行验证。

OpenVTA **不是**一个新的扩散模型实现。模型数学由 PyTorch/diffusers 提供；OpenVTA 负责其外围的执行机制。

### 解决的四个痛点

| 痛点 | 小显存 GPU 上的问题 | OpenVTA 的做法 |
|---|---|---|
| **显存有限** | 完整 transformer + VAE + 激活可能超过 8 GB；官方 diffusers 的 offload 方案未在 8 GB RTX 5050 上验证 | Transformer 权重保留在 **pinned CPU master**，GPU 只保留小规模 **slot ring**（2 × 534.8 MiB），非 block 模块常驻 GPU；VAE 使用校准后的 160×240 tiling |
| **CPU↔GPU 传输开销** | 朴素地逐块换入换出会让 GPU 等待下一组权重 | **OpenVTA 原生异步预取引擎**：独立 copy stream、CUDA events、有界队列/worker、跨步预取、per-block hooks 交换 `param.data`；用 CUDA event 度量 GPU 停顿 |
| **显存压力失控** | 预留显存、预取窗口与外部 GPU 占用相互作用；接近满载时可能停顿数十秒 | **闭环动态显存预算**：system / torch allocated / torch reserved / OpenVTA weights+slots / external proxy 分域计量；推荐窗口真正驱动 Worker（2 / 1 / 0）、准入与清理 |
| **CUDA OOM 致命** | 一次 OOM 任务就结束；盲目重试可能反复失败 | **恢复状态机**：清理 → 真实 CUDA 健康探针 → fallback window=1 → 从 CPU 快照单次重试；持续失败 → **FAILED_SAFE**。VAE decode OOM 有单独的 160×120 tile 重试路径 |

### 哪些是真实结果，哪些不是宣传口径

- **真实**：10 个基准视频均为 RTX 5050 上真实的 CogVideoX-2B 输出；首页主图与 Demo GIF 来自这些输出；下列数字均来自实测 `metrics.json` / `monitor.csv`，并经独立复核。
- **真实注入**：denoise OOM、VAE decode OOM 与 pinned memory 失败均由受控的进程内故障注入触发；CUDA OOM 是真实的 `torch.cuda.OutOfMemoryError`。Pin 失败是受控注入的 `RuntimeError`，**不是真实的操作系统 pinned 耗尽**。
- **没有**“零 OOM”“无限显存”“10 倍加速”“适用于所有 GPU”等未经证实的宣传。详见[状态与限制](#状态与限制)。

---

## OpenVTA 如何工作

![OpenVTA 架构：P0 Rust 控制面、P4 Python/PyTorch 编排、pinned master → slot ring → copy stream → CUDA events → GPU 执行](assets/architecture.png)

*示意图依据经审计的 P4 源码与配置绘制，不是运行截图；模块名与数值均来自 `p4/openvta_p4/`、`p4/experiments/run_p4.py`、`crates/`、`native/`。*

**各层真实关系：**

- **Rust 控制面（P0）** — `crates/openvta-{core,hardware,memory,scheduler}`：runtime/model/benchmark 契约、硬件探测、显存账本与调度原语。它是**独立的 P0 契约/探测层；当前 P4 的 CUDA 推理由下方 Python 运行时驱动，不是 Rust。**
- **C++ Native ABI（P0）** — `native/` 提供一个小型 C++20 硬件/契约探针；本仓库中它**不依赖 CUDA 执行**，用于控制面契约与回归测试。
- **Python/PyTorch 编排（P4）** — `p4/openvta_p4/runtime.py`（`P4Runtime`）驱动真实模型：P2 的 `HeterogeneousScheduler` 任务调度、显存账本、prompt 预取、原生权重预取引擎、恢复、VAE 解码、导出与监控。
- **OpenVTA 原生的权重级预取（此路径不使用 diffusers group-offload hooks）** — `native_prefetch.py`：
  - 30 个 transformer block → 6 组 × 5 blocks；每 block 112,163,072 B。
  - Pinned CPU master **3,209.01 MiB**（24 tensors/block，page-locked）。
  - GPU slot ring：每个 5-block slot **534.84 MiB**；`window=2` → **1,069.67 MiB**；slot 复用，不按步分配。
  - 独立 **CUDA copy stream**；`copy_()` H2D；**CUDA events** 同步 copy-ready 与 slot-free；有界**预取队列**与 worker 线程。
  - 自有 `register_forward_pre_hook` / `register_forward_hook` 在 CPU master 与 GPU slot 间交换 `param.data`；模型 forward 代码不变。
  - 非 block 模块与 `patch_embed.pos_embedding`（float64 buffer）共 **282.02 MiB** 常驻 GPU。
  - 权重无 D2H；唯一无关 D2H 是每步 latent 快照（约 8.4 MiB），用于 OOM 回滚。
- **闭环显存预算** — `memory_budget.py` + `dynamic_memory.py`：软限根据基线校准（默认 total 8151 MiB、hard 7700 MiB、pinned cap 4096 MiB）；NORMAL→window 2；ELEVATED/PRESSURE→window 1 + 有界队列（≤3）；CRITICAL/独立硬保护→window 0：停止准入、清理、fallback window 1、恢复检查；预留 slot 可在分配前拒绝运行；若升级窗口的额外 slot 会越过硬保护，则拒绝升级。
- **恢复** — `recovery.py`：`NORMAL → MEMORY_PRESSURE → PREFETCH_STOPPED → RESOURCE_CLEANUP → FALLBACK_MODE → RECOVERY_CHECK → NORMAL | FAILED_SAFE`；必须通过真实的小型 CUDA 探针才允许恢复；不盲目重试。
- **环境分类** — `environment.py`：按运行由步时分布、系统 GPU used/free、external proxy 与压力/窗口事件划分 `clean` / `contended` / `unknown`；不识别、不终止其他进程。

### 一次运行的完整流程

1. 在 CPU 加载组件（生成阶段**不加载 T5**，prompt embedding 单独缓存/编码），非 block 模块移到 GPU，pin transformer master（约 1.2–2 s），校准预算。
2. 将 prompt staging（3.7 MB）pin 并预取到 GPU；分配 slot ring；安装 12 个 block hooks；准备 latent 与 50 个 timesteps。
3. 每一步：pre-hook 等待该组 copy event 并交换权重 → 30 个 block 前向 → post-hook 恢复 CPU 指针并发出 slot-free → 预取/回绕下一组 → CFG/调度器步 → 预算/stall 评估。预取受队列上限约束；被拒绝的请求由阻塞式 on-demand copy 兜底，绝不读取陈旧权重。
4. 遇到 OOM/压力：取消预取 → 恢复 CPU 指针 → 释放 slots → `empty_cache` → 真实 CUDA 健康探针 → fallback window 1 →（denoise）从 CPU latent 快照单次重试，或（decode）用 160×120 tile 单次重试 → 恢复检查 → NORMAL 或 FAILED_SAFE。
5. Denoise 结束后释放 slots，解码 VAE（160×240 tiles，overlap 0.15/0.20，恰好 720×480），导出 H.264 MP4，用 ffmpeg 解码探针验证，并写出 frames/contact sheet/metrics/monitor。

---

## 基准结果

测试环境：经审计的 **RTX 5050 8 GB**，CogVideoX-2B FP16，**720×480、49 帧、50 步、guidance 6、seed 42**，prompt 简称为“竹林里弹吉他的熊猫”（完整 prompt 见 `p1/configs/panda-prompt.txt`），H.264 yuv420p，8 FPS，VAE tiling 160×240。T5 prompt 准备与一次性运行时初始化不计入 warm 生成时间。

| 指标 | P4 结果 |
|---|---:|
| 连续完整生成成功率 | **10 / 10 成功** |
| 视频分辨率 | **720×480** |
| 视频帧数 | **49** |
| 视频时长 | **6.13 秒** |
| 视频帧率 | **8 FPS** |
| Clean Run 平均总耗时 | **531.201 秒** |
| Clean Run 最佳总耗时 | **527.166 秒** |
| 十次运行平均总耗时 | **539.650 秒** |
| 十次运行 Median | **531.474 秒** |

补充实测：

- 十次运行：**9 次 clean + 1 次 contended**（`run-01`，615.696 s，按我们的环境分类器）。Clean 范围 **527.166–541.257 s**。十次 **P95（nearest-rank）= 615.696 s**，P95（linear）= 582.198 s，std = 27.016 s。
- **P95/P50 目标**：total-time nearest-rank 比值 = **1.158**，**未达**原定 ≤1.15（n=10 时唯一 contended run 恰好成为 nearest-rank P95）。Linear P95/P50 = 1.095，clean-only = 1.019。逐步看：全部 500 步 P50 9.788 s / P95 11.967 s（1.223）；clean 450 步 P50 9.784 s / P95 10.101 s（1.032）。
- **十份视频逐字节相同**：各 901,189 B，SHA-256 `00b5d5960cea4e0df419dca8b25d831649cf434d5f44175d85b6bdde280c0736`。它们是同一个确定性输出样本，不是 10 个独立质量样本。
- Clean 运行 CUDA-event 剖析：transformer forward 占步时 **约 99.9%**（例如 clean 4-step：forward 9.958 s / step 9.972 s）。预取消除的是 GPU 可见等待，不是计算量。
- **仅验证了 NVIDIA RTX 5050 8 GB**。数字是实测值，不构成对其他硬件、prompt、模型或系统负载的保证。

### 与 P2 C 的比较（请务必读口径）

P2 C 使用 diffusers group-offload（不同实现）、**默认 240×360 VAE tiling**，且测量于**较早的 session**；P4 使用 OpenVTA 原生预取路径与 **160×240 VAE tiling**，测量于较晚 session。**这不是严格同 session A/B，也不是受控实验。**

| 项目 | P2 C 公开值 | P4 clean 运行 |
|---|---:|---:|
| 平均总耗时 | **549.875 秒** | **531.201 秒**（n=9） |
| 最佳总耗时 | 549.875 秒 | **527.166 秒** |
| 平均步时 | 10.240 秒 | 9.833 秒 |
| VAE decode | 32.511 秒 | 平均 29.225 秒 |
| VAE tiling | 默认 240×360 | 校准 160×240 |
| Session / 环境 | 较早 session；clean | 较晚 session；9 clean + 1 contended |

- P4 clean 平均比 P2 C 公开值 549.875 s 低约 **3.40%**（最佳 clean 低约 4.13%）。这**不是**严格同 session 对照：tiling、session 与外部 GPU 竞争均不同；不能据此宣称 OpenVTA 在所有机器/负载上更快。
- **原定 500 秒目标未达成**：最佳 clean 527.166 s，clean 平均 531.201 s，十次平均 539.650 s。没有通过降低精度、减少步数/帧数或分辨率来追求该目标。
- **十连跑构建说明**：10×50 步基准由 23:28:45 的 runtime 字节码快照产生（内部保留）；最终源码只在恢复后处理（`fallback_recovered`）、恢复窗口记账与环境/模型路径默认值上有差异。最终源码的短跑独立复现了 2 步（`2cb2c10e…`）、3 步（`c50ab9e6…`）、4 步（`faa6365a…`）输出 hash；**未在最终源码上重跑 10×50 步**。本仓库不宣称最终源码的十连跑结果。
- 部分运行受到外部 GPU 竞争（桌面活动；通过 proxy 分类，不归因到具体进程）影响而进入慢步档；我们如实披露。曾尝试同 session P2 C 完整对照，但 P2 C 在外部压力下进入 WDDM 低功耗 thrash 而中止，因此不用于数值。

![显存对比：P2 C 与 P4 的 GPU 峰值/最小空闲显存、PyTorch reserved 显存（含口径说明）](assets/memory-comparison.png)

*实测显存可视化（非受控实验）。系统 monitor 含桌面/外部 GPU 占用；PyTorch reserved 为进程内口径。P4 clean：峰值 4836.4 MiB（范围 4633–5078），最小空闲 3074.6 MiB（2833–3278），torch reserved denoise 3762 MiB / decode 3406.7 MiB（3290–3440）。P4 contended run-01：峰值 6680 / 最小空闲 1231 MiB。P2 C：峰值 7825 / 最小空闲 86 / denoise 6284 / decode 6490 MiB。*

---

## 可靠性与恢复

| 场景 | 证据（真实 / 注入 / 单元测试） | 结果 |
|---|---|---|
| **Denoise CUDA OOM** | **真实** `torch.cuda.OutOfMemoryError`：进程内 allocator 限制（fraction 0.5 + 申请 4096 MiB）在第 2 步注入 | 清理 → 健康探针 → fallback window 1 → 从 CPU latent 快照**单次重试** → 成功；输出 hash 与无故障 3 步运行相同（`c50ab9e6…`） |
| **持续 denoise OOM** | **真实**两次尝试均 OOM | **FAILED_SAFE**；无 MP4，无第三次重试 |
| **VAE Decode OOM** | **真实** `torch.cuda.OutOfMemoryError`：decode 前注入（fraction 0.40 + 保留 1024 MiB pad） | decode-only 清理 → **用 160×120 tile 单次重试**（恰好 720×480）→ 成功、49 帧；与正常 2 步输出相比 PSNR 38.540 dB / MAE 1.2525 px（tile 不同带来的预期小差异） |
| **持续 VAE decode OOM** | **真实**两次尝试均 OOM（第 2 次：fraction 0.32 + 1536 MiB pad） | **FAILED_SAFE**；2 条真实 OOM 事件，无 MP4 |
| **Pinned Memory 失败** | **受控注入**：第一次 `pin_memory()` 抛 `RuntimeError`（不是真实 OS 耗尽） | pageable CPU master（3209.01 MiB）+ **window 1** + `non_blocking=False` 同步拷贝；全程仅 1 次 pin 尝试；pinned ledger=0；输出 hash 与 normal 2 步相同（`2cb2c10e…`） |
| **GPU 压力 / stall 信号** | 步间受控注入 | 完整状态机 → 清理 → fallback 步 → 恢复检查 → NORMAL；输出与 normal 相同 |
| **压力下的动态窗口** | **真实**闭环运行（压力诊断；10 连跑 `run-01` 自然事件） | 诊断 run 出现 2→1→2→1（7 次 window changes）；10 连跑 `run-01`：step 36 `pressure` → 2→1，step 37 grow 1→2，steps 38–50 均值 10.047 s；输出 hash 不变 |
| **硬预算越界 → window 0** | 调低 hard limit 的真实诊断 run | 2 次 hard breach → window 0 → 清理 → fallback window 1 → 恢复 → NORMAL；输出 hash 不变。首次诊断中恢复后存在 stale post-step 决策（随后已修但未再获干净复跑，已披露）。另有两次真实 run 在 slot 预留前被 `BudgetExceeded` 拒绝（无泄漏） |
| **超预算请求** | 外部基线升高导致预留投影超限的真实 run | 在分配前 `BudgetExceeded`；安全失败、无 slot 泄漏；状态为 `failed`（不是 `failed_safe`） |
| **十次连续生成** | 真实最终构建基准运行 | 10/10 成功，视频逐字节相同 `00b5d596…`；9 clean + 1 contended；基准运行内无重试/恢复 |
| **单元 / 集成测试** | P4 20 项（含真实 CUDA toy engine、真实 CUDA OOM、闭环决策、pin fallback、window0 admission/on-demand、reconfigure） | 全部通过；P3 14/14、P2 17/17、P0 pytest 510/510、Rust 155/155、C++ CTest 1/1 |

**本表中的测试套件说明**：P2（17/17）与 P3（14/14）来自内部 P4 回归，**不随本公开载荷分发**（其运行时模块被 P4 复用）；P4 的 20 项测试包含在 `p4/tests` 中。**恢复能力的边界**：OOM 注入发生在指定位置（denoise forward 前、VAE decode 前），使用进程内 allocator 限制；不宣称对任意位置 OOM、真实 OS pinned 耗尽、自然 WDDM 低功耗停顿或跨重启故障免疫。`FAILED_SAFE` 只表示安全停止，不代表生成成功。

---

## Demo 预览

![真实的 OpenVTA / CogVideoX-2B 50 步生成——竹林里弹吉他的熊猫](assets/demo-preview.gif)

**真实输出，无合成演示**：P4 `run-05` 的 50 步视频全部 49 帧（源 720×480；GIF 为 480×270、49 帧、循环播放；源视频 8 FPS，GIF 以 1/100 秒存储帧延迟 → 120 ms/帧 ≈ 8.3 FPS）。视频 SHA-256：`00b5d596…`。上方 hero 图同样来自该 50 步输出的真实帧。

更多真实数据视图：[运行指标](assets/screenshots/run-summary.png) · [decode-OOM 恢复事件](assets/screenshots/oom-recovery.png) · [十连跑耗时](assets/screenshots/ten-runs.png)。这些是由实测 JSON 生成的数据卡片，不是终端截图。

---

## 快速开始

> 约定：`<repo>` 表示本仓库根目录。模型权重与 Python 环境**不随仓库分发**。完整说明与故障排查见 **[docs/INSTALLATION.zh-CN.md](docs/INSTALLATION.zh-CN.md)**。

### 环境要求概览

- Windows 11 x64（测试环境：Windows 11 Enterprise 26H2）。Linux 未测试。
- NVIDIA RTX 5050 8 GB（唯一测试 GPU，报告 8151 MiB）。其他 GPU 未测试。
- 建议 32 GB RAM（测试 31.8 GiB；T5 prompt 准备约需 10 GB RAM；pinned master 为 3.13 GiB（3,209.01 MiB））。
- Python **3.12.13**、PyTorch **2.15.0+cu132**（CUDA 13.2）、diffusers **0.43.0**、transformers **5.27.1**、accelerate **1.16.0**、imageio-ffmpeg **0.8.2**，以及 Pillow/numpy/psutil/safetensors。
- Rust 1.100.0 / Visual Studio 18 Build Tools / CMake 4.3.1 仅用于可选的 P0 Rust/C++ 测试套件；视频 demo 本身只需 Python。

这些是经审计的配置，**不是最低硬件要求**。详见 [docs/INSTALLATION.zh-CN.md](docs/INSTALLATION.zh-CN.md)。

### 1. 准备模型（不随仓库分发）

从 ModelScope 官方仓库下载 **ZhipuAI/CogVideoX-2b**，revision **`1b63d61df97fdc0adcb6adb307db5ea28d9e0b47`**，放置到：

```
<repo>/p1/models/cogvideox-2b/        # 19 个文件，13,775,572,821 字节
```

或设置 `OPENVTA_MODEL_DIR` 指向该目录。模型自身许可（经审计的仓库为 Apache-2.0）适用；本仓库**不重新分发**权重。详见 [docs/INSTALLATION.zh-CN.md](docs/INSTALLATION.zh-CN.md#3-模型准备)。

### 2. 环境检查

```powershell
cd <repo>
.\scripts\check_environment.ps1
```

检查 Python/torch/CUDA、diffusers/transformers/accelerate、模型目录与 GPU 状态（经审计的机器 18 项全部 `[ OK ]`）。如已有激活的 Python 环境，可设置 `OPENVTA_PYTHON`；否则脚本依次查找 `<parent>\.venv\Scripts\python.exe`、`<repo>\.venv\Scripts\python.exe`、`python`。

### 3. 运行真实 2 步 Demo

```powershell
.\scripts\run_demo.ps1 -Steps 2
```

若尚无 prompt embeddings，脚本会用 T5-XXL 在 CPU 上准备一次（约 70 秒、约 10 GB RAM），缓存到 `p4/evidence/prompts/`（已 gitignore）。Prompt 准备**不计入** warm 生成时间。也可显式运行：`.\scripts\prepare_prompts.ps1`。

输出写入新的 `p4/outputs/demo-<timestamp>/run-01/`（已 gitignore）：`cogvideox-2b-p4.mp4`、`config.json`、`metrics.json`、`monitor.csv`、`contact-sheet.png`、`frames/`、`frame-hashes.json`。

### 4. 运行完整 50 步 Demo

```powershell
.\scripts\run_demo.ps1 -Steps 50
```

在经审计的 RTX 5050 8 GB 上，clean 运行通常 **527–541 秒**（见基准表）；contended 运行可能更慢。2 步 demo 是验证安装的快速路径；50 步是基准配置。

### 5. 检查输出

- 文件：`cogvideox-2b-p4.mp4` — H.264 High、yuv420p、**720×480**、**49 帧**、**6.13 秒**、源 8 FPS。
- `metrics.json` → `checks`：`mp4_exists_nonempty`、`video_decodes`、`decoded_frame_count_matches`、`frames_match_requested`、`decoded_size_matches`、`distinct_frames_gt_1` 应为 `true`；`status` 应为 `success`，或为带解释的 `completed_with_warnings`（见故障排查）。
- SHA-256：

```powershell
Get-FileHash .\p4\outputs\demo-<timestamp>\run-01\cogvideox-2b-p4.mp4 -Algorithm SHA256
```

经审计的 50 步 prompt/seed 输出 hash 为 `00b5d5960cea4e0df419dca8b25d831649cf434d5f44175d85b6bdde280c0736`（901,189 字节）。2 步 demo 是另一个更短的运行（经审计 2 步 hash `2cb2c10e77393ec3eed1a31f018c5178055d3bae4cfdeedccf1ab633cf9357fd`）。

全部选项（故障注入、自定义 prompt、底层诊断）：

```powershell
.\.venv\Scripts\python.exe .\p4\experiments\run_p4.py --help
```

安装细节、模型准备与故障排查：**[docs/INSTALLATION.zh-CN.md](docs/INSTALLATION.zh-CN.md)**。

---

## 状态与限制

**P4 工程裁决：`PASS_WITH_RESERVATIONS`** · **许可证：Apache-2.0** · **公开发布：v0.1.0**

- ❌ **<500 秒目标未达**：最佳 clean 527.166 s；clean 平均 531.201 s；十次平均 539.650 s。Forward 计算占步时约 99.9%；没有降低精度、步数、帧数或分辨率。
- ⚠️ **P95/P50 目标未达（nearest-rank total-time）**：1.158 > 1.15（linear 1.095；clean-only 1.019）。该未达由唯一 contended run 驱动。
- ⚠️ **十连跑构建与最终源码**：10×50 步基准由 23:28:45 的 runtime 字节码构建产生；最终源码在恢复后处理/记账/环境默认值上有差异。最终源码短跑复现 2/3/4 步 hash；没有最终源码的 10×50 复跑。
- ⚠️ **window=0 的干净最终码复跑缺失**：首次 hard-breach 诊断存在恢复后 stale post-step 收缩（之后已修）；后续真实 run 在 slot 预留被拒；admission/on-demand 由单元测试覆盖。
- ⚠️ **外部 GPU 竞争**：外部桌面活动（通过 proxy 推断，不归因到具体进程）与 clean/contended 步时分层相关。没有同 session P2 C 完整对照；P2 C 公开值来自较早 session、且 VAE tiling 不同。
- ⚠️ **恢复范围有限**：指定位置的真实 allocator OOM 与受控 pin 失败；不含真实 OS pinned 耗尽、forward 中途 OOM、跨重启或 >10 次耐久。VAE decode OOM 重试使用不同 tile（160×120），因此像素略不同（相对 normal 2 步 PSNR 38.540 dB）。
- ⚠️ **质量**：十连跑是同一个确定性样本（hash 相同）。多 Prompt/Seed 矩阵使用 **20 步**（3 prompts × 3 seeds；9 个唯一输出；sync 与 async 逐像素相同），比 50 步更饱和；只能支撑内容鲁棒性/一致性，不构成质量优越性结论。10 步预试过曝，已弃用。
- ⚠️ **硬件/模型范围**：单一模型（CogVideoX-2B）、单一 GPU（RTX 5050 8 GB）、单一分辨率；其他 GPU/模型/分辨率与 LTX-Video 未测试。无打包/安装器，也无 GPU CI；GitHub Actions 仅运行 manifest/许可证/链接/SPDX 检查。
- ⚠️ **第三方条款独立于 Apache-2.0**：GPL-3.0-or-later FFmpeg（imageio-ffmpeg 内嵌）、NVIDIA CUDA/cuDNN（torch wheel 内嵌）、T5-XXL/模型输出条款及其他依赖，在再分发任何捆绑环境或二进制前需审查；OpenVTA 的 Apache-2.0 不重新授权这些内容。

**适合**：在 8 GB RTX 5050 上进行本地研究/评测、研究异构执行/预取调度/显存预算/OOM 恢复，并在了解上述口径的前提下复现 P4 实测。

**暂不适合**：生产服务、多用户/远程暴露、未经校验的其他 GPU，或宣称通用加速/零 OOM。

---

## 许可证

OpenVTA 自有源代码与文档采用 **Apache License, Version 2.0** 授权（下称“本许可证”）；除非遵守本许可证，否则不得使用这些文件。许可证全文见 [LICENSE](LICENSE)，也可从 https://www.apache.org/licenses/LICENSE-2.0 获取。

除非适用法律要求或经书面同意，依据本许可证分发的软件均按“现状”提供，不附带任何明示或暗示的担保或条件。具体权利与限制请以本许可证为准。

**Copyright 2026 Lei Meng。** 另见 [NOTICE](NOTICE) 与 [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md)。

**Apache-2.0 的适用范围**

- **覆盖**：本仓库中 OpenVTA 自有的原创源代码、脚本、测试、配置与文档（源文件带 `SPDX-License-Identifier: Apache-2.0`；Cargo 元数据声明 `Apache-2.0`）。
- **不重新授权**：第三方依赖、模型权重与模型派生内容。模型权重（CogVideoX-2B / T5-XXL）**不在本仓库中**；用户需自行按模型自身许可获取。CogVideoX-2B 下载仓库为 Apache-2.0；T5-XXL 本地无独立许可文件，请复核上游条款。Demo 视频、帧/GIF 与 prompt embeddings 属模型派生输出；本仓库不捆绑第三方媒体。
- **独立条款**：`imageio-ffmpeg` 内嵌的 FFmpeg 以 GPL 选项构建 → **GPL-3.0-or-later**，**不随本仓库分发**，由用户自行安装；`torch` CUDA wheel 内嵌 NVIDIA CUDA/cuDNN 组件，受 NVIDIA 条款约束，不随本仓库分发；`kernels`、`sentencepiece`、`tokenizers` 在经审计的元数据中缺少许可文本文件，请复核上游条款。详见 [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md)。
- 除通常的署名外不授予商标权；不提供担保。本项目为研究软件，本文不构成法律意见。

---

## 项目信息

| | |
|---|---|
| **作者 / 创建者 / 维护者** | **Lei Meng** |
| **邮箱** | **[evangel2022@163.com](mailto:evangel2022@163.com)** |
| **仓库** | https://github.com/evangel2022/OpenVTA |
| **当前里程碑** | Apache-2.0 公开发布；P4 工程裁决 `PASS_WITH_RESERVATIONS`（限制已披露） |
| **已验证模型** | ZhipuAI/CogVideoX-2b @ `1b63d61df97fdc0adcb6adb307db5ea28d9e0b47`（FP16） |
| **已验证 GPU** | NVIDIA GeForce RTX 5050 8 GB（8151 MiB），驱动 621.14 |
| **已验证环境** | Windows 11 26H2；Python 3.12.13；torch 2.15.0+cu132；diffusers 0.43.0；transformers 5.27.1；accelerate 1.16.0 |
| **基准证据** | 真实 P4 运行（10×50 步；故障注入；20 步 prompt/seed 矩阵），经独立验证；内部原始证据不随本公开载荷分发 |
| **发布完整性** | `release/RELEASE-MANIFEST.json` + `release/SHA256SUMS` + `scripts/verify_release.py`（亦由 GitHub Actions 运行） |

**联系**：问题、复现记录或合作，请邮件 **[evangel2022@163.com](mailto:evangel2022@163.com)**。

*OpenVTA 是采用 Apache-2.0 授权的研究项目。使用风险自负；不提供任何担保。另见 [LICENSE](LICENSE)、[NOTICE](NOTICE) 与 [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md)。*
