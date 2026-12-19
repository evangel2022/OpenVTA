# 安装部署与使用指南

[English](INSTALLATION.md) · [中文](INSTALLATION.zh-CN.md) · [返回 README](../README.zh-CN.md)

本指南带新用户从一台干净的 Windows 机器走到真实的 CogVideoX-2B 视频生成。内容基于经审计的 P4 环境与公开脚本。OpenVTA 是研究运行时，不是安装包：没有 PyPI 包、没有 Conda 环境文件，也不会自动安装驱动。

> **约定** — `<repo>` 表示本仓库根目录。命令为 Windows 11 PowerShell。请**不要**全局 `pip install`，使用虚拟环境。模型权重与第三方依赖不随仓库分发。

---

## 1. 系统要求

### 经审计的配置（不是最低保证）

| 项目 | 审计值 |
|---|---|
| 操作系统 | Windows 11 Enterprise 26H2 x64（build 10.0.26300） |
| GPU | NVIDIA GeForce RTX 5050，**8 GB**（报告 8151 MiB），驱动 621.14 |
| CPU / RAM | Intel Core i5-14600KF；31.8 GiB RAM |
| Python | **3.12.13**（建议 x64 虚拟环境） |
| PyTorch / CUDA | **torch 2.15.0+cu132**；CUDA runtime 13.2；cuDNN 9.26（torch wheel 内）；推理不需要本地 nvcc |
| 关键 Python 包 | `diffusers 0.43.0`、`transformers 5.27.1`、`accelerate 1.16.0`、`imageio-ffmpeg 0.8.2`，以及 Pillow、numpy、psutil、safetensors |
| 可选构建工具 | Rust 1.100.0、Visual Studio 18 Build Tools、CMake 4.3.1（仅用于 P0 Rust/C++ 测试；**视频 demo 不需要**） |

### 实际需要什么

- **Windows 11 x64** 是唯一测试过的系统。Linux/macOS 未测试；脚本假设 PowerShell。
- **NVIDIA GPU，至少约 8 GB 显存**，支持 CUDA，驱动需足够新以支持 CUDA 13.2。运行时面向 8 GB；更大显存理论上更宽裕，但**未测试**。其他 GPU、笔记本独显、多 GPU 均未测试。
- **内存**：建议 32 GB（测试 31.8 GiB）。T5-XXL prompt 准备会在 CPU 加载大文本编码器（约 10 GB RAM）；pinned transformer master 为 **3,209.01 MiB = 3.13 GiB**；生成期间进程工作集约 8.2 GiB（8,365.7 MiB）。
- **磁盘**：模型约 13.8 GB（19 文件），Python 环境约 3.7 GB，输出/证据 <1 GB。建议至少 30 GB 空闲。
- **Python 3.12**（验证于 3.12.13）。其他版本未测试。
- **NVIDIA 驱动**：测试于 621.14。demo 不需要全局 CUDA toolkit/nvcc；CUDA runtime 随 torch wheel 提供。
- **运行视频 demo 不需要 Rust/C++ 工具链**；它们只用于 P0 的 `cargo test` / CTest。

如果 GPU 少于 8 GB，流水线会更早 OOM；恢复路径能处理部分 OOM，但不能让小显存卡“装下”模型。

---

## 2. Python 环境

OpenVTA 本身**不通过 pip 安装**；脚本会把仓库的 `p2/`、`p4/` 加入 `sys.path`。你只需要一个装有依赖的 Python 环境。

```powershell
cd <repo>
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
```

从官方索引安装**匹配**的 CUDA/torch 与其他包。经审计的集合为：

```powershell
# 1) CUDA 13.2 对应的 PyTorch（官方 PyTorch 索引；选择与驱动/CUDA 匹配的 wheel）
.\.venv\Scripts\python.exe -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cu132
# 2) 其余运行时依赖（版本来自经审计环境）
.\.venv\Scripts\python.exe -m pip install `
  diffusers==0.43.0 transformers==5.27.1 accelerate==1.16.0 `
  imageio-ffmpeg==0.8.2 pillow numpy psutil safetensors
```

> **重要**：PyTorch 构建、驱动与 CUDA runtime 必须兼容。CPU-only wheel 或错误的 CUDA 构建会在 `torch.cuda.is_available()` 或后续步骤失败。如果上述精确版本在你的平台不可用，请安装兼容的 CUDA 版 PyTorch 以及 pinned `diffusers`/`transformers` 所需版本；不保证其他组合的精确版本一致。不要把研究仓库内部 `.venv` 的包混入新环境。

可选：如已有可用环境，设置 `OPENVTA_PYTHON` 指向其 `python.exe`。否则公开脚本会依次查找 `<parent>\.venv\Scripts\python.exe`、`<repo>\.venv\Scripts\python.exe`、PATH 上的 `python`。

---

## 3. 模型准备

### 来源与 revision

已验证模型为 **`ZhipuAI/CogVideoX-2b`**，来自 **ModelScope 官方仓库**：

- ModelScope：`https://www.modelscope.cn/models/ZhipuAI/CogVideoX-2b`
- 已验证 revision：**`1b63d61df97fdc0adcb6adb307db5ea28d9e0b47`**
- 模型卡/许可：见下载仓库中的 `README.md`、`LICENSE`（经审计副本为 Apache-2.0）。模型使用与再分发遵循模型自身许可；**本仓库不包含权重**。

### 下载

使用 ModelScope 官方客户端/SDK 或网页下载，并锁定上述 revision。示例（若使用 ModelScope CLI/SDK；请遵循其说明）：

```powershell
# 仅示例——请使用你信任的官方 ModelScope 工具/版本。
modelscope download --model ZhipuAI/CogVideoX-2b --revision 1b63d61df97fdc0adcb6adb307db5ea28d9e0b47 --local_dir <repo>\p1\models\cogvideox-2b
```

将文件放到 `<repo>/p1/models/cogvideox-2b/`，或设置 `OPENVTA_MODEL_DIR` 指向该目录。运行时需要标准 diffusers 布局（`model_index.json`、`transformer/`、`vae/`、`text_encoder/`、`scheduler/`、`tokenizer/`）。

### 校验下载

预期：**19 个文件**，总计 **13,775,572,821 字节**；4 个 safetensors 文件（13,774,687,212 字节）：

| 文件 | 字节 | SHA-256 |
|---|---:|---|
| `text_encoder/model-00001-of-00002.safetensors` | 4,994,582,104 | `4f2751ceeb2a96edd693e539dc5d6bba0b8d3814f49a9b3798403a0cec4b2e3d` |
| `text_encoder/model-00002-of-00002.safetensors` | 4,530,066,248 | `f63154532130422309532ff56f11945fbea8266c958e3133e8e5aef85c6293c7` |
| `transformer/diffusion_pytorch_model.safetensors` | 3,387,650,264 | `8fbb6a5e67c70885a8ed8e33df144ac61253e45977be5035fa18cfdf77d386c7` |
| `vae/diffusion_pytorch_model.safetensors` | 862,388,596 | `a410e48d988c8224cef392b68db0654485cfd41f345f4a3a81d3e6b765bb995e` |

检查文件数/大小并比对哈希：

```powershell
Get-ChildItem -Recurse -File <repo>\p1\models\cogvideox-2b |
  Measure-Object Length -Sum
Get-FileHash <repo>\p1\models\cogvideox-2b\transformer\diffusion_pytorch_model.safetensors -Algorithm SHA256
```

若 revision 或文件集合不同，prompt embedding/模型加载可能失败；不要假设其他 revision 等价。公开载荷不包含权重、派生 prompt embeddings 或内部模型哈希证据。

---

## 4. 环境检查

```powershell
cd <repo>
.\scripts\check_environment.ps1
```

检查项（经审计机器 18 项）：Python 版本；torch 导入；`torch.cuda.is_available()`；GPU 名称；GPU 显存 ≥ 7 GiB；当前 GPU 空闲显存；`diffusers`、`transformers`、`accelerate`、`safetensors`、`imageio_ffmpeg`、`psutil`、`PIL` 导入；模型目录；prompt embeddings（此处可选）；`nvidia-smi` 是否在 PATH；`nvidia-smi` 查询；是否存在 `.git` 目录（只读说明，**不是**写入测试）。所有必需项应显示 `[ OK ]`，结尾为 `all_required_ok: true`。

选项：

```powershell
.\scripts\check_environment.ps1 -ModelDir D:\models\cogvideox-2b -PromptEmbeds D:\cache\p0-embeds.pt -Python C:\venvs\openvta\Scripts\python.exe
```

- 若缺少 **`prompt_embeds_present`**：准备 prompt 前属正常；公开 wrapper 不将其计入必需项。运行 demo（自动准备）或 `.\scripts\prepare_prompts.ps1` 一次即可。
- 若缺少 **`nvidia_smi_on_path`**：把 `C:\Windows\System32` 加入 PATH，或确保驱动正常；OpenVTA 也使用 `torch.cuda` 与 `psutil`，缺少 nvidia-smi 时监控可降级，但显存压力分类会变差。
- 若模型路径不对：设置 `OPENVTA_MODEL_DIR` 或传 `-ModelDir`。

检查失败请见[故障排查](#8-故障排查)。

---

## 5. 快速开始 — 真实 2 步 Demo

```powershell
cd <repo>
.\scripts\run_demo.ps1 -Steps 2
```

首次运行若找不到 prompt embeddings，脚本会用 **CPU** 上的 T5-XXL 准备一次（约 70 秒、约 10 GB RAM），缓存写入 `p4/evidence/prompts/{p0,p1,p2}/`（已 gitignore）；随后执行 2 步生成与 VAE 解码。

流程：

1. 加载 CogVideoX-2B 组件；非 block 模块移到 GPU；pin transformer master（约 1.2–2 秒）。
2. 安装预取 hooks，分配 slot ring（`window=2`），用原生权重预取执行 2 步 denoise，释放 slots。
3. 用 160×240 tiles 解码 VAE，导出 H.264 MP4，解码探针，写出 frames/contact sheet/metrics/monitor。

输出目录：`p4/outputs/demo-<timestamp>/run-01/`（或 `-OutRoot <path>`）：

```
cogvideox-2b-p4.mp4      视频（720×480，49 帧，6.13 秒）
metrics.json             耗时、检查、prefetch、预算、恢复、环境
monitor.csv              ~1 Hz GPU/host 监控
config.json              运行参数
contact-sheet.png        8 个采样帧
frames/                  帧 PNG
frame-hashes.json        逐帧哈希
video-probe.json         ffmpeg/ffprobe 元数据
```

在经审计的 RTX 5050 上，2 步运行约 **50–57 秒**（含模型加载、pin 与 VAE 解码；不能与逐步基准数字直接比较）。该 prompt/seed 的输出是确定性的：经审计 2 步 hash `2cb2c10e77393ec3eed1a31f018c5178055d3bae4cfdeedccf1ab633cf9357fd`。

若运行遇到可恢复 OOM，`status` 可能是 `completed_with_warnings`/`success`，且 `recovery.events` 非空、`recovery.recoveries ≥ 1`；请读 `metrics.json`，不要默认是 clean run。恢复无法成功时 `status=failed_safe`，**没有** MP4。

---

## 6. 完整 50 步 Demo

```powershell
cd <repo>
.\scripts\run_demo.ps1 -Steps 50
```

这是基准配置。在经审计的 RTX 5050 8 GB 上，clean 运行通常 **527–541 秒**；外部 GPU 竞争下可能更慢（十连跑中 contended run 为 615.696 秒）。`run_demo.ps1` 不设超时。prompt 与 seed 固定为 P4 基准（`seed=42`、49 帧、guidance 6、720×480、8 FPS）。

经审计的 50 步输出为 901,189 字节，SHA-256 `00b5d5960cea4e0df419dca8b25d831649cf434d5f44175d85b6bdde280c0736`；P4 十连跑全部产生同一 hash。最终源码的 10×50 步基准未宣称（见 README 限制）；P5 已在经审计机器上实际运行 50 步公开命令以验证命令路径。

常用选项：

```powershell
.\scripts\run_demo.ps1 -Steps 50 -OutRoot .\p4\outputs\my-run
.\scripts\run_demo.ps1 -Steps 2 -Runs 3
.\scripts\run_demo.ps1 -Steps 50 -ModelDir D:\models\cogvideox-2b
```

自定义 prompt（高级；需要 `--allow-custom-prompt`、编辑 `p4/configs/prompts.json` 并运行 `p4/scripts/encode_prompts.py` —— 该编码脚本没有 `--help`/argparse，会直接开始 T5 编码，且已存在缓存时拒绝覆盖）：

```powershell
.\.venv\Scripts\python.exe .\p4\experiments\run_p4.py --help
```

内部故障注入参数（`--inject-oom-step N`、`--inject-oom-persistent`、`--inject-pressure-step N`、`--inject-stall-step N`、`--inject-decode-oom`、`--inject-decode-oom-persistent`、`--inject-pin-fail`）用于研究/验证。**正常生成不要使用**；它们会故意破坏运行，安装与使用 OpenVTA 不需要。

---

## 7. 输出校验

1. **退出码**：仅成功为 `0`；失败或 `completed_with_warnings`/`completed_with_failures` 为非 0（2）（公开 wrapper 透传 runner 退出码）。仅用于验证的 `--expect-failed-safe` 会有意把 `failed_safe` 视为 exit 0；公开 demo 不设置该参数。
2. **`metrics.json`**：
   - `status`：正常或成功恢复的运行为 `success`（若所有 checks 通过，恢复后通常仍为 `success`）。`completed_with_warnings`/`completed_with_failures` 表示某项 check/run 未完全通过（非 0 退出）；`failed_safe` 表示安全停止，不是成功。
   - `checks`：`mp4_exists_nonempty`、`video_decodes`、`decoded_frame_count_matches`、`frames_match_requested`、`decoded_size_matches`、`distinct_frames_gt_1` 应为 `true`。
   - `output.mp4_bytes`、`output.mp4_sha256`、`output.video_probe`（帧数、尺寸、fps、编码、时长）。
   - `timings.total_s`、`denoise_s`、`decode_s`、`mean_step_s`；`monitor` 峰值；`p4` 环境/预算/forward 剖析；`native_prefetch` 指标；`recovery` 事件。
3. **视频属性**：H.264 High、yuv420p、720×480、49 帧、6.13 秒、源 8 FPS。
4. **SHA-256**：

```powershell
Get-FileHash .\p4\outputs\demo-<timestamp>\run-01\cogvideox-2b-p4.mp4 -Algorithm SHA256
```

经审计的 50 步 prompt/seed 预期值：`00b5d5960cea4e0df419dca8b25d831649cf434d5f44175d85b6bdde280c0736`（901,189 B）。2 步运行的 hash 不同（经审计 `2cb2c10e…`）。恢复后的 decode-OOM 运行使用不同 tile，预期略有差异（经审计相对 normal 2 步 PSNR 38.540 dB）。
5. **人工检查**：播放 MP4，确认是预期场景（竹林熊猫）且有运动；打开 `contact-sheet.png`。
6. **公开载荷完整性**（仅分发的文件；生成输出不计入）：

```powershell
.\.venv\Scripts\python.exe .\scripts\verify_release.py
```

校验 `release/RELEASE-MANIFEST.json` / `release/SHA256SUMS`、Apache-2.0/NOTICE 必需文件、文档链接/图片与 SPDX 头（同一检查在 GitHub Actions 运行）。生成物 `p4/outputs/` 与 `p4/evidence/` 已 gitignore，且有意不进入 release manifest。

---

## 8. 故障排查

以下均为真实故障与已有机制，不承诺不存在的功能。

| 症状 | 可能原因 | 处理 |
|---|---|---|
| **denoise 时 `CUDA out of memory`** | 其他 GPU 占用、更大的 prompt/运行或显存不足 | 关闭占 GPU 的应用；检查 `nvidia-smi`；重试。受控路径会清理、探测 CUDA、fallback window 1 并**重试一次**；持续 OOM → `failed_safe` 且无 MP4。denoise 与 VAE decode 的 OOM 有缓解，但不对任意分配点免疫。 |
| **VAE decode 时 `torch.cuda.OutOfMemoryError`** | 160×240 tile 解码峰值叠加压力 | 运行时用 160×120 tile **重试一次**解码，并在下一次运行恢复 160×240；两次都失败 → `failed_safe`。若显存实在太小，请关闭其他应用。 |
| **`pin_memory` 失败 / pinned 分配错误** | OS locked-memory 限制、驱动状态 | 处理一次：回退 **pageable** CPU master、`window=1`、同步拷贝并记录事件；不无界重试 pin。拷贝会变慢，但经审计案例输出相同。若 pageable master 也失败，运行失败。 |
| **步时变慢 / GPU 利用率低 / 每步 12+ 秒** | 外部桌面活动（通过 proxy 推断，不归因到具体进程）带来的 GPU 负载；环境被分为 `contended` 或 `unknown` | 关闭占 GPU 的应用后重试；检查 `p4.environment.label/basis` 与 `budget_events`。运行时不识别/不终止进程。contended 运行不可与 clean 直接比较。 |
| **模型下载失败或目录不完整** | 网络、revision 错误、缺少 `p1/models/cogvideox-2b` 布局 | 重新下载 `ZhipuAI/CogVideoX-2b` 的 revision `1b63d61…`；校验 19 文件 / 13,775,572,821 B 及 4 个 safetensors 哈希；设置 `OPENVTA_MODEL_DIR`。 |
| **`ModuleNotFoundError` / 版本冲突 / CPU-only torch** | Python 环境错误、依赖缺失或不匹配 | 使用 Python 3.12 venv；安装 CUDA 版 torch 2.15.0+cu132（或兼容版本）、diffusers 0.43.0、transformers 5.27.1、accelerate 1.16.0、imageio-ffmpeg 0.8.2；设置 `OPENVTA_PYTHON`；运行 `check_environment.ps1`。 |
| **CUDA/PyTorch 不匹配（驱动过旧、`torch.cuda.is_available()` 为 false）** | 驱动低于 CUDA 13.2 或装了 CPU wheel | 更新 NVIDIA 驱动（审计 621.14），安装与驱动/runtime 匹配的 CUDA wheel；检查 `python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"`。 |
| **模型路径错误 / 找不到 `model_index.json`** | `-ModelDir`/`OPENVTA_MODEL_DIR` 错误，目录多套了一层 | 指向直接包含 `model_index.json` 的目录；例如 `<repo>\p1\models\cogvideox-2b`（不是父级 `models`）。 |
| **环境检查失败** | 缺模型/Python/依赖，或 `nvidia-smi` 不在 PATH | 看 `[FAIL]` 行并修复该项。`prompt_embeds_present` 在准备 prompt 前属可选；`nvidia_smi_on_path` 只是警告（监控降级）。 |
| **Demo 立即失败** | Python 选择错误、prompt 准备失败（T5 内存）或模型路径错误 | 运行 `.\scripts\run_demo.ps1 -Steps 2 -Python <path>`；先单独运行 `.\scripts\prepare_prompts.ps1` 查看 T5 错误；为 T5 留约 10 GB 空闲 RAM；建议 32 GB 总内存（测试 31.8 GiB）。若 T5 准备 OOM，请使用更大内存机器或在他处预计算 embeddings。 |
| **`failed_safe` / 无 MP4** | 恢复耗尽（两次真实 OOM）、健康探针失败或不可恢复错误 | 这是有意的安全行为。读 `metrics.json` → `recovery.events`、`oom_events`、`error`；释放显存后重试。不要把 `failed_safe` 当成功生成。 |
| **视频长度/尺寸错误** | 导出/解码中断或看错 run 目录 | 检查 `metrics.json.output.video_probe` 与 `checks`；2 步运行仍是 49 帧、720×480（只是 denoise 步数少），帧数应为 49。重跑并检查 `video-probe.json`。 |
| **`nvidia-smi` 缺失** | PATH/驱动 | `nvidia-smi.exe` 通常在 `C:\Windows\System32`；加入 PATH 或修复驱动。`torch.cuda` 是主检查。 |
| **Windows 页面文件 / 主机内存不足** | pinned master + T5 加载 + RAM/页面文件不足 | 保持 ≥32 GB RAM；关闭占内存应用；页面文件设为系统管理；T5 准备是主机内存峰值步骤。 |

**恢复不做什么**：不检测/终止外部进程、不覆盖任意 OOM 位置、不无限重试、不保证一定生成成功。详见 README“可靠性与恢复”。

---

## 9. 可选：运行测试 / 重建可选组件

公开载荷包含 P0 Rust 控制面 crates、C++ native 探针与测试套件，以及 P4 测试；**demo 不需要它们**。

```powershell
# Rust（可选；需要 cargo + Windows 上的 Visual Studio Build Tools）
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace

# Native C++（可选；CMake + VS Build Tools）
# 使用 Visual Studio 18 2026 generator 配置并 build Release，然后：
ctest --test-dir build\native -C Release --output-on-failure

# P4 Python 单元/集成测试（含真实 CUDA toy-engine 测试；需 GPU + 依赖）
.\.venv\Scripts\python.exe -m unittest discover -s p4\tests -p "test_*.py" -v
```

P4 有 20 项测试；P2 17 项与 P3 14 项未随本公开载荷分发（其代码路径被 P4 复用）。P0 pytest 测试包含在 `tests/python` 下，需要 pytest。**可移植性说明**：继承自 P0 的辅助脚本 `tests/run_all.ps1` 含经审计机器上的 Visual Studio 18/CMake 硬编码路径；请按你的安装调整，或直接按上方命令调用 `cargo`/`cmake`/`ctest`。公开 demo 脚本本身不依赖这些路径。

---

## 10. 许可与安全使用提醒

OpenVTA 自有代码与文档采用 **Apache License, Version 2.0** 授权——见 [LICENSE](../LICENSE)、[NOTICE](../NOTICE) 与 [THIRD-PARTY-NOTICES.md](../THIRD-PARTY-NOTICES.md)。第三方包与模型权重**不随本仓库分发**，仍受各自条款约束。尤其注意：

- **imageio-ffmpeg** 内嵌的 FFmpeg 以 GPL 选项构建 → **GPL-3.0-or-later**；由你自行安装。若再分发包含它的环境，须履行 GPLv3 义务。
- **PyTorch CUDA wheel** 内嵌 NVIDIA CUDA/cuDNN 组件，受 NVIDIA 条款约束；请勿重新打包。
- **CogVideoX-2B** 权重不在本仓库内；下载的模型仓库为 Apache-2.0，并有其自身 README/使用条款。**T5-XXL** 位于该模型内，本地无独立许可文件，请复核上游条款。Demo 输出属模型派生内容。

Apache-2.0 **不**对第三方组件、模型权重或模型派生内容重新授权。本指南不构成法律意见。

作者 / 维护者：**Lei Meng** — [evangel2022@163.com](mailto:evangel2022@163.com)
