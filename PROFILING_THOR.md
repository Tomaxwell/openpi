# π₀.₅ PyTorch 推理性能 Profiling 教程（Thor）

本教程记录在 NVIDIA Thor 上对 π₀.₅ PyTorch 模型进行推理性能测试的完整过程，包括环境准备、踩坑修复和运行方法。

---

## 零、前置准备

### 0.1 克隆 openpi 仓库

```bash
# 使用 ghfast 镜像加速（国内环境推荐）
cd /home/thor/striding
git clone https://ghfast.top/https://github.com/Physical-Intelligence/openpi.git
cd openpi
```

> **上游仓库：** https://github.com/Physical-Intelligence/openpi

### 0.2 下载 PyTorch 模型文件

使用 ModelScope CLI 下载 π₀.₅ PyTorch checkpoint：

```bash
# 安装 modelscope（如果还没装）
pip install modelscope

# 下载到本地（默认存到 ~/.cache/modelscope/hub/hairuoliu/pi05_base）
modelscope download --model hairuoliu/pi05_base

# 拷贝到工作目录（可选，方便引用）
cp -r ~/.cache/modelscope/hub/hairuoliu/pi05_base /home/thor/pi05_pytorch
```

> **ModelScope 页面：** https://modelscope.cn/models/hairuoliu/pi05_base
>
> 模型文件约 **14.5 GB**（`model.safetensors`），下载需要一定时间。

### 0.3 修改 pyproject.toml（去除 JAX 依赖，适配 PyTorch-only 推理）

原版 openpi 的 `pyproject.toml` 包含大量 JAX/Flax/Equinox 依赖，在 Thor 上只做 PyTorch 推理时不需要。以下是完整的 diff：

```diff
 dependencies = [
-    "augmax>=0.3.4",
     "dm-tree>=0.1.8",
     "einops>=0.8.0",
-    "equinox>=0.11.8",
     "flatbuffers>=24.3.25",
-    "flax==0.10.2",
     "fsspec[gcs]>=2024.6.0",
-    "gym-aloha>=0.1.1",
     "imageio>=2.36.1",
-    "jax[cuda12]==0.5.3",
-    "jaxtyping==0.2.36",
-    "lerobot",
     "ml_collections==1.0.0",
     "numpy>=1.22.4,<2.0.0",
     "numpydantic>=1.6.6",
     "opencv-python>=4.10.0.84",
     "openpi-client",
-    "orbax-checkpoint==0.11.13",
     "pillow>=11.0.0",
     "sentencepiece>=0.2.0",
-    "torch==2.7.1",
+    "torch>=2.7.0",
     "tqdm-loggable>=0.2",
     "typing-extensions>=4.12.2",
     "tyro>=0.9.5",
     "wandb>=0.19.1",
     "filelock>=3.16.1",
     "beartype==0.19.0",
-    "treescope>=0.1.7",
-    "transformers==4.53.2",
+    "transformers>=4.48.0",
     "rich>=14.0.0",
     "polars>=1.30.0",
+    "safetensors>=0.4.0",
+]
+
+[project.optional-dependencies]
+training = [
+    "lerobot",
+    "gym-aloha>=0.1.1",
 ]
```

**同时删除以下配置段：**

```diff
-[tool.uv]
-override-dependencies = ["ml-dtypes==0.4.1", "tensorstore==0.1.74"]
-
-[tool.uv.sources]
-lerobot = { git = "https://github.com/huggingface/lerobot", rev = "..." }
-dlimp = { git = "https://github.com/kvablack/dlimp", rev = "..." }
+[tool.uv]
+
+[tool.uv.sources]
+openpi-client = { workspace = true }
```

**改动要点：**

| 改动 | 原因 |
|------|------|
| 删除 `augmax`, `equinox`, `flax`, `jax`, `jaxtyping`, `orbax-checkpoint`, `treescope` | JAX 生态依赖，PyTorch 推理不需要 |
| 删除 `lerobot`, `gym-aloha` 从主依赖 | 移到 `[project.optional-dependencies] training` |
| `torch==2.7.1` → `torch>=2.7.0` | 放宽版本限制，兼容 Thor 上已安装的 PyTorch |
| `transformers==4.53.2` → `transformers>=4.48.0` | 放宽版本限制（实际运行时仍需安装 4.53.2 + 补丁，见后续步骤） |
| 新增 `safetensors>=0.4.0` | 加载 `.safetensors` checkpoint 需要 |
| 删除 `rlds` optional group 和 `dlimp` source | RLDS 数据集相关，推理不需要 |
| 删除 `override-dependencies` | JAX 相关的版本覆盖，不再需要 |

修改完成后重新安装依赖：

```bash
cd /home/thor/striding/openpi
uv sync
```

---

## 环境说明

| 项目 | 内容 |
|------|------|
| 硬件 | NVIDIA Thor（~123 GB VRAM） |
| Python | 3.12（venv 位于 `.venv/`） |
| 包管理 | uv |
| Checkpoint | `/home/thor/pi05_pytorch/model.safetensors` |

---

## 一、环境准备（首次运行必做）

### 1. 安装正确的 transformers 版本

模型代码依赖一个打了补丁的 `transformers==4.53.2`，默认安装的版本不兼容。

```bash
cd /home/thor/striding/openpi

# 降级 transformers
uv pip install --python .venv/bin/python transformers==4.53.2

# 拷贝补丁文件（注意路径用 python3.12，不是 3.11）
cp -r src/openpi/models_pytorch/transformers_replace/* \
      .venv/lib/python3.12/site-packages/transformers/
```

> **原因**：`pi0_pytorch.py` 在初始化时会调用
> `transformers.models.siglip.check.check_whether_transformers_replace_is_installed_correctly()`
> 验证版本，不满足直接报错退出。

### 2. 验证安装

```bash
.venv/bin/python -c "
from transformers.models.siglip import check
print(check.check_whether_transformers_replace_is_installed_correctly())
"
# 输出 True 即正常
```

---

## 二、运行 Profiling

### 基础用法

```bash
.venv/bin/python scripts/profile_pi05.py \
    --checkpoint /home/thor/pi05_pytorch/model.safetensors
```

### 完整参数

```bash
.venv/bin/python scripts/profile_pi05.py \
    --checkpoint /home/thor/pi05_pytorch/model.safetensors \
    --dtype      bfloat16   # bfloat16 / float16 / float32
    --batch-size 1          # batch size
    --num-steps  10         # denoising steps
    --num-warmup 3          # warmup 轮数（不计入统计）
    --num-runs   20         # 正式计时轮数
    --trace                 # 可选：导出 Chrome 火焰图到 ~/pi05_profile_trace.json
```

### 推荐运行命令

```bash
.venv/bin/python scripts/profile_pi05.py \
    --checkpoint /home/thor/pi05_pytorch/model.safetensors \
    --num-warmup 3 --num-runs 20
```

---

## 三、输出说明

```
======================================================================
  π₀.₅ Profiling — NVIDIA Thor
======================================================================
  Checkpoint    : /home/thor/pi05_pytorch/model.safetensors
  Dtype         : bfloat16
  Batch size    : 1
  Denoise steps : 10
  Warmup / Runs : 3 / 20
  Total VRAM    : 125772 MB
======================================================================

[1/4] Loading model...        ← 模型加载时间、参数量、显存占用
[2/4] Warmup (3 runs)...      ← warmup 延迟（含 KV cache 初始化，通常比正式跑慢 2x）
[3/4] Timed runs (20)...      ← 每轮延迟 + 输出 shape
======================================================================
  RESULTS
======================================================================

  Latency (ms)            | denoise_steps=10
    Mean        271.7
    Median      267.8
    Std           5.9
    Min         267.2
    Max         280.0
    P95         278.8
    P99         279.8

  Throughput
    Infer/sec           3.68
    Control freq         3.7 Hz          ← 实时控制可达频率
    Per denoise         27.2 ms/step     ← 单步去噪耗时

  GPU Memory
    Model               7138 MB          ← 模型静态占用
    Peak (infer)        7261 MB          ← 推理峰值
    Total VRAM        125772 MB
    Headroom          118511 MB
    Utilization          5.8%
======================================================================
```

---

## 四、踩坑记录

### 坑 1：transformers 版本不对

**报错：**
```
ValueError: transformers_replace is not installed correctly.
Please install it with `uv pip install transformers==4.53.2` ...
```

**修复：** 见"一、环境准备"。

---

### 坑 2：图像键名不匹配

**报错：**
```
ValueError: images dict missing keys:
  expected ('base_0_rgb', 'left_wrist_0_rgb', 'right_wrist_0_rgb'),
  got ['cam_0', 'cam_1']
```

**原因：** `preprocessing_pytorch.py` 硬编码了三个相机名，dummy 数据必须使用这些键名。

**修复（脚本内已修正）：**
```python
IMAGE_KEYS = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")
```

---

### 坑 3：dtype 不匹配导致 matmul 报错

**报错：**
```
RuntimeError: mat1 and mat2 must have the same dtype,
  but got Float and BFloat16
```

**原因：** `action_in_proj` 在 checkpoint 中是 **float32**，是模型设计如此（保持精度）。
如果强制 `model.to(bfloat16)`，该层变成 bfloat16，而 `sample_noise` 生成的噪声始终是 float32，两者不匹配。

**修复：** 加载后只做 `.to(device)`，不改 dtype，保留 checkpoint 原始混合精度：
```python
# 错误写法
model = model.to(torch.bfloat16).to(device).eval()

# 正确写法
model = model.to(device).eval()
```

---

## 五、实测结果（Thor，batch=1，10 步去噪）

| 指标 | 数值 |
|------|------|
| 延迟（稳定） | ~267 ms |
| 延迟（均值） | ~272 ms |
| 控制频率 | ~3.7 Hz |
| 单步去噪 | ~27 ms |
| 模型显存 | 7138 MB |
| 推理峰值显存 | 7261 MB |
| 总显存 | 122 GB |
| 显存利用率 | ~5.8% |

---

## 六、可选：Chrome 火焰图

```bash
.venv/bin/python scripts/profile_pi05.py \
    --checkpoint /home/thor/pi05_pytorch/model.safetensors \
    --trace

# 输出到 /home/thor/pi05_profile_trace.json
# 打开方式：https://ui.perfetto.dev 上传该文件
```
