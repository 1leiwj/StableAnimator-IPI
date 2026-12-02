# 修改与新增脚本审核说明（Gemini v2 — 已按审查意见逐条修正）

> **日期**：2026-12-02（v2）  
> **打包同步文件**：`StableAnimator-diag-sync-gemini.zip`（共 10 个文件：5 个修改文件 + 4 个新建 `*_gemini` 脚本 + 本文档）。  
> **命名约定**：所有新建脚本/文档均带 `gemini` 标识；所有已有文件的修改均保持历史默认行为不变。

---

## 一、针对上一轮 5 条审查意见的逐项修复

| 审查项 | 原缺陷 | v2 修复方式 | 对应文件 |
|---|---|---|---|
| **#1 单变量校验过松 & 残缺目录静默跳过** | `check_single_var_diff` 只忽略允许键、未验目标值是否真的变化；启动脚本见目录即跳过；评测脚本缺帧静默跳过。 | ① 启动脚本 `is_complete_run()` 校验 `inference_settings.json` + `a-6-3.mp4` + 连续 20 张非空 PNG，发现残缺目录直接 `exit 1` 报错；② 评测脚本强制校验每个请求组存在且为完整 20 张 `512×768` 非空 PNG，**严格断言目标值**（`p04`: `legacy_dec_train`；`p06`: `is_statue=True` 且 `face_source="disabled"`；`p01`: `pose_scale=1.0`）与**零非预期差异**，任一失败返回非零退出码。 | [eval_30008_diag_gemini.py](tools/eval_30008_diag_gemini.py)、[run_26k_single_var_diag_gemini.sh](tools/run_26k_single_var_diag_gemini.sh) |
| **#2 腕部评测未用置信度且静默吞错** | `Wholebody` 坐标未按 `score > 0.3` 过滤、直接取第 0 人、导入失败静默省略。 | 直接复用项目原有 `DWPose.retarget.detect_reference_pose()`（`body_area` 选主体 + `score > 0.3` 过滤）；默认不吞异常（仅显式 `--skip-dwpose` 时跳过）；同时输出原片校准、有效检出数，以及与 `26000_base` 共同检出帧上的**配对腕误差与左腕高度差**。 | [eval_30008_diag_gemini.py](tools/eval_30008_diag_gemini.py) |
| **#3 旧扫描/配对工具配置回归** | 新增 `driving_clip_preprocess="rgb"` 导致 `sweep_30006_inference.py` / `portrait_ipi_pairs.py` 报 `Settings differ from plan`。 | 在公共函数 `tools/sweep_30006_inference.py:config()` 中 `setdefault("driving_clip_preprocess", "rgb")`（`portrait_ipi_pairs.py` 与 `eval_30008_diag_gemini.py` 共用同一规范化语义），历史缺省与新版 `"rgb"` 完全等价。 | [sweep_30006_inference.py](tools/sweep_30006_inference.py) |
| **#4 `--disable_ipi` 缺启动入口与跨模式恢复防护** | `command_train_ipi_diaosu.sh` 未暴露无 IPI 模式；跨模式 resume 可能先触发 `load_state` 参数组不匹配。 | ① `command_train_ipi_diaosu.sh` 新增 `fresh20k_pose_only`（从官方权重启动）与 `resume_pose_only`（同模式续训），并支持 `MAX_TRAIN_STEPS` 便于先做短步烟雾验证；② `train_ipi_diaosunoshijian.py` 在每个 checkpoint 写入 `training_mode.json`，禁止 `--disable_ipi` 与 `--branch_checkpoint` 混用，并在 **`accelerator.load_state()` 之前**拦截 IPI ↔ PoseNet-only 跨模式恢复。 | [command_train_ipi_diaosu.sh](command_train_ipi_diaosu.sh)、[train_ipi_diaosunoshijian.py](train_ipi_diaosunoshijian.py) |
| **#5 `p04` 归因表述 & 历史袖下口径延续** | 文档称“逐字精确回放”过满；新 ROI 口径（`62%/6%`）与历史口径（`96%/44%`）不连续。 | ① 文档改为准确表述：“回放旧 DEC 训练的主要处理步骤（同时改变 `512×512` 缩放与标准化后双重灰度+`3×3`模糊，且推理为 FP16、训练为 BF16），改善只能先归因于该组合”；② 评测报告**同时输出历史连续口径**（缩放至 `192×288`、`x=132:147, y=140:185`、灰度 `>45`，本机复现 `Source=96.51%`、`26000_base=43.76%`、`f60→f79: 51.26%→34.52%`）并将新 ROI 保留为第二观察位。 | [eval_30008_diag_gemini.py](tools/eval_30008_diag_gemini.py)、本文档 |

---

## 二、文件清单（共 10 个，均已打包进 `StableAnimator-diag-sync-gemini.zip`）

| 类型 | 文件路径 | 摘要 |
|---|---|---|
| 修改 | `inference_latent_ar.py` | 新增 `--driving_clip_preprocess`（`rgb` / `legacy_dec_train` / `rgb_gray_blur3`，默认 `rgb`） |
| 修改 | `command_ipi_infer.sh` | 透传 `DRIVING_CLIP_PREPROCESS`（默认 `rgb`），Unix LF |
| 修改 | `tools/sweep_30006_inference.py` | `config()` 统一补齐历史缺省 `driving_clip_preprocess="rgb"` |
| 修改 | `train_ipi_diaosunoshijian.py` | 显式参数化 `--pose_scale`（默认 `3.0`）、`--train_noise_aug`（默认 `0.04`）、`--disable_ipi`（默认 `False`）；新增 `training_mode.json` 与 `load_state()` 前跨模式拦截 |
| 修改 | `command_train_ipi_diaosu.sh` | 新增 `fresh20k_pose_only` 与 `resume_pose_only` 入口，支持 `MAX_TRAIN_STEPS`，Unix LF |
| 新建 | `tools/audit_dec_data_gemini.py` | CPU 只读审计 DEC/REC/VEC 分辨率/宽高比、`faces/` mask 占比与 `30008` 核对 |
| 新建 | `tools/check_vae_noise_aug_gemini.py` | 同参考图 + 同份高斯噪声对比 `0 / 0.02 / 0.04` VAE 重建裁块与指标 |
| 新建 | `tools/run_26k_single_var_diag_gemini.sh` | `26000` 单变量启动脚本（完整性检查 + 残缺目录直接报错），Unix LF |
| 新建 | `tools/eval_30008_diag_gemini.py` | 严格单变量验收 + 复用 `detect_reference_pose`（`score > 0.3`）配对腕评测 + 历史/新双袖口 ROI |
| 新建 | `CHANGES_diag_sync_gemini.md` | 本审核说明文档 |

---

## 三、本机已跑过的自动验证

1. **语法编译**：6 个修改/新建 `.py` 文件全部通过 `python -m py_compile`。
2. **换行符检查**：`command_ipi_infer.sh`、`command_train_ipi_diaosu.sh`、`tools/run_26k_single_var_diag_gemini.sh` 全部为 Unix `LF`。
3. **单变量验收正反单测**：
   * `p01` 误传 `pose_scale=3.0` → **判失败**；
   * `p04` 误传 `rgb` → **判失败**；
   * `p06` `is_statue=True` 但 `face_source="detected"` → **判失败**；
   * `p01` 夹带 `seed=999` → **判失败**；
   * 合法的 `p04 / p06 / p01` → **均通过**；
   * 缺失请求目录时 CLI → **返回退出码 1**。
4. **旧工具兼容性单测**：`tools/sweep_30006_inference.py:config()` 对旧 manifest（无 `driving_clip_preprocess`）与新 manifest（`driving_clip_preprocess="rgb"`）输出完全一致。
5. **历史袖下口径复现**：`eval_30008_diag_gemini.py` 在本机 `Source` 与 `step26000` 上测得 `sleeve_hist_192x288_gt45` 分别为 `96.51%` 与 `43.76%`（`f60=51.26% → f79=34.52%`），与既有实验台账一致。

---

## 四、推荐执行顺序（服务器）

### 阶段 A：CPU 数据审计（无需先覆盖原训练/推理文件）
```bash
cd /gaojiawei/wjl/StableAnimator
python tools/audit_30008_training_sample.py
# 可单独先传 tools/audit_dec_data_gemini.py
python tools/audit_dec_data_gemini.py
```

### 阶段 B：同步整包并跑 `26000` 单变量推理诊断 + VAE 噪声检验
```bash
cd /gaojiawei/wjl/StableAnimator
git status
unzip -o StableAnimator-diag-sync-gemini.zip
chmod +x command_ipi_infer.sh command_train_ipi_diaosu.sh tools/run_26k_single_var_diag_gemini.sh

CUDA_VISIBLE_DEVICES=3 bash tools/run_26k_single_var_diag_gemini.sh all
python tools/eval_30008_diag_gemini.py

# P0-2 VAE 噪声检验
CUDA_VISIBLE_DEVICES=3 python tools/check_vae_noise_aug_gemini.py \
  --image basic_infer/ces/30008/images/frame_0.png --width 512 --height 512
```

### 阶段 C：P1-3 独立 PoseNet-only 基线四步冒烟验证（正式投算力前必跑）
```bash
# 1) 从官方权重启动并保存 checkpoint-2
CUDA_VISIBLE_DEVICES=0,1,2 MAX_TRAIN_STEPS=2 CHECKPOINTING_STEPS=2 \
  TRAIN_OUTPUT_DIR=./checkpoints/smoke_pose_only_gemini \
  bash command_train_ipi_diaosu.sh fresh20k_pose_only

# 2) 同模式恢复至 step 4（验证保存/恢复参数组一致）
CUDA_VISIBLE_DEVICES=0,1,2 MAX_TRAIN_STEPS=4 CHECKPOINTING_STEPS=2 \
  TRAIN_OUTPUT_DIR=./checkpoints/smoke_pose_only_gemini \
  bash command_train_ipi_diaosu.sh resume_pose_only

# 3) 用 checkpoint-4 配合 NO_IPI=1 推理出片验证
```
