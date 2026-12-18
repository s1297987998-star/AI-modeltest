# 小说创作助手

> GitHub 公开仓库仅发布源代码和说明文档。`.env`、数据集、作品库、模型权重、实验报告与日志均保留在本地，不会上传；其中模型权重文件也超过 GitHub 普通文件大小限制。运行应用仍需自行准备本地模型资源并配置 API Key。真实语料的授权与来源要求请在使用前核实。

基于 **LongCat-2.5 大模型 + 本地 RBT3 小模型 + 用户编辑** 的小说辅助创作原型。大模型负责人物卡、大纲和章节生成；小模型负责题材校准概率、偏离诊断和反馈修订；用户负责调整设定、选择候选、编辑正文与保存作品。

## 1. 启动

在 PowerShell 中执行：

```powershell
Set-Location E:\modeltest
.\.venv\Scripts\python.exe -m streamlit run app.py
```

依赖见 `requirements.txt`。正常运行不需要 `.cache`，也不需要重新训练模型。

API Key 只由后端通过 `LONGCAT_API_KEY` 环境变量或项目 `.env` 读取。界面没有 API Key 输入框，不显示密钥，也不把它写入页面会话；后端未配置时，生成按钮禁用并显示通用提示。录屏、提交或分享项目时不要展示 `.env` 或环境变量值。

## 2. 当前功能

- 校园、悬疑、科幻、仙侠四类预设；默认校园示例为《同一本日记》，悬疑示例为《第三份证词》。
- 生成人物卡和五章大纲；大纲必须落实作品名、人物目标和五章事件，不另拟标题。
- 当前人物卡与大纲、本章目标、前文摘要、创作意见、目标字数共同参与章节生成。
- 每次生成三个候选，分别侧重人物对话、具体行动、场景细节与冲突。
- 小模型输出四类题材的校准概率；达到联动条件时，把诊断反馈给大模型定向重写。
- 只有修订稿的目标题材概率严格提高才采用；“采用”不等于“已经达标”，概率也不代表文学质量。
- 支持人工编辑、保存章节、载入继续创作、单章导出和删除确认。
- 作品库按作品名批量导出 ZIP：连续章节按章节号排序并拼成带标题的 UTF-8 TXT；不连续、重复或无法识别章节号的内容分别导出，避免错序和重名覆盖。

## 3. 大小模型联动

1. `core.chat` 调用 LongCat API，生成大纲或章节。
2. `core.predict` 使用当前三随机种子 RBT3 组合评分。
3. `core.should_revise` 判断最高倾向是否不是目标题材，或目标题材概率是否低于阈值。
4. `core.build_revision_prompt` 将偏离诊断、四类概率、题材规则和上一稿正文反馈给大模型。
5. `app.py` 对修订稿重新评分，只有目标概率提高才替换初稿。
6. 保存章节时，联动记录写入 `metadata.linkage`，便于回查初稿、修订稿和分数变化。

`core.predict(text)` 的默认模型就是当前组合；应用和测试也可以显式传入 `model_kind`。

## 4. 当前模型与保留原因

```text
models/
├─ creative_calibration.json             # 应用读取的温度、校准状态与指标说明
├─ rbt3_calib_boundary_ensemble/         # 当前组合入口，只含 ensemble.json
├─ rbt3_calib_boundary_ftg3/             # 成员，seed=42
├─ rbt3_calib_boundary_ftg3_s43/         # 成员，seed=43
├─ rbt3_calib_boundary_ftg3_s44/         # 成员，seed=44
├─ rbt3_genre/                           # “模型实验”页的真实小说训练候选模型
└─ rbt3_calib_bal/                       # 仅用于复现当前组合的继续训练起点
```

当前组合的三个成员等权平均。每个成员用重叠 token 窗口覆盖全文，按 `mean_windows(softmax(logits / T))` 计算概率；当前 T=1。`rbt3_calib_bal` 不被创作台加载，但保留它可以直接复现三个成员的继续微调，不必重新下载基础权重。

模型目录内的 `config.json`、权重、分词器和词表均为运行必需文件，不属于可删除的冗余配置。

## 5. 当前实验结论

### 小模型固定验收

- 新边界测试：当前组合 16/20，旧组合 11/20。
- 原真实小说：当前组合 60/68，旧组合 57/68；当前组合作品级为 7/7。
- 原生成章节：当前组合 38/44，旧组合 35/44。
- 大模型留出首稿：当前组合 14/16，与旧组合持平。
- 原校园背景悬疑失败样本已改判为悬疑，组合概率约为校园 0.453、悬疑 0.543。
- 仍有四条边界误判；新增真实仙侠验收由旧组合 30/30 降为 27/30，不能声称所有维度均改善。

详见 `reports/小模型边界增强训练报告.md` 和 `reports/boundary_comparison.json`。

### 大模型真实 API 联动对照

- 16 条留出设定，四种题材各四条；新旧实验使用相同的大模型首稿，新实验重新评分并实际生成修订稿。
- A 首稿 Top-1 和达标率均为 14/16，即 87.5%；目标题材平均概率为 0.773。
- 当前组合只触发两条科幻样本，两条反馈修订均因目标概率提高而被采用。
- 两条科幻概率分别由 0.282 提至 0.408、由 0.006 提至 0.080，但最高倾向仍都是悬疑，均未达到 0.50 阈值。
- 闭环最终目标平均概率升至 0.786，但 Top-1 和达标率都仍为 87.5%。
- 触发子集上，通用重写相对首稿平均变化为 -0.040，小模型反馈重写相对首稿为 +0.100，反馈重写相对通用重写为 +0.140。
- 触发样本仅两条，不能据此声称普遍有效，也不能把“2/2 采用”写成“2/2 修复”。

详见 `reports/大模型联动对照实验_新默认组合.md`；逐条正文与评分保存在 `data/large_model_eval_current.json`，汇总指标保存在 `reports/large_model_eval_current.json`。

## 6. 训练与复现

正常启动不需要执行本节。只有重新训练或重算实验时才运行。

当前成员从保留的 `rbt3_calib_bal` 继续微调：

```powershell
.\.venv\Scripts\python.exe train_calibrate.py --model rbt3 --extra-train calib_boundary_train_g3 --repeat-train 2 --tag _boundary_ftg3 --seed 42 --coverage sections --class-balanced-loss --init-from rbt3_calib_bal --learning-rate 1e-5 --epochs 2
.\.venv\Scripts\python.exe train_calibrate.py --model rbt3 --extra-train calib_boundary_train_g3 --repeat-train 2 --tag _boundary_ftg3_s43 --seed 43 --coverage sections --class-balanced-loss --init-from rbt3_calib_bal --learning-rate 1e-5 --epochs 2
.\.venv\Scripts\python.exe train_calibrate.py --model rbt3 --extra-train calib_boundary_train_g3 --repeat-train 2 --tag _boundary_ftg3_s44 --seed 44 --coverage sections --class-balanced-loss --init-from rbt3_calib_bal --learning-rate 1e-5 --epochs 2
.\.venv\Scripts\python.exe evaluate_boundary_models.py --models rbt3_calib_boundary_ftg3 rbt3_calib_boundary_ftg3_s43 rbt3_calib_boundary_ftg3_s44
.\.venv\Scripts\python.exe build_boundary_ensemble.py
```

训练会重新生成相应的模型、配置、日志和实验中间文件；这些不是应用日常运行的前置条件。

新默认组合的大模型报告可在不调用 API 的情况下从已保存正文重建：

```powershell
.\.venv\Scripts\python.exe evaluate_large_model.py --classifier rbt3_calib_boundary_ensemble --data "data/large_model_eval_current.json" --report-json "reports/large_model_eval_current.json" --report-md "reports/大模型联动对照实验_新默认组合.md" --workers 4 --reuse-base-from "data/large_model_eval.json" --compare-old-report "reports/large_model_eval.json" --report-only
```

## 7. 数据与成果

- `data/chapters.db`：用户作品库，属于实际成果，不能作为缓存删除。
- `data/calib_*.json`、`data/boundary_*.json`：当前训练、校准和边界验收集。
- `data/large_model_eval.json`：原大模型首稿及旧组合对照数据；当前回归测试和新实验复用仍需要。
- `data/large_model_eval_current.json`：当前组合的逐条首稿、修订正文和评分。
- `data/genre_novels*`、`data/licensed_*`：真实小说语料、来源与作品级划分。
- `data/licensed_sources/`：许可与来源说明。
- `reports/generated_*_review.csv`、`reports/boundary_review.json`：生成语料和边界语料的复核记录。

新增 40 章边界训练文本属于开发流程审阅，不是用户人工确认标签。真实作品和转录文本的许可、来源及地域限制以 `data/*_sources.json` 和 `data/licensed_sources/` 中的记录为准。

## 8. 保留的最终报告

```text
reports/
├─ 小模型边界增强训练报告.md
├─ 大模型联动对照实验_新默认组合.md
├─ campus_outline_validation.md
├─ boundary_comparison.json
├─ boundary_data.json
├─ boundary_review.json
├─ calibration_split.json
├─ genre_novels_split.json
├─ genre_novels_baseline_metrics.json
├─ genre_novels_rbt3_metrics_metrics.json
├─ licensed_dataset_split.json
├─ licensed_baseline_metrics.json
├─ large_model_eval.json
├─ large_model_eval_current.json
├─ generated_calibration_review.csv
├─ generated_train_review.csv
├─ evaluate_large_model_current.log
└─ test_backend_only_credentials.log
```

旧演示模型、弃用试验变体、中间 logits、重复训练日志和一次性补丁脚本已清理。若重新训练，相关过程文件会按脚本再次生成。

## 9. 测试与限制

运行完整回归：

```powershell
.\.venv\Scripts\python.exe -m unittest discover -p "test_*.py"
```

清理后完整回归为 **73 项全部通过**，日志为 `reports/test_backend_only_credentials.log`。另行验证了默认 `predict()`、后端密钥配置、真实小说候选模型加载，以及《登仙》第 1–5 章合并为一个 TXT 的导出结果。

大模型擅长长篇生成和自然语言交互，但存在耗时、随机性和题材主线偏离；小模型本地运行、可重复、能快速提供题材倾向，但只判断题材，不评价文学质量，也仍会误判跨界文本。本项目仍是课程原型，用户编辑、人工验收和更大规模独立数据验证仍然必要。
