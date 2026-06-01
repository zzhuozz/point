# Point

本仓库是课程大项目“基于 Molmo2-8B 的多模态视觉指向定位模型微调与强化学习优化”的源码与报告整理。

项目目标是让视觉语言模型在输入图像和自然语言描述后，输出目标对象在图像中的点坐标。模型输出采用 Molmo 原生的 `<points coords="...">` 格式，并通过目标 mask 判断预测点是否落在正确区域内。

## 主要文件

| 文件 | 说明 |
| --- | --- |
| `model_sft.py` | Molmo2-8B 监督微调训练脚本 |
| `molmo_evaluator.py` | 模型推理、点坐标解析和 mask 评测脚本 |
| `rl.py` | 基于奖励的强化学习优化脚本 |
| `molmo_sft_train.jsonl` | SFT 训练数据 |
| `molmo_sft_test.jsonl` | SFT 测试数据 |
| `ppo.json` | 强化学习后评测结果统计 |
| `技术报告.md` | 课程技术报告 |

## 示例数据

完整图像和 mask 数据体积较大，因此仓库中只保留每个类别前 10 个带 mask 的示例样本。示例数据仍放在原始目录结构下：

```text
images/
  affordable/
  counting/
  reasoning/
  spatial/
  steerable/
masks/
  affordable/
  counting/
  reasoning/
  spatial/
  steerable/
```

完整数据集、训练 checkpoint 和本地模型文件未上传到仓库。

## 项目流程

```text
图像 + 文本指令
    ↓
构造 Molmo 点坐标训练目标
    ↓
监督微调 SFT
    ↓
模型输出点坐标
    ↓
基于 mask 的定位评测
    ↓
强化学习奖励优化
```

