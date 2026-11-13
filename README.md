# Qwen2.5-VL 驾驶动作 LoRA 微调与配对开环评测

## 项目概述

本项目将 Qwen2.5-VL 微调为高层驾驶动作预测器：模型读取前方画面、当前车速和导航指令，输出下一步的方向与速度意图。它不直接输出轨迹或控制量，而是为后续控制器提供结构化的高层动作。

![LoRA 微调前后的动作预测结果](reports/showcase/assets/lora-paired-open-loop-results.svg)

## 当前结果

在 `1,509` 个未参与训练或选模的冻结测试输入上，LoRA 将动作预测 Macro-F1 从 **28.98%** 提升到 **72.80%**，提高 **43.81 个百分点**；方向和速度同时预测正确的比例从 **26.71%** 提升到 **66.53%**。

| 指标 | 未微调 Qwen | LoRA | 变化 |
|---|---:|---:|---:|
| 动作预测 Macro-F1 | 28.98% | **72.80%** | **+43.81 pp** |
| 方向与速度同时正确 | 26.71% | **66.53%** | **+39.83 pp** |
| 严格可解析输出 | 1,509 / 1,509 | 1,509 / 1,509 | 100% / 100% |

这是离线高层动作预测结果。LoRA 闭环评测尚未启动，因此这里不声称路线完成率、Driving Score、安全性或真实道路能力。

## 仓库内容

- `src/vlm_closed_loop_driving/training/`：LoRA 正式训练的 checkpoint 合约和训练入口；
- `src/vlm_closed_loop_driving/evaluation/`：Q50 严格解析、validation-only checkpoint 选择和 B0/LoRA 配对开环评分器；
- `configs/`：LoRA 训练模板与上游版本锁定；
- `tests/`：无需模型、数据或 GPU 的合成单元测试；
- `reports/showcase/`：结果图、项目展示页、技术说明和机器可读指标。

## 快速开始

核心合约与评分器仅依赖 Python 标准库；训练入口还需要按 `configs/versions.yaml` 安装相应的 LLaMA-Factory、Transformers 和硬件运行环境。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m unittest discover -s tests -p "test_*.py" -v
python -m vlm_closed_loop_driving.evaluation.q50_scoring --help
```

要运行 LoRA 训练，请将 `configs/qwen25vl_lora_s1.yaml` 复制到本地工作目录，替换其中的 `__MODEL_PATH__`、`__DATASET_DIR__`、`__MEDIA_DIR__` 和 `__OUTPUT_DIR__`，再通过 LLaMA-Factory 调用 `vlm_closed_loop_driving.training.formal_train`。训练入口会强制四个预注册 checkpoint：`991`、`1981`、`2971`、`3961`。

## 方法与结果

[项目展示页](reports/showcase/portfolio.md) 适合快速了解任务与结果；[技术说明](reports/showcase/technical_report.md) 说明数据、训练、validation 选模和配对测试的边界；[机器可读指标](reports/showcase/lora_paired_open_loop_summary.json) 提供精确数值。

## 上游依赖与公开边界

本仓库不包含 Qwen 权重、LoRA adapter、原始驾驶数据、CARLA 资产，也不复制 Bench2Drive、Bench2Drive-VL 或 LLaMA-Factory 的上游源码。使用这些依赖时，请分别遵守其许可证和访问规则。固定版本见 `configs/versions.yaml`。

本项目基于 [CARLA](https://github.com/carla-simulator/carla)、[Bench2Drive](https://github.com/Thinklab-SJTU/Bench2Drive)、[Bench2Drive-VL](https://github.com/Thinklab-SJTU/Bench2Drive-VL)、[Qwen2.5-VL-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct) 与 [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory)。

## License

本仓库中自有代码与文档采用 [MIT License](LICENSE)。第三方模型、数据、模拟器和上游项目不随本仓库授权，详见 [NOTICE.md](NOTICE.md)。
