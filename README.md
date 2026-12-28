# CharGPT

一个基于 PyTorch 实现的轻量级字符级 GPT 语言模型，旨在复现 Karpathy 的 [minGPT](https://github.com/karpathy/minGPT) 项目中的 CharGPT。

## 项目介绍

本项目使用 Shakespeare（莎士比亚）文本数据集进行训练，实现了一个字符级语言模型（Character-level Language Model）。

模型能够根据用户输入的 Prompt，逐字符预测并生成后续文本。

项目以轻量化和易于理解为目标，主要用于学习 GPT 模型的基本结构、训练流程以及文本生成原理。

## 项目特点

1. **字符级语言模型**：基于字符级 Tokenization，根据用户输入的 Prompt 进行逐字符续写。

2. **训练数据集**：使用 Shakespeare（莎士比亚）文本数据集进行模型训练。

3. **复现目标**：复现 Karpathy 的 minGPT 项目中的 CharGPT。

4. **轻量级设计**：模型结构和训练流程较为简单，方便学习、阅读和独立复现。

5. **核心模块**：
   - `chargpt.py`：项目训练入口，负责配置管理、数据集构建及训练流程启动。
   - `model.py`：GPT 模型结构的定义。
   - `trainer.py`：模型训练流程及优化器管理。

6. **支持自定义训练数据**：可以将 `data/input.txt` 替换为自己喜欢的英文文本数据集，训练属于自己的字符级语言模型。

7. **TensorBoard 可视化**：使用 TensorBoard 记录训练过程中 Loss 的变化趋势。

   启动 TensorBoard：

   ```bash
   tensorboard --logdir=./out/logs
   ```

   然后在浏览器中访问 `http://localhost:6006` 查看训练曲线。

8. **轻量级推理 Demo**：提供 `demo.py`，支持在终端输入 Prompt 和生成长度，直接查看模型生成结果。

9. **模型权重保存**：训练完成后，模型权重保存在 `out/newest_model.pt`，可以通过 Demo 加载训练好的模型进行推理。

10. **环境依赖**：项目依赖已整理在 `requirements.txt` 中，运行前请先安装相关依赖。

## 环境配置

克隆项目后，进入项目根目录，安装依赖：

```bash
pip install -r requirements.txt
```

## 运行训练

```bash
python chargpt.py
```

根据终端提示选择模型初始化方式：

- `scratch`：从头开始训练。
- `resume`：加载已有模型权重继续训练。

## 运行 Demo

训练完成后，在项目根目录运行：

```bash
python demo.py
```

根据终端提示输入 Prompt 和最大生成 Token 数量，即可查看模型生成的文本。

## TensorBoard

查看训练过程中的 Loss 变化：

```bash
tensorboard --logdir=./out/logs
```

浏览器访问：

```text
http://localhost:6006
```

## 项目结构

```text
Reproduction_CharGPT/
│
├── data/
│   └── input.txt
│
├── out/
│   ├── logs/
│   ├── newest_model.pt
│   ├── args.txt
│   └── config.json
│
├── chargpt.py
├── model.py
├── trainer.py
├── utils.py
├── demo.py
├── main.py
├── requirements.txt
└── README.md
```

## Reference

- [Andrej Karpathy - minGPT](https://github.com/karpathy/minGPT)

