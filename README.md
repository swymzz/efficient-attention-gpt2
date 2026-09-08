# Efficient Attention Mechanisms in GPT-2 🧠

![PyTorch](https://img.shields.io/badge/PyTorch-%23EE4C2C.svg?style=for-the-badge&logo=PyTorch&logoColor=white)
![Jupyter Notebook](https://img.shields.io/badge/jupyter-%23FA0F00.svg?style=for-the-badge&logo=jupyter&logoColor=white)
![Python](https://img.shields.io/badge/python-3670A0?style=for-the-badge&logo=python&logoColor=ffdd54)

This project analyzes and demonstrates how **Attention Mechanisms** in transformer models like GPT-2 can be optimized for vastly superior computational efficiency.

## 📌 Problem Statement
Traditional self-attention in transformers has a **quadratic time and memory complexity $O(N^2)$**, meaning every token attends to every other token. This becomes incredibly computationally expensive for long sequence lengths (e.g., analyzing entire books or large codebases).

To address this bottleneck, this project explores, implements, and benchmarks three architectures:
1. **Standard Full Self-Attention** (The dense baseline)
2. **Sliding Window Attention** (Local context)
3. **Sparse Attention (Top-k)** (Global context)

## 🏗️ Architecture Comparison

```mermaid
graph TD
    subgraph 1. Full Self-Attention
    F1[Token A] --- F2[Token B]
    F1 --- F3[Token C]
    F1 --- F4[Token D]
    F2 --- F3
    F2 --- F4
    F3 --- F4
    end

    subgraph 2. Sliding Window Attention
    S1[Token A] --- S2[Token B]
    S2 --- S3[Token C]
    S3 --- S4[Token D]
    end

    subgraph 3. Sparse Attention
    SP1[Token A] --- SP3[Token C]
    SP2[Token B] --- SP4[Token D]
    end

    style F1 fill:#ff9999
    style S1 fill:#99ff99
    style SP1 fill:#99ccff
```

## 📊 Key Insights & Benchmarks

### 1. Full Self-Attention (Baseline)
- Computes attention across the entire sequence densely.
- **Pros**: Perfect global and local context.
- **Cons**: Severe memory constraints due to $O(N^2)$ scaling.

### 2. Sliding Window Attention
- Restricts attention strictly to $W$ nearby tokens.
- **Pros**: Reduces complexity to $O(N \times W)$. Extremely fast.
- **Cons**: Fails on tasks requiring long-range dependencies (e.g., answering questions about the beginning of a document based on the end).

### 3. Sparse Attention (Top-k)
- Selects only the top $K$ most important tokens to attend to globally.
- **Pros**: Maintains critical global connections while ignoring "noise" tokens. Improves efficiency heavily for massive contexts.
- **Cons**: Harder to optimize on parallel hardware. Can miss edge-case tokens if $K$ is too small.

## 💻 Running the Notebook

This project provides a comprehensive Jupyter Notebook demonstrating the math, PyTorch implementations, and visual benchmarking of these mechanisms.

### Setup locally:
```bash
git clone https://github.com/swymwrld/efficient-attention-gpt2.git
cd efficient-attention-gpt2

# Install dependencies
pip install torch matplotlib numpy jupyterlab

# Launch notebook
jupyter lab
```

### Run on Google Colab:
Simply upload `Sliding_Window_Attention_&_Sparse_Attention.ipynb` to Google Colab and run all cells!

---
*Analyzed and implemented by Swayam.*
