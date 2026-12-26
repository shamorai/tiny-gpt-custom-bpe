# 🧠 Tiny GPT from Scratch with Custom BPE Tokenizer

A decoder-only Transformer language model (**GPT architecture**) built completely from scratch in PyTorch, featuring an iterative tokenization evolution from basic Python and `SentencePiece` baselines to a **custom-trained Byte-Pair Encoding (BPE) tokenizer** optimized for low-VRAM GPU pretraining.

---

## 📋 Overview

This project implements the core components of a Large Language Model (LLM) pipeline without relying on high-level `transformers` model abstractions. Every stage—raw text collection, corpus cleaning, subword vocabulary construction, causal multi-head self-attention, residual pre-LayerNorm blocks, and weight tying—is organized cleanly for experimentation and learning.

---

## 🎯 Key Features

### 🔤 3-Stage Tokenization Evolution
- **Baseline Python Tokenizer:** Explored character- and word-level tokenization to benchmark sequence length inflation ($O(N^2)$ attention cost) vs. Out-of-Vocabulary (`<unk>`) bottlenecks.
- **SentencePiece Subword Baseline:** Trained a `SentencePiece` model (`tokenizer.model`, `tokenizer.vocab`) for whitespace-preserving subword segmentation and lossless detokenization.
- **Custom-Trained BPE Tokenizer:** Built and trained a frequency-driven Byte-Pair Encoding tokenizer (`subword_tokenizer.json`) on the cleaned corpus, eliminating `<unk>` tokens while keeping the vocabulary compact for memory-efficient embedding layers.

### 🏗️ Decoder-Only Transformer Architecture
- **Causal Multi-Head Self-Attention:** Masked scaled dot-product attention preventing future-token leakage during autoregressive next-token prediction.
- **Pre-LayerNorm & Residual Connections:** Stabilizes gradient flow during transformer block training.
- **Weight Tying:** Shares parameters between the Token Embedding matrix and the final LM Head projection (`vocab_size × d_model`), significantly reducing total parameter footprint.

### ⚡ Hardware-Aware Setup (4GB VRAM Optimized)
- **PyTorch CUDA Pipeline:** Configured and verified on an NVIDIA GeForce GTX 1650 (4GB VRAM) with PyTorch (`2.6.0+cu124`) inside a dedicated Python 3.12 virtual environment.

---

## 🏗️ Architecture & Pipeline Flow

```text
┌─────────────────────────────────────────────────────────────────────────┐
│                    Raw Training Text Corpus (corpus.txt)                │
└─────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                   Data Cleaning (data_collection.py)                    │
│                        ──► cleaned_corpus.txt                           │
└─────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│         Custom BPE Tokenizer (tokenizer_bpe_training.py)                │
│   • Iterative Pair Merges  • Compact Vocab  • subword_tokenizer.json    │
└─────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│               Token Embeddings + Positional Embeddings                  │
└─────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│             N × Causal Transformer Decoder Blocks (PyTorch)             │
│   ┌─────────────────────────────────────────────────────────────────┐   │
│   │ LayerNorm ──► Masked Multi-Head Self-Attention ──► Residual (+) │   │
│   │ LayerNorm ──► Position-wise FFN (GELU)         ──► Residual (+) │   │
│   └─────────────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│             Weight-Tied LM Head ──► Next-Token Logits / Top-k           │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 📦 Project Structure

```text
tiny-gpt-custom-bpe/
├── adding tokenizer/                  # SentencePiece & Early Tokenization Experiments
│   ├── TinyGPT_tokenizer.py           # Tokenization implementation script
│   ├── corpus.txt                     # Raw training corpus
│   ├── tokenizer.model                # Trained SentencePiece model
│   ├── tokenizer.vocab                # SentencePiece vocabulary table
│   └── transformer_blocks.py          # Transformer decoder block reference
│
├── tokenizer/                         # Data Cleaning & Custom BPE Assets
│   ├── data_collection.py             # Raw text collection & preprocessing
│   ├── corpus.txt                     # Raw text dataset
│   ├── cleaned_corpus.txt             # Cleaned & normalized corpus
│   └── subword_tokenizer.json         # Trained custom BPE tokenizer JSON
│
├── transformer_blocks.py              # Core PyTorch Transformer Blocks
├── tokenizer_bpe_training.py          # Custom BPE tokenizer training script
├── demo.py                            # Quick GPU/PyTorch verification & demo script
├── .gitignore                         # Ignores .venv, __pycache__, checkpoints
└── README.md                          # Project documentation
```

---

## 📖 Quick Start

```bash
# Clone the repository
git clone [https://github.com/shamorai/tiny-gpt-custom-bpe.git](https://github.com/shamorai/tiny-gpt-custom-bpe.git)
cd tiny-gpt-custom-bpe

# Create virtual environment and install dependencies
uv venv
.venv\Scripts\activate
uv pip install torch sentencepiece tokenizers beautifulsoup4 numpy tqdm

# 1. Verify PyTorch & CUDA setup
python demo.py

# 2. Collect and clean training corpus
python tokenizer/data_collection.py

# 3. Train custom BPE tokenizer
python tokenizer_bpe_training.py
```

---
## 📚 Technology Stack

| Component | Technology | Role |
| :--- | :--- | :--- |
| **Deep Learning** | PyTorch (CUDA 12.4) | Tensor ops, autograd, attention blocks, and Transformer layers |
| **Tokenization** | Custom BPE (`tokenizers`), `SentencePiece` | Subword vocabulary training, merge rules, and encoding/decoding |
| **Data Prep** | Python, BeautifulSoup4 | Corpus collection, normalization, and text cleaning |

---

## 💬 Author & Contact

**Dev Upadhyay**  
AI/ML Engineer  
- 🐙 GitHub: [@shamorai](https://github.com/shamorai)
