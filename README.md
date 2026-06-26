# Retrieval-Augmented Generation with a Decoder-Only Generator

Team NLP project at **Masaryk University, Faculty of Informatics**.

This repository implements an end-to-end **Retrieval-Augmented Generation (RAG)** pipeline inspired by [Lewis et al. (2020)](https://arxiv.org/abs/2005.11401), but adapted for modern hardware constraints: a **decoder-only Qwen2.5** generator instead of BART, plus simplified **RAG-Sequence / RAG-Token** training variants that make joint retriever–generator fine-tuning feasible on a single GPU.

The full pipeline — FAISS index construction, DPR retrieval, training, and multi-task evaluation — lives in a single Jupyter notebook with saved outputs from our experiments.

#### Co-authors

Hugo Hežel (učo 569015) & Matej Vadovič (učo 567809)

## What this project does

RAG combines a **dense passage retriever** (non-parametric memory) with a **seq2seq generator** (parametric memory). Given a query, the system retrieves Wikipedia passages, builds a task-specific prompt, and generates an answer.

We reproduce the core ideas from the original paper and extend them in two ways:

1. **Decoder-only generator** — We swap BART for **Qwen2.5-1.5B-Instruct**, with dataset-tailored instruction prompts for open-domain QA, fact verification, and Jeopardy-style question generation.
2. **Approximate RAG variants** — Full document marginalization from the paper is computationally expensive. We implement:
   - **RAG-Sequence (approx):** train on the **top-1** retrieved passage only
   - **RAG-Token (approx):** **concatenate top-K** passages into one context and let the transformer attend implicitly

The notebook covers three stages:

| Stage | Description |
|-------|-------------|
| **Build dense index** | Encode Wikipedia passages with a DPR context encoder; store vectors in a **FAISS** index |
| **Train RAG** | Jointly fine-tune the DPR query encoder and Qwen generator via `RAGTrainer` |
| **Evaluate** | Open-domain QA, fact verification (FEVER), and Jeopardy question generation (SearchQA) |

![RAG pipeline architecture](diagram.png)

## Results

All metrics are on held-out test/validation splits after fine-tuning (baseline = untrained Qwen2.5 with the same retrieval pipeline). Exact Match uses SQuAD-style normalization where noted.

### Open-domain QA — TriviaQA (2 000 samples)

| Metric | Qwen (baseline) | Qwen (trained) |
|--------|-----------------|----------------|
| ROUGE-L | 15.5 | **25.0** |
| BLEU | 2.3 | **6.3** |
| Exact Match | 9.1 | **20.9** |

### Open-domain QA — Natural Questions (2 000 samples)

| Metric | Qwen (baseline) | Qwen (trained) |
|--------|-----------------|----------------|
| ROUGE-L | 5.3 | **15.4** |
| BLEU | 2.3 | **16.8** |
| Exact Match | 0.0 | **8.7** |

### Fact verification — FEVER-3 (2 000 samples)

| Metric | Qwen (baseline) | Qwen (trained) |
|--------|-----------------|----------------|
| Accuracy | 0.1 | **69.2** |

### Jeopardy question generation — SearchQA (2 000 samples)

| Metric | Qwen (baseline) | Qwen (trained) |
|--------|-----------------|----------------|
| ROUGE-L | 7.3 | **12.3** |
| BLEU | 6.4 | **14.8** |

Fine-tuning consistently improves over the baseline, especially on tasks where the untrained instruct model refuses to answer from context. We did not reach the original BART-based RAG numbers — mainly due to a smaller FAISS index and limited GPU time. See `PA164_group_C-1.pdf` for the full presentation and qualitative examples.

**Trained checkpoints and evaluation logs:** [Google Drive](https://drive.google.com/drive/u/1/folders/1Y23tKZbC2KcRuiLxkx7SZI-EZS7Fdkpa)

## Computational requirements

This is **not** a lightweight demo.

| Resource | Requirement |
|----------|-------------|
| **GPU** | CUDA GPU with **~32–35 GB VRAM** recommended for full fine-tuning of Qwen2.5-1.5B + trainable DPR query encoder |
| **RAM / CPU** | Substantial host memory for loading and searching the FAISS index; index build and retrieval are CPU-bound |
| **Disk** | Several GB for datasets, passage store, and model checkpoints |
| **FAISS index** | Original RAG paper uses **~21 M** Wikipedia passages; we used **250 000** passages in full experiments |
| **Runtime** | Index construction, multi-epoch training per task, and evaluation on thousands of samples each take hours on a single GPU |

Training was run on GPU-equipped cloud / lab machines (Google Colab with Drive storage for large artifacts). Re-running everything from scratch without the pre-built index or saved checkpoints is feasible but time-consuming.

## Quick start

From the repository root:

```bash
pip install -r requirements.txt
jupyter notebook rag_project.ipynb
```

1. Open `rag_project.ipynb` and run cells sequentially.
2. Set `connect_to_drive = True` in the storage config cell if you use Google Colab and want to mount Drive for the FAISS index and checkpoints.
3. For a local smoke test, keep `base_storage_path = "data"` and use the smaller index settings already in the notebook.

The notebook includes saved training logs and evaluation outputs, so you can review the implementation and results without re-running full training.

## Project structure

```
.
├── README.md
├── requirements.txt
├── diagram.png              # Pipeline architecture
├── PA164_group_C-1.pdf      # Team presentation with results and design notes
└── rag_project.ipynb        # Full RAG pipeline (index → train → evaluate)
```

## Reference

```bibtex
@inproceedings{lewis2020retrieval,
  title={Retrieval-Augmented Generation for Knowledge-Intensive {NLP} Tasks},
  author={Lewis, Patrick and Perez, Ethan and Piktus, Aleksandra and Petroni, Fabio and Karpukhin, Vladimir and Goyal, Naman and K{\"u}ttler, Heinrich and Lewis, Mike and Yih, Wen-tau and Rockt{\"a}schel, Tim and others},
  booktitle={NeurIPS},
  year={2020}
}
```
