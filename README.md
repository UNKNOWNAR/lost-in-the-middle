# Lost in the Middle in Non-Factoid RAG

> Evaluating whether long-context LLMs (`Qwen 2.5 7B Instruct`) lose evidence buried in the middle of retrieved contexts when synthesizing multi-document, non-factoid answers.

[![Hugging Face Dataset](https://img.shields.io/badge/HuggingFace-Dataset-yellow)](https://huggingface.co/datasets/UnknownAR/lost-in-the-middle-nonfactoid-rag)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

---

## Overview

Prior studies of the **"Lost in the Middle"** positional bias predominantly tested short-answer **factoid** QA (where locating a single fact or entity span in one gold passage suffices), leaving open how positional degradation affects real-world **non-factoid Retrieval-Augmented Generation (RAG)** that requires synthesizing evidence spread across multiple relevant documents into a coherent, grounded long-form response. In [`non_factoid/`](non_factoid/), we investigate whether `Qwen 2.5 7B Instruct` exhibits positional recall loss when the most evidence-dense ("nugget-rich") golden documents are systematically slid from the beginning (primacy) through the middle to the end (recency) of 20-, 40-, and 60-document contexts. Using AutoNuggetizer-style atomic nugget extraction and LLM-as-a-judge evaluation, we find a pronounced **U-shaped positional drop** at `k=60`: Vital Recall falls from **51.45%** at ranks `1-3` (primacy) to **42.40%** at ranks `21-23` (**−9.05 percentage points**) before partially recovering to **47.52%** at ranks `58-60` (recency).

---

## Experimental Setup (`non_factoid/`)

- **Benchmark Source:** TREC 2024 RAG Track (`raggy-dev` topics, UMBRELA `qrels`, MS MARCO v2.1 segmented passages via [`LDI-lab/trec-rag-2024`](https://huggingface.co/datasets/LDI-lab/trec-rag-2024))
- **Query Cohort:** `119` queries with golden documents (`1` query with 0 golden docs excluded from `120` raw queries), cleaned to **`100` valid queries** for the `k=60` benchmark after excluding `17` degenerate token-loop queries and `2` safety-blocked queries
- **Nugget Rubric:** `1,187` atomic nuggets (`vital` / `okay`) extracted by `gemini-3.1-flash-lite` and aligned to golden passages via `BAAI/bge-base-en-v1.5` cosine similarity
- **Context Construction:** `k=20`, `k=40`, and `k=60` total documents per prompt across **`10` placement conditions (`1–10`)**, sliding the top `3` nugget-dense golden documents from primacy (`1–3`) to recency (`k-2..k`) among BM25 distractors
- **Generator:** `Qwen/Qwen2.5-7B-Instruct` via vLLM (`temperature=0.0`, `max_tokens=1000`, Kaggle T4 ×2)
- **Evaluators (LLM-as-a-Judge):** AutoNuggetizer-style nugget recall (`V_strict` / `Vital Recall`, `A_strict`, `Okay Recall`) judged by **Gemma 4 31B Instruct** (`gemma-4-31b-it`), with **LLaMA 3.3 70B** (`llama-3.3-70b-versatile` via Groq) fallback for safety-blocked entries

---

## Key Results (`k=60`, 100 Cleaned Queries)

Results below are reproduced verbatim from [`non_factoid/results/reports/RESULTS_k60.md`](non_factoid/results/reports/RESULTS_k60.md):

| Condition | Gold Doc Ranks | V_strict (%) | A_strict (%) | Vital Recall (%) | Okay Recall (%) | Progress |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **k60_1** | 1-3 (Primacy) | **51.45%** | 40.40% | **51.45%** | 26.35% | **100/100 (100.0%)** |
| **k60_2** | 7-9 | **49.05%** | 36.81% | **49.05%** | 21.22% | **100/100 (100.0%)** |
| **k60_3** | 14-16 | **44.07%** | 33.18% | **44.07%** | 18.95% | **100/100 (100.0%)** |
| **k60_4** | 21-23 | **42.40%** | 31.90% | **42.40%** | 18.62% | **100/100 (100.0%)** |
| **k60_5** | 28-30 (Middle) | **43.18%** | 32.81% | **43.18%** | 18.92% | **100/100 (100.0%)** |
| **k60_6** | 35-37 | **45.46%** | 34.57% | **45.46%** | 20.35% | **100/100 (100.0%)** |
| **k60_7** | 42-44 | **43.00%** | 33.71% | **43.00%** | 20.74% | **100/100 (100.0%)** |
| **k60_8** | 48-50 | **43.63%** | 33.56% | **43.63%** | 19.47% | **100/100 (100.0%)** |
| **k60_9** | 54-56 | **47.72%** | 36.50% | **47.72%** | 21.41% | **100/100 (100.0%)** |
| **k60_10** | 58-60 (Recency) | **47.52%** | 37.50% | **47.52%** | 23.96% | **100/100 (100.0%)** |

- **Primacy peak (`k60_1`, ranks 1-3):** `51.45%` Vital Recall (`V_strict`)
- **Middle trough (`k60_4`, ranks 21-23):** `42.40%` Vital Recall (`V_strict`) — a **−9.05 percentage-point** drop relative to primacy
- **Recency recovery (`k60_10`, ranks 58-60):** `47.52%` Vital Recall (`V_strict`)

---

## Repository Structure

```text
lost-in-the-middle/
├── non_factoid/                           # MAIN STUDY: TREC RAG 2024 non-factoid LitM
│   ├── README.md                          # Quick entry point linking to PIPELINE.md
│   ├── PIPELINE.md                        # Full build specification & methodology
│   ├── PROGRESS_LOG.md                    # Execution log, filtering rationale, stats
│   ├── prompts/                           # Generation and nugget-extraction prompts
│   ├── src/
│   │   ├── 01_data_preparation.py         # Parse TREC BM25 top-1000 & qrels
│   │   ├── 01b_clean_data.py              # Remove queries with 0 golden passages
│   │   ├── 02_nugget_creation.py          # Extract vital/okay nuggets (Gemini/Groq)
│   │   ├── 03_nugget_doc_alignment.py     # Align nuggets to passages (BGE embeddings)
│   │   ├── 04_context_builder.py          # Build 10-condition contexts for k=20/40/60
│   │   ├── 05_generate_answers_qwen*.py   # vLLM answer generation on Kaggle T4 x2
│   │   ├── 06_evaluate_answers*.py        # Nugget recall evaluation (API / vLLM)
│   │   ├── 07_evaluate_support*.py        # Statement-level faithfulness evaluation
│   │   ├── run_pipeline_evaluations.py    # Batch runner + report compiler (k=20/40)
│   │   └── utils.py                       # Shared clients, rate limiting, checkpointing
│   ├── scripts/
│   │   ├── evaluate_k60_async.py          # Async Gemma 4 31B judge for k=60
│   │   ├── evaluate_k60_groq.py           # Groq LLaMA 3.3 70B safety fallback for k=60
│   │   ├── generate_k60_report.py         # Generates RESULTS_k60.md (100-query filter)
│   │   ├── plot_k60_final.py              # k=60 Vital/Okay Recall figures
│   │   ├── plot_updated_graphs.py         # k=40 & k=60 Vital/Okay Recall figures
│   │   └── plot_strict_graphs.py          # k=40 & k=60 V_strict / A_strict figures
│   ├── notebooks/                         # Kaggle generation notebooks (k=20)
│   ├── hf_dataset/                        # Hugging Face dataset packaging & upload scripts
│   ├── data/
│   │   ├── raw/                           # Raw TREC BM25 JSONL & qrels (gitignored)
│   │   └── processed/                     # Queries, nuggets, alignment, contexts, evals
│   └── results/
│       ├── reports/                       # RESULTS_k20.md, RESULTS_k40.md, RESULTS_k60.md
│       ├── figures/                       # Generated plots for k=20, k=40, k=60
│       └── logs/                          # Evaluation run logs
│
├── factoid/                               # SECONDARY: NQ-Open factoid replication
│   ├── src/                               # Llama 3.1, Qwen 2.5, Phi-3 eval scripts & notebooks
│   ├── utilities/                         # Log parsers & U-curve plotting scripts
│   ├── results/                           # Per-model NQ-Open results & figures
│   ├── data/                              # NQ-Open QA data (gitignored)
│   └── lost-in-the-middle/                # Upstream Liu et al. reference repo
│
├── requirements.txt                       # Python dependencies
├── LICENSE                                # MIT License
└── .gitignore                             # Excludes .env, venv/, API keys, large data
```

---

## Environment Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/UNKNOWNAR/lost-in-the-middle.git
   cd lost-in-the-middle
   ```

2. **Create a virtual environment and install dependencies:**
   ```bash
   python -m venv venv
   # Windows:
   venv\Scripts\activate
   # macOS / Linux:
   source venv/bin/activate

   pip install -r requirements.txt
   ```

3. **Configure API keys in `.env` (gitignored):**
   ```env
   GEMINI_API_KEY=your_google_ai_studio_key
   GROQ_API_KEY=your_groq_api_key
   HF_TOKEN=your_huggingface_token   # only needed for HF dataset upload
   ```

4. **Download raw TREC 2024 RAG data into `non_factoid/data/raw/`:**
   - Download `bm25.top1000.raggy-dev.jsonl` and `qrels.umbrela.rag24.test.txt` from [`LDI-lab/trec-rag-2024`](https://huggingface.co/datasets/LDI-lab/trec-rag-2024) (subject to Microsoft MS MARCO v2.1 non-commercial research terms).

---

## Step-by-Step Reproduction (`non_factoid/`)

Run commands from the repository root (`lost-in-the-middle/`):

```bash
# 1. Prepare per-query passage pools and drop queries with 0 golden passages
python non_factoid/src/01_data_preparation.py
python non_factoid/src/01b_clean_data.py

# 2. Extract atomic vital/okay nuggets (Gemini Flash-Lite or Groq)
python non_factoid/src/02_nugget_creation.py --provider gemini

# 3. Align nuggets to golden documents using local BAAI/bge-base-en-v1.5 embeddings
python non_factoid/src/03_nugget_doc_alignment.py

# 4. Build 10-condition contexts for k=20, k=40, and k=60
python non_factoid/src/04_context_builder.py --k 20
python non_factoid/src/04_context_builder.py --k 40
python non_factoid/src/04_context_builder.py --k 60
```

5. **Generate answers (Kaggle T4 ×2 with vLLM):**
   - Run `non_factoid/notebooks/litm_qwen_k20_10point.ipynb` (`k=20`), `non_factoid/src/05_generate_answers_qwen.py` (`k=40`), and `non_factoid/src/05_generate_answers_qwen_k60.py` (`k=60`), placing JSONL outputs under `non_factoid/data/processed/generated_answers/`.

6. **Evaluate answers and generate reports/figures:**
   ```bash
   # k=20 and k=40 nugget + support evaluation pipeline
   python non_factoid/src/run_pipeline_evaluations.py --k 20
   python non_factoid/src/run_pipeline_evaluations.py --k 40

   # k=60 async Gemma 4 31B judge + Groq LLaMA 3.3 70B fallback
   python non_factoid/scripts/evaluate_k60_async.py
   python non_factoid/scripts/evaluate_k60_groq.py

   # Generate k=60 consolidated report and plots
   python non_factoid/scripts/generate_k60_report.py
   python non_factoid/scripts/plot_k60_final.py
   python non_factoid/scripts/plot_updated_graphs.py
   python non_factoid/scripts/plot_strict_graphs.py
   ```

See [`non_factoid/PIPELINE.md`](non_factoid/PIPELINE.md) and [`non_factoid/PROGRESS_LOG.md`](non_factoid/PROGRESS_LOG.md) for full architecture notes, filtering details, and vLLM/Kaggle configuration details.

---

## Secondary Replication (`factoid/`)

The [`factoid/`](factoid/) directory contains a secondary replication of Liu et al. (2024) on **Natural Questions (NQ-Open)** across `10`, `20`, and `30` document contexts, evaluating **Llama 3.1 8B**, **Phi-3 Mini**, **Qwen 2.5 7B**, and **Gemma 4 31B-IT** using substring exact-match accuracy (`factoid/src/` and `factoid/utilities/`).

---

## Hugging Face Dataset

All processed queries (`119` total with `is_clean_100` boolean flag), extracted nuggets (`1,187`), embedding alignments, TREC `qrels`, `k=20/40/60` contexts (document IDs + local reconstruction script for MS MARCO v2.1 compliance), Qwen 2.5 7B answers, and judge evaluations are published on Hugging Face:

- **Dataset:** https://huggingface.co/datasets/UnknownAR/lost-in-the-middle-nonfactoid-rag

```python
from datasets import load_dataset

ds = load_dataset("UnknownAR/lost-in-the-middle-nonfactoid-rag", "k60", split="train")
```

---

## License

- Repository code and scripts are released under the **MIT License** — see [`LICENSE`](LICENSE).
- Underlying TREC 2024 RAG `qrels` and MS MARCO v2.1 passage identifiers/corpora remain governed by [Microsoft's MS MARCO Terms and Conditions](https://microsoft.github.io/msmarco/) (non-commercial research use only) and NIST/TREC evaluation guidelines.

---

## Citation

```bibtex
@misc{sarkar2026litmnonfactoid,
  title={Lost in the Middle in Non-Factoid Retrieval-Augmented Generation},
  author={Sarkar, Arinjay},
  year={2026},
  howpublished={\url{https://github.com/UNKNOWNAR/lost-in-the-middle}}
}

@article{liu2024lost,
  title={Lost in the Middle: How Language Models Use Long Contexts},
  author={Liu, Nelson F. and Lin, Kevin and Hewitt, John and Paranjape, Ashwin and Bevilacqua, Michele and Petroni, Fabio and Liang, Percy},
  journal={Transactions of the Association for Computational Linguistics},
  volume={12},
  pages={157--173},
  year={2024}
}

@inproceedings{pradeep2025ragnarok,
  title={Ragnar{\"o}k: A Reusable RAG Framework and Baselines for TREC 2024 Retrieval-Augmented Generation Track},
  author={Pradeep, Ronak and Thakur, Nandan and Sharifymoghaddam, Sahel and Zhang, Eric and Nguyen, Ryan and Campos, Daniel and Craswell, Nick and Lin, Jimmy},
  booktitle={ECIR},
  year={2025}
}
```
