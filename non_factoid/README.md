# Non-Factoid RAG "Lost in the Middle" Study

This directory holds the primary **TREC 2024 RAG (`raggy-dev`) non-factoid Retrieval-Augmented Generation** positional-bias experiment evaluating `Qwen 2.5 7B Instruct` across `k=20`, `k=40`, and `k=60` contexts (10 placement conditions each) using AutoNuggetizer-style nugget recall (`gemma-4-31b-it` with `llama-3.3-70b-versatile` fallback).

## Key Documentation

- **[PIPELINE.md](PIPELINE.md)** — Complete 7-step architecture specification, prompts, and implementation notes.
- **[PROGRESS_LOG.md](PROGRESS_LOG.md)** — Execution log, design deviations (10-condition design, k=60 filtering from 119 to 100 clean queries), and summary statistics.
- **[results/reports/RESULTS_k60.md](results/reports/RESULTS_k60.md)** — Consolidated `k=60` evaluation table across all 10 conditions (100 cleaned queries).
- **[hf_dataset/](hf_dataset/)** — Parquet packaging, verification, and Hugging Face Hub upload scripts ([dataset on Hugging Face](https://huggingface.co/datasets/UnknownAR/lost-in-the-middle-nonfactoid-rag)).
