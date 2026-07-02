# Lost-in-the-Middle (LitM) Consolidated Evaluation Results (k=40)

This document summarizes the performance of **Qwen 2.5 7B Instruct** on the **119 Non-Factoid queries** across all 10 context placement conditions (k=40 total documents).

## Consolidated Metric Summary

Below is the consolidated performance table across all 10 conditions. The position of the 3 nugget-rich golden documents slides from the very beginning of the context window (Primacy) to the very end (Recency).

| Condition | Gold Doc Ranks | V_strict (%) | A_strict (%) | Vital Recall (%) | Okay Recall (%) | Support Score (%) | Hallucination Rate (%) | Mean Words | Median Words | Mode Words |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **k40_1** | 1-3 (Primacy) | **60.26%** | 47.79% | **60.26%** | 31.73% | **85.01%** | 9.24% | 438.2 | 435 | 376 |
| **k40_2** | 5-7 | **58.43%** | 44.92% | **58.43%** | 26.44% | **85.42%** | 8.7% | 430.5 | 434 | 503 |
| **k40_3** | 9-11 | **58.67%** | 43.42% | **58.67%** | 22.21% | **84.27%** | 10.26% | 440.5 | 430 | 470 |
| **k40_4** | 13-15 | **57.40%** | 45.05% | **57.40%** | 27.97% | **83.32%** | 10.95% | 436.6 | 440 | 362 |
| **k40_5** | 18-20 (Middle) | **56.71%** | 43.64% | **56.71%** | 26.36% | **84.3%** | 9.95% | 438.4 | 431 | 232 |
| **k40_6** | 22-24 (Middle) | **56.07%** | 42.80% | **56.07%** | 24.48% | **84.2%** | 10.37% | 436.4 | 430 | 437 |
| **k40_7** | 26-28 | **57.52%** | 44.51% | **57.52%** | 27.79% | **84.77%** | 10.36% | 442.6 | 445 | 494 |
| **k40_8** | 30-32 | **57.13%** | 44.17% | **57.13%** | 26.10% | **83.18%** | 11.58% | 443.7 | 450 | 450 |
| **k40_9** | 34-36 | **59.25%** | 46.02% | **59.25%** | 28.00% | **83.94%** | 10.3% | 443.7 | 439 | 332 |
| **k40_10** | 38-40 (Recency) | **56.52%** | 44.52% | **56.52%** | 27.78% | **83.32%** | 11.82% | 444.7 | 446 | 414 |

## Major Key Observations

1. **Lost-in-the-Middle Effect (U-Shape curve):**
   - Typically, Vital Recall is highest at the extreme ends of the prompt (Primacy and Recency) and lowest in the middle. We will examine if this pattern holds once the full run completes.
2. **Support Score vs Position:**
   - Evaluates if placing critical information in the middle causes the model to hallucinate more due to context neglect, or if it remains strictly faithful to the provided context.
3. **Word Count Consistency:**
   - Confirms that the model's verbosity remains stable across different prompt layouts, ensuring length bias does not skew the results.

---
> [!NOTE]
> All granular query-level evaluation logs are stored in:
> `litm_pipeline/data/processed/evaluations/`
