# RQ4 – Short-form and Long-form Question Answering

# Research Question

How does the performance of MAPPO differ between long-form and short-form answers?

# Overview

This extension investigates the generalisation of MMOA-RAG to datasets with different answer lengths and the suitability of its original reward function for long-form question answering.

We consider two main experiments:

- Cross-dataset evaluation: AmbigQA-trained SFT and PPO checkpoints evaluated on TriviaQA (9,955 questions) and ASQA (948 questions), without additional training.
- In-domain evaluation: SFT and PPO checkpoints trained directly on ASQA and evaluated on its development set.

# Notebooks

The `notebooks/` directory will contain four notebooks:

1. `IR2_1_Dataset_Analysis.ipynb` – Dataset statistics, answer length distributions, preprocessing and overlap analysis.
2. `IR2_2_Repository_Analysis.ipynb` – Analysis of the original implementation, prompts and reward function.
3. `IR2_3_Experimental_Design.ipynb` – Experimental configurations and preliminary analyses.
4. `IR2_4_Final_Evaluation.ipynb` – Final evaluation, ASQA-specific metrics, paired bootstrap analysis and visualisations.

# Main Results

| Training dataset | Evaluation dataset | SFT F1 | PPO F1 |
|---|---|---:|---:|
| AmbigQA | TriviaQA | 70.97 | 71.98 |
| AmbigQA | ASQA | 6.95 | 7.63 |
| ASQA | ASQA | 37.33 | 34.68 |

MAPPO slightly improves F1 in the cross-dataset evaluation, but generated answers on ASQA remain very short.

When trained directly on ASQA, MAPPO decreases F1, DR and average answer length compared with SFT.

# Limitations

- The effect of the length penalty has not been isolated through a controlled training experiment.
- Paired bootstrap analysis accounts for variability across evaluation questions, not across training runs.
- ASQA-specific metrics use a custom evaluation implementation with the original RoBERTa checkpoint. Exact equivalence with the official evaluation pipeline has not been established.

# Reproducibility

The notebooks document the analysis and evaluation workflow. Training and full-pipeline inference were performed on Snellius.

Model checkpoints, large retrieval indexes and dataset files are stored outside Git.

Further execution instructions and result files will be added to this directory.
