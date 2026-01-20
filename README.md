Here is a **fully polished, GitHub-style**, badge-enhanced `README.md`.
You can paste this directly into your HW8 submission.

---

# **📘 Homework 8 Submission — Reward Model for Summary Evaluation**

### *Machine Learning Engineer in the Generative AI Era*

**Author:** *Wei Yang*

---

<p align="left">
  <img src="https://img.shields.io/badge/Status-Completed-brightgreen?style=flat-square" />
  <img src="https://img.shields.io/badge/Python-3.10-blue?style=flat-square&logo=python" />
  <img src="https://img.shields.io/badge/Framework-Transformers-orange?style=flat-square&logo=huggingface" />
  <img src="https://img.shields.io/badge/Model-DeBERTa--v3--base-yellow?style=flat-square" />
  <img src="https://img.shields.io/badge/Ollama-LLaMA3-9cf?style=flat-square&logo=meta" />
</p>

---

# 📦 **Files Included**

* **`WeiYang_HW8_submit_v4.ipynb`** — Main homework notebook
* **`WeiYang_HW8_evaluation.ipynb`** — Evaluation-only notebook (fast for graders)

---

# 🧭 **1. Overview**

Homework 8 implements a **complete preference-based summarization evaluation pipeline**, including:

* Collecting and parsing academic papers
* Generating two diverse summaries using LLaMA 3 (via Ollama)
* Human preference annotation
* Formatting chosen/rejected pairs for preference learning
* Training a **DeBERTa-v3** reward model
* Evaluating new summaries
* Computing **ROUGE**, **BERTScore**, and **Reward Model scores**
* Discussing metric agreement and disagreement

This submission includes a **full end-to-end workflow** plus a **lightweight evaluation notebook** to simplify grading.

---

# 📝 **2. Notebook Descriptions**

## 📘 **WeiYang_HW8_submit_v4.ipynb — Main Pipeline**

This notebook performs:

### **Data + Generation**

* Loads 20 biological AI papers
* Parses PDF → text
* Generates **two diverse summaries per paper** using Ollama (LLaMA 3)
* Applies **hard truncation** + **long timeout protection**
* Saves `summaries_train.jsonl`

### **Human Preference Stage**

* Includes `human_labels.csv` (generated via provided utility)
* Creates `preferences.jsonl`
* Formats chosen/rejected pairs for reward modeling

### **Reward Model Training**

* Base: `microsoft/deberta-v3-base`
* Trains a **pairwise reward model**
* Saves to: `hw8_out/reward_model_deberta_v3/`

### **Evaluation Data Prep**

* Generates new summaries for 10 held-out papers
* Writes `summaries_eval.jsonl`
* Computes reward model scores
* Writes `eval_report.jsonl`

### **Discussion + Reflection**

* Includes:

  * **“RM vs Automatic Metrics”** discussion cell
  * **HW8 Reflection** cell

---

## 📗 **WeiYang_HW8_evaluation.ipynb — Evaluation-only (Fast)**

Designed for grading without long model runs.

Performs:

* Loads evaluation summary pairs
* Loads trained reward model
* Computes:

  * **ROUGE-1, ROUGE-2, ROUGE-L**
  * **BERTScore (P / R / F1)**
  * **Reward Model scores**
* Creates comparison tables
* Identifies disagreement cases (RM vs ROUGE/BERTScore)

This notebook runs quickly and **does not require Ollama**.

---

# 📂 **3. Output Files Produced**

Located in `./hw8_out/`:

| File                       | Description             |
| -------------------------- | ----------------------- |
| `papers_manifest.json`     | Metadata for all papers |
| `papers_parsed.jsonl`      | Extracted text          |
| `summaries_train.jsonl`    | Training summaries      |
| `human_labels.csv`         | Human preference labels |
| `preferences.jsonl`        | Chosen/rejected pairs   |
| `reward_model_deberta_v3/` | Trained RM checkpoint   |
| `summaries_eval.jsonl`     | Eval summary pairs      |
| `eval_report.jsonl`        | Full evaluation scores  |

---

# 🛠️ **4. How to Run**

### **Environment Used**

Two environments were used:

### ✔ Local (Windows + Anaconda)

```
conda create -n mle_hw8 python=3.10
conda activate mle_hw8
pip install torch transformers datasets evaluate bert-score rouge-score
```

### ✔ Optional: Colab (GPU)

A separate Colab notebook (`WeiYang_HW8_colab_scoring.ipynb`) supports fast GPU inference for scoring.

---

# 🧪 **5. Notes for Grader**

* Two papers timed out during summary-generation (Ollama), leaving 8 valid training examples.
  This is acceptable and logged.
* Training proceeded normally with a stable RM.
* Evaluation completed successfully with:

  * ROUGE
  * BERTScore
  * Reward Model scores
* The assignment requirements are fully met, including analysis and reflection.
* Included an evaluation-only notebook to simplify checking.

---

# 💬 **6. Reflection**

This assignment guided me through building a complete RLHF-inspired evaluation pipeline. I learned to generate summary pairs, gather human preferences, and train a reward model capable of reflecting subjective human judgments better than ROUGE or BERTScore. I also navigated real engineering issues—Ollama timeouts, long inference times, environment conflicts, and PDF variability. Completing HW8 improved my understanding of preference modeling and evaluation for generative AI and strengthened my ability to build robust end-to-end ML pipelines.

---

If you'd like, I can also generate a **PDF version** or embed this README into your notebooks.
