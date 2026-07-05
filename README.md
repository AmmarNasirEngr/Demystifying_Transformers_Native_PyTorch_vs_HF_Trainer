# Demystifying Transformers: Native PyTorch vs. Hugging Face Trainer for Text Classification

**Prepared by:** Ammar Nasir | AI Engineer

This repository compares manual PyTorch training with the high-level Hugging Face Trainer API, demonstrating fine-tuning of a DistilBERT model for text classification. It contrasts the granular control of manual implementations with the efficiency of automated training in terms of complexity, evaluation, and production deployment.


---

## 📌 Project Overview
This repository contains a comparative deep learning project that solves a real-world Natural Language Processing (NLP) task: **Spam vs. Ham text classification**. Using a pretrained **DistilBERT** model architecture fine-tuned on the official UC Irvine SMS Spam dataset, this project implements and benchmarks two completely distinct training pipelines: a low-level, manual **Native PyTorch loop** and a high-level, production-optimized **Hugging Face Trainer API**. 

By building both pipelines side-by-side, this project showcases deep low-level optimization knowledge alongside mastery of modern framework abstraction layers.

---

## 🎯 Key Objectives
* **Fine-Tuning Mastery:** Illustrate the complete pipeline required to adapt a large pre-trained transformer checkpoint to a specific downstream sequence classification task.
* **Architectural Comparison:** Contrast a manual PyTorch implementation against the Hugging Face `Trainer` wrapper to weigh the engineering trade-offs of **Control vs. Velocity**.
* **Comprehensive Evaluation:** Move beyond simple accuracy tracking by evaluating precision, recall, F1-scores, and confusion matrices to guarantee robustness on imbalanced data.

---

## 📊 Dataset & Preprocessing
* **Source:** `ucirvine/sms_spam` (Plain Text Configuration)
* **Splits:** 80% Training (4,459 samples) | 20% Validation (1,115 samples)
* **Tokenizer:** `distilbert-base-uncased`
* **Strategy:** Sequences padded and truncated to a strict maximum length of 128 tokens to guarantee tensor uniformity and GPU memory safety.

---

## ⚙️ Pipelines Compared

### 1. Manual Native PyTorch Loop
A low-level implementation where every engineering step is written manually.
* **Pros:** Complete control over gradient accumulation hooks, direct tracking of device memory, custom logging intervals, and zero dependencies on black-box wrappers.
* **Core Logic Handled:** 
  * Direct tensor format mapping (`.with_format("torch")`).
  * Custom `DataLoader` management and asynchronous batch fetching.
  * Manual hardware device synchronization (`inputs.to(device)`).
  * Step-by-step optimization: `zero_grad()`, `loss.backward()`, and `optimizer.step()`.

### 2. Hugging Face Trainer API
A high-level, automated wrapper built on elite production standards.
* **Pros:** Extreme velocity, automated mixed-precision parsing (`fp16`), native distributed training support, and out-of-the-box evaluation metrics.
* **Core Logic Handled:** Encapsulated loop configurations passed cleanly via `TrainingArguments`, automating hardware setup and metric aggregation hooks.

---

## 📈 Model Performance & Metrics

Both models were trained for a single epoch to cleanly benchmark optimization speeds and baseline convergence. Both systems successfully yielded nearly identical mathematical results, validating that the underlying work remains uniform across APIs.

### Performance Summary Table

| Metric | Manual PyTorch Loop | Hugging Face Trainer API |
| :--- | :--- | :--- |
| **Final Training Loss** | `0.0688` | `0.0362` (Last logged batch) |
| **Validation Loss** | *Not Available* | `0.0542` |
| **Final Test Accuracy** | *Not Available* | **`98.92%`** |

### Detailed Classification Report (HF Trainer)
Because spam datasets are highly imbalanced, tracking precise class breakdowns is vital:

```text
              precision    recall  f1-score   support

         Ham       0.99      1.00      0.99       966
        Spam       0.99      0.93      0.96       149

    accuracy                           0.99      1115
   macro avg       0.99      0.96      0.98      1115
weighted avg       0.99      0.99      0.99      1115
```
*(From Page 14 of the project logs)*

### Confusion Matrix Insights
* **True Negatives (Ham correctly caught):** 965 messages
* **False Positives (Safe text marked as Spam):** Only 1 message

---

## 🛠️ Key Engineering Takeaways
1. **The Shape Mismatch Gotcha:** Hugging Face model backends expect the target ground truth key to be named exactly `"labels"` (plural). Standard datasets often output `"label"` (singular). In the manual loop, this requires an active dictionary pop-and-replace hook to prevent the model from returning a `NoneType` loss.
2. **Environment Incompatibilities:** Google Colab environments can introduce subtle versioning dependency collisions (such as the `torchvision.io` `VideoReader` import failure). Forcing an environment namespace purge (`sys.modules.pop("torchvision")`) gracefully bypasses localized environment blocks without stalling the script.
3. **Abstraction Trade-offs:** While manual PyTorch offers total architectural transparency, the Hugging Face `Trainer` drastically streamlines optimization steps, cutting development code requirements while natively structuring multi-metric evaluation sheets.

---

## 🚀 How To Run This Notebook
1. Open a new instance in **Google Colab**.
2. Change your runtime type to use a hardware accelerator (**T4 GPU** or better).
3. Clone or copy the notebook cells in order.
4. Install dependencies directly inside the notebook:
   ```bash
   pip install transformers datasets accelerate evaluate scikit-learn seaborn -q
   ```
5. Run all cells to replicate the dual training steps and interactive custom string inference tests.
