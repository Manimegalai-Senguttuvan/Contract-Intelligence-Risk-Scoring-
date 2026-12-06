# Zaalima — Model Training, Evaluation & Risk Intelligence

## 1. Machine Learning Problem Formulation

In commercial legal review, individual clauses frequently contain multiple intersecting legal covenants. For example:
> *"Either party may terminate this Agreement for convenience without cause by providing thirty (30) days prior written notice."*

This single sentence implies:
1. **Termination For Convenience**
2. **Notice Period To Terminate Renewal**

Formulating this as multi-class classification using Softmax would force mutually exclusive probabilities summing to 1.0, suppressing secondary labels. 

Instead, Zaalima models this as **Multi-Label Sequence Classification**:
- For each contract clause chunk $x$, the model predicts a binary target vector $\mathbf{y} \in \{0, 1\}^K$, where $K = 41$ standardized CUAD legal categories.
- Each label $k \in \{1, \dots, 41\}$ is parameterized by an independent Bernoulli distribution via Sigmoid activation:
  $$\hat{y}_k = \sigma(z_k) = \frac{1}{1 + e^{-z_k}}$$
- A clause is flagged as active if $\hat{y}_k \ge \tau$, where $\tau = 0.5$.

---

## 2. Dataset Pipeline & CUAD v1 Benchmark

The training pipeline uses the Stanford/Atticus **Contract Understanding Dataset (CUAD v1)**:
- 510 commercial legal agreements across 25 corporate categories.
- Annotated by legal experts across 41 standardized clause types.

### Preprocessing Steps (`src/preprocessing/`):
1. **Data Conversion (`convert.py`)**: Traverses SQuAD-style JSON annotations, extracting paragraph contexts, question categories, and text answer spans into tabular CSV format (`cuad_clean.csv`).
2. **Deduplication & Multi-Label Aggregation (`prepare_dataset.py`)**:
   - Removes duplicate paragraphs sharing identical start/end offsets.
   - Aggregates multi-label occurrences within each unique text segment.
   - Encodes targets into fixed 41-dimensional binary multi-hot vectors.
3. **Stratified Splitting**: Splits data into training (`train.json`), validation (`validation.json`), and test (`test.json`) partitions.
4. **Tokenization (`tokenize_dataset.py`)**: Applies `AutoTokenizer` from `saibo/legal-roberta-base` with BPE subword segmentation, right-padding, and truncation to `max_length=256`. Datasets are serialized as Hugging Face Arrow datasets to disk (`dataset/tokenized/`).

---

## 3. Deep Learning Architecture & Training

### 3.1 Model Architecture: Legal-RoBERTa
- **Base Architecture**: `saibo/legal-roberta-base`
- **Layers**: 12 transformer encoder blocks
- **Hidden Dimension ($d_{\text{model}}$)**: 768
- **Attention Heads**: 12 ($d_k = 64$)
- **Feed-Forward Dimension**: 3072 with GeLU activations
- **Classification Head**: `Linear(in_features=768, out_features=41)`

### 3.2 Hyperparameters (`src/training/train.py`)
| Parameter | Value | Rationale |
| :--- | :--- | :--- |
| **Learning Rate** | $2 \times 10^{-5}$ | Low learning rate prevents catastrophic forgetting of legal pre-training |
| **Batch Size** | 4 | Limited by single GPU VRAM |
| **Gradient Accumulation** | 8 | Simulates effective batch size of $4 \times 8 = 32$ |
| **Epochs** | 3 | Sufficient for convergence without overfitting on CUAD splits |
| **Warmup Ratio** | 0.1 | Linear learning rate warmup over initial 10% of training steps |
| **Weight Decay** | 0.01 | Decoupled AdamW regularization |

### 3.3 Multi-Label Focal Loss (`src/training/train2.py`)
To handle extreme class imbalance where non-clause background text vastly outnumbers rare clauses:

$$\mathcal{L}_{\text{Focal}} = -\alpha_t (1 - p_t)^\gamma \log(p_t)$$

- $p_t = p$ for positive ground truth ($y=1$), and $1-p$ for negative ground truth ($y=0$).
- Focusing parameter $\gamma = 2.0$ dynamically down-weights easy background examples ($(1-p_t)^2 \to 0$), forcing parameter updates to focus on ambiguous and rare legal clauses.

---

## 4. Benchmark Evaluation Metrics (Test Set)

Recorded in `output/evaluation/metrics.json` and `classification_report.txt`:

```text
============================================================
LEGAL-ROBERTA MULTI-LABEL EVALUATION REPORT
============================================================
Micro Precision : 0.9392
Micro Recall    : 0.5104
Micro F1        : 0.6614

Macro Precision : 0.2737
Macro Recall    : 0.2471
Macro F1        : 0.2567

Exact Match     : 0.4924
Threshold       : 0.5000
============================================================
```

### Analysis of Results:
- **Micro Precision (93.92%)**: Demonstrates that when the model flags a clause as active, it is accurate $\sim 94\%$ of the time, keeping false alarms minimal.
- **Micro Recall (51.04%)**: Reflects a conservative default threshold ($\tau = 0.5$). Subtle or uniquely phrased clauses fall in the $0.20$–$0.49$ probability range.
- **Micro F1 (66.14%)**: Strong overall harmonic mean across real-world commercial clause distributions.
- **Macro F1 (25.67%)**: Reflects the long-tail nature of the CUAD dataset, where several rare clauses (e.g., *Source Code Escrow*, *RoFR/RoFO/RoFN*) have very few positive test examples.

---

## 5. Quantitative Legal Risk Scoring Matrix

The risk scoring engine (`src/risk_scoring/risk_score.py`) maps detected clauses and metadata deficiencies to standardized risk weights:

| Clause / Condition | Severity | Weight Impact | Category | Primary Legal Rationale |
| :--- | :--- | :--- | :--- | :--- |
| **Uncapped Liability** | `HIGH` | **+25 points** | Liability | Exposes organization to unlimited financial damages |
| **Liquidated Damages** | `HIGH` | **+18 points** | Financial | Pre-agreed contractual penalties without proof of actual loss |
| **Non-Compete** | `HIGH` | **+18 points** | Restrictive Covenant | Restricts commercial market entry and competitive operations |
| **Covenant Not To Sue** | `HIGH` | **+15 points** | Dispute Resolution | Waives constitutional right to initiate legal claims |
| **Short Notice (< 15 days)** | `HIGH` | **+15 points** | Termination | Inadequate transition time to substitute services or cure breach |
| **Missing Parties** | `HIGH` | **+15 points** | Enforceability | Ambiguous counterparties threaten contract enforceability |
| **Exclusivity** | `MEDIUM` | **+12 points** | Commercial | Prevents engaging alternative vendors or customers |
| **IP Ownership Assignment** | `MEDIUM` | **+12 points** | Intellectual Property | Cedes newly developed title, rights, and background IP |
| **Joint IP Ownership** | `MEDIUM` | **+10 points** | Intellectual Property | Creates cross-licensing and enforcement complexities |
| **No-Solicit Of Customers** | `MEDIUM` | **+10 points** | Restrictive Covenant | Restricts commercial sales outreach to active client accounts |
| **Price Restrictions** | `MEDIUM` | **+10 points** | Pricing | Restricts price adjustments despite inflation or cost increases |
| **Minimum Commitment** | `MEDIUM` | **+10 points** | Financial | Mandatory minimum purchase spend regardless of operational need |
| **Missing Jurisdiction** | `MEDIUM` | **+10 points** | Governance | Absence of venue creates jurisdictional uncertainty in disputes |
| **Indefinite Term** | `MEDIUM` | **+10 points** | Duration | Lacks fixed expiration date, risking perpetual obligations |
| **Termination For Convenience** | `MEDIUM` | **+8 points** | Termination | Counterparty can terminate without cause or operational breach |
| **Change Of Control** | `MEDIUM` | **+8 points** | Governance | Mergers or restructuring trigger immediate termination rights |
| **Audit Rights** | `LOW` | **+5 points** | Compliance | Allows counterparty to inspect books, records, and facilities |
| **Warranty Duration** | `LOW` | **+5 points** | Warranty | Defines warranty coverage duration for deliverables |
| **Cap On Liability** | `LOW` | **-5 points** (Credit) | Liability | Limits total recoverable damages to a defined monetary ceiling |
| **Notice Period $\ge$ 30 days** | `LOW` | **-5 points** (Credit) | Termination | Standard notice window ensures orderly business transition |
| **Governing Law Present** | `LOW` | **-5 points** (Credit) | Governance | Clear choice of legal venue minimizes dispute litigation costs |

### Score Normalization & Tiers:
$$\text{Final Score} = \max\left(5, \min\left(95, 20 + \sum \text{Weights}\right)\right)$$
- **0 – 35 (Low Risk)**: Standard, balanced commercial terms.
- **36 – 68 (Medium Risk)**: Moderate liabilities or restrictive covenants requiring operational review.
- **69 – 100 (High Risk)**: Severe financial or operational exposure requiring executive renegotiation.
