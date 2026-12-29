# 🕵️‍♂️ The Neural Detective Agency

A PyTorch deep learning investigation comparing **ANN**, **RNN/GRU/LSTM**, and **Transformer** architectures across three detective cases—exploring bug fixing, parameter budgets, overfitting, vanishing gradients, multi-head self-attention, and sabotage experiments.

---

## 📁 Repository Structure

```text
Neural-Detective-Agency/
├── NeuralDetectiveAgency.ipynb   # Main Google Colab / Jupyter notebook
├── Case_File_Filled.docx         # Complete case file report
├── figs/                         # Generated plots, heatmaps, and visual evidence
│   ├── c1_loss_best_worst.png
│   ├── c1_misclassified.png
│   ├── c2_autopsy.png
│   ├── c2_race.png
│   ├── c3_heatmap_1head.png
│   ├── c3_heatmaps.png
│   └── c3_swap.png
├── results/                      # Experiment logs and metrics (CSV)
│   ├── c1_case_log.csv
│   ├── c2_race.csv
│   ├── c2_twist.csv
│   └── c3_sabotage.csv
└── README.md
```

---

## 🔍 Case Breakdown & Key Findings

### **Case 1: The Budget Puzzle (ANN / MLP)**
- **Objective:** Debug a broken Fashion-MNIST classification pipeline and design an MLP within a strict **100,000 parameter budget**.
- **Key Findings:**
  - Fixed preprocessing, data-leakage, and training bugs.
  - Achieved **~90% accuracy** under the parameter constraint.
  - Tracked **overfitting** through training vs. validation loss curves (`figs/c1_loss_best_worst.png`).
  - Analyzed misclassifications (`figs/c1_misclassified.png`), showing why flat ANNs struggle with visually similar garments (e.g., *Shirt* vs. *T-shirt*) due to a lack of 2D spatial awareness.

---

### **Case 2: The Memory Marathon (SimpleRNN vs. GRU vs. LSTM)**
- **Objective:** Evaluate memory retention across sequence lengths ($T = 5$ to $80$) when asked to recall the **first digit** of a random sequence.
- **Stage 2.1 — The Race:** SimpleRNN fails rapidly as sequence length grows, while GRU and LSTM retain memory across much longer sequences (`figs/c2_race.png`).
- **Stage 2.2 — The Autopsy (Vanishing Gradients):** Log-scale gradient norm analysis at $T = 40$ (`figs/c2_autopsy.png`) reveals:
  - **SimpleRNN:** Gradient drops from $1.26 \times 10^{-1}$ (step 39) to $3.17 \times 10^{-9}$ (step 0)—direct proof of **vanishing gradients**.
  - **LSTM:** Gates and the cell-state highway preserve a gradient of $6.30 \times 10^{-6}$ at step 0 (~2,000× stronger than SimpleRNN).
- **Stage 2.3 — The Twist:** When asked to recall the **last digit** instead of the first, all three models (SimpleRNN, GRU, LSTM) achieve near-100% accuracy, proving that distance—not model capacity—caused SimpleRNN to forget.

---

### **Case 3: The Attention Detective (Transformer)**
- **Objective:** Build **Multi-Head Self-Attention** from scratch in PyTorch to sort 8-digit sequences in ascending order.
- **Stage 3.2 — The Detective's Lens (Heatmaps & Swap Test):**
  - Attention heatmaps (`figs/c3_heatmaps.png`) show **head specialization** (e.g., some heads locate the minimum digit, others locate the maximum).
  - **Swap Experiment (`figs/c3_swap.png`):** Swapping positions `1` (`5`) and `5` (`2`) in `[4, 5, 2, 4, 1, 2, 6, 2]` shifted `head 0`'s most-attended keys from `[4, 4, 5, 5, 3, 3, 3, 3]` to `[4, 4, 7, 7, 3, 3, 3, 3]`, proving attention tracks **value/content**, not just fixed positions.
- **Stage 3.3 — The Sabotage Lab (`results/c3_sabotage.csv`):**
  - **Removing Positional Encoding (`no PE`):** Model collapses and outputs repeated digits (e.g., `[2, 2, 2, 2, 2, 2, 2, 2]`), losing all order awareness.
  - **4 Heads → 1 Head:** Forcing a single head to handle min, max, and middle digits reduces sorting performance (`figs/c3_heatmap_1head.png`).
  - **Length Generalization ($L = 8 \to L = 16$):** Accuracy drops to `0.2452` (0% exact sequence match) on unseen sequence lengths.

---

## ⚔️ Final Showdown: ANN vs. BiLSTM vs. Transformer

| Architecture | Strength | Limitation | Best Suited For |
| :--- | :--- | :--- | :--- |
| **ANN (MLP)** | Simple, fast on static/tabular data | No order or spatial awareness | Static classification |
| **RNN / GRU / LSTM** | Sequential processing with gating | Slow step-by-step recurrence; forgets long context without gates | Short-to-medium sequences |
| **Transformer** | Parallel global attention over all tokens | Needs Positional Encoding & sufficient data/heads | Complex sequence reasoning & sorting |

---

## 🚀 How to Run

1. Open `NeuralDetectiveAgency.ipynb` in **Google Colab** or **Jupyter Notebook**.
2. Enable a GPU runtime (recommended: T4 GPU in Colab).
3. Run the cells sequentially to reproduce all experiments, plots (`figs/`), and logs (`results/`).

---

## 🛠️ Tech Stack
- **Python**
- **PyTorch**
- **NumPy & Pandas**
- **Matplotlib**
- **Google Colab**

---

## 👤 Author
**Muhammad Shariq Khan**  
*Deep Learning Assignment — The Neural Detective Agency*
