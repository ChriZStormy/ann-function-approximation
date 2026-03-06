# PyTorch Universal Function Approximator 🧠

Empirical demonstration of the **Universal Approximation Theorem** using shallow neural networks built from scratch in PyTorch. 

This project trains single-hidden-layer feed-forward networks to approximate complex 1D and 2D continuous functions, visualizing the learning process dynamically as the number of hidden neurons increases.

## 🚀 Key Features
* **Custom Neural Architectures:** Implementation of a shallow network class in PyTorch with configurable neuron counts.
* **Activation Function Analysis:** Compares the performance and convergence of `ReLU`, `Tanh`, `Sigmoid` (Logistic), and `Identity` functions.
* **Automated Visualization:** Dynamically generates training GIFs mapping the network's predictions against the ground-truth function topologies.
* **Hardware Acceleration:** CUDA-enabled for fast GPU tensor computing.


## 🛠️ Tech Stack
* **Deep Learning Framework:** PyTorch (`torch`, `torch.nn`, `torch.optim`)
* **Data Manipulation:** NumPy, Pandas
* **Visualization:** Matplotlib, ImageIO

## ⚙️ How to Run
1. Clone this repository.
2. Ensure you have the required dependencies: `pip install torch pandas numpy matplotlib imageio`
3. Place the dataset CSV files in the root directory.
4. Run the main pipeline to train models and generate GIFs:
```bash
python main.py
