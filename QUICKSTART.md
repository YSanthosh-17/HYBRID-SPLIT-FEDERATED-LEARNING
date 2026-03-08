# Quick Start Guide
## Hybrid Split-Federated Learning System

### Prerequisites

- Python 3.7 or higher
- pip package manager

### Installation

1. **Install Dependencies**

   ```bash
   pip install -r requirements.txt
   ```

   Or install manually:
   ```bash
   pip install torch torchvision numpy
   ```

2. **Verify Installation**

   ```bash
   python -c "import torch; print(f'PyTorch {torch.__version__} installed successfully')"
   ```

### Running the System

1. **Navigate to Project Directory**

   ```bash
   cd split_federated_learning
   ```

2. **Run Training**

   ```bash
   python train.py
   ```

3. **Expected Output**

   The system will:
   - Download MNIST dataset (first run only)
   - Partition data among 3 clients
   - Initialize models
   - Train for 5 epochs
   - Display training progress and test accuracy

### Configuration

Edit `train.py` to modify:

```python
NUM_CLIENTS = 3          # Number of clients
NUM_EPOCHS = 5           # Training epochs
BATCH_SIZE = 64          # Batch size
LEARNING_RATE = 0.01     # Learning rate
IID = True               # IID or non-IID data distribution
```

### Project Structure

```
split_federated_learning/
├── dataset_loader.py          # Dataset loading and partitioning
├── client_model.py            # Client-side neural network
├── server_model.py            # Server-side neural network
├── federated_aggregation.py   # FedAvg implementation
├── privacy_mechanism.py       # Noise injection for privacy
├── train.py                   # Main training script
├── requirements.txt           # Python dependencies
├── README.md                  # Full documentation
├── PRESENTATION_CONTENT.md    # Presentation slides content
├── VIVA_QUESTIONS.md          # Viva questions and answers
└── ARCHITECTURE_DIAGRAM.txt   # Architecture visualization
```

### Troubleshooting

**Issue: ModuleNotFoundError**

Solution: Make sure you're running from the project directory:
```bash
cd split_federated_learning
python train.py
```

**Issue: CUDA out of memory**

Solution: The system is designed for CPU. If using GPU, reduce batch size:
```python
BATCH_SIZE = 32  # Instead of 64
```

**Issue: Slow training**

Solution: This is expected on CPU. The prototype is designed for demonstration, not speed optimization.

### Next Steps

1. Read `README.md` for detailed documentation
2. Review `PRESENTATION_CONTENT.md` for presentation materials
3. Study `VIVA_QUESTIONS.md` for viva preparation
4. Experiment with different hyperparameters
5. Try non-IID data distribution (set `IID = False`)

### Support

For questions or issues, refer to:
- `README.md` - Full project documentation
- `VIVA_QUESTIONS.md` - Technical explanations
- Code comments in each module

---

**Good luck with your capstone project!** 🎓
