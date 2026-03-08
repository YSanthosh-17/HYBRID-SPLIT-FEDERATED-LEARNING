# Hybrid Split-Federated Learning: A Hybrid Approach

## Project Overview

This project implements a **prototype Hybrid Split-Federated Learning (SFL) system** that combines the benefits of Split Learning and Federated Learning to create a privacy-preserving distributed machine learning framework.

**Project Status:** Mid-Evaluation Prototype (40% Complete)

## Table of Contents

1. [Introduction](#introduction)
2. [Architecture](#architecture)
3. [System Components](#system-components)
4. [Installation](#installation)
5. [Usage](#usage)
6. [Theory and Background](#theory-and-background)
7. [Privacy Mechanisms](#privacy-mechanisms)
8. [Project Structure](#project-structure)
9. [Results](#results)
10. [Future Work](#future-work)

---

## Introduction

### Problem Statement

Traditional machine learning approaches require centralizing data, which raises privacy concerns. Two main distributed learning paradigms have emerged:

1. **Federated Learning (FL)**: Aggregates model updates from multiple clients without sharing raw data
2. **Split Learning (SL)**: Splits neural network computation between client and server

However, both approaches have limitations:
- **FL Limitations**: High communication overhead, vulnerability to gradient-based attacks
- **SL Limitations**: Sequential processing bottleneck, limited scalability

### Proposed Solution

**Hybrid Split-Federated Learning** combines both approaches:
- **Split Learning**: Neural network is split between client and server
- **Federated Learning**: Multiple clients participate, and updates are aggregated

This hybrid approach aims to:
- Reduce communication overhead
- Enhance privacy protection
- Improve scalability
- Mitigate various privacy attacks

---

## Architecture

### System Architecture Diagram

```
┌─────────────────────────────────────────────────────────────────┐
│                    HYBRID SPLIT-FEDERATED LEARNING               │
└─────────────────────────────────────────────────────────────────┘

    Client 1              Client 2              Client 3
    ┌──────┐             ┌──────┐             ┌──────┐
    │ Data │             │ Data │             │ Data │
    └──┬───┘             └──┬───┘             └──┬───┘
       │                    │                    │
    ┌──▼────────┐        ┌──▼────────┐        ┌──▼────────┐
    │ Client    │        │ Client    │        │ Client    │
    │ Model     │        │ Model     │        │ Model     │
    │ (Layers   │        │ (Layers   │        │ (Layers   │
    │  1-2)     │        │  1-2)     │        │  1-2)     │
    └──┬────────┘        └──┬────────┘        └──┬────────┘
       │                    │                    │
       │ Activations        │ Activations        │ Activations
       │                    │                    │
       └──────────┬─────────┴──────────┬─────────┘
                  │                    │
            ┌─────▼────────────────────▼─────┐
            │         Central Server          │
            │                                 │
            │    Server Model (Layers 3-4)    │
            │    Loss Computation             │
            │    Backpropagation              │
            │                                 │
            │    Federated Aggregation        │
            │    (FedAvg)                     │
            └─────────────────────────────────┘
```

### Workflow

1. **Data Loading**: Each client loads its local data partition
2. **Client Forward Pass**: Client runs first layers of neural network
3. **Activation Transmission**: Intermediate activations sent to server
4. **Server Forward Pass**: Server runs remaining layers
5. **Loss Computation**: Server computes loss
6. **Backpropagation**: Gradients computed and backpropagated
7. **Federated Aggregation**: Model updates aggregated across clients
8. **Model Update**: Global model updated and distributed to clients

---

## System Components

### 1. Dataset Loader (`dataset_loader.py`)

- Loads MNIST dataset
- Partitions data among clients (IID or non-IID)
- Creates DataLoaders for each client

**Key Features:**
- Supports both IID and non-IID data distributions
- Configurable number of clients
- Reproducible splits with seed

### 2. Client Model (`client_model.py`)

- Implements first layers of neural network
- Runs on client devices
- Handles local forward pass

**Architecture:**
- Input: 28×28 images (784 features)
- Flatten layer
- Linear layer (784 → 128)
- ReLU activation

### 3. Server Model (`server_model.py`)

- Implements remaining layers of neural network
- Runs on central server
- Handles loss computation and evaluation

**Architecture:**
- Input: 128 activations from client
- Hidden layer (128 → 64)
- ReLU activation
- Output layer (64 → 10 classes)

### 4. Federated Aggregation (`federated_aggregation.py`)

- Implements Federated Averaging (FedAvg) algorithm
- Aggregates model parameters from multiple clients
- Supports weighted averaging based on sample sizes

### 5. Privacy Mechanism (`privacy_mechanism.py`)

- Implements noise injection for privacy protection
- Adds Gaussian noise to gradients and/or activations
- Simulates basic differential privacy

### 6. Training Pipeline (`train.py`)

- Main training script
- Orchestrates the complete training process
- Handles federated rounds and evaluation

---

## Installation

### Requirements

- Python 3.7+
- PyTorch 1.8+
- NumPy
- torchvision

### Install Dependencies

```bash
pip install -r requirements.txt
```

Or install manually:
```bash
pip install torch torchvision numpy
```

### VS Code Setup

**For detailed VS Code setup instructions, see:**
- `VS_CODE_SETUP.md` - Complete VS Code setup guide
- `QUICK_RUN_GUIDE.md` - Quick 5-step setup guide

---

## Usage

### Running the Training

```bash
cd split_federated_learning
python train.py
```

### Configuration

Edit `train.py` to modify:
- `NUM_CLIENTS`: Number of clients (default: 3)
- `NUM_EPOCHS`: Number of training epochs (default: 5)
- `BATCH_SIZE`: Batch size (default: 64)
- `LEARNING_RATE`: Learning rate (default: 0.01)
- `IID`: IID or non-IID data distribution (default: True)

### Expected Output

```
======================================================================
HYBRID SPLIT-FEDERATED LEARNING SYSTEM
======================================================================
PyTorch Version: 1.x.x
Device: CPU
======================================================================

Privacy Protection: Enabled
  - Gradient noise: True
  - Activation noise: False

Loading and partitioning MNIST dataset...
Dataset partitioned into 3 clients
Data distribution: IID
  Client 1: 20000 samples
  Client 2: 20000 samples
  Client 3: 20000 samples

Test set: 10000 samples

Initializing models...
Client models: 3 instances
Server model: 1 instance

======================================================================
STARTING TRAINING
======================================================================

Epoch 1/5
----------------------------------------------------------------------
  Client 1 - Average Loss: 2.1234 (Samples: 20000)
  Client 2 - Average Loss: 2.1456 (Samples: 20000)
  Client 3 - Average Loss: 2.1345 (Samples: 20000)
  Global Model - Test Accuracy: 45.23% | Test Loss: 1.9876

Epoch 2/5
...
```

---

## Theory and Background

### Federated Learning (FL)

**Definition**: A distributed machine learning approach where multiple clients collaboratively train a model without sharing raw data.

**Key Characteristics:**
- Data remains on client devices
- Only model updates (gradients/parameters) are shared
- Central server aggregates updates using FedAvg

**Limitations:**
- High communication overhead (full model parameters)
- Vulnerable to gradient-based attacks (data reconstruction, membership inference)
- Non-IID data distribution challenges

### Split Learning (SL)

**Definition**: A privacy-preserving technique where neural network computation is split between client and server.

**Key Characteristics:**
- Client runs initial layers
- Intermediate activations sent to server
- Server runs remaining layers
- Only activations (not raw data) are transmitted

**Limitations:**
- Sequential processing bottleneck
- Limited scalability (one client at a time)
- Potential privacy leakage through activations

### Hybrid Split-Federated Learning (SFL)

**Definition**: Combines Split Learning and Federated Learning to leverage benefits of both approaches.

**Advantages:**
1. **Reduced Communication**: Only activations (smaller than full model) are transmitted
2. **Enhanced Privacy**: Raw data never leaves client; activations are intermediate representations
3. **Scalability**: Multiple clients can participate simultaneously
4. **Privacy Protection**: Can apply additional privacy mechanisms (noise injection, encryption)

**Architecture Benefits:**
- Lower communication cost than FL
- Better scalability than SL
- Stronger privacy guarantees than either alone

### Privacy Attacks in Distributed ML

1. **Data Reconstruction Attacks**
   - Attacker reconstructs original input from gradients/activations
   - **Mitigation**: Noise injection, gradient clipping

2. **Membership Inference Attacks**
   - Attacker determines if specific sample was in training set
   - **Mitigation**: Differential privacy, regularization

3. **Property Inference Attacks**
   - Attacker infers sensitive properties of training data
   - **Mitigation**: Noise injection, secure aggregation

4. **Model Extraction Attacks**
   - Attacker extracts model parameters through queries
   - **Mitigation**: Access control, query rate limiting

---

## Privacy Mechanisms

### Noise Injection

**How it works:**
- Gaussian noise is added to gradients or activations during training
- Noise scale controls the trade-off between privacy and accuracy

**Protection against attacks:**
- **Data Reconstruction**: Noise in activations makes reverse-engineering difficult
- **Membership Inference**: Reduces ability to determine training set membership
- **Property Inference**: Obscures statistical patterns

**Trade-off:**
- Higher noise → Better privacy, Lower accuracy
- Lower noise → Better accuracy, Weaker privacy

**Note**: This is a simplified implementation. Full differential privacy requires formal (ε, δ)-DP guarantees with calibrated noise based on sensitivity analysis.

---

## Project Structure

```
split_federated_learning/
│
├── dataset_loader.py          # Dataset loading and partitioning
├── client_model.py            # Client-side neural network layers
├── server_model.py            # Server-side neural network layers
├── federated_aggregation.py   # Federated Averaging implementation
├── privacy_mechanism.py       # Noise injection for privacy
├── train.py                   # Main training script
└── README.md                  # This file
```

---

## Results

### Prototype Performance

The current prototype demonstrates:
- Successful training pipeline with 3 clients
- Federated aggregation working correctly
- Privacy mechanisms integrated
- Test accuracy improvements across epochs

### Example Results (5 epochs, IID distribution):
- Initial accuracy: ~45-50%
- Final accuracy: ~75-85% (varies with hyperparameters)

**Note**: These are prototype results. Full evaluation requires extensive hyperparameter tuning and multiple runs.

---

## Future Work

### Short-term (Next Phase)
1. **Hyperparameter Tuning**: Optimize learning rate, batch size, noise scale
2. **Non-IID Evaluation**: Extensive testing with heterogeneous data distributions
3. **Communication Analysis**: Measure and optimize communication overhead
4. **Privacy Analysis**: Formal privacy guarantees (differential privacy)

### Medium-term
1. **Advanced Privacy Mechanisms**:
   - Secure Multi-Party Computation (SMPC)
   - Homomorphic Encryption
   - Formal (ε, δ)-DP implementation

2. **Scalability Improvements**:
   - Support for more clients (10+)
   - Asynchronous aggregation
   - Client selection strategies

3. **Attack Evaluation**:
   - Implement and test against data reconstruction attacks
   - Membership inference attack evaluation
   - Property inference attack evaluation

### Long-term
1. **Real-world Deployment**:
   - Mobile device integration
   - Network communication simulation
   - Latency and bandwidth optimization

2. **Advanced Architectures**:
   - Support for CNN, RNN architectures
   - Multi-layer split points
   - Dynamic split point selection

3. **Research Contributions**:
   - Novel aggregation strategies
   - Privacy-utility trade-off analysis
   - Theoretical guarantees

---

## Challenges Faced

1. **Gradient Flow in Split Learning**: Implementing proper backpropagation through split points
2. **Synchronization**: Coordinating multiple clients in federated setting
3. **Privacy-Accuracy Trade-off**: Balancing noise injection with model performance
4. **Non-IID Data**: Handling heterogeneous data distributions across clients

---

## References

### Key Papers
1. McMahan et al. (2017). "Communication-Efficient Learning of Deep Networks from Decentralized Data"
2. Vepakomma et al. (2018). "Split Learning for Health: Distributed Deep Learning without Sharing Raw Patient Data"
3. Gupta & Raskar (2018). "Distributed Learning of Deep Neural Network over Multiple Agents"

### Related Work
- Privacy-Preserving Split Learning (PPSL)
- Secure Split Learning (SSL)
- Federated Learning with Differential Privacy

---

## Author

Final-year Computer Science student  
Capstone Project: Investigating Split-Federated Learning

---

## License

This project is for academic/research purposes.
