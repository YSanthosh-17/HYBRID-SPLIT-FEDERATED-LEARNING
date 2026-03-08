# Viva Questions and Answers
## Hybrid Split-Federated Learning: A Hybrid Approach

---

## Category 1: Federated Learning Fundamentals

### Q1: What is Federated Learning, and how does it differ from traditional centralized machine learning?

**Answer:**

Federated Learning (FL) is a distributed machine learning paradigm where multiple clients collaboratively train a model without sharing their raw data. Instead of centralizing data on a server, FL allows training to occur on local devices.

**Key Differences:**

1. **Data Location**: 
   - Traditional ML: Data centralized on server
   - FL: Data remains on client devices

2. **Communication**:
   - Traditional ML: Raw data transmitted
   - FL: Only model updates (gradients/parameters) transmitted

3. **Privacy**:
   - Traditional ML: Privacy concerns with data centralization
   - FL: Enhanced privacy (raw data never leaves device)

4. **Training Process**:
   - Traditional ML: Single centralized training
   - FL: Distributed training with periodic aggregation

**Example**: In our project, we use Federated Averaging (FedAvg) to aggregate model parameters from 3 clients without sharing their MNIST data partitions.

---

### Q2: Explain the Federated Averaging (FedAvg) algorithm. How does it work?

**Answer:**

Federated Averaging (FedAvg) is the core aggregation algorithm in Federated Learning, proposed by McMahan et al. in 2017.

**Algorithm Steps:**

1. **Initialization**: Server initializes global model parameters
2. **Client Selection**: Server selects subset of clients (or all clients)
3. **Local Training**: Each client trains model on local data for E epochs
4. **Parameter Collection**: Clients send updated parameters to server
5. **Weighted Averaging**: Server computes weighted average:
   ```
   w_global = Σ (n_k / n) * w_k
   ```
   where:
   - `w_k` = parameters from client k
   - `n_k` = number of samples at client k
   - `n` = total number of samples

6. **Distribution**: Updated global model sent back to clients

**In Our Implementation:**
- We aggregate client model parameters using weighted averaging based on sample sizes
- This ensures clients with more data have proportionally more influence

**Advantages:**
- Simple and effective
- Handles non-IID data
- Reduces communication rounds

---

### Q3: What are the main limitations of Federated Learning?

**Answer:**

**1. Communication Overhead**
- Full model parameters must be transmitted (millions of parameters)
- High bandwidth requirements
- Slow convergence with many communication rounds

**2. Privacy Vulnerabilities**
- Gradient-based attacks can reconstruct training data
- Membership inference attacks possible
- Property inference attacks can reveal sensitive information

**3. Non-IID Data Challenges**
- Data distribution heterogeneity across clients
- Convergence issues with imbalanced data
- Model divergence problems

**4. System Heterogeneity**
- Different computational capabilities
- Varying network conditions
- Device availability issues

**5. Security Concerns**
- Byzantine attacks (malicious clients)
- Model poisoning attacks
- Need for secure aggregation

**In Our Project:**
- We address communication overhead by using Split Learning (only activations transmitted)
- We mitigate privacy attacks through noise injection

---

## Category 2: Split Learning

### Q4: What is Split Learning, and how does it preserve privacy?

**Answer:**

Split Learning (SL) is a privacy-preserving technique where a neural network is split between client and server, with computation divided across these entities.

**How It Works:**

1. **Network Split**: Neural network divided at a "cut layer"
   - Client: Runs initial layers (e.g., Input → Hidden)
   - Server: Runs remaining layers (e.g., Hidden → Output)

2. **Forward Pass**:
   - Client processes input through initial layers
   - Generates intermediate activations
   - Sends activations (not raw data) to server
   - Server completes forward pass

3. **Backward Pass**:
   - Server computes gradients
   - Gradients flow back through activations
   - Client updates its layers

**Privacy Preservation:**

- ✅ **No Raw Data Transmission**: Only activations (intermediate representations) sent
- ✅ **Smaller Attack Surface**: Activations are harder to reverse-engineer than raw data
- ✅ **Reduced Communication**: Activations typically smaller than full model

**In Our Project:**
- Client runs: Input (784) → Linear (128) → ReLU
- Server runs: Linear (128) → Linear (64) → ReLU → Output (10)

---

### Q5: What are the limitations of Split Learning that motivated your hybrid approach?

**Answer:**

**1. Sequential Processing Bottleneck**
- Clients must process sequentially (one at a time)
- Server waits for each client to complete
- Poor scalability with many clients

**2. Limited Scalability**
- Cannot leverage parallel processing
- Training time increases linearly with number of clients
- Inefficient resource utilization

**3. Synchronization Overhead**
- Complex coordination required
- Idle time for clients waiting their turn
- Difficult to handle client dropouts

**4. Communication Still Required**
- While smaller than full model, activations still transmitted
- Multiple round-trips per training step
- Network latency impacts performance

**5. Privacy Not Perfect**
- Activations can still leak information
- Gradient-based attacks possible
- Need additional privacy mechanisms

**Our Hybrid Solution Addresses:**
- ✅ Parallel processing through federated aggregation
- ✅ Better scalability (multiple clients simultaneously)
- ✅ Reduced communication (activations < full model)
- ✅ Additional privacy mechanisms (noise injection)

---

## Category 3: Hybrid Architecture

### Q6: How does your Hybrid Split-Federated Learning combine FL and SL? What are the advantages?

**Answer:**

**Combination Strategy:**

1. **Split Learning Component**:
   - Neural network split between client and server
   - Only activations transmitted (not full model)

2. **Federated Learning Component**:
   - Multiple clients participate simultaneously
   - Federated aggregation of model parameters
   - Parallel processing capability

**Architecture:**

```
Multiple Clients (Parallel) → Server (Aggregation)
     ↓                            ↓
Client Layers              Server Layers
(Input → Hidden)          (Hidden → Output)
     ↓                            ↓
Activations ────────────► Federated Avg
```

**Advantages:**

1. **Reduced Communication**:
   - FL: Transmits full model (millions of parameters)
   - SFL: Transmits only activations (much smaller)
   - Example: 128 activations vs. 100K+ parameters

2. **Better Scalability**:
   - SL: Sequential (one client at a time)
   - SFL: Parallel (multiple clients simultaneously)

3. **Enhanced Privacy**:
   - No raw data transmission
   - Only intermediate activations
   - Can add noise injection

4. **Flexibility**:
   - Can adjust split point
   - Can vary number of clients
   - Supports both IID and non-IID data

**Trade-offs:**
- More complex implementation
- Requires careful gradient flow management
- Privacy-accuracy trade-off with noise

---

### Q7: Explain the training workflow in your hybrid system step by step.

**Answer:**

**Step 1: Initialization**
- Partition MNIST dataset among 3 clients
- Initialize client models (first layers)
- Initialize server model (remaining layers)

**Step 2: Local Forward Pass (Each Client)**
- Client loads batch of local data
- Forward pass through client layers:
  - Input (28×28) → Flatten (784)
  - Linear (784 → 128)
  - ReLU activation
- Generate intermediate activations (128-dim vector)

**Step 3: Activation Transmission**
- Client sends activations to server
- Apply privacy protection (optional noise injection)

**Step 4: Server Forward Pass**
- Server receives activations from all clients
- Forward pass through server layers:
  - Linear (128 → 64)
  - ReLU activation
  - Linear (64 → 10)
- Compute predictions (logits)

**Step 5: Loss Computation**
- Compare predictions with ground truth labels
- Compute cross-entropy loss

**Step 6: Backpropagation**
- Compute gradients w.r.t. server parameters
- Backpropagate through activations
- Compute gradients w.r.t. client parameters

**Step 7: Federated Aggregation**
- Collect model parameters from all clients
- Compute weighted average (FedAvg)
- Update global client model
- Update server model (if applicable)

**Step 8: Model Distribution**
- Distribute updated models to clients
- Repeat for next batch/epoch

**Key Innovation**: Multiple clients process in parallel, then aggregate, unlike sequential SL.

---

## Category 4: Privacy and Security

### Q8: What privacy attacks are you protecting against, and how does noise injection help?

**Answer:**

**Privacy Attacks:**

1. **Data Reconstruction Attacks**
   - Attacker tries to recover original input from gradients/activations
   - Methods: Gradient inversion, activation inversion
   - **Protection**: Noise in activations makes reverse-engineering difficult

2. **Membership Inference Attacks**
   - Attacker determines if specific sample was in training set
   - Uses model confidence/overfitting patterns
   - **Protection**: Noise reduces overfitting signals

3. **Property Inference Attacks**
   - Attacker infers sensitive properties (e.g., demographics)
   - Uses statistical patterns in gradients
   - **Protection**: Noise obscures statistical patterns

4. **Model Extraction Attacks**
   - Attacker extracts model through queries
   - **Protection**: Access control, query limiting

**Noise Injection Mechanism:**

**How It Works:**
- Add Gaussian noise: `noisy_value = original_value + N(0, σ²)`
- Noise scale (σ) controls privacy-accuracy trade-off

**Protection Provided:**

1. **Data Reconstruction**:
   - Noise in activations: `activations_noisy = activations + noise`
   - Makes it harder to recover original input
   - Higher noise → stronger protection

2. **Statistical Privacy**:
   - Obscures patterns in gradients
   - Reduces information leakage
   - Simulates basic differential privacy

**Trade-off:**
```
High Noise → Strong Privacy, Lower Accuracy
Low Noise  → Weak Privacy, Higher Accuracy
```

**In Our Implementation:**
- Default noise scale: 0.01
- Applied to gradients (configurable)
- Can be applied to activations

**Limitations:**
- This is simplified DP simulation
- Full DP requires formal (ε, δ) guarantees
- Noise calibration based on sensitivity analysis needed

---

### Q9: How does differential privacy relate to your noise injection mechanism?

**Answer:**

**Differential Privacy (DP) Definition:**

A mechanism M provides (ε, δ)-differential privacy if for any two neighboring datasets D and D' (differing by one sample):

```
P[M(D) ∈ S] ≤ e^ε * P[M(D') ∈ S] + δ
```

**Our Noise Injection:**

- **Simplified DP Simulation**: We add Gaussian noise but don't formally guarantee (ε, δ)-DP
- **Basic Protection**: Noise helps but not formally proven
- **Future Work**: Implement formal DP with calibrated noise

**How to Make It Formal DP:**

1. **Sensitivity Analysis**:
   - Compute sensitivity: max difference between neighboring datasets
   - For gradients: L2 sensitivity of gradient function

2. **Noise Calibration**:
   - Scale noise based on sensitivity
   - For Gaussian mechanism: `σ = sensitivity * sqrt(2*ln(1.25/δ)) / ε`

3. **Composition**:
   - Track privacy budget across iterations
   - Ensure total ε stays within budget

**Current Implementation:**
- Fixed noise scale (0.01)
- Not calibrated to sensitivity
- Provides heuristic protection, not formal guarantees

**Future Improvement:**
- Implement sensitivity computation
- Calibrate noise to desired (ε, δ)
- Track privacy budget

---

## Category 5: Implementation and Technical Details

### Q10: How do you handle backpropagation in split learning? Explain gradient flow.

**Answer:**

**Challenge:**
- Neural network split across client and server
- Gradients must flow back through the split point

**Gradient Flow Process:**

1. **Forward Pass**:
   ```
   Client: x → f_client(x) → activations
   Server: activations → f_server(activations) → output
   ```

2. **Loss Computation**:
   - Server computes loss: `L = loss(output, labels)`

3. **Server Backward Pass**:
   - Compute gradients w.r.t. server parameters:
     ```
     ∂L/∂W_server = ∂L/∂output * ∂output/∂W_server
     ```
   - Compute gradients w.r.t. activations:
     ```
     ∂L/∂activations = ∂L/∂output * ∂output/∂activations
     ```

4. **Client Backward Pass**:
   - Receive `∂L/∂activations` from server
   - Backpropagate through client layers:
     ```
     ∂L/∂W_client = ∂L/∂activations * ∂activations/∂W_client
     ```

**In Our Implementation:**

```python
# Server backward pass
loss.backward()  # Computes gradients for server parameters

# Get gradients w.r.t. activations
activations_grad = torch.autograd.grad(
    outputs=outputs,
    inputs=activations,
    grad_outputs=torch.ones_like(outputs),
    retain_graph=True
)[0]

# Client backward pass (simplified in our prototype)
# In practice, activations_grad would flow back to client
```

**Challenges:**
- Requires communication of gradients
- Privacy concerns (gradients can leak information)
- Implementation complexity

**Our Approach:**
- Simplified gradient flow for prototype
- Full implementation would require secure gradient transmission

---

### Q11: How do you partition the MNIST dataset among clients? Explain IID vs non-IID.

**Answer:**

**Dataset Partitioning:**

**IID (Independent and Identically Distributed):**
- Each client gets random samples from all classes
- Data distribution similar across clients
- Simulates homogeneous environment

**Implementation:**
```python
# Shuffle all samples
indices = np.random.permutation(num_samples)

# Divide equally among clients
for i in range(num_clients):
    start = i * samples_per_client
    end = (i + 1) * samples_per_client
    client_indices = indices[start:end]
```

**Non-IID (Non-Independent and Identically Distributed):**
- Each client gets samples from subset of classes
- Data distribution heterogeneous
- Simulates real-world scenarios (e.g., hospitals with different specialties)

**Implementation:**
```python
# Group samples by class
class_indices = {0: [...], 1: [...], ..., 9: [...]}

# Assign classes to clients
# Client 1: classes 0-2
# Client 2: classes 3-5
# Client 3: classes 6-9
```

**In Our Project:**
- Support for both IID and non-IID
- Configurable via `IID` parameter
- Non-IID more realistic but harder to train

**Challenges with Non-IID:**
- Model divergence
- Slower convergence
- Need for better aggregation strategies

---

### Q12: What are the computational and communication costs in your system?

**Answer:**

**Computational Costs:**

**Client Side:**
- Forward pass: O(batch_size × input_size × hidden_size)
- For MNIST: O(64 × 784 × 128) ≈ 6.4M operations per batch
- Backward pass: Similar complexity

**Server Side:**
- Forward pass: O(batch_size × hidden_size × output_size)
- For MNIST: O(64 × 128 × 10) ≈ 82K operations per batch
- Aggregation: O(num_clients × num_parameters)

**Total per Epoch:**
- Depends on dataset size and number of clients
- For 3 clients, 60K samples: ~100M operations

**Communication Costs:**

**Per Training Step:**
- Activations: batch_size × activation_size
- For MNIST: 64 × 128 = 8,192 floats = 32 KB (assuming float32)

**Per Epoch:**
- Number of batches × communication per batch
- For 60K samples, batch_size=64: ~938 batches
- Total: ~30 MB per epoch

**Comparison:**

| Approach | Communication per Step |
|----------|----------------------|
| Federated Learning | Full model (~400 KB) |
| Split Learning | Activations (~32 KB) |
| **Our SFL** | **Activations (~32 KB)** |

**Advantage:**
- 12.5× less communication than FL
- Similar to SL but with parallel processing

---

## Category 6: Evaluation and Results

### Q13: How do you evaluate your system? What metrics do you use?

**Answer:**

**Evaluation Metrics:**

1. **Test Accuracy**
   - Percentage of correctly classified test samples
   - Primary performance metric
   - Computed after each epoch

2. **Test Loss**
   - Cross-entropy loss on test set
   - Indicates model confidence
   - Should decrease over time

3. **Client-Specific Metrics**
   - Per-client training loss
   - Helps identify convergence issues
   - Useful for non-IID scenarios

4. **Communication Overhead**
   - Bytes transmitted per epoch
   - Comparison with baseline FL
   - Efficiency metric

5. **Privacy-Utility Trade-off**
   - Accuracy vs. noise scale
   - Privacy budget (if formal DP)
   - Balance analysis

**Evaluation Process:**

```python
# After each epoch
global_accuracy, global_loss = server.evaluate(
    test_loader, client_model, device
)

# Print metrics
print(f"Test Accuracy: {global_accuracy:.2f}%")
print(f"Test Loss: {global_loss:.4f}")
```

**Current Results (Prototype):**
- Initial accuracy: ~45-50%
- Final accuracy (5 epochs): ~75-85%
- Varies with hyperparameters

**Future Evaluation:**
- Multiple runs with different seeds
- Statistical significance testing
- Comparison with FL and SL baselines
- Attack evaluation (reconstruction, membership inference)

---

### Q14: What challenges did you face during implementation, and how did you overcome them?

**Answer:**

**Challenge 1: Gradient Flow in Split Learning**

**Problem:**
- Implementing proper backpropagation through split point
- Gradients must flow from server to client
- Complex to handle in distributed setting

**Solution:**
- Simplified gradient computation for prototype
- Used PyTorch's autograd for server side
- Manual gradient flow for client side
- Future: Implement secure gradient transmission

**Challenge 2: Synchronization**

**Problem:**
- Coordinating multiple clients
- Handling client dropouts
- Managing asynchronous updates

**Solution:**
- Synchronous aggregation (all clients wait)
- Fixed number of clients (3)
- Future: Implement asynchronous aggregation

**Challenge 3: Privacy-Accuracy Trade-off**

**Problem:**
- Noise injection reduces accuracy
- Finding optimal noise scale
- Balancing privacy and utility

**Solution:**
- Configurable noise scale
- Experimentation with different values
- Future: Formal DP with calibrated noise

**Challenge 4: Non-IID Data**

**Problem:**
- Model divergence with heterogeneous data
- Slower convergence
- Accuracy degradation

**Solution:**
- Support for both IID and non-IID
- Weighted averaging based on sample sizes
- Future: Advanced aggregation strategies (e.g., FedProx)

**Challenge 5: Debugging Distributed System**

**Problem:**
- Hard to debug distributed training
- Multiple components interacting
- Error propagation

**Solution:**
- Extensive logging
- Step-by-step verification
- Unit testing individual components

---

## Category 7: Future Work and Research Directions

### Q15: What are your plans for the next phase of the project?

**Answer:**

**Short-term (Next 2-3 months):**

1. **Hyperparameter Optimization**
   - Grid search for learning rate, batch size, noise scale
   - Bayesian optimization for efficient search
   - Identify optimal configurations

2. **Comprehensive Evaluation**
   - Extensive non-IID testing
   - Multiple datasets (CIFAR-10, Fashion-MNIST)
   - Statistical analysis (multiple runs, confidence intervals)

3. **Privacy Analysis**
   - Implement formal differential privacy
   - Calibrate noise based on sensitivity
   - Privacy-utility trade-off analysis

4. **Attack Evaluation**
   - Implement data reconstruction attacks
   - Test membership inference attacks
   - Evaluate property inference attacks
   - Measure protection provided by noise injection

**Medium-term (3-6 months):**

1. **Advanced Privacy Mechanisms**
   - Secure Multi-Party Computation (SMPC)
   - Homomorphic Encryption
   - Secure aggregation protocols

2. **Scalability Improvements**
   - Support for 10+ clients
   - Asynchronous aggregation
   - Client selection strategies
   - Partial participation

3. **Advanced Architectures**
   - CNN support (for image data)
   - RNN support (for sequential data)
   - Multi-layer split points
   - Dynamic split point selection

**Long-term (6+ months):**

1. **Real-world Deployment**
   - Mobile device integration
   - Network simulation (latency, bandwidth)
   - Resource-constrained optimization

2. **Research Contributions**
   - Novel aggregation strategies
   - Theoretical guarantees (convergence, privacy)
   - Benchmark comparisons
   - Publication of findings

3. **Industry Applications**
   - Healthcare (medical imaging)
   - Finance (fraud detection)
   - IoT (sensor networks)

---

## Additional Tips for Viva

1. **Be Honest**: Admit limitations and future work
2. **Show Understanding**: Explain concepts clearly
3. **Reference Literature**: Mention relevant papers
4. **Demonstrate Code**: Be ready to explain implementation
5. **Discuss Trade-offs**: Show critical thinking
6. **Future Vision**: Show research direction understanding

---

## Key Papers to Reference

1. McMahan et al. (2017). "Communication-Efficient Learning of Deep Networks from Decentralized Data"
2. Vepakomma et al. (2018). "Split Learning for Health: Distributed Deep Learning without Sharing Raw Patient Data"
3. Gupta & Raskar (2018). "Distributed Learning of Deep Neural Network over Multiple Agents"
4. Recent privacy attack papers (2018-2024)

---

Good luck with your viva! 🎓
