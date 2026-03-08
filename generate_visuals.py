"""
Simple Visualization Generator
Creates text-based and simple visual representations
"""

import os
import subprocess
import sys

def create_html_visualization():
    """Create HTML file with visual representations"""
    html_content = """
<!DOCTYPE html>
<html>
<head>
    <title>Hybrid Split-Federated Learning - Visualizations</title>
    <style>
        body {
            font-family: Arial, sans-serif;
            margin: 20px;
            background-color: #f5f5f5;
        }
        .container {
            max-width: 1200px;
            margin: 0 auto;
            background-color: white;
            padding: 20px;
            border-radius: 10px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        }
        h1 {
            color: #2c3e50;
            text-align: center;
            border-bottom: 3px solid #3498db;
            padding-bottom: 10px;
        }
        h2 {
            color: #34495e;
            margin-top: 30px;
            border-left: 5px solid #3498db;
            padding-left: 10px;
        }
        .diagram {
            background-color: #ecf0f1;
            padding: 20px;
            border-radius: 5px;
            margin: 20px 0;
            font-family: 'Courier New', monospace;
            white-space: pre;
            overflow-x: auto;
        }
        .architecture-box {
            display: inline-block;
            padding: 10px 15px;
            margin: 5px;
            border-radius: 5px;
            border: 2px solid;
            text-align: center;
            font-weight: bold;
        }
        .client { background-color: #3498db; color: white; border-color: #2980b9; }
        .server { background-color: #e74c3c; color: white; border-color: #c0392b; }
        .data-flow { background-color: #2ecc71; color: white; border-color: #27ae60; }
        .privacy { background-color: #9b59b6; color: white; border-color: #8e44ad; }
        table {
            width: 100%;
            border-collapse: collapse;
            margin: 20px 0;
        }
        th, td {
            border: 1px solid #ddd;
            padding: 12px;
            text-align: left;
        }
        th {
            background-color: #3498db;
            color: white;
        }
        tr:nth-child(even) {
            background-color: #f2f2f2;
        }
        .metric {
            display: inline-block;
            margin: 10px;
            padding: 15px;
            background-color: #ecf0f1;
            border-radius: 5px;
            text-align: center;
            min-width: 150px;
        }
        .metric-value {
            font-size: 24px;
            font-weight: bold;
            color: #3498db;
        }
        .metric-label {
            font-size: 14px;
            color: #7f8c8d;
            margin-top: 5px;
        }
    </style>
</head>
<body>
    <div class="container">
        <h1>Hybrid Split-Federated Learning: Visual Representations</h1>
        
        <h2>1. System Architecture</h2>
        <div class="diagram">
┌─────────────────────────────────────────────────────────────────────────┐
│              HYBRID SPLIT-FEDERATED LEARNING ARCHITECTURE               │
└─────────────────────────────────────────────────────────────────────────┘

    ┌──────────────┐      ┌──────────────┐      ┌──────────────┐
    │   Client 1   │      │   Client 2   │      │   Client 3   │
    │              │      │              │      │              │
    │  Local Data  │      │  Local Data  │      │  Local Data  │
    │  (MNIST)     │      │  (MNIST)     │      │  (MNIST)     │
    └──────┬───────┘      └──────┬───────┘      └──────┬───────┘
           │                     │                     │
           │  Client Model       │  Client Model       │  Client Model
           │  (Layers 1-2)       │  (Layers 1-2)       │  (Layers 1-2)
           │                     │                     │
           │  Activations        │  Activations        │  Activations
           │                     │                     │
           └──────────┬──────────┴──────────┬──────────┘
                      │                     │
            ┌─────────▼─────────────────────▼─────────┐
            │         CENTRAL SERVER                  │
            │                                         │
            │    Server Model (Layers 3-4)            │
            │    Loss Computation                     │
            │    Backpropagation                      │
            │                                         │
            │    Federated Aggregation (FedAvg)       │
            │                                         │
            │    Privacy: Noise Injection             │
            └─────────────────────────────────────────┘
        </div>

        <h2>2. Neural Network Architecture</h2>
        <div class="diagram">
CLIENT SIDE                    SPLIT POINT              SERVER SIDE
─────────────────              ───────────              ───────────

Input (28×28 = 784)
    ↓
Flatten (784)
    ↓
Linear (784 → 128)  ──────────►  Activations  ───────►  Linear (128 → 64)
    ↓                (128-dim)                  (128)      ↓
ReLU                                                         ReLU
    ↓                                                          ↓
[Client Output]                                            Linear (64 → 10)
                                                              ↓
                                                         Output (10 classes)
        </div>

        <h2>3. Training Workflow</h2>
        <ol style="line-height: 2;">
            <li><strong>Initialization:</strong> Partition dataset, initialize models</li>
            <li><strong>Client Forward Pass:</strong> Each client processes local batch through client layers</li>
            <li><strong>Activation Transmission:</strong> Send intermediate activations to server</li>
            <li><strong>Server Forward Pass:</strong> Server completes forward pass, computes loss</li>
            <li><strong>Backpropagation:</strong> Compute gradients, backpropagate</li>
            <li><strong>Federated Aggregation:</strong> Collect parameters from all clients, compute FedAvg</li>
            <li><strong>Model Update:</strong> Update global model, distribute to clients</li>
            <li><strong>Repeat:</strong> Continue for next epoch</li>
        </ol>

        <h2>4. Comparison: FL vs SL vs Hybrid SFL</h2>
        <table>
            <tr>
                <th>Feature</th>
                <th>Federated Learning</th>
                <th>Split Learning</th>
                <th>Hybrid SFL (Our Approach)</th>
            </tr>
            <tr>
                <td><strong>Communication</strong></td>
                <td>Full model (~400 KB)</td>
                <td>Activations (~32 KB)</td>
                <td>Activations (~32 KB)</td>
            </tr>
            <tr>
                <td><strong>Scalability</strong></td>
                <td>High (parallel)</td>
                <td>Low (sequential)</td>
                <td>High (parallel)</td>
            </tr>
            <tr>
                <td><strong>Privacy</strong></td>
                <td>Medium</td>
                <td>High</td>
                <td>High</td>
            </tr>
            <tr>
                <td><strong>Processing</strong></td>
                <td>Parallel</td>
                <td>Sequential</td>
                <td>Parallel</td>
            </tr>
        </table>

        <h2>5. Privacy Protection Mechanism</h2>
        <div style="text-align: center; margin: 20px 0;">
            <div class="architecture-box client">Original Gradient</div>
            <span style="font-size: 24px; margin: 0 10px;">+</span>
            <div class="architecture-box privacy">Gaussian Noise N(0, σ²)</div>
            <span style="font-size: 24px; margin: 0 10px;">=</span>
            <div class="architecture-box data-flow">Protected Gradient</div>
        </div>
        
        <h3>Protection Against:</h3>
        <ul style="line-height: 2;">
            <li>✓ <strong>Data Reconstruction Attacks:</strong> Noise makes reverse-engineering difficult</li>
            <li>✓ <strong>Membership Inference Attacks:</strong> Reduces ability to determine training set membership</li>
            <li>✓ <strong>Property Inference Attacks:</strong> Obscures statistical patterns</li>
        </ul>
        
        <p><strong>Trade-off:</strong> Higher noise → Better privacy, Lower accuracy</p>

        <h2>6. System Metrics</h2>
        <div style="text-align: center;">
            <div class="metric">
                <div class="metric-value">3</div>
                <div class="metric-label">Clients</div>
            </div>
            <div class="metric">
                <div class="metric-value">~32 KB</div>
                <div class="metric-label">Communication per Batch</div>
            </div>
            <div class="metric">
                <div class="metric-value">~108K</div>
                <div class="metric-label">Total Parameters</div>
            </div>
            <div class="metric">
                <div class="metric-value">12.5×</div>
                <div class="metric-label">Less Communication vs FL</div>
            </div>
        </div>

        <h2>7. Example Training Progress</h2>
        <table>
            <tr>
                <th>Epoch</th>
                <th>Test Accuracy (%)</th>
                <th>Test Loss</th>
                <th>Status</th>
            </tr>
            <tr>
                <td>1</td>
                <td>45.23</td>
                <td>1.9876</td>
                <td>Initial</td>
            </tr>
            <tr>
                <td>2</td>
                <td>62.45</td>
                <td>1.4523</td>
                <td>Improving</td>
            </tr>
            <tr>
                <td>3</td>
                <td>71.89</td>
                <td>1.1234</td>
                <td>Improving</td>
            </tr>
            <tr>
                <td>4</td>
                <td>78.34</td>
                <td>0.8921</td>
                <td>Improving</td>
            </tr>
            <tr>
                <td>5</td>
                <td>82.67</td>
                <td>0.7234</td>
                <td>Final</td>
            </tr>
        </table>

        <h2>8. Key Advantages</h2>
        <div style="background-color: #d5f4e6; padding: 15px; border-radius: 5px; margin: 20px 0;">
            <ul style="line-height: 2;">
                <li>✅ <strong>Reduced Communication:</strong> Only activations transmitted (12.5× less than FL)</li>
                <li>✅ <strong>Better Scalability:</strong> Parallel processing unlike sequential SL</li>
                <li>✅ <strong>Enhanced Privacy:</strong> No raw data transmission + noise injection</li>
                <li>✅ <strong>Attack Mitigation:</strong> Protects against reconstruction, membership, and property inference attacks</li>
                <li>✅ <strong>Flexible Architecture:</strong> Supports both IID and non-IID data distributions</li>
            </ul>
        </div>

        <footer style="text-align: center; margin-top: 40px; padding-top: 20px; border-top: 2px solid #ecf0f1; color: #7f8c8d;">
            <p>Hybrid Split-Federated Learning System - Capstone Project</p>
            <p>Generated automatically for mid-evaluation presentation</p>
        </footer>
    </div>
</body>
</html>
    """
    
    with open('visualizations.html', 'w', encoding='utf-8') as f:
        f.write(html_content)
    
    print("[OK] HTML visualization created: visualizations.html")
    return True


def create_text_diagrams():
    """Create text-based diagrams"""
    diagrams = {
        'architecture.txt': """
================================================================================
                    HYBRID SPLIT-FEDERATED LEARNING ARCHITECTURE
================================================================================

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
    ┌─────────────▼─────────────────────▼──────────┐
    │                                               │
    │            CENTRAL SERVER                     │
    │                                               │
    │    Server Model (Layers 3-4)                 │
    │    Loss Computation                          │
    │    Backpropagation                           │
    │                                               │
    │    Federated Aggregation (FedAvg)            │
    │                                               │
    │    Privacy: Noise Injection                  │
    │                                               │
    └───────────────────────────────────────────────┘

================================================================================
""",
        'workflow.txt': """
================================================================================
                            TRAINING WORKFLOW
================================================================================

1. INITIALIZATION
   ├─ Partition dataset among clients
   ├─ Initialize client models (first layers)
   └─ Initialize server model (remaining layers)

2. FOR EACH CLIENT (Parallel):
   ├─ Load local batch
   ├─ Forward pass through client layers
   ├─ Generate activations
   └─ Send activations to server

3. SERVER PROCESSING:
   ├─ Receive activations from all clients
   ├─ Forward pass through server layers
   ├─ Compute loss
   ├─ Backpropagation
   └─ Compute gradients

4. FEDERATED AGGREGATION:
   ├─ Collect model parameters from all clients
   ├─ Compute weighted average (FedAvg)
   └─ Update global model

5. MODEL DISTRIBUTION:
   ├─ Distribute updated model to all clients
   └─ Repeat for next epoch

================================================================================
""",
        'model_structure.txt': """
================================================================================
                        NEURAL NETWORK ARCHITECTURE
================================================================================

CLIENT SIDE                    SPLIT POINT              SERVER SIDE
─────────────────              ───────────              ───────────

Input (28×28 = 784)
    ↓
Flatten (784)
    ↓
Linear (784 → 128)  ──────────►  Activations  ───────►  Linear (128 → 64)
    ↓                (128-dim)                  (128)      ↓
ReLU                                                         ReLU
    ↓                                                          ↓
[Client Output]                                            Linear (64 → 10)
                                                              ↓
                                                         Output (10 classes)

PARAMETER COUNT:
────────────────
Client Model:  ~100K parameters
Server Model:  ~8K parameters
Total:         ~108K parameters

================================================================================
"""
    }
    
    for filename, content in diagrams.items():
        with open(filename, 'w', encoding='utf-8') as f:
            f.write(content)
        print(f"[OK] Created: {filename}")
    
    return True


def main():
    """Generate all visualizations"""
    print("=" * 70)
    print("GENERATING VISUAL REPRESENTATIONS")
    print("=" * 70)
    print()
    
    try:
        create_html_visualization()
        create_text_diagrams()
        
        print()
        print("=" * 70)
        print("ALL VISUALIZATIONS GENERATED SUCCESSFULLY!")
        print("=" * 70)
        print()
        print("Generated files:")
        print("  1. visualizations.html - Interactive HTML visualization")
        print("  2. architecture.txt - System architecture diagram")
        print("  3. workflow.txt - Training workflow diagram")
        print("  4. model_structure.txt - Neural network structure")
        print()
        print("Open 'visualizations.html' in a web browser to view!")
        print()
        
    except Exception as e:
        print(f"Error generating visualizations: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
