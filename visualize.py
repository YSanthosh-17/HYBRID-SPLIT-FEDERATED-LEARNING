"""
Visualization Script for Hybrid Split-Federated Learning
Generates graphs and visual representations of the project
"""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
from matplotlib.patches import Rectangle, Circle, Arrow
import matplotlib.patches as mpatches


def create_architecture_diagram():
    """Create architecture diagram showing client-server split"""
    fig, ax = plt.subplots(1, 1, figsize=(16, 10))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 10)
    ax.axis('off')
    
    # Title
    ax.text(8, 9.5, 'Hybrid Split-Federated Learning Architecture', 
            ha='center', va='top', fontsize=20, fontweight='bold')
    
    # Client 1
    client1_box = FancyBboxPatch((0.5, 6), 2, 2.5, boxstyle="round,pad=0.1", 
                                 edgecolor='blue', facecolor='lightblue', linewidth=2)
    ax.add_patch(client1_box)
    ax.text(1.5, 7.75, 'Client 1', ha='center', va='center', fontsize=12, fontweight='bold')
    ax.text(1.5, 7.25, 'Local Data', ha='center', va='center', fontsize=10)
    ax.text(1.5, 6.75, '(MNIST)', ha='center', va='center', fontsize=9, style='italic')
    
    # Client 1 Model
    client1_model = FancyBboxPatch((0.3, 4), 2.4, 1.5, boxstyle="round,pad=0.05",
                                   edgecolor='darkblue', facecolor='lightcyan', linewidth=1.5)
    ax.add_patch(client1_model)
    ax.text(1.5, 5, 'Client Model', ha='center', va='center', fontsize=9, fontweight='bold')
    ax.text(1.5, 4.5, 'Input→Linear→ReLU', ha='center', va='center', fontsize=8)
    
    # Client 2
    client2_box = FancyBboxPatch((6.5, 6), 2, 2.5, boxstyle="round,pad=0.1",
                                 edgecolor='blue', facecolor='lightblue', linewidth=2)
    ax.add_patch(client2_box)
    ax.text(7.5, 7.75, 'Client 2', ha='center', va='center', fontsize=12, fontweight='bold')
    ax.text(7.5, 7.25, 'Local Data', ha='center', va='center', fontsize=10)
    ax.text(7.5, 6.75, '(MNIST)', ha='center', va='center', fontsize=9, style='italic')
    
    # Client 2 Model
    client2_model = FancyBboxPatch((6.3, 4), 2.4, 1.5, boxstyle="round,pad=0.05",
                                   edgecolor='darkblue', facecolor='lightcyan', linewidth=1.5)
    ax.add_patch(client2_model)
    ax.text(7.5, 5, 'Client Model', ha='center', va='center', fontsize=9, fontweight='bold')
    ax.text(7.5, 4.5, 'Input→Linear→ReLU', ha='center', va='center', fontsize=8)
    
    # Client 3
    client3_box = FancyBboxPatch((12.5, 6), 2, 2.5, boxstyle="round,pad=0.1",
                                 edgecolor='blue', facecolor='lightblue', linewidth=2)
    ax.add_patch(client3_box)
    ax.text(13.5, 7.75, 'Client 3', ha='center', va='center', fontsize=12, fontweight='bold')
    ax.text(13.5, 7.25, 'Local Data', ha='center', va='center', fontsize=10)
    ax.text(13.5, 6.75, '(MNIST)', ha='center', va='center', fontsize=9, style='italic')
    
    # Client 3 Model
    client3_model = FancyBboxPatch((12.3, 4), 2.4, 1.5, boxstyle="round,pad=0.05",
                                   edgecolor='darkblue', facecolor='lightcyan', linewidth=1.5)
    ax.add_patch(client3_model)
    ax.text(13.5, 5, 'Client Model', ha='center', va='center', fontsize=9, fontweight='bold')
    ax.text(13.5, 4.5, 'Input→Linear→ReLU', ha='center', va='center', fontsize=8)
    
    # Arrows from clients to server
    arrow1 = FancyArrowPatch((2.5, 4.75), (4.5, 2.5), arrowstyle='->', 
                             mutation_scale=20, color='green', linewidth=2)
    ax.add_patch(arrow1)
    ax.text(3.5, 3.8, 'Activations', ha='center', va='center', fontsize=8, 
            bbox=dict(boxstyle='round,pad=0.3', facecolor='lightgreen', alpha=0.7))
    
    arrow2 = FancyArrowPatch((8.5, 4.75), (6.5, 2.5), arrowstyle='->',
                             mutation_scale=20, color='green', linewidth=2)
    ax.add_patch(arrow2)
    ax.text(7.5, 3.8, 'Activations', ha='center', va='center', fontsize=8,
            bbox=dict(boxstyle='round,pad=0.3', facecolor='lightgreen', alpha=0.7))
    
    arrow3 = FancyArrowPatch((14.5, 4.75), (11.5, 2.5), arrowstyle='->',
                             mutation_scale=20, color='green', linewidth=2)
    ax.add_patch(arrow3)
    ax.text(13, 3.8, 'Activations', ha='center', va='center', fontsize=8,
            bbox=dict(boxstyle='round,pad=0.3', facecolor='lightgreen', alpha=0.7))
    
    # Server
    server_box = FancyBboxPatch((4, 0.5), 8, 2, boxstyle="round,pad=0.1",
                                edgecolor='red', facecolor='lightcoral', linewidth=3)
    ax.add_patch(server_box)
    ax.text(8, 2, 'Central Server', ha='center', va='center', fontsize=14, fontweight='bold')
    
    # Server components
    server_model_box = FancyBboxPatch((4.5, 1.2), 3.5, 0.6, boxstyle="round,pad=0.05",
                                      edgecolor='darkred', facecolor='mistyrose', linewidth=1.5)
    ax.add_patch(server_model_box)
    ax.text(6.25, 1.5, 'Server Model: Linear→ReLU→Output', ha='center', va='center', fontsize=8)
    
    fedavg_box = FancyBboxPatch((8.5, 1.2), 3, 0.6, boxstyle="round,pad=0.05",
                                 edgecolor='darkred', facecolor='mistyrose', linewidth=1.5)
    ax.add_patch(fedavg_box)
    ax.text(10, 1.5, 'FedAvg Aggregation', ha='center', va='center', fontsize=8, fontweight='bold')
    
    privacy_box = FancyBboxPatch((4.5, 0.6), 7, 0.5, boxstyle="round,pad=0.05",
                                 edgecolor='purple', facecolor='lavender', linewidth=1.5)
    ax.add_patch(privacy_box)
    ax.text(8, 0.85, 'Privacy: Noise Injection', ha='center', va='center', fontsize=8, 
            style='italic', color='purple')
    
    # Legend
    legend_elements = [
        mpatches.Patch(facecolor='lightblue', edgecolor='blue', label='Client Node'),
        mpatches.Patch(facecolor='lightcoral', edgecolor='red', label='Server Node'),
        mpatches.Patch(facecolor='lightgreen', edgecolor='green', label='Data Flow (Activations)'),
        mpatches.Patch(facecolor='lavender', edgecolor='purple', label='Privacy Mechanism')
    ]
    ax.legend(handles=legend_elements, loc='upper right', fontsize=9)
    
    plt.tight_layout()
    plt.savefig('architecture_diagram.png', dpi=300, bbox_inches='tight')
    print("✓ Architecture diagram saved as 'architecture_diagram.png'")
    plt.close()


def create_workflow_diagram():
    """Create workflow diagram showing training process"""
    fig, ax = plt.subplots(1, 1, figsize=(14, 10))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 10)
    ax.axis('off')
    
    # Title
    ax.text(7, 9.5, 'Training Workflow: Hybrid Split-Federated Learning', 
            ha='center', va='top', fontsize=18, fontweight='bold')
    
    # Steps
    steps = [
        ("1. Initialize", 2, 8, "Partition dataset\nInitialize models"),
        ("2. Client Forward", 2, 6.5, "Load batch\nRun client layers\nGenerate activations"),
        ("3. Transmit", 2, 5, "Send activations\nto server"),
        ("4. Server Forward", 7, 6.5, "Receive activations\nRun server layers\nCompute loss"),
        ("5. Backprop", 7, 5, "Compute gradients\nBackpropagate"),
        ("6. Aggregate", 11, 6.5, "Collect parameters\nFedAvg aggregation"),
        ("7. Update", 11, 5, "Update global model\nDistribute to clients"),
        ("8. Repeat", 7, 3.5, "Next epoch")
    ]
    
    colors = ['lightblue', 'lightgreen', 'lightyellow', 'lightcoral', 
              'lightpink', 'lightcyan', 'wheat', 'lavender']
    
    for i, (label, x, y, text) in enumerate(steps):
        box = FancyBboxPatch((x-0.8, y-0.6), 1.6, 1.2, boxstyle="round,pad=0.1",
                            edgecolor='black', facecolor=colors[i], linewidth=1.5)
        ax.add_patch(box)
        ax.text(x, y+0.3, label, ha='center', va='center', fontsize=10, fontweight='bold')
        ax.text(x, y-0.2, text, ha='center', va='center', fontsize=8)
    
    # Arrows
    arrows = [
        ((2, 7.4), (2, 7.1)),  # 1 to 2
        ((2, 6.4), (2, 5.6)),  # 2 to 3
        ((3.6, 5), (6.4, 5)),  # 3 to 4
        ((7, 5.6), (7, 5.4)),  # 4 to 5
        ((8.4, 5), (10.6, 5)), # 5 to 6
        ((11, 5.6), (11, 5.4)), # 6 to 7
        ((9.2, 5), (4.8, 3.5)), # 7 to 8 (loop)
        ((7, 4.1), (7, 3.9))    # 8 to 2 (loop)
    ]
    
    for (x1, y1), (x2, y2) in arrows:
        arrow = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='->',
                               mutation_scale=15, color='black', linewidth=1.5)
        ax.add_patch(arrow)
    
    plt.tight_layout()
    plt.savefig('workflow_diagram.png', dpi=300, bbox_inches='tight')
    print("✓ Workflow diagram saved as 'workflow_diagram.png'")
    plt.close()


def create_model_architecture():
    """Create detailed neural network architecture diagram"""
    fig, ax = plt.subplots(1, 1, figsize=(14, 8))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 8)
    ax.axis('off')
    
    # Title
    ax.text(7, 7.5, 'Neural Network Architecture (Split at Layer 2)', 
            ha='center', va='top', fontsize=16, fontweight='bold')
    
    # Client side
    ax.text(3.5, 6.5, 'CLIENT SIDE', ha='center', va='center', fontsize=12, 
            fontweight='bold', bbox=dict(boxstyle='round,pad=0.5', facecolor='lightblue'))
    
    # Layers on client
    client_layers = [
        ("Input", 784, 1, 5.5),
        ("Flatten", 784, 2.5, 5.5),
        ("Linear", "784→128", 4, 5.5),
        ("ReLU", "", 5.5, 5.5)
    ]
    
    for i, (name, size, x, y) in enumerate(client_layers):
        box = FancyBboxPatch((x-0.6, y-0.4), 1.2, 0.8, boxstyle="round,pad=0.05",
                            edgecolor='blue', facecolor='lightblue', linewidth=1.5)
        ax.add_patch(box)
        ax.text(x, y+0.15, name, ha='center', va='center', fontsize=9, fontweight='bold')
        if size:
            ax.text(x, y-0.15, str(size), ha='center', va='center', fontsize=7)
        
        if i < len(client_layers) - 1:
            arrow = FancyArrowPatch((x+0.6, y), (x+1.4, y), arrowstyle='->',
                                   mutation_scale=10, color='blue', linewidth=1)
            ax.add_patch(arrow)
    
    # Split point
    ax.plot([6.5, 6.5], [4.5, 6.5], 'k--', linewidth=2)
    ax.text(6.5, 5.5, 'SPLIT\nPOINT', ha='center', va='center', fontsize=10,
            fontweight='bold', bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.7))
    
    # Server side
    ax.text(10.5, 6.5, 'SERVER SIDE', ha='center', va='center', fontsize=12,
            fontweight='bold', bbox=dict(boxstyle='round,pad=0.5', facecolor='lightcoral'))
    
    # Layers on server
    server_layers = [
        ("Linear", "128→64", 9, 5.5),
        ("ReLU", "", 10.5, 5.5),
        ("Linear", "64→10", 12, 5.5),
        ("Output", "10 classes", 13.5, 5.5)
    ]
    
    for i, (name, size, x, y) in enumerate(server_layers):
        box = FancyBboxPatch((x-0.6, y-0.4), 1.2, 0.8, boxstyle="round,pad=0.05",
                            edgecolor='red', facecolor='lightcoral', linewidth=1.5)
        ax.add_patch(box)
        ax.text(x, y+0.15, name, ha='center', va='center', fontsize=9, fontweight='bold')
        if size:
            ax.text(x, y-0.15, str(size), ha='center', va='center', fontsize=7)
        
        if i < len(server_layers) - 1:
            arrow = FancyArrowPatch((x+0.6, y), (x+1.4, y), arrowstyle='->',
                                   mutation_scale=10, color='red', linewidth=1)
            ax.add_patch(arrow)
    
    # Activations flow
    arrow_act = FancyArrowPatch((6.1, 5.5), (8.4, 5.5), arrowstyle='->',
                               mutation_scale=15, color='green', linewidth=2)
    ax.add_patch(arrow_act)
    ax.text(7.25, 5.8, 'Activations\n(128-dim)', ha='center', va='center', fontsize=8,
            bbox=dict(boxstyle='round,pad=0.3', facecolor='lightgreen', alpha=0.7))
    
    # Parameter counts
    ax.text(3.5, 4, 'Parameters: ~100K', ha='center', va='center', fontsize=9,
            bbox=dict(boxstyle='round,pad=0.3', facecolor='lightblue', alpha=0.5))
    ax.text(10.5, 4, 'Parameters: ~8K', ha='center', va='center', fontsize=9,
            bbox=dict(boxstyle='round,pad=0.3', facecolor='lightcoral', alpha=0.5))
    
    plt.tight_layout()
    plt.savefig('model_architecture.png', dpi=300, bbox_inches='tight')
    print("✓ Model architecture diagram saved as 'model_architecture.png'")
    plt.close()


def create_training_curves_example():
    """Create example training curves (simulated data)"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Simulated training data
    epochs = np.arange(1, 6)
    accuracy = [45.2, 62.5, 71.9, 78.3, 82.7]
    loss = [2.15, 1.45, 1.12, 0.89, 0.72]
    
    # Accuracy plot
    ax1.plot(epochs, accuracy, 'b-o', linewidth=2, markersize=8, label='Test Accuracy')
    ax1.axhline(y=80, color='r', linestyle='--', linewidth=1, label='Target (80%)')
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Accuracy (%)', fontsize=12)
    ax1.set_title('Model Accuracy Over Training', fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    ax1.set_ylim(40, 90)
    
    # Loss plot
    ax2.plot(epochs, loss, 'r-s', linewidth=2, markersize=8, label='Test Loss')
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Loss', fontsize=12)
    ax2.set_title('Model Loss Over Training', fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    ax2.set_ylim(0, 2.5)
    
    plt.tight_layout()
    plt.savefig('training_curves.png', dpi=300, bbox_inches='tight')
    print("✓ Training curves saved as 'training_curves.png'")
    plt.close()


def create_comparison_chart():
    """Create comparison chart of FL, SL, and SFL"""
    fig, ax = plt.subplots(1, 1, figsize=(12, 6))
    
    approaches = ['Federated\nLearning', 'Split\nLearning', 'Hybrid SFL\n(Our Approach)']
    communication = [400, 32, 32]  # KB per batch
    scalability = [8, 3, 8]  # Score out of 10
    privacy = [6, 8, 9]  # Score out of 10
    
    x = np.arange(len(approaches))
    width = 0.25
    
    bars1 = ax.bar(x - width, communication, width, label='Communication (KB)', 
                   color='lightblue', edgecolor='blue', linewidth=1.5)
    bars2 = ax.bar(x, [s*40 for s in scalability], width, label='Scalability (×4)', 
                   color='lightgreen', edgecolor='green', linewidth=1.5)
    bars3 = ax.bar(x + width, [p*40 for p in privacy], width, label='Privacy (×4)', 
                   color='lightcoral', edgecolor='red', linewidth=1.5)
    
    ax.set_xlabel('Approach', fontsize=12)
    ax.set_ylabel('Value', fontsize=12)
    ax.set_title('Comparison: FL vs SL vs Hybrid SFL', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(approaches)
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    
    # Add value labels
    for bars in [bars1, bars2, bars3]:
        for bar in bars:
            height = bar.get_height()
            if bars == bars1:
                label = f'{int(height)}KB'
            else:
                label = f'{int(height/40)}'
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   label, ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    plt.savefig('comparison_chart.png', dpi=300, bbox_inches='tight')
    print("✓ Comparison chart saved as 'comparison_chart.png'")
    plt.close()


def create_privacy_mechanism_diagram():
    """Create diagram showing privacy protection mechanism"""
    fig, ax = plt.subplots(1, 1, figsize=(12, 6))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 6)
    ax.axis('off')
    
    # Title
    ax.text(6, 5.5, 'Privacy Protection: Noise Injection', 
            ha='center', va='top', fontsize=16, fontweight='bold')
    
    # Original data
    ax.text(2, 4.5, 'Original\nGradient', ha='center', va='center', fontsize=11,
            bbox=dict(boxstyle='round,pad=0.5', facecolor='lightblue', edgecolor='blue'))
    
    # Plus noise
    ax.text(4.5, 4.5, '+', ha='center', va='center', fontsize=20, fontweight='bold')
    
    # Noise
    ax.text(7, 4.5, 'Gaussian\nNoise\nN(0, σ²)', ha='center', va='center', fontsize=10,
            bbox=dict(boxstyle='round,pad=0.5', facecolor='lightyellow', edgecolor='orange'))
    
    # Equals
    ax.text(9.5, 4.5, '=', ha='center', va='center', fontsize=20, fontweight='bold')
    
    # Protected data
    ax.text(11, 4.5, 'Protected\nGradient', ha='center', va='center', fontsize=11,
            bbox=dict(boxstyle='round,pad=0.5', facecolor='lightgreen', edgecolor='green'))
    
    # Arrow
    arrow = FancyArrowPatch((6, 3.5), (6, 2.5), arrowstyle='->',
                           mutation_scale=20, color='purple', linewidth=2)
    ax.add_patch(arrow)
    
    # Protection benefits
    benefits = [
        "✓ Data Reconstruction\n   Attacks Mitigated",
        "✓ Membership Inference\n   Attacks Reduced",
        "✓ Property Inference\n   Attacks Obscured"
    ]
    
    y_pos = 2
    for i, benefit in enumerate(benefits):
        ax.text(2 + i*4, y_pos, benefit, ha='center', va='center', fontsize=9,
                bbox=dict(boxstyle='round,pad=0.3', facecolor='lavender', alpha=0.7))
    
    # Trade-off note
    ax.text(6, 0.8, 'Trade-off: Higher noise → Better privacy, Lower accuracy', 
            ha='center', va='center', fontsize=10, style='italic',
            bbox=dict(boxstyle='round,pad=0.5', facecolor='wheat', alpha=0.7))
    
    plt.tight_layout()
    plt.savefig('privacy_mechanism.png', dpi=300, bbox_inches='tight')
    print("✓ Privacy mechanism diagram saved as 'privacy_mechanism.png'")
    plt.close()


def main():
    """Generate all visualizations"""
    print("=" * 70)
    print("GENERATING VISUAL REPRESENTATIONS")
    print("=" * 70)
    print()
    
    try:
        create_architecture_diagram()
        create_workflow_diagram()
        create_model_architecture()
        create_training_curves_example()
        create_comparison_chart()
        create_privacy_mechanism_diagram()
        
        print()
        print("=" * 70)
        print("ALL VISUALIZATIONS GENERATED SUCCESSFULLY!")
        print("=" * 70)
        print()
        print("Generated files:")
        print("  1. architecture_diagram.png - System architecture")
        print("  2. workflow_diagram.png - Training workflow")
        print("  3. model_architecture.png - Neural network structure")
        print("  4. training_curves.png - Example training progress")
        print("  5. comparison_chart.png - FL vs SL vs SFL comparison")
        print("  6. privacy_mechanism.png - Privacy protection visualization")
        print()
        
    except Exception as e:
        print(f"Error generating visualizations: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
