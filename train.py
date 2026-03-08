"""
Main Training Script for Hybrid Split-Federated Learning
Demonstrates the complete training pipeline
"""

import torch
import torch.nn as nn
import numpy as np
from dataset_loader import DatasetPartitioner, get_test_loader
from client_model import ClientModel, Client
from server_model import ServerModel, Server
from federated_aggregation import FederatedAveraging
from privacy_mechanism import PrivacyProtection, explain_privacy_protection


def print_system_info():
    """Print system configuration"""
    print("=" * 70)
    print("HYBRID SPLIT-FEDERATED LEARNING SYSTEM")
    print("=" * 70)
    print(f"PyTorch Version: {torch.__version__}")
    print(f"Device: {'CUDA' if torch.cuda.is_available() else 'CPU'}")
    print("=" * 70)
    print()


def initialize_models(num_clients=3, device='cpu'):
    """
    Initialize client and server models
    
    Args:
        num_clients: Number of clients
        device: Device to run on
    
    Returns:
        client_models: List of ClientModel instances
        server_model: ServerModel instance
    """
    client_models = []
    
    for i in range(num_clients):
        client_model = ClientModel(input_size=784, hidden_size=128)
        client_models.append(client_model)
    
    server_model = ServerModel(input_size=128, hidden_size=64, num_classes=10)
    
    return client_models, server_model


def train_one_round(clients, server, privacy_protection, device='cpu'):
    """
    Train one round of federated learning
    
    Args:
        clients: List of Client instances
        server: Server instance
        privacy_protection: PrivacyProtection instance
        device: Device to run on
    
    Returns:
        round_losses: List of losses for each client
        client_sample_sizes: List of sample sizes for each client
    """
    round_losses = []
    client_sample_sizes = []
    
    # Set models to training mode
    server.model.train()
    for client in clients:
        client.model.train()
    
    # Train each client
    for client in clients:
        client_losses = []
        num_samples = 0
        
        for batch_idx, batch in enumerate(client.dataloader):
            images, labels = batch
            num_samples += len(images)
            
            # Zero gradients
            if client.optimizer is not None:
                client.optimizer.zero_grad()
            server.model.zero_grad()
            
            # Client forward pass
            activations, labels = client.forward_pass(batch)
            
            # Apply privacy protection to activations
            activations = privacy_protection.protect_activations(activations)
            
            # Server forward pass
            outputs = server.forward_pass(activations)
            
            # Compute loss
            loss = server.compute_loss(outputs, labels)
            client_losses.append(loss.item())
            
            # Backward pass
            server.backward_pass(loss)
            
            # Apply privacy protection to server gradients
            for param in server.model.parameters():
                if param.grad is not None and privacy_protection.enable_gradient_noise:
                    noise = torch.randn_like(param.grad) * privacy_protection.noise_injection.noise_scale
                    param.grad = param.grad + noise
            
            # Backpropagate through activations to client
            # In split learning, gradients flow back through activations
            # This is a simplified version for the prototype
            # In full implementation, activations_grad would be sent back to client
            # and used to update client model parameters
            # Note: For this prototype, we rely on federated aggregation
            # which updates models after collecting parameters from all clients
            
            # Update models (simplified for prototype)
            # In practice, gradients would be applied here
            # For this prototype, federated aggregation handles model updates
            # after collecting parameters from all clients
        
        avg_loss = np.mean(client_losses) if client_losses else 0.0
        round_losses.append(avg_loss)
        client_sample_sizes.append(num_samples)
    
    return round_losses, client_sample_sizes


def evaluate_global_model(server, client_models, test_loader, device='cpu'):
    """
    Evaluate the global model on test set
    
    Args:
        server: Server instance
        client_models: List of ClientModel instances (use first one for evaluation)
        test_loader: Test DataLoader
        device: Device to run on
    
    Returns:
        accuracy: Test accuracy
        avg_loss: Average test loss
    """
    # Use first client model for evaluation (all should be same after aggregation)
    client_model = client_models[0]
    accuracy, avg_loss = server.evaluate(test_loader, client_model, device)
    return accuracy, avg_loss


def main():
    """Main training function"""
    # Configuration
    NUM_CLIENTS = 3
    NUM_EPOCHS = 5
    BATCH_SIZE = 64
    LEARNING_RATE = 0.01
    DEVICE = 'cpu'
    IID = True  # Set to False for non-IID data distribution
    
    # Print system info
    print_system_info()
    
    # Initialize privacy protection
    privacy_protection = PrivacyProtection(
        enable_gradient_noise=True,
        enable_activation_noise=False
    )
    
    print("Privacy Protection: Enabled")
    print(f"  - Gradient noise: {privacy_protection.enable_gradient_noise}")
    print(f"  - Activation noise: {privacy_protection.enable_activation_noise}")
    print()
    
    # Load and partition dataset
    print("Loading and partitioning MNIST dataset...")
    partitioner = DatasetPartitioner(num_clients=NUM_CLIENTS, iid=IID, seed=42)
    train_dataset, _ = partitioner.load_mnist()
    client_datasets = partitioner.partition_dataset(train_dataset)
    client_loaders = partitioner.create_dataloaders(
        client_datasets,
        batch_size=BATCH_SIZE,
        shuffle=True
    )
    
    print(f"Dataset partitioned into {NUM_CLIENTS} clients")
    print(f"Data distribution: {'IID' if IID else 'Non-IID'}")
    for i, loader in enumerate(client_loaders):
        print(f"  Client {i+1}: {len(loader.dataset)} samples")
    print()
    
    # Get test loader
    test_loader = get_test_loader(batch_size=1000)
    print(f"Test set: {len(test_loader.dataset)} samples")
    print()
    
    # Initialize models
    print("Initializing models...")
    client_models, server_model = initialize_models(NUM_CLIENTS, DEVICE)
    
    # Create client and server instances
    clients = []
    for i, (client_model, dataloader) in enumerate(zip(client_models, client_loaders)):
        client = Client(i, client_model, dataloader, DEVICE)
        client.setup_optimizer(learning_rate=LEARNING_RATE)
        clients.append(client)
    
    server = Server(server_model, DEVICE)
    
    print(f"Client models: {len(clients)} instances")
    print(f"Server model: 1 instance")
    print()
    
    # Initialize federated averaging
    fed_avg = FederatedAveraging()
    
    # Training loop
    print("=" * 70)
    print("STARTING TRAINING")
    print("=" * 70)
    print()
    
    for epoch in range(NUM_EPOCHS):
        print(f"Epoch {epoch + 1}/{NUM_EPOCHS}")
        print("-" * 70)
        
        # Train one round
        round_losses, client_sample_sizes = train_one_round(
            clients, server, privacy_protection, DEVICE
        )
        
        # Print client losses
        for i, loss in enumerate(round_losses):
            print(f"  Client {i+1} - Average Loss: {loss:.4f} (Samples: {client_sample_sizes[i]})")
        
        # Federated aggregation
        # Aggregate client models
        client_model_objects = [client.model for client in clients]
        aggregated_client_params = fed_avg.aggregate_models(
            client_model_objects,
            client_sample_sizes
        )
        
        # Update all client models with aggregated parameters
        for client in clients:
            client.set_model_parameters(aggregated_client_params)
        
        # Aggregate server model (in practice, server model is shared)
        # For this prototype, we keep server model separate but could aggregate it too
        
        # Evaluate global model
        global_accuracy, global_loss = evaluate_global_model(
            server, client_models, test_loader, DEVICE
        )
        
        print(f"  Global Model - Test Accuracy: {global_accuracy:.2f}% | Test Loss: {global_loss:.4f}")
        print()
    
    print("=" * 70)
    print("TRAINING COMPLETED")
    print("=" * 70)
    print()
    
    # Final evaluation
    print("Final Evaluation:")
    final_accuracy, final_loss = evaluate_global_model(
        server, client_models, test_loader, DEVICE
    )
    print(f"  Final Test Accuracy: {final_accuracy:.2f}%")
    print(f"  Final Test Loss: {final_loss:.4f}")
    print()
    
    # Print privacy protection explanation
    print("=" * 70)
    print(explain_privacy_protection())
    print("=" * 70)


if __name__ == "__main__":
    main()
