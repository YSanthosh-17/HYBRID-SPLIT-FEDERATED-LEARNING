"""
Server Model for Split-Federated Learning
Implements the remaining layers of the neural network that run on the server
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ServerModel(nn.Module):
    """
    Server-side neural network layers
    Runs the remaining part of the network on the server
    """
    
    def __init__(self, input_size=128, hidden_size=64, num_classes=10):
        """
        Initialize server model
        
        Args:
            input_size: Size of input (activations from client)
            hidden_size: Size of hidden layer
            num_classes: Number of output classes (10 for MNIST)
        """
        super(ServerModel, self).__init__()
        
        # Hidden layer
        self.fc2 = nn.Linear(input_size, hidden_size)
        
        # ReLU activation
        self.relu = nn.ReLU()
        
        # Output layer
        self.fc3 = nn.Linear(hidden_size, num_classes)
        
    def forward(self, activations):
        """
        Forward pass through server-side layers
        
        Args:
            activations: Intermediate activations from client (batch_size, input_size)
            
        Returns:
            output: Logits for classification (batch_size, num_classes)
        """
        # Hidden layer
        x = self.fc2(activations)  # (batch_size, hidden_size)
        
        # ReLU activation
        x = self.relu(x)  # (batch_size, hidden_size)
        
        # Output layer
        output = self.fc3(x)  # (batch_size, num_classes)
        
        return output
    
    def get_parameters(self):
        """
        Get model parameters for federated aggregation
        
        Returns:
            List of parameter tensors
        """
        return [param.data.clone() for param in self.parameters()]
    
    def set_parameters(self, parameters):
        """
        Set model parameters from aggregated weights
        
        Args:
            parameters: List of parameter tensors
        """
        for param, new_param in zip(self.parameters(), parameters):
            param.data = new_param.data.clone()


class Server:
    """
    Server class that manages server-side computation and aggregation
    """
    
    def __init__(self, model, device='cpu'):
        """
        Initialize server
        
        Args:
            model: ServerModel instance
            device: Device to run computation on
        """
        self.model = model.to(device)
        self.device = device
        self.criterion = nn.CrossEntropyLoss()
        
    def forward_pass(self, activations):
        """
        Perform forward pass on server-side layers
        
        Args:
            activations: Intermediate activations from client
            
        Returns:
            output: Model predictions (logits)
        """
        activations = activations.to(self.device)
        output = self.model(activations)
        return output
    
    def compute_loss(self, output, labels):
        """
        Compute loss for the batch
        
        Args:
            output: Model predictions
            labels: Ground truth labels
            
        Returns:
            loss: Computed loss value
        """
        labels = labels.to(self.device)
        loss = self.criterion(output, labels)
        return loss
    
    def backward_pass(self, loss):
        """
        Perform backward pass to compute gradients
        
        Args:
            loss: Computed loss value
            
        Returns:
            None (gradients are stored in model parameters)
        """
        loss.backward()
    
    def get_model_parameters(self):
        """
        Get current model parameters for aggregation
        
        Returns:
            List of parameter tensors
        """
        return self.model.get_parameters()
    
    def set_model_parameters(self, parameters):
        """
        Set model parameters from aggregated weights
        
        Args:
            parameters: List of parameter tensors
        """
        self.model.set_parameters(parameters)
    
    def evaluate(self, test_loader, client_model, device='cpu'):
        """
        Evaluate the complete model (client + server) on test set
        
        Args:
            test_loader: DataLoader for test set
            client_model: ClientModel instance
            device: Device to run evaluation on
            
        Returns:
            accuracy: Test accuracy
            avg_loss: Average test loss
        """
        self.model.eval()
        client_model.eval()
        
        correct = 0
        total = 0
        total_loss = 0
        
        with torch.no_grad():
            for images, labels in test_loader:
                images = images.to(device)
                labels = labels.to(device)
                
                # Client forward pass
                activations = client_model(images)
                
                # Server forward pass
                outputs = self.model(activations)
                
                # Compute loss
                loss = self.criterion(outputs, labels)
                total_loss += loss.item()
                
                # Compute accuracy
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        
        accuracy = 100 * correct / total
        avg_loss = total_loss / len(test_loader)
        
        self.model.train()
        client_model.train()
        
        return accuracy, avg_loss
