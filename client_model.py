"""
Client Model for Split-Federated Learning
Implements the first layers of the neural network that run on client devices
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ClientModel(nn.Module):
    """
    Client-side neural network layers
    Runs the first part of the network on client devices
    """
    
    def __init__(self, input_size=784, hidden_size=128):
        """
        Initialize client model
        
        Args:
            input_size: Size of input (28*28 = 784 for MNIST)
            hidden_size: Size of hidden layer
        """
        super(ClientModel, self).__init__()
        
        # Flatten input
        self.flatten = nn.Flatten()
        
        # First linear layer
        self.fc1 = nn.Linear(input_size, hidden_size)
        
        # ReLU activation
        self.relu = nn.ReLU()
        
    def forward(self, x):
        """
        Forward pass through client-side layers
        
        Args:
            x: Input tensor (batch_size, 1, 28, 28)
            
        Returns:
            activations: Intermediate activations to be sent to server
        """
        # Flatten the input
        x = self.flatten(x)  # (batch_size, 784)
        
        # First linear layer
        x = self.fc1(x)  # (batch_size, hidden_size)
        
        # ReLU activation
        activations = self.relu(x)  # (batch_size, hidden_size)
        
        return activations
    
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


class Client:
    """
    Client class that manages local training and communication with server
    """
    
    def __init__(self, client_id, model, dataloader, device='cpu'):
        """
        Initialize client
        
        Args:
            client_id: Unique identifier for the client
            model: ClientModel instance
            dataloader: DataLoader for client's local data
            device: Device to run computation on
        """
        self.client_id = client_id
        self.model = model.to(device)
        self.dataloader = dataloader
        self.device = device
        self.optimizer = None
        
    def setup_optimizer(self, learning_rate=0.01):
        """
        Setup optimizer for client training
        
        Args:
            learning_rate: Learning rate for optimization
        """
        self.optimizer = torch.optim.SGD(
            self.model.parameters(),
            lr=learning_rate,
            momentum=0.9
        )
    
    def forward_pass(self, batch):
        """
        Perform forward pass on client-side layers
        
        Args:
            batch: Batch of data (images, labels)
            
        Returns:
            activations: Intermediate activations
            labels: Ground truth labels
        """
        images, labels = batch
        images = images.to(self.device)
        labels = labels.to(self.device)
        
        # Forward through client model
        activations = self.model(images)
        
        return activations, labels
    
    def backward_pass(self, gradients_from_server):
        """
        Perform backward pass using gradients from server
        
        Args:
            gradients_from_server: Gradients computed on server side
            
        Returns:
            None (updates client model parameters)
        """
        # Set gradients for client model parameters
        activations = None
        for i, (name, param) in enumerate(self.model.named_parameters()):
            if param.grad is None:
                param.grad = torch.zeros_like(param.data)
            
            # For the first layer, we need to compute gradients
            # This is a simplified version - in practice, gradients flow back
            # through the activations
        
        # In split learning, gradients flow back through activations
        # This is handled in the training loop
        pass
    
    def update_model(self):
        """
        Update model parameters using optimizer
        """
        if self.optimizer is not None:
            self.optimizer.step()
            self.optimizer.zero_grad()
    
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
