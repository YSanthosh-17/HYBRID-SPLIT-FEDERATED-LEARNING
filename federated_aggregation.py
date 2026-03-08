"""
Federated Aggregation Module
Implements Federated Averaging (FedAvg) algorithm
"""

import torch
import copy


class FederatedAveraging:
    """
    Implements Federated Averaging algorithm for aggregating model updates
    """
    
    def __init__(self):
        """Initialize federated averaging aggregator"""
        pass
    
    def aggregate_parameters(self, client_parameters_list, client_sample_sizes=None):
        """
        Aggregate model parameters from multiple clients using weighted averaging
        
        Args:
            client_parameters_list: List of parameter lists from each client
            client_sample_sizes: List of sample sizes for each client (for weighted averaging)
                                If None, uses uniform averaging
        
        Returns:
            aggregated_parameters: List of aggregated parameter tensors
        """
        if not client_parameters_list:
            raise ValueError("No client parameters provided")
        
        num_clients = len(client_parameters_list)
        num_layers = len(client_parameters_list[0])
        
        # If sample sizes not provided, use uniform weights
        if client_sample_sizes is None:
            weights = [1.0 / num_clients] * num_clients
        else:
            total_samples = sum(client_sample_sizes)
            weights = [size / total_samples for size in client_sample_sizes]
        
        # Initialize aggregated parameters
        aggregated_parameters = []
        
        for layer_idx in range(num_layers):
            # Get shape of this layer
            layer_shape = client_parameters_list[0][layer_idx].shape
            
            # Initialize aggregated layer with zeros
            aggregated_layer = torch.zeros(layer_shape)
            
            # Weighted average of this layer across all clients
            for client_idx in range(num_clients):
                weight = weights[client_idx]
                aggregated_layer += weight * client_parameters_list[client_idx][layer_idx]
            
            aggregated_parameters.append(aggregated_layer)
        
        return aggregated_parameters
    
    def aggregate_models(self, client_models, client_sample_sizes=None):
        """
        Aggregate multiple client models into a global model
        
        Args:
            client_models: List of model objects (with get_parameters method)
            client_sample_sizes: List of sample sizes for each client
        
        Returns:
            aggregated_parameters: List of aggregated parameter tensors
        """
        client_parameters_list = []
        
        for client_model in client_models:
            parameters = client_model.get_parameters()
            client_parameters_list.append(parameters)
        
        aggregated_parameters = self.aggregate_parameters(
            client_parameters_list,
            client_sample_sizes
        )
        
        return aggregated_parameters
    
    def update_global_model(self, global_model, aggregated_parameters):
        """
        Update global model with aggregated parameters
        
        Args:
            global_model: Model to update
            aggregated_parameters: Aggregated parameters from clients
        
        Returns:
            None (updates model in-place)
        """
        global_model.set_parameters(aggregated_parameters)
    
    def federated_averaging_step(self, client_models, global_model, client_sample_sizes=None):
        """
        Perform one step of federated averaging
        
        Args:
            client_models: List of client model objects
            global_model: Global model to update
            client_sample_sizes: List of sample sizes for each client
        
        Returns:
            None (updates global_model in-place)
        """
        aggregated_parameters = self.aggregate_models(
            client_models,
            client_sample_sizes
        )
        
        self.update_global_model(global_model, aggregated_parameters)


def compute_model_difference(model1_params, model2_params):
    """
    Compute L2 distance between two models' parameters
    
    Args:
        model1_params: List of parameters from first model
        model2_params: List of parameters from second model
    
    Returns:
        distance: L2 distance between models
    """
    total_distance = 0.0
    
    for p1, p2 in zip(model1_params, model2_params):
        diff = p1 - p2
        total_distance += torch.sum(diff ** 2).item()
    
    return total_distance ** 0.5
