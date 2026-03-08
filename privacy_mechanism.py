"""
Privacy Mechanism for Split-Federated Learning
Implements noise injection for differential privacy simulation
"""

import torch
import numpy as np


class NoiseInjection:
    """
    Implements noise injection mechanism for privacy protection
    Simulates basic differential privacy by adding noise to gradients
    """
    
    def __init__(self, noise_scale=0.01, seed=42):
        """
        Initialize noise injection mechanism
        
        Args:
            noise_scale: Scale of Gaussian noise to inject
            seed: Random seed for reproducibility
        """
        self.noise_scale = noise_scale
        self.seed = seed
        np.random.seed(seed)
        torch.manual_seed(seed)
    
    def add_noise_to_gradients(self, gradients, noise_scale=None):
        """
        Add Gaussian noise to gradients
        
        Args:
            gradients: List of gradient tensors
            noise_scale: Scale of noise (overrides default if provided)
        
        Returns:
            noisy_gradients: List of gradients with added noise
        """
        if noise_scale is None:
            noise_scale = self.noise_scale
        
        noisy_gradients = []
        
        for grad in gradients:
            if grad is not None:
                # Generate Gaussian noise with same shape as gradient
                noise = torch.randn_like(grad) * noise_scale
                noisy_grad = grad + noise
                noisy_gradients.append(noisy_grad)
            else:
                noisy_gradients.append(None)
        
        return noisy_gradients
    
    def add_noise_to_activations(self, activations, noise_scale=None):
        """
        Add Gaussian noise to intermediate activations
        
        This helps protect against data reconstruction attacks by
        making it harder to infer original input from activations
        
        Args:
            activations: Tensor of intermediate activations
            noise_scale: Scale of noise (overrides default if provided)
        
        Returns:
            noisy_activations: Activations with added noise
        """
        if noise_scale is None:
            noise_scale = self.noise_scale
        
        noise = torch.randn_like(activations) * noise_scale
        noisy_activations = activations + noise
        
        return noisy_activations
    
    def add_noise_to_parameters(self, parameters, noise_scale=None):
        """
        Add Gaussian noise to model parameters
        
        Args:
            parameters: List of parameter tensors
            noise_scale: Scale of noise (overrides default if provided)
        
        Returns:
            noisy_parameters: Parameters with added noise
        """
        if noise_scale is None:
            noise_scale = self.noise_scale
        
        noisy_parameters = []
        
        for param in parameters:
            noise = torch.randn_like(param) * noise_scale
            noisy_param = param + noise
            noisy_parameters.append(noisy_param)
        
        return noisy_parameters


class PrivacyProtection:
    """
    Privacy protection wrapper that applies noise injection
    """
    
    def __init__(self, noise_injection=None, enable_gradient_noise=True, enable_activation_noise=False):
        """
        Initialize privacy protection
        
        Args:
            noise_injection: NoiseInjection instance
            enable_gradient_noise: Whether to add noise to gradients
            enable_activation_noise: Whether to add noise to activations
        """
        if noise_injection is None:
            self.noise_injection = NoiseInjection()
        else:
            self.noise_injection = noise_injection
        
        self.enable_gradient_noise = enable_gradient_noise
        self.enable_activation_noise = enable_activation_noise
    
    def protect_activations(self, activations):
        """
        Apply privacy protection to activations
        
        Args:
            activations: Intermediate activations from client
        
        Returns:
            protected_activations: Privacy-protected activations
        """
        if self.enable_activation_noise:
            return self.noise_injection.add_noise_to_activations(activations)
        return activations
    
    def protect_gradients(self, gradients):
        """
        Apply privacy protection to gradients
        
        Args:
            gradients: Gradients from backpropagation
        
        Returns:
            protected_gradients: Privacy-protected gradients
        """
        if self.enable_gradient_noise:
            return self.noise_injection.add_noise_to_gradients(gradients)
        return gradients


def explain_privacy_protection():
    """
    Returns explanation of how noise injection protects privacy
    """
    explanation = """
    PRIVACY PROTECTION MECHANISM: NOISE INJECTION
    
    How it works:
    1. Gaussian noise is added to gradients or activations during training
    2. The noise makes it harder for attackers to reconstruct original data
    3. This simulates basic differential privacy protection
    
    Protection against attacks:
    - Data Reconstruction Attacks: Noise in activations makes it difficult to
      reverse-engineer the original input from intermediate representations
    - Membership Inference: Noise reduces the ability to determine if a
      specific sample was in the training set
    - Property Inference: Noise obscures statistical patterns that could reveal
      sensitive properties of the training data
    
    Trade-off:
    - Higher noise = Better privacy but lower model accuracy
    - Lower noise = Better accuracy but weaker privacy protection
    - The noise_scale parameter controls this trade-off
    
    Note: This is a simplified implementation. Full differential privacy
    requires formal (ε, δ)-DP guarantees with calibrated noise based on
    sensitivity analysis.
    """
    return explanation
