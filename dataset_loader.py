"""
Dataset Loader for Split-Federated Learning
Handles MNIST dataset loading and partitioning for multiple clients
"""

import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset
import numpy as np


class DatasetPartitioner:
    """
    Partitions MNIST dataset into non-IID or IID splits for multiple clients
    """
    
    def __init__(self, num_clients=3, iid=True, seed=42):
        """
        Initialize dataset partitioner
        
        Args:
            num_clients: Number of clients in the federated system
            iid: If True, creates IID splits; if False, creates non-IID splits
            seed: Random seed for reproducibility
        """
        self.num_clients = num_clients
        self.iid = iid
        self.seed = seed
        np.random.seed(seed)
        torch.manual_seed(seed)
        
    def load_mnist(self):
        """
        Load MNIST dataset
        
        Returns:
            train_dataset: Training dataset
            test_dataset: Test dataset
        """
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))  # MNIST mean and std
        ])
        
        train_dataset = datasets.MNIST(
            root='./data',
            train=True,
            download=True,
            transform=transform
        )
        
        test_dataset = datasets.MNIST(
            root='./data',
            train=False,
            download=True,
            transform=transform
        )
        
        return train_dataset, test_dataset
    
    def partition_dataset(self, dataset):
        """
        Partition dataset among clients
        
        Args:
            dataset: PyTorch dataset to partition
            
        Returns:
            client_datasets: List of Subset datasets for each client
        """
        if self.iid:
            return self._iid_partition(dataset)
        else:
            return self._non_iid_partition(dataset)
    
    def _iid_partition(self, dataset):
        """
        Create IID (Independent and Identically Distributed) partition
        Each client gets random samples from all classes
        """
        num_samples = len(dataset)
        samples_per_client = num_samples // self.num_clients
        
        indices = np.random.permutation(num_samples)
        client_datasets = []
        
        for i in range(self.num_clients):
            start_idx = i * samples_per_client
            end_idx = (i + 1) * samples_per_client if i < self.num_clients - 1 else num_samples
            client_indices = indices[start_idx:end_idx]
            client_datasets.append(Subset(dataset, client_indices))
        
        return client_datasets
    
    def _non_iid_partition(self, dataset):
        """
        Create non-IID partition (simulating real-world heterogeneity)
        Each client gets samples from a subset of classes
        """
        # Group samples by class
        class_indices = {i: [] for i in range(10)}  # 10 classes for MNIST
        
        for idx, (_, label) in enumerate(dataset):
            class_indices[label].append(idx)
        
        # Assign classes to clients (each client gets 2-3 classes)
        classes_per_client = 10 // self.num_clients
        client_datasets = []
        
        for i in range(self.num_clients):
            client_indices = []
            start_class = i * classes_per_client
            end_class = (i + 1) * classes_per_client if i < self.num_clients - 1 else 10
            
            for class_id in range(start_class, end_class):
                client_indices.extend(class_indices[class_id])
            
            # Shuffle and take subset if too many samples
            np.random.shuffle(client_indices)
            max_samples = len(dataset) // self.num_clients
            client_indices = client_indices[:max_samples]
            
            client_datasets.append(Subset(dataset, client_indices))
        
        return client_datasets
    
    def create_dataloaders(self, client_datasets, batch_size=64, shuffle=True):
        """
        Create DataLoaders for each client
        
        Args:
            client_datasets: List of client datasets
            batch_size: Batch size for training
            shuffle: Whether to shuffle data
            
        Returns:
            client_loaders: List of DataLoaders
        """
        client_loaders = []
        for client_dataset in client_datasets:
            loader = DataLoader(
                client_dataset,
                batch_size=batch_size,
                shuffle=shuffle,
                num_workers=0  # Set to 0 for Windows compatibility
            )
            client_loaders.append(loader)
        
        return client_loaders


def get_test_loader(batch_size=1000):
    """
    Get test DataLoader for evaluation
    
    Args:
        batch_size: Batch size for testing
        
    Returns:
        test_loader: DataLoader for test set
    """
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    
    test_dataset = datasets.MNIST(
        root='./data',
        train=False,
        download=True,
        transform=transform
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )
    
    return test_loader
