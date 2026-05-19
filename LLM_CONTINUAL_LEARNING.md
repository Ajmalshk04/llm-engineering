# Continual Learning for LLMs

## Part 1: Elastic Weight Consolidation (EWC)

### 1.1 EWC Fundamentals

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class ElasticWeightConsolidation:
    def __init__(self, model, learning_rate=0.001):
        self.model = model
        self.learning_rate = learning_rate
        self.fisher_information = {}
        self.optimal_weights = {}
    
    def compute_fisher_information(self, train_loader, num_samples=None):
        """
        Compute Fisher Information Matrix for previous task
        
        Args:
            train_loader: Training data loader
            num_samples: Number of samples to use (None = all)
        """
        self.model.eval()
        fisher = {}
        
        for name, param in self.model.named_parameters():
            fisher[name] = torch.zeros_like(param.data)
        
        num_processed = 0
        
        for data, target in train_loader:
            if num_samples and num_processed >= num_samples:
                break
            
            output = self.model(data)
            loss = F.cross_entropy(output, target)
            
            self.model.zero_grad()
            loss.backward()
            
            for name, param in self.model.named_parameters():
                if param.grad is not None:
                    fisher[name] += param.grad.data ** 2
            
            num_processed += data.size(0)
        
        # Normalize by number of samples
        for name in fisher:
            fisher[name] /= num_processed
        
        self.fisher_information = fisher
        
        # Save optimal weights
        for name, param in self.model.named_parameters():
            self.optimal_weights[name] = param.data.clone()
    
    def train_with_ewc(self, train_loader, epochs=10, ewc_lambda=0.4):
        """
        Train model with EWC regularization
        
        Args:
            train_loader: Training data loader
            epochs: Number of training epochs
            ewc_lambda: EWC regularization strength
        """
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.learning_rate)
        criterion = nn.CrossEntropyLoss()
        
        for epoch in range(epochs):
            total_loss = 0
            
            for data, target in train_loader:
                optimizer.zero_grad()
                
                # Forward pass
                output = self.model(data)
                loss = criterion(output, target)
                
                # Add EWC penalty
                ewc_loss = self._calculate_ewc_loss(ewc_lambda)
                total_loss_batch = loss + ewc_loss
                
                # Backward pass
                total_loss_batch.backward()
                optimizer.step()
                
                total_loss += total_loss_batch.item()
            
            print(f"Epoch {epoch+1}/{epochs}, Loss: {total_loss/len(train_loader):.4f}")
    
    def _calculate_ewc_loss(self, ewc_lambda):
        """Calculate EWC regularization loss"""
        ewc_loss = 0
        
        for name, param in self.model.named_parameters():
            if name in self.fisher_information:
                fisher = self.fisher_information[name]
                optimal = self.optimal_weights[name]
                
                # EWC penalty: lambda * F * (w - w*)^2
                ewc_loss += (fisher * (param - optimal) ** 2).sum()
        
        return ewc_lambda * ewc_loss

# Example usage
ewc = ElasticWeightConsolidation(model)
ewc.compute_fisher_information(task1_loader)
ewc.train_with_ewc(task2_loader, epochs=10, ewc_lambda=0.4)
```

## Part 2: Experience Replay

### 2.1 Replay Buffer Implementation

```python
from collections import deque
import random

class ReplayBuffer:
    def __init__(self, max_size=10000):
        self.buffer = deque(maxlen=max_size)
    
    def add(self, data, target):
        """Add sample to replay buffer"""
        self.buffer.append((data, target))
    
    def sample(self, batch_size):
        """Sample batch from replay buffer"""
        batch = random.sample(self.buffer, min(batch_size, len(self.buffer)))
        
        data_batch = torch.stack([item[0] for item in batch])
        target_batch = torch.stack([item[1] for item in batch])
        
        return data_batch, target_batch
    
    def __len__(self):
        return len(self.buffer)

class ContinualLearningWithReplay:
    def __init__(self, model, replay_buffer_size=10000):
        self.model = model
        self.replay_buffer = ReplayBuffer(replay_buffer_size)
    
    def train_with_replay(self, current_task_loader, epochs=10, replay_ratio=0.5):
        """
        Train model with experience replay
        
        Args:
            current_task_loader: Current task training data
            epochs: Number of training epochs
            replay_ratio: Ratio of replay samples to current task samples
        """
        optimizer = torch.optim.Adam(self.model.parameters())
        criterion = nn.CrossEntropyLoss()
        
        for epoch in range(epochs):
            total_loss = 0
            
            for data, target in current_task_loader:
                optimizer.zero_grad()
                
                # Forward pass on current task
                output = self.model(data)
                loss = criterion(output, target)
                
                # Add replay samples if buffer is not empty
                if len(self.replay_buffer) > 0:
                    replay_batch_size = int(data.size(0) * replay_ratio)
                    replay_data, replay_target = self.replay_buffer.sample(replay_batch_size)
                    
                    replay_output = self.model(replay_data)
                    replay_loss = criterion(replay_output, replay_target)
                    
                    loss = loss + replay_loss
                
                # Backward pass
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
                
                # Add current batch to replay buffer
                self.replay_buffer.add(data, target)
            
            print(f"Epoch {epoch+1}/{epochs}, Loss: {total_loss/len(current_task_loader):.4f}")

# Example usage
replay_buffer = ReplayBuffer(max_size=10000)
cl_replay = ContinualLearningWithReplay(model, replay_buffer_size=10000)
cl_replay.train_with_replay(task_loader, epochs=10, replay_ratio=0.5)
```

## Part 3: Progressive Neural Networks

### 3.1 Progressive Network Architecture

```python
class ProgressiveBlock(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        
        # Lateral connections from previous tasks
        self.lateral_connections = nn.ModuleList()
        
        # Main pathway
        self.main_pathway = nn.Sequential(
            nn.Linear(input_dim, output_dim),
            nn.ReLU()
        )
    
    def forward(self, x, lateral_inputs=None):
        """
        Forward pass with lateral connections
        
        Args:
            x: Input from current task
            lateral_inputs: Inputs from previous task columns
        """
        # Main pathway
        output = self.main_pathway(x)
        
        # Add lateral connections
        if lateral_inputs is not None:
            for i, lateral_input in enumerate(lateral_inputs):
                if i < len(self.lateral_connections):
                    lateral_output = self.lateral_connections[i](lateral_input)
                    output = output + lateral_output
        
        return output

class ProgressiveNeuralNetwork(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.columns = nn.ModuleList()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
    
    def add_task_column(self):
        """Add new column for new task"""
        # Create new column
        column = nn.Sequential(
            nn.Linear(self.input_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.output_dim)
        )
        
        self.columns.append(column)
    
    def forward(self, x, task_id):
        """
        Forward pass through specific task column
        
        Args:
            x: Input
            task_id: Task column to use
        """
        if task_id >= len(self.columns):
            raise ValueError(f"Task {task_id} not found")
        
        # Get lateral inputs from previous columns
        lateral_inputs = []
        for i in range(task_id):
            lateral_output = self.columns[i](x)
            lateral_inputs.append(lateral_output)
        
        # Forward through current column
        output = self.columns[task_id](x)
        
        return output

# Example usage
pnn = ProgressiveNeuralNetwork(input_dim=784, hidden_dim=256, output_dim=10)
pnn.add_task_column()  # Task 1
pnn.add_task_column()  # Task 2
output = pnn(x, task_id=1)
```

## Part 4: Adapter-Based Learning

### 4.1 Adapter Modules

```python
class Adapter(nn.Module):
    def __init__(self, hidden_dim, adapter_dim=64):
        super().__init__()
        self.down_project = nn.Linear(hidden_dim, adapter_dim)
        self.activation = nn.ReLU()
        self.up_project = nn.Linear(adapter_dim, hidden_dim)
    
    def forward(self, x):
        """
        Forward pass through adapter
        
        Args:
            x: Input features
        """
        # Down-project
        down = self.down_project(x)
        
        # Activation
        activated = self.activation(down)
        
        # Up-project
        up = self.up_project(activated)
        
        # Residual connection
        output = x + up
        
        return output

class AdapterLayer(nn.Module):
    def __init__(self, hidden_dim, adapter_dim=64):
        super().__init__()
        self.adapter = Adapter(hidden_dim, adapter_dim)
    
    def forward(self, x):
        return self.adapter(x)

class TransformerWithAdapters(nn.Module):
    def __init__(self, base_model, adapter_dim=64):
        super().__init__()
        self.base_model = base_model
        self.adapters = nn.ModuleList()
        
        # Add adapters to each layer
        for _ in range(len(base_model.layers)):
            adapter = AdapterLayer(base_model.hidden_dim, adapter_dim)
            self.adapters.append(adapter)
    
    def forward(self, x):
        """Forward pass with adapters"""
        for i, layer in enumerate(self.base_model.layers):
            x = layer(x)
            x = self.adapters[i](x)
        
        return x

# Example usage
base_model = TransformerModel(hidden_dim=768, num_layers=12)
model_with_adapters = TransformerWithAdapters(base_model, adapter_dim=64)
```

### 4.2 Adapter Training

```python
class AdapterTraining:
    def __init__(self, model, base_model_frozen=True):
        self.model = model
        self.base_model_frozen = base_model_frozen
    
    def freeze_base_model(self):
        """Freeze base model parameters"""
        for param in self.model.base_model.parameters():
            param.requires_grad = False
    
    def train_adapters(self, train_loader, epochs=10, learning_rate=0.001):
        """
        Train only adapter modules
        
        Args:
            train_loader: Training data loader
            epochs: Number of training epochs
            learning_rate: Learning rate
        """
        if self.base_model_frozen:
            self.freeze_base_model()
        
        # Only optimize adapter parameters
        adapter_params = []
        for adapter in self.model.adapters:
            adapter_params.extend(adapter.parameters())
        
        optimizer = torch.optim.Adam(adapter_params, lr=learning_rate)
        criterion = nn.CrossEntropyLoss()
        
        for epoch in range(epochs):
            total_loss = 0
            
            for data, target in train_loader:
                optimizer.zero_grad()
                
                output = self.model(data)
                loss = criterion(output, target)
                
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
            
            print(f"Epoch {epoch+1}/{epochs}, Loss: {total_loss/len(train_loader):.4f}")

# Example usage
adapter_trainer = AdapterTraining(model_with_adapters, base_model_frozen=True)
adapter_trainer.train_adapters(train_loader, epochs=10)
```

## Part 5: Continual Learning Evaluation

### 5.1 Metrics for Continual Learning

```python
class ContinualLearningMetrics:
    def __init__(self):
        self.task_accuracies = []
    
    def forward_transfer(self, accuracies):
        """
        Calculate forward transfer
        Improvement on new task due to learning on previous tasks
        """
        if len(accuracies) < 2:
            return 0
        
        # Compare with random baseline
        baseline = 0.1  # Assuming 10 classes
        improvement = accuracies[-1] - baseline
        
        return improvement
    
    def backward_transfer(self, accuracies):
        """
        Calculate backward transfer
        Change in performance on previous tasks after learning new task
        """
        if len(accuracies) < 2:
            return 0
        
        # Difference between performance before and after new task
        transfer = accuracies[-2] - accuracies[-1]
        
        return transfer
    
    def average_accuracy(self, accuracies):
        """Calculate average accuracy across all tasks"""
        return sum(accuracies) / len(accuracies)
    
    def forgetting_measure(self, accuracies_matrix):
        """
        Calculate forgetting measure
        
        Args:
            accuracies_matrix: Matrix of accuracies (tasks x time)
        """
        forgetting = 0
        
        for i in range(len(accuracies_matrix)):
            max_acc = max(accuracies_matrix[i])
            final_acc = accuracies_matrix[i][-1]
            forgetting += max_acc - final_acc
        
        return forgetting / len(accuracies_matrix)

# Example usage
metrics = ContinualLearningMetrics()
ft = metrics.forward_transfer([0.85, 0.88, 0.90])
bt = metrics.backward_transfer([0.85, 0.88, 0.90])
```

## Summary

Continual learning enables LLMs to learn new tasks without forgetting previous ones through:

- **Elastic Weight Consolidation**: Regularization based on Fisher Information
- **Experience Replay**: Storing and replaying previous task samples
- **Progressive Networks**: Task-specific columns with lateral connections
- **Adapters**: Lightweight task-specific modules
- **Proper Evaluation**: Measuring forward/backward transfer and forgetting

These techniques are essential for building LLMs that can continuously learn and adapt.
