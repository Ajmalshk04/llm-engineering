# LLM Scaling Laws and Compute Optimization

## Part 1: Chinchilla Scaling Laws

### 1.1 Compute-Optimal Scaling

```python
import numpy as np
import matplotlib.pyplot as plt

class ChinchillaScalingLaws:
    """
    Implements Chinchilla scaling laws for optimal model and data allocation
    
    Key insight: For a given compute budget, optimal allocation is roughly equal
    between model parameters and training tokens
    """
    
    def __init__(self):
        # Empirical constants from Chinchilla paper
        self.A = 406.4  # Constant for loss function
        self.B = 410.7  # Constant for loss function
        self.alpha = 0.34  # Exponent for model size
        self.beta = 0.28   # Exponent for data size
    
    def compute_loss(self, N, D):
        """
        Compute loss given model size N and data size D
        
        Args:
            N: Number of model parameters
            D: Number of training tokens
        """
        loss = self.A / (N ** self.alpha) + self.B / (D ** self.beta)
        return loss
    
    def optimal_allocation(self, compute_budget):
        """
        Compute optimal model size and data size for given compute budget
        
        Args:
            compute_budget: Total compute budget (FLOPs)
        """
        # Chinchilla recommendation: N ≈ D / 20
        # Compute budget ≈ 6 * N * D
        
        # Solving: 6 * N * D = compute_budget and N ≈ D / 20
        # D ≈ sqrt(compute_budget / 120)
        # N ≈ sqrt(compute_budget / 120) / 20
        
        D_optimal = np.sqrt(compute_budget / 120)
        N_optimal = D_optimal / 20
        
        return N_optimal, D_optimal
    
    def loss_at_optimal(self, compute_budget):
        """Compute loss at optimal allocation"""
        N, D = self.optimal_allocation(compute_budget)
        return self.compute_loss(N, D)
    
    def plot_scaling_curves(self, compute_budgets):
        """
        Plot scaling curves for different compute budgets
        
        Args:
            compute_budgets: List of compute budgets
        """
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        
        # Plot 1: Model size vs compute budget
        model_sizes = []
        data_sizes = []
        
        for budget in compute_budgets:
            N, D = self.optimal_allocation(budget)
            model_sizes.append(N)
            data_sizes.append(D)
        
        axes[0].loglog(compute_budgets, model_sizes, 'b-', label='Model Size')
        axes[0].loglog(compute_budgets, data_sizes, 'r-', label='Data Size')
        axes[0].set_xlabel('Compute Budget (FLOPs)')
        axes[0].set_ylabel('Size')
        axes[0].legend()
        axes[0].grid(True)
        
        # Plot 2: Loss vs compute budget
        losses = [self.loss_at_optimal(budget) for budget in compute_budgets]
        
        axes[1].loglog(compute_budgets, losses, 'g-')
        axes[1].set_xlabel('Compute Budget (FLOPs)')
        axes[1].set_ylabel('Loss')
        axes[1].grid(True)
        
        plt.tight_layout()
        return fig

# Example usage
chinchilla = ChinchillaScalingLaws()
N_opt, D_opt = chinchilla.optimal_allocation(1e21)  # 1 zettaFLOP
print(f"Optimal model size: {N_opt:.2e} parameters")
print(f"Optimal data size: {D_opt:.2e} tokens")
print(f"Loss at optimal: {chinchilla.loss_at_optimal(1e21):.4f}")
```

### 1.2 Compute Efficiency Analysis

```python
class ComputeEfficiencyAnalyzer:
    def __init__(self):
        self.chinchilla = ChinchillaScalingLaws()
    
    def compute_flops(self, model_size, data_size, sequence_length=2048):
        """
        Compute total FLOPs for training
        
        Args:
            model_size: Number of model parameters
            data_size: Number of training tokens
            sequence_length: Sequence length
        """
        # Rough estimate: 6 * N * D FLOPs
        # More precise: 2 * N * D * (1 + 2 * seq_len / model_size)
        
        flops = 6 * model_size * data_size
        return flops
    
    def efficiency_ratio(self, model_size, data_size, actual_loss, optimal_loss):
        """
        Calculate efficiency ratio
        
        Args:
            model_size: Model size
            data_size: Data size
            actual_loss: Actual loss achieved
            optimal_loss: Optimal loss for compute budget
        """
        # Efficiency = optimal_loss / actual_loss
        efficiency = optimal_loss / actual_loss
        return efficiency
    
    def recommend_scaling(self, current_model_size, current_loss, target_loss):
        """
        Recommend scaling to achieve target loss
        
        Args:
            current_model_size: Current model size
            current_loss: Current loss
            target_loss: Target loss
        """
        # Using scaling law: loss ∝ N^(-alpha)
        alpha = 0.34
        
        # N_new / N_old = (loss_old / loss_new)^(1/alpha)
        scaling_factor = (current_loss / target_loss) ** (1 / alpha)
        new_model_size = current_model_size * scaling_factor
        
        return new_model_size, scaling_factor

# Example usage
analyzer = ComputeEfficiencyAnalyzer()
flops = analyzer.compute_flops(1e9, 1e12)
print(f"Total FLOPs: {flops:.2e}")

new_size, factor = analyzer.recommend_scaling(1e9, 2.5, 2.0)
print(f"Scale model by {factor:.2f}x to {new_size:.2e} parameters")
```

## Part 2: Performance Prediction

### 2.1 Loss Prediction Models

```python
class LossPredictionModel:
    def __init__(self):
        # Empirical constants
        self.constants = {
            'A': 406.4,
            'B': 410.7,
            'alpha': 0.34,
            'beta': 0.28
        }
    
    def predict_loss(self, model_size, data_size):
        """
        Predict loss using scaling law
        
        Args:
            model_size: Model size in parameters
            data_size: Data size in tokens
        """
        A = self.constants['A']
        B = self.constants['B']
        alpha = self.constants['alpha']
        beta = self.constants['beta']
        
        loss = A / (model_size ** alpha) + B / (data_size ** beta)
        return loss
    
    def predict_downstream_performance(self, loss, task_type='classification'):
        """
        Predict downstream task performance from loss
        
        Args:
            loss: Training loss
            task_type: Type of downstream task
        """
        # Empirical relationship between pretraining loss and downstream performance
        if task_type == 'classification':
            # Accuracy ≈ 1 - loss
            accuracy = 1 - loss
        elif task_type == 'generation':
            # BLEU ≈ exp(-loss)
            accuracy = np.exp(-loss)
        else:
            accuracy = 1 - loss
        
        return accuracy
    
    def extrapolate_performance(self, model_sizes, data_sizes):
        """
        Extrapolate performance across different scales
        
        Args:
            model_sizes: List of model sizes
            data_sizes: List of data sizes
        """
        results = []
        
        for N, D in zip(model_sizes, data_sizes):
            loss = self.predict_loss(N, D)
            accuracy = self.predict_downstream_performance(loss)
            
            results.append({
                'model_size': N,
                'data_size': D,
                'loss': loss,
                'accuracy': accuracy
            })
        
        return results

# Example usage
predictor = LossPredictionModel()
loss = predictor.predict_loss(1e9, 1e12)
accuracy = predictor.predict_downstream_performance(loss)
print(f"Predicted loss: {loss:.4f}")
print(f"Predicted accuracy: {accuracy:.4f}")
```

### 2.2 Empirical Scaling Curves

```python
class EmpiricalScalingCurves:
    def __init__(self):
        self.measurements = []
    
    def fit_scaling_law(self, model_sizes, losses):
        """
        Fit scaling law to empirical measurements
        
        Args:
            model_sizes: List of model sizes
            losses: List of corresponding losses
        """
        # Fit: loss = A * N^(-alpha)
        log_sizes = np.log(model_sizes)
        log_losses = np.log(losses)
        
        # Linear regression in log space
        coeffs = np.polyfit(log_sizes, log_losses, 1)
        alpha = -coeffs[0]
        A = np.exp(coeffs[1])
        
        return A, alpha
    
    def predict_with_fitted_law(self, A, alpha, model_size):
        """
        Predict loss using fitted scaling law
        
        Args:
            A: Fitted constant
            alpha: Fitted exponent
            model_size: Model size
        """
        loss = A * (model_size ** (-alpha))
        return loss
    
    def extrapolate_to_larger_models(self, A, alpha, target_model_size):
        """
        Extrapolate to larger model sizes
        
        Args:
            A: Fitted constant
            alpha: Fitted exponent
            target_model_size: Target model size
        """
        loss = self.predict_with_fitted_law(A, alpha, target_model_size)
        return loss

# Example usage
empirical = EmpiricalScalingCurves()
model_sizes = np.array([1e7, 1e8, 1e9, 1e10])
losses = np.array([4.5, 3.8, 3.2, 2.8])

A, alpha = empirical.fit_scaling_law(model_sizes, losses)
print(f"Fitted: loss = {A:.2f} * N^(-{alpha:.2f})")

predicted_loss = empirical.extrapolate_to_larger_models(A, alpha, 1e11)
print(f"Predicted loss at 1e11 params: {predicted_loss:.4f}")
```

## Part 3: Optimization Strategies

### 3.1 Batch Size Optimization

```python
class BatchSizeOptimization:
    def __init__(self, model_size, data_size):
        self.model_size = model_size
        self.data_size = data_size
    
    def optimal_batch_size(self, gradient_accumulation_steps=1):
        """
        Calculate optimal batch size
        
        Args:
            gradient_accumulation_steps: Number of gradient accumulation steps
        """
        # Optimal batch size is typically 2^k for efficiency
        # Recommendation: batch_size ≈ 0.2 * data_size / num_steps
        
        num_steps = self.data_size / (self.model_size * gradient_accumulation_steps)
        optimal_batch_size = int(0.2 * self.data_size / num_steps)
        
        # Round to nearest power of 2
        optimal_batch_size = 2 ** int(np.log2(optimal_batch_size))
        
        return optimal_batch_size
    
    def learning_rate_schedule(self, batch_size, base_lr=1e-4):
        """
        Adjust learning rate based on batch size
        
        Args:
            batch_size: Batch size
            base_lr: Base learning rate
        """
        # Learning rate scales with sqrt(batch_size)
        lr = base_lr * np.sqrt(batch_size / 32)
        
        return lr

# Example usage
optimizer = BatchSizeOptimization(1e9, 1e12)
batch_size = optimizer.optimal_batch_size()
lr = optimizer.learning_rate_schedule(batch_size)
print(f"Optimal batch size: {batch_size}")
print(f"Adjusted learning rate: {lr:.2e}")
```

### 3.2 Training Efficiency

```python
class TrainingEfficiency:
    def __init__(self):
        pass
    
    def calculate_throughput(self, batch_size, sequence_length, model_size, gpu_memory_gb=40):
        """
        Calculate training throughput
        
        Args:
            batch_size: Batch size
            sequence_length: Sequence length
            model_size: Model size in parameters
            gpu_memory_gb: GPU memory in GB
        """
        # Rough estimate: tokens per second
        # Depends on hardware, precision, etc.
        
        tokens_per_batch = batch_size * sequence_length
        
        # Estimate based on typical GPU performance
        # A100 40GB: ~312 TFLOPS for FP32
        tflops = 312
        
        # FLOPs per token ≈ 6 * model_size
        flops_per_token = 6 * model_size
        
        # Throughput = TFLOPS / (FLOPs per token)
        throughput = (tflops * 1e12) / flops_per_token
        
        return throughput
    
    def estimate_training_time(self, data_size, batch_size, sequence_length, model_size):
        """
        Estimate total training time
        
        Args:
            data_size: Total data size in tokens
            batch_size: Batch size
            sequence_length: Sequence length
            model_size: Model size
        """
        throughput = self.calculate_throughput(batch_size, sequence_length, model_size)
        
        # Total tokens to process
        total_tokens = data_size
        
        # Time in seconds
        time_seconds = total_tokens / throughput
        
        # Convert to hours
        time_hours = time_seconds / 3600
        
        return time_hours

# Example usage
efficiency = TrainingEfficiency()
throughput = efficiency.calculate_throughput(batch_size=32, sequence_length=2048, model_size=1e9)
time_hours = efficiency.estimate_training_time(1e12, 32, 2048, 1e9)
print(f"Throughput: {throughput:.2e} tokens/sec")
print(f"Training time: {time_hours:.2f} hours")
```

## Summary

Scaling laws provide insights for optimal LLM training:

- **Chinchilla Laws**: Optimal allocation between model size and data
- **Performance Prediction**: Predicting loss and downstream performance
- **Optimization Strategies**: Batch size, learning rate, and efficiency
- **Empirical Curves**: Fitting and extrapolating from measurements

These principles guide efficient LLM development and deployment.
