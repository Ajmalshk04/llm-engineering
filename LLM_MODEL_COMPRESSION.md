# LLM Model Compression: Complete Guide

## Part 1: Knowledge Distillation

### 1.1 Fundamentals of Knowledge Distillation

Knowledge distillation is a technique where a smaller "student" model learns from a larger "teacher" model. The student model learns to mimic the teacher's behavior, achieving similar performance with fewer parameters.

**Key Concepts:**
- Temperature scaling for soft targets
- KL divergence loss for distribution matching
- Attention transfer mechanisms
- Feature-based distillation

### 1.2 Temperature Scaling

```python
import torch
import torch.nn.functional as F

class TemperatureScaling:
    def __init__(self, temperature=4.0):
        self.temperature = temperature
    
    def soft_targets(self, logits):
        """Convert hard targets to soft targets using temperature"""
        return F.softmax(logits / self.temperature, dim=-1)
    
    def distillation_loss(self, student_logits, teacher_logits, temperature=4.0, alpha=0.7):
        """
        Calculate distillation loss combining KL divergence and cross-entropy
        
        Args:
            student_logits: Student model output
            teacher_logits: Teacher model output
            temperature: Temperature for softening
            alpha: Weight for distillation loss (0-1)
        """
        # Soft targets from teacher
        soft_targets = F.softmax(teacher_logits / temperature, dim=-1)
        
        # KL divergence loss
        kl_loss = F.kl_div(
            F.log_softmax(student_logits / temperature, dim=-1),
            soft_targets,
            reduction='batchmean'
        ) * (temperature ** 2)
        
        return kl_loss

# Example usage
temp_scaling = TemperatureScaling(temperature=4.0)
student_logits = torch.randn(32, 1000)
teacher_logits = torch.randn(32, 1000)
loss = temp_scaling.distillation_loss(student_logits, teacher_logits)
```

### 1.3 Attention Transfer

```python
import torch
import torch.nn as nn

class AttentionTransfer(nn.Module):
    def __init__(self, student_channels, teacher_channels):
        super().__init__()
        self.student_channels = student_channels
        self.teacher_channels = teacher_channels
        
        # Adapter to match dimensions
        if student_channels != teacher_channels:
            self.adapter = nn.Conv2d(student_channels, teacher_channels, 1)
        else:
            self.adapter = nn.Identity()
    
    def forward(self, student_attention, teacher_attention):
        """
        Transfer attention maps from teacher to student
        
        Args:
            student_attention: Student attention maps (B, H, W)
            teacher_attention: Teacher attention maps (B, H, W)
        """
        # Normalize attention maps
        student_norm = F.normalize(student_attention, p=2, dim=-1)
        teacher_norm = F.normalize(teacher_attention, p=2, dim=-1)
        
        # MSE loss between normalized attention maps
        at_loss = F.mse_loss(student_norm, teacher_norm)
        
        return at_loss

# Example usage
at_transfer = AttentionTransfer(768, 768)
student_attn = torch.randn(32, 12, 64, 64)
teacher_attn = torch.randn(32, 12, 64, 64)
loss = at_transfer(student_attn, teacher_attn)
```

### 1.4 Feature-Based Distillation

```python
class FeatureDistillation(nn.Module):
    def __init__(self, student_dim, teacher_dim):
        super().__init__()
        self.student_dim = student_dim
        self.teacher_dim = teacher_dim
        
        # Projection layer to match dimensions
        self.projection = nn.Linear(student_dim, teacher_dim)
    
    def forward(self, student_features, teacher_features):
        """
        Distill intermediate layer features
        
        Args:
            student_features: Student intermediate features
            teacher_features: Teacher intermediate features
        """
        # Project student features to teacher dimension
        projected = self.projection(student_features)
        
        # Cosine similarity loss
        loss = 1 - F.cosine_similarity(projected, teacher_features, dim=-1).mean()
        
        return loss

# Example usage
fd = FeatureDistillation(768, 1024)
student_feat = torch.randn(32, 128, 768)
teacher_feat = torch.randn(32, 128, 1024)
loss = fd(student_feat, teacher_feat)
```

## Part 2: Model Pruning

### 2.1 Structured Pruning

```python
import torch
import torch.nn as nn

class StructuredPruning:
    def __init__(self, model, pruning_ratio=0.3):
        self.model = model
        self.pruning_ratio = pruning_ratio
    
    def prune_channels(self, layer, pruning_ratio):
        """
        Prune entire channels from a layer
        
        Args:
            layer: Conv2d or Linear layer
            pruning_ratio: Fraction of channels to prune
        """
        if isinstance(layer, nn.Conv2d):
            # Calculate channel importance using L1 norm
            weight = layer.weight.data
            channel_importance = weight.abs().sum(dim=(1, 2, 3))
            
            # Get pruning threshold
            num_channels = channel_importance.shape[0]
            num_prune = int(num_channels * pruning_ratio)
            threshold = torch.topk(channel_importance, num_prune, largest=False)[0][-1]
            
            # Create mask
            mask = channel_importance > threshold
            
            # Apply mask
            layer.weight.data[~mask] = 0
            if layer.bias is not None:
                layer.bias.data[~mask] = 0
            
            return mask
    
    def prune_model(self):
        """Prune all convolutional layers in model"""
        for name, module in self.model.named_modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                self.prune_channels(module, self.pruning_ratio)

# Example usage
model = nn.Sequential(
    nn.Conv2d(3, 64, 3),
    nn.ReLU(),
    nn.Conv2d(64, 128, 3)
)
pruner = StructuredPruning(model, pruning_ratio=0.3)
pruner.prune_model()
```

### 2.2 Unstructured Pruning

```python
class UnstructuredPruning:
    def __init__(self, model, pruning_ratio=0.3):
        self.model = model
        self.pruning_ratio = pruning_ratio
    
    def magnitude_pruning(self, layer):
        """
        Prune weights based on magnitude
        
        Args:
            layer: Neural network layer
        """
        weight = layer.weight.data
        
        # Calculate pruning threshold
        threshold = torch.quantile(
            weight.abs().flatten(),
            self.pruning_ratio
        )
        
        # Create mask and apply
        mask = weight.abs() > threshold
        layer.weight.data *= mask.float()
        
        return mask
    
    def iterative_pruning(self, train_loader, epochs=10):
        """
        Iteratively prune and fine-tune model
        
        Args:
            train_loader: Training data loader
            epochs: Number of fine-tuning epochs
        """
        for epoch in range(epochs):
            # Prune
            for module in self.model.modules():
                if isinstance(module, (nn.Conv2d, nn.Linear)):
                    self.magnitude_pruning(module)
            
            # Fine-tune
            self._fine_tune_epoch(train_loader)
    
    def _fine_tune_epoch(self, train_loader):
        """Fine-tune for one epoch"""
        optimizer = torch.optim.Adam(self.model.parameters())
        criterion = nn.CrossEntropyLoss()
        
        for batch_idx, (data, target) in enumerate(train_loader):
            optimizer.zero_grad()
            output = self.model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()

# Example usage
pruner = UnstructuredPruning(model, pruning_ratio=0.5)
pruner.iterative_pruning(train_loader, epochs=5)
```

## Part 3: Quantization

### 3.1 Post-Training Quantization (PTQ)

```python
import torch
import torch.nn as nn
from torch.quantization import quantize_dynamic

class PostTrainingQuantization:
    def __init__(self, model):
        self.model = model
    
    def quantize_dynamic(self):
        """
        Apply dynamic quantization to model
        Quantizes weights to int8, activations remain float32
        """
        quantized_model = quantize_dynamic(
            self.model,
            {nn.Linear, nn.LSTM, nn.GRU},
            dtype=torch.qint8
        )
        return quantized_model
    
    def quantize_static(self, calibration_loader):
        """
        Apply static quantization using calibration data
        
        Args:
            calibration_loader: Data loader for calibration
        """
        # Prepare model for quantization
        self.model.qconfig = torch.quantization.get_default_qconfig('fbgemm')
        torch.quantization.prepare(self.model, inplace=True)
        
        # Calibrate with sample data
        with torch.no_grad():
            for data, _ in calibration_loader:
                self.model(data)
        
        # Convert to quantized model
        torch.quantization.convert(self.model, inplace=True)
        
        return self.model

# Example usage
model = nn.Sequential(
    nn.Linear(784, 256),
    nn.ReLU(),
    nn.Linear(256, 10)
)
ptq = PostTrainingQuantization(model)
quantized_model = ptq.quantize_dynamic()
```

### 3.2 Quantization-Aware Training (QAT)

```python
class QuantizationAwareTraining:
    def __init__(self, model, learning_rate=0.001):
        self.model = model
        self.learning_rate = learning_rate
    
    def prepare_for_qat(self):
        """Prepare model for quantization-aware training"""
        self.model.qconfig = torch.quantization.get_default_qat_qconfig('fbgemm')
        torch.quantization.prepare_qat(self.model, inplace=True)
    
    def train_with_qat(self, train_loader, epochs=10):
        """
        Train model with quantization awareness
        
        Args:
            train_loader: Training data loader
            epochs: Number of training epochs
        """
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.learning_rate)
        criterion = nn.CrossEntropyLoss()
        
        for epoch in range(epochs):
            total_loss = 0
            for batch_idx, (data, target) in enumerate(train_loader):
                optimizer.zero_grad()
                
                # Forward pass
                output = self.model(data)
                loss = criterion(output, target)
                
                # Backward pass
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
            
            print(f"Epoch {epoch+1}/{epochs}, Loss: {total_loss/len(train_loader):.4f}")
    
    def convert_to_quantized(self):
        """Convert to quantized model"""
        torch.quantization.convert(self.model, inplace=True)
        return self.model

# Example usage
qat = QuantizationAwareTraining(model)
qat.prepare_for_qat()
qat.train_with_qat(train_loader, epochs=5)
quantized_model = qat.convert_to_quantized()
```

### 3.3 Mixed Precision Quantization

```python
class MixedPrecisionQuantization:
    def __init__(self, model):
        self.model = model
    
    def apply_mixed_precision(self):
        """
        Apply mixed precision training
        Uses float16 for forward/backward, float32 for weights
        """
        from torch.cuda.amp import autocast, GradScaler
        
        self.scaler = GradScaler()
        self.autocast = autocast
    
    def train_step(self, data, target, optimizer, criterion):
        """
        Single training step with mixed precision
        
        Args:
            data: Input batch
            target: Target batch
            optimizer: Optimizer
            criterion: Loss function
        """
        optimizer.zero_grad()
        
        # Forward pass with autocast
        with self.autocast():
            output = self.model(data)
            loss = criterion(output, target)
        
        # Backward pass with gradient scaling
        self.scaler.scale(loss).backward()
        self.scaler.step(optimizer)
        self.scaler.update()
        
        return loss.item()

# Example usage
mp_quant = MixedPrecisionQuantization(model)
mp_quant.apply_mixed_precision()
```

## Part 4: Weight Sharing

### 4.1 Clustering-Based Weight Sharing

```python
import numpy as np
from sklearn.cluster import KMeans

class WeightSharing:
    def __init__(self, model, num_clusters=256):
        self.model = model
        self.num_clusters = num_clusters
    
    def cluster_weights(self, layer):
        """
        Cluster weights and replace with cluster centers
        
        Args:
            layer: Neural network layer
        """
        weight = layer.weight.data.cpu().numpy()
        original_shape = weight.shape
        
        # Flatten weights
        weight_flat = weight.flatten().reshape(-1, 1)
        
        # Cluster weights
        kmeans = KMeans(n_clusters=self.num_clusters, random_state=42)
        kmeans.fit(weight_flat)
        
        # Replace weights with cluster centers
        clustered_weights = kmeans.cluster_centers_[kmeans.labels_]
        clustered_weights = clustered_weights.reshape(original_shape)
        
        # Update layer weights
        layer.weight.data = torch.from_numpy(clustered_weights).float()
        
        return kmeans
    
    def apply_weight_sharing(self):
        """Apply weight sharing to all layers"""
        for module in self.model.modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                self.cluster_weights(module)

# Example usage
ws = WeightSharing(model, num_clusters=256)
ws.apply_weight_sharing()
```

### 4.2 Huffman Coding for Weights

```python
class HuffmanWeightEncoding:
    def __init__(self, model):
        self.model = model
    
    def encode_weights(self, layer):
        """
        Encode weights using Huffman coding
        
        Args:
            layer: Neural network layer
        """
        import heapq
        from collections import defaultdict, Counter
        
        weight = layer.weight.data.cpu().numpy()
        
        # Quantize weights to reduce alphabet size
        quantized = np.round(weight * 100).astype(int)
        
        # Build frequency table
        freq = Counter(quantized.flatten())
        
        # Build Huffman tree
        heap = [[count, [symbol, ""]] for symbol, count in freq.items()]
        heapq.heapify(heap)
        
        while len(heap) > 1:
            lo = heapq.heappop(heap)
            hi = heapq.heappop(heap)
            for pair in lo[1:]:
                pair[1] = '0' + pair[1]
            for pair in hi[1:]:
                pair[1] = '1' + pair[1]
            heapq.heappush(heap, [lo[0] + hi[0]] + lo[1:] + hi[1:])
        
        huffman_code = sorted(heapq.heappop(heap)[1:], key=lambda p: (len(p[-1]), p))
        
        return dict(huffman_code)

# Example usage
hwe = HuffmanWeightEncoding(model)
huffman_codes = hwe.encode_weights(model.fc1)
```

## Part 5: Practical Implementation

### 5.1 Combined Compression Pipeline

```python
class CompressionPipeline:
    def __init__(self, model, config):
        self.model = model
        self.config = config
    
    def compress(self, train_loader, val_loader):
        """
        Apply multiple compression techniques in sequence
        
        Args:
            train_loader: Training data loader
            val_loader: Validation data loader
        """
        print("Step 1: Knowledge Distillation")
        self._apply_distillation(train_loader)
        
        print("Step 2: Pruning")
        pruner = StructuredPruning(self.model, self.config['pruning_ratio'])
        pruner.prune_model()
        
        print("Step 3: Quantization-Aware Training")
        qat = QuantizationAwareTraining(self.model)
        qat.prepare_for_qat()
        qat.train_with_qat(train_loader, epochs=5)
        
        print("Step 4: Weight Sharing")
        ws = WeightSharing(self.model, self.config['num_clusters'])
        ws.apply_weight_sharing()
        
        print("Step 5: Final Quantization")
        quantized_model = qat.convert_to_quantized()
        
        return quantized_model
    
    def _apply_distillation(self, train_loader):
        """Apply knowledge distillation"""
        # Implementation here
        pass

# Example usage
config = {
    'pruning_ratio': 0.3,
    'num_clusters': 256,
    'temperature': 4.0
}
pipeline = CompressionPipeline(model, config)
compressed_model = pipeline.compress(train_loader, val_loader)
```

### 5.2 Compression Metrics

```python
class CompressionMetrics:
    @staticmethod
    def model_size(model):
        """Calculate model size in MB"""
        param_size = 0
        for param in model.parameters():
            param_size += param.nelement() * param.element_size()
        return param_size / (1024 * 1024)
    
    @staticmethod
    def compression_ratio(original_model, compressed_model):
        """Calculate compression ratio"""
        original_size = CompressionMetrics.model_size(original_model)
        compressed_size = CompressionMetrics.model_size(compressed_model)
        return original_size / compressed_size
    
    @staticmethod
    def inference_time(model, input_data, num_runs=100):
        """Measure average inference time"""
        import time
        
        model.eval()
        with torch.no_grad():
            # Warmup
            for _ in range(10):
                model(input_data)
            
            # Measure
            start = time.time()
            for _ in range(num_runs):
                model(input_data)
            end = time.time()
        
        return (end - start) / num_runs
    
    @staticmethod
    def sparsity(model):
        """Calculate model sparsity (% of zero weights)"""
        total_params = 0
        zero_params = 0
        
        for param in model.parameters():
            total_params += param.nelement()
            zero_params += (param == 0).sum().item()
        
        return (zero_params / total_params) * 100

# Example usage
metrics = CompressionMetrics()
print(f"Original size: {metrics.model_size(model):.2f} MB")
print(f"Compressed size: {metrics.model_size(compressed_model):.2f} MB")
print(f"Compression ratio: {metrics.compression_ratio(model, compressed_model):.2f}x")
print(f"Sparsity: {metrics.sparsity(compressed_model):.2f}%")
```

## Part 6: Advanced Techniques

### 6.1 Neural Architecture Search for Compression

```python
class NASForCompression:
    def __init__(self, search_space):
        self.search_space = search_space
    
    def evaluate_architecture(self, architecture, val_loader):
        """
        Evaluate a specific architecture configuration
        
        Args:
            architecture: Architecture configuration
            val_loader: Validation data loader
        """
        model = self._build_model(architecture)
        
        # Evaluate accuracy
        accuracy = self._evaluate_accuracy(model, val_loader)
        
        # Calculate model size
        size = CompressionMetrics.model_size(model)
        
        # Calculate latency
        latency = CompressionMetrics.inference_time(model, next(iter(val_loader))[0])
        
        # Multi-objective score
        score = accuracy - 0.1 * (size / 100) - 0.1 * (latency * 1000)
        
        return score, accuracy, size, latency
    
    def _build_model(self, architecture):
        """Build model from architecture specification"""
        # Implementation here
        pass
    
    def _evaluate_accuracy(self, model, val_loader):
        """Evaluate model accuracy"""
        model.eval()
        correct = 0
        total = 0
        
        with torch.no_grad():
            for data, target in val_loader:
                output = model(data)
                _, predicted = torch.max(output.data, 1)
                total += target.size(0)
                correct += (predicted == target).sum().item()
        
        return correct / total

# Example usage
nas = NASForCompression(search_space)
score, acc, size, latency = nas.evaluate_architecture(architecture, val_loader)
```

### 6.2 Lottery Ticket Hypothesis

```python
class LotteryTicketHypothesis:
    def __init__(self, model, pruning_ratio=0.2):
        self.model = model
        self.pruning_ratio = pruning_ratio
        self.masks = {}
    
    def find_lottery_ticket(self, train_loader, epochs=10, iterations=5):
        """
        Find lottery ticket through iterative pruning and retraining
        
        Args:
            train_loader: Training data loader
            epochs: Epochs per iteration
            iterations: Number of pruning iterations
        """
        # Save initial weights
        initial_weights = {name: param.clone() for name, param in self.model.named_parameters()}
        
        for iteration in range(iterations):
            print(f"Iteration {iteration + 1}/{iterations}")
            
            # Train
            self._train(train_loader, epochs)
            
            # Prune
            self._prune_weights()
            
            # Reset to initial weights (but keep mask)
            for name, param in self.model.named_parameters():
                param.data = initial_weights[name].clone()
                if name in self.masks:
                    param.data *= self.masks[name]
    
    def _train(self, train_loader, epochs):
        """Train model"""
        optimizer = torch.optim.Adam(self.model.parameters())
        criterion = nn.CrossEntropyLoss()
        
        for epoch in range(epochs):
            for data, target in train_loader:
                optimizer.zero_grad()
                output = self.model(data)
                loss = criterion(output, target)
                loss.backward()
                optimizer.step()
    
    def _prune_weights(self):
        """Prune smallest magnitude weights"""
        for name, param in self.model.named_parameters():
            if 'weight' in name:
                # Calculate pruning threshold
                threshold = torch.quantile(
                    param.abs().flatten(),
                    self.pruning_ratio
                )
                
                # Create and save mask
                mask = param.abs() > threshold
                self.masks[name] = mask.float()
                
                # Apply mask
                param.data *= mask.float()

# Example usage
lth = LotteryTicketHypothesis(model, pruning_ratio=0.2)
lth.find_lottery_ticket(train_loader, epochs=10, iterations=5)
```

## Part 7: Best Practices and Performance Analysis

### 7.1 Compression Best Practices

1. **Start with Knowledge Distillation**: Improves student model capacity
2. **Apply Pruning Gradually**: Iterative pruning with fine-tuning
3. **Use Quantization-Aware Training**: Better than post-training quantization
4. **Combine Techniques**: Distillation + Pruning + Quantization
5. **Validate Frequently**: Monitor accuracy during compression
6. **Profile Before and After**: Measure actual speedup

### 7.2 Performance Comparison

```python
class CompressionComparison:
    def __init__(self, original_model, compressed_models):
        self.original_model = original_model
        self.compressed_models = compressed_models
    
    def compare_all(self, val_loader, test_input):
        """Compare all compression techniques"""
        results = {}
        
        # Original model
        results['Original'] = {
            'accuracy': self._evaluate_accuracy(self.original_model, val_loader),
            'size': CompressionMetrics.model_size(self.original_model),
            'latency': CompressionMetrics.inference_time(self.original_model, test_input),
            'sparsity': CompressionMetrics.sparsity(self.original_model)
        }
        
        # Compressed models
        for name, model in self.compressed_models.items():
            results[name] = {
                'accuracy': self._evaluate_accuracy(model, val_loader),
                'size': CompressionMetrics.model_size(model),
                'latency': CompressionMetrics.inference_time(model, test_input),
                'sparsity': CompressionMetrics.sparsity(model)
            }
        
        return results
    
    def _evaluate_accuracy(self, model, val_loader):
        """Evaluate model accuracy"""
        model.eval()
        correct = 0
        total = 0
        
        with torch.no_grad():
            for data, target in val_loader:
                output = model(data)
                _, predicted = torch.max(output.data, 1)
                total += target.size(0)
                correct += (predicted == target).sum().item()
        
        return correct / total

# Example usage
comparison = CompressionComparison(original_model, {
    'Distilled': distilled_model,
    'Pruned': pruned_model,
    'Quantized': quantized_model,
    'Combined': combined_model
})
results = comparison.compare_all(val_loader, test_input)
```

## Summary

Model compression is essential for deploying LLMs in resource-constrained environments. Key techniques include:

- **Knowledge Distillation**: Transfer knowledge from large to small models
- **Pruning**: Remove redundant weights and connections
- **Quantization**: Reduce precision of weights and activations
- **Weight Sharing**: Use fewer unique weight values
- **Combined Approaches**: Combine multiple techniques for maximum compression

The choice of technique depends on your specific requirements for accuracy, model size, and inference speed.
