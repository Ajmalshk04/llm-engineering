# LLM Interpretability and Mechanistic Understanding

## Part 1: Attention Visualization

### 1.1 Attention Head Analysis

```python
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np

class AttentionVisualizer:
    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer
    
    def extract_attention_weights(self, input_ids, layer_idx, head_idx):
        """
        Extract attention weights from specific layer and head
        
        Args:
            input_ids: Input token IDs
            layer_idx: Layer index
            head_idx: Attention head index
        """
        self.model.eval()
        
        with torch.no_grad():
            outputs = self.model(input_ids, output_attentions=True)
            attentions = outputs.attentions
        
        # Get attention weights for specific layer and head
        attention = attentions[layer_idx][0, head_idx]
        
        return attention.cpu().numpy()
    
    def visualize_attention(self, text, layer_idx=0, head_idx=0):
        """
        Visualize attention weights for text
        
        Args:
            text: Input text
            layer_idx: Layer index
            head_idx: Attention head index
        """
        # Tokenize
        tokens = self.tokenizer.tokenize(text)
        input_ids = self.tokenizer.convert_tokens_to_ids(tokens)
        input_ids = torch.tensor([input_ids])
        
        # Extract attention
        attention = self.extract_attention_weights(input_ids, layer_idx, head_idx)
        
        # Visualize
        fig, ax = plt.subplots(figsize=(10, 10))
        im = ax.imshow(attention, cmap='viridis')
        
        ax.set_xticks(range(len(tokens)))
        ax.set_yticks(range(len(tokens)))
        ax.set_xticklabels(tokens, rotation=45)
        ax.set_yticklabels(tokens)
        
        plt.colorbar(im)
        plt.title(f'Attention Layer {layer_idx}, Head {head_idx}')
        plt.tight_layout()
        
        return fig
    
    def analyze_attention_patterns(self, text):
        """
        Analyze attention patterns across all heads
        
        Args:
            text: Input text
        """
        tokens = self.tokenizer.tokenize(text)
        input_ids = self.tokenizer.convert_tokens_to_ids(tokens)
        input_ids = torch.tensor([input_ids])
        
        self.model.eval()
        with torch.no_grad():
            outputs = self.model(input_ids, output_attentions=True)
            attentions = outputs.attentions
        
        patterns = {
            'head_importance': [],
            'token_importance': [],
            'layer_patterns': []
        }
        
        for layer_idx, layer_attention in enumerate(attentions):
            layer_attention = layer_attention[0]  # Remove batch dimension
            
            # Calculate head importance (variance)
            head_importance = layer_attention.var(dim=(1, 2))
            patterns['head_importance'].append(head_importance.cpu().numpy())
            
            # Calculate token importance
            token_importance = layer_attention.sum(dim=1).mean(dim=0)
            patterns['token_importance'].append(token_importance.cpu().numpy())
        
        return patterns

# Example usage
visualizer = AttentionVisualizer(model, tokenizer)
fig = visualizer.visualize_attention("The cat sat on the mat", layer_idx=0, head_idx=0)
patterns = visualizer.analyze_attention_patterns("The cat sat on the mat")
```

## Part 2: Activation Analysis

### 2.1 Feature Importance

```python
class ActivationAnalyzer:
    def __init__(self, model):
        self.model = model
        self.activations = {}
    
    def register_hooks(self):
        """Register hooks to capture activations"""
        def get_activation(name):
            def hook(model, input, output):
                self.activations[name] = output.detach()
            return hook
        
        for name, module in self.model.named_modules():
            if isinstance(module, (nn.Linear, nn.Conv2d)):
                module.register_forward_hook(get_activation(name))
    
    def get_layer_activations(self, input_data, layer_name):
        """
        Get activations for specific layer
        
        Args:
            input_data: Input data
            layer_name: Name of layer
        """
        self.model.eval()
        
        with torch.no_grad():
            self.model(input_data)
        
        return self.activations.get(layer_name, None)
    
    def calculate_feature_importance(self, input_data, target):
        """
        Calculate feature importance using gradient-based method
        
        Args:
            input_data: Input data
            target: Target output
        """
        input_data.requires_grad = True
        
        output = self.model(input_data)
        loss = nn.CrossEntropyLoss()(output, target)
        
        loss.backward()
        
        # Feature importance is gradient magnitude
        importance = input_data.grad.abs().mean(dim=0)
        
        return importance.detach().cpu().numpy()
    
    def analyze_neuron_importance(self, layer_name, input_data):
        """
        Analyze importance of individual neurons
        
        Args:
            layer_name: Name of layer to analyze
            input_data: Input data
        """
        activations = self.get_layer_activations(input_data, layer_name)
        
        if activations is None:
            return None
        
        # Calculate neuron importance (variance across batch)
        neuron_importance = activations.var(dim=0).mean()
        
        # Calculate neuron sparsity (% of zero activations)
        sparsity = (activations == 0).float().mean(dim=0)
        
        return {
            'importance': neuron_importance.cpu().numpy(),
            'sparsity': sparsity.cpu().numpy()
        }

# Example usage
analyzer = ActivationAnalyzer(model)
analyzer.register_hooks()
importance = analyzer.calculate_feature_importance(input_data, target)
neuron_stats = analyzer.analyze_neuron_importance('fc1', input_data)
```

## Part 3: Mechanistic Interpretability

### 3.1 Circuit Analysis

```python
class CircuitAnalyzer:
    def __init__(self, model):
        self.model = model
    
    def identify_circuits(self, input_data, target_neuron):
        """
        Identify circuits (subgraphs) important for specific output
        
        Args:
            input_data: Input data
            target_neuron: Target neuron to analyze
        """
        # Compute gradients
        input_data.requires_grad = True
        output = self.model(input_data)
        
        # Backprop from target neuron
        target_output = output[:, target_neuron]
        target_output.sum().backward()
        
        # Identify important connections
        circuits = {}
        
        for name, param in self.model.named_parameters():
            if param.grad is not None:
                importance = param.grad.abs().mean()
                if importance > 0.01:  # Threshold
                    circuits[name] = importance.item()
        
        return circuits
    
    def trace_computation_path(self, input_data, target_neuron, depth=3):
        """
        Trace computation path from input to target neuron
        
        Args:
            input_data: Input data
            target_neuron: Target neuron
            depth: Depth of path to trace
        """
        path = []
        current_layer = target_neuron
        
        for _ in range(depth):
            # Find connections to current layer
            connections = self._find_connections(current_layer)
            path.append(connections)
            
            if not connections:
                break
            
            current_layer = connections[0]
        
        return path
    
    def _find_connections(self, neuron):
        """Find connections to a neuron"""
        # Implementation here
        pass

# Example usage
circuit_analyzer = CircuitAnalyzer(model)
circuits = circuit_analyzer.identify_circuits(input_data, target_neuron=10)
path = circuit_analyzer.trace_computation_path(input_data, target_neuron=10)
```

### 3.2 Probing Tasks

```python
class ProbingClassifier:
    def __init__(self, hidden_dim, num_classes):
        super().__init__()
        self.classifier = nn.Linear(hidden_dim, num_classes)
    
    def forward(self, hidden_states):
        return self.classifier(hidden_states)

class ProbeAnalyzer:
    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer
    
    def train_probe(self, train_data, layer_idx, num_epochs=10):
        """
        Train probing classifier on hidden states
        
        Args:
            train_data: Training data with labels
            layer_idx: Layer to probe
            num_epochs: Number of training epochs
        """
        # Extract hidden states
        hidden_states = self._extract_hidden_states(train_data, layer_idx)
        labels = torch.tensor([item['label'] for item in train_data])
        
        # Create and train probe
        probe = ProbingClassifier(hidden_states.shape[-1], num_classes=10)
        optimizer = torch.optim.Adam(probe.parameters())
        criterion = nn.CrossEntropyLoss()
        
        for epoch in range(num_epochs):
            output = probe(hidden_states)
            loss = criterion(output, labels)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        
        return probe
    
    def evaluate_probe(self, probe, test_data, layer_idx):
        """
        Evaluate probing classifier
        
        Args:
            probe: Trained probe
            test_data: Test data
            layer_idx: Layer to probe
        """
        hidden_states = self._extract_hidden_states(test_data, layer_idx)
        labels = torch.tensor([item['label'] for item in test_data])
        
        with torch.no_grad():
            output = probe(hidden_states)
            predictions = output.argmax(dim=1)
        
        accuracy = (predictions == labels).float().mean()
        
        return accuracy.item()
    
    def _extract_hidden_states(self, data, layer_idx):
        """Extract hidden states from specific layer"""
        # Implementation here
        pass

# Example usage
probe_analyzer = ProbeAnalyzer(model, tokenizer)
probe = probe_analyzer.train_probe(train_data, layer_idx=6)
accuracy = probe_analyzer.evaluate_probe(probe, test_data, layer_idx=6)
```

## Part 4: Saliency and Gradient Analysis

### 4.1 Gradient-Based Saliency

```python
class SaliencyAnalyzer:
    def __init__(self, model):
        self.model = model
    
    def compute_saliency(self, input_ids, target_class):
        """
        Compute saliency map using gradients
        
        Args:
            input_ids: Input token IDs
            target_class: Target class for gradient computation
        """
        input_ids.requires_grad = True
        
        # Forward pass
        output = self.model(input_ids)
        
        # Compute gradients
        target_score = output[0, target_class]
        target_score.backward()
        
        # Saliency is gradient magnitude
        saliency = input_ids.grad.abs().max(dim=-1)[0]
        
        return saliency.detach().cpu().numpy()
    
    def integrated_gradients(self, input_ids, target_class, steps=50):
        """
        Compute integrated gradients
        
        Args:
            input_ids: Input token IDs
            target_class: Target class
            steps: Number of integration steps
        """
        # Baseline (zero embeddings)
        baseline = torch.zeros_like(input_ids)
        
        # Interpolate between baseline and input
        integrated_grads = torch.zeros_like(input_ids, dtype=torch.float32)
        
        for step in range(steps):
            # Interpolation factor
            alpha = step / steps
            
            # Interpolated input
            interpolated = baseline + alpha * (input_ids - baseline)
            interpolated.requires_grad = True
            
            # Forward pass
            output = self.model(interpolated)
            target_score = output[0, target_class]
            
            # Compute gradients
            target_score.backward()
            
            # Accumulate gradients
            integrated_grads += interpolated.grad
        
        # Average gradients
        integrated_grads /= steps
        
        # Scale by input
        integrated_grads *= (input_ids - baseline)
        
        return integrated_grads.detach().cpu().numpy()
    
    def attention_rollout(self, input_ids):
        """
        Compute attention rollout for saliency
        
        Args:
            input_ids: Input token IDs
        """
        self.model.eval()
        
        with torch.no_grad():
            outputs = self.model(input_ids, output_attentions=True)
            attentions = outputs.attentions
        
        # Start with identity matrix
        rollout = torch.eye(input_ids.shape[1])
        
        # Multiply attention matrices
        for attention in attentions:
            attention = attention[0].mean(dim=0)  # Average over heads
            rollout = torch.matmul(attention, rollout)
        
        # Get saliency for first token
        saliency = rollout[0]
        
        return saliency.cpu().numpy()

# Example usage
saliency_analyzer = SaliencyAnalyzer(model)
saliency = saliency_analyzer.compute_saliency(input_ids, target_class=0)
integrated_grads = saliency_analyzer.integrated_gradients(input_ids, target_class=0)
rollout = saliency_analyzer.attention_rollout(input_ids)
```

## Part 5: Representation Analysis

### 5.1 Representation Similarity Analysis (RSA)

```python
class RepresentationSimilarityAnalysis:
    def __init__(self, model):
        self.model = model
    
    def compute_representational_similarity(self, input_data1, input_data2, layer_idx):
        """
        Compute similarity between representations
        
        Args:
            input_data1: First input
            input_data2: Second input
            layer_idx: Layer to analyze
        """
        # Extract representations
        rep1 = self._extract_representation(input_data1, layer_idx)
        rep2 = self._extract_representation(input_data2, layer_idx)
        
        # Compute cosine similarity
        similarity = torch.nn.functional.cosine_similarity(rep1, rep2, dim=-1)
        
        return similarity.mean().item()
    
    def compute_rsa_matrix(self, inputs, layer_idx):
        """
        Compute RSA matrix for multiple inputs
        
        Args:
            inputs: List of inputs
            layer_idx: Layer to analyze
        """
        n = len(inputs)
        rsa_matrix = np.zeros((n, n))
        
        representations = []
        for inp in inputs:
            rep = self._extract_representation(inp, layer_idx)
            representations.append(rep)
        
        for i in range(n):
            for j in range(n):
                similarity = torch.nn.functional.cosine_similarity(
                    representations[i],
                    representations[j],
                    dim=-1
                )
                rsa_matrix[i, j] = similarity.mean().item()
        
        return rsa_matrix
    
    def _extract_representation(self, input_data, layer_idx):
        """Extract representation from specific layer"""
        # Implementation here
        pass

# Example usage
rsa = RepresentationSimilarityAnalysis(model)
similarity = rsa.compute_representational_similarity(input1, input2, layer_idx=6)
rsa_matrix = rsa.compute_rsa_matrix(inputs, layer_idx=6)
```

## Summary

LLM interpretability provides insights into model behavior through:

- **Attention Visualization**: Understanding what model attends to
- **Activation Analysis**: Analyzing neuron and feature importance
- **Mechanistic Interpretability**: Identifying circuits and computation paths
- **Saliency Analysis**: Finding important input features
- **Representation Analysis**: Understanding learned representations

These techniques help build trust and understanding of LLM behavior.
