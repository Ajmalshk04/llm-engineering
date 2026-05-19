# Long Context Handling in LLMs

## Part 1: Rotary Position Embeddings (RoPE)

### 1.1 RoPE Fundamentals

```python
import torch
import torch.nn as nn
import math

class RotaryPositionEmbedding(nn.Module):
    """
    Rotary Position Embedding (RoPE)
    Encodes position information by rotating query and key vectors
    """
    
    def __init__(self, dim, max_seq_length=2048, base=10000):
        super().__init__()
        self.dim = dim
        self.max_seq_length = max_seq_length
        self.base = base
        
        # Precompute rotation matrices
        self.register_buffer('inv_freq', self._compute_inv_freq())
    
    def _compute_inv_freq(self):
        """Compute inverse frequencies"""
        # inv_freq = 1 / (base^(2i/d))
        inv_freq = 1.0 / (self.base ** (torch.arange(0, self.dim, 2).float() / self.dim))
        return inv_freq
    
    def forward(self, x, seq_len=None):
        """
        Apply rotary embeddings
        
        Args:
            x: Input tensor (batch, seq_len, dim)
            seq_len: Sequence length
        """
        if seq_len is None:
            seq_len = x.shape[1]
        
        # Compute rotation angles
        t = torch.arange(seq_len, device=x.device, dtype=self.inv_freq.dtype)
        freqs = torch.einsum('i,j->ij', t, self.inv_freq)
        
        # Duplicate frequencies for both real and imaginary parts
        emb = torch.cat([freqs, freqs], dim=-1)
        
        # Compute cos and sin
        cos_emb = emb.cos()
        sin_emb = emb.sin()
        
        # Apply rotation
        x_rotated = self._apply_rotation(x, cos_emb, sin_emb)
        
        return x_rotated
    
    def _apply_rotation(self, x, cos_emb, sin_emb):
        """Apply rotation to input"""
        # Reshape for rotation
        x_real = x[..., :self.dim//2]
        x_imag = x[..., self.dim//2:]
        
        # Apply rotation matrix
        x_rotated_real = x_real * cos_emb[..., :self.dim//2] - x_imag * sin_emb[..., self.dim//2:]
        x_rotated_imag = x_real * sin_emb[..., :self.dim//2] + x_imag * cos_emb[..., self.dim//2:]
        
        x_rotated = torch.cat([x_rotated_real, x_rotated_imag], dim=-1)
        
        return x_rotated

# Example usage
rope = RotaryPositionEmbedding(dim=768, max_seq_length=4096)
x = torch.randn(2, 512, 768)
x_with_rope = rope(x)
```

### 1.2 RoPE with Attention

```python
class RoPEAttention(nn.Module):
    def __init__(self, dim, num_heads=8, max_seq_length=2048):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)
        
        self.rope = RotaryPositionEmbedding(self.head_dim, max_seq_length)
    
    def forward(self, x, mask=None):
        """
        Forward pass with RoPE
        
        Args:
            x: Input tensor (batch, seq_len, dim)
            mask: Attention mask
        """
        batch_size, seq_len, _ = x.shape
        
        # Project to Q, K, V
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)
        
        # Reshape for multi-head attention
        q = q.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Apply RoPE
        q = self.rope(q)
        k = self.rope(k)
        
        # Compute attention
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))
        
        attn_weights = torch.softmax(scores, dim=-1)
        
        # Apply attention to values
        output = torch.matmul(attn_weights, v)
        
        # Reshape and project
        output = output.transpose(1, 2).contiguous()
        output = output.view(batch_size, seq_len, self.dim)
        output = self.out_proj(output)
        
        return output

# Example usage
rope_attn = RoPEAttention(dim=768, num_heads=8)
x = torch.randn(2, 512, 768)
output = rope_attn(x)
```

## Part 2: Alibi (Attention with Linear Biases)

### 2.1 ALiBi Implementation

```python
class ALiBiAttention(nn.Module):
    """
    Attention with Linear Biases (ALiBi)
    Adds linear biases to attention scores based on relative positions
    """
    
    def __init__(self, dim, num_heads=8):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)
        
        # Compute ALiBi slopes
        self.slopes = self._compute_slopes()
    
    def _compute_slopes(self):
        """Compute ALiBi slopes for each head"""
        # Slopes decrease exponentially
        slopes = []
        for i in range(self.num_heads):
            slope = 2 ** (-8 * (i + 1) / self.num_heads)
            slopes.append(slope)
        
        return torch.tensor(slopes)
    
    def _compute_alibi_bias(self, seq_len, device):
        """Compute ALiBi bias matrix"""
        # Create position indices
        positions = torch.arange(seq_len, device=device)
        
        # Compute relative distances
        distances = positions.unsqueeze(1) - positions.unsqueeze(0)
        
        # Apply slopes
        alibi_bias = distances.unsqueeze(0) * self.slopes.unsqueeze(-1).unsqueeze(-1).to(device)
        
        return alibi_bias
    
    def forward(self, x, mask=None):
        """
        Forward pass with ALiBi
        
        Args:
            x: Input tensor (batch, seq_len, dim)
            mask: Attention mask
        """
        batch_size, seq_len, _ = x.shape
        
        # Project to Q, K, V
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)
        
        # Reshape for multi-head attention
        q = q.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Compute attention scores
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        
        # Add ALiBi bias
        alibi_bias = self._compute_alibi_bias(seq_len, x.device)
        scores = scores + alibi_bias
        
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))
        
        attn_weights = torch.softmax(scores, dim=-1)
        
        # Apply attention to values
        output = torch.matmul(attn_weights, v)
        
        # Reshape and project
        output = output.transpose(1, 2).contiguous()
        output = output.view(batch_size, seq_len, self.dim)
        output = self.out_proj(output)
        
        return output

# Example usage
alibi_attn = ALiBiAttention(dim=768, num_heads=8)
x = torch.randn(2, 512, 768)
output = alibi_attn(x)
```

## Part 3: Sliding Window Attention

### 3.1 Sliding Window Implementation

```python
class SlidingWindowAttention(nn.Module):
    """
    Sliding Window Attention
    Only attends to nearby tokens within a window
    """
    
    def __init__(self, dim, num_heads=8, window_size=512):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.window_size = window_size
        
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)
    
    def forward(self, x, mask=None):
        """
        Forward pass with sliding window attention
        
        Args:
            x: Input tensor (batch, seq_len, dim)
            mask: Attention mask
        """
        batch_size, seq_len, _ = x.shape
        
        # Project to Q, K, V
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)
        
        # Reshape for multi-head attention
        q = q.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Create sliding window mask
        window_mask = self._create_window_mask(seq_len, x.device)
        
        # Compute attention scores
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        
        # Apply window mask
        scores = scores.masked_fill(window_mask == 0, float('-inf'))
        
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))
        
        attn_weights = torch.softmax(scores, dim=-1)
        
        # Apply attention to values
        output = torch.matmul(attn_weights, v)
        
        # Reshape and project
        output = output.transpose(1, 2).contiguous()
        output = output.view(batch_size, seq_len, self.dim)
        output = self.out_proj(output)
        
        return output
    
    def _create_window_mask(self, seq_len, device):
        """Create sliding window mask"""
        # Create position indices
        positions = torch.arange(seq_len, device=device)
        
        # Compute distances
        distances = positions.unsqueeze(1) - positions.unsqueeze(0)
        
        # Create mask (1 if within window, 0 otherwise)
        window_mask = (distances.abs() <= self.window_size).float()
        
        return window_mask

# Example usage
sliding_attn = SlidingWindowAttention(dim=768, num_heads=8, window_size=512)
x = torch.randn(2, 4096, 768)
output = sliding_attn(x)
```

## Part 4: State Space Models (Mamba)

### 4.1 Mamba Block

```python
class MambaBlock(nn.Module):
    """
    Mamba Block - State Space Model for efficient long sequence processing
    """
    
    def __init__(self, dim, state_size=16, expand_factor=2):
        super().__init__()
        self.dim = dim
        self.state_size = state_size
        self.expand_dim = dim * expand_factor
        
        # Input projection
        self.in_proj = nn.Linear(dim, self.expand_dim * 2)
        
        # State space parameters
        self.A = nn.Parameter(torch.randn(self.expand_dim, state_size))
        self.B_proj = nn.Linear(self.expand_dim, state_size)
        self.C_proj = nn.Linear(self.expand_dim, state_size)
        self.D = nn.Parameter(torch.randn(self.expand_dim))
        
        # Output projection
        self.out_proj = nn.Linear(self.expand_dim, dim)
    
    def forward(self, x):
        """
        Forward pass through Mamba block
        
        Args:
            x: Input tensor (batch, seq_len, dim)
        """
        batch_size, seq_len, _ = x.shape
        
        # Project input
        x_proj = self.in_proj(x)
        x_proj, gate = x_proj.chunk(2, dim=-1)
        
        # Initialize state
        state = torch.zeros(batch_size, self.expand_dim, self.state_size, device=x.device)
        
        # Process sequence
        outputs = []
        for t in range(seq_len):
            # Get input at time t
            x_t = x_proj[:, t, :]
            
            # Compute B and C
            B_t = self.B_proj(x_t)
            C_t = self.C_proj(x_t)
            
            # Update state: state = A @ state + B @ x
            state = torch.matmul(self.A.unsqueeze(0), state) + B_t.unsqueeze(-1) * x_t.unsqueeze(-1)
            
            # Compute output: y = C @ state + D * x
            y_t = torch.matmul(C_t.unsqueeze(1), state).squeeze(-1) + self.D * x_t
            
            outputs.append(y_t)
        
        # Stack outputs
        output = torch.stack(outputs, dim=1)
        
        # Apply gate
        output = output * torch.sigmoid(gate)
        
        # Project output
        output = self.out_proj(output)
        
        return output

# Example usage
mamba = MambaBlock(dim=768, state_size=16)
x = torch.randn(2, 4096, 768)
output = mamba(x)
```

## Part 5: Long Context Evaluation

### 5.1 Long Context Benchmarks

```python
class LongContextBenchmark:
    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer
    
    def evaluate_long_context(self, documents, queries, max_length=4096):
        """
        Evaluate model on long context tasks
        
        Args:
            documents: List of long documents
            queries: List of queries about documents
            max_length: Maximum context length
        """
        results = {
            'accuracy': 0,
            'retrieval_accuracy': 0,
            'reasoning_accuracy': 0
        }
        
        correct = 0
        
        for doc, query in zip(documents, queries):
            # Truncate document to max_length
            doc_tokens = self.tokenizer.encode(doc)[:max_length]
            doc_text = self.tokenizer.decode(doc_tokens)
            
            # Create prompt
            prompt = f"Document:\n{doc_text}\n\nQuestion: {query}\nAnswer:"
            
            # Get model response
            response = self.model.generate(
                self.tokenizer.encode(prompt, return_tensors='pt'),
                max_length=100
            )
            
            answer = self.tokenizer.decode(response[0])
            
            # Check if correct (simplified)
            if self._check_answer(answer, query):
                correct += 1
        
        results['accuracy'] = correct / len(documents)
        
        return results
    
    def _check_answer(self, answer, query):
        """Check if answer is correct"""
        # Simplified check
        return len(answer) > 0

# Example usage
benchmark = LongContextBenchmark(model, tokenizer)
results = benchmark.evaluate_long_context(documents, queries)
print(f"Accuracy: {results['accuracy']:.2%}")
```

## Summary

Long context handling enables LLMs to process extended sequences through:

- **RoPE**: Rotary position embeddings for position encoding
- **ALiBi**: Linear biases for relative position information
- **Sliding Window**: Efficient local attention
- **Mamba**: State space models for linear complexity
- **Proper Evaluation**: Benchmarking long context capabilities

These techniques are essential for handling documents and long-form content.
