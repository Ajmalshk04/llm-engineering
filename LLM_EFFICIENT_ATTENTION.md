# Efficient Attention Mechanisms for LLMs

## Part 1: Linear Attention

### 1.1 Problem with Standard Attention

```
Standard Attention Complexity:
- Time: O(N²) where N = sequence length
- Space: O(N²)

Example:
N = 1000 tokens
Attention matrix: 1000 × 1000 = 1M elements
Memory: 1M * 4 bytes = 4 MB per layer

N = 4096 tokens (long context)
Attention matrix: 4096 × 4096 = 16.7M elements
Memory: 16.7M * 4 bytes = 67 MB per layer

For 12 layers: 67 MB * 12 = 804 MB just for attention!

Problem: Quadratic complexity limits sequence length
```

### 1.2 Linear Attention Implementation

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class LinearAttention(nn.Module):
    """
    Linear attention using kernel trick
    Attention(Q, K, V) = (Q @ K^T @ V) / (Q @ K^T @ 1)
    Computed as: Q @ (K^T @ V) / (Q @ (K^T @ 1))
    Complexity: O(N * d²) instead of O(N²)
    """
    
    def __init__(self, d_model, num_heads=8):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)
    
    def kernel_function(self, x):
        """Feature map: elu(x) + 1"""
        return F.elu(x) + 1
    
    def forward(self, Q, K, V, mask=None):
        batch_size = Q.shape[0]
        
        # Linear projections
        Q = self.W_q(Q)  # (batch, seq_len, d_model)
        K = self.W_k(K)
        V = self.W_v(V)
        
        # Split into multiple heads
        Q = Q.view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        K = K.view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        V = V.view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        
        # Apply kernel function
        Q_feat = self.kernel_function(Q)  # (batch, heads, seq_len, d_k)
        K_feat = self.kernel_function(K)
        
        # Compute K^T @ V
        KV = torch.einsum('bhsdk,bhsdv->bhdkv', K_feat, V)
        
        # Compute K^T @ 1 (sum of K over sequence)
        K_sum = K_feat.sum(dim=2, keepdim=True)  # (batch, heads, 1, d_k)
        
        # Compute Q @ (K^T @ V)
        numerator = torch.einsum('bhsdk,bhdkv->bhsv', Q_feat, KV)
        
        # Compute Q @ (K^T @ 1)
        denominator = torch.einsum('bhsdk,bhdkv->bhsv', Q_feat, K_sum.expand(-1, -1, K_feat.shape[2], -1).unsqueeze(-1))
        
        # Normalize
        output = numerator / (denominator + 1e-6)
        
        # Concatenate heads
        output = output.transpose(1, 2).contiguous()
        output = output.view(batch_size, -1, self.d_model)
        
        # Final projection
        output = self.W_o(output)
        
        return output

# Complexity comparison
print("Linear Attention Complexity:")
print("Time: O(N * d²) instead of O(N²)")
print("Space: O(N * d) instead of O(N²)")
print()
print("Example with N=4096, d=64:")
print("Standard: 4096² * 64 = 1.07B operations")
print("Linear: 4096 * 64² = 16.8M operations")
print("Speedup: 63x")
```

### 1.3 Performer (Random Features)

```python
class PerformerAttention(nn.Module):
    """
    Performer: Fast Transformers with Random Features
    Uses random projections to approximate attention
    """
    
    def __init__(self, d_model, num_heads=8, num_random_features=256):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.num_random_features = num_random_features
        
        # Random projection matrix
        self.register_buffer(
            'random_matrix',
            torch.randn(num_random_features, d_model)
        )
    
    def random_features(self, x):
        """Project to random features"""
        # x: (batch, heads, seq_len, d_k)
        batch, heads, seq_len, d_k = x.shape
        
        # Project
        x_proj = torch.matmul(x, self.random_matrix.T)  # (batch, heads, seq_len, num_features)
        
        # Apply kernel (e.g., elu + 1)
        x_feat = F.elu(x_proj) + 1
        
        return x_feat
    
    def forward(self, Q, K, V):
        batch_size = Q.shape[0]
        
        # Project to random features
        Q_feat = self.random_features(Q)
        K_feat = self.random_features(K)
        
        # Compute attention with random features
        # Attention ≈ (Q_feat @ K_feat^T @ V) / (Q_feat @ K_feat^T @ 1)
        
        KV = torch.einsum('bhsf,bhsv->bhfv', K_feat, V)
        K_sum = K_feat.sum(dim=2, keepdim=True)
        
        numerator = torch.einsum('bhsf,bhfv->bhsv', Q_feat, KV)
        denominator = torch.einsum('bhsf,bhfv->bhsv', Q_feat, K_sum.expand(-1, -1, K_feat.shape[2], -1).unsqueeze(-1))
        
        output = numerator / (denominator + 1e-6)
        
        return output
```

---

## Part 2: Sparse Attention

### 2.1 Local Attention

```python
class LocalAttention(nn.Module):
    """
    Local attention: only attend to nearby tokens
    Complexity: O(N * W) where W = window size
    """
    
    def __init__(self, d_model, num_heads=8, window_size=128):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.window_size = window_size
        
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)
    
    def forward(self, Q, K, V):
        batch_size, seq_len, d_model = Q.shape
        
        # Project
        Q = self.W_q(Q)
        K = self.W_k(K)
        V = self.W_v(V)
        
        # Reshape for multi-head
        Q = Q.view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        K = K.view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        V = V.view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        
        # Create local attention mask
        mask = self.create_local_mask(seq_len)
        
        # Compute attention
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        scores = scores.masked_fill(mask == 0, float('-inf'))
        
        attention = F.softmax(scores, dim=-1)
        output = torch.matmul(attention, V)
        
        # Reshape
        output = output.transpose(1, 2).contiguous()
        output = output.view(batch_size, seq_len, d_model)
        output = self.W_o(output)
        
        return output
    
    def create_local_mask(self, seq_len):
        """Create mask for local attention"""
        mask = torch.zeros(seq_len, seq_len)
        
        for i in range(seq_len):
            start = max(0, i - self.window_size // 2)
            end = min(seq_len, i + self.window_size // 2)
            mask[i, start:end] = 1
        
        return mask.unsqueeze(0).unsqueeze(0)  # (1, 1, seq_len, seq_len)

# Complexity comparison
print("Local Attention Complexity:")
print("Window size: 128")
print("Sequence length: 4096")
print()
print("Standard attention: 4096² = 16.7M operations")
print("Local attention: 4096 * 128 = 524K operations")
print("Speedup: 32x")
```

### 2.2 Strided Attention

```python
class StridedAttention(nn.Module):
    """
    Strided attention: attend to every k-th token
    Complexity: O(N * N/k) = O(N²/k)
    """
    
    def __init__(self, d_model, num_heads=8, stride=4):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.stride = stride
        
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)
    
    def forward(self, Q, K, V):
        batch_size, seq_len, d_model = Q.shape
        
        # Project
        Q = self.W_q(Q)
        K = self.W_k(K)
        V = self.W_v(V)
        
        # Reshape for multi-head
        Q = Q.view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        K = K.view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        V = V.view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        
        # Strided selection
        K_strided = K[:, :, ::self.stride, :]
        V_strided = V[:, :, ::self.stride, :]
        
        # Compute attention
        scores = torch.matmul(Q, K_strided.transpose(-2, -1)) / math.sqrt(self.d_k)
        attention = F.softmax(scores, dim=-1)
        output = torch.matmul(attention, V_strided)
        
        # Reshape
        output = output.transpose(1, 2).contiguous()
        output = output.view(batch_size, seq_len, d_model)
        output = self.W_o(output)
        
        return output
```

---

## Part 3: Grouped Query Attention (GQA)

### 3.1 GQA Implementation

```python
class GroupedQueryAttention(nn.Module):
    """
    Grouped Query Attention (GQA)
    - Multiple query heads share key/value heads
    - Reduces KV cache size
    - Maintains performance
    """
    
    def __init__(self, d_model, num_query_heads=8, num_kv_heads=2):
        super().__init__()
        self.d_model = d_model
        self.num_query_heads = num_query_heads
        self.num_kv_heads = num_kv_heads
        
        assert num_query_heads % num_kv_heads == 0
        self.num_groups = num_query_heads // num_kv_heads
        
        self.d_k = d_model // num_query_heads
        self.d_v = d_model // num_query_heads
        
        # Projections
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model // self.num_groups)
        self.W_v = nn.Linear(d_model, d_model // self.num_groups)
        self.W_o = nn.Linear(d_model, d_model)
    
    def forward(self, Q, K, V):
        batch_size, seq_len, d_model = Q.shape
        
        # Project
        Q = self.W_q(Q)  # (batch, seq_len, d_model)
        K = self.W_k(K)  # (batch, seq_len, d_model // num_groups)
        V = self.W_v(V)  # (batch, seq_len, d_model // num_groups)
        
        # Reshape for multi-head
        Q = Q.view(batch_size, seq_len, self.num_query_heads, self.d_k).transpose(1, 2)
        # (batch, num_query_heads, seq_len, d_k)
        
        K = K.view(batch_size, seq_len, self.num_kv_heads, self.d_k).transpose(1, 2)
        # (batch, num_kv_heads, seq_len, d_k)
        
        V = V.view(batch_size, seq_len, self.num_kv_heads, self.d_v).transpose(1, 2)
        # (batch, num_kv_heads, seq_len, d_v)
        
        # Repeat K and V for each group
        K = K.repeat_interleave(self.num_groups, dim=1)
        V = V.repeat_interleave(self.num_groups, dim=1)
        
        # Compute attention
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        attention = F.softmax(scores, dim=-1)
        output = torch.matmul(attention, V)
        
        # Reshape
        output = output.transpose(1, 2).contiguous()
        output = output.view(batch_size, seq_len, d_model)
        output = self.W_o(output)
        
        return output

# Memory comparison
print("GQA Memory Savings:")
print()
print("Standard Multi-Head Attention:")
print("- 8 query heads, 8 key heads, 8 value heads")
print("- KV cache: 8 * seq_len * d_k * 2 (K and V)")
print()
print("Grouped Query Attention:")
print("- 8 query heads, 2 key heads, 2 value heads")
print("- KV cache: 2 * seq_len * d_k * 2 (K and V)")
print("- Memory reduction: 4x")
print()
print("Multi-Query Attention (extreme GQA):")
print("- 8 query heads, 1 key head, 1 value head")
print("- KV cache: 1 * seq_len * d_k * 2 (K and V)")
print("- Memory reduction: 8x")
```

### 3.2 Multi-Query Attention (MQA)

```python
class MultiQueryAttention(nn.Module):
    """
    Multi-Query Attention (MQA)
    - All query heads share single key/value head
    - Maximum KV cache reduction
    - Slight performance trade-off
    """
    
    def __init__(self, d_model, num_query_heads=8):
        super().__init__()
        self.d_model = d_model
        self.num_query_heads = num_query_heads
        self.d_k = d_model // num_query_heads
        
        # Projections
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, self.d_k)  # Single head
        self.W_v = nn.Linear(d_model, self.d_k)  # Single head
        self.W_o = nn.Linear(d_model, d_model)
    
    def forward(self, Q, K, V):
        batch_size, seq_len, d_model = Q.shape
        
        # Project
        Q = self.W_q(Q)  # (batch, seq_len, d_model)
        K = self.W_k(K)  # (batch, seq_len, d_k)
        V = self.W_v(V)  # (batch, seq_len, d_k)
        
        # Reshape Q for multi-head
        Q = Q.view(batch_size, seq_len, self.num_query_heads, self.d_k).transpose(1, 2)
        # (batch, num_query_heads, seq_len, d_k)
        
        # K and V remain single head
        K = K.unsqueeze(1)  # (batch, 1, seq_len, d_k)
        V = V.unsqueeze(1)  # (batch, 1, seq_len, d_k)
        
        # Compute attention
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        attention = F.softmax(scores, dim=-1)
        output = torch.matmul(attention, V)
        
        # Reshape
        output = output.transpose(1, 2).contiguous()
        output = output.view(batch_size, seq_len, d_model)
        output = self.W_o(output)
        
        return output
```

---

## Part 4: Comparison & Benchmarks

```python
import time

class AttentionBenchmark:
    @staticmethod
    def benchmark_attention_types(seq_len=1024, d_model=768, num_heads=8):
        """Benchmark different attention mechanisms"""
        
        Q = torch.randn(1, seq_len, d_model)
        K = torch.randn(1, seq_len, d_model)
        V = torch.randn(1, seq_len, d_model)
        
        results = {}
        
        # Standard Attention
        print("Benchmarking attention mechanisms...")
        print(f"Sequence length: {seq_len}, Model dim: {d_model}\n")
        
        # 1. Standard Attention
        standard_attn = StandardAttention(d_model, num_heads)
        start = time.time()
        for _ in range(10):
            _ = standard_attn(Q, K, V)
        standard_time = (time.time() - start) / 10
        results['Standard'] = standard_time
        print(f"Standard Attention: {standard_time*1000:.2f}ms")
        
        # 2. Linear Attention
        linear_attn = LinearAttention(d_model, num_heads)
        start = time.time()
        for _ in range(10):
            _ = linear_attn(Q, K, V)
        linear_time = (time.time() - start) / 10
        results['Linear'] = linear_time
        print(f"Linear Attention: {linear_time*1000:.2f}ms (Speedup: {standard_time/linear_time:.1f}x)")
        
        # 3. Local Attention
        local_attn = LocalAttention(d_model, num_heads, window_size=128)
        start = time.time()
        for _ in range(10):
            _ = local_attn(Q, K, V)
        local_time = (time.time() - start) / 10
        results['Local'] = local_time
        print(f"Local Attention: {local_time*1000:.2f}ms (Speedup: {standard_time/local_time:.1f}x)")
        
        # 4. GQA
        gqa = GroupedQueryAttention(d_model, num_query_heads=8, num_kv_heads=2)
        start = time.time()
        for _ in range(10):
            _ = gqa(Q, K, V)
        gqa_time = (time.time() - start) / 10
        results['GQA'] = gqa_time
        print(f"GQA: {gqa_time*1000:.2f}ms (Speedup: {standard_time/gqa_time:.1f}x)")
        
        # 5. MQA
        mqa = MultiQueryAttention(d_model, num_query_heads=8)
        start = time.time()
        for _ in range(10):
            _ = mqa(Q, K, V)
        mqa_time = (time.time() - start) / 10
        results['MQA'] = mqa_time
        print(f"MQA: {mqa_time*1000:.2f}ms (Speedup: {standard_time/mqa_time:.1f}x)")
        
        return results

# Benchmark results
print("="*60)
print("ATTENTION MECHANISM COMPARISON")
print("="*60)
print()
print("Complexity Analysis:")
print("-" * 60)
print(f"{'Mechanism':<20} {'Time':<15} {'Space':<15} {'Speedup':<10}")
print("-" * 60)
print(f"{'Standard':<20} {'O(N²)':<15} {'O(N²)':<15} {'1x':<10}")
print(f"{'Linear':<20} {'O(N*d²)':<15} {'O(N*d)':<15} {'~100x':<10}")
print(f"{'Local (W=128)':<20} {'O(N*W)':<15} {'O(N*W)':<15} {'~32x':<10}")
print(f"{'Strided (s=4)':<20} {'O(N²/s)':<15} {'O(N²/s)':<15} {'~4x':<10}")
print(f"{'GQA (8→2 heads)':<20} {'O(N²)':<15} {'O(N*d/4)':<15} {'1x (mem 4x)':<10}")
print(f"{'MQA (8→1 head)':<20} {'O(N²)':<15} {'O(N*d/8)':<15} {'1x (mem 8x)':<10}")
print("-" * 60)
```

---

## Summary: Efficient Attention Techniques

| Technique | Complexity | Memory | Use Case | Trade-off |
|-----------|-----------|--------|----------|-----------|
| Standard | O(N²) | O(N²) | Short sequences | Baseline |
| Linear | O(N*d²) | O(N*d) | Long sequences | Slight accuracy loss |
| Local | O(N*W) | O(N*W) | Long documents | Limited context |
| Strided | O(N²/s) | O(N²/s) | Medium sequences | Sparse attention |
| GQA | O(N²) | O(N*d/g) | All | Minimal |
| MQA | O(N²) | O(N*d) | All | Slight accuracy loss |

---

End of Efficient Attention Mechanisms
