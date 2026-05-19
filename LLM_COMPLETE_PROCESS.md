# Complete LLM Process: From User Input to Output

## Overview

```
User Input
    ↓
API Request
    ↓
Tokenization
    ↓
Embedding
    ↓
Positional Encoding
    ↓
Transformer Layers (Forward Pass)
    ↓
Output Layer
    ↓
Softmax & Probabilities
    ↓
Sampling
    ↓
Decoding
    ↓
API Response
    ↓
User Output
```

---

## Step 1: User Input

### What Happens

User types a message and sends it to the LLM API.

```
User: "What is the capital of France?"
```

### Behind the Scenes

```
1. User types in browser/app
2. Text captured as string
3. Sent to API endpoint
4. API receives HTTP request
5. Request validated
6. Passed to model pipeline
```

### Code Example

```python
# User sends request
user_input = "What is the capital of France?"

# API receives
@app.post("/chat")
def chat(message: str):
    response = process_llm(message)
    return response
```

---

## Step 2: API Request Processing

### Request Format

```json
{
  "model": "gpt-3.5-turbo",
  "messages": [
    {
      "role": "user",
      "content": "What is the capital of France?"
    }
  ],
  "temperature": 0.7,
  "max_tokens": 256,
  "top_p": 0.9
}
```

### Validation

```python
def validate_request(request):
    # Check model exists
    if request.model not in AVAILABLE_MODELS:
        raise ModelNotFound()
    
    # Check message format
    if not request.messages:
        raise EmptyMessages()
    
    # Check parameters
    if request.temperature < 0 or request.temperature > 2:
        raise InvalidTemperature()
    
    if request.max_tokens > MAX_TOKENS:
        raise TokenLimitExceeded()
    
    return True
```

### Load Model

```python
def load_model(model_name):
    # Check if already loaded
    if model_name in MODEL_CACHE:
        return MODEL_CACHE[model_name]
    
    # Load from disk/cloud
    model = load_pretrained_model(model_name)
    tokenizer = load_tokenizer(model_name)
    
    # Cache for future requests
    MODEL_CACHE[model_name] = (model, tokenizer)
    
    return model, tokenizer
```

---

## Step 3: Tokenization

### Input Text

```
"What is the capital of France?"
```

### Tokenization Process

```python
from transformers import GPT2Tokenizer

tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
text = "What is the capital of France?"

# Tokenize
tokens = tokenizer.encode(text)
print(tokens)
# Output: [1867, 318, 262, 3139, 286, 4881, 30]

# Get token strings
token_strings = tokenizer.convert_ids_to_tokens(tokens)
print(token_strings)
# Output: ['What', ' is', ' the', ' capital', ' of', ' France', '?']
```

### Detailed Breakdown

```
Text: "What is the capital of France?"

Step 1: Split into subwords (BPE)
["What", " is", " the", " capital", " of", " France", "?"]

Step 2: Map to token IDs
{
  "What": 1867,
  " is": 318,
  " the": 262,
  " capital": 3139,
  " of": 286,
  " France": 4881,
  "?": 30
}

Step 3: Create token ID sequence
[1867, 318, 262, 3139, 286, 4881, 30]

Step 4: Add special tokens (if needed)
[50256, 1867, 318, 262, 3139, 286, 4881, 30, 50256]
         ↑                                        ↑
      <START>                                  <END>
```

### Token Count

```
Tokens: [1867, 318, 262, 3139, 286, 4881, 30]
Count: 7 tokens

Approximate words: 7 tokens ≈ 5-6 words
(1 token ≈ 0.75 words on average)
```

---

## Step 4: Embedding

### Convert Token IDs to Vectors

```python
import torch
from transformers import GPT2Model, GPT2Tokenizer

tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
model = GPT2Model.from_pretrained("gpt2")

text = "What is the capital of France?"
input_ids = tokenizer.encode(text, return_tensors="pt")

# Get embeddings
with torch.no_grad():
    outputs = model(input_ids)
    embeddings = outputs.last_hidden_state

print(embeddings.shape)
# Output: torch.Size([1, 7, 768])
# 1 batch, 7 tokens, 768 embedding dimensions
```

### Embedding Lookup

```
Token ID: 1867 ("What")

Embedding Table (50257 × 768):
[
  [0.1, -0.2, 0.3, ...],  ← Token 0
  [0.2, 0.1, -0.1, ...],  ← Token 1
  ...
  [0.2, -0.5, 0.8, ...],  ← Token 1867 ("What")
  ...
]

Result: [0.2, -0.5, 0.8, 0.1, 0.3, -0.2, ...]  (768 dimensions)
```

### All Embeddings

```
Token 1867 ("What"):    [0.2, -0.5, 0.8, 0.1, ...]
Token 318 (" is"):      [0.1, 0.3, -0.2, 0.9, ...]
Token 262 (" the"):     [-0.4, 0.6, 0.5, -0.3, ...]
Token 3139 (" capital"): [0.5, -0.2, 0.6, 0.4, ...]
Token 286 (" of"):      [0.3, 0.1, -0.1, 0.2, ...]
Token 4881 (" France"): [0.7, -0.1, 0.2, 0.4, ...]
Token 30 ("?"):         [0.1, 0.5, -0.3, 0.1, ...]

Shape: (7, 768)
```

---

## Step 5: Positional Encoding

### Add Position Information

```python
import math
import torch

def positional_encoding(seq_len, d_model):
    pe = torch.zeros(seq_len, d_model)
    position = torch.arange(0, seq_len, dtype=torch.float).unsqueeze(1)
    
    div_term = torch.exp(torch.arange(0, d_model, 2).float() * 
                         -(math.log(10000.0) / d_model))
    
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)
    
    return pe

# Generate positional encoding
pe = positional_encoding(seq_len=7, d_model=768)
print(pe.shape)  # [7, 768]
```

### Positional Encoding Values

```
Position 0 ("What"):
PE[0] = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0, ...]

Position 1 (" is"):
PE[1] = [0.841, 0.540, 0.001, 1.0, 0.0, 1.0, ...]

Position 2 (" the"):
PE[2] = [0.909, -0.416, 0.003, 1.0, 0.0, 1.0, ...]

Position 3 (" capital"):
PE[3] = [0.141, -0.990, 0.004, 1.0, 0.0, 1.0, ...]

Position 4 (" of"):
PE[4] = [-0.756, -0.655, 0.005, 1.0, 0.0, 1.0, ...]

Position 5 (" France"):
PE[5] = [-0.959, 0.284, 0.006, 1.0, 0.0, 1.0, ...]

Position 6 ("?"):
PE[6] = [-0.279, 0.960, 0.008, 1.0, 0.0, 1.0, ...]
```

### Add to Embeddings

```
Embedding + Positional Encoding = Position-Aware Embedding

Token 0 ("What"):
[0.2, -0.5, 0.8, ...] + [0.0, 1.0, 0.0, ...] = [0.2, 0.5, 0.8, ...]

Token 1 (" is"):
[0.1, 0.3, -0.2, ...] + [0.841, 0.540, 0.001, ...] = [0.941, 0.840, -0.199, ...]

... (repeat for all tokens)

Result: (7, 768) - Position-aware embeddings
```

---

## Step 6: Transformer Layers (Forward Pass)

### Layer 1: Self-Attention

```
Input: Position-aware embeddings (7, 768)

Step 1: Create Q, K, V
Query (Q):   (7, 768) → (7, 12, 64)  [12 heads, 64 dims each]
Key (K):     (7, 768) → (7, 12, 64)
Value (V):   (7, 768) → (7, 12, 64)

Step 2: Calculate attention scores
For each head:
  Scores = Q · K^T / √64
  Shape: (7, 7)  [each token attends to all 7 tokens]

Step 3: Apply softmax
Attention weights: (7, 7) with values summing to 1

Step 4: Apply to values
Output = Attention_weights · V
Shape: (7, 12, 64)

Step 5: Concatenate heads
Output: (7, 768)
```

### Attention Visualization

```
Token "What" (position 0) attends to:
- "What": 0.25
- " is": 0.20
- " the": 0.15
- " capital": 0.15
- " of": 0.10
- " France": 0.10
- "?": 0.05

Token " capital" (position 3) attends to:
- "What": 0.05
- " is": 0.10
- " the": 0.20
- " capital": 0.30
- " of": 0.20
- " France": 0.10
- "?": 0.05

(Each token learns what to focus on)
```

### Layer 1: Feed-Forward

```
Input: (7, 768)

Dense Layer 1:
(7, 768) → (7, 3072)  [expand 4x]

Activation (GELU):
Apply non-linearity

Dense Layer 2:
(7, 3072) → (7, 768)  [compress back]

Output: (7, 768)
```

### Layer 1: Residual + Norm

```
Attention output: (7, 768)
+ Input: (7, 768)
= (7, 768)

Layer Norm:
Normalize to mean=0, std=1

FF output: (7, 768)
+ Normalized attention: (7, 768)
= (7, 768)

Layer Norm:
Normalize to mean=0, std=1

Output of Layer 1: (7, 768)
```

### Layers 2-12: Repeat

```
Layer 2:
Input: (7, 768) from Layer 1
→ Self-Attention → Feed-Forward → Residual + Norm
Output: (7, 768)

Layer 3:
Input: (7, 768) from Layer 2
→ Self-Attention → Feed-Forward → Residual + Norm
Output: (7, 768)

... (repeat for layers 4-12)

Final Output of Layer 12: (7, 768)
```

### What Each Layer Learns

```
Layer 1-3: Basic syntax and word relationships
Layer 4-6: Semantic relationships and context
Layer 7-9: Abstract concepts and reasoning
Layer 10-12: Task-specific patterns and output preparation
```

---

## Step 7: Output Layer (LM Head)

### Linear Projection

```python
# After 12 transformer layers
hidden_state = (7, 768)  # Last token's representation

# Linear projection to vocabulary
output_layer = nn.Linear(768, 50257)  # 50257 = vocab size
logits = output_layer(hidden_state)

print(logits.shape)
# Output: (7, 50257)
# 7 tokens, 50257 possible next tokens
```

### Logits for Last Token

```
Last token is "?" (position 6)

Logits for position 6:
[2.1, -0.5, 3.2, 1.8, 0.5, ..., -0.3]
 ↑    ↑    ↑    ↑    ↑         ↑
 |    |    |    |    |         |
 0    1    2    3    4    ...  50256

Interpretation:
- Token 0: logit = 2.1 (likely)
- Token 1: logit = -0.5 (unlikely)
- Token 2: logit = 3.2 (very likely)
- Token 3: logit = 1.8 (likely)
- ...
- Token 50256: logit = -0.3 (unlikely)
```

---

## Step 8: Softmax & Probabilities

### Convert Logits to Probabilities

```python
import torch.nn.functional as F

logits = torch.tensor([2.1, -0.5, 3.2, 1.8, 0.5, ..., -0.3])

# Apply softmax
probabilities = F.softmax(logits, dim=-1)

print(probabilities)
# Output: [0.05, 0.01, 0.75, 0.12, 0.03, ..., 0.01]
# Sum = 1.0
```

### Softmax Formula

```
softmax(x_i) = e^(x_i) / Σ(e^(x_j))

Example:
logits = [2.1, -0.5, 3.2, 1.8]

e^2.1 = 8.17
e^-0.5 = 0.61
e^3.2 = 24.53
e^1.8 = 6.05

Sum = 8.17 + 0.61 + 24.53 + 6.05 = 39.36

Probabilities:
8.17 / 39.36 = 0.207
0.61 / 39.36 = 0.015
24.53 / 39.36 = 0.623
6.05 / 39.36 = 0.154

Result: [0.207, 0.015, 0.623, 0.154]
```

### Top Probabilities

```
Sorted by probability:

Token 2: 0.75 (75%)
Token 3: 0.12 (12%)
Token 0: 0.05 (5%)
Token 4: 0.03 (3%)
Token 1: 0.01 (1%)
... (rest < 1%)

Most likely next token: Token 2
```

---

## Step 9: Sampling

### Temperature Scaling

```python
temperature = 0.7

# Scale logits
scaled_logits = logits / temperature
# [2.1/0.7, -0.5/0.7, 3.2/0.7, 1.8/0.7, ...]
# [3.0, -0.71, 4.57, 2.57, ...]

# Apply softmax
probabilities = F.softmax(scaled_logits, dim=-1)
# [0.05, 0.005, 0.92, 0.025, ...]

# Sample
next_token = torch.multinomial(probabilities, num_samples=1)
# Result: Token 2 (92% probability)
```

### Top-P Filtering

```python
top_p = 0.9

# Sort probabilities
sorted_probs, sorted_indices = torch.sort(probabilities, descending=True)
# [0.92, 0.025, 0.02, 0.01, ...]

# Cumulative sum
cumsum = torch.cumsum(sorted_probs, dim=-1)
# [0.92, 0.945, 0.965, 0.975, ...]

# Find cutoff
cutoff_idx = torch.where(cumsum > top_p)[0][0]
# cutoff_idx = 1 (at 0.945, exceeded 0.9)

# Keep only top tokens
keep_indices = sorted_indices[:cutoff_idx+1]
# Keep tokens with cumsum <= 0.945

# Renormalize
filtered_probs = sorted_probs[:cutoff_idx+1]
filtered_probs = filtered_probs / filtered_probs.sum()
# [0.92/0.945, 0.025/0.945] = [0.973, 0.027]

# Sample
next_token = torch.multinomial(filtered_probs, num_samples=1)
# Result: Token 2 (97.3% probability)
```

### Sampling Result

```
Temperature: 0.7
Top-P: 0.9

Probabilities after filtering: [0.973, 0.027]
Sample: Token 2 (97.3% chance)

Token 2 ID: 318
Token 2 string: " is"

Next token: " is"
```

---

## Step 10: Decoding

### Token to Text

```python
tokenizer = GPT2Tokenizer.from_pretrained("gpt2")

# Next token ID
next_token_id = 318

# Decode to string
next_token_str = tokenizer.decode([next_token_id])
print(next_token_str)
# Output: " is"

# Add to output
output_tokens = [1867, 318, 262, 3139, 286, 4881, 30, 318]
output_text = tokenizer.decode(output_tokens)
print(output_text)
# Output: "What is the capital of France? is"
```

### Autoregressive Loop

```
Iteration 1:
Input: [1867, 318, 262, 3139, 286, 4881, 30]
Output token: 318 (" is")
Sequence: [1867, 318, 262, 3139, 286, 4881, 30, 318]

Iteration 2:
Input: [1867, 318, 262, 3139, 286, 4881, 30, 318]
Output token: 3, 2, 1 (let's say "Paris")
Sequence: [1867, 318, 262, 3139, 286, 4881, 30, 318, 3, 2, 1]

Iteration 3:
Input: [1867, 318, 262, 3139, 286, 4881, 30, 318, 3, 2, 1]
Output token: 50256 (<END>)
Stop generation

Final sequence: [1867, 318, 262, 3139, 286, 4881, 30, 318, 3, 2, 1, 50256]
```

### Decoding to Text

```
Token sequence: [1867, 318, 262, 3139, 286, 4881, 30, 318, 3, 2, 1, 50256]

Decode each token:
1867 → "What"
318 → " is"
262 → " the"
3139 → " capital"
286 → " of"
4881 → " France"
30 → "?"
318 → " is"
3 → " "
2 → "P"
1 → "a"
50256 → <END>

Concatenate: "What is the capital of France? is Pa"

Clean up: "What is the capital of France? is Paris"
```

---

## Step 11: API Response

### Format Response

```python
response = {
    "id": "chatcmpl-8MltBFqXrWN...",
    "object": "text_completion",
    "created": 1699564200,
    "model": "gpt-3.5-turbo",
    "choices": [
        {
            "text": " is Paris",
            "index": 0,
            "logprobs": None,
            "finish_reason": "stop"
        }
    ],
    "usage": {
        "prompt_tokens": 7,
        "completion_tokens": 3,
        "total_tokens": 10
    }
}
```

### Send Response

```python
@app.post("/chat")
def chat(request: ChatRequest):
    # ... process request ...
    
    response = {
        "choices": [{"text": generated_text}],
        "usage": {"total_tokens": total_tokens}
    }
    
    return JSONResponse(response)
```

---

## Step 12: User Output

### Display to User

```
User sees:

Q: "What is the capital of France?"
A: "The capital of France is Paris"
```

### Complete Conversation

```
User: "What is the capital of France?"
Assistant: "The capital of France is Paris"

User: "What is its population?"
Assistant: "Paris has a population of approximately 2.2 million people"

User: "Tell me more about it"
Assistant: "Paris is the capital and most populous city of France..."
```

---

## Complete Flow Diagram

```
┌─────────────────────────────────────────────────────────────┐
│ USER INPUT: "What is the capital of France?"                │
└────────────────────┬────────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────────┐
│ TOKENIZATION                                                │
│ "What is the capital of France?"                            │
│ → [1867, 318, 262, 3139, 286, 4881, 30]                    │
└────────────────────┬────────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────────┐
│ EMBEDDING                                                   │
│ [1867, 318, 262, 3139, 286, 4881, 30]                      │
│ → (7, 768) embeddings                                       │
└────────────────────┬────────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────────┐
│ POSITIONAL ENCODING                                         │
│ (7, 768) + (7, 768) = (7, 768) position-aware embeddings   │
└────────────────────┬────────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────────┐
│ TRANSFORMER LAYERS (12 layers)                              │
│ Layer 1: Self-Attention + Feed-Forward + Residual + Norm   │
│ Layer 2: Self-Attention + Feed-Forward + Residual + Norm   │
│ ...                                                         │
│ Layer 12: Self-Attention + Feed-Forward + Residual + Norm  │
│ Output: (7, 768)                                            │
└────────────────────┬────────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────────┐
│ OUTPUT LAYER (LM Head)                                      │
│ (7, 768) → (7, 50257) logits                               │
└────────────────────┬────────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────────┐
│ SOFTMAX                                                     │
│ Logits → Probabilities (sum = 1.0)                         │
│ [0.05, 0.01, 0.75, 0.12, 0.03, ...]                       │
└────────────────────┬────────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────────┐
│ SAMPLING (Temperature + Top-P)                              │
│ Select next token: 318 (" is")                             │
└────────────────────┬────────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────────┐
│ AUTOREGRESSIVE LOOP                                         │
│ Repeat until <END> token or max_tokens                     │
│ Token 1: 318 (" is")                                       │
│ Token 2: 3 (" ")                                           │
│ Token 3: 2 ("P")                                           │
│ Token 4: 1 ("a")                                           │
│ Token 5: 50256 (<END>)                                     │
└────────────────────┬────────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────────┐
│ DECODING                                                    │
│ [318, 3, 2, 1, 50256] → " is Paris"                        │
└────────────────────┬────────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────────┐
│ API RESPONSE                                                │
│ {                                                           │
│   "choices": [{"text": " is Paris"}],                      │
│   "usage": {"total_tokens": 12}                            │
│ }                                                           │
└────────────────────┬────────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────────┐
│ USER OUTPUT                                                 │
│ Q: "What is the capital of France?"                        │
│ A: "The capital of France is Paris"                        │
└─────────────────────────────────────────────────────────────┘
```

---

## Detailed Timing

```
Operation                   Time (ms)    % of Total
─────────────────────────────────────────────────
Tokenization                1            0.1%
Embedding lookup            2            0.2%
Positional encoding         1            0.1%
Transformer Layer 1         50           5%
Transformer Layer 2         50           5%
...
Transformer Layer 12        50           5%
Output layer                10           1%
Softmax                     5            0.5%
Sampling                    2            0.2%
Decoding                    3            0.3%
─────────────────────────────────────────────────
TOTAL (per token)           ~600         100%

For 10 tokens: ~6 seconds
For 100 tokens: ~60 seconds
```

---

## Memory Usage

```
Operation                   Memory (MB)
─────────────────────────────────────
Model weights               4000 (for 7B model)
Embeddings (7 tokens)       5
Attention matrices          50
KV cache (per layer)        10
Intermediate activations    100
─────────────────────────────────────
TOTAL                       ~4165 MB (~4 GB)
```

---

## Complete Example with Numbers

```
INPUT: "What is the capital of France?"

STEP 1: Tokenization
Tokens: ["What", " is", " the", " capital", " of", " France", "?"]
IDs: [1867, 318, 262, 3139, 286, 4881, 30]

STEP 2: Embedding
Shape: (1, 7, 768)
Values: Random-looking floats

STEP 3: Positional Encoding
Add sinusoidal patterns to embeddings

STEP 4: Transformer Layer 1
- Self-Attention: Each token attends to all tokens
- Feed-Forward: Non-linear transformation
- Residual + Norm: Stabilize training
Output: (1, 7, 768)

STEP 5-15: Transformer Layers 2-12
Repeat layer 1 process 11 more times
Output: (1, 7, 768)

STEP 16: Output Layer
Linear projection: (1, 7, 768) → (1, 7, 50257)
Logits for last token: [2.1, -0.5, 3.2, 1.8, ...]

STEP 17: Softmax
Probabilities: [0.05, 0.01, 0.75, 0.12, ...]

STEP 18: Sampling
Temperature: 0.7
Top-P: 0.9
Selected token: 318 (" is")

STEP 19: Autoregressive Loop
Iteration 1: Generate " is"
Iteration 2: Generate " "
Iteration 3: Generate "P"
Iteration 4: Generate "a"
Iteration 5: Generate "r"
Iteration 6: Generate "i"
Iteration 7: Generate "s"
Iteration 8: Generate <END>

STEP 20: Decoding
Token IDs: [318, 3, 2, 1, 4, 5, 6, 50256]
Text: " is Paris"

OUTPUT: "The capital of France is Paris"
```

---

## Key Insights

1. **Tokenization** - Breaks text into manageable pieces
2. **Embedding** - Converts tokens to dense vectors
3. **Positional Encoding** - Adds position information
4. **Transformer Layers** - Learn relationships between tokens
5. **Output Layer** - Converts to probabilities
6. **Sampling** - Selects next token based on probabilities
7. **Autoregressive** - Generates one token at a time
8. **Decoding** - Converts tokens back to text

This is the complete journey from user input to LLM output!

