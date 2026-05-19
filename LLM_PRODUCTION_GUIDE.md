# LLM Production Implementation Guide

## Part 1: Complete Training Pipeline

### 1.1 Full Training Loop Implementation

```python
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.utils.data import DataLoader
import time

class LLMTrainer:
    def __init__(self, model, train_loader, val_loader, device='cuda'):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.optimizer = Adam(model.parameters(), lr=1e-4)
        self.criterion = nn.CrossEntropyLoss()
        self.scaler = torch.cuda.amp.GradScaler()
        
    def train_epoch(self):
        self.model.train()
        total_loss = 0
        
        for batch_idx, (input_ids, labels) in enumerate(self.train_loader):
            input_ids = input_ids.to(self.device)
            labels = labels.to(self.device)
            
            # Mixed precision forward pass
            with torch.cuda.amp.autocast():
                logits = self.model(input_ids)
                loss = self.criterion(logits.view(-1, logits.size(-1)), labels.view(-1))
            
            # Backward pass with gradient scaling
            self.scaler.scale(loss).backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            # Optimizer step
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.optimizer.zero_grad()
            
            total_loss += loss.item()
            
            if (batch_idx + 1) % 100 == 0:
                avg_loss = total_loss / (batch_idx + 1)
                print(f"Batch {batch_idx + 1}: Loss = {avg_loss:.4f}")
        
        return total_loss / len(self.train_loader)
    
    def validate(self):
        self.model.eval()
        total_loss = 0
        
        with torch.no_grad():
            for input_ids, labels in self.val_loader:
                input_ids = input_ids.to(self.device)
                labels = labels.to(self.device)
                
                logits = self.model(input_ids)
                loss = self.criterion(logits.view(-1, logits.size(-1)), labels.view(-1))
                total_loss += loss.item()
        
        return total_loss / len(self.val_loader)
    
    def train(self, num_epochs, warmup_steps=1000):
        best_val_loss = float('inf')
        
        for epoch in range(num_epochs):
            # Warmup learning rate
            if epoch * len(self.train_loader) < warmup_steps:
                for param_group in self.optimizer.param_groups:
                    param_group['lr'] = 1e-4 * (epoch * len(self.train_loader) / warmup_steps)
            
            train_loss = self.train_epoch()
            val_loss = self.validate()
            
            print(f"Epoch {epoch + 1}: Train Loss = {train_loss:.4f}, Val Loss = {val_loss:.4f}")
            
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(self.model.state_dict(), 'best_model.pt')
```

### 1.2 Distributed Training with DDP

```python
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

def setup_distributed():
    dist.init_process_group("nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    torch.cuda.set_device(rank)
    return rank, world_size

def train_distributed(rank, world_size, model, train_loader):
    setup_distributed()
    
    # Wrap model with DDP
    model = model.to(rank)
    model = DDP(model, device_ids=[rank])
    
    optimizer = Adam(model.parameters(), lr=1e-4)
    
    for epoch in range(num_epochs):
        # Set epoch for sampler
        train_loader.sampler.set_epoch(epoch)
        
        for batch_idx, (input_ids, labels) in enumerate(train_loader):
            input_ids = input_ids.to(rank)
            labels = labels.to(rank)
            
            logits = model(input_ids)
            loss = criterion(logits.view(-1, logits.size(-1)), labels.view(-1))
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            if rank == 0 and (batch_idx + 1) % 100 == 0:
                print(f"Epoch {epoch}, Batch {batch_idx + 1}: Loss = {loss.item():.4f}")

# Launch with: torchrun --nproc_per_node=4 train.py
```

---

## Part 2: Inference Optimization

### 2.1 Optimized Inference Server

```python
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import asyncio
from typing import List
import time

app = FastAPI()

class GenerationRequest(BaseModel):
    prompt: str
    max_tokens: int = 100
    temperature: float = 0.7
    top_p: float = 0.9

class GenerationResponse(BaseModel):
    generated_text: str
    tokens_generated: int
    latency_ms: float

# Load model once
device = "cuda" if torch.cuda.is_available() else "cpu"
model = AutoModelForCausalLM.from_pretrained("gpt2").to(device)
tokenizer = AutoTokenizer.from_pretrained("gpt2")

# Enable KV cache
model.config.use_cache = True

# Quantize for faster inference
model = torch.quantization.quantize_dynamic(
    model, {torch.nn.Linear}, dtype=torch.qint8
)

@app.post("/generate", response_model=GenerationResponse)
async def generate(request: GenerationRequest):
    start_time = time.time()
    
    try:
        # Tokenize input
        input_ids = tokenizer.encode(request.prompt, return_tensors="pt").to(device)
        
        # Generate with optimizations
        with torch.no_grad():
            output_ids = model.generate(
                input_ids,
                max_length=input_ids.shape[1] + request.max_tokens,
                temperature=request.temperature,
                top_p=request.top_p,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id,
                use_cache=True  # Enable KV cache
            )
        
        # Decode output
        generated_text = tokenizer.decode(output_ids[0], skip_special_tokens=True)
        tokens_generated = output_ids.shape[1] - input_ids.shape[1]
        latency_ms = (time.time() - start_time) * 1000
        
        return GenerationResponse(
            generated_text=generated_text,
            tokens_generated=tokens_generated,
            latency_ms=latency_ms
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/batch_generate")
async def batch_generate(requests: List[GenerationRequest]):
    """Batch inference for higher throughput"""
    results = []
    
    for request in requests:
        result = await generate(request)
        results.append(result)
    
    return results
```

### 2.2 KV Cache Management

```python
class KVCacheManager:
    def __init__(self, max_cache_size=1000):
        self.cache = {}
        self.max_cache_size = max_cache_size
        self.access_count = {}
    
    def get_cache(self, prompt_hash):
        """Retrieve cached KV values"""
        if prompt_hash in self.cache:
            self.access_count[prompt_hash] += 1
            return self.cache[prompt_hash]
        return None
    
    def set_cache(self, prompt_hash, kv_values):
        """Store KV values"""
        if len(self.cache) >= self.max_cache_size:
            # Evict least accessed
            lru_key = min(self.access_count, key=self.access_count.get)
            del self.cache[lru_key]
            del self.access_count[lru_key]
        
        self.cache[prompt_hash] = kv_values
        self.access_count[prompt_hash] = 1
    
    def clear_cache(self):
        """Clear all cached values"""
        self.cache.clear()
        self.access_count.clear()

# Usage
cache_manager = KVCacheManager()

def generate_with_cache(prompt, model, tokenizer):
    prompt_hash = hash(prompt)
    
    # Check cache
    cached_kv = cache_manager.get_cache(prompt_hash)
    
    input_ids = tokenizer.encode(prompt, return_tensors="pt")
    
    if cached_kv is not None:
        # Use cached KV values
        output = model.generate(
            input_ids,
            past_key_values=cached_kv,
            use_cache=True
        )
    else:
        # Generate and cache
        output = model.generate(
            input_ids,
            use_cache=True,
            output_hidden_states=True
        )
        # Store KV values
        cache_manager.set_cache(prompt_hash, output.past_key_values)
    
    return tokenizer.decode(output[0])
```

---

## Part 3: Monitoring and Observability

### 3.1 Comprehensive Monitoring

```python
import prometheus_client
from prometheus_client import Counter, Histogram, Gauge
import time
from functools import wraps

# Define metrics
request_count = Counter(
    'llm_requests_total',
    'Total number of requests',
    ['model', 'endpoint']
)

request_latency = Histogram(
    'llm_request_latency_seconds',
    'Request latency in seconds',
    ['model', 'endpoint'],
    buckets=(0.1, 0.5, 1.0, 2.0, 5.0)
)

error_count = Counter(
    'llm_errors_total',
    'Total number of errors',
    ['model', 'endpoint', 'error_type']
)

gpu_memory_usage = Gauge(
    'llm_gpu_memory_bytes',
    'GPU memory usage in bytes',
    ['gpu_id']
)

tokens_generated = Counter(
    'llm_tokens_generated_total',
    'Total tokens generated',
    ['model']
)

def monitor_request(model_name, endpoint):
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            start_time = time.time()
            try:
                result = func(*args, **kwargs)
                latency = time.time() - start_time
                
                request_count.labels(model=model_name, endpoint=endpoint).inc()
                request_latency.labels(model=model_name, endpoint=endpoint).observe(latency)
                
                if hasattr(result, 'tokens_generated'):
                    tokens_generated.labels(model=model_name).inc(result.tokens_generated)
                
                return result
            
            except Exception as e:
                error_count.labels(
                    model=model_name,
                    endpoint=endpoint,
                    error_type=type(e).__name__
                ).inc()
                raise
        
        return wrapper
    return decorator

# Usage
@monitor_request('gpt2', '/generate')
def generate_text(prompt):
    # Generation logic
    pass

# Monitor GPU memory
def update_gpu_metrics():
    for i in range(torch.cuda.device_count()):
        memory_used = torch.cuda.memory_allocated(i)
        gpu_memory_usage.labels(gpu_id=i).set(memory_used)
```

### 3.2 Logging and Tracing

```python
import logging
import json
from datetime import datetime

class StructuredLogger:
    def __init__(self, name):
        self.logger = logging.getLogger(name)
        handler = logging.StreamHandler()
        formatter = logging.Formatter('%(message)s')
        handler.setFormatter(formatter)
        self.logger.addHandler(handler)
        self.logger.setLevel(logging.INFO)
    
    def log_request(self, request_id, prompt, model, params):
        log_data = {
            'timestamp': datetime.utcnow().isoformat(),
            'request_id': request_id,
            'event': 'request_received',
            'model': model,
            'prompt_length': len(prompt),
            'params': params
        }
        self.logger.info(json.dumps(log_data))
    
    def log_response(self, request_id, tokens_generated, latency_ms, status='success'):
        log_data = {
            'timestamp': datetime.utcnow().isoformat(),
            'request_id': request_id,
            'event': 'response_sent',
            'tokens_generated': tokens_generated,
            'latency_ms': latency_ms,
            'status': status
        }
        self.logger.info(json.dumps(log_data))
    
    def log_error(self, request_id, error_type, error_message):
        log_data = {
            'timestamp': datetime.utcnow().isoformat(),
            'request_id': request_id,
            'event': 'error',
            'error_type': error_type,
            'error_message': error_message
        }
        self.logger.error(json.dumps(log_data))

# Usage
logger = StructuredLogger('llm_service')

@app.post("/generate")
async def generate(request: GenerationRequest):
    request_id = str(uuid.uuid4())
    logger.log_request(request_id, request.prompt, 'gpt2', request.dict())
    
    try:
        start = time.time()
        result = generate_text(request.prompt)
        latency = (time.time() - start) * 1000
        
        logger.log_response(request_id, len(result.split()), latency)
        return result
    
    except Exception as e:
        logger.log_error(request_id, type(e).__name__, str(e))
        raise
```

---

## Part 4: Advanced Optimization Techniques

### 4.1 Speculative Decoding

```python
class SpeculativeDecoder:
    def __init__(self, large_model, small_model, device='cuda'):
        self.large_model = large_model
        self.small_model = small_model
        self.device = device
    
    def decode(self, input_ids, max_tokens=100, num_speculate=5):
        """
        Speculative decoding:
        1. Small model predicts next N tokens
        2. Large model verifies predictions
        3. Accept correct predictions, reject and continue from first wrong
        """
        generated = input_ids.clone()
        
        for _ in range(max_tokens):
            # Small model predicts next num_speculate tokens
            small_predictions = []
            current_ids = generated.clone()
            
            for _ in range(num_speculate):
                with torch.no_grad():
                    logits = self.small_model(current_ids)
                    next_token = torch.argmax(logits[:, -1, :], dim=-1)
                    small_predictions.append(next_token.item())
                    current_ids = torch.cat([current_ids, next_token.unsqueeze(1)], dim=1)
            
            # Large model verifies predictions
            with torch.no_grad():
                large_logits = self.large_model(generated)
                
                accepted = 0
                for i, pred_token in enumerate(small_predictions):
                    next_token_large = torch.argmax(large_logits[:, -1, :], dim=-1).item()
                    
                    if pred_token == next_token_large:
                        generated = torch.cat([generated, torch.tensor([[pred_token]], device=self.device)], dim=1)
                        accepted += 1
                    else:
                        # Reject and use large model's prediction
                        generated = torch.cat([generated, torch.tensor([[next_token_large]], device=self.device)], dim=1)
                        break
                
                if accepted == 0:
                    # Large model's first prediction
                    next_token = torch.argmax(large_logits[:, -1, :], dim=-1)
                    generated = torch.cat([generated, next_token.unsqueeze(1)], dim=1)
        
        return generated

# Usage
speculative_decoder = SpeculativeDecoder(large_model, small_model)
output = speculative_decoder.decode(input_ids, max_tokens=100)
```

### 4.2 Prefix Caching

```python
class PrefixCache:
    def __init__(self, max_cache_size=10):
        self.cache = {}
        self.max_cache_size = max_cache_size
    
    def find_matching_prefix(self, input_ids):
        """Find longest matching prefix in cache"""
        best_match = None
        best_length = 0
        
        for cached_prefix, cached_kv in self.cache.items():
            # Check if input starts with cached prefix
            if len(input_ids) >= len(cached_prefix):
                if torch.equal(input_ids[:len(cached_prefix)], cached_prefix):
                    if len(cached_prefix) > best_length:
                        best_match = cached_kv
                        best_length = len(cached_prefix)
        
        return best_match, best_length
    
    def add_to_cache(self, prefix, kv_values):
        """Add prefix and KV values to cache"""
        if len(self.cache) >= self.max_cache_size:
            # Remove oldest entry
            oldest_key = next(iter(self.cache))
            del self.cache[oldest_key]
        
        self.cache[tuple(prefix.tolist())] = kv_values

# Usage
prefix_cache = PrefixCache()

def generate_with_prefix_cache(prompt, model, tokenizer):
    input_ids = tokenizer.encode(prompt, return_tensors="pt")
    
    # Check cache
    cached_kv, matched_length = prefix_cache.find_matching_prefix(input_ids)
    
    if cached_kv is not None:
        # Use cached KV for matched prefix
        remaining_ids = input_ids[:, matched_length:]
        output = model.generate(
            remaining_ids,
            past_key_values=cached_kv,
            use_cache=True
        )
    else:
        output = model.generate(input_ids, use_cache=True)
        prefix_cache.add_to_cache(input_ids[0], output.past_key_values)
    
    return tokenizer.decode(output[0])
```

---

## Part 5: Real-World Case Studies

### 5.1 Production Deployment Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                     Client Requests                          │
└────────────────────────┬────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────┐
│                   Load Balancer (Nginx)                      │
│              Round-robin / Least connections                 │
└────────────────────────┬────────────────────────────────────┘
                         │
        ┌────────────────┼────────────────┐
        ▼                ▼                ▼
┌──────────────┐  ┌──────────────┐  ┌──────────────┐
│ Inference    │  │ Inference    │  │ Inference    │
│ Server 1     │  │ Server 2     │  │ Server 3     │
│ (GPU 0)      │  │ (GPU 1)      │  │ (GPU 2)      │
└──────────────┘  └──────────────┘  └──────────────┘
        │                │                │
        └────────────────┼────────────────┘
                         │
                         ▼
        ┌────────────────────────────────┐
        │   Monitoring & Observability   │
        │  - Prometheus metrics          │
        │  - Grafana dashboards          │
        │  - ELK logging                 │
        └────────────────────────────────┘

Configuration:
- Model: Quantized (INT8)
- Batch size: 32
- Max sequence length: 512
- KV cache: Enabled
- Throughput: 1000 req/s per server
```

### 5.2 Cost Optimization

```python
class CostOptimizer:
    def __init__(self):
        self.gpu_cost_per_hour = {
            'A100': 3.06,
            'V100': 1.98,
            'T4': 0.35
        }
        self.inference_cost_per_token = 0.0001  # $0.0001 per 1K tokens
    
    def calculate_deployment_cost(self, requests_per_day, avg_tokens_per_request, gpu_type):
        """Calculate daily deployment cost"""
        # GPU cost
        gpu_hours_needed = (requests_per_day * avg_tokens_per_request) / (1000 * 3600)
        gpu_cost = gpu_hours_needed * self.gpu_cost_per_hour[gpu_type]
        
        # Token cost
        total_tokens = requests_per_day * avg_tokens_per_request
        token_cost = (total_tokens / 1000) * self.inference_cost_per_token
        
        total_cost = gpu_cost + token_cost
        cost_per_request = total_cost / requests_per_day
        
        return {
            'gpu_cost': gpu_cost,
            'token_cost': token_cost,
            'total_daily_cost': total_cost,
            'cost_per_request': cost_per_request
        }
    
    def recommend_gpu(self, requests_per_day, avg_tokens_per_request):
        """Recommend most cost-effective GPU"""
        costs = {}
        for gpu_type in self.gpu_cost_per_hour.keys():
            cost_data = self.calculate_deployment_cost(
                requests_per_day,
                avg_tokens_per_request,
                gpu_type
            )
            costs[gpu_type] = cost_data['total_daily_cost']
        
        best_gpu = min(costs, key=costs.get)
        return best_gpu, costs

# Usage
optimizer = CostOptimizer()
best_gpu, costs = optimizer.recommend_gpu(
    requests_per_day=10000,
    avg_tokens_per_request=100
)
print(f"Recommended GPU: {best_gpu}")
print(f"Costs: {costs}")
```

---

## Summary: Production Checklist

```
Pre-deployment:
☐ Model quantization (INT8 or FP16)
☐ KV cache enabled
☐ Batch inference implemented
☐ Load testing completed
☐ Latency benchmarks < 500ms (P95)
☐ Error handling implemented
☐ Monitoring setup complete

Deployment:
☐ Docker containerization
☐ Kubernetes manifests
☐ Load balancer configuration
☐ Auto-scaling policies
☐ Health checks configured
☐ Logging aggregation setup
☐ Alerting rules defined

Post-deployment:
☐ Monitor latency (P50, P95, P99)
☐ Monitor throughput (req/s, tokens/s)
☐ Monitor error rate (< 0.1%)
☐ Monitor GPU utilization (70-90%)
☐ Monitor memory usage
☐ Regular model updates
☐ Cost optimization reviews
```

---

End of Production Implementation Guide
