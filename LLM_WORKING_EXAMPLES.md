# LLM Working Examples & Code Snippets

## Part 1: Complete Working Examples

### 1.1 Simple LLM Inference

```python
# simple_inference.py
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

def simple_inference(prompt, model_name="gpt2"):
    """Simple LLM inference example"""
    
    # Load model and tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name)
    
    # Tokenize input
    input_ids = tokenizer.encode(prompt, return_tensors="pt")
    
    # Generate output
    with torch.no_grad():
        output_ids = model.generate(
            input_ids,
            max_length=100,
            temperature=0.7,
            top_p=0.9,
            do_sample=True
        )
    
    # Decode output
    generated_text = tokenizer.decode(output_ids[0], skip_special_tokens=True)
    
    return generated_text

# Usage
if __name__ == "__main__":
    prompt = "The future of AI is"
    result = simple_inference(prompt)
    print(f"Prompt: {prompt}")
    print(f"Generated: {result}")
```

### 1.2 Batch Inference

```python
# batch_inference.py
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

def batch_inference(prompts, model_name="gpt2", batch_size=4):
    """Batch inference for multiple prompts"""
    
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name)
    
    results = []
    
    # Process in batches
    for i in range(0, len(prompts), batch_size):
        batch_prompts = prompts[i:i+batch_size]
        
        # Tokenize batch
        inputs = tokenizer(
            batch_prompts,
            return_tensors="pt",
            padding=True,
            truncation=True
        )
        
        # Generate
        with torch.no_grad():
            output_ids = model.generate(
                inputs['input_ids'],
                attention_mask=inputs['attention_mask'],
                max_length=100,
                temperature=0.7,
                do_sample=True
            )
        
        # Decode
        batch_results = tokenizer.batch_decode(output_ids, skip_special_tokens=True)
        results.extend(batch_results)
    
    return results

# Usage
if __name__ == "__main__":
    prompts = [
        "The future of AI is",
        "Machine learning is",
        "Deep learning helps us"
    ]
    
    results = batch_inference(prompts)
    for prompt, result in zip(prompts, results):
        print(f"Prompt: {prompt}")
        print(f"Result: {result}\n")
```

### 1.3 Fine-tuning Example

```python
# fine_tune.py
from transformers import AutoTokenizer, AutoModelForCausalLM, TextDataset, Trainer, TrainingArguments
import torch

def fine_tune_model(train_file, model_name="gpt2", output_dir="./fine_tuned_model"):
    """Fine-tune a model on custom data"""
    
    # Load model and tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name)
    
    # Prepare dataset
    train_dataset = TextDataset(
        tokenizer=tokenizer,
        file_path=train_file,
        block_size=128
    )
    
    # Training arguments
    training_args = TrainingArguments(
        output_dir=output_dir,
        overwrite_output_dir=True,
        num_train_epochs=3,
        per_device_train_batch_size=4,
        save_steps=10_000,
        save_total_limit=2,
        logging_steps=100,
        learning_rate=5e-5,
        warmup_steps=500,
    )
    
    # Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
    )
    
    # Train
    trainer.train()
    
    # Save
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    
    return model, tokenizer

# Usage
if __name__ == "__main__":
    model, tokenizer = fine_tune_model("train.txt")
    print("✅ Fine-tuning complete!")
```

---

## Part 2: API Integration Examples

### 2.1 NVIDIA DeepSeek API

```javascript
// deepseek-example.js
import OpenAI from 'openai';
import dotenv from 'dotenv';

dotenv.config();

async function main() {
  const openai = new OpenAI({
    apiKey: process.env.API_KEY,
    baseURL: 'https://integrate.api.nvidia.com/v1',
  });

  console.log('🚀 Testing DeepSeek Flash Model\n');

  const completion = await openai.chat.completions.create({
    model: 'deepseek-ai/deepseek-v4-flash',
    messages: [
      {
        role: 'user',
        content: 'Explain quantum computing in simple terms'
      }
    ],
    max_tokens: 256,
    temperature: 0.7,
    top_p: 0.9,
  });

  console.log('Response:');
  console.log(completion.choices[0].message.content);
}

main().catch(console.error);
```

### 2.2 Streaming Response

```javascript
// streaming-example.js
import OpenAI from 'openai';
import dotenv from 'dotenv';

dotenv.config();

async function streamingExample() {
  const openai = new OpenAI({
    apiKey: process.env.API_KEY,
    baseURL: 'https://integrate.api.nvidia.com/v1',
  });

  console.log('🚀 Streaming Response\n');

  const stream = await openai.chat.completions.create({
    model: 'deepseek-ai/deepseek-v4-flash',
    messages: [
      {
        role: 'user',
        content: 'Write a short story about AI'
      }
    ],
    max_tokens: 500,
    temperature: 0.8,
    stream: true,
  });

  for await (const chunk of stream) {
    const content = chunk.choices[0]?.delta?.content || '';
    process.stdout.write(content);
  }

  console.log('\n\n✅ Stream complete');
}

streamingExample().catch(console.error);
```

---

## Part 3: RAG Implementation

### 3.1 Simple RAG

```python
# simple_rag.py
from transformers import AutoTokenizer, AutoModel
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import torch

class SimpleRAG:
    def __init__(self, model_name='sentence-transformers/all-MiniLM-L6-v2'):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        self.documents = []
        self.embeddings = []
    
    def add_documents(self, documents):
        """Add documents to knowledge base"""
        self.documents = documents
        self.embeddings = self._embed_documents(documents)
        print(f"✅ Added {len(documents)} documents")
    
    def _embed_documents(self, documents):
        """Embed documents"""
        embeddings = []
        for doc in documents:
            inputs = self.tokenizer(doc, return_tensors='pt', truncation=True)
            with torch.no_grad():
                outputs = self.model(**inputs)
            embedding = outputs.last_hidden_state.mean(dim=1).numpy()
            embeddings.append(embedding)
        return np.array(embeddings)
    
    def retrieve(self, query, top_k=3):
        """Retrieve relevant documents"""
        query_embedding = self._embed_documents([query])[0]
        similarities = cosine_similarity([query_embedding], self.embeddings)[0]
        top_indices = np.argsort(similarities)[-top_k:][::-1]
        
        return [
            {
                'document': self.documents[i],
                'similarity': similarities[i]
            }
            for i in top_indices
        ]
    
    def augment_prompt(self, query, top_k=3):
        """Create augmented prompt"""
        retrieved = self.retrieve(query, top_k)
        
        context = "Retrieved documents:\n"
        for i, item in enumerate(retrieved, 1):
            context += f"{i}. {item['document']}\n"
        
        return f"""Context:
{context}

Question: {query}

Answer based on the context:"""

# Usage
if __name__ == "__main__":
    rag = SimpleRAG()
    
    documents = [
        "Python is a programming language",
        "Machine learning is a subset of AI",
        "Deep learning uses neural networks",
        "Transformers are used in NLP"
    ]
    
    rag.add_documents(documents)
    
    query = "What is machine learning?"
    augmented = rag.augment_prompt(query)
    print(augmented)
```

---

## Part 4: Prompt Engineering Examples

### 4.1 Few-Shot Learning

```python
# few_shot_example.py

def sentiment_analysis_few_shot():
    """Few-shot sentiment analysis"""
    
    prompt = """Classify the sentiment of the text as positive, negative, or neutral.

Examples:
Text: "I love this movie!"
Sentiment: Positive

Text: "This is terrible."
Sentiment: Negative

Text: "It was okay."
Sentiment: Neutral

Text: "This product is amazing!"
Sentiment:"""
    
    return prompt

def code_generation_few_shot():
    """Few-shot code generation"""
    
    prompt = """Generate Python code for the given task.

Examples:
Task: Calculate factorial of a number
Code:
def factorial(n):
    if n <= 1:
        return 1
    return n * factorial(n - 1)

Task: Check if a number is prime
Code:
def is_prime(n):
    if n < 2:
        return False
    for i in range(2, int(n**0.5) + 1):
        if n % i == 0:
            return False
    return True

Task: Reverse a string
Code:"""
    
    return prompt

def question_answering_few_shot():
    """Few-shot question answering"""
    
    prompt = """Answer the question based on the provided context.

Context: The Earth orbits the Sun at a distance of 150 million kilometers.

Question: How far is Earth from the Sun?
Answer: 150 million kilometers

Context: Python is a high-level programming language.

Question: What is Python?
Answer: Python is a high-level programming language.

Context: Machine learning is a subset of artificial intelligence.

Question: What is machine learning?
Answer:"""
    
    return prompt

# Usage
if __name__ == "__main__":
    print("Sentiment Analysis:")
    print(sentiment_analysis_few_shot())
    print("\n" + "="*60 + "\n")
    
    print("Code Generation:")
    print(code_generation_few_shot())
    print("\n" + "="*60 + "\n")
    
    print("Question Answering:")
    print(question_answering_few_shot())
```

### 4.2 Chain-of-Thought

```python
# chain_of_thought_example.py

def math_problem_cot():
    """Chain-of-thought for math problems"""
    
    prompt = """Solve the math problem step by step.

Problem: A train travels 100 miles in 2 hours. What is its average speed?

Let me think step by step:
1. I need to find the average speed
2. Average speed = Total distance / Total time
3. Total distance = 100 miles
4. Total time = 2 hours
5. Average speed = 100 / 2 = 50 miles per hour

Answer: 50 miles per hour

Problem: If a book costs $10 and you buy 3 books, how much do you spend?

Let me think step by step:"""
    
    return prompt

def reasoning_cot():
    """Chain-of-thought for reasoning"""
    
    prompt = """Answer the question by reasoning step by step.

Question: All roses are flowers. Some flowers fade quickly. Do all roses fade quickly?

Let me think step by step:
1. All roses are flowers (given)
2. Some flowers fade quickly (given)
3. This means some flowers fade quickly, but not necessarily all
4. Just because all roses are flowers doesn't mean they have all properties of flowers
5. Therefore, we cannot conclude that all roses fade quickly

Answer: No, we cannot conclude that all roses fade quickly.

Question: If it's raining, the ground is wet. The ground is wet. Is it raining?

Let me think step by step:"""
    
    return prompt

# Usage
if __name__ == "__main__":
    print("Math Problem with CoT:")
    print(math_problem_cot())
    print("\n" + "="*60 + "\n")
    
    print("Reasoning with CoT:")
    print(reasoning_cot())
```

---

## Part 5: Monitoring & Logging

### 5.1 Simple Monitoring

```python
# monitoring_example.py
import time
import json
from datetime import datetime

class SimpleMonitor:
    def __init__(self):
        self.metrics = {
            'requests': 0,
            'total_latency': 0,
            'errors': 0,
            'tokens_generated': 0
        }
    
    def log_request(self, prompt, response, latency_ms, tokens):
        """Log a request"""
        self.metrics['requests'] += 1
        self.metrics['total_latency'] += latency_ms
        self.metrics['tokens_generated'] += tokens
        
        log_entry = {
            'timestamp': datetime.utcnow().isoformat(),
            'prompt_length': len(prompt),
            'response_length': len(response),
            'latency_ms': latency_ms,
            'tokens': tokens
        }
        
        print(json.dumps(log_entry))
    
    def log_error(self, error_type, error_message):
        """Log an error"""
        self.metrics['errors'] += 1
        
        log_entry = {
            'timestamp': datetime.utcnow().isoformat(),
            'event': 'error',
            'error_type': error_type,
            'error_message': error_message
        }
        
        print(json.dumps(log_entry))
    
    def get_stats(self):
        """Get statistics"""
        avg_latency = (
            self.metrics['total_latency'] / self.metrics['requests']
            if self.metrics['requests'] > 0 else 0
        )
        
        return {
            'total_requests': self.metrics['requests'],
            'average_latency_ms': avg_latency,
            'total_errors': self.metrics['errors'],
            'total_tokens': self.metrics['tokens_generated'],
            'error_rate': (
                self.metrics['errors'] / self.metrics['requests']
                if self.metrics['requests'] > 0 else 0
            )
        }

# Usage
if __name__ == "__main__":
    monitor = SimpleMonitor()
    
    # Simulate requests
    for i in range(5):
        prompt = f"Test prompt {i}"
        response = f"Test response {i}" * 10
        latency = 100 + i * 10
        tokens = 50 + i * 5
        
        monitor.log_request(prompt, response, latency, tokens)
        time.sleep(0.1)
    
    # Simulate error
    monitor.log_error("APIError", "Rate limit exceeded")
    
    # Print stats
    print("\n" + "="*60)
    print("Statistics:")
    print(json.dumps(monitor.get_stats(), indent=2))
```

---

## Part 6: Performance Testing

### 6.1 Latency Benchmark

```python
# benchmark_latency.py
import time
import numpy as np
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

def benchmark_latency(model_name="gpt2", num_runs=10):
    """Benchmark model latency"""
    
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name)
    
    prompt = "The future of AI is"
    input_ids = tokenizer.encode(prompt, return_tensors="pt")
    
    latencies = []
    
    print(f"🧪 Benchmarking {model_name}...")
    print(f"Running {num_runs} iterations...\n")
    
    for i in range(num_runs):
        start = time.time()
        
        with torch.no_grad():
            output_ids = model.generate(
                input_ids,
                max_length=100,
                temperature=0.7,
                do_sample=True
            )
        
        latency = (time.time() - start) * 1000  # Convert to ms
        latencies.append(latency)
        
        print(f"Run {i+1}: {latency:.2f}ms")
    
    # Statistics
    print(f"\n{'='*40}")
    print(f"Mean latency: {np.mean(latencies):.2f}ms")
    print(f"Median latency: {np.median(latencies):.2f}ms")
    print(f"Std dev: {np.std(latencies):.2f}ms")
    print(f"Min latency: {np.min(latencies):.2f}ms")
    print(f"Max latency: {np.max(latencies):.2f}ms")
    print(f"P95 latency: {np.percentile(latencies, 95):.2f}ms")
    print(f"P99 latency: {np.percentile(latencies, 99):.2f}ms")

# Usage
if __name__ == "__main__":
    benchmark_latency("gpt2", num_runs=10)
```

### 6.2 Throughput Benchmark

```python
# benchmark_throughput.py
import time
import numpy as np
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

def benchmark_throughput(model_name="gpt2", batch_sizes=[1, 4, 8, 16]):
    """Benchmark model throughput"""
    
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name)
    
    prompt = "The future of AI is"
    
    print(f"🧪 Benchmarking throughput for {model_name}...\n")
    print(f"{'Batch Size':<15} {'Latency (ms)':<15} {'Throughput (req/s)':<20}")
    print("="*50)
    
    for batch_size in batch_sizes:
        prompts = [prompt] * batch_size
        
        inputs = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True
        )
        
        start = time.time()
        
        with torch.no_grad():
            output_ids = model.generate(
                inputs['input_ids'],
                attention_mask=inputs['attention_mask'],
                max_length=100,
                temperature=0.7,
                do_sample=True
            )
        
        latency = (time.time() - start) * 1000
        throughput = (batch_size / (latency / 1000))
        
        print(f"{batch_size:<15} {latency:<15.2f} {throughput:<20.2f}")

# Usage
if __name__ == "__main__":
    benchmark_throughput("gpt2", batch_sizes=[1, 2, 4, 8])
```

---

## Part 7: Error Handling

### 7.1 Robust Error Handling

```python
# error_handling_example.py
import logging
from typing import Optional

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class LLMError(Exception):
    """Base LLM error"""
    pass

class APIError(LLMError):
    """API error"""
    def __init__(self, status_code: int, message: str):
        self.status_code = status_code
        self.message = message
        super().__init__(f"API Error {status_code}: {message}")

class TimeoutError(LLMError):
    """Timeout error"""
    pass

def safe_generate(prompt: str, max_retries: int = 3) -> Optional[str]:
    """Generate with error handling"""
    
    for attempt in range(max_retries):
        try:
            logger.info(f"Attempt {attempt + 1}/{max_retries}")
            
            # Simulate API call
            if attempt < 2:
                raise APIError(429, "Rate limit exceeded")
            
            return "Generated response"
        
        except APIError as e:
            if e.status_code == 429:
                logger.warning(f"Rate limited, retrying...")
                continue
            else:
                logger.error(f"API error: {e}")
                raise
        
        except TimeoutError:
            logger.warning(f"Timeout, retrying...")
            continue
        
        except Exception as e:
            logger.error(f"Unexpected error: {e}")
            raise
    
    logger.error(f"Failed after {max_retries} attempts")
    return None

# Usage
if __name__ == "__main__":
    result = safe_generate("Test prompt")
    print(f"Result: {result}")
```

---

## Summary: Quick Start Commands

```bash
# Install dependencies
pip install transformers torch numpy scikit-learn

# Run simple inference
python simple_inference.py

# Run batch inference
python batch_inference.py

# Run fine-tuning
python fine_tune.py

# Run RAG
python simple_rag.py

# Run benchmarks
python benchmark_latency.py
python benchmark_throughput.py

# Run monitoring
python monitoring_example.py
```

---

End of Working Examples
