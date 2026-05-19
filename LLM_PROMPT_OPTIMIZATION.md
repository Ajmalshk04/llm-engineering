# Prompt Optimization and In-Context Learning

## Part 1: AutoPrompt

### 1.1 Gradient-Based Prompt Optimization

```python
import torch
import torch.nn as nn
from torch.optim import Adam

class AutoPrompt:
    def __init__(self, model, tokenizer, task_description):
        self.model = model
        self.tokenizer = tokenizer
        self.task_description = task_description
        self.prompt_tokens = None
    
    def initialize_prompt(self, prompt_length=10):
        """
        Initialize prompt with random tokens
        
        Args:
            prompt_length: Length of prompt to optimize
        """
        # Initialize with random token embeddings
        vocab_size = len(self.tokenizer)
        random_token_ids = torch.randint(0, vocab_size, (prompt_length,))
        
        # Get embeddings
        embeddings = self.model.get_input_embeddings()
        self.prompt_embeddings = embeddings(random_token_ids).clone().detach()
        self.prompt_embeddings.requires_grad = True
        
        return self.prompt_embeddings
    
    def optimize_prompt(self, train_examples, num_steps=100, learning_rate=0.01):
        """
        Optimize prompt using gradient descent
        
        Args:
            train_examples: List of (input, target) pairs
            num_steps: Number of optimization steps
            learning_rate: Learning rate
        """
        optimizer = Adam([self.prompt_embeddings], lr=learning_rate)
        
        for step in range(num_steps):
            total_loss = 0
            
            for input_text, target_text in train_examples:
                # Tokenize input and target
                input_ids = self.tokenizer.encode(input_text, return_tensors='pt')
                target_ids = self.tokenizer.encode(target_text, return_tensors='pt')
                
                # Concatenate prompt with input
                combined_ids = torch.cat([self.prompt_embeddings, input_ids], dim=1)
                
                # Forward pass
                output = self.model(inputs_embeds=combined_ids)
                logits = output.logits
                
                # Calculate loss
                loss = nn.CrossEntropyLoss()(logits.view(-1, logits.size(-1)), target_ids.view(-1))
                
                # Backward pass
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
            
            if (step + 1) % 10 == 0:
                print(f"Step {step+1}/{num_steps}, Loss: {total_loss/len(train_examples):.4f}")
    
    def get_optimized_prompt(self):
        """Get optimized prompt as text"""
        # Convert embeddings back to token IDs
        embeddings = self.model.get_input_embeddings()
        
        # Find nearest token for each embedding
        distances = torch.cdist(self.prompt_embeddings, embeddings.weight)
        token_ids = distances.argmin(dim=1)
        
        # Decode to text
        prompt_text = self.tokenizer.decode(token_ids)
        
        return prompt_text

# Example usage
autoprompt = AutoPrompt(model, tokenizer, "Sentiment classification")
autoprompt.initialize_prompt(prompt_length=10)
autoprompt.optimize_prompt(train_examples, num_steps=100)
optimized_prompt = autoprompt.get_optimized_prompt()
print(f"Optimized prompt: {optimized_prompt}")
```

## Part 2: Prompt Ensemble Methods

### 2.1 Ensemble Prompting

```python
class PromptEnsemble:
    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer
        self.prompts = []
    
    def add_prompt(self, prompt_text):
        """Add prompt to ensemble"""
        self.prompts.append(prompt_text)
    
    def ensemble_prediction(self, input_text, aggregation='majority'):
        """
        Get prediction using ensemble of prompts
        
        Args:
            input_text: Input text
            aggregation: Aggregation method ('majority', 'average', 'weighted')
        """
        predictions = []
        confidences = []
        
        for prompt in self.prompts:
            # Combine prompt with input
            full_input = f"{prompt}\n{input_text}"
            
            # Get model prediction
            output = self.model.generate(
                self.tokenizer.encode(full_input, return_tensors='pt'),
                max_length=100,
                num_return_sequences=1
            )
            
            prediction = self.tokenizer.decode(output[0])
            predictions.append(prediction)
            
            # Get confidence (log probability)
            with torch.no_grad():
                logits = self.model(self.tokenizer.encode(full_input, return_tensors='pt')).logits
                confidence = torch.softmax(logits, dim=-1).max().item()
                confidences.append(confidence)
        
        # Aggregate predictions
        if aggregation == 'majority':
            final_prediction = max(set(predictions), key=predictions.count)
        elif aggregation == 'average':
            # For numeric predictions
            final_prediction = sum(float(p) for p in predictions) / len(predictions)
        elif aggregation == 'weighted':
            # Weighted by confidence
            weights = torch.softmax(torch.tensor(confidences), dim=0)
            final_prediction = sum(float(p) * w.item() for p, w in zip(predictions, weights))
        
        return final_prediction, predictions, confidences

# Example usage
ensemble = PromptEnsemble(model, tokenizer)
ensemble.add_prompt("Classify the sentiment:")
ensemble.add_prompt("What is the sentiment?")
ensemble.add_prompt("Determine if positive or negative:")

prediction, all_predictions, confidences = ensemble.ensemble_prediction("Great product!")
print(f"Final prediction: {prediction}")
print(f"All predictions: {all_predictions}")
```

### 2.2 Prompt Diversity

```python
class PromptDiversity:
    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer
    
    def generate_diverse_prompts(self, task_description, num_prompts=5):
        """
        Generate diverse prompts for a task
        
        Args:
            task_description: Description of the task
            num_prompts: Number of prompts to generate
        """
        prompts = []
        
        # Different prompt templates
        templates = [
            "Task: {task}\nInput: ",
            "{task}\n",
            "Please {task}\n",
            "Instruction: {task}\n",
            "Q: {task}\nA: "
        ]
        
        for i in range(num_prompts):
            template = templates[i % len(templates)]
            prompt = template.format(task=task_description)
            prompts.append(prompt)
        
        return prompts
    
    def measure_prompt_diversity(self, prompts):
        """
        Measure diversity of prompts
        
        Args:
            prompts: List of prompts
        """
        # Encode prompts
        embeddings = []
        for prompt in prompts:
            tokens = self.tokenizer.encode(prompt, return_tensors='pt')
            with torch.no_grad():
                embedding = self.model.get_input_embeddings()(tokens).mean(dim=1)
            embeddings.append(embedding)
        
        embeddings = torch.cat(embeddings, dim=0)
        
        # Calculate pairwise distances
        distances = torch.cdist(embeddings, embeddings)
        
        # Average distance (excluding diagonal)
        mask = ~torch.eye(len(prompts), dtype=torch.bool)
        avg_distance = distances[mask].mean()
        
        return avg_distance.item()

# Example usage
diversity = PromptDiversity(model, tokenizer)
prompts = diversity.generate_diverse_prompts("Classify sentiment", num_prompts=5)
diversity_score = diversity.measure_prompt_diversity(prompts)
print(f"Prompt diversity score: {diversity_score:.4f}")
```

## Part 3: In-Context Learning Optimization

### 3.1 Example Selection

```python
class ExampleSelection:
    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer
    
    def select_similar_examples(self, query, examples, k=3):
        """
        Select k most similar examples to query
        
        Args:
            query: Query example
            examples: Pool of examples
            k: Number of examples to select
        """
        # Encode query
        query_tokens = self.tokenizer.encode(query, return_tensors='pt')
        with torch.no_grad():
            query_embedding = self.model.get_input_embeddings()(query_tokens).mean(dim=1)
        
        # Encode examples
        example_embeddings = []
        for example in examples:
            tokens = self.tokenizer.encode(example, return_tensors='pt')
            with torch.no_grad():
                embedding = self.model.get_input_embeddings()(tokens).mean(dim=1)
            example_embeddings.append(embedding)
        
        example_embeddings = torch.cat(example_embeddings, dim=0)
        
        # Calculate similarities
        similarities = torch.nn.functional.cosine_similarity(query_embedding, example_embeddings)
        
        # Select top k
        top_k_indices = torch.topk(similarities, k)[1]
        selected_examples = [examples[i] for i in top_k_indices]
        
        return selected_examples
    
    def select_diverse_examples(self, examples, k=3):
        """
        Select k diverse examples
        
        Args:
            examples: Pool of examples
            k: Number of examples to select
        """
        # Encode all examples
        embeddings = []
        for example in examples:
            tokens = self.tokenizer.encode(example, return_tensors='pt')
            with torch.no_grad():
                embedding = self.model.get_input_embeddings()(tokens).mean(dim=1)
            embeddings.append(embedding)
        
        embeddings = torch.cat(embeddings, dim=0)
        
        # Greedy selection for diversity
        selected_indices = [0]
        
        for _ in range(k - 1):
            max_min_distance = -1
            best_idx = -1
            
            for i in range(len(examples)):
                if i in selected_indices:
                    continue
                
                # Minimum distance to selected examples
                distances = torch.norm(embeddings[i] - embeddings[selected_indices], dim=1)
                min_distance = distances.min().item()
                
                if min_distance > max_min_distance:
                    max_min_distance = min_distance
                    best_idx = i
            
            selected_indices.append(best_idx)
        
        selected_examples = [examples[i] for i in selected_indices]
        
        return selected_examples

# Example usage
selector = ExampleSelection(model, tokenizer)
similar = selector.select_similar_examples(query, examples, k=3)
diverse = selector.select_diverse_examples(examples, k=3)
```

### 3.2 Prompt Ordering

```python
class PromptOrdering:
    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer
    
    def optimal_example_order(self, examples, query):
        """
        Find optimal ordering of examples
        
        Args:
            examples: List of examples
            query: Query example
        """
        # Try different orderings and evaluate
        best_order = examples
        best_score = -float('inf')
        
        # Sample random orderings
        import random
        for _ in range(100):
            order = random.sample(examples, len(examples))
            score = self._evaluate_order(order, query)
            
            if score > best_score:
                best_score = score
                best_order = order
        
        return best_order
    
    def _evaluate_order(self, examples, query):
        """Evaluate quality of example ordering"""
        # Combine examples in order
        prompt = "\n".join(examples) + "\n" + query
        
        # Get model prediction
        with torch.no_grad():
            tokens = self.tokenizer.encode(prompt, return_tensors='pt')
            output = self.model(tokens)
            logits = output.logits
        
        # Score based on confidence
        probs = torch.softmax(logits, dim=-1)
        score = probs.max().item()
        
        return score

# Example usage
ordering = PromptOrdering(model, tokenizer)
optimal_order = ordering.optimal_example_order(examples, query)
```

## Summary

Prompt optimization improves LLM performance through:

- **AutoPrompt**: Gradient-based prompt optimization
- **Ensemble Methods**: Combining multiple prompts
- **Example Selection**: Choosing relevant in-context examples
- **Prompt Ordering**: Optimal arrangement of examples

These techniques maximize the effectiveness of in-context learning.
