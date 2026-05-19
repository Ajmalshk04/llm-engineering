# Advanced LLM Techniques & Future Directions

## Part 1: Retrieval-Augmented Generation (RAG)

### 1.1 RAG Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    User Query                                │
└────────────────────────┬────────────────────────────────────┘
                         │
                         ▼
        ┌────────────────────────────────┐
        │  Query Embedding               │
        │  (Convert to vector)           │
        └────────────────┬───────────────┘
                         │
        ┌────────────────▼───────────────┐
        │  Vector Database Search        │
        │  (Find similar documents)      │
        └────────────────┬───────────────┘
                         │
        ┌────────────────▼───────────────┐
        │  Retrieved Documents           │
        │  (Top-K most relevant)         │
        └────────────────┬───────────────┘
                         │
        ┌────────────────▼───────────────┐
        │  Augmented Prompt              │
        │  Query + Retrieved Context     │
        └────────────────┬───────────────┘
                         │
        ┌────────────────▼───────────────┐
        │  LLM Generation                │
        │  (Generate response)           │
        └────────────────┬───────────────┘
                         │
                         ▼
        ┌────────────────────────────────┐
        │  Final Response                │
        │  (Grounded in documents)       │
        └────────────────────────────────┘
```

### 1.2 RAG Implementation

```python
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from transformers import AutoTokenizer, AutoModel
import torch

class RAGSystem:
    def __init__(self, model_name='sentence-transformers/all-MiniLM-L6-v2'):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        self.documents = []
        self.embeddings = []
    
    def add_documents(self, documents):
        """Add documents to the knowledge base"""
        self.documents = documents
        self.embeddings = self.embed_documents(documents)
        print(f"✅ Added {len(documents)} documents to knowledge base")
    
    def embed_documents(self, documents):
        """Convert documents to embeddings"""
        embeddings = []
        for doc in documents:
            inputs = self.tokenizer(doc, return_tensors='pt', truncation=True)
            with torch.no_grad():
                outputs = self.model(**inputs)
            embedding = outputs.last_hidden_state.mean(dim=1).numpy()
            embeddings.append(embedding)
        return np.array(embeddings)
    
    def retrieve(self, query, top_k=3):
        """Retrieve top-k relevant documents"""
        query_embedding = self.embed_documents([query])[0]
        
        # Calculate similarity
        similarities = cosine_similarity([query_embedding], self.embeddings)[0]
        
        # Get top-k indices
        top_indices = np.argsort(similarities)[-top_k:][::-1]
        
        retrieved_docs = [
            {
                'document': self.documents[i],
                'similarity': similarities[i]
            }
            for i in top_indices
        ]
        
        return retrieved_docs
    
    def augment_prompt(self, query, top_k=3):
        """Create augmented prompt with retrieved documents"""
        retrieved = self.retrieve(query, top_k)
        
        context = "Retrieved documents:\n"
        for i, item in enumerate(retrieved, 1):
            context += f"\n{i}. {item['document']}\n"
        
        augmented_prompt = f"""Context:
{context}

Question: {query}

Answer based on the provided context:"""
        
        return augmented_prompt

# Usage
rag = RAGSystem()

# Add documents
documents = [
    "The Earth orbits the Sun at a distance of 150 million kilometers.",
    "Machine learning is a subset of artificial intelligence.",
    "Python is a popular programming language for data science.",
    "Transformers are neural network architectures used in NLP.",
    "Climate change is caused by greenhouse gas emissions."
]

rag.add_documents(documents)

# Retrieve and augment
query = "What is machine learning?"
augmented_prompt = rag.augment_prompt(query, top_k=2)
print(augmented_prompt)
```

### 1.3 Vector Database Integration

```python
# Using Pinecone for vector storage
import pinecone

class VectorDatabaseRAG:
    def __init__(self, api_key, index_name='llm-rag'):
        pinecone.init(api_key=api_key, environment='us-west1-gcp')
        self.index_name = index_name
        
        # Create index if not exists
        if index_name not in pinecone.list_indexes():
            pinecone.create_index(index_name, dimension=384)
        
        self.index = pinecone.Index(index_name)
    
    def add_documents(self, documents, embeddings):
        """Add documents and embeddings to vector database"""
        vectors = [
            (str(i), embedding.tolist(), {'text': doc})
            for i, (doc, embedding) in enumerate(zip(documents, embeddings))
        ]
        self.index.upsert(vectors=vectors)
        print(f"✅ Added {len(documents)} documents to vector database")
    
    def search(self, query_embedding, top_k=3):
        """Search for similar documents"""
        results = self.index.query(
            vector=query_embedding.tolist(),
            top_k=top_k,
            include_metadata=True
        )
        
        retrieved = [
            {
                'document': match['metadata']['text'],
                'similarity': match['score']
            }
            for match in results['matches']
        ]
        
        return retrieved

# Usage
vdb_rag = VectorDatabaseRAG(api_key='your-pinecone-key')
vdb_rag.add_documents(documents, embeddings)
retrieved = vdb_rag.search(query_embedding, top_k=3)
```

---

## Part 2: Chain-of-Thought (CoT) Prompting

### 2.1 CoT Implementation

```python
class ChainOfThoughtPrompt:
    @staticmethod
    def create_cot_prompt(question, examples=None):
        """Create a chain-of-thought prompt"""
        
        if examples is None:
            examples = [
                {
                    'question': 'If there are 3 apples and you add 2 more, how many do you have?',
                    'reasoning': 'I start with 3 apples. I add 2 more apples. 3 + 2 = 5 apples.',
                    'answer': '5 apples'
                },
                {
                    'question': 'A book costs $10 and a pen costs $2. If you buy 2 books and 3 pens, what is the total cost?',
                    'reasoning': 'Cost of 2 books = 2 × $10 = $20. Cost of 3 pens = 3 × $2 = $6. Total = $20 + $6 = $26.',
                    'answer': '$26'
                }
            ]
        
        prompt = "Let's think step by step.\n\n"
        
        # Add examples
        for example in examples:
            prompt += f"Question: {example['question']}\n"
            prompt += f"Reasoning: {example['reasoning']}\n"
            prompt += f"Answer: {example['answer']}\n\n"
        
        # Add the actual question
        prompt += f"Question: {question}\n"
        prompt += "Reasoning: Let me think through this step by step.\n"
        
        return prompt

# Usage
cot = ChainOfThoughtPrompt()
prompt = cot.create_cot_prompt(
    "A train travels 100 miles in 2 hours. What is its average speed?"
)
print(prompt)

# Expected output includes step-by-step reasoning
```

### 2.2 Self-Consistency with CoT

```python
class SelfConsistencyCoT:
    def __init__(self, llm_client, num_samples=5):
        self.llm_client = llm_client
        self.num_samples = num_samples
    
    async def generate_with_consistency(self, question):
        """Generate multiple reasoning paths and find consensus"""
        
        print(f"🧠 Generating {self.num_samples} reasoning paths...")
        
        responses = []
        for i in range(self.num_samples):
            prompt = ChainOfThoughtPrompt.create_cot_prompt(question)
            response = await self.llm_client.generate(prompt)
            responses.append(response)
            print(f"  Path {i+1}: {response[:100]}...")
        
        # Extract answers and find most common
        answers = self.extract_answers(responses)
        most_common_answer = max(set(answers), key=answers.count)
        
        print(f"\n✅ Consensus answer: {most_common_answer}")
        print(f"   Confidence: {answers.count(most_common_answer)}/{self.num_samples}")
        
        return most_common_answer
    
    def extract_answers(self, responses):
        """Extract final answers from responses"""
        answers = []
        for response in responses:
            # Simple extraction - in practice, use more sophisticated parsing
            lines = response.split('\n')
            for line in reversed(lines):
                if line.strip():
                    answers.append(line.strip())
                    break
        return answers

# Usage
sc_cot = SelfConsistencyCoT(llm_client, num_samples=5)
answer = await sc_cot.generate_with_consistency(
    "What is 15% of 200?"
)
```

---

## Part 3: In-Context Learning (Few-Shot)

### 3.1 Few-Shot Learning

```python
class FewShotLearner:
    @staticmethod
    def create_few_shot_prompt(task_description, examples, query):
        """Create a few-shot learning prompt"""
        
        prompt = f"Task: {task_description}\n\n"
        
        # Add examples
        for i, example in enumerate(examples, 1):
            prompt += f"Example {i}:\n"
            prompt += f"Input: {example['input']}\n"
            prompt += f"Output: {example['output']}\n\n"
        
        # Add the query
        prompt += f"Input: {query}\n"
        prompt += "Output:"
        
        return prompt

# Usage examples

# 1. Sentiment Analysis
sentiment_examples = [
    {'input': 'I love this movie!', 'output': 'Positive'},
    {'input': 'This is terrible.', 'output': 'Negative'},
    {'input': 'It was okay.', 'output': 'Neutral'}
]

prompt = FewShotLearner.create_few_shot_prompt(
    "Classify the sentiment of the text",
    sentiment_examples,
    "This product is amazing!"
)

# 2. Named Entity Recognition
ner_examples = [
    {'input': 'John works at Google', 'output': 'John (PERSON), Google (ORG)'},
    {'input': 'Paris is in France', 'output': 'Paris (LOC), France (LOC)'},
    {'input': 'Apple released iPhone', 'output': 'Apple (ORG), iPhone (PRODUCT)'}
]

prompt = FewShotLearner.create_few_shot_prompt(
    "Extract named entities",
    ner_examples,
    "Microsoft hired Sarah in Seattle"
)

# 3. Question Answering
qa_examples = [
    {'input': 'What is the capital of France?', 'output': 'Paris'},
    {'input': 'Who wrote Romeo and Juliet?', 'output': 'William Shakespeare'},
    {'input': 'What is 2+2?', 'output': '4'}
]

prompt = FewShotLearner.create_few_shot_prompt(
    "Answer the question",
    qa_examples,
    "What is the largest planet?"
)
```

### 3.2 Dynamic Few-Shot Selection

```python
class DynamicFewShotSelector:
    def __init__(self, examples_pool, embedding_model):
        self.examples_pool = examples_pool
        self.embedding_model = embedding_model
        self.embeddings = self.embed_examples()
    
    def embed_examples(self):
        """Embed all examples"""
        embeddings = []
        for example in self.examples_pool:
            embedding = self.embedding_model.embed(example['input'])
            embeddings.append(embedding)
        return embeddings
    
    def select_examples(self, query, num_examples=3):
        """Select most relevant examples for the query"""
        query_embedding = self.embedding_model.embed(query)
        
        # Calculate similarity
        similarities = [
            cosine_similarity([query_embedding], [emb])[0][0]
            for emb in self.embeddings
        ]
        
        # Get top-k examples
        top_indices = np.argsort(similarities)[-num_examples:][::-1]
        selected_examples = [self.examples_pool[i] for i in top_indices]
        
        return selected_examples

# Usage
selector = DynamicFewShotSelector(examples_pool, embedding_model)
relevant_examples = selector.select_examples(query, num_examples=3)
prompt = FewShotLearner.create_few_shot_prompt(
    task_description,
    relevant_examples,
    query
)
```

---

## Part 4: Prompt Engineering Best Practices

### 4.1 Prompt Templates

```python
class PromptTemplate:
    """Collection of effective prompt templates"""
    
    @staticmethod
    def role_based_prompt(role, task, context):
        """Give the model a specific role"""
        return f"""You are a {role}.

Context: {context}

Task: {task}

Please provide a detailed response."""
    
    @staticmethod
    def structured_output_prompt(task, format_spec):
        """Request structured output"""
        return f"""Task: {task}

Please provide your response in the following format:
{format_spec}"""
    
    @staticmethod
    def step_by_step_prompt(task):
        """Request step-by-step reasoning"""
        return f"""Task: {task}

Please solve this step by step:
1. First, identify the key information
2. Then, break down the problem
3. Next, work through each part
4. Finally, provide the complete answer"""
    
    @staticmethod
    def constraint_based_prompt(task, constraints):
        """Add constraints to the prompt"""
        constraints_str = '\n'.join([f"- {c}" for c in constraints])
        return f"""Task: {task}

Constraints:
{constraints_str}

Please complete the task while adhering to all constraints."""
    
    @staticmethod
    def comparison_prompt(items, criteria):
        """Request comparison between items"""
        items_str = '\n'.join([f"- {item}" for item in items])
        criteria_str = '\n'.join([f"- {c}" for c in criteria])
        return f"""Compare the following items:
{items_str}

Using these criteria:
{criteria_str}

Provide a detailed comparison."""

# Usage examples
print(PromptTemplate.role_based_prompt(
    role="Expert Data Scientist",
    task="Explain machine learning",
    context="For beginners"
))

print(PromptTemplate.structured_output_prompt(
    task="Analyze this text",
    format_spec="Sentiment: [positive/negative/neutral]\nConfidence: [0-100]\nReasoning: [explanation]"
))

print(PromptTemplate.step_by_step_prompt(
    task="Solve: 2x + 5 = 15"
))
```

### 4.2 Prompt Optimization

```python
class PromptOptimizer:
    def __init__(self, llm_client):
        self.llm_client = llm_client
    
    async def optimize_prompt(self, initial_prompt, test_cases, metric='accuracy'):
        """Iteratively optimize a prompt"""
        
        best_prompt = initial_prompt
        best_score = 0
        
        variations = self.generate_variations(initial_prompt)
        
        for i, variation in enumerate(variations):
            print(f"Testing variation {i+1}/{len(variations)}...")
            
            score = await self.evaluate_prompt(variation, test_cases, metric)
            print(f"  Score: {score:.2f}")
            
            if score > best_score:
                best_score = score
                best_prompt = variation
        
        print(f"\n✅ Best prompt found with score: {best_score:.2f}")
        return best_prompt
    
    def generate_variations(self, prompt):
        """Generate prompt variations"""
        variations = [
            prompt,  # Original
            f"You are an expert. {prompt}",  # Add expertise
            f"{prompt}\n\nThink carefully.",  # Add thinking instruction
            f"{prompt}\n\nProvide detailed reasoning.",  # Add reasoning
            f"Let's think step by step.\n\n{prompt}",  # Add CoT
        ]
        return variations
    
    async def evaluate_prompt(self, prompt, test_cases, metric):
        """Evaluate prompt on test cases"""
        scores = []
        
        for test_case in test_cases:
            response = await self.llm_client.generate(prompt + "\n" + test_case['input'])
            score = self.calculate_score(response, test_case['expected'], metric)
            scores.append(score)
        
        return sum(scores) / len(scores)
    
    def calculate_score(self, response, expected, metric):
        """Calculate score based on metric"""
        if metric == 'accuracy':
            return 1.0 if response.strip() == expected.strip() else 0.0
        elif metric == 'similarity':
            # Use cosine similarity
            return cosine_similarity([response], [expected])[0][0]
        else:
            return 0.0
```

---

## Part 5: Emerging Techniques

### 5.1 Mixture of Experts (MoE)

```python
class MixtureOfExperts:
    """Simplified MoE implementation"""
    
    def __init__(self, num_experts=8, expert_dim=512):
        self.num_experts = num_experts
        self.expert_dim = expert_dim
        self.experts = [self.create_expert() for _ in range(num_experts)]
        self.router = self.create_router()
    
    def create_expert(self):
        """Create an expert network"""
        return {
            'dense1': np.random.randn(self.expert_dim, self.expert_dim),
            'dense2': np.random.randn(self.expert_dim, self.expert_dim)
        }
    
    def create_router(self):
        """Create router network"""
        return np.random.randn(self.expert_dim, self.num_experts)
    
    def forward(self, x):
        """Forward pass through MoE"""
        # Route input to experts
        router_logits = x @ self.router
        router_weights = softmax(router_logits)
        
        # Select top-2 experts
        top_k = 2
        top_indices = np.argsort(router_weights)[-top_k:]
        top_weights = router_weights[top_indices]
        
        # Combine expert outputs
        output = np.zeros_like(x)
        for idx, weight in zip(top_indices, top_weights):
            expert = self.experts[idx]
            expert_output = x @ expert['dense1'] @ expert['dense2']
            output += weight * expert_output
        
        return output

# Benefits of MoE:
# - 1.6T parameters but only 320B active
# - 5x faster than dense models
# - Better scaling properties
```

### 5.2 Adapter Modules

```python
class AdapterModule:
    """Efficient fine-tuning with adapters"""
    
    def __init__(self, input_dim, adapter_dim=64):
        self.input_dim = input_dim
        self.adapter_dim = adapter_dim
        
        # Down-projection
        self.down = np.random.randn(input_dim, adapter_dim) * 0.01
        # Up-projection
        self.up = np.random.randn(adapter_dim, input_dim) * 0.01
    
    def forward(self, x):
        """Forward pass through adapter"""
        # Down-project
        hidden = x @ self.down
        # Apply activation
        hidden = np.maximum(hidden, 0)  # ReLU
        # Up-project
        output = hidden @ self.up
        # Residual connection
        return x + output

# Benefits of Adapters:
# - Only 0.5-2% additional parameters
# - Fast fine-tuning
# - Easy to switch between tasks
# - Parameter efficiency: 100-1000x

# Example: Fine-tune for multiple tasks
class MultiTaskAdapters:
    def __init__(self, base_model, num_tasks=5):
        self.base_model = base_model
        self.adapters = {
            f'task_{i}': AdapterModule(768, 64)
            for i in range(num_tasks)
        }
    
    def forward(self, x, task_id):
        """Forward pass with task-specific adapter"""
        base_output = self.base_model(x)
        adapter = self.adapters[f'task_{task_id}']
        return adapter.forward(base_output)
```

---

## Part 6: Future Directions

### 6.1 Multimodal LLMs

```python
class MultimodalLLM:
    """Unified multimodal understanding"""
    
    def __init__(self):
        self.text_encoder = TextEncoder()
        self.image_encoder = ImageEncoder()
        self.audio_encoder = AudioEncoder()
        self.fusion_layer = FusionLayer()
        self.decoder = TextDecoder()
    
    def forward(self, text=None, image=None, audio=None):
        """Process multimodal inputs"""
        embeddings = []
        
        if text is not None:
            text_emb = self.text_encoder(text)
            embeddings.append(text_emb)
        
        if image is not None:
            image_emb = self.image_encoder(image)
            embeddings.append(image_emb)
        
        if audio is not None:
            audio_emb = self.audio_encoder(audio)
            embeddings.append(audio_emb)
        
        # Fuse embeddings
        fused = self.fusion_layer(embeddings)
        
        # Generate output
        output = self.decoder(fused)
        
        return output

# Example: Image captioning
# model = MultimodalLLM()
# caption = model.forward(image=image_tensor)
```

### 6.2 Continual Learning

```python
class ContinualLearner:
    """Learn new tasks without forgetting old ones"""
    
    def __init__(self, base_model):
        self.base_model = base_model
        self.task_adapters = {}
        self.task_history = []
    
    def learn_new_task(self, task_id, train_data):
        """Learn a new task"""
        # Create task-specific adapter
        adapter = AdapterModule(768, 64)
        
        # Train adapter
        for epoch in range(10):
            for batch in train_data:
                output = self.base_model(batch)
                output = adapter.forward(output)
                # Compute loss and update
        
        self.task_adapters[task_id] = adapter
        self.task_history.append(task_id)
        
        print(f"✅ Learned task {task_id}")
    
    def forward(self, x, task_id):
        """Forward pass for specific task"""
        output = self.base_model(x)
        
        if task_id in self.task_adapters:
            adapter = self.task_adapters[task_id]
            output = adapter.forward(output)
        
        return output
    
    def replay_old_tasks(self, replay_data):
        """Replay old tasks to prevent forgetting"""
        for task_id, data in replay_data.items():
            if task_id in self.task_adapters:
                # Train on old task data
                adapter = self.task_adapters[task_id]
                for batch in data:
                    output = self.base_model(batch)
                    output = adapter.forward(output)
                    # Compute loss and update
```

---

## Summary: Advanced Techniques Comparison

```
Technique          | Use Case              | Complexity | Improvement
-------------------|----------------------|------------|-------------
RAG                | Knowledge-intensive  | Medium     | +30-50%
CoT                | Reasoning tasks      | Low        | +20-40%
Few-shot           | New tasks            | Low        | +10-30%
MoE                | Scaling              | High       | +5x speed
Adapters           | Multi-task           | Medium     | +100x params
Multimodal         | Cross-modal          | High       | New capability
Continual Learning | Lifelong learning    | High       | No forgetting

Best Practices:
1. Start with simple techniques (CoT, few-shot)
2. Add RAG for factual accuracy
3. Use adapters for multi-task learning
4. Combine techniques for best results
5. Monitor performance on all tasks
```

---

End of Advanced LLM Techniques Guide
