# LLM Evaluation Frameworks and Benchmarks

## Part 1: Custom Metrics

### 1.1 Text Quality Metrics

```python
import torch
import torch.nn as nn
from collections import Counter
import math

class TextQualityMetrics:
    def __init__(self):
        pass
    
    def bleu_score(self, reference, hypothesis, n_gram=4):
        """
        Calculate BLEU score
        
        Args:
            reference: Reference text
            hypothesis: Generated text
            n_gram: N-gram size
        """
        ref_tokens = reference.split()
        hyp_tokens = hypothesis.split()
        
        # Calculate n-gram precision
        precisions = []
        
        for n in range(1, n_gram + 1):
            ref_ngrams = self._get_ngrams(ref_tokens, n)
            hyp_ngrams = self._get_ngrams(hyp_tokens, n)
            
            # Count matches
            matches = 0
            for ngram in hyp_ngrams:
                if ngram in ref_ngrams:
                    matches += min(hyp_ngrams[ngram], ref_ngrams[ngram])
            
            precision = matches / max(len(hyp_ngrams), 1)
            precisions.append(precision)
        
        # Geometric mean of precisions
        bleu = math.exp(sum(math.log(p) for p in precisions if p > 0) / len(precisions))
        
        # Brevity penalty
        if len(hyp_tokens) < len(ref_tokens):
            brevity_penalty = math.exp(1 - len(ref_tokens) / len(hyp_tokens))
        else:
            brevity_penalty = 1.0
        
        return bleu * brevity_penalty
    
    def rouge_score(self, reference, hypothesis, rouge_type='L'):
        """
        Calculate ROUGE score
        
        Args:
            reference: Reference text
            hypothesis: Generated text
            rouge_type: Type of ROUGE ('L', '1', '2')
        """
        ref_tokens = reference.split()
        hyp_tokens = hypothesis.split()
        
        if rouge_type == 'L':
            # ROUGE-L: Longest common subsequence
            lcs_length = self._lcs_length(ref_tokens, hyp_tokens)
            
            recall = lcs_length / len(ref_tokens) if ref_tokens else 0
            precision = lcs_length / len(hyp_tokens) if hyp_tokens else 0
            
            if recall + precision == 0:
                f_score = 0
            else:
                f_score = 2 * (recall * precision) / (recall + precision)
            
            return f_score
        
        elif rouge_type == '1':
            # ROUGE-1: Unigram overlap
            ref_set = set(ref_tokens)
            hyp_set = set(hyp_tokens)
            
            overlap = len(ref_set & hyp_set)
            recall = overlap / len(ref_set) if ref_set else 0
            precision = overlap / len(hyp_set) if hyp_set else 0
            
            if recall + precision == 0:
                return 0
            
            return 2 * (recall * precision) / (recall + precision)
    
    def meteor_score(self, reference, hypothesis):
        """
        Calculate METEOR score
        
        Args:
            reference: Reference text
            hypothesis: Generated text
        """
        ref_tokens = reference.split()
        hyp_tokens = hypothesis.split()
        
        # Exact matches
        matches = sum(1 for token in hyp_tokens if token in ref_tokens)
        
        # Precision and recall
        precision = matches / len(hyp_tokens) if hyp_tokens else 0
        recall = matches / len(ref_tokens) if ref_tokens else 0
        
        if precision + recall == 0:
            return 0
        
        # Harmonic mean
        f_score = (precision * recall) / (0.9 * precision + 0.1 * recall)
        
        # Penalty for word order
        penalty = 0.5 * (1 - matches / max(len(ref_tokens), len(hyp_tokens)))
        
        return f_score * (1 - penalty)
    
    def _get_ngrams(self, tokens, n):
        """Get n-grams from tokens"""
        ngrams = Counter()
        for i in range(len(tokens) - n + 1):
            ngram = tuple(tokens[i:i+n])
            ngrams[ngram] += 1
        return ngrams
    
    def _lcs_length(self, seq1, seq2):
        """Calculate longest common subsequence length"""
        m, n = len(seq1), len(seq2)
        dp = [[0] * (n + 1) for _ in range(m + 1)]
        
        for i in range(1, m + 1):
            for j in range(1, n + 1):
                if seq1[i-1] == seq2[j-1]:
                    dp[i][j] = dp[i-1][j-1] + 1
                else:
                    dp[i][j] = max(dp[i-1][j], dp[i][j-1])
        
        return dp[m][n]

# Example usage
metrics = TextQualityMetrics()
bleu = metrics.bleu_score("The cat sat on the mat", "A cat is sitting on the mat")
rouge = metrics.rouge_score("The cat sat on the mat", "A cat is sitting on the mat")
meteor = metrics.meteor_score("The cat sat on the mat", "A cat is sitting on the mat")
print(f"BLEU: {bleu:.4f}, ROUGE: {rouge:.4f}, METEOR: {meteor:.4f}")
```

### 1.2 Semantic Similarity Metrics

```python
class SemanticSimilarityMetrics:
    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer
    
    def cosine_similarity(self, text1, text2):
        """
        Calculate cosine similarity between texts
        
        Args:
            text1: First text
            text2: Second text
        """
        # Encode texts
        tokens1 = self.tokenizer.encode(text1, return_tensors='pt')
        tokens2 = self.tokenizer.encode(text2, return_tensors='pt')
        
        with torch.no_grad():
            emb1 = self.model.get_input_embeddings()(tokens1).mean(dim=1)
            emb2 = self.model.get_input_embeddings()(tokens2).mean(dim=1)
        
        # Compute cosine similarity
        similarity = torch.nn.functional.cosine_similarity(emb1, emb2)
        
        return similarity.item()
    
    def bertscore(self, reference, hypothesis):
        """
        Calculate BERTScore
        
        Args:
            reference: Reference text
            hypothesis: Generated text
        """
        # Encode texts
        ref_tokens = self.tokenizer.encode(reference, return_tensors='pt')
        hyp_tokens = self.tokenizer.encode(hypothesis, return_tensors='pt')
        
        with torch.no_grad():
            ref_emb = self.model.get_input_embeddings()(ref_tokens)
            hyp_emb = self.model.get_input_embeddings()(hyp_tokens)
        
        # Compute similarity matrix
        similarity_matrix = torch.matmul(hyp_emb, ref_emb.transpose(-2, -1))
        
        # Precision: max similarity for each hypothesis token
        precision = similarity_matrix.max(dim=-1)[0].mean()
        
        # Recall: max similarity for each reference token
        recall = similarity_matrix.max(dim=-2)[0].mean()
        
        # F1 score
        f1 = 2 * (precision * recall) / (precision + recall + 1e-8)
        
        return f1.item()

# Example usage
sem_metrics = SemanticSimilarityMetrics(model, tokenizer)
similarity = sem_metrics.cosine_similarity("The cat sat on the mat", "A cat is sitting on the mat")
bertscore = sem_metrics.bertscore("The cat sat on the mat", "A cat is sitting on the mat")
print(f"Cosine similarity: {similarity:.4f}, BERTScore: {bertscore:.4f}")
```

## Part 2: Benchmark Suites

### 2.1 GLUE Benchmark

```python
class GLUEBenchmark:
    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer
        
        self.tasks = {
            'CoLA': 'Grammatical acceptability',
            'SST-2': 'Sentiment analysis',
            'MRPC': 'Paraphrase detection',
            'QQP': 'Question similarity',
            'MNLI': 'Natural language inference',
            'QNLI': 'Question answering',
            'RTE': 'Textual entailment',
            'WNLI': 'Winograd schema'
        }
    
    def evaluate_task(self, task_name, test_data):
        """
        Evaluate on specific GLUE task
        
        Args:
            task_name: Name of GLUE task
            test_data: Test data for task
        """
        if task_name not in self.tasks:
            raise ValueError(f"Unknown task: {task_name}")
        
        correct = 0
        total = 0
        
        for example in test_data:
            # Get model prediction
            prediction = self._predict(example)
            
            # Check if correct
            if prediction == example['label']:
                correct += 1
            
            total += 1
        
        accuracy = correct / total
        
        return accuracy
    
    def evaluate_all_tasks(self, test_data_dict):
        """
        Evaluate on all GLUE tasks
        
        Args:
            test_data_dict: Dictionary of test data for each task
        """
        results = {}
        
        for task_name in self.tasks:
            if task_name in test_data_dict:
                accuracy = self.evaluate_task(task_name, test_data_dict[task_name])
                results[task_name] = accuracy
        
        # Calculate average
        results['average'] = sum(results.values()) / len(results)
        
        return results
    
    def _predict(self, example):
        """Get model prediction for example"""
        # Implementation here
        pass

# Example usage
glue = GLUEBenchmark(model, tokenizer)
results = glue.evaluate_all_tasks(test_data_dict)
print(f"GLUE average: {results['average']:.4f}")
```

### 2.2 SuperGLUE Benchmark

```python
class SuperGLUEBenchmark:
    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer
        
        self.tasks = {
            'BoolQ': 'Boolean question answering',
            'CB': 'Commitment bank',
            'COPA': 'Choice of plausible alternatives',
            'MultiRC': 'Multiple-choice reading comprehension',
            'ReCoRD': 'Reading comprehension with commonsense',
            'RTE': 'Recognizing textual entailment',
            'WSC': 'Winograd schema challenge'
        }
    
    def evaluate_task(self, task_name, test_data):
        """
        Evaluate on specific SuperGLUE task
        
        Args:
            task_name: Name of SuperGLUE task
            test_data: Test data for task
        """
        if task_name not in self.tasks:
            raise ValueError(f"Unknown task: {task_name}")
        
        correct = 0
        total = 0
        
        for example in test_data:
            prediction = self._predict(example)
            
            if prediction == example['label']:
                correct += 1
            
            total += 1
        
        accuracy = correct / total
        
        return accuracy
    
    def _predict(self, example):
        """Get model prediction for example"""
        # Implementation here
        pass

# Example usage
superglue = SuperGLUEBenchmark(model, tokenizer)
results = superglue.evaluate_task('BoolQ', test_data)
```

## Part 3: Human Evaluation

### 3.1 Human Evaluation Framework

```python
class HumanEvaluationFramework:
    def __init__(self):
        self.evaluations = []
    
    def create_evaluation_task(self, model_outputs, reference_outputs=None):
        """
        Create human evaluation task
        
        Args:
            model_outputs: List of model outputs
            reference_outputs: Optional reference outputs
        """
        task = {
            'model_outputs': model_outputs,
            'reference_outputs': reference_outputs,
            'ratings': [],
            'comments': []
        }
        
        return task
    
    def collect_ratings(self, task, num_annotators=3):
        """
        Collect ratings from multiple annotators
        
        Args:
            task: Evaluation task
            num_annotators: Number of annotators
        """
        ratings = []
        
        for output in task['model_outputs']:
            output_ratings = []
            
            for _ in range(num_annotators):
                # Get rating from annotator (1-5 scale)
                rating = self._get_annotator_rating(output)
                output_ratings.append(rating)
            
            # Calculate average rating
            avg_rating = sum(output_ratings) / len(output_ratings)
            ratings.append(avg_rating)
        
        task['ratings'] = ratings
        
        return ratings
    
    def calculate_inter_annotator_agreement(self, task):
        """
        Calculate inter-annotator agreement (Fleiss' kappa)
        
        Args:
            task: Evaluation task with ratings
        """
        # Implementation of Fleiss' kappa
        # Simplified version
        
        ratings = task['ratings']
        
        # Calculate pairwise agreements
        agreements = 0
        total_pairs = 0
        
        for i in range(len(ratings)):
            for j in range(i + 1, len(ratings)):
                if abs(ratings[i] - ratings[j]) <= 1:
                    agreements += 1
                total_pairs += 1
        
        kappa = agreements / total_pairs if total_pairs > 0 else 0
        
        return kappa
    
    def _get_annotator_rating(self, output):
        """Get rating from annotator"""
        # In practice, this would be interactive
        # For now, return placeholder
        return 4

# Example usage
human_eval = HumanEvaluationFramework()
task = human_eval.create_evaluation_task(model_outputs)
ratings = human_eval.collect_ratings(task, num_annotators=3)
kappa = human_eval.calculate_inter_annotator_agreement(task)
print(f"Average rating: {sum(ratings)/len(ratings):.2f}")
print(f"Inter-annotator agreement: {kappa:.4f}")
```

### 3.2 Evaluation Rubric

```python
class EvaluationRubric:
    def __init__(self):
        self.criteria = {
            'relevance': {
                'description': 'How relevant is the output to the query?',
                'scale': 5,
                'weights': 0.3
            },
            'accuracy': {
                'description': 'How accurate is the information?',
                'scale': 5,
                'weights': 0.3
            },
            'fluency': {
                'description': 'How fluent and natural is the language?',
                'scale': 5,
                'weights': 0.2
            },
            'completeness': {
                'description': 'How complete is the response?',
                'scale': 5,
                'weights': 0.2
            }
        }
    
    def evaluate(self, output, ratings):
        """
        Evaluate output using rubric
        
        Args:
            output: Model output
            ratings: Dictionary of ratings for each criterion
        """
        total_score = 0
        
        for criterion, rating in ratings.items():
            if criterion in self.criteria:
                weight = self.criteria[criterion]['weights']
                scale = self.criteria[criterion]['scale']
                
                # Normalize rating to 0-1
                normalized_rating = rating / scale
                
                # Add weighted score
                total_score += normalized_rating * weight
        
        return total_score

# Example usage
rubric = EvaluationRubric()
ratings = {
    'relevance': 5,
    'accuracy': 4,
    'fluency': 5,
    'completeness': 4
}
score = rubric.evaluate(output, ratings)
print(f"Overall score: {score:.2f}")
```

## Part 4: Leaderboards and Tracking

### 4.1 Leaderboard Management

```python
class Leaderboard:
    def __init__(self):
        self.entries = []
    
    def add_entry(self, model_name, task_name, score, date=None):
        """
        Add entry to leaderboard
        
        Args:
            model_name: Name of model
            task_name: Name of task
            score: Score achieved
            date: Date of evaluation
        """
        from datetime import datetime
        
        if date is None:
            date = datetime.now()
        
        entry = {
            'model_name': model_name,
            'task_name': task_name,
            'score': score,
            'date': date
        }
        
        self.entries.append(entry)
    
    def get_top_models(self, task_name, top_k=10):
        """
        Get top models for a task
        
        Args:
            task_name: Name of task
            top_k: Number of top models to return
        """
        task_entries = [e for e in self.entries if e['task_name'] == task_name]
        
        # Sort by score
        task_entries.sort(key=lambda x: x['score'], reverse=True)
        
        return task_entries[:top_k]
    
    def get_model_history(self, model_name):
        """
        Get evaluation history for a model
        
        Args:
            model_name: Name of model
        """
        model_entries = [e for e in self.entries if e['model_name'] == model_name]
        
        # Sort by date
        model_entries.sort(key=lambda x: x['date'])
        
        return model_entries

# Example usage
leaderboard = Leaderboard()
leaderboard.add_entry('GPT-3', 'GLUE', 0.92)
leaderboard.add_entry('BERT', 'GLUE', 0.88)
leaderboard.add_entry('RoBERTa', 'GLUE', 0.90)

top_models = leaderboard.get_top_models('GLUE', top_k=3)
for model in top_models:
    print(f"{model['model_name']}: {model['score']:.4f}")
```

## Summary

Comprehensive LLM evaluation requires:

- **Custom Metrics**: BLEU, ROUGE, METEOR, BERTScore
- **Benchmark Suites**: GLUE, SuperGLUE, and specialized benchmarks
- **Human Evaluation**: Structured evaluation with multiple annotators
- **Leaderboards**: Tracking and comparing model performance
- **Proper Methodology**: Rigorous evaluation protocols

These frameworks ensure fair and comprehensive assessment of LLM capabilities.
