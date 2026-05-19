# LLM API Integration & Testing Guide

## Part 1: NVIDIA API Integration

### 1.1 DeepSeek Flash Model Integration

```javascript
// deepseek-integration.js
import OpenAI from 'openai';
import dotenv from 'dotenv';

dotenv.config();

const openai = new OpenAI({
  apiKey: process.env.API_KEY,
  baseURL: 'https://integrate.api.nvidia.com/v1',
});

async function generateWithDeepSeek(prompt, options = {}) {
  const {
    maxTokens = 256,
    temperature = 0.3,
    topP = 0.9,
    topK = 20,
    stream = false
  } = options;

  try {
    console.log('📤 Sending request to DeepSeek Flash...');
    console.log(`Prompt: ${prompt}`);
    console.log(`Temperature: ${temperature}, Top-P: ${topP}`);
    
    const completion = await openai.chat.completions.create({
      model: 'deepseek-ai/deepseek-v4-flash',
      messages: [
        {
          role: 'user',
          content: prompt
        }
      ],
      max_tokens: maxTokens,
      temperature: temperature,
      top_p: topP,
      top_k: topK,
      stream: stream
    });

    if (stream) {
      console.log('\n📥 Streaming response:\n');
      for await (const chunk of completion) {
        const content = chunk.choices[0]?.delta?.content || '';
        process.stdout.write(content);
      }
      console.log('\n\n✅ Stream complete');
    } else {
      const response = completion.choices[0].message.content;
      console.log('\n📥 Response:\n');
      console.log(response);
      console.log('\n✅ Request complete');
      return response;
    }
  } catch (error) {
    console.error('❌ Error:', error.message);
    if (error.response) {
      console.error('Status:', error.response.status);
      console.error('Data:', error.response.data);
    }
    throw error;
  }
}

// Test cases
async function runTests() {
  console.log('🧪 Running LLM API Tests\n');
  console.log('='.repeat(60));

  // Test 1: Simple question
  console.log('\n📝 Test 1: Simple Question');
  console.log('-'.repeat(60));
  await generateWithDeepSeek('What is the capital of France?', {
    temperature: 0.3,
    maxTokens: 100
  });

  // Test 2: Creative writing
  console.log('\n\n📝 Test 2: Creative Writing');
  console.log('-'.repeat(60));
  await generateWithDeepSeek('Write a short poem about artificial intelligence', {
    temperature: 0.8,
    maxTokens: 150
  });

  // Test 3: Code generation
  console.log('\n\n📝 Test 3: Code Generation');
  console.log('-'.repeat(60));
  await generateWithDeepSeek('Write a Python function to calculate factorial', {
    temperature: 0.2,
    maxTokens: 200
  });

  // Test 4: Reasoning
  console.log('\n\n📝 Test 4: Complex Reasoning');
  console.log('-'.repeat(60));
  await generateWithDeepSeek('Explain how transformers work in machine learning', {
    temperature: 0.5,
    maxTokens: 300
  });

  console.log('\n' + '='.repeat(60));
  console.log('✅ All tests completed');
}

// Run tests
runTests().catch(console.error);
```

### 1.2 Qwen Model Integration

```javascript
// qwen-integration.js
import axios from 'axios';
import dotenv from 'dotenv';

dotenv.config();

class QwenClient {
  constructor(apiKey) {
    this.apiKey = apiKey;
    this.baseURL = 'https://integrate.api.nvidia.com/v1/chat/completions';
  }

  async generate(prompt, options = {}) {
    const {
      model = 'qwen/qwen3.5-397b-a17b',
      maxTokens = 16384,
      temperature = 0.6,
      topP = 0.95,
      stream = false
    } = options;

    const payload = {
      model: model,
      messages: [
        {
          role: 'user',
          content: prompt
        }
      ],
      max_tokens: maxTokens,
      temperature: temperature,
      top_p: topP,
      stream: stream
    };

    const headers = {
      'Authorization': `Bearer ${this.apiKey}`,
      'Accept': stream ? 'text/event-stream' : 'application/json'
    };

    try {
      console.log(`🚀 Calling Qwen model: ${model}`);
      
      const response = await axios.post(this.baseURL, payload, {
        headers: headers,
        responseType: stream ? 'stream' : 'json',
        timeout: 180000
      });

      if (stream) {
        return this.handleStream(response.data);
      } else {
        return response.data.choices[0].message.content;
      }
    } catch (error) {
      console.error('❌ Error calling Qwen API:', error.message);
      throw error;
    }
  }

  handleStream(stream) {
    return new Promise((resolve, reject) => {
      let fullResponse = '';

      stream.on('data', (chunk) => {
        const text = chunk.toString();
        if (text.trim()) {
          console.log(text);
          fullResponse += text;
        }
      });

      stream.on('end', () => {
        resolve(fullResponse);
      });

      stream.on('error', (error) => {
        reject(error);
      });
    });
  }
}

// Usage
const qwenClient = new QwenClient(process.env.API_KEY);

async function testQwen() {
  try {
    const response = await qwenClient.generate(
      'Explain quantum computing in simple terms',
      {
        model: 'qwen/qwen3.5-397b-a17b',
        temperature: 0.7,
        maxTokens: 500
      }
    );
    console.log('Response:', response);
  } catch (error) {
    console.error('Test failed:', error);
  }
}

testQwen();
```

### 1.3 Kimi Model Integration (with Thinking)

```javascript
// kimi-integration.js
import OpenAI from 'openai';
import dotenv from 'dotenv';

dotenv.config();

const openai = new OpenAI({
  apiKey: process.env.API_KEY,
  baseURL: 'https://integrate.api.nvidia.com/v1',
});

async function generateWithKimi(prompt, options = {}) {
  const {
    maxTokens = 16384,
    temperature = 1.0,
    topP = 1.0,
    enableThinking = true
  } = options;

  try {
    console.log('🧠 Calling Kimi model with thinking enabled...');
    
    const completion = await openai.chat.completions.create({
      model: 'moonshotai/kimi-k2.6',
      messages: [
        {
          role: 'user',
          content: prompt
        }
      ],
      max_tokens: maxTokens,
      temperature: temperature,
      top_p: topP,
      chat_template_kwargs: {
        thinking: enableThinking
      }
    });

    const response = completion.choices[0].message.content;
    
    // Parse thinking and response
    if (response.includes('<think>')) {
      const thinkMatch = response.match(/<think>(.*?)<\/think>/s);
      const thinking = thinkMatch ? thinkMatch[1] : '';
      const finalResponse = response.replace(/<think>.*?<\/think>/s, '').trim();
      
      console.log('\n💭 Thinking Process:');
      console.log(thinking);
      console.log('\n📝 Final Response:');
      console.log(finalResponse);
      
      return { thinking, response: finalResponse };
    } else {
      console.log('\n📝 Response:');
      console.log(response);
      return { thinking: '', response };
    }
  } catch (error) {
    console.error('❌ Error:', error.message);
    throw error;
  }
}

// Test with complex reasoning
async function testKimiReasoning() {
  const complexPrompt = `
    A train leaves Station A at 8:00 AM traveling at 60 mph.
    Another train leaves Station B at 9:00 AM traveling at 80 mph.
    The stations are 200 miles apart.
    When will the trains meet?
  `;

  await generateWithKimi(complexPrompt, {
    enableThinking: true,
    maxTokens: 2000
  });
}

testKimiReasoning().catch(console.error);
```

---

## Part 2: Parameter Explanation & Tuning

### 2.1 Temperature Parameter

```javascript
// temperature-demo.js
async function demonstrateTemperature() {
  const prompt = 'Complete this sentence: The future of AI is...';
  
  const temperatures = [0.1, 0.3, 0.7, 1.0, 1.5];
  
  console.log('🌡️ Temperature Impact on Generation\n');
  console.log('='.repeat(60));
  
  for (const temp of temperatures) {
    console.log(`\n📊 Temperature: ${temp}`);
    console.log('-'.repeat(60));
    
    const response = await generateWithDeepSeek(prompt, {
      temperature: temp,
      maxTokens: 50
    });
    
    console.log(`Response: ${response}\n`);
  }
}

/*
Temperature Explanation:
- 0.0: Deterministic, always picks highest probability token
  → Best for: Factual questions, code generation
  → Output: Repetitive, predictable

- 0.3-0.5: Low randomness, mostly deterministic
  → Best for: Q&A, summarization
  → Output: Consistent, focused

- 0.7-0.9: Balanced randomness
  → Best for: General conversation, creative writing
  → Output: Varied, natural

- 1.0: Maximum randomness (default)
  → Best for: Brainstorming, creative tasks
  → Output: Diverse, sometimes incoherent

- 1.5+: Very high randomness
  → Best for: Extreme creativity
  → Output: Often nonsensical
*/
```

### 2.2 Top-P (Nucleus Sampling)

```javascript
// top-p-demo.js
async function demonstrateTopP() {
  const prompt = 'What is machine learning?';
  
  const topPValues = [0.5, 0.7, 0.9, 0.95, 1.0];
  
  console.log('🎯 Top-P Impact on Generation\n');
  console.log('='.repeat(60));
  
  for (const topP of topPValues) {
    console.log(`\n📊 Top-P: ${topP}`);
    console.log('-'.repeat(60));
    
    const response = await generateWithDeepSeek(prompt, {
      topP: topP,
      temperature: 0.7,
      maxTokens: 100
    });
    
    console.log(`Response: ${response}\n`);
  }
}

/*
Top-P Explanation:
- 0.5: Only consider top 50% of probability mass
  → Highly focused, deterministic
  → Best for: Factual tasks

- 0.7: Consider top 70% of probability mass
  → Balanced, focused
  → Best for: General tasks

- 0.9: Consider top 90% of probability mass
  → More diverse, natural
  → Best for: Creative tasks

- 0.95: Consider top 95% of probability mass
  → Very diverse
  → Best for: Brainstorming

- 1.0: Consider all tokens (no filtering)
  → Maximum diversity
  → Can be incoherent
*/
```

### 2.3 Top-K Parameter

```javascript
// top-k-demo.js
async function demonstrateTopK() {
  const prompt = 'Describe a sunset';
  
  const topKValues = [1, 5, 10, 20, 50];
  
  console.log('🔝 Top-K Impact on Generation\n');
  console.log('='.repeat(60));
  
  for (const topK of topKValues) {
    console.log(`\n📊 Top-K: ${topK}`);
    console.log('-'.repeat(60));
    
    const response = await generateWithDeepSeek(prompt, {
      topK: topK,
      temperature: 0.7,
      maxTokens: 100
    });
    
    console.log(`Response: ${response}\n`);
  }
}

/*
Top-K Explanation:
- 1: Only consider the single most likely token
  → Deterministic, repetitive
  → Best for: Factual Q&A

- 5: Consider top 5 most likely tokens
  → Focused, consistent
  → Best for: Structured tasks

- 10: Consider top 10 most likely tokens
  → Balanced
  → Best for: General tasks

- 20: Consider top 20 most likely tokens
  → More diverse
  → Best for: Creative tasks

- 50+: Consider many tokens
  → Very diverse, can be incoherent
  → Best for: Brainstorming
*/
```

### 2.4 Max Tokens Parameter

```javascript
// max-tokens-demo.js
async function demonstrateMaxTokens() {
  const prompt = 'Explain the theory of relativity';
  
  const maxTokensValues = [50, 100, 256, 512, 1024];
  
  console.log('📏 Max Tokens Impact on Generation\n');
  console.log('='.repeat(60));
  
  for (const maxTokens of maxTokensValues) {
    console.log(`\n📊 Max Tokens: ${maxTokens}`);
    console.log('-'.repeat(60));
    
    const startTime = Date.now();
    const response = await generateWithDeepSeek(prompt, {
      maxTokens: maxTokens,
      temperature: 0.7
    });
    const latency = Date.now() - startTime;
    
    console.log(`Response length: ${response.length} characters`);
    console.log(`Latency: ${latency}ms\n`);
  }
}

/*
Max Tokens Explanation:
- 50: Very short responses
  → Use for: Quick summaries
  → Latency: ~100ms

- 100: Short responses
  → Use for: Brief answers
  → Latency: ~150ms

- 256: Medium responses
  → Use for: Detailed answers
  → Latency: ~300ms

- 512: Long responses
  → Use for: Comprehensive explanations
  → Latency: ~600ms

- 1024+: Very long responses
  → Use for: Full articles, code
  → Latency: 1000ms+

Relationship:
- More tokens = Longer response = Higher latency
- Linear relationship: 2x tokens ≈ 2x latency
*/
```

---

## Part 3: Batch Processing & Optimization

### 3.1 Batch Request Handler

```javascript
// batch-processor.js
class BatchProcessor {
  constructor(apiClient, batchSize = 10, delayMs = 100) {
    this.apiClient = apiClient;
    this.batchSize = batchSize;
    this.delayMs = delayMs;
    this.queue = [];
    this.results = [];
  }

  async addRequest(prompt, options = {}) {
    return new Promise((resolve, reject) => {
      this.queue.push({ prompt, options, resolve, reject });
      
      if (this.queue.length >= this.batchSize) {
        this.processBatch();
      }
    });
  }

  async processBatch() {
    if (this.queue.length === 0) return;

    const batch = this.queue.splice(0, this.batchSize);
    console.log(`\n📦 Processing batch of ${batch.length} requests...`);

    const promises = batch.map(async (item) => {
      try {
        const result = await this.apiClient.generate(item.prompt, item.options);
        item.resolve(result);
        return result;
      } catch (error) {
        item.reject(error);
        throw error;
      }
    });

    try {
      const results = await Promise.all(promises);
      console.log(`✅ Batch completed: ${results.length} requests processed`);
      
      // Add delay between batches
      await new Promise(resolve => setTimeout(resolve, this.delayMs));
      
      // Process remaining queue
      if (this.queue.length > 0) {
        this.processBatch();
      }
    } catch (error) {
      console.error('❌ Batch processing error:', error);
    }
  }

  async flushQueue() {
    while (this.queue.length > 0) {
      await this.processBatch();
    }
  }
}

// Usage
const processor = new BatchProcessor(qwenClient, 5, 500);

async function processManyRequests() {
  const prompts = [
    'What is AI?',
    'Explain machine learning',
    'What is deep learning?',
    'How do transformers work?',
    'What is NLP?',
    'Explain embeddings',
    'What is attention?',
    'How does BERT work?',
    'What is GPT?',
    'Explain fine-tuning'
  ];

  console.log('🚀 Starting batch processing...');
  
  const promises = prompts.map(prompt => 
    processor.addRequest(prompt, { maxTokens: 100 })
  );

  await processor.flushQueue();
  
  const results = await Promise.all(promises);
  console.log('\n✅ All requests completed');
  
  results.forEach((result, index) => {
    console.log(`\n${index + 1}. ${prompts[index]}`);
    console.log(`   Response: ${result.substring(0, 100)}...`);
  });
}

processManyRequests().catch(console.error);
```

### 3.2 Rate Limiting

```javascript
// rate-limiter.js
class RateLimiter {
  constructor(requestsPerSecond = 10) {
    this.requestsPerSecond = requestsPerSecond;
    this.tokens = requestsPerSecond;
    this.lastRefillTime = Date.now();
  }

  async waitForToken() {
    const now = Date.now();
    const timePassed = (now - this.lastRefillTime) / 1000;
    
    // Refill tokens
    this.tokens = Math.min(
      this.requestsPerSecond,
      this.tokens + timePassed * this.requestsPerSecond
    );
    this.lastRefillTime = now;

    if (this.tokens < 1) {
      // Wait for token to be available
      const waitTime = (1 - this.tokens) / this.requestsPerSecond * 1000;
      console.log(`⏳ Rate limit: waiting ${waitTime.toFixed(0)}ms...`);
      await new Promise(resolve => setTimeout(resolve, waitTime));
      return this.waitForToken();
    }

    this.tokens -= 1;
  }
}

// Usage
const limiter = new RateLimiter(5); // 5 requests per second

async function rateLimitedRequests() {
  for (let i = 0; i < 20; i++) {
    await limiter.waitForToken();
    console.log(`Request ${i + 1} at ${new Date().toISOString()}`);
    // Make API call
  }
}
```

---

## Part 4: Error Handling & Retry Logic

### 4.1 Robust Error Handling

```javascript
// error-handler.js
class APIError extends Error {
  constructor(message, statusCode, retryable = false) {
    super(message);
    this.statusCode = statusCode;
    this.retryable = retryable;
  }
}

class RetryHandler {
  constructor(maxRetries = 3, baseDelayMs = 1000) {
    this.maxRetries = maxRetries;
    this.baseDelayMs = baseDelayMs;
  }

  async executeWithRetry(fn, context = '') {
    let lastError;

    for (let attempt = 0; attempt <= this.maxRetries; attempt++) {
      try {
        console.log(`🔄 Attempt ${attempt + 1}/${this.maxRetries + 1}: ${context}`);
        return await fn();
      } catch (error) {
        lastError = error;

        // Check if error is retryable
        if (!this.isRetryable(error)) {
          console.error(`❌ Non-retryable error: ${error.message}`);
          throw error;
        }

        if (attempt < this.maxRetries) {
          const delayMs = this.baseDelayMs * Math.pow(2, attempt);
          console.log(`⏳ Retrying in ${delayMs}ms...`);
          await new Promise(resolve => setTimeout(resolve, delayMs));
        }
      }
    }

    console.error(`❌ Failed after ${this.maxRetries + 1} attempts`);
    throw lastError;
  }

  isRetryable(error) {
    // Retryable errors
    const retryableStatuses = [408, 429, 500, 502, 503, 504];
    
    if (error.statusCode && retryableStatuses.includes(error.statusCode)) {
      return true;
    }

    // Network errors
    if (error.code === 'ECONNREFUSED' || error.code === 'ETIMEDOUT') {
      return true;
    }

    return false;
  }
}

// Usage
const retryHandler = new RetryHandler(3, 1000);

async function robustAPICall() {
  try {
    const result = await retryHandler.executeWithRetry(
      () => generateWithDeepSeek('What is AI?'),
      'DeepSeek API call'
    );
    console.log('✅ Success:', result);
  } catch (error) {
    console.error('❌ Final error:', error.message);
  }
}

robustAPICall();
```

---

## Summary: API Integration Best Practices

```
✅ DO:
- Use environment variables for API keys
- Implement rate limiting
- Add retry logic with exponential backoff
- Monitor API usage and costs
- Use batch processing for multiple requests
- Implement proper error handling
- Log all API calls for debugging
- Cache responses when possible
- Use appropriate temperature/top-p values
- Set reasonable max_tokens limits

❌ DON'T:
- Hardcode API keys
- Make unlimited concurrent requests
- Ignore rate limits
- Use temperature=0 for creative tasks
- Set max_tokens too high (increases latency)
- Retry non-retryable errors
- Log sensitive information
- Make synchronous API calls in loops
- Use default parameters without tuning
- Ignore error responses
```

---

End of LLM API Integration Guide
