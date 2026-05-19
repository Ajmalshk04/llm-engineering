# Multimodal Large Language Models

## Part 1: Vision-Language Models

### 1.1 Vision Transformer (ViT) Integration

```python
import torch
import torch.nn as nn
from transformers import AutoModel, AutoProcessor

class VisionTransformer(nn.Module):
    """
    Vision Transformer for image encoding
    Converts images to visual tokens
    """
    
    def __init__(self, model_name='google/vit-base-patch16-224'):
        super().__init__()
        self.model = AutoModel.from_pretrained(model_name)
        self.processor = AutoProcessor.from_pretrained(model_name)
    
    def forward(self, images):
        """
        Args:
            images: List of PIL images or image tensors
        
        Returns:
            visual_embeddings: (batch, num_patches, hidden_dim)
        """
        # Process images
        inputs = self.processor(images=images, return_tensors="pt")
        
        # Extract visual features
        outputs = self.model(**inputs, output_hidden_states=True)
        
        # Get last hidden state (visual tokens)
        visual_embeddings = outputs.last_hidden_state
        
        return visual_embeddings

class CLIPVisionEncoder(nn.Module):
    """
    CLIP-based vision encoder
    Aligns images with text embeddings
    """
    
    def __init__(self, model_name='openai/clip-vit-base-patch32'):
        super().__init__()
        from transformers import CLIPModel, CLIPProcessor
        
        self.model = CLIPModel.from_pretrained(model_name)
        self.processor = CLIPProcessor.from_pretrained(model_name)
    
    def encode_images(self, images):
        """Encode images to CLIP embeddings"""
        inputs = self.processor(images=images, return_tensors="pt")
        image_features = self.model.get_image_features(**inputs)
        return image_features
    
    def encode_text(self, texts):
        """Encode text to CLIP embeddings"""
        inputs = self.processor(text=texts, return_tensors="pt", padding=True)
        text_features = self.model.get_text_features(**inputs)
        return text_features
```

### 1.2 Image-Text Fusion

```python
class ImageTextFusion(nn.Module):
    """
    Fuse image and text embeddings
    """
    
    def __init__(self, image_dim=768, text_dim=768, fusion_dim=768):
        super().__init__()
        
        # Projection layers
        self.image_proj = nn.Linear(image_dim, fusion_dim)
        self.text_proj = nn.Linear(text_dim, fusion_dim)
        
        # Fusion layers
        self.fusion_attention = nn.MultiheadAttention(
            embed_dim=fusion_dim,
            num_heads=8,
            batch_first=True
        )
        
        self.fusion_mlp = nn.Sequential(
            nn.Linear(fusion_dim, fusion_dim * 4),
            nn.GELU(),
            nn.Linear(fusion_dim * 4, fusion_dim)
        )
    
    def forward(self, image_embeddings, text_embeddings):
        """
        Args:
            image_embeddings: (batch, num_patches, image_dim)
            text_embeddings: (batch, seq_len, text_dim)
        
        Returns:
            fused_embeddings: (batch, num_patches + seq_len, fusion_dim)
        """
        # Project to fusion dimension
        image_proj = self.image_proj(image_embeddings)
        text_proj = self.text_proj(text_embeddings)
        
        # Concatenate
        combined = torch.cat([image_proj, text_proj], dim=1)
        
        # Cross-attention fusion
        fused, _ = self.fusion_attention(combined, combined, combined)
        
        # MLP
        fused = fused + self.fusion_mlp(fused)
        
        return fused
```

### 1.3 Complete Vision-Language Model

```python
class VisionLanguageModel(nn.Module):
    """
    Complete vision-language model
    Processes images and text jointly
    """
    
    def __init__(self, text_model_name='gpt2', image_model_name='google/vit-base-patch16-224'):
        super().__init__()
        
        # Vision encoder
        self.vision_encoder = VisionTransformer(image_model_name)
        
        # Text encoder/decoder
        from transformers import AutoModel, AutoTokenizer
        self.text_model = AutoModel.from_pretrained(text_model_name)
        self.tokenizer = AutoTokenizer.from_pretrained(text_model_name)
        
        # Fusion layer
        self.fusion = ImageTextFusion(
            image_dim=768,
            text_dim=768,
            fusion_dim=768
        )
        
        # Output head
        self.output_head = nn.Linear(768, self.tokenizer.vocab_size)
    
    def forward(self, images, text_input_ids, text_attention_mask=None):
        """
        Args:
            images: List of PIL images
            text_input_ids: (batch, seq_len)
            text_attention_mask: (batch, seq_len)
        
        Returns:
            logits: (batch, seq_len, vocab_size)
        """
        # Encode images
        image_embeddings = self.vision_encoder(images)
        
        # Encode text
        text_outputs = self.text_model(
            input_ids=text_input_ids,
            attention_mask=text_attention_mask,
            output_hidden_states=True
        )
        text_embeddings = text_outputs.last_hidden_state
        
        # Fuse
        fused = self.fusion(image_embeddings, text_embeddings)
        
        # Generate output
        logits = self.output_head(fused)
        
        return logits

# Usage example
def example_vision_language():
    from PIL import Image
    
    model = VisionLanguageModel()
    
    # Load image
    image = Image.open('example.jpg')
    
    # Prepare text
    text = "Describe this image"
    input_ids = model.tokenizer.encode(text, return_tensors='pt')
    
    # Forward pass
    logits = model(
        images=[image],
        text_input_ids=input_ids
    )
    
    # Generate caption
    generated_ids = torch.argmax(logits, dim=-1)
    caption = model.tokenizer.decode(generated_ids[0])
    
    return caption
```

---

## Part 2: Audio-Language Models

### 2.1 Audio Encoder

```python
class AudioEncoder(nn.Module):
    """
    Audio encoder using Wav2Vec or Whisper
    Converts audio to embeddings
    """
    
    def __init__(self, model_name='facebook/wav2vec2-base'):
        super().__init__()
        from transformers import AutoModel, AutoProcessor
        
        self.model = AutoModel.from_pretrained(model_name)
        self.processor = AutoProcessor.from_pretrained(model_name)
    
    def forward(self, audio_waveforms, sampling_rate=16000):
        """
        Args:
            audio_waveforms: Audio tensor or list of audio arrays
            sampling_rate: Sampling rate of audio
        
        Returns:
            audio_embeddings: (batch, time_steps, hidden_dim)
        """
        # Process audio
        inputs = self.processor(
            audio_waveforms,
            sampling_rate=sampling_rate,
            return_tensors="pt"
        )
        
        # Extract features
        outputs = self.model(**inputs, output_hidden_states=True)
        audio_embeddings = outputs.last_hidden_state
        
        return audio_embeddings

class WhisperAudioEncoder(nn.Module):
    """
    Whisper-based audio encoder
    Transcribes and encodes audio
    """
    
    def __init__(self, model_name='openai/whisper-base'):
        super().__init__()
        from transformers import AutoModel, AutoProcessor
        
        self.model = AutoModel.from_pretrained(model_name)
        self.processor = AutoProcessor.from_pretrained(model_name)
    
    def forward(self, audio_waveforms, sampling_rate=16000):
        """Encode audio with Whisper"""
        inputs = self.processor(
            audio_waveforms,
            sampling_rate=sampling_rate,
            return_tensors="pt"
        )
        
        outputs = self.model.encoder(**inputs)
        audio_embeddings = outputs.last_hidden_state
        
        return audio_embeddings
```

### 2.2 Audio-Text Fusion

```python
class AudioTextFusion(nn.Module):
    """
    Fuse audio and text embeddings
    """
    
    def __init__(self, audio_dim=768, text_dim=768, fusion_dim=768):
        super().__init__()
        
        # Projection layers
        self.audio_proj = nn.Linear(audio_dim, fusion_dim)
        self.text_proj = nn.Linear(text_dim, fusion_dim)
        
        # Cross-modal attention
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=fusion_dim,
            num_heads=8,
            batch_first=True
        )
        
        # Fusion MLP
        self.fusion_mlp = nn.Sequential(
            nn.Linear(fusion_dim * 2, fusion_dim * 4),
            nn.GELU(),
            nn.Linear(fusion_dim * 4, fusion_dim)
        )
    
    def forward(self, audio_embeddings, text_embeddings):
        """
        Args:
            audio_embeddings: (batch, audio_len, audio_dim)
            text_embeddings: (batch, text_len, text_dim)
        
        Returns:
            fused_embeddings: (batch, audio_len + text_len, fusion_dim)
        """
        # Project
        audio_proj = self.audio_proj(audio_embeddings)
        text_proj = self.text_proj(text_embeddings)
        
        # Cross-attention: audio attends to text
        audio_attended, _ = self.cross_attention(
            audio_proj, text_proj, text_proj
        )
        
        # Cross-attention: text attends to audio
        text_attended, _ = self.cross_attention(
            text_proj, audio_proj, audio_proj
        )
        
        # Concatenate and fuse
        combined = torch.cat([audio_attended, text_attended], dim=1)
        fused = self.fusion_mlp(combined)
        
        return fused
```

---

## Part 3: Complete Multimodal Model

### 3.1 Unified Multimodal Architecture

```python
class UnifiedMultimodalLLM(nn.Module):
    """
    Unified multimodal LLM
    Processes text, images, and audio
    """
    
    def __init__(
        self,
        text_model_name='gpt2',
        image_model_name='google/vit-base-patch16-224',
        audio_model_name='facebook/wav2vec2-base'
    ):
        super().__init__()
        
        # Encoders
        self.text_encoder = TextEncoder(text_model_name)
        self.image_encoder = VisionTransformer(image_model_name)
        self.audio_encoder = AudioEncoder(audio_model_name)
        
        # Projection layers
        self.text_proj = nn.Linear(768, 512)
        self.image_proj = nn.Linear(768, 512)
        self.audio_proj = nn.Linear(768, 512)
        
        # Multimodal fusion
        self.fusion_layer = nn.MultiheadAttention(
            embed_dim=512,
            num_heads=8,
            batch_first=True
        )
        
        # Decoder
        self.decoder = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(
                d_model=512,
                nhead=8,
                dim_feedforward=2048,
                batch_first=True
            ),
            num_layers=6
        )
        
        # Output head
        self.output_head = nn.Linear(512, 50257)  # GPT-2 vocab size
    
    def forward(self, text=None, images=None, audio=None):
        """
        Args:
            text: Text input (batch, seq_len)
            images: List of PIL images
            audio: Audio waveforms (batch, audio_len)
        
        Returns:
            logits: (batch, seq_len, vocab_size)
        """
        embeddings = []
        
        # Encode text
        if text is not None:
            text_emb = self.text_encoder(text)
            text_emb = self.text_proj(text_emb)
            embeddings.append(text_emb)
        
        # Encode images
        if images is not None:
            image_emb = self.image_encoder(images)
            image_emb = self.image_proj(image_emb)
            embeddings.append(image_emb)
        
        # Encode audio
        if audio is not None:
            audio_emb = self.audio_encoder(audio)
            audio_emb = self.audio_proj(audio_emb)
            embeddings.append(audio_emb)
        
        # Fuse embeddings
        if len(embeddings) > 1:
            combined = torch.cat(embeddings, dim=1)
            fused, _ = self.fusion_layer(combined, combined, combined)
        else:
            fused = embeddings[0]
        
        # Decode
        output = self.decoder(fused)
        
        # Generate logits
        logits = self.output_head(output)
        
        return logits

class TextEncoder(nn.Module):
    """Simple text encoder"""
    def __init__(self, model_name='gpt2'):
        super().__init__()
        from transformers import AutoModel
        self.model = AutoModel.from_pretrained(model_name)
    
    def forward(self, input_ids):
        outputs = self.model(input_ids, output_hidden_states=True)
        return outputs.last_hidden_state
```

### 3.2 Training Multimodal Models

```python
class MultimodalTrainer:
    """
    Trainer for multimodal models
    """
    
    def __init__(self, model, device='cuda'):
        self.model = model.to(device)
        self.device = device
        self.optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
        self.criterion = nn.CrossEntropyLoss()
    
    def train_step(self, batch):
        """
        Args:
            batch: {
                'text': text_input_ids,
                'images': list of PIL images,
                'audio': audio_waveforms,
                'labels': target_ids
            }
        """
        self.optimizer.zero_grad()
        
        # Forward pass
        logits = self.model(
            text=batch['text'].to(self.device),
            images=batch['images'],
            audio=batch['audio'].to(self.device) if batch['audio'] is not None else None
        )
        
        # Compute loss
        loss = self.criterion(
            logits.view(-1, logits.size(-1)),
            batch['labels'].view(-1).to(self.device)
        )
        
        # Backward pass
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.optimizer.step()
        
        return loss.item()
    
    def train_epoch(self, dataloader, num_epochs=1):
        """Train for multiple epochs"""
        for epoch in range(num_epochs):
            total_loss = 0
            
            for batch_idx, batch in enumerate(dataloader):
                loss = self.train_step(batch)
                total_loss += loss
                
                if (batch_idx + 1) % 100 == 0:
                    avg_loss = total_loss / (batch_idx + 1)
                    print(f"Epoch {epoch + 1}, Batch {batch_idx + 1}: Loss = {avg_loss:.4f}")
            
            print(f"Epoch {epoch + 1} completed. Average loss: {total_loss / len(dataloader):.4f}")
```

---

## Part 4: Real-World Examples

### 4.1 Image Captioning

```python
class ImageCaptioner:
    """
    Generate captions for images
    """
    
    def __init__(self, model_name='microsoft/git-base'):
        super().__init__()
        from transformers import AutoProcessor, AutoModelForCausalLM
        
        self.processor = AutoProcessor.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name)
    
    def generate_caption(self, image, max_length=50):
        """
        Generate caption for image
        
        Args:
            image: PIL Image
            max_length: Maximum caption length
        
        Returns:
            caption: Generated caption string
        """
        # Process image
        inputs = self.processor(images=image, return_tensors="pt")
        
        # Generate
        generated_ids = self.model.generate(
            **inputs,
            max_length=max_length,
            num_beams=4,
            early_stopping=True
        )
        
        # Decode
        caption = self.processor.decode(generated_ids[0], skip_special_tokens=True)
        
        return caption

# Usage
captioner = ImageCaptioner()
image = Image.open('example.jpg')
caption = captioner.generate_caption(image)
print(f"Caption: {caption}")
```

### 4.2 Visual Question Answering (VQA)

```python
class VisualQuestionAnswerer:
    """
    Answer questions about images
    """
    
    def __init__(self, model_name='dandelin/vilt-b32-finetuned-vqa'):
        super().__init__()
        from transformers import AutoProcessor, AutoModelForQuestionAnswering
        
        self.processor = AutoProcessor.from_pretrained(model_name)
        self.model = AutoModelForQuestionAnswering.from_pretrained(model_name)
    
    def answer_question(self, image, question):
        """
        Answer question about image
        
        Args:
            image: PIL Image
            question: Question string
        
        Returns:
            answer: Answer string
        """
        # Process
        inputs = self.processor(
            images=image,
            text=question,
            return_tensors="pt"
        )
        
        # Forward pass
        outputs = self.model(**inputs)
        
        # Get answer
        answer_idx = outputs.logits.argmax(-1).item()
        answer = self.model.config.id2label[answer_idx]
        
        return answer

# Usage
vqa = VisualQuestionAnswerer()
image = Image.open('example.jpg')
question = "What color is the car?"
answer = vqa.answer_question(image, question)
print(f"Q: {question}")
print(f"A: {answer}")
```

### 4.3 Speech-to-Text with Understanding

```python
class SpeechUnderstanding:
    """
    Understand speech and answer questions
    """
    
    def __init__(self):
        from transformers import AutoProcessor, AutoModelForSpeechSeq2Seq
        
        self.processor = AutoProcessor.from_pretrained("openai/whisper-base")
        self.model = AutoModelForSpeechSeq2Seq.from_pretrained("openai/whisper-base")
    
    def transcribe_and_understand(self, audio_path):
        """
        Transcribe audio and extract understanding
        
        Args:
            audio_path: Path to audio file
        
        Returns:
            transcription: Transcribed text
            understanding: Extracted information
        """
        import librosa
        
        # Load audio
        audio, sr = librosa.load(audio_path, sr=16000)
        
        # Process
        inputs = self.processor(audio, sampling_rate=sr, return_tensors="pt")
        
        # Generate
        generated_ids = self.model.generate(**inputs)
        
        # Decode
        transcription = self.processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
        
        # Extract understanding
        understanding = self.extract_understanding(transcription)
        
        return transcription, understanding
    
    def extract_understanding(self, text):
        """Extract key information from transcription"""
        # Simple extraction - in practice, use NER or other techniques
        return {
            'text': text,
            'length': len(text.split()),
            'language': 'English'  # Detected language
        }
```

---

## Summary: Multimodal LLMs

| Modality | Encoder | Fusion | Use Case |
|----------|---------|--------|----------|
| Text | BERT/GPT | Concatenation | Language understanding |
| Image | ViT/CLIP | Cross-attention | Image understanding |
| Audio | Wav2Vec/Whisper | Cross-attention | Speech understanding |
| Video | ViT + Temporal | Temporal fusion | Video understanding |

**Key Advantages:**
- ✅ Unified representation space
- ✅ Cross-modal understanding
- ✅ Better generalization
- ✅ Richer context

**Challenges:**
- ⚠️ Alignment between modalities
- ⚠️ Computational complexity
- ⚠️ Data scarcity
- ⚠️ Training complexity

---

End of Multimodal LLMs
