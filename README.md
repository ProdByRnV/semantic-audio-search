# Multimodal Semantic Audio Search Engine

## Overview
A high-performance Machine Learning pipeline bridging Audio Processing (ASR) and Information Retrieval. 

This engine solves the problem of unstructured audio data. Whether parsing through long podcast episodes, interviews, or raw vocal takes, manually scrubbing a timeline to find a specific concept is highly inefficient. This tool ingests raw audio, transcribes it with highly accurate timestamps, and projects the spoken text into a semantic vector space. Utilizing Meta's FAISS, it allows users to instantly query hours of audio using natural language, returning the exact timestamps where specific themes or lyrics (e.g., "consistency and showing up no matter what") are discussed.

## 🚀 Key Features
* **Whisper ASR Integration:** Utilizes OpenAI's `whisper-tiny` for robust speech-to-text transcription and automatic audio chunking.
* **Semantic Vectorization:** Employs `sentence-transformers` to map spoken concepts into dense mathematical vectors.
* **FAISS Vector Database:** Implements Meta's high-speed FAISS index for ultra-low latency semantic retrieval based on Euclidean distance clustering.
* **Multimodal RAG Architecture:** Demonstrates a complete end-to-end Retrieval-Augmented Generation workflow applied to non-textual source data.

## 🛠️ Technology Stack
* **Language:** Python
* **Audio Processing:** `librosa`, Hugging Face `transformers`
* **Machine Learning:** PyTorch, OpenAI Whisper
* **Vector Database:** `faiss-cpu`
* **Data Structuring:** Pandas

## 💻 Usage 
To test the pipeline locally or in Google Colab, use the included `test.mp3` file.

```python
# 1. Initialize the architecture
engine = SemanticAudioSearchEngine()

# 2. Ingest the raw audio track
engine.ingest_audio('test.mp3', track_name="Test_Track")

# 3. Query the Vector Database for a concept
results_df = engine.semantic_search("yeet", top_k=2)

print(results_df)
# Output returns the Track Name, exact mm:ss Timestamp, transcribed text, and L2 Distance.
