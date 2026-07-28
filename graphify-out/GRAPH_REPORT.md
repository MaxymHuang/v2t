# Graph Report - .  (2026-07-24)

## Corpus Check
- Corpus is ~9,801 words - fits in a single context window. You may not need a graph.

## Summary
- 113 nodes · 159 edges · 14 communities (11 shown, 3 thin omitted)
- Extraction: 89% EXTRACTED · 11% INFERRED · 0% AMBIGUOUS · INFERRED: 17 edges (avg confidence: 0.83)
- Token cost: 57,501 input · 0 output

## Community Hubs (Navigation)
- System Architecture & Design
- ESP32 Firmware Logic
- WebSocket Audio Streaming
- ESP32 Memory & Streaming Design
- Custom Whisper Model
- Audio Diagnostics & Logging
- LLM Inference Client
- Audio Preprocessing & Training Data
- Custom Whisper Inference Wrapper
- FastAPI Startup & Model Init
- Training Stats & Log Requests
- Model Init Script
- Server Start Script
- WebSocket Status Endpoint

## God Nodes (most connected - your core abstractions)
1. `AudioStreamManager` - 9 edges
2. `transcribe_with_custom_model()` - 7 edges
3. `websocket_audio_endpoint()` - 7 edges
4. `voice_to_text()` - 7 edges
5. `CustomWhisperModel` - 6 edges
6. `get_custom_model()` - 6 edges
7. `loop()` - 6 edges
8. `initialize_custom_model()` - 6 edges
9. `webSocketEvent()` - 5 edges
10. `OpenAI Whisper Transcription` - 5 edges

## Surprising Connections (you probably didn't know these)
- `convert_i2s_to_pcm Function` --implements--> `I2S Audio Processing Pipeline`  [INFERRED]
  blog.md → README.md
- `Development Server (server.py)` --references--> `FastAPI Dependency`  [INFERRED]
  README.md → requirements.txt
- `ESP32 WebSocket Firmware (esp32_websocket.cpp)` --conceptually_related_to--> `ESP32 Firmware (esp32.cpp)`  [INFERRED]
  WEBSOCKET_SETUP.md → README.md
- `WebSocket Streaming System` --references--> `websockets Dependency`  [INFERRED]
  WEBSOCKET_SETUP.md → requirements.txt
- `ESP32 State Machine` --implements--> `ESP32 WebSocket Firmware (esp32_websocket.cpp)`  [INFERRED]
  blog.md → WEBSOCKET_SETUP.md

## Import Cycles
- None detected.

## Hyperedges (group relationships)
- **ESP32-to-LLM Voice Pipeline** — readme_esp32_firmware, readme_server, readme_whisper, readme_llm_client, readme_inference_server [INFERRED 0.85]
- **Real-Time WebSocket Streaming Architecture** — websocket_setup_esp32_websocket, websocket_setup_500ms_chunks, websocket_setup_dual_core, blog_audio_stream_manager [INFERRED 0.75]
- **GPU llama.cpp Inference Deployment** — inference_docker_compose_llm, inference_docker_compose_model_init, inference_docker_compose_model_data, readme_qwen_model [EXTRACTED 1.00]

## Communities (14 total, 3 thin omitted)

### Community 0 - "System Architecture & Design"
Cohesion: 0.12
Nodes (21): convert_i2s_to_pcm Function, Flask to FastAPI Migration, llm Service (llama-server), model-data Volume, model-init Service, 16kHz Premium Sampling Rate, APLL Clock Source, 11-bit Shift I2S to PCM Conversion (+13 more)

### Community 1 - "ESP32 Firmware Logic"
Cohesion: 0.25
Nodes (14): handleButton(), handleWebSocketMessage(), loop(), sendPing(), setup(), setupI2S(), setupWebSocket(), startRecording() (+6 more)

### Community 2 - "WebSocket Audio Streaming"
Cohesion: 0.17
Nodes (8): AudioStreamManager, Send text to ESP32, chunking if it exceeds the WebSocket buffer limit., Send LLM reply to client (only result type shown on ESP32)., Handle incoming audio chunk from ESP32, WebSocket endpoint for real-time audio streaming, Send a status update to the client., websocket_audio_endpoint(), WebSocket

### Community 3 - "ESP32 Memory & Streaming Design"
Cohesion: 0.22
Nodes (11): Server AudioStreamManager, ESP32 256KB Memory Crisis, ESP32 State Machine, Design Decision: Streaming over Buffering, websockets Dependency, 500ms Audio Chunking, Dual-Core Audio Processing, ESP32 WebSocket Firmware (esp32_websocket.cpp) (+3 more)

### Community 4 - "Custom Whisper Model"
Cohesion: 0.32
Nodes (4): CustomWhisperModel, Load processor and model from a given source (local path or HF repo)., Load custom trained model, falling back to whisper-tiny if unavailable., Transcribe audio data to text

### Community 5 - "Audio Diagnostics & Logging"
Cohesion: 0.25
Nodes (6): audio_diagnostic(), get_log_file(), list_log_files(), Get diagnostic information about the latest audio processing, List all received I2S monitor log files, Download a specific log file

### Community 6 - "LLM Inference Client"
Cohesion: 0.33
Nodes (5): infer_assistant_response(), inference_configured(), Client for llama.cpp llama-server (OpenAI-compatible chat completions)., Send transcript to llama-server and return the assistant reply., Process accumulated audio buffer and transcribe

### Community 7 - "Audio Preprocessing & Training Data"
Cohesion: 0.29
Nodes (7): Request, is_valid_audio(), preprocess_audio(), Save audio file to training directory with metadata, Preprocess audio: preserve 16kHz PCM integrity from ESP32 I2S extraction, save_audio_for_training(), voice_to_text()

### Community 8 - "Custom Whisper Inference Wrapper"
Cohesion: 0.40
Nodes (5): get_custom_model(), Custom Whisper Model Inference for ESP32 Server Replace OpenAI Whisper with your, Get or create custom model instance, Transcribe audio file using custom model, transcribe_with_custom_model()

### Community 9 - "FastAPI Startup & Model Init"
Cohesion: 0.40
Nodes (5): FastAPI, initialize_custom_model(), lifespan(), Initialize the Whisper model., Load the Whisper model before accepting connections.

### Community 10 - "Training Stats & Log Requests"
Cohesion: 0.33
Nodes (4): get_training_stats(), Get statistics about saved training data, Request log file from ESP32 client, request_log_file()

## Knowledge Gaps
- **8 isolated node(s):** `init_model.sh script`, `start_server.sh script`, `Production Server (server_production.py)`, `Legacy HTTP POST Transport`, `convert_i2s_to_pcm Function` (+3 more)
  These have ≤1 connection - possible missing edges or undocumented components.
- **3 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `AudioStreamManager` connect `WebSocket Audio Streaming` to `Audio Diagnostics & Logging`, `LLM Inference Client`?**
  _High betweenness centrality (0.059) - this node is a cross-community bridge._
- **Why does `CustomWhisperModel` connect `Custom Whisper Model` to `Custom Whisper Inference Wrapper`?**
  _High betweenness centrality (0.046) - this node is a cross-community bridge._
- **Why does `ESP32 Firmware (esp32.cpp)` connect `System Architecture & Design` to `ESP32 Memory & Streaming Design`?**
  _High betweenness centrality (0.038) - this node is a cross-community bridge._
- **What connects `init_model.sh script`, `start_server.sh script`, `Production Server (server_production.py)` to the rest of the system?**
  _8 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `System Architecture & Design` be split into smaller, more focused modules?**
  _Cohesion score 0.12380952380952381 - nodes in this community are weakly interconnected._