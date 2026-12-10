# DocVoice

Self-hosted document voice assistant. No paid inference API. This MVP uses Qwen3 4B, EmbeddingGemma, Faster Whisper base and Kokoro English speech. PDF, DOCX, TXT and Markdown are supported. SQLite stores document chunks and vectors locally.

## Run locally

Install Docker with Compose, then:

```sh
git clone https://github.com/rouabouhouch/docvoice.git
cd docvoice
docker compose up -d --build
docker compose exec ollama ollama pull qwen3:4b
docker compose exec ollama ollama pull embeddinggemma
```

Open http://localhost:8000. Upload documents, then press Start speaking and Finish speaking. The first voice request downloads speech models. Allow several GB of storage and preferably 16 GB RAM. CPU inference can be slow.

## Hosting

GitHub stores the source. GitHub Pages cannot execute the Python backend or Ollama. This app serves its own frontend from FastAPI. For remote access, deploy Compose on your own machine and use a private HTTPS reverse proxy with authentication. Do not expose the unauthenticated API publicly. The default binding is loopback only.

## Limitations

Push-to-talk rather than full-duplex streaming. English synthesized voice. Scanned PDFs require OCR. Conversation history is session-only. Retrieval citations are model-generated and should be checked against the displayed excerpts. Single-user trusted local deployment, not a multi-tenant service.
