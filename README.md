# Speech to Text Summarization System

End-to-end speech processing system using OpenAI Whisper for transcription and HuggingFace Transformers for summarization. Exposed via FastAPI REST endpoints for seamless integration.

## Features

- **Audio Transcription**: Convert audio files to text using Whisper
- **Text Summarization**: Generate summaries using BART-large-CNN
- **Full Pipeline**: One-click audio-to-summary processing
- **Optimized Performance**: Chunking and recursive summarization for long audio (10+ hours)
- **REST API**: Easy integration with external tools

## Quick Start

### Prerequisites

- Python 3.10+
- FFmpeg (for audio processing)

### Installation

```bash
# Navigate to project directory
cd speech-summarizer

# Create virtual environment
python -m venv venv

# Activate virtual environment
# Windows:
venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Running the Server

```bash
python run.py
```

The server will start at `http://localhost:8000`

- API docs: http://localhost:8000/docs
- Health check: http://localhost:8000/api/v1/health

## API Endpoints

### Health Check
```bash
curl http://localhost:8000/api/v1/health
```

### Transcribe Audio
```bash
curl -X POST "http://localhost:8000/api/v1/transcribe" \
  -F "audio_file=@meeting.mp3"
```

### Summarize Text
```bash
curl -X POST "http://localhost:8000/api/v1/summarize" \
  -H "Content-Type: application/json" \
  -d '{"text": "Your long text here...", "length": "medium"}'
```

### Full Pipeline (Audio to Summary)
```bash
curl -X POST "http://localhost:8000/api/v1/process" \
  -F "audio_file=@lecture.wav" \
  -F "summary_length=medium"
```

## Configuration

Environment variables (prefix with `STT_`):

| Variable | Default | Description |
|----------|---------|-------------|
| `STT_WHISPER_MODEL` | `base` | Whisper model size |
| `STT_SUMMARIZATION_MODEL` | `facebook/bart-large-cnn` | Summarization model |
| `STT_HOST` | `0.0.0.0` | Server host |
| `STT_PORT` | `8000` | Server port |
| `STT_DEBUG` | `false` | Debug mode |

## Project Structure

```
speech-summarizer/
├── app/
│   ├── main.py              # FastAPI application
│   ├── api/
│   │   ├── routes.py        # API endpoints
│   │   └── schemas.py       # Request/response models
│   ├── core/
│   │   ├── config.py        # Configuration
│   │   └── exceptions.py    # Custom exceptions
│   ├── services/
│   │   ├── transcription.py # Whisper transcription
│   │   ├── summarization.py # BART summarization
│   │   └── pipeline.py      # End-to-end pipeline
│   └── utils/
│       ├── audio.py         # Audio processing
│       └── text.py          # Text utilities
├── tests/
├── requirements.txt
└── run.py
```

## Performance Optimizations

- **Lazy Model Loading**: Models load on first request
- **Singleton Pattern**: Single model instance across requests
- **Audio Chunking**: 30-second segments for long audio
- **Recursive Summarization**: Multi-level for very long content

## Testing

```bash
pytest tests/ -v
```

## Supported Audio Formats

mp3, wav, m4a, flac, ogg, wma, aac

## License

MIT
