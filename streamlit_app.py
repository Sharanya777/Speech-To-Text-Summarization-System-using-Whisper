"""Streamlit UI for Speech to Text Summarization System."""

from pathlib import Path
import streamlit as st
import tempfile
import time
import os
import sys

# Add project to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Add FFmpeg to PATH (Windows)
ffmpeg_paths = [
    os.path.expanduser("~/AppData/Local/Microsoft/WinGet/Links"),
    os.path.expanduser(
        "~/AppData/Local/Microsoft/WinGet/Packages/Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe/ffmpeg-8.1-full_build/bin"),
    "C:/ffmpeg/bin",
    "C:/Program Files/ffmpeg/bin",
]
for ffmpeg_path in ffmpeg_paths:
    if os.path.exists(ffmpeg_path):
        os.environ["PATH"] = ffmpeg_path + \
            os.pathsep + os.environ.get("PATH", "")


# Page configuration
st.set_page_config(
    page_title="Speech to Text Summarizer",
    page_icon="🎙️",
    layout="wide",
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1E88E5;
        text-align: center;
        margin-bottom: 2rem;
    }
    .success-box {
        padding: 1rem;
        border-radius: 0.5rem;
        background-color: #E8F5E9;
        border: 1px solid #4CAF50;
    }
    .info-box {
        padding: 1rem;
        border-radius: 0.5rem;
        background-color: #E3F2FD;
        border: 1px solid #2196F3;
    }
    .metric-card {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 0.5rem;
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)

# Header
st.markdown('<h1 class="main-header">🎙️ Speech to Text Summarizer</h1>',
            unsafe_allow_html=True)

# Initialize session state
if "transcript" not in st.session_state:
    st.session_state.transcript = ""
if "summary" not in st.session_state:
    st.session_state.summary = ""
if "models_loaded" not in st.session_state:
    st.session_state.models_loaded = False


@st.cache_resource
def load_whisper_model():
    """Load Whisper model (cached)."""
    import whisper
    with st.spinner("Loading Whisper model... (first time only)"):
        model = whisper.load_model("base")
    return model


@st.cache_resource
def load_summarization_model():
    """Load summarization model (cached)."""
    from transformers import BartForConditionalGeneration, BartTokenizer
    with st.spinner("Loading summarization model... (first time only)"):
        tokenizer = BartTokenizer.from_pretrained("facebook/bart-large-cnn")
        model = BartForConditionalGeneration.from_pretrained(
            "facebook/bart-large-cnn")
    return model, tokenizer


def transcribe_audio(audio_path: str) -> dict:
    """Transcribe audio file using Whisper."""
    model = load_whisper_model()
    result = model.transcribe(audio_path, fp16=False)
    return result


def summarize_text(text: str, max_length: int = 150, min_length: int = 50) -> str:
    """Summarize text using BART."""
    import torch
    model, tokenizer = load_summarization_model()

    # Handle long texts by chunking
    max_chunk_length = 1024
    words = text.split()

    def _summarize_chunk(chunk_text, max_len, min_len):
        inputs = tokenizer(chunk_text, return_tensors="pt",
                           max_length=1024, truncation=True)
        summary_ids = model.generate(
            inputs["input_ids"],
            max_length=max_len,
            min_length=min_len,
            num_beams=4,
            length_penalty=2.0,
            early_stopping=True
        )
        return tokenizer.decode(summary_ids[0], skip_special_tokens=True)

    if len(words) <= max_chunk_length:
        return _summarize_chunk(text, max_length, min_length)

    # Chunk and summarize
    chunks = []
    for i in range(0, len(words), max_chunk_length):
        chunk = " ".join(words[i:i + max_chunk_length])
        chunks.append(chunk)

    summaries = []
    for chunk in chunks:
        summary = _summarize_chunk(chunk, max_length // len(chunks) + 50, 30)
        summaries.append(summary)

    # Combine summaries
    combined = " ".join(summaries)

    # Final summarization if needed
    if len(combined.split()) > max_length:
        return _summarize_chunk(combined, max_length, min_length)

    return combined


# Sidebar
with st.sidebar:
    st.header("⚙️ Settings")

    summary_length = st.selectbox(
        "Summary Length",
        options=["Short", "Medium", "Long"],
        index=1,
    )

    length_map = {
        "Short": (50, 30),
        "Medium": (150, 50),
        "Long": (300, 100),
    }

    st.divider()

    st.header("📊 About")
    st.markdown("""
    **Models used:**
    - 🎤 OpenAI Whisper (base)
    - 📝 BART-large-CNN

    **Supported formats:**
    - MP3, WAV, M4A, FLAC, OGG
    """)

# Main content tabs
tab1, tab2, tab3 = st.tabs(
    ["🎤 Transcribe & Summarize", "📝 Summarize Text", "ℹ️ Info"])

with tab1:
    st.header("Upload Audio File")

    uploaded_file = st.file_uploader(
        "Choose an audio file",
        type=["mp3", "wav", "m4a", "flac", "ogg", "wma"],
        help="Upload an audio file to transcribe and summarize",
    )

    col1, col2 = st.columns(2)

    with col1:
        transcribe_only = st.checkbox(
            "Transcription only (skip summarization)")

    if uploaded_file is not None:
        st.audio(uploaded_file,
                 format=f"audio/{uploaded_file.name.split('.')[-1]}")

        if st.button("🚀 Process Audio", type="primary", use_container_width=True):
            # Save uploaded file temporarily
            with tempfile.NamedTemporaryFile(delete=False, suffix=f".{uploaded_file.name.split('.')[-1]}") as tmp_file:
                tmp_file.write(uploaded_file.getvalue())
                tmp_path = tmp_file.name

            try:
                # Transcription
                with st.status("Processing...", expanded=True) as status:
                    st.write("🎤 Transcribing audio...")
                    start_time = time.time()

                    result = transcribe_audio(tmp_path)
                    transcript = result["text"]
                    st.session_state.transcript = transcript

                    transcription_time = time.time() - start_time
                    st.write(
                        f"✅ Transcription complete ({transcription_time:.2f}s)")

                    if not transcribe_only and len(transcript.split()) > 10:
                        st.write("📝 Generating summary...")
                        max_len, min_len = length_map[summary_length]

                        summary = summarize_text(
                            transcript, max_length=max_len, min_length=min_len)
                        st.session_state.summary = summary

                        summarization_time = time.time() - start_time - transcription_time
                        st.write(
                            f"✅ Summarization complete ({summarization_time:.2f}s)")

                    status.update(label="✅ Processing complete!",
                                  state="complete")

                # Display results
                st.subheader("📄 Transcript")
                st.text_area("Full transcript", transcript,
                             height=200, key="transcript_display")

                # Metrics
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Words", len(transcript.split()))
                with col2:
                    st.metric("Language", result.get("language", "en").upper())
                with col3:
                    st.metric("Processing Time", f"{transcription_time:.1f}s")

                if not transcribe_only and st.session_state.summary:
                    st.subheader("📋 Summary")
                    st.success(st.session_state.summary)

                    compression = len(transcript.split()) / \
                        max(len(st.session_state.summary.split()), 1)
                    st.caption(f"Compression ratio: {compression:.1f}x")

                # Download buttons
                st.divider()
                col1, col2 = st.columns(2)
                with col1:
                    st.download_button(
                        "📥 Download Transcript",
                        transcript,
                        file_name="transcript.txt",
                        mime="text/plain",
                    )
                with col2:
                    if st.session_state.summary:
                        st.download_button(
                            "📥 Download Summary",
                            st.session_state.summary,
                            file_name="summary.txt",
                            mime="text/plain",
                        )

            except Exception as e:
                st.error(f"Error processing audio: {str(e)}")

            finally:
                # Cleanup temp file
                if os.path.exists(tmp_path):
                    os.unlink(tmp_path)

with tab2:
    st.header("Summarize Text")

    text_input = st.text_area(
        "Enter or paste text to summarize",
        height=300,
        placeholder="Paste your long text here...",
    )

    if st.button("📝 Summarize", type="primary", use_container_width=True):
        if text_input.strip():
            if len(text_input.split()) < 10:
                st.warning(
                    "Text is too short to summarize. Please enter more content.")
            else:
                with st.spinner("Generating summary..."):
                    max_len, min_len = length_map[summary_length]
                    summary = summarize_text(
                        text_input, max_length=max_len, min_length=min_len)

                st.subheader("📋 Summary")
                st.success(summary)

                col1, col2 = st.columns(2)
                with col1:
                    st.metric("Original Words", len(text_input.split()))
                with col2:
                    st.metric("Summary Words", len(summary.split()))

                st.download_button(
                    "📥 Download Summary",
                    summary,
                    file_name="summary.txt",
                    mime="text/plain",
                )
        else:
            st.warning("Please enter some text to summarize.")

with tab3:
    st.header("ℹ️ System Information")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("🎤 Transcription Model")
        st.markdown("""
        **OpenAI Whisper (base)**
        - Automatic speech recognition
        - Multi-language support
        - Speaker diarization
        - ~1GB model size
        """)

    with col2:
        st.subheader("📝 Summarization Model")
        st.markdown("""
        **facebook/bart-large-cnn**
        - State-of-the-art summarization
        - Trained on CNN/DailyMail dataset
        - Abstractive summarization
        - ~1.6GB model size
        """)

    st.divider()

    st.subheader("🔧 Technical Details")
    st.markdown("""
    - **Framework**: Python, PyTorch, HuggingFace Transformers
    - **API**: FastAPI (backend), Streamlit (UI)
    - **Optimizations**: Audio chunking, recursive summarization, lazy model loading
    """)

# Footer
st.divider()
st.caption("Speech to Text Summarization System | Built with Whisper & BART")
