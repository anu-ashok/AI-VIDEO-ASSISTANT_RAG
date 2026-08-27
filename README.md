# AI-VIDEO-ASSISTANT_RAG


Ever sat through a 2-hour meeting or video lecture and wished you could instantly extract action items, get a crisp summary, or just chat with the video to find that one specific detail?To solve this, I built an AI Video Assistant—a full-stack intelligent meeting intelligence pipeline powered by LangChain, Mistral AI, Whisper, and Streamlit.

🛠️ How It Works Under the Hood:
Smart Audio Ingestion & Chunking: Handles both YouTube URLs (via yt-dlp) and local audio/video files, automatically converting and breaking them down into manageable chunks. 

Multilingual Transcription: Supports English via local Faster-Whisper and Hinglish via Sarvam AI for seamless code-mixed transcription and translation.

Map-Reduce Summarisation: Uses Mistral Small (mistral-small-latest) via LangChain LCEL runnables to process long transcripts chunk-by-chunk and merge them into professional bullet-point summaries.  

Structured Information Extraction: Automatically pulls out key decisions, unresolved questions, and structured action items with owners and deadlines.  

RAG-Powered Chat Engine: Builds a local vector database using ChromaDB and HuggingFace Embeddings  to let users query and chat with the transcript contextually.  Sleek UI: Wrapped in a custom-styled, dark-themed Streamlit dashboard featuring a live progress checklist tracking the entire pipeline. 

This project was an incredible deep-dive into advanced LCEL chains, retrieval-augmented generation (RAG), and building practical AI tools for productivity.
