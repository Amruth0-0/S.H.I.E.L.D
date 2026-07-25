# S.H.I.E.L.D
###  A two-stage real-time voice moderation system for safe online communication.


## Project Context

S.H.I.E.L.D. (Smart Harmful Interaction Evaluation and Live Detection) is an AI-powered real-time voice moderation system designed to detect and mitigate harmful speech during live voice conversations.

Unlike traditional moderation systems that rely solely on speech transcription, S.H.I.E.L.D. first analyzes the speaker's emotional state using Speech Emotion Recognition (SER). Audio segments exhibiting high-risk emotions such as anger or aggression are then transcribed using Automatic Speech Recognition (ASR) and analyzed by a toxicity classifier. A decision engine combines emotion and toxicity scores to determine moderation actions such as Allow, Warn, Mask, Mute, or Flag.

The system follows a low-latency, modular architecture consisting of three primary components:

- **Machine Learning**: Audio preprocessing, feature extraction (MFCC, Mel Spectrogram, Chroma), Speech Emotion Recognition, Whisper-based ASR, Toxicity Classification, model optimization, and evaluation.
- **Backend**: FastAPI server with REST APIs and WebSocket-based real-time audio streaming, session management, audio chunking, Voice Activity Detection (VAD), moderation pipeline orchestration, and decision engine.
- **Frontend**: React + TypeScript application for live audio recording, file upload, moderation dashboard, transcript visualization, emotion analysis, toxicity results, and real-time moderation feedback.

The system prioritizes:
- Low-latency inference (<1 second target)
- Modular and scalable architecture
- Real-time voice moderation
- Explainable AI decisions
- Easy integration between frontend, backend, and ML components

## Tech Stack

- Python 3.11
- FastAPI
- PyTorch
- Hugging Face Transformers
- OpenAI Whisper
- NumPy
- Librosa
- WebRTC VAD
- React 18
- TypeScript
- Vite
- Tailwind CSS
- WebSockets
