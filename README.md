# voice-exploration

Record one sentence. Then hear any text in that voice. All models run locally on Apple Silicon.

```bash
uv run app.py                      # page at http://127.0.0.1:7860
uv run app.py clip.wav "Text"      # no page, writes out.wav
```

- `app.py`: FastAPI server and model code.
- `index.html`: the page (plain HTML and JavaScript, no build step).

| Model | Size | Runtime | Note |
|---|---|---|---|
| Qwen3-TTS 0.6B Base | 2 GB | MLX | Default. |
| Qwen3-TTS 1.7B Base | 3 GB | MLX | Better voice match, slower. |
| Pocket TTS | 236 MB | CPU | Cloning weights are gated. Accept the terms at huggingface.co/kyutai/pocket-tts, then `uv run hf auth login`. |

## How it works

Diagram of the full pipeline: [ARCHITECTURE.md](ARCHITECTURE.md)

The model weights do not change. The clip is a prompt: the model continues speech in the voice that it hears, in the same way as an LLM continues a style from one example.

With "Use the sentence text" on, Qwen3-TTS gets the clip and its exact transcript and continues them. With it off, the model uses only a speaker embedding of the clip.

Only clone a voice with the consent of the speaker.
