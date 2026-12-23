# How the voice copy works

Qwen3-TTS 0.6B, as `app.py` runs it. All sizes come from the model's config files.

```mermaid
flowchart TD
    clip(["Your clip<br/>5 s at 24 kHz = 120,000 numbers"])
    sent(["Sentence you read<br/>as text"])
    new(["New text to speak"])

    subgraph READ["1 · Read the voice — once per clip"]
        enc["Codec encoder<br/>squeezes 1,920 samples into 1 frame"]
        spk["Speaker encoder"]
        frames[/"Clip as tokens<br/>63 frames × 16 codes"/]
        vec[/"Voice vector<br/>1,024 numbers: timbre, no words"/]
        enc --> frames
        spk --> vec
    end

    subgraph PROMPT["2 · Build one prompt — no weight changes"]
        seq["One sequence<br/>voice vector, then sentence text + new text, then clip frames"]
    end

    subgraph LOOP["3 · Continue the clip — 12.5 steps for each second of speech"]
        talker["Talker<br/>28-layer transformer<br/>picks code 1 of the next frame: the content"]
        fine["Code predictor<br/>5-layer transformer<br/>picks codes 2 to 16: the fine sound"]
        frame[/"New frame<br/>16 codes = 80 ms of speech"/]
        talker --> fine --> frame
        frame -- "fed back as the next input" --> talker
    end

    subgraph SOUND["4 · Back to sound"]
        dec["Codec decoder<br/>expands each frame into 1,920 samples"]
    end

    knobs{{"temperature · top-p · top-k<br/>repetition penalty"}}
    out(["Speech in your voice<br/>24 kHz"])

    clip --> enc
    clip --> spk
    vec --> seq
    new --> seq
    sent -. "only with<br/>'Use the sentence text'" .-> seq
    frames -. "only with<br/>'Use the sentence text'" .-> seq
    seq --> talker
    knobs -. "how each code is sampled" .-> talker
    frame -- "model emits END" --> dec
    dec --> out
```

## One second of speech

| Form | Size |
|---|---|
| Waveform | 24,000 numbers |
| Frames | 12.5 |
| Codes | 200 (12.5 frames × 16) |
| Talker steps | 12.5 |

The talker works on 12.5 positions for each second, not 24,000. That is why the copy is faster than real time on a laptop.

## Where the voice comes from

| Source | What it gives | Limit |
|---|---|---|
| Voice vector | Timbre | One vector for the full clip. No rhythm, no accent detail. |
| Clip frames + sentence text | Timbre, rhythm, accent, room sound | The text must match the clip exactly, because the model continues the pair. |

Code 1 of each frame holds mostly content. Codes 2 to 16 add the detail that makes the voice sound like one person.
