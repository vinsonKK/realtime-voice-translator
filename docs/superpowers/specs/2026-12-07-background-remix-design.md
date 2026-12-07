# Background remix (real-time source separation) — design

Date: 2026-12-07
Status: approved in chat, pending spec review

## Goal

When translating PC audio, the user hears the original **background**
(music, effects) with the original voice removed, mixed with the generated
Chinese voice, instead of the Chinese voice alone.

## Constraints and measured facts

- GPU (RTX A500, 4 GB) is full: Whisper small + Hy-MT3 Q8 + ZipVoice peak at
  ~3.94 GB. Separation runs on the **CPU** only.
- sherpa-onnx 2.0.1 (already installed) provides `OfflineSourceSeparation`
  with Spleeter and UVR-MDX models. It bundles its own onnxruntime.dll, which
  conflicts with faster-whisper's onnxruntime, so it must run in its own
  process (same reason as the ZipVoice worker).
- CPU benchmark (16 threads, 44.1 kHz stereo, `threads_separacao` 4–8):

  | Model | Size | 2 s chunk | 4 s chunk |
  |---|---|---|---|
  | Spleeter 2-stems fp16 | 39 MB | 0.26 s (RTF 0.13) | 0.30 s (RTF 0.07) |
  | UVR_MDXNET_1_9703 | 30 MB | 1.1 s (RTF 0.57) | 1.1 s (RTF 0.27) |
  | UVR-MDX-NET-Inst_HQ_3 | 67 MB | 3.9 s (RTF 1.9) | 3.1 s (RTF 0.77) — rejected, too slow |

- Stem order (verified by correlation against Spleeter):
  Spleeter → `[vocals, accompaniment]`; UVR_MDXNET_1_9703 → `[vocals, background]`.
  The background stem index is **1** for both selected models and is pinned
  per model in code.
- The machine has `Line 1 (Virtual Audio Cable)`.

## User-visible behaviour

- Routing (user's choice): the video player outputs to **Line 1**; the app
  captures Line 1 and plays "background + Chinese voice" to the headphones.
  The user never hears the original audio directly.
- The background lags the picture by roughly block + overlap + processing:
  ~3 s with UVR, ~2.3 s with Spleeter.
- GUI "Background" row: checkbox **Remix background**, combo
  **UVR-MDX (quality) / Spleeter (fast)**, slider **Background volume**
  (0–100 %). All three persist in QSettings. Checkbox and model apply on the
  next Start; the slider applies live.
- Terminal: `--remixar` and `--separacao uvr|spleeter` (matching the existing
  Portuguese option names).

## Architecture

```
Video player ──► Line 1 (virtual cable)
                    │ loopback
        ┌───────────┴────────────┐
  existing capture 16k mono   new capture 44.1k stereo (2nd stream, same device)
        │                        │ 2.5 s window, 2 s hop
  Whisper→Hy-MT3→TTS          separation worker process (sherpa-onnx, CPU)
        │                        │ overlap-add, 0.5 s crossfade → background stem
        ▼                        ▼
  pygame music (voice)        pygame Channel queue (background, volume)
        └──── SDL mixer ─────────┴──► headphones
```

### Units

1. `tradutor_voz/separacao.py` (new)
   - `MODELOS`: per model → files, download URL, SHA256, background stem index.
     - `uvr`: `UVR_MDXNET_1_9703.onnx`,
       sha256 `1edd6f6891afd845cdc5b325d008075007ccffa6965861ae88411396d60fcc03`.
     - `spleeter`: `sherpa-onnx-spleeter-2stems-fp16.tar.bz2`,
       sha256 `d54561979bd2e08a51e7dbd99ac36bb47564e089eefd403636dbca93e811bba2`,
       extracted (tarfile `filter="data"`) to `vocals.fp16.onnx` +
       `accompaniment.fp16.onnx`.
     - Source: `https://github.com/k2-fsa/sherpa-onnx/releases/download/source-separation-models/`.
     - Stored under `%LOCALAPPDATA%\tradutor_voz\separacao\`. A hash mismatch
       deletes the file and raises.
   - `Sobreposicao` (overlap-add chunker, pure numpy): takes captured
     stereo blocks, emits analysis windows of `bloco + sobreposicao` samples
     every `bloco` samples, and stitches separated windows back with a linear
     crossfade over the overlap. Given an identity separator, the output equals
     the input (delayed), with no seams.
   - `ServidorSeparacao`: starts `python -m tradutor_voz.separacao` (cwd and
     PYTHONPATH like the ZipVoice worker), ties it to the Job Object
     (`hymt.amarrar_ao_processo_atual`), waits for `{"pronto": true}`.
     `separar(janela) -> fundo` writes `<uint32 frames>` + raw float32 bytes on
     stdin and reads the same framing back from stdout (the only JSON line is
     the startup reply).
   - Worker `_executar_worker(modelo, pasta, threads)`: builds the sherpa
     separator with `provider="cpu"`, warms up, loops: read window → `process`
     → write `stems[indice_fundo]` (contiguous float32, 44.1 kHz stereo).
2. `tradutor_voz/captura.py`: `capturar_audio_pc_estereo(nome_saida, taxa,
   tamanho_bloco, ao_bloco, parar)` — a second loopback recorder returning
   `(frames, 2)` float32 without the mono mix. The existing 16 kHz capture is
   unchanged.
3. `tradutor_voz/pipeline.py`: when `cfg.remixar_fundo` and source is `pc`,
   start a remix thread: capture stereo → `Sobreposicao` → worker →
   `reprodutor.enfileirar_fundo(bloco)`. The worker is started synchronously
   in `iniciar()` before `iniciado` (first use downloads ~30–35 MB), because a
   status emitted after `iniciado` would stay stuck in the GUI state label;
   status "Preparing background separation (<model>)..." is emitted. When
   remix is on, the same-device echo mode (`_bloquear_eco`) never applies,
   because that case is refused. Backlog bounded: if more than 2
   windows wait for the worker, drop the oldest and emit one warning per
   episode.
   `definir("volume_fundo", v)` forwards to the player.
4. `tradutor_voz/voz.py` `Reprodutor`: mixer initialised at 44100 Hz stereo;
   `enfileirar_fundo(bloco)` converts to int16 `pygame.sndarray` Sound and
   plays/queues it on a dedicated `Channel` (play if idle, else wait until the
   queue slot is free); `volume_fundo(v)` sets the Channel volume. Voice
   playback through `pygame.mixer.music` is unchanged.
5. `tradutor_voz/config.py`: `remixar_fundo=False`, `modelo_separacao="uvr"`,
   `volume_fundo=0.8`, `bloco_separacao_seg=2.0`,
   `sobreposicao_separacao_seg=0.5`, `threads_separacao=min(8, cpu_count)`
   (UVR costs a fixed ~1.9 s per window on 4 threads, ~1.25 s on 8),
   `taxa_fundo=44100`.
6. `app_gui.py` / `app_terminal.py`: controls above; `pipeline.carregado`
   behaviour unchanged.

## Error handling (fail loud)

- Remix on and capture device == output device (by `nomes_parecidos`, with
  "default" resolved to the Windows default) → Start refused:
  "Remix needs the video on a different device (e.g. Line 1) than the
  headphones." Otherwise the background is recaptured in a loop.
- Remix on with microphone source → warning, remix ignored.
- Worker fails to start (download, hash, sherpa error) → warning
  "⚠️ Background separation did not work (...). Remix off."; translation
  continues.
- Worker dies mid-session → same warning, background stops; translation
  unaffected.
- CPU falls behind → oldest windows dropped, warning
  "⚠️ Background separation is falling behind; skipping audio."

## Testing (TDD, no real models, audio or network)

- `Sobreposicao`: identity separator reconstructs a random signal exactly
  (after the expected delay); output length matches; crossfade weights sum
  to 1.
- Backlog: with a slow fake worker, the queue never exceeds 2 windows and a
  single warning is emitted.
- Same device for capture and output with remix on → start refused.
- Microphone source with remix on → warning, no remix thread.
- Worker startup failure → warning, pipeline still runs.
- `ServidorSeparacao` framing round-trip with a fake process.
- `MODELOS[*].indice_fundo == 1` and SHA mismatch raises and deletes.
- `definir("volume_fundo")` reaches the player.

## Out of scope (YAGNI)

Ducking, feeding separated vocals to Whisper, delaying the video, GPU
separation, the HQ_3 model.

## Revision (2026-12-07): Spleeter only

UVR-MDX was removed; Spleeter 2-stems fp16 is the only separation model.
Measured per 2.5 s window: Spleeter 0.42 s CPU / 0.12 s GPU (365 MiB),
UVR 1.33 s CPU (8 threads) / 0.32 s GPU (1109 MiB). The full GPU stack peaks at
3942 / 4096 MiB, so neither fits on the GPU; on the CPU UVR adds ~1 s of
background delay for a quality gain not worth it. Consequences: no model
selector in the GUI, no `--separacao` option, `threads_separacao=4`.
End-to-end (Line 1 → TE24-30): background delay 3.0–3.2 s, vocal-stem
correlation ≤ 0.07, no falling-behind warnings.
