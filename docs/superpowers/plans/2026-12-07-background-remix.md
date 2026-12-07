# Background Remix Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** When translating PC audio, remove the original voice in real time and play the background mixed with the generated Chinese voice.

**Architecture:** A second loopback stream (44.1 kHz stereo) on the captured device is cut into 2.5 s windows every 2 s, separated by sherpa-onnx (UVR-MDX or Spleeter, CPU) in a worker process, stitched back with a 0.5 s crossfade, and queued on a dedicated pygame `Channel`; the voice keeps playing through `pygame.mixer.music`, and SDL mixes both.

**Tech Stack:** Python 3.12, numpy, sherpa-onnx 2.0.1 (`OfflineSourceSeparation`), soundcard (WASAPI loopback), pygame mixer, PySide6, pytest.

Spec: `docs/superpowers/specs/2026-12-07-background-remix-design.md`

## Global Constraints

- Separation runs on the CPU only (`provider="cpu"`); the GPU is full (~3.94 GB of 4 GB).
- sherpa-onnx must run in its own process (bundled onnxruntime.dll conflicts with faster-whisper's).
- Models: `uvr` = `UVR_MDXNET_1_9703.onnx` sha256 `1edd6f6891afd845cdc5b325d008075007ccffa6965861ae88411396d60fcc03`; `spleeter` = `sherpa-onnx-spleeter-2stems-fp16.tar.bz2` sha256 `d54561979bd2e08a51e7dbd99ac36bb47564e089eefd403636dbca93e811bba2`; source `https://github.com/k2-fsa/sherpa-onnx/releases/download/source-separation-models/`; background stem index **1** for both.
- Model folder: `%LOCALAPPDATA%\tradutor_voz\separacao\`.
- Audio arrays inside the engine: `(frames, 2)` float32 at `cfg.taxa_fundo` (44100).
- Same capture/output device with remix on → `ValueError("Remix needs the video on a different device (e.g. Line 1) than the headphones.")`.
- User-facing text in English; warnings start with `⚠️` (the pipeline turns those into `aviso` events). Code comments and commit messages in English. Identifiers follow the codebase (Portuguese).
- Commit messages end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- Run tests with `venv/Scripts/python -m pytest` from the repo root (Git Bash).

---

## File Structure

- Create `tradutor_voz/separacao.py` — model download/verification, binary framing, `ServidorSeparacao` (engine side), worker process (`python -m tradutor_voz.separacao`).
- Create `tradutor_voz/remix.py` — `Sobreposicao` (overlap-add chunker) and `Remixador` (capture → worker → player, bounded backlog).
- Modify `tradutor_voz/config.py` — remix fields.
- Modify `tradutor_voz/captura.py` — `capturar_audio_pc_estereo`.
- Modify `tradutor_voz/voz.py` — `Reprodutor(nome_saida, taxa)`, `enfileirar_fundo`.
- Modify `tradutor_voz/pipeline.py` — remix wiring and same-device refusal.
- Modify `app_gui.py`, `app_terminal.py` — controls.
- Tests: create `tests/test_separacao.py`, `tests/test_remix.py`; extend `tests/test_captura.py`, `tests/test_voz.py`, `tests/test_pipeline.py`.

---

### Task 1: Config fields and model download

**Files:**
- Modify: `tradutor_voz/config.py` (after the Voz section)
- Create: `tradutor_voz/separacao.py`
- Test: `tests/test_separacao.py`

**Interfaces:**
- Produces: `Config.remixar_fundo: bool`, `Config.modelo_separacao: str`, `Config.volume_fundo: float`, `Config.taxa_fundo: int`, `Config.bloco_separacao_seg: float`, `Config.sobreposicao_separacao_seg: float`, `Config.threads_separacao: int`; `separacao.PASTA_SEPARACAO: str`, `separacao.MODELOS: dict[str, dict]` (keys `arquivo`, `sha256`, `onnx` tuple of relative paths, `indice_fundo`), `separacao.garantir_modelo(nome: str, pasta: str = PASTA_SEPARACAO, log=print) -> list[str]` (absolute .onnx paths).

- [ ] **Step 1: Add config fields**

In `tradutor_voz/config.py`, after the `velocidade_edge_atrasado` line, insert:

```python

    # ---------------- Background remix ----------------
    remixar_fundo: bool = False                # PC audio only; video must play on another device (e.g. Line 1)
    modelo_separacao: str = "uvr"              # "uvr" (UVR-MDX, quality) | "spleeter" (fast)
    volume_fundo: float = 0.8                  # background volume, 0..1 (applies live)
    taxa_fundo: int = 44100                    # separation models work at 44.1 kHz stereo
    bloco_separacao_seg: float = 2.0           # background delay ~ block + overlap + processing
    sobreposicao_separacao_seg: float = 0.5    # crossfade between separated blocks
    threads_separacao: int = 4
```

- [ ] **Step 2: Write the failing tests**

Create `tests/test_separacao.py`:

```python
"""Tests the background separation helpers without models, network or processes."""

import hashlib
import io
import tarfile

import numpy as np
import pytest

from tradutor_voz import separacao


def _modelo_falso(monkeypatch, nome, conteudo, **campos):
    entrada = dict(separacao.MODELOS[nome], sha256=hashlib.sha256(conteudo).hexdigest(), **campos)
    monkeypatch.setitem(separacao.MODELOS, nome, entrada)

    def baixar(url, destino):
        assert url == separacao.URL_MODELOS + entrada["arquivo"]
        with open(destino, "wb") as arquivo:
            arquivo.write(conteudo)

    monkeypatch.setattr(separacao, "_baixar", baixar)


def test_modelo_baixado_e_verificado(monkeypatch, tmp_path):
    _modelo_falso(monkeypatch, "uvr", b"onnx bytes")
    caminhos = separacao.garantir_modelo("uvr", str(tmp_path), log=lambda m: None)
    assert caminhos == [str(tmp_path / "UVR_MDXNET_1_9703.onnx")]
    assert (tmp_path / "UVR_MDXNET_1_9703.onnx").read_bytes() == b"onnx bytes"


def test_hash_errado_falha_e_nao_deixa_arquivo(monkeypatch, tmp_path):
    # A truncated or tampered download must never be loaded as a model.
    _modelo_falso(monkeypatch, "uvr", b"onnx bytes")
    monkeypatch.setattr(separacao, "_baixar",
                        lambda url, destino: open(destino, "wb").write(b"corrupted"))
    with pytest.raises(ValueError, match="SHA256"):
        separacao.garantir_modelo("uvr", str(tmp_path), log=lambda m: None)
    assert list(tmp_path.iterdir()) == []


def test_spleeter_e_extraido_do_pacote(monkeypatch, tmp_path):
    pacote = io.BytesIO()
    with tarfile.open(fileobj=pacote, mode="w:bz2") as tar:
        for nome in separacao.MODELOS["spleeter"]["onnx"]:
            info = tarfile.TarInfo(nome)
            info.size = 4
            tar.addfile(info, io.BytesIO(b"onnx"))
    _modelo_falso(monkeypatch, "spleeter", pacote.getvalue())
    caminhos = separacao.garantir_modelo("spleeter", str(tmp_path), log=lambda m: None)
    assert [open(c, "rb").read() for c in caminhos] == [b"onnx", b"onnx"]
    assert not list(tmp_path.glob("*.tar.bz2*"))   # the archive is not kept


def test_modelo_existente_nao_e_baixado_de_novo(monkeypatch, tmp_path):
    (tmp_path / "UVR_MDXNET_1_9703.onnx").write_bytes(b"x")

    def baixar(url, destino):
        raise AssertionError("must not download")

    monkeypatch.setattr(separacao, "_baixar", baixar)
    assert separacao.garantir_modelo("uvr", str(tmp_path), log=lambda m: None) == [
        str(tmp_path / "UVR_MDXNET_1_9703.onnx")]
```

- [ ] **Step 3: Run tests to verify they fail**

Run: `venv/Scripts/python -m pytest tests/test_separacao.py -v`
Expected: FAIL / ERROR with `ImportError: cannot import name 'separacao'`.

- [ ] **Step 4: Implement the download part of `tradutor_voz/separacao.py`**

```python
"""Background/voice separation with sherpa-onnx (Spleeter or UVR-MDX) on the CPU.

The model runs in its own worker process (`python -m tradutor_voz.separacao`)
for the same reason as ZipVoice: sherpa-onnx ships its own onnxruntime.dll,
which must not share a process with faster-whisper's onnxruntime. Protocol over
binary stdin/stdout:

    worker -> engine: one JSON line {"pronto": true} | {"pronto": false, "erro": ...}
    then per window, both ways: <uint32 frames> + frames x 2 float32 (stereo, taxa_fundo)
"""

import hashlib
import os
import tarfile

PASTA_SEPARACAO = os.path.join(
    os.environ.get("LOCALAPPDATA") or os.path.expanduser("~"), "tradutor_voz", "separacao")
URL_MODELOS = "https://github.com/k2-fsa/sherpa-onnx/releases/download/source-separation-models/"

# indice_fundo: which output stem is the background. Verified by correlating
# both models' stems on the same clip; UVR "Inst_*" models use the opposite order.
MODELOS = {
    "uvr": {
        "arquivo": "UVR_MDXNET_1_9703.onnx",
        "sha256": "1edd6f6891afd845cdc5b325d008075007ccffa6965861ae88411396d60fcc03",
        "onnx": ("UVR_MDXNET_1_9703.onnx",),
        "indice_fundo": 1,
    },
    "spleeter": {
        "arquivo": "sherpa-onnx-spleeter-2stems-fp16.tar.bz2",
        "sha256": "d54561979bd2e08a51e7dbd99ac36bb47564e089eefd403636dbca93e811bba2",
        "onnx": ("sherpa-onnx-spleeter-2stems-fp16/vocals.fp16.onnx",
                 "sherpa-onnx-spleeter-2stems-fp16/accompaniment.fp16.onnx"),
        "indice_fundo": 1,
    },
}


def _baixar(url: str, destino: str):
    import requests
    with requests.get(url, stream=True, timeout=60) as resposta:
        resposta.raise_for_status()
        with open(destino, "wb") as arquivo:
            for pedaco in resposta.iter_content(1 << 20):
                arquivo.write(pedaco)


def _sha256(caminho: str) -> str:
    soma = hashlib.sha256()
    with open(caminho, "rb") as arquivo:
        for pedaco in iter(lambda: arquivo.read(1 << 20), b""):
            soma.update(pedaco)
    return soma.hexdigest()


def garantir_modelo(nome: str, pasta: str = PASTA_SEPARACAO, log=print) -> list:
    """Paths of the model's .onnx files, downloading and checking them on first use."""
    modelo = MODELOS[nome]
    caminhos = [os.path.join(pasta, parte) for parte in modelo["onnx"]]
    if all(os.path.exists(c) for c in caminhos):
        return caminhos

    os.makedirs(pasta, exist_ok=True)
    baixado = os.path.join(pasta, modelo["arquivo"] + ".part")
    log(f"Downloading separation model {modelo['arquivo']}...")
    try:
        _baixar(URL_MODELOS + modelo["arquivo"], baixado)
        obtido = _sha256(baixado)
        if obtido != modelo["sha256"]:
            raise ValueError(f"{modelo['arquivo']}: SHA256 mismatch (got {obtido})")
        if modelo["arquivo"].endswith(".tar.bz2"):
            with tarfile.open(baixado, "r:bz2") as pacote:
                pacote.extractall(pasta, filter="data")
        else:
            os.replace(baixado, caminhos[0])
    finally:
        if os.path.exists(baixado):
            os.remove(baixado)

    faltando = [c for c in caminhos if not os.path.exists(c)]
    if faltando:
        raise FileNotFoundError(f"missing after download: {', '.join(faltando)}")
    return caminhos
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `venv/Scripts/python -m pytest tests/test_separacao.py -v`
Expected: 4 passed.

- [ ] **Step 6: Commit**

```bash
git add tradutor_voz/config.py tradutor_voz/separacao.py tests/test_separacao.py
git commit -m "Add background remix config and verified separation model download

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 2: Separation worker and engine-side server

**Files:**
- Modify: `tradutor_voz/separacao.py`
- Test: `tests/test_separacao.py`

**Interfaces:**
- Consumes: `MODELOS`, `garantir_modelo`, `PASTA_SEPARACAO` (Task 1); `hymt.amarrar_ao_processo_atual(processo)` (existing).
- Produces: `escrever_quadro(fluxo, audio: np.ndarray)`, `ler_quadro(fluxo) -> np.ndarray (frames, 2) float32` (raises `EOFError` on a closed pipe); `class ServidorSeparacao(cfg, log=print)` with `iniciar()`, `separar(janela: np.ndarray) -> np.ndarray` (same shape), `fechar()`; worker `_separar(separador, janela, taxa, indice_fundo) -> np.ndarray`.

- [ ] **Step 1: Write the failing tests** (append to `tests/test_separacao.py`)

```python
import types


def test_quadro_ida_e_volta():
    audio = np.random.default_rng(0).uniform(-1, 1, (1234, 2)).astype(np.float32)
    fluxo = io.BytesIO()
    separacao.escrever_quadro(fluxo, audio)
    fluxo.seek(0)
    assert np.array_equal(separacao.ler_quadro(fluxo), audio)


def test_pipe_fechado_no_meio_do_quadro_vira_eoferror():
    # The worker dying mid-reply must surface as an error, not as a short block.
    fluxo = io.BytesIO()
    separacao.escrever_quadro(fluxo, np.zeros((100, 2), np.float32))
    with pytest.raises(EOFError):
        separacao.ler_quadro(io.BytesIO(fluxo.getvalue()[:-8]))
    with pytest.raises(EOFError):
        separacao.ler_quadro(io.BytesIO(b""))


class SeparadorFalso:
    def __init__(self, taxa, extra=0):
        self.taxa, self.extra, self.entradas = taxa, extra, []

    def process(self, sample_rate, samples):
        self.entradas.append(samples)
        n = samples.shape[1] + self.extra             # models may pad the output
        voz = np.full((2, n), 0.1, np.float32)
        fundo = np.vstack([np.arange(n), -np.arange(n)]).astype(np.float32)
        return types.SimpleNamespace(sample_rate=self.taxa,
                                     stems=[types.SimpleNamespace(data=voz),
                                            types.SimpleNamespace(data=fundo)])


def test_worker_devolve_o_fundo_no_formato_do_motor():
    separador = SeparadorFalso(44100, extra=7)
    janela = np.zeros((50, 2), np.float32)
    fundo = separacao._separar(separador, janela, 44100, 1)
    assert separador.entradas[0].shape == (2, 50)               # sherpa wants (channels, frames)
    assert separador.entradas[0].flags["C_CONTIGUOUS"]
    assert fundo.shape == (50, 2) and fundo.dtype == np.float32  # trimmed to the window
    assert np.array_equal(fundo[:, 0], np.arange(50)) and np.array_equal(fundo[:, 1], -np.arange(50))


def test_taxa_diferente_na_saida_falha():
    with pytest.raises(RuntimeError, match="sample rate"):
        separacao._separar(SeparadorFalso(16000), np.zeros((10, 2), np.float32), 44100, 1)


def test_servidor_envia_janela_e_le_o_fundo():
    resposta = io.BytesIO()
    esperado = np.ones((20, 2), np.float32)
    separacao.escrever_quadro(resposta, esperado)
    resposta.seek(0)
    servidor = separacao.ServidorSeparacao(Config(), log=lambda m: None)
    servidor._processo = types.SimpleNamespace(stdin=io.BytesIO(), stdout=resposta,
                                               poll=lambda: None)
    assert np.array_equal(servidor.separar(np.zeros((20, 2), np.float32)), esperado)
    servidor._processo.stdin.seek(0)
    assert separacao.ler_quadro(servidor._processo.stdin).shape == (20, 2)
```

Also add `from tradutor_voz.config import Config` to the imports at the top of the file.

- [ ] **Step 2: Run tests to verify they fail**

Run: `venv/Scripts/python -m pytest tests/test_separacao.py -v`
Expected: the 5 new tests FAIL with `AttributeError: module 'tradutor_voz.separacao' has no attribute 'escrever_quadro'` (or `_separar` / `ServidorSeparacao`).

- [ ] **Step 3: Implement** — in `tradutor_voz/separacao.py`, extend the imports to:

```python
import hashlib
import json
import os
import struct
import subprocess
import sys
import tarfile

import numpy as np

from .config import Config
```

and append:

```python
# ======================= Binary framing =======================

def escrever_quadro(fluxo, audio):
    dados = np.ascontiguousarray(audio, dtype="<f4")
    fluxo.write(struct.pack("<I", dados.shape[0]) + dados.tobytes())
    fluxo.flush()


def ler_quadro(fluxo):
    cabecalho = fluxo.read(4)
    if len(cabecalho) < 4:
        raise EOFError("separation worker closed the pipe")
    (quadros,) = struct.unpack("<I", cabecalho)
    dados = fluxo.read(quadros * 8)
    if len(dados) < quadros * 8:
        raise EOFError("separation worker closed the pipe mid-block")
    return np.frombuffer(dados, dtype="<f4").reshape(quadros, 2)


# ======================= Engine side =======================

class ServidorSeparacao:
    def __init__(self, cfg: Config, log=print):
        self.cfg = cfg
        self.log = log
        self._processo = None
        self._job = None

    def iniciar(self):
        """Download the model if needed and start the worker (CPU)."""
        from .hymt import amarrar_ao_processo_atual
        nome = self.cfg.modelo_separacao
        garantir_modelo(nome, log=self.log)
        self.log(f"Preparing background separation ({nome})...")
        raiz = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        ambiente = dict(os.environ, PYTHONIOENCODING="utf-8",
                        PYTHONPATH=raiz + os.pathsep + os.environ.get("PYTHONPATH", ""))
        self._processo = subprocess.Popen(
            [sys.executable, "-u", "-m", "tradutor_voz.separacao", nome, PASTA_SEPARACAO,
             str(self.cfg.threads_separacao), str(self.cfg.taxa_fundo)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=None,   # stderr -> terminal
            cwd=raiz, env=ambiente, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        try:
            self._job = amarrar_ao_processo_atual(self._processo)
            linha = self._processo.stdout.readline()
            if not linha:
                raise RuntimeError(f"separation worker exited (code {self._processo.poll()})")
            resposta = json.loads(linha)
            if not resposta.get("pronto"):
                raise RuntimeError(resposta.get("erro", "worker did not start"))
        except Exception:
            self.fechar()
            raise

    def separar(self, janela):
        """(frames, 2) float32 window -> its background, same shape."""
        escrever_quadro(self._processo.stdin, janela)
        return ler_quadro(self._processo.stdout)

    def fechar(self):
        if self._processo is not None and self._processo.poll() is None:
            self._processo.kill()


# ======================= Worker process =======================

def _criar_separador(nome: str, pasta: str, threads: int):
    import sherpa_onnx as so
    caminhos = [os.path.join(pasta, parte) for parte in MODELOS[nome]["onnx"]]
    if nome == "spleeter":
        modelo = so.OfflineSourceSeparationModelConfig(
            spleeter=so.OfflineSourceSeparationSpleeterModelConfig(
                vocals=caminhos[0], accompaniment=caminhos[1]),
            num_threads=threads, provider="cpu")
    else:
        modelo = so.OfflineSourceSeparationModelConfig(
            uvr=so.OfflineSourceSeparationUvrModelConfig(model=caminhos[0]),
            num_threads=threads, provider="cpu")
    return so.OfflineSourceSeparation(so.OfflineSourceSeparationConfig(model=modelo))


def _separar(separador, janela, taxa: int, indice_fundo: int):
    """Engine format (frames, 2) in and out; sherpa wants (channels, frames)."""
    saida = separador.process(sample_rate=taxa, samples=np.ascontiguousarray(janela.T))
    if saida.sample_rate != taxa:
        raise RuntimeError(f"separator returned sample rate {saida.sample_rate}, expected {taxa}")
    fundo = np.atleast_2d(np.asarray(saida.stems[indice_fundo].data, dtype=np.float32))
    if fundo.shape[0] == 1:
        fundo = np.repeat(fundo, 2, axis=0)
    fundo = fundo[:2, :len(janela)].T
    if len(fundo) < len(janela):
        fundo = np.pad(fundo, ((0, len(janela) - len(fundo)), (0, 0)))
    return np.ascontiguousarray(fundo, dtype=np.float32)


def _executar_worker(nome: str, pasta: str, threads: int, taxa: int):
    import faulthandler
    faulthandler.enable()
    entrada = sys.stdin.buffer
    # Keep the real stdout for replies only; native library output goes to stderr.
    canal = os.fdopen(os.dup(sys.stdout.fileno()), "wb")
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    sys.stdout = sys.stderr

    def responder(**dados):
        canal.write((json.dumps(dados, ensure_ascii=False) + "\n").encode("utf-8"))
        canal.flush()

    try:
        separador = _criar_separador(nome, pasta, threads)
        indice = MODELOS[nome]["indice_fundo"]
        _separar(separador, np.zeros((taxa, 2), np.float32), taxa, indice)   # warm-up
    except Exception as erro:
        responder(pronto=False, erro=f"{type(erro).__name__}: {erro}")
        return
    responder(pronto=True)

    while True:
        try:
            janela = ler_quadro(entrada)
        except EOFError:
            return                      # engine closed the pipe
        escrever_quadro(canal, _separar(separador, janela, taxa, indice))


if __name__ == "__main__":
    _executar_worker(sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `venv/Scripts/python -m pytest tests/test_separacao.py -v`
Expected: 9 passed.

- [ ] **Step 5: Smoke-test the real worker** (first copy the models downloaded during brainstorming, so nothing is fetched again)

Run:
```bash
D="$LOCALAPPDATA/tradutor_voz/separacao"; mkdir -p "$D"
cp /z/TEMP/claude/sep/models/UVR_MDXNET_1_9703.onnx "$D/"
cp -r /z/TEMP/claude/sep/models/sherpa-onnx-spleeter-2stems-fp16 "$D/"
sha256sum "$D/UVR_MDXNET_1_9703.onnx"   # expect 1edd6f68...60fcc03
venv/Scripts/python -c "
import numpy as np, time
from tradutor_voz.config import Config
from tradutor_voz.separacao import ServidorSeparacao
s = ServidorSeparacao(Config(), log=print); t=time.time(); s.iniciar(); print('start', round(time.time()-t,1))
x = np.random.default_rng(0).uniform(-.1,.1,(110250,2)).astype(np.float32)
t=time.time(); y = s.separar(x); print(y.shape, y.dtype, round(time.time()-t,2)); s.fechar()"
```
Expected: `(110250, 2) float32` and a separation time around 1–1.5 s.

- [ ] **Step 6: Commit**

```bash
git add tradutor_voz/separacao.py tests/test_separacao.py
git commit -m "Add CPU separation worker process with binary framing

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 3: Overlap-add chunker

**Files:**
- Create: `tradutor_voz/remix.py`
- Test: `tests/test_remix.py`

**Interfaces:**
- Produces: `class Sobreposicao(passo: int, sobreposicao: int)` with `adicionar(bloco: np.ndarray (n, 2)) -> list[tuple[int, np.ndarray (passo+sobreposicao, 2)]]` and `juntar(indice: int, separado: np.ndarray) -> np.ndarray (passo, 2)`. `adicionar` and `juntar` touch disjoint state, so they may run on different threads.

- [ ] **Step 1: Write the failing tests**

Create `tests/test_remix.py`:

```python
"""Tests the real-time background remix without models, sound cards or processes."""

import numpy as np

from tradutor_voz.remix import Sobreposicao


def _alimentar(sobreposicao, sinal, bloco=10):
    janelas = []
    for i in range(0, len(sinal), bloco):
        janelas += sobreposicao.adicionar(sinal[i:i + bloco])
    return janelas


def test_separador_identidade_reconstroi_o_sinal_sem_emendas():
    # If separation changed nothing, the stitched output must be the input
    # itself: any seam here would be an audible click every block.
    sinal = np.random.default_rng(1).uniform(-1, 1, (1000, 2)).astype(np.float32)
    sob = Sobreposicao(passo=100, sobreposicao=30)
    janelas = _alimentar(sob, sinal)
    saida = np.concatenate([sob.juntar(i, j) for i, j in janelas])
    assert [i for i, _ in janelas] == list(range(len(janelas)))
    assert all(len(j) == 130 for _, j in janelas)
    assert len(saida) == len(janelas) * 100
    assert np.allclose(saida, sinal[:len(saida)], atol=1e-6)


def test_primeira_janela_so_sai_com_bloco_mais_sobreposicao():
    sob = Sobreposicao(passo=100, sobreposicao=30)
    assert sob.adicionar(np.zeros((129, 2), np.float32)) == []
    assert len(sob.adicionar(np.zeros((1, 2), np.float32))) == 1


def test_emenda_mistura_o_fim_da_anterior_com_o_comeco_da_proxima():
    sob = Sobreposicao(passo=100, sobreposicao=30)
    sob.juntar(0, np.ones((130, 2), np.float32))
    saida = sob.juntar(1, np.zeros((130, 2), np.float32))
    assert saida[0, 0] == 1.0 and saida[29, 0] < 0.05      # fades from previous to new
    assert np.all(np.diff(saida[:30, 0]) < 0)
    assert np.all(saida[30:] == 0)


def test_janela_descartada_nao_e_misturada_com_audio_de_outro_trecho():
    sob = Sobreposicao(passo=100, sobreposicao=30)
    sob.juntar(0, np.ones((130, 2), np.float32))
    nova = np.full((130, 2), 0.5, np.float32)
    assert np.array_equal(sob.juntar(2, nova), nova[:100])    # window 1 was dropped
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `venv/Scripts/python -m pytest tests/test_remix.py -v`
Expected: ERROR `ModuleNotFoundError: No module named 'tradutor_voz.remix'`.

- [ ] **Step 3: Implement**

Create `tradutor_voz/remix.py`:

```python
"""Real-time background remix: stereo loopback -> separation worker -> background channel.

The background is the captured audio with the voice removed; it plays on its own
pygame channel next to the translated voice, delayed by about one window plus
processing time.
"""

import queue
import threading

import numpy as np


class Sobreposicao:
    """Cuts a stream into overlapping windows (passo + sobreposicao frames, one
    every passo frames) and stitches the separated windows back with a linear
    crossfade over the overlap, where the model is least accurate.

    adicionar() (capture thread) and juntar() (separation thread) use disjoint
    state, so they can run on different threads.
    """

    def __init__(self, passo: int, sobreposicao: int):
        self.passo = passo
        self.sobreposicao = sobreposicao
        self._entrada = np.zeros((0, 2), np.float32)
        self._proximo = 0
        self._ultimo = None
        self._cauda = None

    def adicionar(self, bloco):
        """Feed captured (frames, 2) audio; returns the ready (indice, janela) pairs."""
        self._entrada = np.concatenate([self._entrada, np.asarray(bloco, np.float32)])
        tamanho = self.passo + self.sobreposicao
        prontas = []
        while len(self._entrada) >= tamanho:
            prontas.append((self._proximo, self._entrada[:tamanho].copy()))
            self._entrada = self._entrada[self.passo:]
            self._proximo += 1
        return prontas

    def juntar(self, indice: int, separado):
        """Stitch separated window 'indice'; returns its first 'passo' frames.
        After a dropped window there is nothing adjacent to fade from."""
        o = self.sobreposicao
        saida = np.array(separado[:self.passo], np.float32)
        if o and self._cauda is not None and self._ultimo == indice - 1:
            peso = (np.arange(o, dtype=np.float32) / o)[:, None]
            saida[:o] = self._cauda * (1 - peso) + saida[:o] * peso
        self._cauda = np.array(separado[self.passo:self.passo + o], np.float32)
        self._ultimo = indice
        return saida
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `venv/Scripts/python -m pytest tests/test_remix.py -v`
Expected: 4 passed.

- [ ] **Step 5: Commit**

```bash
git add tradutor_voz/remix.py tests/test_remix.py
git commit -m "Add overlap-add chunker for block-wise source separation

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 4: Remixador (capture → worker → player)

**Files:**
- Modify: `tradutor_voz/remix.py`
- Test: `tests/test_remix.py`

**Interfaces:**
- Consumes: `Sobreposicao` (Task 3); `ServidorSeparacao` (Task 2: `iniciar()`, `separar(janela)`, `fechar()`); `captura.capturar_audio_pc_estereo(nome_saida, taxa, tamanho_bloco, ao_bloco, parar)` (Task 5); `reprodutor.enfileirar_fundo(bloco, volume: Callable[[], float], parar: threading.Event)` (Task 5).
- Produces: `class Remixador(cfg, reprodutor, log, parar: threading.Event, dispositivo: str, servidor=None, captura=None)` with `iniciar() -> bool` (synchronous; False + warning on failure), `executar()` (thread body, returns when `parar` is set or on failure), `receber(bloco)`; constant `AVISO_ATRASO`.
  `captura` is a callable `(ao_bloco, parar_event) -> None` that blocks until the event is set.

- [ ] **Step 1: Write the failing tests** (append to `tests/test_remix.py`)

```python
import threading
import time

from tradutor_voz.config import Config
from tradutor_voz.remix import AVISO_ATRASO, Remixador

# 100 Hz "audio": 10-frame capture blocks, 50-frame windows every 40 frames
CFG = dict(taxa_fundo=100, bloco_seg=0.1, bloco_separacao_seg=0.4,
           sobreposicao_separacao_seg=0.1, volume_fundo=0.3)


class ServidorFalso:
    def __init__(self, erro_inicio=None, erro_separar=None):
        self.erro_inicio, self.erro_separar = erro_inicio, erro_separar
        self.fechado = False

    def iniciar(self):
        if self.erro_inicio:
            raise self.erro_inicio

    def separar(self, janela):
        if self.erro_separar:
            raise self.erro_separar
        return janela                      # identity: background == input

    def fechar(self):
        self.fechado = True


class ReprodutorFalso:
    def __init__(self):
        self.blocos, self.volumes = [], []

    def enfileirar_fundo(self, bloco, volume, parar):
        self.blocos.append(bloco)
        self.volumes.append(volume())


def _remixador(servidor, captura=None, mensagens=None):
    return Remixador(Config(**CFG), ReprodutorFalso(),
                     (mensagens if mensagens is not None else []).append,
                     threading.Event(), "Line 1", servidor=servidor,
                     captura=captura or (lambda ao_bloco, parar: parar.wait()))


def test_fundo_separado_chega_ao_reprodutor_com_o_volume_atual():
    sinal = np.random.default_rng(2).uniform(-1, 1, (400, 2)).astype(np.float32)

    def captura(ao_bloco, parar):
        for i in range(0, len(sinal), 10):
            ao_bloco(sinal[i:i + 10])
        parar.wait()

    remix = _remixador(ServidorFalso(), captura)
    assert remix.iniciar()
    linha = threading.Thread(target=remix.executar)
    linha.start()
    limite = time.time() + 3
    while len(remix.reprodutor.blocos) < 8 and time.time() < limite:
        time.sleep(0.01)
    remix.parar.set()
    linha.join(2)
    saida = np.concatenate(remix.reprodutor.blocos)
    assert len(saida) == 8 * 40 and np.allclose(saida, sinal[:len(saida)], atol=1e-6)
    assert set(remix.reprodutor.volumes) == {0.3}
    assert remix.servidor.fechado and not linha.is_alive()


def test_se_a_separacao_atrasa_descarta_as_janelas_antigas_e_avisa_uma_vez():
    # Without a bound the background delay would grow forever on a busy CPU.
    mensagens = []
    remix = _remixador(ServidorFalso(), mensagens=mensagens)
    remix.receber(np.zeros((40 * 5 + 10, 2), np.float32))     # 5 windows, nobody consuming
    assert remix.fila.qsize() == 2
    assert [remix.fila.get()[0] for _ in range(2)] == [3, 4]   # newest kept
    assert mensagens == [AVISO_ATRASO]


def test_falha_ao_iniciar_desliga_o_remix_com_aviso():
    mensagens = []
    remix = _remixador(ServidorFalso(erro_inicio=FileNotFoundError("no model")),
                       mensagens=mensagens)
    assert remix.iniciar() is False
    assert len(mensagens) == 1 and mensagens[0].startswith("⚠️")
    assert "Remix off" in mensagens[0] and "no model" in mensagens[0]


def test_worker_morto_no_meio_da_sessao_para_so_o_fundo():
    mensagens = []

    def captura(ao_bloco, parar):
        ao_bloco(np.zeros((50, 2), np.float32))
        parar.wait()

    remix = _remixador(ServidorFalso(erro_separar=EOFError("pipe closed")), captura, mensagens)
    assert remix.iniciar()
    linha = threading.Thread(target=remix.executar)
    linha.start()
    linha.join(2)
    assert not linha.is_alive()                     # returned by itself
    assert not remix.parar.is_set()                 # translation keeps running
    assert any("Remix off" in m for m in mensagens)
    assert remix.servidor.fechado
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `venv/Scripts/python -m pytest tests/test_remix.py -v`
Expected: ERROR `ImportError: cannot import name 'AVISO_ATRASO'`.

- [ ] **Step 3: Implement** (append to `tradutor_voz/remix.py`)

```python
AVISO_ATRASO = "⚠️ Background separation is falling behind; skipping audio."


class Remixador:
    """Runs the background remix next to the translation pipeline.

    iniciar() (synchronous) starts the separation worker; executar() (its own
    thread) captures the device in stereo, separates window by window and queues
    the background on the player. Any failure only turns the remix off.
    """

    MAX_FILA = 2   # windows waiting for the worker; older ones are dropped

    def __init__(self, cfg, reprodutor, log, parar: threading.Event, dispositivo: str,
                 servidor=None, captura=None):
        self.cfg = cfg
        self.reprodutor = reprodutor
        self.log = log
        self.parar = parar
        if servidor is None:
            from .separacao import ServidorSeparacao
            servidor = ServidorSeparacao(cfg, log=log)
        self.servidor = servidor
        if captura is None:
            from . import captura as cap
            tamanho = int(cfg.taxa_fundo * cfg.bloco_seg)

            def captura(ao_bloco, parar_captura):
                cap.capturar_audio_pc_estereo(dispositivo, cfg.taxa_fundo, tamanho,
                                              ao_bloco, parar_captura)
        self.captura = captura
        self.fila = queue.Queue(maxsize=self.MAX_FILA)
        self.sobreposicao = Sobreposicao(int(cfg.taxa_fundo * cfg.bloco_separacao_seg),
                                         int(cfg.taxa_fundo * cfg.sobreposicao_separacao_seg))
        self._fim = threading.Event()        # stops the stereo capture
        self._atrasado = False

    def _avisar_falha(self, etapa: str, erro: Exception):
        self.log(f"⚠️ Background {etapa} did not work ({type(erro).__name__}: {erro}). Remix off.")

    def iniciar(self) -> bool:
        try:
            self.servidor.iniciar()
            return True
        except Exception as erro:
            self._avisar_falha("separation", erro)
            return False

    def receber(self, bloco):
        """Capture callback: cut into windows and queue them, dropping the oldest."""
        for item in self.sobreposicao.adicionar(bloco):
            descartou = False
            while True:
                try:
                    self.fila.put_nowait(item)
                    break
                except queue.Full:
                    try:
                        self.fila.get_nowait()
                        descartou = True
                    except queue.Empty:
                        pass
            if descartou and not self._atrasado:
                self.log(AVISO_ATRASO)       # once per episode
            self._atrasado = descartou

    def executar(self):
        threading.Thread(target=self._capturar, name="captura-fundo", daemon=True).start()
        try:
            while not self.parar.is_set() and not self._fim.is_set():
                try:
                    indice, janela = self.fila.get(timeout=0.2)
                except queue.Empty:
                    continue
                try:
                    fundo = self.sobreposicao.juntar(indice, self.servidor.separar(janela))
                    self.reprodutor.enfileirar_fundo(fundo, lambda: self.cfg.volume_fundo,
                                                     self.parar)
                except Exception as erro:
                    if not self.parar.is_set():
                        self._avisar_falha("separation", erro)
                    return
        finally:
            self._fim.set()
            self.servidor.fechar()

    def _capturar(self):
        try:
            self.captura(self.receber, self._fim)
        except Exception as erro:
            if not self.parar.is_set():
                self._avisar_falha("capture", erro)
            self._fim.set()
```

Note: `executar()` loops on `self.parar` (pipeline stop) and `self._fim` (capture died); the capture waits on `self._fim`, which `executar()` sets on exit, so the pipeline's stop ends both threads.

- [ ] **Step 4: Run tests to verify they pass**

Run: `venv/Scripts/python -m pytest tests/test_remix.py -v`
Expected: 8 passed.

- [ ] **Step 5: Commit**

```bash
git add tradutor_voz/remix.py tests/test_remix.py
git commit -m "Add background remixer with bounded backlog and fail-soft errors

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 5: Stereo capture and background channel in the player

**Files:**
- Modify: `tradutor_voz/captura.py` (after `capturar_audio_pc`)
- Modify: `tradutor_voz/voz.py` (`Reprodutor`, imports)
- Test: `tests/test_captura.py`, `tests/test_voz.py`

**Interfaces:**
- Produces: `captura.capturar_audio_pc_estereo(nome_saida: str, taxa: int, tamanho_bloco: int, ao_bloco, parar: threading.Event)` — delivers `(tamanho_bloco, 2)` float32; `Reprodutor(nome_saida=None, taxa=44100)`; `Reprodutor.enfileirar_fundo(bloco: np.ndarray (n, 2) float32, volume: Callable[[], float], parar: threading.Event)`.

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_captura.py`:

```python
def test_captura_estereo_mantem_os_dois_canais(monkeypatch):
    # The background remix needs real stereo at 44.1 kHz, not the 16 kHz mono
    # mix the recognizer uses.
    pedidos = []
    estereo = np.stack([np.full(441, 0.2), np.full(441, 0.4)], axis=1).astype(np.float32)

    class Gravador:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def record(self, numframes):
            return estereo

    class Microfone:
        def recorder(self, samplerate, channels, blocksize):
            pedidos.append((samplerate, channels, blocksize))
            return Gravador()

    monkeypatch.setattr(captura, "_carregar_soundcard", lambda: types.SimpleNamespace(
        get_microphone=lambda id, include_loopback: Microfone()))
    monkeypatch.setattr(captura, "_inicializar_com_na_thread", lambda: None)
    parar, recebidos = threading.Event(), []

    def ao_bloco(bloco):
        recebidos.append(bloco)
        parar.set()

    captura.capturar_audio_pc_estereo("Line 1", 44100, 441, ao_bloco, parar)
    assert pedidos == [(44100, 2, 441)]
    assert recebidos[0].shape == (441, 2) and recebidos[0].dtype == np.float32
    assert np.allclose(recebidos[0][:, 1], 0.4)
```

Append to `tests/test_voz.py`:

```python
import threading

import numpy as np

from tradutor_voz.voz import Reprodutor


class CanalFalso:
    def __init__(self, ocupado_por):
        self.ocupado_por, self.volumes, self.fila = ocupado_por, [], []

    def get_queue(self):
        if self.ocupado_por > 0:
            self.ocupado_por -= 1
            return object()
        return None

    def set_volume(self, v):
        self.volumes.append(v)

    def queue(self, som):
        self.fila.append(som)


def _pygame_falso(monkeypatch, canal):
    chamadas = {}
    mixer = types.SimpleNamespace(
        get_init=lambda: None,
        init=lambda **kw: chamadas.setdefault("init", kw),
        set_reserved=lambda n: chamadas.setdefault("reservados", n),
        Channel=lambda i: canal)
    sndarray = types.SimpleNamespace(make_sound=lambda arr: ("som", arr))
    monkeypatch.setitem(sys.modules, "pygame", types.SimpleNamespace(mixer=mixer, sndarray=sndarray))
    return chamadas


def test_mixer_abre_em_estereo_na_taxa_do_fundo(monkeypatch):
    # Background blocks are played as raw arrays: the mixer format must match them.
    chamadas = _pygame_falso(monkeypatch, CanalFalso(0))
    Reprodutor("Headphones", taxa=44100).abrir()
    assert chamadas["init"] == dict(devicename="Headphones", frequency=44100, size=-16, channels=2)


def test_fundo_espera_a_vez_e_usa_o_volume_atual(monkeypatch):
    canal = CanalFalso(ocupado_por=3)
    _pygame_falso(monkeypatch, canal)
    reprodutor = Reprodutor()
    reprodutor.abrir()
    volume = iter([0.1, 0.2, 0.3, 0.9])
    bloco = np.array([[0.5, -0.5], [2.0, -2.0]], np.float32)
    reprodutor.enfileirar_fundo(bloco, lambda: next(volume), threading.Event())
    assert canal.volumes == [0.1, 0.2, 0.3, 0.9]            # slider follows while waiting
    som = canal.fila[0][1]
    assert som.dtype == np.int16 and som.shape == (2, 2)
    assert som[1, 0] == 32767 and som[1, 1] == -32767       # clipped, not wrapped


def test_fundo_desiste_ao_parar(monkeypatch):
    canal = CanalFalso(ocupado_por=10**9)
    _pygame_falso(monkeypatch, canal)
    reprodutor = Reprodutor()
    reprodutor.abrir()
    parar = threading.Event()
    parar.set()
    reprodutor.enfileirar_fundo(np.zeros((4, 2), np.float32), lambda: 1.0, parar)
    assert canal.fila == []
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `venv/Scripts/python -m pytest tests/test_captura.py tests/test_voz.py -v`
Expected: new tests FAIL (`AttributeError: ... 'capturar_audio_pc_estereo'`, `TypeError: Reprodutor.__init__() got an unexpected keyword argument 'taxa'`).

- [ ] **Step 3: Implement**

In `tradutor_voz/captura.py`, after `capturar_audio_pc`, add:

```python
def capturar_audio_pc_estereo(nome_saida: str, taxa: int, tamanho_bloco: int, ao_bloco,
                              parar: threading.Event):
    """Like capturar_audio_pc, but keeps stereo at 'taxa' (for the background remix)."""
    sc = _carregar_soundcard()       # library first...
    _inicializar_com_na_thread()     # ...then COM on this thread (order matters)

    warnings.filterwarnings("ignore", message=".*discontinuity.*")
    loopback = sc.get_microphone(id=str(nome_saida), include_loopback=True)
    with loopback.recorder(samplerate=taxa, channels=2, blocksize=tamanho_bloco) as gravador:
        while not parar.is_set():
            dados = gravador.record(numframes=tamanho_bloco)
            if dados.ndim == 1:
                dados = np.repeat(dados[:, None], 2, axis=1)
            ao_bloco(dados[:, :2].astype(np.float32))
```

In `tradutor_voz/voz.py`, add `import numpy as np` after `import wave` (with a blank line, third-party group), and replace the `Reprodutor.__init__` and `abrir` methods, then add `enfileirar_fundo` before `fechar`:

```python
    def __init__(self, nome_saida=None, taxa=44100):
        self.nome_saida = nome_saida   # None = padrão do Windows
        self.taxa = taxa               # mixer rate; background blocks arrive at this rate
        self._canal_fundo = None

    def abrir(self):
        import pygame
        if pygame.mixer.get_init():
            pygame.mixer.quit()
        formato = dict(frequency=self.taxa, size=-16, channels=2)
        if self.nome_saida:
            pygame.mixer.init(devicename=self.nome_saida, **formato)
        else:
            pygame.mixer.init(**formato)
        self._canal_fundo = None
```

```python
    def enfileirar_fundo(self, bloco, volume, parar: threading.Event):
        """Play a (frames, 2) float32 background block right after the current one,
        on a channel of its own (the voice keeps using pygame.mixer.music).
        Waits while a block is already queued, so playback paces the caller;
        volume() is re-read meanwhile so the slider applies live."""
        import pygame
        if self._canal_fundo is None:
            pygame.mixer.set_reserved(1)
            self._canal_fundo = pygame.mixer.Channel(0)
        pcm = (np.clip(bloco, -1, 1) * 32767).astype(np.int16)
        som = pygame.sndarray.make_sound(np.ascontiguousarray(pcm))
        while self._canal_fundo.get_queue() is not None:
            if parar.is_set():
                return
            self._canal_fundo.set_volume(volume())
            time.sleep(0.02)
        self._canal_fundo.set_volume(volume())
        self._canal_fundo.queue(som)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `venv/Scripts/python -m pytest tests/test_captura.py tests/test_voz.py -v`
Expected: all pass (existing + 4 new).

- [ ] **Step 5: Commit**

```bash
git add tradutor_voz/captura.py tradutor_voz/voz.py tests/test_captura.py tests/test_voz.py
git commit -m "Add stereo loopback capture and a background channel to the player

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 6: Pipeline wiring

**Files:**
- Modify: `tradutor_voz/pipeline.py` (`iniciar`, module constants)
- Test: `tests/test_pipeline.py`

**Interfaces:**
- Consumes: `Remixador` (Task 4); `Reprodutor(nome_saida, taxa)` (Task 5).
- Produces: `pipeline.ERRO_MESMO_DISPOSITIVO: str`; `Pipeline.iniciar(fonte, dispositivo, saida_traducao=None, reprodutor=None, captura=None, limiar=None, remixador=None)` — when `cfg.remixar_fundo` and `fonte == "pc"`: refuses same device with `ValueError(ERRO_MESMO_DISPOSITIVO)` before any side effect; calls `remixador.iniciar()` synchronously before `iniciado`; adds a thread named `"remix"` running `remixador.executar` only if that returned True.

- [ ] **Step 1: Write the failing tests** (append to `tests/test_pipeline.py`)

```python
from tradutor_voz import captura as cap_mod
from tradutor_voz.pipeline import ERRO_MESMO_DISPOSITIVO


class RemixadorFalso:
    def __init__(self, pronto=True):
        self.pronto, self.executou = pronto, threading.Event()

    def iniciar(self):
        return self.pronto

    def executar(self):
        self.executou.set()


def _pipeline_remix(**cfg):
    eventos = []
    cfg = Config(aviso_sem_som_seg=999, remixar_fundo=True, **cfg)
    pipeline = Pipeline(cfg, lambda t, d: eventos.append((t, d)),
                        transcritor=TranscritorFalso([]), tradutor=TradutorFalso(), voz=VozFalsa())
    return pipeline, eventos


def _iniciar(pipeline, fonte, dispositivo, saida, remixador):
    pipeline.iniciar(fonte, dispositivo, saida, reprodutor=ReprodutorFalso(),
                     captura=lambda: pipeline._parar.wait(), limiar=0.01, remixador=remixador)


def test_remix_no_mesmo_dispositivo_e_recusado():
    # The background would be recaptured and replayed in an endless loop.
    pipeline, eventos = _pipeline_remix()
    with pytest.raises(ValueError, match="different device"):
        _iniciar(pipeline, "pc", "Speakers (Realtek)", "Speakers (Realtek)", RemixadorFalso())
    assert ERRO_MESMO_DISPOSITIVO.startswith("Remix needs")
    assert not pipeline.rodando and "iniciado" not in tipos(eventos)


def test_remix_compara_com_a_saida_padrao_do_windows(monkeypatch):
    monkeypatch.setattr(cap_mod, "nome_saida_padrao", lambda: "Line 1 (Virtual Audio Cable)")
    pipeline, _ = _pipeline_remix()
    with pytest.raises(ValueError):
        _iniciar(pipeline, "pc", "Line 1 (Virtual Audio Cable)", None, RemixadorFalso())


def test_remix_roda_em_paralelo_com_a_traducao():
    pipeline, eventos = _pipeline_remix()
    remixador = RemixadorFalso()
    _iniciar(pipeline, "pc", "Line 1 (Virtual Audio Cable)", "Headphones", remixador)
    try:
        assert remixador.executou.wait(2)
        assert "remix" in [t.name for t in pipeline._threads]
        assert tipos(eventos)[0] == "iniciado"
    finally:
        pipeline.parar()


def test_remix_que_nao_inicia_deixa_a_traducao_rodando():
    pipeline, eventos = _pipeline_remix()
    _iniciar(pipeline, "pc", "Line 1 (Virtual Audio Cable)", "Headphones", RemixadorFalso(False))
    try:
        assert pipeline.rodando and "remix" not in [t.name for t in pipeline._threads]
    finally:
        pipeline.parar()


def test_remix_com_microfone_e_ignorado_com_aviso():
    pipeline, eventos = _pipeline_remix()
    remixador = RemixadorFalso()
    _iniciar(pipeline, "microfone", 0, None, remixador)
    try:
        avisos = [d["mensagem"] for t, d in eventos if t == "aviso"]
        assert any("computer audio" in m for m in avisos)
        assert not remixador.executou.wait(0.3)
    finally:
        pipeline.parar()
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `venv/Scripts/python -m pytest tests/test_pipeline.py -v`
Expected: ERROR `ImportError: cannot import name 'ERRO_MESMO_DISPOSITIVO'`.

- [ ] **Step 3: Implement** in `tradutor_voz/pipeline.py`

After the imports, add:

```python
ERRO_MESMO_DISPOSITIVO = ("Remix needs the video on a different device "
                          "(e.g. Line 1) than the headphones.")
```

Change the signature to:

```python
    def iniciar(self, fonte: str, dispositivo, saida_traducao=None,
                reprodutor=None, captura=None, limiar=None, remixador=None):
```

and add `remixador: optional, for tests.` to the docstring's last line (`reprodutor/captura/limiar/remixador: opcionais, para testes.`).

Right after `cfg = self.cfg` (before `if captura is None:`), insert:

```python
        remixar = cfg.remixar_fundo
        if remixar and fonte != "pc":
            self._status("⚠️ Background remix only works with computer audio; remix off.")
            remixar = False
        if remixar and nomes_parecidos(dispositivo, saida_traducao or cap.nome_saida_padrao()):
            raise ValueError(ERRO_MESMO_DISPOSITIVO)   # the background would loop back in
```

Replace `reprodutor = Reprodutor(saida_traducao)` with `reprodutor = Reprodutor(saida_traducao, taxa=cfg.taxa_fundo)`.

After the `self._threads = [...]` list and before the `# Avisa ANTES de ligar as threads` comment, insert:

```python
        if remixar:
            if remixador is None:
                from .remix import Remixador
                remixador = Remixador(cfg, self.reprodutor, self._status, self._parar, dispositivo)
            if remixador.iniciar():     # synchronous: its status shows while "Starting"
                self._threads.append(threading.Thread(target=remixador.executar,
                                                      name="remix", daemon=True))
```

- [ ] **Step 4: Run the full suite**

Run: `venv/Scripts/python -m pytest -q`
Expected: all pass (84 previous + 9 + 8 + 4 + 5 new = 110), only the pre-existing `import piper` deprecation warning.

- [ ] **Step 5: Commit**

```bash
git add tradutor_voz/pipeline.py tests/test_pipeline.py
git commit -m "Wire background remix into the pipeline and refuse same-device setups

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 7: GUI and terminal controls

**Files:**
- Modify: `app_gui.py` (imports line 20, `__init__` ~line 261, `_montar` ~lines 336–376, `_verificar_eco` ~line 438, new handlers after `_ao_mudar_legendas`)
- Modify: `app_terminal.py` (`main`)
- Modify: `docs/superpowers/specs/2026-12-07-background-remix-design.md` (record the two plan deviations)

**Interfaces:**
- Consumes: `Config.remixar_fundo`, `Config.modelo_separacao`, `Config.volume_fundo` (Task 1); `MotorEmProcesso.definir(chave, valor)` (existing; engine does `setattr(cfg, ...)`, so values apply at next Start, and `volume_fundo` live because `Remixador` re-reads it).
- No unit tests exist for the GUI; verified manually in Task 8.

- [ ] **Step 1: GUI — load saved settings.** In `JanelaPrincipal.__init__`, after the `self.cfg.voz_zipvoice = ...` line, add:

```python
        self.cfg.remixar_fundo = self.configuracoes.value("remix", False, type=bool)
        self.cfg.modelo_separacao = self.configuracoes.value("separacao", self.cfg.modelo_separacao)
        self.cfg.volume_fundo = self.configuracoes.value(
            "volume_fundo", round(self.cfg.volume_fundo * 100), type=int) / 100
```

- [ ] **Step 2: GUI — widgets.** Add `QSlider` to the `PySide6.QtWidgets` import list (line 20). Next to `ALERTA_ECO`, add:

```python
ALERTA_REMIX = ("Remix needs the video on a different device than the translation: "
                "play the video on Line 1 (Virtual Audio Cable) and the translation "
                "on your headphones.")
```

In `_montar`, after `grade.addLayout(opcoes, 4, 0, 1, 3)`, insert:

```python
        fundo = QHBoxLayout()
        self.check_remix = QCheckBox("Remix background")
        self.check_remix.setChecked(self.cfg.remixar_fundo)
        self.check_remix.setToolTip(
            "Removes the original voice and plays the background with the translation "
            "(about 2-4 s behind the picture). Play the video on another device, e.g. "
            "Line 1 (Virtual Audio Cable). Applies at the next Start.")
        self.combo_separacao = QComboBox()
        self.combo_separacao.addItem("UVR-MDX (quality)", "uvr")
        self.combo_separacao.addItem("Spleeter (fast)", "spleeter")
        self.combo_separacao.setCurrentIndex(
            max(0, self.combo_separacao.findData(self.cfg.modelo_separacao)))
        self.combo_separacao.setToolTip("Separation model (CPU). Applies at the next Start.")
        self.slider_fundo = QSlider(Qt.Horizontal, minimum=0, maximum=100)
        self.slider_fundo.setValue(round(self.cfg.volume_fundo * 100))
        self.slider_fundo.setToolTip("Background volume")
        fundo.addWidget(self.check_remix)
        fundo.addWidget(self.combo_separacao)
        fundo.addWidget(self.slider_fundo, 1)
        grade.addWidget(QLabel("Background", objectName="rotulo"), 5, 0)
        grade.addLayout(fundo, 5, 1, 1, 2)
```

Change the alert row from `5` to `6` and the meter row from `6` to `7`:

```python
        grade.addWidget(self.alerta, 6, 0, 1, 3)
```
```python
        grade.addWidget(self.medidor, 7, 0, 1, 3)
```

In the connections block, add:

```python
        self.check_remix.toggled.connect(self._ao_mudar_remix)
        self.combo_separacao.currentIndexChanged.connect(self._ao_mudar_separacao)
        self.slider_fundo.valueChanged.connect(self._ao_mudar_volume_fundo)
```

- [ ] **Step 3: GUI — handlers.** After `_ao_mudar_legendas`, add:

```python
    def _ao_mudar_remix(self, ligado: bool):
        self.cfg.remixar_fundo = ligado
        if self.motor is not None:
            self.motor.definir("remixar_fundo", ligado)   # next Start
        self.configuracoes.setValue("remix", ligado)
        self._verificar_eco()

    def _ao_mudar_separacao(self):
        nome = self.combo_separacao.currentData()
        self.cfg.modelo_separacao = nome
        if self.motor is not None:
            self.motor.definir("modelo_separacao", nome)  # next Start
        self.configuracoes.setValue("separacao", nome)

    def _ao_mudar_volume_fundo(self, valor: int):
        self.cfg.volume_fundo = valor / 100
        if self.motor is not None:
            self.motor.definir("volume_fundo", valor / 100)   # live, even while running
        self.configuracoes.setValue("volume_fundo", valor)
```

- [ ] **Step 4: GUI — same-device alert.** Replace the body of `_verificar_eco` with:

```python
    def _verificar_eco(self):
        remix = self.check_remix.isChecked()
        if self.combo_fonte.currentData() != "pc" or not (self.check_falar.isChecked() or remix):
            self.alerta.hide()
            return
        captura = self.combo_captura.currentData() or ""
        saida = self.combo_saida.currentData() if self.check_falar.isChecked() else None
        if saida is None:
            try:
                from tradutor_voz import captura as cap
                saida = cap.nome_saida_padrao()
            except Exception:
                saida = ""
        if nomes_parecidos(captura, saida):
            self._alertar(ALERTA_REMIX if remix else ALERTA_ECO)
        else:
            self.alerta.hide()
```

Note: `_verificar_eco` is first called from `_preencher_dispositivos` after `_montar`, so `check_remix` already exists. The `som` handler keeps alerts equal to `ALERTA_ECO`; change its condition at the `if self.alerta.text() != ALERTA_ECO:` line to `if self.alerta.text() not in (ALERTA_ECO, ALERTA_REMIX):` so the remix alert also stays.

- [ ] **Step 5: Terminal.** In `app_terminal.py` `main()`, after the `--sem-gpu` argument, add:

```python
    parser.add_argument("--remixar", action="store_true",
                        help="remove the original voice and play the background with the "
                             "translation (computer audio; video on another device, e.g. Line 1)")
    parser.add_argument("--separacao", choices=["uvr", "spleeter"], default="uvr",
                        help="background separation model: uvr (quality) or spleeter (fast)")
```

Change the `cfg = Config(...)` line to:

```python
    cfg = Config(falar_traducao=not args.sem_voz, usar_gpu=not args.sem_gpu,
                 remixar_fundo=args.remixar, modelo_separacao=args.separacao)
```

After the `🗣️  Translating to` print, add:

```python
    if cfg.remixar_fundo:
        print(f"🎚️  Background remix: on ({cfg.modelo_separacao})\n")
```

Replace `pipeline.iniciar(fonte, dispositivo, saida_traducao)` with:

```python
    try:
        pipeline.iniciar(fonte, dispositivo, saida_traducao)
    except ValueError as erro:
        print(f"❌ {erro}")
        return
```

- [ ] **Step 6: Spec — record deviations.** In the spec, under "User-visible behaviour" change `Terminal: \`--remix\` and \`--separation uvr|spleeter\`.` to `Terminal: \`--remixar\` and \`--separacao uvr|spleeter\` (matching the existing Portuguese option names).`; in unit 1 replace the framing sentence "writes a header line (JSON: frames) followed by raw float32 bytes on stdin and reads the same framing back from stdout" with "writes `<uint32 frames>` + raw float32 bytes on stdin and reads the same framing back from stdout (the only JSON line is the startup reply)"; in unit 3 replace "The worker is started inside the remix thread (first use downloads ~30–35 MB), so Start is not blocked;" with "The worker is started synchronously in `iniciar()` before `iniciado` (first use downloads ~30–35 MB), because a status emitted after `iniciado` would stay stuck in the GUI state label;".

- [ ] **Step 7: Check everything still imports and tests pass**

Run: `venv/Scripts/python -c "import app_gui, app_terminal" && venv/Scripts/python -m pytest -q`
Expected: no import error; all tests pass.

- [ ] **Step 8: Commit**

```bash
git add app_gui.py app_terminal.py docs/superpowers/specs/2026-12-07-background-remix-design.md
git commit -m "Add background remix controls to the GUI and terminal

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 8: Real-device verification

**Files:** none in the repo (scripts under `Z:\TEMP\claude\sep_bench\`).

- [ ] **Step 1: Confirm models are in place** (copied in Task 2 Step 5): `ls "$LOCALAPPDATA/tradutor_voz/separacao" "$LOCALAPPDATA/tradutor_voz/separacao/sherpa-onnx-spleeter-2stems-fp16"` lists `UVR_MDXNET_1_9703.onnx`, `vocals.fp16.onnx`, `accompaniment.fp16.onnx`.

- [ ] **Step 2: Loopback measurement.** Write `Z:\TEMP\claude\sep_bench\e2e.py` that: plays `Z:\TEMP\claude\sep\models\audio_example.wav` in a loop to `Line 1 (Virtual Audio Cable)` (pygame, separate mixer in a subprocess); runs `Remixador` with the real `ServidorSeparacao`, real stereo capture of Line 1 and a real `Reprodutor("Speakers (Realtek(R) Audio)")`; simultaneously records loopback of `Speakers (Realtek(R) Audio)` for 20 s; then reports (a) the lag that maximises cross-correlation with the offline UVR background stem (`Z:\TEMP\claude\sep_bench\UVR_MDXNET_1_9703.onnx_stem1.wav`), (b) correlation at that lag with the background stem vs. with the vocal stem, (c) count of 20 ms frames with RMS < 1e-4 after the first block (gaps), (d) number of `AVISO_ATRASO` warnings. Run for `uvr` and `spleeter`.
Expected: lag ≈ 2.5–4 s; background correlation clearly above vocal correlation; no gap frames; no falling-behind warnings.

- [ ] **Step 3: GPU + CPU load check.** Run `app_terminal.py --fonte pc --remixar` capturing Line 1 with the translation on the headphones while a video plays on Line 1; watch the terminal for 2 minutes.
Expected: no `⚠️ Background separation is falling behind` and no `Remix off` warning; translations still arrive; `nvidia-smi` VRAM unchanged from before (~3.94 GB peak).

- [ ] **Step 4: GUI check.** Launch `venv/Scripts/python app_gui.py`: the "Background" row is shown; choosing capture = output with "Remix background" on shows the remix alert, and pressing Start shows the refusal dialog; with Line 1 → headphones, Start works and the slider changes the background volume within ~0.1 s; restart the app and confirm the three settings persisted.

- [ ] **Step 5: Report** results (numbers from Step 2, warnings seen in Step 3) to the user. Do not merge or push without the user's request.
