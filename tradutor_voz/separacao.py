"""Background/voice separation with sherpa-onnx (Spleeter or UVR-MDX) on the CPU.

The model runs in its own worker process (`python -m tradutor_voz.separacao`)
for the same reason as ZipVoice: sherpa-onnx ships its own onnxruntime.dll,
which must not share a process with faster-whisper's onnxruntime. Protocol over
binary stdin/stdout:

    worker -> engine: one JSON line {"pronto": true} | {"pronto": false, "erro": ...}
    then per window, both ways: <uint32 frames> + frames x 2 float32 (stereo, taxa_fundo)
"""

import hashlib
import json
import os
import struct
import subprocess
import sys
import tarfile

import numpy as np

from .config import Config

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
