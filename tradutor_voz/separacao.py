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
