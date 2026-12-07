"""Tests the background separation helpers without models, network or processes."""

import hashlib
import io
import tarfile
import types

import numpy as np
import pytest

from tradutor_voz import separacao
from tradutor_voz.config import Config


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

    def baixar(url, destino):
        with open(destino, "wb") as arquivo:
            arquivo.write(b"corrupted")

    monkeypatch.setattr(separacao, "_baixar", baixar)
    with pytest.raises(ValueError, match="SHA256"):
        separacao.garantir_modelo("uvr", str(tmp_path), log=lambda m: None)
    # exists() per file, not iterdir(): directory listings are cached on SMB temp dirs
    assert not (tmp_path / "UVR_MDXNET_1_9703.onnx").exists()
    assert not (tmp_path / "UVR_MDXNET_1_9703.onnx.part").exists()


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
    # the archive is not kept
    assert not (tmp_path / "sherpa-onnx-spleeter-2stems-fp16.tar.bz2.part").exists()


def test_modelo_existente_nao_e_baixado_de_novo(monkeypatch, tmp_path):
    (tmp_path / "UVR_MDXNET_1_9703.onnx").write_bytes(b"x")

    def baixar(url, destino):
        raise AssertionError("must not download")

    monkeypatch.setattr(separacao, "_baixar", baixar)
    assert separacao.garantir_modelo("uvr", str(tmp_path), log=lambda m: None) == [
        str(tmp_path / "UVR_MDXNET_1_9703.onnx")]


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
