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

    def baixar(url, destino):
        with open(destino, "wb") as arquivo:
            arquivo.write(b"corrupted")

    monkeypatch.setattr(separacao, "_baixar", baixar)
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
