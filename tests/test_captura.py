"""Testa a captura de áudio do PC com uma placa de som falsa."""

import sys
import threading
import types

import numpy as np

from tradutor_voz import captura
from tradutor_voz.config import Config


def soundcard_falso(blocos):
    """Imita a biblioteca soundcard: um loopback que devolve blocos estéreo."""
    class Gravador:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def record(self, numframes):
            return blocos.pop(0) if blocos else np.zeros((numframes, 2), np.float32)

    class Microfone:
        def recorder(self, samplerate, blocksize):
            return Gravador()

    return types.SimpleNamespace(get_microphone=lambda id, include_loopback: Microfone())


def test_biblioteca_e_carregada_antes_de_iniciar_o_com(monkeypatch):
    # Regressão: iniciar o COM antes de importar a soundcard fazia a importação
    # falhar com "Error 0x100000001" (S_FALSE) no processo do motor.
    ordem = []
    cfg = Config()
    falso = soundcard_falso([np.ones((cfg.tamanho_bloco, 2), np.float32)])

    def carregar():
        ordem.append("importa soundcard")
        return falso

    monkeypatch.setattr(captura, "_carregar_soundcard", carregar)
    monkeypatch.setattr(captura, "_inicializar_com_na_thread",
                        lambda: ordem.append("inicia COM"))

    parar = threading.Event()
    recebidos = []

    def ao_bloco(bloco):
        recebidos.append(bloco)
        parar.set()

    captura.capturar_audio_pc("Headphones", cfg, ao_bloco, parar)
    assert ordem == ["importa soundcard", "inicia COM"]


def test_audio_estereo_vira_mono(monkeypatch):
    cfg = Config()
    estereo = np.stack([np.full(cfg.tamanho_bloco, 0.2), np.full(cfg.tamanho_bloco, 0.4)],
                       axis=1).astype(np.float32)
    monkeypatch.setattr(captura, "_carregar_soundcard", lambda: soundcard_falso([estereo]))
    monkeypatch.setattr(captura, "_inicializar_com_na_thread", lambda: None)

    parar = threading.Event()
    recebidos = []

    def ao_bloco(bloco):
        recebidos.append(bloco)
        parar.set()

    captura.capturar_audio_pc("Headphones", cfg, ao_bloco, parar)
    assert recebidos[0].ndim == 1 and np.allclose(recebidos[0], 0.3)


def test_propvariant_da_soundcard_recebe_o_tamanho_real(monkeypatch):
    # Regression: soundcard <= 0.4.6 declares PROPVARIANT as 16 bytes, but on
    # 64-bit Windows it is 24. IPropertyStore::GetValue then wrote 8 bytes past
    # the allocation while reading device names, corrupting the heap and
    # crashing the GUI at random (0xc0000374) during device listing.
    alocados = []

    class PropVariantOriginal:
        def __init__(self):
            self.ptr = mf._ole32.CoTaskMemAlloc(mf._ffi.sizeof("PROPVARIANT"))

    mf = types.SimpleNamespace(
        _ffi=types.SimpleNamespace(sizeof=lambda tipo: 16, cast=lambda tipo, p: p),
        _ole32=types.SimpleNamespace(CoTaskMemAlloc=lambda n: alocados.append(n) or n),
        _PropVariant=PropVariantOriginal,
    )
    monkeypatch.setitem(sys.modules, "soundcard.mediafoundation", mf)

    captura._corrigir_propvariant()
    captura._corrigir_propvariant()     # idempotent: safe on every load
    mf._PropVariant()

    assert alocados == [24]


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
