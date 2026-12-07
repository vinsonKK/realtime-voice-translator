"""Testa a preparação da voz local (Piper) sem baixar modelos."""

import sys
import threading
import types

import numpy as np

from tradutor_voz.config import Config
from tradutor_voz.voz import Reprodutor, Voz


def _pacote(pasta):
    return types.SimpleNamespace(__file__=str(pasta / "__init__.py"))


def test_dados_do_espeak_vem_do_pacote_piper_tts(monkeypatch, tmp_path):
    # Regression: piper-tts 1.9 renamed the package to piper_tts and moved
    # espeak-ng-data into it; "piper" is now only an alias. Looking next to
    # piper/ pointed espeak at a missing folder, so the local voice always
    # failed and the app silently fell back to the online voice.
    novo = tmp_path / "piper_tts"
    (novo / "espeak-ng-data").mkdir(parents=True)
    velho = tmp_path / "piper"
    velho.mkdir()
    monkeypatch.setitem(sys.modules, "piper_tts", _pacote(novo))
    monkeypatch.setitem(sys.modules, "piper", _pacote(velho))

    pasta = Voz(Config(), log=lambda m: None)._preparar_espeak()
    assert pasta == str(novo / "espeak-ng-data")


def test_piper_antigo_sem_piper_tts_continua_funcionando(monkeypatch, tmp_path):
    # piper-tts < 1.9 has no piper_tts package; espeak-ng-data lives in piper/.
    velho = tmp_path / "piper"
    (velho / "espeak-ng-data").mkdir(parents=True)
    monkeypatch.setitem(sys.modules, "piper_tts", None)     # import -> ImportError
    monkeypatch.setitem(sys.modules, "piper", _pacote(velho))

    pasta = Voz(Config(), log=lambda m: None)._preparar_espeak()
    assert pasta == str(velho / "espeak-ng-data")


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
