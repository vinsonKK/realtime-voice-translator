"""Tests the real-time background remix without models, sound cards or processes."""

import threading
import time

import numpy as np

from tradutor_voz.config import Config
from tradutor_voz.remix import AVISO_ATRASO, Remixador, Sobreposicao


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


# ---------------- Remixador ----------------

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
            while remix.fila.full():         # real audio arrives slower than it is separated
                time.sleep(0.001)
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
    assert len(saida) >= 8 * 40 and len(saida) % 40 == 0 and np.allclose(saida, sinal[:len(saida)], atol=1e-6)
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
