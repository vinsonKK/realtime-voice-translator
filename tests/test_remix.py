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
