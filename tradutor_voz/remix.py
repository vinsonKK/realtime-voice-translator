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
