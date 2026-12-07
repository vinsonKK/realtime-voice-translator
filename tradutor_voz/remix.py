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
