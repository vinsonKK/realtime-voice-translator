"""Tradutor de voz em tempo real: interface gráfica com legendas flutuantes.

Uso: python app_gui.py
"""

import faulthandler
import html
import sys
import threading

# Se algo travar dentro de uma biblioteca em C/C++, mostra onde foi no terminal
faulthandler.enable()

# Importante: este processo (a janela) NÃO carrega as bibliotecas de IA.
# Elas rodam em outro processo (tradutor_voz/processo.py), porque no mesmo
# processo que o Qt as DLLs do Visual C++ de cada lado entram em conflito.

from PySide6.QtCore import QObject, QPoint, QRectF, QSettings, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QFontMetrics, QPainter, QPainterPath
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QFrame, QGridLayout,
                               QHBoxLayout, QLabel, QMainWindow, QMessageBox, QPushButton,
                               QSizePolicy, QSlider, QTextBrowser, QToolButton, QVBoxLayout,
                               QWidget)

from tradutor_voz import __version__
from tradutor_voz.config import Config
from tradutor_voz.idiomas import nome_idioma
from tradutor_voz.texto import nomes_parecidos

# ---------------- Cores e fontes ----------------

FUNDO = "#F2F4F7"
SUPERFICIE = "#FFFFFF"
BORDA = "#DCE1E8"
TINTA = "#17212B"
SECUNDARIO = "#5D6A7A"
CANAL = "#0E7C86"          # azul-petróleo: o "canal" de tradução
CANAL_ESCURO = "#0A5F67"
AO_VIVO = "#D64545"
ALERTA_FUNDO = "#FFF4DB"
ALERTA_TEXTO = "#7A5200"

FONTE_UI = "Segoe UI Variable Text"
FONTE_TITULO = "Segoe UI Variable Display"

ESTILO = f"""
QMainWindow, QWidget#raiz {{ background: {FUNDO}; }}
QLabel {{ color: {TINTA}; font-family: "{FONTE_UI}", "Segoe UI", sans-serif; font-size: 13px; }}
QLabel#titulo {{ font-family: "{FONTE_TITULO}", "Segoe UI", sans-serif;
                 font-size: 20px; font-weight: 600; }}
QLabel#rotulo {{ color: {SECUNDARIO}; }}
QLabel#rodape {{ color: {SECUNDARIO}; font-size: 12px; }}
QLabel#alerta {{ background: {ALERTA_FUNDO}; color: {ALERTA_TEXTO}; border-radius: 6px;
                 padding: 8px 10px; }}
QFrame#painel {{ background: {SUPERFICIE}; border: 1px solid {BORDA}; border-radius: 10px; }}
QComboBox {{ background: {SUPERFICIE}; border: 1px solid {BORDA}; border-radius: 6px;
             padding: 5px 8px; color: {TINTA}; font-size: 13px; min-height: 22px; }}
QComboBox:focus {{ border: 2px solid {CANAL}; }}
QComboBox QAbstractItemView {{ background: {SUPERFICIE}; color: {TINTA};
                               selection-background-color: #DDEFF0; selection-color: {TINTA}; }}
QCheckBox {{ color: {TINTA}; font-size: 13px; spacing: 8px; }}
QCheckBox:focus {{ color: {CANAL_ESCURO}; }}
QToolButton {{ background: transparent; border: 1px solid {BORDA}; border-radius: 6px;
               padding: 4px 8px; color: {SECUNDARIO}; }}
QToolButton:hover {{ background: #E8ECF1; }}
QToolButton:focus {{ border: 2px solid {CANAL}; }}
QPushButton#principal {{ background: {CANAL}; color: white; border: none; border-radius: 8px;
                         font-size: 15px; font-weight: 600; padding: 12px; }}
QPushButton#principal:hover {{ background: {CANAL_ESCURO}; }}
QPushButton#principal:focus {{ outline: none; border: 3px solid #8FD3D8; }}
QPushButton#principal:disabled {{ background: #A9C9CC; }}
QPushButton#principal[aoVivo="true"] {{ background: {SUPERFICIE}; color: {AO_VIVO};
                                       border: 2px solid {AO_VIVO}; }}
QPushButton#principal[aoVivo="true"]:hover {{ background: #FCECEC; }}
QTextBrowser {{ background: {SUPERFICIE}; border: 1px solid {BORDA}; border-radius: 10px;
                padding: 6px; color: {TINTA}; font-size: 14px; }}
"""


# Echo warning; also used to tell it apart from other alerts (it must stay visible).
ALERTA_ECO = ("The translation plays on the same device being captured, so capture pauses "
              "while it speaks. To avoid missing anything, send the meeting to another "
              "sound output.")
ALERTA_REMIX = ("Remix needs the video on a different device than the translation: "
                "play the video on Line 1 (Virtual Audio Cable) and the translation "
                "on your headphones.")

# Event type -> label printed to the terminal
ROTULOS_TERMINAL = {"status": "status", "aviso": "warning", "erro": "error",
                    "iniciado": "started", "parado": "stopped"}


# ---------------- Ponte entre as threads do pipeline e a interface ----------------

class Ponte(QObject):
    """O pipeline avisa de outras threads; o sinal entrega na thread da interface."""
    evento = Signal(str, dict)


# ---------------- Medidor de sinal ----------------

class MedidorSinal(QWidget):
    """Barra de volume ao vivo, com a marca do limiar de fala."""

    def __init__(self):
        super().__init__()
        self.setFixedHeight(10)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.valor = 0.0
        self.limiar = 0.006
        self.setToolTip("Captured audio level. The marker shows where speech detection starts.")

    @staticmethod
    def _escala(v: float) -> float:
        # escala aproximadamente logarítmica: 0.001 -> 0, 0.3 -> 1
        import math
        if v <= 0.001:
            return 0.0
        return max(0.0, min(1.0, (math.log10(v) + 3) / 2.5))

    def atualizar(self, valor: float, limiar: float):
        # sobe rápido, desce devagar (fica mais fácil de ler)
        self.valor = valor if valor > self.valor else self.valor * 0.8 + valor * 0.2
        self.limiar = limiar
        self.update()

    def zerar(self):
        self.valor = 0.0
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        r = QRectF(self.rect())
        p.setPen(Qt.NoPen)
        p.setBrush(QColor("#E3E8EE"))
        p.drawRoundedRect(r, 5, 5)
        largura = r.width() * self._escala(self.valor)
        if largura > 0:
            cor = QColor(CANAL) if self.valor > self.limiar else QColor("#9FB3B6")
            p.setBrush(cor)
            p.drawRoundedRect(QRectF(0, 0, largura, r.height()), 5, 5)
        x = r.width() * self._escala(self.limiar)
        p.setBrush(QColor(TINTA))
        p.drawRect(QRectF(x - 1, 0, 2, r.height()))


# ---------------- Legendas flutuantes ----------------

class LegendaFlutuante(QWidget):
    """Faixa de legenda sempre por cima de tudo. Arraste para mover,
    use a rodinha do mouse para mudar o tamanho da letra."""

    def __init__(self, configuracoes: QSettings):
        super().__init__(None, Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.Tool)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setAttribute(Qt.WA_ShowWithoutActivating)
        self.configuracoes = configuracoes
        self.tamanho_fonte = int(configuracoes.value("legenda/tamanho", 26))
        self.original = ""
        self.traducao = ""
        self._arrastando = None
        self.setToolTip("Drag to move. Mouse wheel: font size.")

        self._sumir = QTimer(self, singleShot=True, interval=7000)
        self._sumir.timeout.connect(self._limpar)

        tela = QApplication.primaryScreen().availableGeometry()
        largura = int(tela.width() * 0.62)
        self.resize(largura, 120)
        posicao = configuracoes.value("legenda/posicao")
        if isinstance(posicao, QPoint):
            self.move(posicao)
        else:
            self.move(tela.x() + (tela.width() - largura) // 2,
                      tela.y() + int(tela.height() * 0.80))

    def mostrar_texto(self, traducao: str, original: str = ""):
        self.traducao, self.original = traducao, original
        self._ajustar_altura()
        self.update()
        self._sumir.start()

    def _limpar(self):
        self.traducao = self.original = ""
        self.update()

    def _fontes(self):
        principal = QFont(FONTE_TITULO, -1, QFont.DemiBold)
        principal.setPixelSize(self.tamanho_fonte)
        secundaria = QFont(FONTE_UI)
        secundaria.setPixelSize(max(12, int(self.tamanho_fonte * 0.55)))
        return principal, secundaria

    def _ajustar_altura(self):
        principal, secundaria = self._fontes()
        largura_texto = self.width() - 56
        m1, m2 = QFontMetrics(principal), QFontMetrics(secundaria)
        flags = Qt.TextWordWrap
        h_trad = m1.boundingRect(0, 0, largura_texto, 2000, flags, self.traducao or " ").height()
        h_orig = (m2.boundingRect(0, 0, largura_texto, 2000, flags, self.original).height() + 6
                  if self.original else 0)
        self.resize(self.width(), h_trad + h_orig + 36)

    def paintEvent(self, _):
        if not self.traducao:
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        principal, secundaria = self._fontes()

        caminho = QPainterPath()
        caminho.addRoundedRect(QRectF(self.rect()), 14, 14)
        p.fillPath(caminho, QColor(14, 22, 30, 214))
        # linha do "canal" à esquerda
        p.fillRect(QRectF(0, 18, 4, self.height() - 36), QColor(CANAL).lighter(140))

        area = self.rect().adjusted(28, 16, -28, -16)
        y = area.top()
        if self.original:
            p.setFont(secundaria)
            p.setPen(QColor(205, 214, 224, 200))
            r = p.boundingRect(area.left(), y, area.width(), 2000, Qt.TextWordWrap, self.original)
            p.drawText(r, Qt.TextWordWrap, self.original)
            y = r.bottom() + 6
        p.setFont(principal)
        p.setPen(QColor("#FFFFFF"))
        p.drawText(QRectF(area.left(), y, area.width(), area.bottom() - y + 4),
                   Qt.TextWordWrap, self.traducao)

    # mover e redimensionar
    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton:
            self._arrastando = e.globalPosition().toPoint() - self.frameGeometry().topLeft()

    def mouseMoveEvent(self, e):
        if self._arrastando is not None:
            self.move(e.globalPosition().toPoint() - self._arrastando)

    def mouseReleaseEvent(self, _):
        if self._arrastando is not None:
            self._arrastando = None
            self.configuracoes.setValue("legenda/posicao", self.pos())

    def wheelEvent(self, e):
        passo = 2 if e.angleDelta().y() > 0 else -2
        self.tamanho_fonte = max(14, min(56, self.tamanho_fonte + passo))
        self.configuracoes.setValue("legenda/tamanho", self.tamanho_fonte)
        self._ajustar_altura()
        self.update()


# ---------------- Janela principal ----------------

class JanelaPrincipal(QMainWindow):
    MAX_ITENS = 60

    def __init__(self, pipeline=None, cfg: Config = None):
        """pipeline=None (normal): o motor de IA roda em outro processo.
        pipeline=<Pipeline>: roda nesta mesma janela, em threads (usado nos testes)."""
        super().__init__()
        self.cfg = cfg or Config()
        self.configuracoes = QSettings("TradutorVoz", "TradutorVoz")
        self.cfg.falar_traducao = self.configuracoes.value("falar", True, type=bool)
        self.cfg.voz_zipvoice = self.configuracoes.value("voz", self.cfg.voz_zipvoice)
        self.cfg.remixar_fundo = self.configuracoes.value("remix", False, type=bool)
        self.cfg.modelo_separacao = self.configuracoes.value("separacao", self.cfg.modelo_separacao)
        self.cfg.volume_fundo = self.configuracoes.value(
            "volume_fundo", round(self.cfg.volume_fundo * 100), type=int) / 100

        self.ponte = Ponte()
        self.ponte.evento.connect(self._ao_evento)
        self.pipeline = pipeline
        self.motor = None
        if pipeline is None:
            self._criar_motor()
            # busca os eventos do motor ~30 vezes por segundo
            self._coletor = QTimer(self, interval=33)
            self._coletor.timeout.connect(self._coletar_eventos_do_motor)
            self._coletor.start()
        else:
            pipeline._ao_evento = lambda t, d: self.ponte.evento.emit(t, d)

        self.motor_caiu = False
        self.modelos_prontos = False
        self.rodando = False
        self.estado_texto = None
        self._ultimo_original = ""

        self.legenda = LegendaFlutuante(self.configuracoes)

        self.setWindowTitle("Voice Translator")
        self.setMinimumSize(480, 620)
        self.resize(540, 720)
        self._montar()
        self.setStyleSheet(ESTILO)
        self._preencher_dispositivos()
        self._atualizar_estado()

    # ---------- montagem ----------

    def _montar(self):
        raiz = QWidget(objectName="raiz")
        self.setCentralWidget(raiz)
        layout = QVBoxLayout(raiz)
        layout.setContentsMargins(20, 18, 20, 16)
        layout.setSpacing(12)

        topo = QHBoxLayout()
        self.titulo = QLabel("Voice Translator", objectName="titulo")
        self.estado = QLabel()
        topo.addWidget(self.titulo)
        topo.addStretch()
        topo.addWidget(self.estado)
        layout.addLayout(topo)

        painel = QFrame(objectName="painel")
        grade = QGridLayout(painel)
        grade.setContentsMargins(16, 14, 16, 14)
        grade.setHorizontalSpacing(10)
        grade.setVerticalSpacing(10)

        self.combo_fonte = QComboBox()
        self.combo_fonte.addItem("Computer audio", "pc")
        self.combo_fonte.addItem("Microphone", "microfone")
        self.combo_fonte.setToolTip("Computer audio: Zoom, Teams and Meet meetings, and videos.")
        self.combo_captura = QComboBox()
        self.combo_saida = QComboBox()
        self.botao_atualizar = QToolButton(text="Refresh")
        self.botao_atualizar.setToolTip("Search for sound devices again")

        grade.addWidget(QLabel("Translate audio from", objectName="rotulo"), 0, 0)
        grade.addWidget(self.combo_fonte, 0, 1, 1, 2)
        grade.addWidget(QLabel("Capture from", objectName="rotulo"), 1, 0)
        grade.addWidget(self.combo_captura, 1, 1)
        grade.addWidget(self.botao_atualizar, 1, 2)
        grade.addWidget(QLabel("Play translation on", objectName="rotulo"), 2, 0)
        grade.addWidget(self.combo_saida, 2, 1, 1, 2)
        self.combo_voz = QComboBox(enabled=False)   # filled when the engine has loaded
        self.combo_voz.setToolTip("ZipVoice reference voices: <name>.wav + <name>.txt in "
                                  "%LOCALAPPDATA%\\tradutor_voz\\zipvoice\\vozes")
        grade.addWidget(QLabel("Voice", objectName="rotulo"), 3, 0)
        grade.addWidget(self.combo_voz, 3, 1, 1, 2)
        grade.setColumnStretch(1, 1)

        opcoes = QHBoxLayout()
        self.check_falar = QCheckBox("Speak translation")
        self.check_falar.setChecked(self.cfg.falar_traducao)
        self.check_legendas = QCheckBox("On-screen subtitles")
        self.check_legendas.setChecked(self.configuracoes.value("legendas", True, type=bool))
        opcoes.addWidget(self.check_falar)
        opcoes.addSpacing(16)
        opcoes.addWidget(self.check_legendas)
        opcoes.addStretch()
        grade.addLayout(opcoes, 4, 0, 1, 3)

        fundo = QHBoxLayout()
        self.check_remix = QCheckBox("Remix background")
        self.check_remix.setChecked(self.cfg.remixar_fundo)
        self.check_remix.setToolTip(
            "Removes the original voice and plays the background with the translation "
            "(about 3-4 s behind the picture). Play the video on another device, e.g. "
            "Line 1 (Virtual Audio Cable). Applies at the next Start.")
        self.combo_separacao = QComboBox()
        self.combo_separacao.addItem("UVR-MDX (quality)", "uvr")
        self.combo_separacao.addItem("Spleeter (fast)", "spleeter")
        self.combo_separacao.setCurrentIndex(
            max(0, self.combo_separacao.findData(self.cfg.modelo_separacao)))
        self.combo_separacao.setToolTip("Separation model (CPU). Applies at the next Start.")
        self.slider_fundo = QSlider(Qt.Horizontal, minimum=0, maximum=100)
        self.slider_fundo.setValue(round(self.cfg.volume_fundo * 100))
        self.slider_fundo.setToolTip("Background volume")
        fundo.addWidget(self.check_remix)
        fundo.addWidget(self.combo_separacao)
        fundo.addWidget(self.slider_fundo, 1)
        grade.addWidget(QLabel("Background", objectName="rotulo"), 5, 0)
        grade.addLayout(fundo, 5, 1, 1, 2)

        self.alerta = QLabel(objectName="alerta", wordWrap=True)
        self.alerta.hide()
        grade.addWidget(self.alerta, 6, 0, 1, 3)

        self.medidor = MedidorSinal()
        grade.addWidget(self.medidor, 7, 0, 1, 3)
        layout.addWidget(painel)

        self.botao = QPushButton(objectName="principal")
        self.botao.setCursor(Qt.PointingHandCursor)
        layout.addWidget(self.botao)

        self.transcricao = QTextBrowser()
        self.transcricao.setOpenLinks(False)
        layout.addWidget(self.transcricao, 1)

        self.rodape = QLabel(objectName="rodape", wordWrap=True)
        layout.addWidget(self.rodape)

        # conexões
        self.combo_fonte.currentIndexChanged.connect(self._ao_mudar_fonte)
        self.combo_captura.currentIndexChanged.connect(self._verificar_eco)
        self.combo_saida.currentIndexChanged.connect(self._verificar_eco)
        self.botao_atualizar.clicked.connect(self._preencher_dispositivos)
        self.combo_voz.currentIndexChanged.connect(self._ao_mudar_voz)
        self.check_falar.toggled.connect(self._ao_mudar_falar)
        self.check_legendas.toggled.connect(self._ao_mudar_legendas)
        self.check_remix.toggled.connect(self._ao_mudar_remix)
        self.combo_separacao.currentIndexChanged.connect(self._ao_mudar_separacao)
        self.slider_fundo.valueChanged.connect(self._ao_mudar_volume_fundo)
        self.botao.clicked.connect(self._iniciar_ou_parar)

        self._mostrar_vazio()

    # ---------- dispositivos ----------

    def _preencher_dispositivos(self):
        fonte_salva = self.configuracoes.value("fonte", "pc")
        indice = self.combo_fonte.findData(fonte_salva)
        self.combo_fonte.blockSignals(True)
        self.combo_fonte.setCurrentIndex(max(0, indice))
        self.combo_fonte.blockSignals(False)
        self._preencher_captura()

        from tradutor_voz import captura as cap
        self.combo_saida.blockSignals(True)
        self.combo_saida.clear()
        self.combo_saida.addItem("Windows default", None)
        try:
            for nome in cap.listar_saidas_reproducao():
                self.combo_saida.addItem(nome, nome)
        except Exception as erro:
            self._alertar(f"Could not list sound outputs ({type(erro).__name__}).")
        salvo = self.configuracoes.value("saida")
        i = self.combo_saida.findData(salvo) if salvo else 0
        self.combo_saida.setCurrentIndex(max(0, i))
        self.combo_saida.blockSignals(False)
        self._verificar_eco()

    def _preencher_captura(self):
        from tradutor_voz import captura as cap
        fonte = self.combo_fonte.currentData()
        self.combo_captura.blockSignals(True)
        self.combo_captura.clear()
        try:
            if fonte == "pc":
                itens, padrao = cap.listar_saidas_captura()
                for i, nome in itens:
                    rotulo = f"{nome}  (default)" if i == padrao else nome
                    self.combo_captura.addItem(rotulo, nome)
                    self.combo_captura.setItemData(self.combo_captura.count() - 1, nome,
                                                   Qt.ToolTipRole)
                salvo = self.configuracoes.value("captura_pc")
            else:
                itens, padrao = cap.listar_microfones()
                for i, nome in itens:
                    rotulo = f"{nome}  (default)" if i == padrao else nome
                    self.combo_captura.addItem(rotulo, i)
                salvo = self.configuracoes.value("captura_microfone", type=int)
            i = self.combo_captura.findData(salvo) if salvo is not None else -1
            if i < 0:
                i = next((k for k, (j, _) in enumerate(itens) if j == padrao), 0)
            self.combo_captura.setCurrentIndex(i)
        except Exception as erro:
            self._alertar(f"Could not list devices ({type(erro).__name__}: {erro}).")
        self.combo_captura.blockSignals(False)

    def _ao_mudar_fonte(self):
        self.configuracoes.setValue("fonte", self.combo_fonte.currentData())
        self._preencher_captura()
        self._verificar_eco()

    def _verificar_eco(self):
        remix = self.check_remix.isChecked()
        if self.combo_fonte.currentData() != "pc" or not (self.check_falar.isChecked() or remix):
            self.alerta.hide()
            return
        captura = self.combo_captura.currentData() or ""
        saida = self.combo_saida.currentData() if self.check_falar.isChecked() else None
        if saida is None:
            try:
                from tradutor_voz import captura as cap
                saida = cap.nome_saida_padrao()
            except Exception:
                saida = ""
        if nomes_parecidos(captura, saida):
            self._alertar(ALERTA_REMIX if remix else ALERTA_ECO)
        else:
            self.alerta.hide()

    def _alertar(self, texto: str):
        self.alerta.setText(texto)
        # o QLabel com quebra de linha não ganha altura sozinho dentro da grade:
        # pergunta a ele quanto precisa na largura disponível (já com o estilo aplicado)
        self.alerta.ensurePolished()
        largura = max(200, self.alerta.parentWidget().width() - 34)
        self.alerta.setFixedHeight(self.alerta.heightForWidth(largura) + 8)
        self.alerta.show()

    def resizeEvent(self, evento):
        super().resizeEvent(evento)
        # isHidden (e não isVisible): também recalcula antes de a janela aparecer
        if not self.alerta.isHidden():
            self._alertar(self.alerta.text())

    # ---------- opções ----------

    def _ao_mudar_falar(self, ligado: bool):
        self.cfg.falar_traducao = ligado
        if self.motor is not None:
            self.motor.definir("falar_traducao", ligado)   # vale na hora, mesmo rodando
        self.configuracoes.setValue("falar", ligado)
        self.combo_saida.setEnabled(ligado and not self.rodando)
        self._verificar_eco()

    def _preencher_vozes(self, vozes: list):
        self.combo_voz.blockSignals(True)
        self.combo_voz.clear()
        for nome in vozes:
            self.combo_voz.addItem(nome, nome)
        self.combo_voz.setCurrentIndex(max(0, self.combo_voz.findData(self.cfg.voz_zipvoice)))
        self.combo_voz.blockSignals(False)
        self.combo_voz.setEnabled(bool(vozes))

    def _ao_mudar_voz(self):
        nome = self.combo_voz.currentData()
        if nome is None:
            return
        self.cfg.voz_zipvoice = nome
        if self.motor is not None:
            self.motor.definir("voz_zipvoice", nome)   # next sentence, even while running
        self.configuracoes.setValue("voz", nome)

    def _ao_mudar_legendas(self, ligado: bool):
        self.configuracoes.setValue("legendas", ligado)
        if ligado and self.rodando:
            self.legenda.show()
        else:
            self.legenda.hide()

    def _ao_mudar_remix(self, ligado: bool):
        self.cfg.remixar_fundo = ligado
        if self.motor is not None:
            self.motor.definir("remixar_fundo", ligado)   # next Start
        self.configuracoes.setValue("remix", ligado)
        self._verificar_eco()

    def _ao_mudar_separacao(self):
        nome = self.combo_separacao.currentData()
        self.cfg.modelo_separacao = nome
        if self.motor is not None:
            self.motor.definir("modelo_separacao", nome)  # next Start
        self.configuracoes.setValue("separacao", nome)

    def _ao_mudar_volume_fundo(self, valor: int):
        self.cfg.volume_fundo = valor / 100
        if self.motor is not None:
            self.motor.definir("volume_fundo", valor / 100)   # live, even while running
        self.configuracoes.setValue("volume_fundo", valor)

    # ---------- iniciar / parar ----------

    # ---------- motor de IA (processo separado) ----------

    def _criar_motor(self):
        from tradutor_voz.processo import MotorEmProcesso
        self.motor = MotorEmProcesso(self.cfg)

    def _coletar_eventos_do_motor(self):
        if self.motor is None:
            return
        for tipo, dados in self.motor.coletar_eventos():
            self._ao_evento(tipo, dados)

    def carregar_modelos(self):
        self.estado_texto = "Loading models"
        self._atualizar_estado()
        if self.motor is not None:
            self.motor.carregar()          # o outro processo avisa com "carregado"
        else:
            threading.Thread(target=self._carregar_em_segundo_plano, daemon=True).start()

    def _carregar_em_segundo_plano(self):
        try:
            self.pipeline.carregar()
        except Exception as erro:
            self.ponte.evento.emit("erro", {"mensagem": f"Failed to load models: "
                                                        f"{type(erro).__name__}: {erro}"})

    def _reiniciar_motor(self):
        self.motor_caiu = False
        self.modelos_prontos = False
        self.rodando = False
        self._criar_motor()
        self.carregar_modelos()

    def _iniciar_ou_parar(self):
        if self.motor_caiu:
            self._reiniciar_motor()
            return
        self.botao.setEnabled(False)
        if self.rodando:
            self.estado_texto = "Stopping"
            self._atualizar_estado()
            if self.motor is not None:
                self.motor.parar()
            else:
                threading.Thread(target=self.pipeline.parar, daemon=True).start()
            return

        fonte = self.combo_fonte.currentData()
        dispositivo = self.combo_captura.currentData()
        saida = self.combo_saida.currentData() if self.check_falar.isChecked() else None
        if dispositivo is None:
            self._alertar("Choose where to capture audio from.")
            self.botao.setEnabled(True)
            return
        chave = "captura_pc" if fonte == "pc" else "captura_microfone"
        self.configuracoes.setValue(chave, dispositivo)
        self.configuracoes.setValue("saida", saida)

        self.estado_texto = ("Calibrating microphone, stay silent" if fonte == "microfone"
                             else "Starting")
        self._atualizar_estado()

        if self.motor is not None:
            self.motor.iniciar(fonte, dispositivo, saida)
            return

        def iniciar():
            try:
                self.pipeline.iniciar(fonte, dispositivo, saida)
            except Exception as erro:
                self.ponte.evento.emit("erro", {"mensagem": f"Could not start: "
                                                            f"{type(erro).__name__}: {erro}"})
        threading.Thread(target=iniciar, daemon=True).start()

    # ---------- eventos do pipeline ----------

    def _ao_evento(self, tipo: str, d: dict):
        # Também mostra o andamento no terminal (ajuda a diagnosticar problemas)
        if tipo in ("status", "aviso", "erro"):
            print(f"[{ROTULOS_TERMINAL[tipo]}] {d['mensagem']}", flush=True)
        elif tipo == "carregado":
            print(f"[ready] Recognition: {d['whisper']} | Translation: {d['traducao']} "
                  f"| Voice: {d['voz']}", flush=True)
        elif tipo in ("iniciado", "parado"):
            print(f"[{ROTULOS_TERMINAL[tipo]}]", flush=True)

        if tipo == "nivel":
            self.medidor.atualizar(d["valor"], d["limiar"])
        elif tipo == "status":
            self.estado_texto = d["mensagem"].rstrip(".")
            self._atualizar_estado()
        elif tipo == "carregado":
            self.modelos_prontos = True
            self.estado_texto = None
            self._preencher_vozes(d.get("vozes", []))
            self.rodape.setText(f"Recognition: {d['whisper']}      Translation: {d['traducao']}"
                                f"      Voice: {d['voz']}")
            self._atualizar_estado()
        elif tipo == "iniciado":
            self.rodando = True
            self.estado_texto = None
            self._limpar_vazio()
            if self.check_legendas.isChecked():
                self.legenda.show()
            self._atualizar_estado()
        elif tipo == "parado":
            self.rodando = False
            self.estado_texto = None
            self.medidor.zerar()
            self.legenda.hide()
            self._atualizar_estado()
        elif tipo == "erro":
            if self.rodando:
                if self.motor is not None:
                    self.motor.parar()
                else:
                    threading.Thread(target=self.pipeline.parar, daemon=True).start()
            else:
                self.estado_texto = None
                self._atualizar_estado()
            QMessageBox.warning(self, "Voice Translator", d["mensagem"])
        elif tipo == "motor_caiu":
            print(f"[error] {d['mensagem']}", flush=True)
            self.motor_caiu = True
            self.rodando = False
            self.modelos_prontos = False
            self.estado_texto = None
            self.medidor.zerar()
            self.legenda.hide()
            self._atualizar_estado()
            self._adicionar_nota(d["mensagem"])
        elif tipo in ("aviso", "sem_som"):
            self._adicionar_nota(d["mensagem"].lstrip("⚠️⏸️ "))
        elif tipo == "som":
            # o som chegou: some com avisos antigos, menos o de eco (que continua valendo)
            if self.alerta.text() not in (ALERTA_ECO, ALERTA_REMIX):
                self.alerta.hide()
        elif tipo == "original":
            self._ultimo_original = d["texto"]
            idioma = nome_idioma(d["idioma"])
            confianca = "language kept" if d["mantido"] else f"{d['confianca']:.0%}"
            if d.get("partes", 1) > 1:
                confianca += f", {d['partes']} segments merged"
            self._adicionar(
                f'<div style="margin-top:10px; color:{SECUNDARIO}; font-size:12px;">'
                f'{idioma}, {confianca}</div>'
                f'<div style="color:{SECUNDARIO};">{html.escape(d["texto"])}</div>')
        elif tipo == "traducao":
            self._adicionar(f'<div style="color:{TINTA}; font-size:16px; font-weight:600;">'
                            f'{html.escape(d["texto"])}</div>')
            if self.check_legendas.isChecked():
                self.legenda.mostrar_texto(d["texto"], d.get("original", ""))
        elif tipo == "ignorado" and d["motivo"] == "mesmo_idioma":
            self._adicionar(f'<div style="color:{SECUNDARIO}; font-size:12px;">'
                            'Already in your language.</div>')
        elif tipo == "latencia":
            self._adicionar(f'<div style="color:{SECUNDARIO}; font-size:12px;">'
                            f'Heard {d["total"]:.1f} s after speech</div>')

    # ---------- transcrição ----------

    def _mostrar_vazio(self):
        self.transcricao.setHtml(
            f'<div style="color:{SECUNDARIO}; margin:16px 8px; line-height:140%;">'
            'Speech and translations appear here.<br>'
            'Choose the audio source and click <b>Start translation</b>.</div>')
        self._vazio = True

    def _limpar_vazio(self):
        if getattr(self, "_vazio", False):
            self.transcricao.clear()
            # mantém só as últimas linhas (o documento não cresce para sempre)
            self.transcricao.document().setMaximumBlockCount(self.MAX_ITENS * 6)
            self._vazio = False

    def _adicionar(self, trecho_html: str):
        """Acrescenta só o trecho novo (em vez de redesenhar o histórico todo)."""
        self._limpar_vazio()
        self.transcricao.append(trecho_html)
        barra = self.transcricao.verticalScrollBar()
        barra.setValue(barra.maximum())

    def _adicionar_nota(self, texto: str):
        self._adicionar(f'<div style="color:{ALERTA_TEXTO}; font-size:12px; margin-top:8px;">'
                        f'{html.escape(texto)}</div>')

    # ---------- estado visual ----------

    def _atualizar_estado(self):
        texto_estado = getattr(self, "estado_texto", None)
        if texto_estado:
            self.estado.setText(f'<span style="color:{SECUNDARIO};">{html.escape(texto_estado)}…</span>')
        elif self.rodando:
            self.estado.setText(f'<span style="color:{AO_VIVO}; font-weight:600;">● Live</span>')
        elif self.modelos_prontos:
            self.estado.setText(f'<span style="color:{CANAL_ESCURO};">Ready</span>')
        else:
            self.estado.setText(f'<span style="color:{SECUNDARIO};">Loading models…</span>')

        ocupado = bool(texto_estado)
        if getattr(self, "motor_caiu", False):
            self.estado.setText(f'<span style="color:{AO_VIVO};">Engine stopped</span>')
            self.botao.setText("Restart engine")
            self.botao.setProperty("aoVivo", False)
            self.botao.setEnabled(True)
        else:
            self.botao.setText("Stop translation" if self.rodando else "Start translation")
            self.botao.setProperty("aoVivo", self.rodando)
            self.botao.setEnabled(self.modelos_prontos and not ocupado)
        self.botao.style().unpolish(self.botao)
        self.botao.style().polish(self.botao)

        travado = self.rodando or ocupado
        for w in (self.combo_fonte, self.combo_captura, self.botao_atualizar):
            w.setEnabled(not travado)
        self.combo_saida.setEnabled(not travado and self.check_falar.isChecked())

    def closeEvent(self, evento):
        self.legenda.close()
        if self.motor is not None:
            self.motor.encerrar()
        elif self.rodando:
            self.pipeline.parar()
        super().closeEvent(evento)


def main():
    app = QApplication(sys.argv)
    app.setApplicationName("Voice Translator")
    app.setApplicationVersion(__version__)
    janela = JanelaPrincipal()
    janela.show()
    janela.carregar_modelos()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
