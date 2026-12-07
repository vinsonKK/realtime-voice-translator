"""Todas as configurações do tradutor num só lugar.

Para mudar um padrão, edite o valor aqui (ou crie um Config(...) com os
valores que quiser e passe para o Pipeline).
"""

import os
from dataclasses import dataclass, field


@dataclass
class Config:
    # ---------------- Idioma ----------------
    idioma_destino: str = "zh"                 # target language (Simplified Chinese)

    # ---------------- Tradução ----------------
    motor_traducao: str = "hymt"               # "hymt" (Hy-MT3, GPU) | "local" (NLLB) | "internet"
    modelo_hymt: str = "tencent/Hy-MT3-1.8B-GGUF"
    arquivo_hymt: str = "Hy-MT3-1.8B-Q8_0.gguf"
    modelo_traducao: str = "JustFrederik/nllb-200-distilled-600M-ct2-float16"
    traduzir_para_pt_br: bool = True           # troca construções de Portugal por brasileiras
    pausa_google_seg: float = 60               # deixa o Google de lado após um bloqueio

    # ---------------- Voz ----------------
    falar_traducao: bool = True                # False = só legendas, sem voz
    motor_voz: str = "zipvoice"                # "zipvoice" (GPU) | "piper" (local, rápido) | "edge" (internet)
    voz_zipvoice: str = "news-female"          # <name>.wav + <name>.txt in .../tradutor_voz/zipvoice/vozes
    voz_piper: str = "zh_CN-huayan-medium"     # must match idioma_destino; pt: "pt_BR-faber-medium"
    velocidade_piper: float = 0.87             # menor = mais rápido (1.0 = normal)
    velocidade_piper_atrasado: float = 0.70    # quando há traduções acumuladas
    voz_edge: str = "zh-CN-XiaoxiaoNeural"     # pt: "pt-BR-FranciscaNeural"
    velocidade_edge: str = "+15%"
    velocidade_edge_atrasado: str = "+45%"

    # ---------------- Background remix ----------------
    remixar_fundo: bool = False                # PC audio only; video must play on another device (e.g. Line 1)
    modelo_separacao: str = "uvr"              # "uvr" (UVR-MDX, quality) | "spleeter" (fast)
    volume_fundo: float = 0.8                  # background volume, 0..1 (applies live)
    taxa_fundo: int = 44100                    # separation models work at 44.1 kHz stereo
    bloco_separacao_seg: float = 2.0           # background delay ~ block + overlap + processing
    sobreposicao_separacao_seg: float = 0.5    # crossfade between separated blocks
    # UVR costs a fixed ~1.9 s per window on 4 threads (too close to the 2 s block),
    # ~1.25 s on 8 threads
    threads_separacao: int = field(default_factory=lambda: min(8, os.cpu_count() or 4))

    # ---------------- Reconhecimento de fala (Whisper) ----------------
    usar_gpu: bool = True                      # False = simula um PC sem NVIDIA
    modelo_whisper: str = "auto"               # "auto" usa as duas linhas abaixo
    modelo_whisper_gpu: str = "small"          # "large-v3-turbo" = melhor qualidade
    modelo_whisper_cpu: str = "base"           # leve, para rodar no processador
    threads_cpu: int = field(default_factory=lambda: min(8, os.cpu_count() or 4))
    usar_contexto: bool = True                 # passa a frase anterior ao Whisper
    confianca_minima: float = 0.7              # confiança mínima na detecção de idioma
    manter_idioma_seg: float = 30              # em dúvida, mantém o idioma dos últimos X s
    juntar_frases: bool = True                 # junta trechos cortados no meio da frase
    espera_fim_frase: float = 1.2              # quanto esperar pela continuação (s)
    max_caracteres_juntar: int = 320           # acima disso, traduz mesmo sem o final

    # ---------------- Áudio e separação de frases ----------------
    taxa_amostragem: int = 16000               # o Whisper trabalha com 16 kHz
    bloco_seg: float = 0.1                     # tamanho de cada pedaço lido
    silencio_para_fim: float = 0.5             # silêncio que indica fim da frase
    duracao_minima: float = 0.5                # ignora sons mais curtos que isso
    fala_minima: float = 0.3                   # mínimo de fala real (ignora cliques/estalos)
    duracao_maxima: float = 8.0                # falas longas são cortadas nesse tempo
    janela_corte_seg: float = 3.0              # procura a pausa mais natural nos últimos X s
    multiplicador_limiar: float = 3.0          # microfone: maior = precisa falar mais alto
    limiar_pc: float = 0.006                   # áudio do PC: volume mínimo considerado fala
    aviso_sem_som_seg: float = 15              # avisa se nenhum som chegar nesse tempo

    @property
    def tamanho_bloco(self) -> int:
        return int(self.taxa_amostragem * self.bloco_seg)
