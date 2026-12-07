"""Tradutor de voz em tempo real: versão de terminal.

Uso:
    python app_terminal.py                      (pergunta tudo)
    python app_terminal.py --fonte pc --captura 1 --saida 0
    python app_terminal.py --sem-voz            (só texto)
    python app_terminal.py --sem-gpu            (simula um PC sem NVIDIA)
"""

import argparse
import sys
import threading

from tradutor_voz import __version__
from tradutor_voz.config import Config
from tradutor_voz.idiomas import nome_idioma
from tradutor_voz.pipeline import Pipeline

try:
    sys.stdout.reconfigure(encoding="utf-8")   # acentos/emojis no console do Windows
except Exception:
    pass

_trava = threading.Lock()


def log(mensagem: str = ""):
    with _trava:
        print(mensagem, flush=True)


def perguntar_numero(texto, validos, padrao):
    while True:
        resposta = input(texto).strip()
        if resposta == "" and padrao is not None:
            return padrao
        if resposta.isdigit() and int(resposta) in validos:
            return int(resposta)
        print("❌ Invalid number, try again.")


def mostrar_evento(tipo: str, d: dict):
    if tipo in ("status",):
        log(f"⏳ {d['mensagem']}")
    elif tipo == "aviso":
        log(f"   ⚠️ {d['mensagem'].lstrip('⚠️ ')}")
    elif tipo == "erro":
        log(f"❌ {d['mensagem']}")
    elif tipo == "carregado":
        log(f"✅ Whisper: {d['whisper']} | Translation: {d['traducao']} | Voice: {d['voz']}\n")
    elif tipo == "iniciado":
        if d["eco"]:
            log("⚠️  Capture and translation on the SAME device: audio is ignored while the\n"
                "   translation plays. To avoid missing anything, send the meeting to another output.")
        log("👂 Ready! Ctrl+C to quit.\n")
    elif tipo == "som":
        log("🔊 Audio detected! Capture is working.\n")
    elif tipo == "sem_som":
        log(f"🔇 {d['mensagem']}\n")
    elif tipo == "original":
        rotulo = "kept" if d["mantido"] else f"{d['confianca']:.0%}"
        if d.get("partes", 1) > 1:
            rotulo += f" - {d['partes']} segments merged"
        log(f"🌐 [{nome_idioma(d['idioma'])} - {rotulo}] {d['texto']}")
    elif tipo == "ignorado":
        motivos = {"alucinacao": "👻 Ignored (Whisper hallucination)",
                   "confianca": "🤔 Ignored (uncertain language)",
                   "mesmo_idioma": "   (already in your language)"}
        if d["motivo"] == "mesmo_idioma":
            log(f"{motivos['mesmo_idioma']}\n")
        else:
            log(f"{motivos[d['motivo']]}: {d['texto']}\n")
    elif tipo == "traducao":
        log(f"➡️ {d['texto']}")
    elif tipo == "metricas":
        log(f"   📊 Queue {d['fila']:.1f}s | Whisper {d['whisper']:.1f}s | "
            f"Translation {d['traducao']:.1f}s | Voice {d['voz']:.1f}s"
            + (" | ⏩ speeding up" if d["atrasado"] else ""))
    elif tipo == "latencia":
        aviso = (f" (waited {d['espera']:.1f}s for the previous one)"
                 if d["espera"] > 0.3 else "")
        log(f"   ⏱️ {d['total']:.1f}s until the translation was heard{aviso}\n")


def main():
    parser = argparse.ArgumentParser(description="Real-time voice translator")
    parser.add_argument("--fonte", choices=["pc", "microfone"])
    parser.add_argument("--captura", type=int, help="output number (pc) or microphone number")
    parser.add_argument("--saida", type=int, help="output number where the translation plays")
    parser.add_argument("--sem-voz", action="store_true", help="text only, no voice")
    parser.add_argument("--sem-gpu", action="store_true", help="simulate a PC without NVIDIA")
    parser.add_argument("--remixar", action="store_true",
                        help="remove the original voice and play the background with the "
                             "translation (computer audio; video on another device, e.g. Line 1)")
    parser.add_argument("--separacao", choices=["uvr", "spleeter"], default="uvr",
                        help="background separation model: uvr (quality) or spleeter (fast)")
    args = parser.parse_args()

    from tradutor_voz import captura as cap

    cfg = Config(falar_traducao=not args.sem_voz, usar_gpu=not args.sem_gpu,
                 remixar_fundo=args.remixar, modelo_separacao=args.separacao)

    print("=" * 55)
    print(f"   🌎 REAL-TIME VOICE TRANSLATOR - v{__version__}")
    print("=" * 55)

    # Fonte
    fonte = args.fonte
    if fonte is None:
        print("🔊 What do you want to translate?")
        print("   [1] Computer audio  (Zoom/Teams/Meet meetings, videos, etc.)")
        print("   [2] Microphone      (room sound)")
        fonte = "pc" if perguntar_numero("\nType 1 or 2 (Enter = 1): ", [1, 2], 1) == 1 \
            else "microfone"

    # Dispositivo de captura
    if fonte == "pc":
        saidas, padrao = cap.listar_saidas_captura()
        escolha = args.captura
        if escolha is None:
            print("\n💻 Which sound output should be captured?")
            for i, nome in saidas:
                print(f"   [{i}] {nome}" + ("  ← Windows default" if i == padrao else ""))
            escolha = perguntar_numero("\nType the number (Enter = default): ",
                                       [i for i, _ in saidas], padrao)
        dispositivo = dict(saidas)[escolha]
        descricao = dispositivo
    else:
        microfones, padrao = cap.listar_microfones()
        escolha = args.captura
        if escolha is None:
            print("\n🎤 Microphones found:")
            for i, nome in microfones:
                print(f"   [{i}] {nome}" + ("  ← Windows default" if i == padrao else ""))
            escolha = perguntar_numero("\nType the number (Enter = default): ",
                                       [i for i, _ in microfones], padrao)
        dispositivo = escolha
        descricao = cap.nome_microfone(escolha)

    # Saída da tradução
    saida_traducao = None
    if cfg.falar_traducao:
        nomes = cap.listar_saidas_reproducao()
        escolha = args.saida
        if escolha is None:
            print("\n🎧 Where do you want to HEAR the translation?")
            for i, nome in enumerate(nomes):
                print(f"   [{i}] {nome}")
            escolha = perguntar_numero("\nType the number (Enter = Windows default): ",
                                       range(len(nomes)), -1)
        saida_traducao = None if escolha == -1 else nomes[escolha]

    print(f"\n{'💻' if fonte == 'pc' else '🎤'} Capturing:      {descricao}")
    print(f"🎧 Translation on: {saida_traducao or 'Windows default'}")
    print(f"🗣️  Translating to: {nome_idioma(cfg.idioma_destino)}\n")
    if cfg.remixar_fundo:
        print(f"🎚️  Background remix: on ({cfg.modelo_separacao})\n")

    pipeline = Pipeline(cfg, ao_evento=mostrar_evento)
    pipeline.carregar()
    try:
        pipeline.iniciar(fonte, dispositivo, saida_traducao)
    except ValueError as erro:
        print(f"❌ {erro}")
        return

    parado = threading.Event()
    try:
        while pipeline.rodando:
            parado.wait(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        pipeline.parar()
        print("\n👋 Stopped.")


if __name__ == "__main__":
    main()
