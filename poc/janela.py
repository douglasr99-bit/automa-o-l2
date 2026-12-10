"""Etapa 1A: localizar a janela do jogo, focar, salvar print e (opcional) fazer login.

Uso (no Windows, em um terminal aberto como ADMINISTRADOR):
    python janela.py                     # só localiza e imprime a janela do jogo
    python janela.py --abrir             # abre o jogo se não estiver aberto e espera a janela
    python janela.py --print             # salva a área cliente em PNG (pasta prints/)
    python janela.py --criar-template    # na tela de login: recorta o botão "Entrar" em PNG
    python janela.py --abrir --login     # abre, espera a tela de login e entra
    python janela.py --tecla f1          # foca a janela e envia uma tecla de teste

Credenciais do --login: variáveis de ambiente L2_USUARIO e L2_SENHA; se faltarem,
o script pergunta no terminal (a senha não aparece). Nunca escreva a senha no código.

Dependências: pip install pywin32 psutil mss pydirectinput opencv-python numpy
"""

import argparse
import ctypes
import getpass
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import mss
import mss.tools
import numpy as np
import psutil
import pydirectinput
import win32api
import win32con
import win32gui
import win32process

MSS = getattr(mss, "MSS", None) or mss.mss  # mss 10 renomeou mss.mss -> mss.MSS

# --- Configuração --------------------------------------------------------------
# Mova a pasta do jogo para fora do OneDrive (ex.: C:\Games\L2 Eirin) e ajuste aqui,
# ou defina a variável de ambiente L2_EXE.
CAMINHO_EXE = os.environ.get(
    "L2_EXE", r"C:\Users\dougl\OneDrive\Área de Trabalho\L2 Eirin\system\l2.exe"
)
NOMES_PROCESSO = {"l2.bin"}
CLASSES_IGNORADAS = {"ActiveAnticheatUpdaterWindow"}  # janelinha 301x301 do updater
CLASSE_JANELA = "l2UnrealWWindowsViewportWindow"  # classe da janela do jogo (confirmada)
TAMANHO_ESPERADO = (1356, 695)  # área cliente
TAMANHO_MINIMO = (800, 600)  # menor que isso não é a janela do jogo (splash, updater...)

PASTA = Path(__file__).resolve().parent
PASTA_PRINTS = PASTA / "prints"
TEMPLATE_ENTRAR = PASTA / "templates" / "login_entrar.png"

# Coordenadas RELATIVAS À ÁREA CLIENTE (1356x695), medidas no print da tela de login.
# Se mudar o tamanho da janela, refaça estas medidas.
ROI_BOTAO_ENTRAR = (572, 432, 100, 30)  # x, y, largura, altura (usado no --criar-template)
PONTO_CAMPO_LOGIN = (676, 386)
PONTO_CAMPO_SENHA = (676, 413)
LIMIAR_TEMPLATE = 0.9

pydirectinput.PAUSE = 0.05  # pausa após cada evento de entrada


# --- Sistema -------------------------------------------------------------------
def exigir_admin():
    """O l2.exe roda elevado; sem admin, o Windows bloqueia abrir, focar e enviar teclas."""
    try:
        admin = bool(ctypes.windll.shell32.IsUserAnAdmin())
    except (AttributeError, OSError):
        admin = False
    if not admin:
        sys.exit("Rode este script como administrador (o jogo roda elevado e "
                 "bloqueia foco e teclas de processos comuns).")


def tornar_dpi_aware():
    """Sem isso, com escala do Windows != 100%, as coordenadas saem erradas."""
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)  # per-monitor
    except (AttributeError, OSError):
        ctypes.windll.user32.SetProcessDPIAware()


def nome_processo(pid):
    try:
        return psutil.Process(pid).name()
    except psutil.Error:
        return "?"


# --- Janela --------------------------------------------------------------------
def listar_janelas_processo(pid_lancado=None):
    """Todas as janelas visíveis do processo do jogo (inclusive splash/updater)."""
    encontradas = []

    def handler(hwnd, _):
        if not win32gui.IsWindowVisible(hwnd):
            return
        _, pid = win32process.GetWindowThreadProcessId(hwnd)
        nome = nome_processo(pid)
        if pid != pid_lancado and nome.lower() not in NOMES_PROCESSO:
            return
        _, _, w, h = win32gui.GetClientRect(hwnd)
        encontradas.append(
            {"hwnd": hwnd, "pid": pid, "processo": nome,
             "classe": win32gui.GetClassName(hwnd),
             "titulo": win32gui.GetWindowText(hwnd), "tamanho": (w, h)}
        )

    win32gui.EnumWindows(handler, None)
    return encontradas


def eh_janela_principal(j):
    if j["classe"] in CLASSES_IGNORADAS:
        return False
    if CLASSE_JANELA and j["classe"] != CLASSE_JANELA:
        return False
    w, h = j["tamanho"]
    return w >= TAMANHO_MINIMO[0] and h >= TAMANHO_MINIMO[1]


def esperar_janela_principal(pid_lancado=None, timeout=90.0):
    """Espera a janela do jogo propriamente dita, ignorando o updater do anti-cheat."""
    limite = time.monotonic() + timeout
    vistas = set()
    while True:
        janelas = listar_janelas_processo(pid_lancado)
        for j in janelas:  # mostra cada janela nova uma vez, para diagnóstico
            chave = (j["hwnd"], j["classe"], j["tamanho"])
            if chave not in vistas:
                vistas.add(chave)
                print(f"  janela: classe={j['classe']!r} titulo={j['titulo']!r} "
                      f"cliente={j['tamanho']}")
        principais = [j for j in janelas if eh_janela_principal(j)]
        if principais or time.monotonic() >= limite:
            return principais
        time.sleep(1)


def abrir_jogo():
    exe = Path(CAMINHO_EXE)
    if not exe.exists():
        sys.exit(f"Executável não encontrado: {exe}")
    try:
        # cwd = pasta system: o cliente procura os .ini e pacotes a partir dela
        proc = subprocess.Popen([str(exe)], cwd=str(exe.parent))
    except OSError as e:
        if getattr(e, "winerror", None) == 740:
            sys.exit("O jogo exige administrador: rode este script como administrador.")
        raise
    print(f"Jogo iniciado (pid {proc.pid})")
    return proc.pid


def focar(hwnd):
    """Traz a janela para frente sem mudar o tamanho dela. Devolve True se conseguiu."""
    if win32gui.IsIconic(hwnd):  # só restaura se estiver minimizada
        win32gui.ShowWindow(hwnd, win32con.SW_RESTORE)
        time.sleep(0.3)
    # O Windows bloqueia SetForegroundWindow de processos em segundo plano;
    # um toque na tecla Alt antes costuma liberar.
    win32api.keybd_event(win32con.VK_MENU, 0, 0, 0)
    try:
        win32gui.SetForegroundWindow(hwnd)
    except win32gui.error as e:
        print(f"SetForegroundWindow falhou: {e}")
    finally:
        win32api.keybd_event(win32con.VK_MENU, 0, win32con.KEYEVENTF_KEYUP, 0)
    time.sleep(0.2)
    return win32gui.GetForegroundWindow() == hwnd


def regiao_cliente(hwnd):
    """Retângulo da área cliente (sem borda nem barra de título) em coordenadas de tela."""
    _, _, w, h = win32gui.GetClientRect(hwnd)
    x, y = win32gui.ClientToScreen(hwnd, (0, 0))
    return {"left": x, "top": y, "width": w, "height": h}


def para_tela(regiao, ponto):
    """Converte um ponto relativo à área cliente em coordenada de tela."""
    return regiao["left"] + ponto[0], regiao["top"] + ponto[1]


# --- Captura -------------------------------------------------------------------
def capturar(regiao):
    """Imagem BGR (formato do OpenCV) da região. A janela não pode estar coberta."""
    with MSS() as sct:
        return np.array(sct.grab(regiao))[:, :, :3]


# cv2.imwrite/cv2.imread falham EM SILÊNCIO no Windows quando o caminho tem acento
# ("Área de Trabalho"). Por isso codificamos em memória e gravamos com o numpy.
def gravar_png(caminho, img):
    caminho = Path(caminho)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise RuntimeError(f"Falha ao codificar PNG: {caminho}")
    buf.tofile(str(caminho))
    return caminho


def ler_png(caminho):
    img = cv2.imdecode(np.fromfile(str(caminho), dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"Falha ao ler imagem: {caminho}")
    return img


def salvar_png(img, pasta, prefixo):
    return gravar_png(Path(pasta) / f"{prefixo}_{datetime.now():%Y%m%d_%H%M%S}.png", img)


def criar_template_entrar(regiao):
    x, y, w, h = ROI_BOTAO_ENTRAR
    recorte = capturar(regiao)[y:y + h, x:x + w]
    return gravar_png(TEMPLATE_ENTRAR, recorte)


def achar_template(img, template):
    """Devolve (score, (x, y) do canto superior esquerdo) do melhor casamento."""
    res = cv2.matchTemplate(img, template, cv2.TM_CCOEFF_NORMED)
    _, score, _, pos = cv2.minMaxLoc(res)
    return score, pos


# --- Login ---------------------------------------------------------------------
# pydirectinput envia scan codes como num teclado US. Letras e dígitos saem certos em
# qualquer layout; símbolos podem sair trocados se o Windows estiver em ABNT2.
SHIFT_US = {"!": "1", "@": "2", "#": "3", "$": "4", "%": "5", "^": "6", "&": "7",
            "*": "8", "(": "9", ")": "0", "_": "-", "+": "=", "{": "[", "}": "]",
            "|": "\\", ":": ";", '"': "'", "<": ",", ">": ".", "?": "/", "~": "`"}


def digitar(texto):
    for i, c in enumerate(texto):
        if c.isupper():
            base, shift = c.lower(), True
        elif c in SHIFT_US:
            base, shift = SHIFT_US[c], True
        elif c == " ":
            base, shift = "space", False
        else:
            base, shift = c, False
        if base not in pydirectinput.KEYBOARD_MAPPING:
            # não mostra o caractere: pode ser parte da senha
            raise ValueError(f"caractere na posição {i + 1} não suportado pelo pydirectinput")
        if shift:
            pydirectinput.keyDown("shift")
        pydirectinput.press(base)
        if shift:
            pydirectinput.keyUp("shift")


def preencher_campo(regiao, ponto, texto):
    pydirectinput.click(*para_tela(regiao, ponto))
    time.sleep(0.2)
    pydirectinput.press("backspace", presses=32)  # limpa o que estiver no campo
    digitar(texto)


def esperar_tela_login(regiao, template, timeout=120.0):
    limite = time.monotonic() + timeout
    while time.monotonic() < limite:
        score, _ = achar_template(capturar(regiao), template)
        if score >= LIMIAR_TEMPLATE:
            return True
        time.sleep(0.5)
    return False


def fazer_login(hwnd, regiao):
    if not TEMPLATE_ENTRAR.exists():
        sys.exit(f"Template não encontrado: {TEMPLATE_ENTRAR}\n"
                 "Com o jogo na tela de login, rode: python janela.py --criar-template")
    template = ler_png(TEMPLATE_ENTRAR)

    usuario = os.environ.get("L2_USUARIO") or input("Usuário: ")
    senha = os.environ.get("L2_SENHA") or getpass.getpass("Senha: ")

    print("Esperando a tela de login...")
    if not esperar_tela_login(regiao, template):
        sys.exit("A tela de login não apareceu (template não casou).")

    if not focar(hwnd):
        sys.exit("Não consegui focar a janela.")
    preencher_campo(regiao, PONTO_CAMPO_LOGIN, usuario)
    preencher_campo(regiao, PONTO_CAMPO_SENHA, senha)
    pydirectinput.press("enter")

    # Confirmação pela tela: o botão "Entrar" deve sumir quando o login passa.
    limite = time.monotonic() + 20
    while time.monotonic() < limite:
        time.sleep(0.5)
        score, _ = achar_template(capturar(regiao), template)
        if score < LIMIAR_TEMPLATE:
            print("Login enviado: a tela de login sumiu.")
            print(f"Print da tela seguinte: {salvar_png(capturar(regiao), PASTA_PRINTS, 'pos_login')}")
            return
    print("A tela de login continua visível: usuário/senha errados ou um aviso na tela.")
    print(f"Print salvo: {salvar_png(capturar(regiao), PASTA_PRINTS, 'login_falhou')}")


# --- Principal -----------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--abrir", action="store_true", help="abre o jogo se não estiver aberto")
    parser.add_argument("--print", action="store_true", help="salva a área cliente em PNG")
    parser.add_argument("--criar-template", action="store_true",
                        help="recorta o botão Entrar da tela de login em PNG")
    parser.add_argument("--login", action="store_true", help="faz login automático")
    parser.add_argument("--tecla", help="tecla de teste para enviar após focar (ex.: f1)")
    args = parser.parse_args()

    exigir_admin()
    tornar_dpi_aware()

    pid = None
    if args.abrir and not [j for j in listar_janelas_processo() if eh_janela_principal(j)]:
        pid = abrir_jogo()
    janelas = esperar_janela_principal(pid, timeout=90.0 if pid else 0.0)
    if not janelas:
        sys.exit("Janela do jogo não encontrada. Use --abrir ou ajuste NOMES_PROCESSO.")
    if len(janelas) > 1:
        print("Aviso: mais de uma janela do jogo; usando a primeira.")

    j = janelas[0]
    hwnd = j["hwnd"]
    print(f"Janela do jogo: hwnd={hwnd} classe={j['classe']!r} titulo={j['titulo']!r}")
    if " - " in j["titulo"]:
        print(f"Personagem (pelo título): {j['titulo'].split(' - ')[0]}")

    regiao = regiao_cliente(hwnd)
    print(f"Área cliente na tela: {regiao}")
    if (regiao["width"], regiao["height"]) != TAMANHO_ESPERADO:
        print(f"Aviso: tamanho diferente do esperado {TAMANHO_ESPERADO}. ROIs e pontos vão errar.")

    if args.print or args.tecla or args.criar_template:
        if not focar(hwnd):
            sys.exit("Não consegui focar a janela.")

    if args.print:
        print(f"Print salvo: {salvar_png(capturar(regiao), PASTA_PRINTS, 'cliente')}")
    if args.criar_template:
        print(f"Template salvo: {criar_template_entrar(regiao)} (abra e confira o recorte)")
    if args.login:
        fazer_login(hwnd, regiao)
    if args.tecla:
        pydirectinput.press(args.tecla)  # scan code; o pyautogui é ignorado pelo DirectX
        print(f"Tecla enviada: {args.tecla}. Confira a reação no jogo.")


if __name__ == "__main__":
    main()
