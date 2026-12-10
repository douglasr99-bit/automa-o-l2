# Contexto do projeto: Agente de automação por visão para Lineage 2

## Como trabalhar comigo (IMPORTANTE)
- **Eu escrevo o código.** Atue como mentor: revise a abordagem, esclareça requisitos, valide o design, aponte bugs e armadilhas, explique conceitos.
- **Não escreva a implementação por mim**, a menos que eu peça explicitamente. Prefira perguntas, dicas, pseudocódigo curto e revisão do que eu escrever.
- Responda em português.

## Objetivo
Estudo acadêmico: um agente que joga Lineage 2 **apenas a partir de capturas de tela**, ou seja, enxerga a tela, decide e envia teclas/cliques.
- Inclui um **modelo de IA próprio** (detector YOLO treinado por mim) para os elementos variáveis do mundo (mobs, itens).
- Usa **técnicas clássicas** (cor de pixel, template matching, OCR) onde elas bastam.
- Justificativa do estudo: "IA só onde as técnicas clássicas não resolvem".

## Restrições do ambiente
- **Sistema:** Windows (o projeto roda num PC Windows; o Linux é só a máquina de apoio).
- **Jogo:** servidor **particular meu**, para teste. Crônica Interlude, mas o **cliente é moderno no estilo Classic** ("L2 Eirin"). A interface é a do cliente moderno, não a do Interlude original.
- **Janela:** o cliente roda **em modo janela**, com tamanho **fixo** (definir e não mudar).
- **Regra do estudo:** o agente **NÃO usa dados do servidor** (banco, logs, datapack). Só pode usar o que aparece na tela e os arquivos do cliente. As métricas também vêm da tela (mensagens de sistema, barra de XP).

## Stack
- **Linguagem:** Python
- **Captura:** `mss` ou `dxcam`
- **Janela:** `pygetwindow` / `win32gui`. Usar coordenadas **relativas à janela**.
- **Entrada:** `pydirectinput` (scan codes; o PyAutoGUI costuma ser ignorado pelo cliente DirectX). A janela precisa estar em foco.
- **Visão clássica:** `opencv-python` (template matching, limiarização por cor)
- **OCR:** `pytesseract` ou `easyocr`. Alternativa: template matching dos dígitos com a fonte extraída do cliente.
- **Detector:** Ultralytics YOLO (versão nano/small, por causa do tempo real). Anotação no Label Studio ou CVAT.
- **Configuração:** ROIs num JSON, com coordenadas relativas à janela.

## Arquitetura
```
Captura da janela
  ├─ ROIs fixas (cor/template): barras CP/HP/MP, janela do alvo, área de buffs
  ├─ YOLO: mobs, itens no chão, NPCs, jogadores
  └─ OCR: /loc (posição), nome do alvo, mensagens de sistema
        ↓
  Estado do jogo
        ↓
  Decisão: máquina de estados (baseline) → depois imitação (treinada com gameplay gravado)
        ↓
  Ação: teclas F1–F12 (pydirectinput)
```

**Máquina de estados baseline:**
`PROCURAR_ALVO → ATACAR → COLETAR → RECUPERAR → PROCURAR_ALVO`, com `EMERGÊNCIA` (HP baixo → poção ou fuga).

**Barra de atalhos planejada:** F1 atacar/skill, F2 próximo alvo (macro), F3 pegar item, F4 poção de HP, F5 sentar/levantar. Assim as ações viram uma **classificação entre poucas teclas**.

## Fatos da interface (a partir de print real)
- A janela de status fica no canto superior esquerdo: nível, nome, barras **CP** (amarela/laranja), **HP** (vermelha), **MP** (azul) e XP (%).
- Os números `atual/máximo` (ex.: `9556/9556`) ficam **em texto claro POR CIMA das barras**, centralizados.
  - **Para a %:** medir o preenchimento numa **linha fina acima ou abaixo do texto**, para que o texto não interfira.
  - **Para os números:** isolar os pixels próximos do branco (R, G e B altos), ampliar 3–4x, restringir os caracteres a `0123456789/` e validar `atual ≤ máximo`.
- Os **buffs** ficam numa grade de ícones à direita da janela de status (2 linhas).
  - **A ordem muda**, então buscar cada ícone na região inteira, nunca em slot fixo.
  - Podem ter **números sobrepostos** (ex.: `49`) → usar máscara no template matching ou um limiar menor.
  - **Piscam** quando estão acabando → só considerar o buff ausente após N frames seguidos.
- Salvar templates e dados de treino em **PNG**, nunca JPEG.

## Arquivos do cliente (analisados)
Os arquivos estão em `~/contexto-script-py` (no Linux), com as pastas `system`, `SysTextures` e `Textures`.

**Criptografia:**
- **Texturas `.utx`:** `Lineage2Ver121`.
  - Pular o cabeçalho de 28 bytes.
  - Fazer XOR de cada byte com a chave `sum(ord(c) for c in nome_arquivo.lower()) % 256`.
  - O resultado começa com `C1 83 2A 9E` (pacote Unreal). Confirmado em `Icon.utx` (chave 0x38), `L2WorldMap.utx` (0x93) e `L2ui.utx` (0x0B).
- **Tabelas `.dat` e `l2.ini`:** `Lineage2Ver413` (RSA + zlib, padrão). Abrir com L2FileEdit ou `l2encdec`.
- **Ferramentas:** UE Viewer (umodel) para exportar texturas em PNG; L2FileEdit para os `.dat`.

**Arquivos úteis:**
| Arquivo | Uso |
|---|---|
| `SysTextures/Icon.utx` (~10 mil texturas) | Ícones de skills e buffs → templates |
| `SysTextures/L2Font*.utx` | Fonte do jogo → templates de dígitos para ler HP/MP/CP |
| `SysTextures/L2ui.utx`, `L2UI_CH3.utx`, `L2UI_CT1.utx` | Elementos da interface |
| `SysTextures/L2WorldMap.utx` | Mapa-múndi em blocos `XX_YY` = regiões do mundo → calibração coordenada→pixel (confirmar com dois `/loc` reais) |
| `SysTextures/L2_RadarMap.utx` | Minimapa em blocos |
| `system/huntingzone-e.dat` | Zonas de caça do cliente (provável nome/nível/localização) → mapa de farm |
| `system/zonename-e.dat` | Nomes das zonas |
| `system/npcname-e.dat` | Nomes de mobs → validar o OCR do alvo |
| `system/skillname-e.dat`, `skillgrp.dat` | ID da skill → nome → ícone (rotular templates de buff) |

**Observação:** os ícones extraídos podem ter tamanho diferente do que aparece na tela. Redimensionar para o tamanho real e validar contra prints antes de usar.

## Roteiro
1. **Prova de conceito:** localizar a janela, capturar em loop (medir FPS), ler a % de HP da barra, enviar F1 e confirmar a reação.
2. **Configuração de ROIs** em JSON (barras, números, buffs, alvo).
3. **Leitura de estado:** barras, números (comparar OCR × template de dígitos: tempo e acurácia em ~100 prints anotados) e buffs.
4. **Máquina de estados** farmando num único ponto fixo.
5. **Dataset + YOLO** (classes iniciais: `mob`, `item_chao`, `npc`, `jogador`; um único mapa de caça).
6. **Gravador de gameplay** (print + estado + tecla) → **modelo de imitação** que substitui as regras.
7. **Fase 2, locomoção:** `/loc` por OCR, mapa calibrado, modo explorador (posição + detecções → mapa de calor das zonas de farm), waypoints, Gatekeeper, Scroll of Escape.
8. **(Opcional)** aprendizado por reforço.

**Ordem de prioridade:** o ciclo de farm num ponto fixo vem antes da locomoção.

## Métricas do estudo (só pela tela)
- Kills/hora e XP/hora (mensagens de sistema e barra de XP), mortes/hora
- Latência por etapa (captura, detecção, decisão)
- mAP/IoU do detector; acurácia do OCR; acurácia do modelo de imitação
- Comparação: regras × imitação × jogador humano

## Armadilhas conhecidas
- **Escala de DPI do Windows** ≠ 100% → coordenadas erradas. Deixar em 100% ou tornar o processo *DPI aware*.
- **A pasta do jogo estava no OneDrive** (erros de sincronização) → mover para fora, ex.: `C:\Games\L2 Eirin`.
- **Tela cheia exclusiva** gera captura preta → usar janela ou tela cheia sem bordas.
- **Leituras isoladas são ruidosas** → filtrar por vários frames antes de decidir.
