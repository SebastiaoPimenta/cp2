# Dataset de Treinamento: Blackjack Vision CV2
**Projeto:** App de Identificação de Cartas em Python com OpenCV
**Padrão de Coordenadas:** Normalizado (0 a 1000)
**Divisor de ROI:** Eixo X = 500 (Esquerda: Jogador 1 | Direita: Jogador 2)

---

## 1. Mapeamento de Oclusão e Posicionamento
Legenda de Status:
- **[N] (None):** Carta totalmente visível.
- **[O] (Over):** Sobreposta a outra (está em cima).
- **[U] (Under):** Parcialmente coberta (está embaixo).
- **[D] (Detached):** Fora do alinhamento horizontal principal.

| Imagem | Jogador | Carta | Centro (X,Y) | Cantos (TL, BR) | Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **jogo_1** | P1 | 10 de Espadas | (125, 480) | (80,370), (170,590) | [N] |
| **jogo_1** | P1 | Rei de Paus | (220, 460) | (175,350), (265,570) | [O/U] |
| **jogo_1** | P1 | 5 de Copas | (310, 480) | (265,370), (355,590) | [O] |
| **jogo_1** | P2 | Valete de Paus | (690, 470) | (645,360), (735,580) | [N] |
| **jogo_1** | P2 | 4 de Ouros | (800, 470) | (755,360), (845,580) | [N] |
| **jogo_2** | P1 | 3 de Copas | (75, 480) | (30,370), (120,590) | [U] |
| **jogo_2** | P1 | 2 de Copas | (175, 480) | (130,370), (220,590) | [O/U] |
| **jogo_2** | P1 | 9 de Copas | (275, 480) | (230,370), (320,590) | [O/U] |
| **jogo_2** | P1 | 7 de Copas | (375, 480) | (330,370), (420,590) | [O] |
| **jogo_3** | P1 | 10 de Ouros | (190, 480) | (145,370), (235,590) | [N] |
| **jogo_3** | P1 | 7 de Paus | (290, 480) | (245,370), (335,590) | [N] |
| **jogo_3** | P1 | 2 de Paus | (190, 710) | (145,600), (235,820) | [D] |
| **jogo_3** | P2 | 5 de Ouros | (610, 490) | (565,380), (655,600) | [N] |
| **jogo_3** | P2 | 9 de Espadas | (810, 720) | (765,610), (855,830) | [D] |
| **jogo_4** | P1 | Dama de Ouros | (150, 480) | (105,370), (195,590) | [N] |
| **jogo_4** | P1 | 9 de Paus (1) | (250, 480) | (205,370), (295,590) | [N] |
| **jogo_4** | P1 | 9 de Paus (2) | (350, 480) | (305,370), (395,590) | [N] |
| **jogo_5** | P2 | 4 de Copas | (880, 480) | (835,370), (925,590) | [N] |
| **jogo_9** | P1 | Rei de Paus | (110, 480) | (65,370), (155,590) | [U] |
| **jogo_9** | P1 | 5 de Ouros | (180, 480) | (135,370), (225,590) | [O/U] |
| **jogo_9** | P1 | 2 de Copas | (250, 480) | (205,370), (295,590) | [O/U] |
| **jogo_9** | P1 | 3 de Espadas | (320, 480) | (275,370), (365,590) | [O] |

---

## 2. Parâmetros de Visão Computacional (CV2)

### A. Segmentação de Fundo
- **Espaço de Cor:** HSV recomendado.
- **Filtro de Mesa:** Remover tons entre `H:35-85`.
- **Análise de Contornos:** Usar `cv2.approxPolyDP` para identificar formas retangulares com 4 vértices principais.

### B. Tratamento de Oclusão
- **Lógica de Escada:** Em casos de status `[U]` ou `[O]`, o algoritmo deve priorizar a extração dos índices (Rank/Suit) localizados nos cantos superior-esquerdo e inferior-direito, pois o centro da carta pode estar ocluso.
- **Warp Perspective:** Aplicar transformação de perspectiva individual para cada bounding box detectada antes do Template Matching.

### C. Matching de Arte Clássica (USPCC Style)
- **Importante:** Utilizar templates de cartas com arte padrão (Bicycle/Poker). 
- **Valetes (J):** Identificar o perfil e o objeto segurado (Machado/Alabarda).
- **Reis (K):** Identificar a posição da espada vertical.

---

## 3. Instruções para Implementação (Claude Prompt)
Ao utilizar este arquivo com o Claude, solicite:
1. "Desenvolva um script que divida a imagem no eixo X=500."
2. "Implemente uma função de rotação iterativa (5 em 5 graus) para os templates de busca."
3. "Calcule o score total para o Jogador 1 e Jogador 2, tratando o Ás como 1 ou 11 dinamicamente."
4. "Exiba o resultado final com `cv2.putText` sobre cada carta detectada na imagem original."