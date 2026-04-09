# Dataset de Especificação para Visão Computacional - Projeto Blackjack
**Objetivo:** Auxiliar o Claude Sonnet no desenvolvimento de um app Python/OpenCV para detecção de cartas.
**Estrutura da Imagem:** Lado Esquerdo (Jogador 1) | Lado Direito (Jogador 2).

---

## 1. Configurações Globais de ROI (Region of Interest)
Para segmentação de dados, as imagens seguem um padrão fixo:
- **Eixo X central:** Atua como divisor booleano entre Player 1 e Player 2.
- **Fundo:** Verde (Green Screen padrão cassino).
- **Elementos de Ruído:** Fichas circulares, bordas de madeira e cinzeiros/copos nas extremidades. Devem ser filtrados por *Ratio Aspect* e *Area*.

---

## 2. Inventário de Imagens e Ground Truth

### Jogo 1 (`jogo_1.jpg`)
* **Jogador 1:** 10 de Espadas, Rei (K) de Paus, 5 de Copas.
* **Jogador 2:** Valete (J) de Paus, 4 de Ouros.
* *Nota Técnica:* Presença de inclinação (tilt) de ~15 graus nas cartas do J1.

### Jogo 2 (`jogo_2.jpg`)
* **Jogador 1:** 3 de Copas, 2 de Copas, 9 de Copas, 7 de Copas.
* **Jogador 2:** Valete (J) de Paus, Rei (K) de Copas.
* *Nota Técnica:* J1 apresenta alta densidade de cartas; detecção de bordas (`Canny`) pode fundir as cartas em um único contorno.

### Jogo 3 (`jogo_3.jpg`)
* **Jogador 1:** 10 de Ouros, 7 de Paus, 2 de Paus (deslocada para baixo).
* **Jogador 2:** 5 de Ouros, 3 de Espadas, 6 de Ouros, Valete (J) de Paus, 9 de Espadas (deslocada para baixo).
* *Nota Técnica:* Teste de desalinhamento vertical. O algoritmo não deve assumir uma única linha Y.

### Jogo 4 (`jogo_4.jpg`)
* **Jogador 1:** Dama (Q) de Ouros, 9 de Paus, 9 de Paus (duplicada).
* **Jogador 2:** Ás (A) de Espadas, 6 de Copas.

### Jogo 5 (`jogo_5.jpg`)
* **Jogador 1:** 10 de Paus, 5 de Copas.
* **Jogador 2:** Dama (Q) de Ouros, 3 de Espadas, 6 de Paus, 4 de Copas.

### Jogo 6 (`jogo_6.jpg`)
* **Jogador 1:** Rei (K) de Espadas, 9 de Copas.
* **Jogador 2:** Valete (J) de Paus, 7 de Ouros.
* *Nota Técnica:* Cenário de controle (cartas limpas e bem separadas).

### Jogo 7 (`jogo_7.jpg`)
* **Jogador 1:** Dama (Q) de Espadas, 8 de Ouros, 2 de Paus (deslocada).
* **Jogador 2:** Ás (A) de Copas, 5 de Paus, 9 de Espadas (deslocada).

### Jogo 8 (`jogo_8.jpg`)
* **Jogador 1:** Rei (K) de Espadas, 7 de Ouros.
* **Jogador 2:** Dama (Q) de Copas, 4 de Paus.

### Jogo 9 (`jogo_9.jpg`)
* **Jogador 1:** Rei (K) de Paus, 5 de Ouros, 2 de Copas, 3 de Espadas.
* **Jogador 2:** Ás (A) de Ouros, 9 de Paus, 7 de Copas.
* *Nota Técnica:* Oclusão parcial severa no J1. Focar na extração dos símbolos de canto (Rank/Suit).

---

## 3. Recomendações para o Script Python (OpenCV)

1.  **Pré-processamento:** Converter para escala de cinza -> Gaussian Blur (5,5) -> Threshold Adaptativo.
2.  **Detecção de Contornos:** Usar `cv2.RETR_EXTERNAL` para evitar pegar contornos internos dos desenhos das cartas.
3.  **Perspectiva:** Para cada contorno de 4 pontos detectado, aplicar `cv2.getPerspectiveTransform` para gerar uma imagem 200x300px da carta planificada.
4.  **Lógica de Negócio:**
    - Se $X_{contorno} < (Width / 2)$ -> `list_p1.append(card)`
    - Caso contrário -> `list_p2.append(card)`
5.  **Identificação:** Usar Template Matching para os naipes (Copas, Ouros, Espadas, Paus) e OCR simples (Tesseract) ou rede neural leve para os valores (A, 2-10, J, Q, K).



