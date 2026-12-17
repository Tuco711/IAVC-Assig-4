# TODO: o que falta e precisa de ti

Prazo de entrega: **10 de janeiro de 2027, 23h59**, no INFORESTUDANTE.

Os comandos correm na pasta do projeto, num terminal. Antes do primeiro, ativa o ambiente:

```bash
source ~/.venvs/miniproj/bin/activate
```

## Importante (os números do relatório dependem disto)

- [ ] **1. Anotar o ground truth de trajetos** (cerca de 1 h para 50 s de vídeo)

  Neste momento a avaliação de ponta a ponta foi contada por mim (IA). Precisa de uma anotação humana.

  ```bash
  python src/annotate.py 002 625 675
  ```

  Segue um carro de cada vez:
  - `q` entra na via de acesso, `s` para, `g` arranca
  - `i` + nº do gate: entra na rotunda. `o` + nº do gate: sai. Os números aparecem no ecrã
  - `Enter` grava o carro, `c` limpa, `u` apaga o último
  - `espaço` play/pausa, `a`/`d` frame a frame, `z`/`x` segundo a segundo, `Esc` sai

  No fim, para ver os resultados na mesma janela de tempo:

  ```bash
  python src/evaluate.py 002 625 675
  ```

- [ ] **2. Rever o ground truth de deteção** (cerca de 30–45 min)

  31 frames pré-anotados pelos modelos e revistos por mim. Apaga caixas erradas, acrescenta carros em falta.

  ```bash
  python src/evaluate_det.py review
  ```

  Arrastar = nova caixa, clique direito = apagar, `n`/`p` = frame seguinte/anterior, `s` = gravar, `q` = sair. Depois:

  ```bash
  python src/evaluate_det.py eval
  ```

## Rápido

- [ ] **3. Aprovar as zonas do 003 e do 006** (5 min). Só aprovaste as do 002.

  Ver `report/phase1_zones_003.png` e `report/phase1_zones_006.png`. Se algo estiver mal, diz-me ou corrige:

  ```bash
  python src/scene.py edit videos/video_003.mp4 configs/video_003.json
  ```

- [ ] **4. Descarregar o VisDrone-MOT val** (1.5 GB), para a avaliação CLEAR-MOT / IDF1.

  O download automático bate na quota do Google; no browser, com a tua conta, costuma funcionar:
  https://drive.google.com/file/d/1rqnKe9IgU_crMaxRoel9_nuUsMEBBVQu/view

  Descomprime e diz-me onde ficou, ou corre `python src/evaluate_track.py visdrone <pasta>`.

## Para a entrega (mais tarde: relatório e zip ainda não são para fazer)

- [ ] **5. Apelidos dos elementos do grupo**, para o nome do zip `LastNames_Assign#4.zip`
- [ ] **6. Nomes completos, números de aluno e se há template** para o relatório
- [ ] **7. Confirmar as regras da cadeira sobre uso de IA** e se é preciso declará-lo no relatório
- [ ] **8. Pedir-me o relatório em inglês, o README e o zip** quando quiseres, e ler o relatório
- [ ] **9. Submeter o zip no INFORESTUDANTE**

## Opcional

- [ ] **10. Git:** o trabalho está no branch `fases-1-3`, sem push e sem merge na `main`. Diz se queres que faça.
- [ ] **11. Vídeos no git:** estão no primeiro commit, por isso o `/videos` no `.gitignore` não os tira do índice. Se os quiseres fora, pede-me.
- [ ] **12. Conferir o que eu validei à vista**, se quiseres:
  - `report/phase4_journey_check.png` (20 trajetos)
  - `report/phase5_waiting_check.png` (10 tempos de espera)
  - `report/phase6_crossings.png` (contagem na janela reservada)

---

## Estado das fases (isto é comigo)

- [x] Fase 0: setup e auditoria dos vídeos
- [x] Fase 1: zonas e estabilização
- [x] Fase 2: deteção
- [x] Fase 3: tracking
- [x] Fase 4: gates e trajetos
- [x] Fase 5: tempos de espera e matriz OD
- [x] Fase 6: avaliação (falta o ground truth humano, pontos 1 e 2, e o VisDrone, ponto 4)
- [x] Fase 7, demo: `python run.py videos/video_002.mp4 --clip 120 180` gera `out/demo_video_002.mp4`
- [ ] Fase 7, resto: relatório em inglês, README e zip (adiado a teu pedido)
