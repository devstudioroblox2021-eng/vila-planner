# Vila Planner

Simulador e construtor de cidades 3D rodando diretamente no navegador em **WebGL2 puro** (sem engines pesadas externas), com geração procedural de estradas, intersecções adaptativas, tráfego instanciado, expansão de terreno `3×3`, editor modular de edifícios e modo dirigir.

> **Demo jogável:** após publicar no GitHub Pages, substitua este link pela URL `https://<seu-usuario>.github.io/<seu-repo>/`.

<p align="center">
  <img src="docs/screenshots/player_car_front34.png" width="48%" alt="Modo dirigir - frente 3/4" />
  <img src="docs/screenshots/player_car_chase.png" width="48%" alt="Modo dirigir - câmera traseira" />
</p>
<p align="center">
  <img src="docs/screenshots/terrain_seam_overview.png" width="48%" alt="Terreno expansível 3x3 sem costuras" />
  <img src="docs/screenshots/intersection_mixed.png" width="48%" alt="Intersecção entre rodovia, avenida e rua sem afunilamento" />
</p>

## Principais Recursos

- **Motor WebGL2 próprio:** *shadow mapping* VSM, estilos gráficos alternáveis (*Vibrante* e *Realista*), reflexão especular em telhados e névoa atmosférica.
- **Estradas e intersecções inteligentes:** ruas, avenidas e rodovias retas ou curvas em Bézier, pontes/viadutos sobre água e relevo, e cruzamentos que priorizam a largura total das vias mais largas sem afunilamento.
- **Terreno expansível `3×3` costurado:** adquira lotes vizinhos ao mapa inicial com transição contínua até o horizonte (`±920 m`), malha alinhada por lote sem frestas (*T-junction-free*) e água unificada.
- **Tráfego instanciado e otimizado:** renderização por *hardware instancing* (`CarInstancedRenderer`) com múltiplos arquétipos de veículos, LODs, pathfinding A* otimizado e sombras de contato.
- **Editor modular de edifícios:** blocos chanfrados, frisos/cimalhas, telhados, portas, janelas, arborização, móveis urbanos e import/export de construções personalizadas.
- **Construção com LOD em 3 níveis:** animação progressiva de obras com *impostors* texturizados à distância e pausa de renderização fora da câmera.
- **Modo dirigir:** carro esportivo low-poly refinado em glTF 2.0 com atlas 512×512 embutido, rodas esterçáveis/giratórias e luzes dinâmicas de freio e ré.

## Estrutura do Repositório

```text
├── index.html                  # Build standalone pronto para abrir ou hospedar no GitHub Pages
├── build.py                    # Reconstrói index.html a partir de src/ (zero dependências)
├── src/
│   ├── template.html           # Estrutura HTML base
│   ├── styles.css              # Interface e temas
│   └── app.js                  # Engine WebGL2, simulação urbana, editor e UI
├── assets/
│   ├── models/                 # Modelos glTF 2.0 (carro do jogador e pedestres)
│   └── textures/               # Atlas PNG refinado do carro
├── tools/
│   └── refine_car.py           # Gerador/refinador procedural do modelo 3D e atlas do carro
└── docs/screenshots/           # Capturas usadas na documentação
```

## Como Executar Localmente

Basta abrir `index.html` em um navegador moderno com suporte a WebGL2 (ou servir localmente):

```bash
python3 -m http.server 8000
# Acesse http://localhost:8000
```

## Como Fazer Build e Validar

```bash
# Validar sintaxe JavaScript
npm run check

# Reconstruir index.html após editar arquivos em src/
python3 build.py
```

Para regenerar o modelo refinado do carro (`PlayerCar_Model_refined.gltf` e o atlas PNG), consulte [tools/refine_car.py](tools/refine_car.py) (requer `Pillow`).

## Contribuindo

Pull requests e issues são muito bem-vindos! Veja [CONTRIBUTING.md](CONTRIBUTING.md) e o planejamento em [ROADMAP.md](ROADMAP.md).

## Licença

Distribuído sob a licença [GNU AGPLv3](LICENSE). Qualquer versão modificada distribuída ou disponibilizada pela rede/web também deve manter seu código-fonte aberto sob a mesma licença.
