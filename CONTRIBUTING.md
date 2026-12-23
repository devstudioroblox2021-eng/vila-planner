# Contribuindo com o Vila Planner

Obrigado pelo interesse em contribuir!

## Como começar

1. Faça um *fork* do repositório e crie uma branch para sua alteração:
   ```bash
   git checkout -b feat/minha-melhoria
   ```
2. Edite os arquivos dentro de `src/` (`src/app.js`, `src/styles.css`, `src/template.html`).
3. Reconstrua o arquivo standalone e valide a sintaxe:
   ```bash
   node --check src/app.js
   python3 build.py
   ```
4. Teste no navegador com WebGL2 ativo (`python3 -m http.server 8000`) e verifique se o console não apresenta erros WebGL ou JavaScript.
5. Envie um Pull Request descrevendo claramente:
   - O problema resolvido ou a funcionalidade adicionada.
   - Capturas de tela (quando houver alteração visual/3D).
   - Como testar a mudança.

## Reportando bugs

Abra uma *issue* usando o template de bug report e informe o navegador, placa de vídeo/GPU (se relevante) e passos para reproduzir.
