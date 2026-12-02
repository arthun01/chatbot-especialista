# Chatbot Especialista Genérico (Offline & Baseado em Machine Learning Clássico)

Projeto acadêmico de Inteligência Artificial implementando um **Chatbot Especialista Genérico** em Python. O sistema é 100% agnóstico ao tema, operando com total desacoplamento entre o **Motor de Inferência (PLN/ML)** e a **Base de Conhecimento (JSON)**.

O projeto **não utiliza** APIs externas de LLMs (OpenAI, Gemini, etc.) nem pesos neurais pesados. Utiliza exclusivamente Machine Learning clássico com **scikit-learn** (`TF-IDF de palavras e caracteres + Regressão Logística`), sendo leve, offline e treinado instantaneamente em tempo de execução ao inicializar.

---

## 🏛 Arquitetura do Sistema

```
chatbot-especialista/
├── bases/
│   ├── f1.json                # Base de conhecimento de exemplo (Fórmula 1)
│   ├── mei.json               # Base do MEI-Bot (Microempreendedor Individual)
│   ├── mei_testes.json        # Perguntas de teste da base MEI (usadas durante o desenvolvimento)
│   ├── mei_testes_cego.json   # 2º conjunto de teste (escrito depois da 1ª rodada de ajustes)
│   ├── mei_testes_final.json  # 3º conjunto (escrito depois de vários ajustes)
│   ├── mei_testes_novo.json   # 4º conjunto, o mais recente e independente
│   └── template.json          # Molde documentado para novos temas
├── src/
│   ├── __init__.py            # Exportações do pacote
│   ├── preprocessor.py        # Normalização textual (Unicode NFKD, Regex)
│   ├── loader.py              # Leitura e validação rigorosa do JSON
│   └── engine.py              # Motor NLP (TF-IDF, Regressão Logística, Entidades)
├── main.py                    # Interface CLI interativa (--base e --debug)
├── evaluate.py                # Avaliação de métricas com Validação Cruzada
├── requirements.txt           # Apenas scikit-learn
└── README.md                  # Documentação do projeto
```

### Funcionamento do Motor de Inferência (`src/engine.py`):
1. **Normalização Textual (`src/preprocessor.py`):** Converte o texto para minúsculas, decompõe diacríticos com `unicodedata` (NFKD) para remover acentos, elimina pontuações e colapsa espaços em branco repetidos.
2. **Vetorização com TF-IDF:** Combina (`FeatureUnion`) o TF-IDF de **palavras** (unigramas e bigramas, `sublinear_tf=True`) com o TF-IDF de **n-gramas de caracteres** (2 a 4, `analyzer="char_wb"`). A parte de caracteres torna o modelo tolerante a erros de digitação e a variações como *aposentadoria*/*aposentar*.
3. **Classificação com Regressão Logística:** Ajusta os pesos das intenções (`C=10.0, max_iter=3000, class_weight="balanced"`). O balanceamento impede que intenções com muitos exemplos dominem as demais. Fornece probabilidades via `predict_proba`. O pipeline é criado por `ChatbotEngine.criar_pipeline()`, usado tanto pelo chat quanto pelo `evaluate.py`.
4. **Limiar de Confiança e Margem:** Se a probabilidade máxima for inferior a `limiar_confianca`, ou se a diferença entre a 1ª e a 2ª intenções mais prováveis for inferior a `margem_minima` (opcional, padrão `0.0`), o chatbot está em dúvida e dispara o `fallback`.
5. **Separação de Intenções:**
   - **Intenções Fixas:** O chatbot seleciona aleatoriamente uma das respostas cadastradas na lista `respostas`.
   - **Intenções Dinâmicas (com Fatos):** O motor busca uma das chaves do dicionário `fatos` dentro do texto normalizado (respeitando fronteiras de palavras `\b` e priorizando as chaves mais específicas). Se encontrada, preenche o `template_resposta` com `{entidade}` e `{valor}`. Caso contrário, responde com a mensagem `erro_entidade`.
   - **Modo estrito (`"exige_todos_termos": true`):** a chave só casa se *todas* as suas palavras estiverem na frase, em qualquer ordem (sem casamento por palavra solta). Vários apelidos podem apontar para o mesmo valor.
   - **Resgate de entidade:** se a entidade não está na intenção mais provável, o motor consulta as outras intenções dinâmicas com probabilidade relevante (≥ 10%) antes de responder `erro_entidade`.
6. **Recusa de perguntas fora do assunto:** a base pode ter uma intenção `fora_do_escopo` (fixa) treinada com perguntas que o bot não deve responder; ela funciona junto com o limiar e a margem.

---

## 🚀 Como Configurar e Executar

### 1. Criar e Ativar o Ambiente Virtual

No Linux / macOS:
```bash
python3 -m venv .venv
source .venv/bin/activate
```

No Windows (PowerShell):
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 2. Instalar as Dependências

```bash
pip install -r requirements.txt
```

*(O único pacote externo exigido é o `scikit-learn`)*

---

## 💬 Executando o Chatbot (`main.py`)

### Modo Padrão (Base de Fórmula 1):
```bash
python main.py
```

### Modo de Depuração (`--debug`):
Exibe o texto normalizado, a intenção predita com sua porcentagem de confiança e a entidade capturada antes de cada resposta:
```bash
python main.py --debug
```

Exemplo de saída no console com `--debug`:
```text
Você: quem foi o campeao de 1988?
[DEBUG] Norm: 'quem foi o campeao de 1988' | Intent: campeao_ano (93.4%) | Entidade: '1988'
F1-Bot: Em 1988, o campeão mundial de Fórmula 1 foi Ayrton Senna (McLaren).
```

### Usando outra Base de Conhecimento:
```bash
python main.py --base bases/mei.json --debug
python main.py --base bases/f1.json --debug
```

No modo `--debug`, além da intenção e da confiança, é exibida a **margem** (diferença entre a 1ª e a 2ª intenções mais prováveis).

Para encerrar a conversa, digite `sair` ou `exit` a qualquer momento, ou envie uma mensagem de despedida (ex: *"tchau"*).

---

## 📊 Avaliação do Modelo (`evaluate.py`)

Para medir o desempenho acadêmico do classificador, execute o script de validação:

```bash
python evaluate.py
```

Ou especificando outra base e, opcionalmente, um conjunto de perguntas de teste independentes do treino:
```bash
python evaluate.py --base bases/f1.json
python evaluate.py --base bases/mei.json --testes bases/mei_testes_final.json
```

O script realiza **Validação Cruzada Estratificada (`StratifiedKFold`)** sobre todos os exemplos da base e gera:
- **Acurácia Geral (%)**
- **Relatório de Classificação Completo:** Precisão, Recall e F1-Score por intenção
- **Matriz de Confusão Formatada** com numeração de linhas e colunas

Com `--testes`, o script também roda perguntas escritas à parte dos exemplos de treino e informa: acerto de intenção e de conteúdo da resposta (`resposta_contem`) para perguntas **dentro do escopo**, e taxa de recusa correta para perguntas **fora do escopo**.

### Resultados da base MEI (`bases/mei.json`: 40 intenções, 1.536 exemplos)

| Medida | Resultado |
|---|---|
| Validação cruzada estratificada (5 folds) | 84,0% |
| `mei_testes.json` (usado durante o desenvolvimento) | 185/185 |
| `mei_testes_cego.json` (2º conjunto; as falhas dele geraram novos exemplos) | 101/103 (98,1%) |
| `mei_testes_final.json` na **primeira** execução (antes do glossário e da reescrita das respostas) | 70/74 (94,6%) |
| `mei_testes_novo.json` na **primeira** execução, sem nenhum ajuste anterior | 94/96 (97,9%): 76/76 dentro do escopo e 18/20 fora do escopo |

Depois de reforçar os padrões que falharam, os conjuntos `final` e `novo` passaram a 74/74 e 96/96, mas **já não são testes independentes**. Considere a faixa de **94% a 98%** como a estimativa honesta de desempenho em perguntas novas.

Limitações conhecidas: perguntas fora do assunto que citam termos muito próximos do MEI (por exemplo, *"imposto de renda de aposentado"*) ainda podem receber uma resposta do bot, e algumas frases ambíguas caem no `fallback` por segurança.

### Tom das respostas e glossário

As respostas foram escritas em linguagem simples e acolhedora (frases curtas, listas só quando ajudam, avisos de "calma" em situações de dívida e fraude). A intenção `glossario` explica siglas e termos (DAS, PGMEI, CNPJ, INSS, ICMS, ISS, eSocial, gov.br, FGTS, Simples Nacional, SIMEI, carência, qualidade de segurado, remissão, dívida ativa, receita bruta), então perguntas como *"oq é DAS?"* têm resposta própria.

---

## 📝 Como Criar uma Nova Base de Conhecimento

Para criar um chatbot especialista em outro tema (por exemplo, Medicina, Culinária, História, Cinema):

1. Copie o arquivo molde [`bases/template.json`](bases/template.json):
   ```bash
   cp bases/template.json bases/cinema.json
   ```
2. Abra o novo arquivo JSON e configure:
   - `nome_bot`: Nome do assistente (ex: `"CineBot"`).
   - `limiar_confianca`: Ponto de corte para fallback (ex: `0.40`).
   - `margem_minima` *(opcional)*: diferença mínima entre a 1ª e a 2ª intenções mais prováveis (ex: `0.03`); abaixo disso o bot responde o `fallback`.
   - `saudacao_inicial`: Mensagem exibida na abertura.
   - `fallback`: Resposta caso o bot não compreenda a pergunta.
   - `intencoes`: Lista de intenções:
     - **Intenção Fixa:** Contém `"tag"`, `"exemplos"` (ao menos 6 a 8 frases variadas) e `"respostas"`.
     - **Intenção Dinâmica:** Contém `"tag"`, `"exemplos"`, `"template_resposta"`, `"erro_entidade"` e `"fatos"` (dicionário de `"Chave": "Valor"`). Opcionalmente `"exige_todos_termos": true`. O `template_resposta` só pode usar `{entidade}` e `{valor}` (o `loader` valida isso). Dica: quando a própria entidade é o que identifica a intenção (ex.: uma profissão), inclua exemplos de treino que contenham essas entidades.
3. Execute o chatbot apontando para a sua nova base:
   ```bash
   python main.py --base bases/cinema.json --debug
   ```
