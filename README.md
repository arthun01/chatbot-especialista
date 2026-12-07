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
│   ├── mei_testes.json        # Todos os testes da base MEI (perguntas e diálogos), com o campo 'rodada'
│   └── template.json          # Molde documentado para novos temas
├── src/
│   ├── __init__.py            # Exportações do pacote
│   ├── preprocessor.py        # Normalização textual (Unicode NFKD, Regex)
│   ├── loader.py              # Leitura e validação rigorosa do JSON
│   └── engine.py              # Motor NLP (TF-IDF, Regressão Logística, Entidades)
├── tests/
│   └── test_chatbot.py        # Testes unitários (pré-processador, loader e motor)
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
6. **Seguimento de conversa:** o motor guarda a última intenção dinâmica respondida. Se a mensagem seguinte é curta e traz só uma entidade dessa intenção (ex.: *"e para serviços?"*, *"e eletricista?"*), ele reaproveita a intenção anterior. Os testes isolados (`evaluate.py`) usam `processar(..., usar_contexto=False)`.
7. **Tolerância a erros de digitação nas entidades:** nas intenções com `exige_todos_termos`, palavras longas parecidas casam com a chave (*"eletrisista"* → *eletricista*), só depois de tentar o casamento exato.
8. **Entidade como evidência:** se a entidade da intenção dinâmica foi achada na frase, o bot aceita uma confiança até a metade do limiar (ex.: *"mei pode abrir restaurante"*).
9. **Duas perguntas de uma vez:** quando as duas intenções mais prováveis têm probabilidade parecida e relevante, o bot usa a mensagem `fallback_ambiguo` (se existir na base) pedindo para a pessoa mandar uma pergunta por vez.
10. **Recusa de perguntas fora do assunto:** a base pode ter uma intenção `fora_do_escopo` (fixa) treinada com perguntas que o bot não deve responder; ela funciona junto com o limiar e a margem.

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

### Modo Padrão (Base MEI-Bot):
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
Você: quanto pago de DAS como comercio?
[DEBUG] Norm: 'quanto pago de das como comercio' | Intent: valor_das (94.2%) | Margem: 91.5% | Entidade: 'comercio'
MEI-Bot: ...
```

### Usando outra Base de Conhecimento:
```bash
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
python evaluate.py --base bases/mei.json --testes bases/mei_testes.json
python evaluate.py --base bases/mei.json --testes bases/mei_testes.json --rodada 6   # só uma rodada
```

Para executar os testes unitários do pré-processador, validador de bases e motor NLP:
```bash
python -m unittest discover -s tests -v
```

O script realiza **Validação Cruzada Estratificada (`StratifiedKFold`)** sobre todos os exemplos da base e gera:
- **Acurácia Geral (%)**
- **Relatório de Classificação Completo:** Precisão, Recall e F1-Score por intenção
- **Matriz de Confusão Formatada** com numeração de linhas e colunas

Com `--testes`, o script também roda perguntas escritas à parte dos exemplos de treino e informa: acerto de intenção e de conteúdo da resposta (`resposta_contem`) para perguntas **dentro do escopo**, e taxa de recusa correta para perguntas **fora do escopo**.

### Resultados da base MEI (`bases/mei.json`: 44 intenções, 1.810 exemplos)

Os testes ficam todos em `bases/mei_testes.json` (perguntas e diálogos). O campo `rodada` diz quando cada teste foi escrito: a rodada 1 é de desenvolvimento (usada para ajustar o modelo), as rodadas 2 a 5 foram escritas depois de ajustes anteriores e a rodada 6 é a mais recente. **Nenhuma pergunta de teste é idêntica a um exemplo de treino** (isso é verificado ao montar a base; testes idênticos ao treino não medem generalização e são removidos).

| Medida | Resultado |
|---|---|
| Validação cruzada estratificada (5 folds) | 82,8% |
| **Rodada 6, na primeira execução** (conjunto cego, sem duplicatas com o treino): 70/72 dentro do escopo, 23/24 fora do escopo, 7/8 mensagens de diálogo | 100/104 (96,2%); 101/104 (97,1%) corrigindo um rótulo errado do próprio teste |
| Rodada 3, na primeira execução (antes do glossário) | 70/74 (94,6%) |
| Todas as rodadas hoje (regressão) | 675/675, mas as rodadas 1 a 5 e as falhas da 6 já influenciaram o modelo |
| Bateria de 115 perguntas difíceis (erros de digitação, gírias, duas perguntas, seguimentos) | só 15 caem no fallback (antes eram 38), na maioria texto sem sentido ou resposta curta como "sim" |
| Entradas estranhas (vazio, 5.000 caracteres, emojis, tentativa de injeção) | 0 erros em 14 casos |

Considere a faixa de **94% a 97%** como a estimativa honesta de desempenho em perguntas novas. Observação de transparência: em versões anteriores deste projeto, alguns testes das rodadas 3 a 5 eram idênticos a exemplos de treino e inflaram os números então divulgados (97,9% e 96,5%); isso foi corrigido removendo esses testes e passando a verificar a duplicidade em todos eles.

Limitações conhecidas: perguntas fora do assunto muito próximas do MEI (ex.: *"imposto de renda de aposentado"*, *"seguro-desemprego de quem é CLT"*) ainda podem receber uma resposta do bot, e algumas frases ambíguas caem no `fallback` por segurança. O bot não gera texto novo: as respostas vêm sempre do JSON.

### Tom das respostas e glossário

As respostas foram escritas em linguagem simples e acolhedora (frases curtas, listas só quando ajudam, avisos de "calma" em situações de dívida e fraude). A intenção `glossario` explica siglas e termos (DAS, PGMEI, CNPJ, INSS, ICMS, ISS, eSocial, gov.br, FGTS, Simples Nacional, SIMEI, salário mínimo, carência, qualidade de segurado, remissão, dívida ativa, receita bruta e a diferença entre DAS e DASN), então perguntas como *"oq é DAS?"* têm resposta própria.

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
   - `fallback_ambiguo` *(opcional)*: mensagem usada quando a pessoa parece ter feito duas perguntas de uma vez.
   - `saudacao_inicial`: Mensagem exibida na abertura.
   - `fallback`: Resposta caso o bot não compreenda a pergunta.
   - `intencoes`: Lista de intenções:
     - **Intenção Fixa:** Contém `"tag"`, `"exemplos"` (ao menos 6 a 8 frases variadas) e `"respostas"`.
     - **Intenção Dinâmica:** Contém `"tag"`, `"exemplos"`, `"template_resposta"`, `"erro_entidade"` e `"fatos"` (dicionário de `"Chave": "Valor"`). Opcionalmente `"exige_todos_termos": true`. O `template_resposta` só pode usar `{entidade}` e `{valor}` (o `loader` valida isso). Dica: quando a própria entidade é o que identifica a intenção (ex.: uma profissão), inclua exemplos de treino que contenham essas entidades.
3. Execute o chatbot apontando para a sua nova base:
   ```bash
   python main.py --base bases/cinema.json --debug
   ```
