"""
Script de avaliação de métricas de Inteligência Artificial para o Chatbot Especialista.

Executa validação cruzada estratificada sobre os exemplos de treino da base de conhecimento
e calcula:
- Acurácia geral
- Relatório de classificação detalhado (Precisão, Recall, F1-Score e Suporte)
- Matriz de confusão formatada em formato tabular

Opcionalmente (--testes), roda um conjunto de perguntas de teste escritas à parte do treino,
verificando intenção, conteúdo da resposta e a recusa correta de perguntas fora do escopo.
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from src.engine import ChatbotEngine
from src.loader import load_base
from src.preprocessor import normalizar

# Tag usada nas bases para perguntas que o bot deve recusar
TAG_FORA_DO_ESCOPO = "fora_do_escopo"


def parse_arguments() -> argparse.Namespace:
    """Configura e processa os argumentos de linha de comando."""
    parser = argparse.ArgumentParser(
        description="Avaliação de métricas (Acurácia, F1-Score, Matriz de Confusão) do Chatbot Especialista."
    )
    parser.add_argument(
        "--base",
        type=str,
        default="bases/mei.json",
        help="Caminho do arquivo JSON da base de conhecimento (padrão: bases/mei.json)",
    )
    parser.add_argument(
        "--rodada",
        type=int,
        default=None,
        help="Com --testes, roda apenas os testes de uma rodada (campo 'rodada' do JSON de testes)",
    )
    parser.add_argument(
        "--testes",
        type=str,
        default=None,
        help="Caminho de um JSON com perguntas de teste (ex.: bases/mei_testes.json)",
    )
    return parser.parse_args()


def imprimir_matriz_confusao(cm: List[List[int]], labels: List[str]) -> None:
    """
    Imprime uma matriz de confusão perfeitamente formatada e legível no terminal.
    """
    largura_prefixo = max(len(f"[{i:02d}] {lbl}") for i, lbl in enumerate(labels)) + 2
    largura_coluna = 8

    # Cabeçalho das colunas numeradas
    colunas_header = "".join(f"{i:>{largura_coluna}}" for i in range(len(labels)))
    print(f"\n{'Matriz de Confusão:':<{largura_prefixo}} {colunas_header}")
    print("-" * (largura_prefixo + 1 + largura_coluna * len(labels)))

    for i, (label, linha) in enumerate(zip(labels, cm)):
        prefixo = f"[{i:02d}] {label}"
        linha_formatada = "".join(f"{val:>{largura_coluna}}" for val in linha)
        print(f"{prefixo:<{largura_prefixo}} {linha_formatada}")

    print("\nLegenda das classes preditas (colunas 00 a {:02d}):".format(len(labels) - 1))
    for i, label in enumerate(labels):
        print(f"  [{i:02d}] = {label}")


def avaliar_testes(
    engine: ChatbotEngine, caminho_testes: Path, rodada: Optional[int] = None
) -> None:
    """
    Executa perguntas de teste (independentes dos exemplos de treino) no motor completo.

    Cada teste tem: "pergunta", "intencao" (tag esperada ou "fora_do_escopo"), opcionalmente
    "resposta_contem" (trecho que deve aparecer na resposta) e "rodada" (quando o teste foi
    escrito; testes de rodadas antigas já influenciaram o modelo e servem como regressão).

    Regras de acerto:
    - Pergunta dentro do escopo: a intenção predita deve ser a esperada, o bot não pode
      cair no fallback e, se houver "resposta_contem", o trecho deve estar na resposta.
    - Pergunta fora do escopo: o bot acerta se recusar (intenção fora_do_escopo ou fallback).
    """
    with open(caminho_testes, "r", encoding="utf-8") as f:
        conteudo = json.load(f)
    testes: List[Dict[str, Any]] = conteudo.get("testes", [])
    dialogos: List[Dict[str, Any]] = conteudo.get("dialogos", [])
    if rodada is not None:
        testes = [t for t in testes if t.get("rodada") == rodada]
        dialogos = [d for d in dialogos if d.get("rodada") == rodada]
    por_rodada: Dict[Any, List[int]] = {}  # rodada -> [acertos, total]

    total_dentro = acertos_dentro = 0
    total_fora = acertos_fora = 0
    falhas: List[str] = []

    for teste in testes:
        pergunta = teste["pergunta"]
        esperada = teste["intencao"]
        trecho = teste.get("resposta_contem")
        res = engine.processar(pergunta, usar_contexto=False)
        caiu_no_fallback = res["resposta"] in (engine.fallback, engine.fallback_ambiguo)
        recusou = res["intencao"] == TAG_FORA_DO_ESCOPO or caiu_no_fallback

        contagem = por_rodada.setdefault(teste.get("rodada", "?"), [0, 0])
        contagem[1] += 1
        if esperada == TAG_FORA_DO_ESCOPO:
            total_fora += 1
            if recusou:
                acertos_fora += 1
                contagem[0] += 1
            else:
                falhas.append(
                    f"[FORA DO ESCOPO respondido] '{pergunta}' -> {res['intencao']} "
                    f"({res['confianca'] * 100:.1f}%)"
                )
        else:
            total_dentro += 1
            ok = res["intencao"] == esperada and not caiu_no_fallback
            if ok and trecho is not None:
                ok = normalizar(trecho) in normalizar(res["resposta"])
            if ok:
                acertos_dentro += 1
                contagem[0] += 1
            else:
                motivo = "fallback" if caiu_no_fallback else res["intencao"]
                extra = f" | faltou trecho '{trecho}'" if (res["intencao"] == esperada and trecho) else ""
                falhas.append(
                    f"[ESPERADO {esperada}] '{pergunta}' -> {motivo} "
                    f"({res['confianca'] * 100:.1f}%, margem {res['margem'] * 100:.1f}%){extra}"
                )

    # Diálogos: várias mensagens em sequência, com o contexto da conversa ativo
    total_dialogos = acertos_dialogos = 0
    for dialogo in dialogos:
        engine.resetar_contexto()
        contagem_d = por_rodada.setdefault(dialogo.get("rodada", "?"), [0, 0])
        for turno in dialogo["turnos"]:
            total_dialogos += 1
            contagem_d[1] += 1
            res = engine.processar(turno["pergunta"], usar_contexto=True)
            ok = res["resposta"] not in (engine.fallback, engine.fallback_ambiguo)
            if "intencao" in turno:
                ok = ok and res["intencao"] == turno["intencao"]
            if ok and turno.get("resposta_contem"):
                ok = normalizar(turno["resposta_contem"]) in normalizar(res["resposta"])
            if ok:
                acertos_dialogos += 1
                contagem_d[0] += 1
            else:
                falhas.append(
                    f"[DIÁLOGO '{dialogo.get('nome', '?')}'] '{turno['pergunta']}' -> "
                    f"{res['intencao']} ({res['confianca'] * 100:.1f}%)"
                )
        engine.resetar_contexto()

    print("\n" + "=" * 72)
    print("      TESTES COM PERGUNTAS INDEPENDENTES DO TREINO")
    print(f"      Arquivo: {caminho_testes}")
    print("=" * 72)
    if total_dentro:
        print(f"Dentro do escopo: {acertos_dentro}/{total_dentro} corretas "
              f"({acertos_dentro / total_dentro * 100:.1f}%)")
    if total_fora:
        print(f"Fora do escopo:   {acertos_fora}/{total_fora} recusadas corretamente "
              f"({acertos_fora / total_fora * 100:.1f}%)")
    if len(por_rodada) > 1 or (por_rodada and rodada is None):
        print("Por rodada: " + " | ".join(
            f"{r}: {a}/{n}" for r, (a, n) in sorted(por_rodada.items(), key=lambda kv: str(kv[0]))
        ))
    if total_dialogos:
        print(f"Diálogos:         {acertos_dialogos}/{total_dialogos} mensagens corretas "
              f"({acertos_dialogos / total_dialogos * 100:.1f}%)")
    total = total_dentro + total_fora + total_dialogos
    acertos = acertos_dentro + acertos_fora + acertos_dialogos
    if total:
        print(f"Total:            {acertos}/{total} ({acertos / total * 100:.1f}%)")
    if falhas:
        print("\nFalhas:")
        for linha in falhas:
            print(f"  - {linha}")
    print("=" * 72)


def main() -> None:
    """Fluxo de avaliação do modelo."""
    args = parse_arguments()
    caminho_base = Path(args.base)

    try:
        dados_base = load_base(caminho_base)
    except Exception as erro:
        print(f"[ERRO] Falha ao carregar a base de dados: {erro}", file=sys.stderr)
        sys.exit(1)

    intencoes = dados_base["intencoes"]
    X: List[str] = []
    y: List[str] = []

    for inc in intencoes:
        tag = inc["tag"]
        for ex in inc["exemplos"]:
            ex_norm = normalizar(ex)
            if ex_norm:
                X.append(ex_norm)
                y.append(tag)

    if not X:
        print("[ERRO] A base não contém exemplos válidos para avaliação.", file=sys.stderr)
        sys.exit(1)

    contagem_classes = Counter(y)
    menor_classe = min(contagem_classes.values())

    if menor_classe < 2:
        print(
            f"[ERRO] Todas as classes devem ter pelo menos 2 exemplos para validação cruzada. "
            f"Menor contagem encontrada: {menor_classe}",
            file=sys.stderr,
        )
        sys.exit(1)

    # Define o número de folds da validação cruzada estratificada (máximo 5)
    n_splits = min(5, menor_classe)

    # Mesmo pipeline usado pelo chatbot (fonte única em ChatbotEngine.criar_pipeline)
    pipeline = ChatbotEngine.criar_pipeline()

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    try:
        y_pred = cross_val_predict(pipeline, X, y, cv=skf)
    except Exception as erro:
        print(f"[ERRO] Falha ao executar a validação cruzada: {erro}", file=sys.stderr)
        sys.exit(1)

    acuracia = accuracy_score(y, y_pred)
    classes_ordenadas = sorted(list(set(y)))
    report = classification_report(
        y,
        y_pred,
        labels=classes_ordenadas,
        digits=4,
        zero_division=0,
    )
    cm = confusion_matrix(y, y_pred, labels=classes_ordenadas)

    print("=" * 72)
    print("      RELATÓRIO DE AVALIAÇÃO DE INTELIGÊNCIA ARTIFICIAL (NLP)")
    print(f"      Base avaliada: {caminho_base}")
    print(f"      Bot: {dados_base.get('nome_bot')}")
    print("=" * 72)
    print(f"Total de exemplos de treino: {len(X)}")
    print(f"Total de intenções/classes:  {len(classes_ordenadas)}")
    print(f"Estratégia de validação:     Validação Cruzada Estratificada ({n_splits}-Folds)")
    print("-" * 72)
    print(f">>> ACURÁCIA GERAL: {acuracia * 100:.2f}% ({accuracy_score(y, y_pred, normalize=False)}/{len(X)} acertos)")
    print("-" * 72)
    print("\nRelatório de Classificação (Precision, Recall, F1-Score):")
    print(report)
    imprimir_matriz_confusao(cm.tolist(), classes_ordenadas)
    print("=" * 72)

    if args.testes:
        caminho_testes = Path(args.testes)
        if not caminho_testes.is_file():
            print(f"[ERRO] Arquivo de testes não encontrado: {caminho_testes}", file=sys.stderr)
            sys.exit(1)
        avaliar_testes(ChatbotEngine(dados_base), caminho_testes, args.rodada)


if __name__ == "__main__":
    main()
