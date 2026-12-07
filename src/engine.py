"""
Motor de inferência e Processamento de Linguagem Natural (NLP) do Chatbot Especialista.

Utiliza Machine Learning clássico (TF-IDF + Regressão Logística) do scikit-learn
treinado dinamicamente em tempo de execução ao inicializar a classe.
Suporta intenções fixas (respostas randômicas) e dinâmicas (extração de fatos/entidades).

Recursos opcionais controlados pela base JSON (todos retrocompatíveis):
- "margem_minima" (raiz): se a diferença de probabilidade entre a 1ª e a 2ª intenção
  mais prováveis for menor que esse valor, o bot está "em dúvida" e responde o fallback.
- "exige_todos_termos" (intenção dinâmica): a entidade só é aceita se TODAS as palavras
  da chave do fato aparecerem na frase (em qualquer ordem), sem casamento por palavra solta.
"""

import random
import re
from difflib import SequenceMatcher
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

from src.preprocessor import normalizar


class ChatbotEngine:
    """
    Motor central de PLN para classificação de intenções e extração de entidades.
    """

    # Probabilidade mínima para que uma intenção dinâmica "vice" seja consultada no
    # resgate de entidade (quando a entidade não é achada na intenção mais provável)
    PROB_MIN_RESGATE: float = 0.10

    # Tag da intenção que recusa perguntas fora do assunto da base
    TAG_FORA_DO_ESCOPO: str = "fora_do_escopo"

    # Seguimento de conversa: mensagens curtas (até N palavras) que só trazem a entidade
    # ("e para serviços?") reaproveitam a última intenção dinâmica respondida
    LIMITE_PALAVRAS_SEGUIMENTO: int = 8

    # Palavras que iniciam um seguimento explícito ("e para serviços?", "mas e o de comércio?")
    MARCADORES_SEGUIMENTO: Tuple[str, ...] = ("e ", "mas ", "tambem ", "entao ")

    # Em seguimento explícito, o contexto vence a intenção prevista se a confiança dela for menor que isto
    CONFIANCA_MAX_SEGUIMENTO: float = 0.80

    # Tolerância a erros de digitação nos termos das intenções com "exige_todos_termos":
    # a palavra digitada precisa ter ao menos MIN_LEN_FUZZY letras e similaridade >= CUTOFF_FUZZY
    MIN_LEN_FUZZY: int = 5
    CUTOFF_FUZZY: float = 0.86

    # Quando a entidade da intenção dinâmica foi encontrada na frase, ela é uma evidência
    # forte: aceita-se confiança de até (limiar x FATOR_LIMIAR_COM_ENTIDADE)
    FATOR_LIMIAR_COM_ENTIDADE: float = 0.5

    # Probabilidade mínima das duas intenções mais prováveis para considerar que a
    # pessoa fez duas perguntas de uma vez (usa a mensagem "fallback_ambiguo")
    PROB_MIN_AMBIGUA: float = 0.20

    def __init__(self, dados_base: Dict[str, Any]) -> None:
        """
        Inicializa e treina o pipeline de Machine Learning em tempo de execução.

        Args:
            dados_base: Dicionário contendo a base de conhecimento validada pelo loader.
        """
        self.nome_bot: str = dados_base["nome_bot"]
        self.limiar_confianca: float = float(dados_base["limiar_confianca"])
        self.saudacao_inicial: str = dados_base["saudacao_inicial"]
        self.fallback: str = dados_base["fallback"]
        self.intencoes: List[Dict[str, Any]] = dados_base["intencoes"]

        # Mapa rápido de tags para os metadados da intenção
        self.intencoes_map: Dict[str, Dict[str, Any]] = {
            inc["tag"]: inc for inc in self.intencoes
        }

        # Índice pré-calculado de fatos normalizados para cada intenção dinâmica
        # Estrutura: tag -> list of (chave_normalizada, chave_original, valor)
        # Ordenado por comprimento decrescente da chave normalizada para casamento mais específico
        self.fatos_index: Dict[str, List[Tuple[str, str, str]]] = {}
        self._construir_indice_fatos()

        # Margem mínima entre a 1ª e a 2ª intenção mais prováveis (0.0 = desativada)
        self.margem_minima: float = float(dados_base.get("margem_minima", 0.0))

        # Mensagem usada quando a pessoa parece ter feito mais de uma pergunta ao mesmo tempo
        self.fallback_ambiguo: str = dados_base.get("fallback_ambiguo", self.fallback)

        # Contexto da conversa: última intenção dinâmica respondida (para seguimentos curtos)
        self._tag_contexto: Optional[str] = None

        # Pipeline Scikit-Learn: TF-IDF (palavras + caracteres) + Regressão Logística balanceada
        self.pipeline: Pipeline = self.criar_pipeline()

        # Treinamento imediato na inicialização
        self._treinar()

    @staticmethod
    def criar_pipeline() -> Pipeline:
        """
        Cria o pipeline de ML (usado tanto pelo chatbot quanto pelo evaluate.py,
        garantindo que a avaliação meça exatamente o modelo que roda no chat).

        Características:
        - TF-IDF de palavras (unigramas e bigramas) + TF-IDF de n-gramas de caracteres
          (2 a 4, dentro das fronteiras de palavra), o que torna o modelo tolerante a
          erros de digitação e a variações como "aposentadoria"/"aposentar".
        - Regressão Logística (C=10.0) com class_weight="balanced", para que classes com
          mais exemplos não dominem as demais.

        Returns:
            Pipeline scikit-learn pronto para fit/predict_proba.
        """
        return Pipeline(
            [
                (
                    "tfidf",
                    FeatureUnion(
                        [
                            (
                                "palavras",
                                TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
                            ),
                            (
                                "caracteres",
                                TfidfVectorizer(
                                    analyzer="char_wb",
                                    ngram_range=(2, 4),
                                    sublinear_tf=True,
                                ),
                            ),
                        ]
                    ),
                ),
                (
                    "clf",
                    LogisticRegression(
                        C=10.0,
                        max_iter=3000,
                        class_weight="balanced",
                        random_state=42,
                    ),
                ),
            ]
        )

    def _construir_indice_fatos(self) -> None:
        """
        Indexa e normaliza as chaves do dicionário de fatos das intenções dinâmicas,
        ordenando-as pelo tamanho do texto para priorizar correspondências mais longas.
        """
        for inc in self.intencoes:
            tag = inc["tag"]
            if "fatos" in inc and isinstance(inc["fatos"], dict):
                itens_fatos = []
                for chave_orig, valor in inc["fatos"].items():
                    chave_norm = normalizar(str(chave_orig))
                    itens_fatos.append((chave_norm, str(chave_orig), str(valor)))

                if inc.get("exige_todos_termos", False):
                    # Chaves com mais palavras são mais específicas: vêm primeiro
                    itens_fatos.sort(
                        key=lambda item: (len(item[0].split()), len(item[0])),
                        reverse=True,
                    )
                else:
                    # Ordena decrescente pelo comprimento da chave normalizada
                    itens_fatos.sort(key=lambda item: len(item[0]), reverse=True)
                self.fatos_index[tag] = itens_fatos

    def _treinar(self) -> None:
        """
        Prepara as frases de treino normalizadas e ajusta o modelo scikit-learn.
        """
        X: List[str] = []
        y: List[str] = []

        for inc in self.intencoes:
            tag = inc["tag"]
            for exemplo in inc["exemplos"]:
                exemplo_norm = normalizar(exemplo)
                if exemplo_norm:
                    X.append(exemplo_norm)
                    y.append(tag)

        if not X:
            raise ValueError("Não há exemplos válidos para treinamento da base.")

        self.pipeline.fit(X, y)

    def resetar_contexto(self) -> None:
        """Esquece a última intenção respondida (usado ao iniciar uma conversa nova)."""
        self._tag_contexto = None

    def _termo_presente(self, termo: str, palavras: set, fuzzy: bool) -> bool:
        """
        Verifica se um termo está entre as palavras da frase.

        Args:
            termo: Palavra normalizada da chave do fato.
            palavras: Conjunto de palavras da frase normalizada.
            fuzzy: Se True, aceita erros de digitação (palavras longas e muito parecidas).
        """
        if termo in palavras:
            return True
        if not fuzzy or len(termo) < self.MIN_LEN_FUZZY:
            return False
        for palavra in palavras:
            if (
                len(palavra) >= self.MIN_LEN_FUZZY
                and abs(len(palavra) - len(termo)) <= 2
                and SequenceMatcher(None, termo, palavra).ratio() >= self.CUTOFF_FUZZY
            ):
                return True
        return False

    def extrair_entidade(
        self, tag: str, texto_norm: str
    ) -> Tuple[Optional[str], Optional[str]]:
        """
        Busca uma entidade associada aos fatos da intenção dentro do texto normalizado.

        Modo padrão:
        1. Casamento exato da chave normalizada (respeitando fronteiras de palavra).
        2. Caso não encontre e a chave possua múltiplos termos (ex: 'Ayrton Senna'),
           busca termos identificadores individuais significativos (ex: 'senna').

        Modo estrito ("exige_todos_termos": true na intenção):
        todas as palavras da chave precisam estar na frase, em qualquer ordem. Primeiro
        tenta o casamento exato; se nada casar, repete a busca tolerando erros de digitação
        em palavras longas (ex.: "eletrisista" casa com "eletricista").

        Args:
            tag: Tag da intenção predita.
            texto_norm: Texto da mensagem do usuário já normalizado.

        Returns:
            Tupla (chave_original_encontrada, valor_correspondente) ou (None, None).
        """
        if tag not in self.fatos_index:
            return None, None

        if self.intencoes_map[tag].get("exige_todos_termos", False):
            palavras = set(texto_norm.split())
            for fuzzy in (False, True):
                for chave_norm, chave_orig, valor in self.fatos_index[tag]:
                    termos = chave_norm.split()
                    if termos and all(
                        self._termo_presente(termo, palavras, fuzzy) for termo in termos
                    ):
                        return chave_orig, valor
            return None, None

        # Passo 1: Casamento direto da chave inteira normalizada
        for chave_norm, chave_orig, valor in self.fatos_index[tag]:
            if not chave_norm:
                continue
            padrao = rf"(?<!\w){re.escape(chave_norm)}(?!\w)"
            if re.search(padrao, texto_norm):
                return chave_orig, valor

        # Passo 2: Casamento por termos identificadores (para nomes próprios compostos)
        for chave_norm, chave_orig, valor in self.fatos_index[tag]:
            termos = [t for t in chave_norm.split() if len(t) >= 4]
            for termo in termos:
                padrao = rf"(?<!\w){re.escape(termo)}(?!\w)"
                if re.search(padrao, texto_norm):
                    return chave_orig, valor

        return None, None

    @staticmethod
    def _resultado(
        resposta: str,
        texto_norm: str,
        intencao: str,
        confianca: float,
        margem: float,
        entidade: Optional[str],
    ) -> Dict[str, Any]:
        """Monta o dicionário de retorno padronizado de `processar`."""
        return {
            "resposta": resposta,
            "texto_normalizado": texto_norm,
            "intencao": intencao,
            "confianca": confianca,
            "margem": margem,
            "entidade_encontrada": entidade,
        }

    def _responder_dinamica(
        self,
        tag: str,
        entidade: Optional[str],
        valor: Optional[str],
        texto_norm: str,
        confianca: float,
        margem: float,
    ) -> Dict[str, Any]:
        """Formata a resposta de uma intenção dinâmica e atualiza o contexto da conversa."""
        config = self.intencoes_map[tag]
        self._tag_contexto = tag
        if entidade is not None and valor is not None:
            template = config.get("template_resposta", "{entidade}: {valor}")
            texto = template.format(entidade=entidade, valor=valor)
            return self._resultado(texto, texto_norm, tag, confianca, margem, entidade)
        texto = config.get("erro_entidade", self.fallback)
        return self._resultado(texto, texto_norm, tag, confianca, margem, None)

    def processar(self, mensagem: str, usar_contexto: bool = True) -> Dict[str, Any]:
        """
        Processa uma mensagem do usuário:
        1. Normaliza a entrada.
        2. Classifica a intenção via TF-IDF + Logistic Regression.
        3. Avalia o limiar de confiança e a margem (com exceções descritas abaixo).
        4. Resolve intenção fixa ou dinâmica (com extração de entidade).

        Comportamentos adicionais (todos retrocompatíveis):
        - Seguimento de conversa: se o modelo está em dúvida (ou recusou como fora do escopo, ou
          a mensagem começa com "e ", "mas "...) e ela é curta e traz a entidade da última
          intenção dinâmica respondida (ex.: "e para serviços?"), reaproveita essa intenção.
        - Entidade como evidência: em intenção dinâmica estrita, se a entidade foi encontrada
          na frase, aceita-se confiança menor que o limiar (até a metade dele).
        - Duas perguntas de uma vez: se as duas intenções mais prováveis têm probabilidade
          parecida e relevante, usa a mensagem "fallback_ambiguo" (se existir na base).

        Args:
            mensagem: Texto digitado pelo usuário.
            usar_contexto: Se False, ignora e não altera o contexto da conversa
                (útil para avaliar perguntas isoladas).

        Returns:
            Dicionário com:
                - resposta (str)
                - texto_normalizado (str)
                - intencao (str)
                - confianca (float)
                - margem (float): diferença entre a 1ª e a 2ª intenção mais prováveis
                - entidade_encontrada (Optional[str])
        """
        texto_norm = normalizar(mensagem)

        # Se a mensagem for vazia após normalização
        if not texto_norm:
            return self._resultado(self.fallback, "", "desconhecida", 0.0, 0.0, None)

        # Obtenção das probabilidades de todas as classes
        probabilidades = self.pipeline.predict_proba([texto_norm])[0]
        classes = self.pipeline.classes_
        ordem = np.argsort(probabilidades)[::-1]

        intencao_predita = str(classes[ordem[0]])
        confianca = float(probabilidades[ordem[0]])

        # Margem entre a 1ª e a 2ª intenção mais prováveis (mede o quanto o modelo está em dúvida)
        if len(ordem) > 1:
            segunda_tag = str(classes[ordem[1]])
            segunda_prob = float(probabilidades[ordem[1]])
            margem = confianca - segunda_prob
        else:
            segunda_tag, segunda_prob, margem = "", 0.0, 1.0

        em_duvida = confianca < self.limiar_confianca or margem < self.margem_minima

        # Seguimento de conversa ("e para serviços?"): só a entidade da última intenção dinâmica
        if (
            usar_contexto
            and self._tag_contexto is not None
            and len(texto_norm.split()) <= self.LIMITE_PALAVRAS_SEGUIMENTO
            and (
                em_duvida
                or intencao_predita == self.TAG_FORA_DO_ESCOPO
                or (
                    texto_norm.startswith(self.MARCADORES_SEGUIMENTO)
                    and confianca < self.CONFIANCA_MAX_SEGUIMENTO
                )
            )
        ):
            ent_ctx, val_ctx = self.extrair_entidade(self._tag_contexto, texto_norm)
            if ent_ctx is not None:
                return self._responder_dinamica(
                    self._tag_contexto, ent_ctx, val_ctx, texto_norm, confianca, margem
                )

        # Entidade encontrada é evidência forte: aceita confiança um pouco abaixo do limiar
        entidade_previa: Optional[str] = None
        valor_previo: Optional[str] = None
        if (
            em_duvida
            and intencao_predita in self.fatos_index
            and self.intencoes_map[intencao_predita].get("exige_todos_termos", False)
            and confianca >= self.limiar_confianca * self.FATOR_LIMIAR_COM_ENTIDADE
        ):
            entidade_previa, valor_previo = self.extrair_entidade(intencao_predita, texto_norm)
            if entidade_previa is not None:
                em_duvida = False

        # Modelo em dúvida: fallback (ou pedido para separar duas perguntas)
        if em_duvida:
            mensagem_duvida = self.fallback
            duas_perguntas = (
                confianca >= self.PROB_MIN_AMBIGUA
                and segunda_prob >= self.PROB_MIN_AMBIGUA
                and self.TAG_FORA_DO_ESCOPO not in (intencao_predita, segunda_tag)
            )
            if duas_perguntas:
                mensagem_duvida = self.fallback_ambiguo
            return self._resultado(
                mensagem_duvida, texto_norm, intencao_predita, confianca, margem, None
            )

        intencao_config = self.intencoes_map[intencao_predita]

        # Caso 1: Intenção Fixa (sorteia uma das respostas da lista)
        if "respostas" in intencao_config:
            if usar_contexto:
                self._tag_contexto = None
            resposta_escolhida = random.choice(intencao_config["respostas"])
            return self._resultado(
                resposta_escolhida, texto_norm, intencao_predita, confianca, margem, None
            )

        # Caso 2: Intenção Dinâmica (busca fato/entidade)
        if entidade_previa is not None:
            entidade, valor = entidade_previa, valor_previo
        else:
            entidade, valor = self.extrair_entidade(intencao_predita, texto_norm)

        # Resgate: se a entidade não está na intenção mais provável, tenta as demais
        # intenções dinâmicas com probabilidade relevante (da mais para a menos provável)
        if entidade is None:
            for indice in ordem:
                tag_vice = str(classes[indice])
                if tag_vice == intencao_predita:
                    continue
                if float(probabilidades[indice]) < self.PROB_MIN_RESGATE:
                    break
                if tag_vice not in self.fatos_index:
                    continue
                ent_vice, val_vice = self.extrair_entidade(tag_vice, texto_norm)
                if ent_vice is not None:
                    intencao_predita = tag_vice
                    entidade, valor = ent_vice, val_vice
                    break

        resultado = self._responder_dinamica(
            intencao_predita, entidade, valor, texto_norm, confianca, margem
        )
        if not usar_contexto:
            self._tag_contexto = None
        return resultado
