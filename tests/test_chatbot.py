"""
Testes unitários para o pré-processador, carregador de bases e motor NLP.
"""

import json
import tempfile
import unittest
from pathlib import Path

from src.engine import ChatbotEngine
from src.loader import load_base
from src.preprocessor import normalizar


def _base_minima() -> dict:
    """Retorna uma base mínima válida para testes isolados do motor e do loader."""
    return {
        "nome_bot": "Teste-Bot",
        "limiar_confianca": 0.30,
        "margem_minima": 0.05,
        "saudacao_inicial": "Olá!",
        "fallback": "Não entendi.",
        "fallback_ambiguo": "Mande uma pergunta por vez.",
        "intencoes": [
            {
                "tag": "saudacao",
                "exemplos": ["oi", "ola", "bom dia", "boa tarde", "tudo bem"],
                "respostas": ["Oi!"],
            },
            {
                "tag": "ocupacao_mei",
                "exemplos": [
                    "eletricista pode ser mei",
                    "programador pode ser mei",
                    "pedreiro pode abrir mei",
                    "profissao pode ser mei",
                    "quem trabalha como pode ser mei",
                ],
                "template_resposta": "{entidade}: {valor}",
                "erro_entidade": "Qual profissão você quer consultar?",
                "exige_todos_termos": True,
                "fatos": {
                    "eletricista": "Pode ser MEI.",
                    "desenvolvedor de software": "Não pode ser MEI.",
                },
            },
            {
                "tag": "valor_das",
                "exemplos": [
                    "quanto pago de das comercio",
                    "valor do das servicos",
                    "qual o valor mensal do das",
                    "quanto custa o boleto das",
                    "valor do das caminhoneiro",
                ],
                "template_resposta": "Para {entidade}, o valor é {valor}.",
                "erro_entidade": "Informe se é comércio, serviços ou caminhoneiro.",
                "exige_todos_termos": True,
                "fatos": {
                    "comercio": "R$ 82,05",
                    "servicos": "R$ 86,05",
                    "industria": "R$ 82,05",
                },
            },
        ],
    }


class TestPreprocessor(unittest.TestCase):
    """Testes da função normalizar."""

    def test_remove_acentos_pontuacao_e_espacos(self) -> None:
        self.assertEqual(
            normalizar("  Olá,   Ação & Café_2026?! "),
            "ola acao cafe 2026",
        )

    def test_entrada_vazia(self) -> None:
        self.assertEqual(normalizar(""), "")
        self.assertEqual(normalizar("...!!!"), "")


class TestLoader(unittest.TestCase):
    """Testes de carregamento e validação de bases JSON."""

    def test_carrega_bases_do_projeto(self) -> None:
        mei = load_base("bases/mei.json")
        self.assertEqual(mei["nome_bot"], "MEI-Bot")
        self.assertGreater(len(mei["intencoes"]), 0)

        f1 = load_base("bases/f1.json")
        self.assertEqual(f1["nome_bot"], "F1-Bot")

    def test_arquivo_inexistente(self) -> None:
        with self.assertRaises(FileNotFoundError):
            load_base("bases/nao_existe.json")

    def test_valida_erros_de_contrato(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            caminho = Path(tmp) / "invalida.json"

            # Placeholder proibido no template_resposta
            base = _base_minima()
            base["intencoes"][1]["template_resposta"] = "{entidade} - {invalido}"
            caminho.write_text(json.dumps(base), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_base(caminho)

            # Tag duplicada
            base = _base_minima()
            base["intencoes"].append(base["intencoes"][0].copy())
            caminho.write_text(json.dumps(base), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_base(caminho)

            # Intenção com respostas e fatos ao mesmo tempo
            base = _base_minima()
            base["intencoes"][1]["respostas"] = ["Conflito"]
            caminho.write_text(json.dumps(base), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_base(caminho)


class TestChatbotEngine(unittest.TestCase):
    """Testes comportamentais do motor NLP."""

    def setUp(self) -> None:
        self.engine = ChatbotEngine(_base_minima())

    def test_entrada_vazia_retorna_fallback(self) -> None:
        res = self.engine.processar("   ??? ")
        self.assertEqual(res["intencao"], "desconhecida")
        self.assertEqual(res["resposta"], "Não entendi.")

    def test_intencao_fixa_e_dinamica_com_fuzzy(self) -> None:
        res_oi = self.engine.processar("bom dia")
        self.assertEqual(res_oi["intencao"], "saudacao")
        self.assertEqual(res_oi["resposta"], "Oi!")

        # Erro de digitação em palavra longa ("eletrisista" -> "eletricista")
        res_fuzzy = self.engine.processar("eletrisista pode ser mei?")
        self.assertEqual(res_fuzzy["intencao"], "ocupacao_mei")
        self.assertEqual(res_fuzzy["entidade_encontrada"], "eletricista")
        self.assertIn("Pode ser MEI.", res_fuzzy["resposta"])

    def test_erro_entidade_quando_nao_encontra_fato(self) -> None:
        res = self.engine.processar("astronauta pode ser mei?")
        self.assertEqual(res["intencao"], "ocupacao_mei")
        self.assertIsNone(res["entidade_encontrada"])
        self.assertEqual(res["resposta"], "Qual profissão você quer consultar?")

    def test_seguimento_de_conversa_e_reset(self) -> None:
        r1 = self.engine.processar("quanto pago de das comercio")
        self.assertEqual(r1["intencao"], "valor_das")
        self.assertEqual(r1["entidade_encontrada"], "comercio")

        # Pergunta curta aproveitando o contexto da última intenção dinâmica
        r2 = self.engine.processar("e industria?")
        self.assertEqual(r2["intencao"], "valor_das")
        self.assertEqual(r2["entidade_encontrada"], "industria")
        self.assertIn("R$ 82,05", r2["resposta"])

        # Sem contexto (ou após reset), uma palavra solta não deve depender do histórico
        self.engine.resetar_contexto()
        r3 = self.engine.processar("e industria?", usar_contexto=False)
        self.assertNotIn("R$ 82,05", r3["resposta"])


if __name__ == "__main__":
    unittest.main()
