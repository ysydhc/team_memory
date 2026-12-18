"""Unit tests for `/v1/decisions` client, egress secret firewall, model routing, and smart gate."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from team_memory.config import LLMConfig, RerankerConfig, RerankerDecisionsConfig, RerankerOllamaLLMConfig
from team_memory.reranker.decisions_provider import DecisionsRerankerProvider
from team_memory.reranker.factory import create_reranker
from team_memory.reranker.ollama_llm_provider import OllamaLLMRerankerProvider
from team_memory.services.analysis.contradiction_detector import ContradictionPair, _validate_with_llm
from team_memory.services.llm.decisions_client import (
    DecisionBlockedError,
    DecisionQuestion,
    DecisionsClient,
    infer_decisions_protocol,
    infer_model_backend,
    is_decision_model,
)
from team_memory.services.llm.egress_guard import (
    SecretEgressForbiddenError,
    assert_egress_safe,
    assert_file_path_egress_safe,
    scan_egress_secrets,
)
from team_memory.services.llm.llm_client import LLMClient
from team_memory.services.search.search_pipeline import SearchPipeline, SearchRequest, SearchResultItem


class TestModelCapabilityRouting:
    """Verify automatic routing between `/v1/decisions` and normal chat models."""

    def test_infer_model_backend_distinguishes_decision_and_chat_models(self):
        assert is_decision_model("gemini-decision-2") is True
        assert infer_model_backend("gemini-decision-2") == "decisions_google"
        assert infer_model_backend("vertex_ai/gemini-decision-2") == "decisions_google"
        assert infer_model_backend("custom-gemini-decision-2") == "decisions_google"

        assert is_decision_model("gpt-6-luna") is True
        assert infer_model_backend("gpt-6-luna") == "decisions_openai"
        assert infer_model_backend("azure-gpt-6-luna-decisions") == "decisions_openai"
        assert infer_decisions_protocol("azure-gpt-6-luna-decisions") == "openai"

        assert is_decision_model("gemini-2.5-flash") is False
        assert infer_model_backend("gemini-2.5-flash") == "chat"
        assert infer_model_backend("gpt-4o-mini") == "chat"
        assert infer_model_backend("qwen2.5:7b") == "chat"

    def test_factory_auto_switches_provider_based_on_configured_model(self):
        # 1. provider=auto + decision model -> DecisionsRerankerProvider
        r_dec = create_reranker(
            RerankerConfig(provider="auto"),
            LLMConfig(model="gemini-decision-2", base_url="https://example.invalid/v1"),
        )
        assert isinstance(r_dec, DecisionsRerankerProvider)
        assert r_dec.client.protocol == "google"

        # 2. provider=auto + normal chat model -> OllamaLLMRerankerProvider
        r_chat = create_reranker(
            RerankerConfig(provider="auto"),
            LLMConfig(model="gpt-4o-mini", base_url="https://example.invalid/v1"),
        )
        assert isinstance(r_chat, OllamaLLMRerankerProvider)

        # 3. provider=ollama_llm + decision model -> auto-upgrades to DecisionsRerankerProvider
        r_upgraded = create_reranker(
            RerankerConfig(
                provider="ollama_llm",
                ollama_llm=RerankerOllamaLLMConfig(model="azure-gpt-6-luna-decisions"),
            ),
            LLMConfig(base_url="https://example.invalid/v1"),
        )
        assert isinstance(r_upgraded, DecisionsRerankerProvider)
        assert r_upgraded.client.protocol == "openai"

        # 4. provider=decisions + normal chat model (protocol=auto) -> falls back to chat reranker
        #    while preserving decisions.model and decisions.api_key / api_key_env
        with patch.dict("os.environ", {"CUSTOM_RERANK_API_KEY": "test-env-scoped-token"}, clear=False):
            r_fallback = create_reranker(
                RerankerConfig(
                    provider="auto",
                    decisions=RerankerDecisionsConfig(
                        model="gpt-4o-mini",
                        protocol="auto",
                        api_key_env="CUSTOM_RERANK_API_KEY",
                    ),
                    ollama_llm=RerankerOllamaLLMConfig(model="gemini-decision-2"),
                ),
                LLMConfig(base_url="http://localhost:11434"),
            )
        assert isinstance(r_fallback, OllamaLLMRerankerProvider)
        assert r_fallback._model == "gpt-4o-mini"
        assert r_fallback._api_key == "test-env-scoped-token"

        # 5. cache_signature invalidates when auto-routed chat model or fallback llm model changes
        sig_a = RerankerConfig(
            provider="auto",
            ollama_llm=RerankerOllamaLLMConfig(model="gpt-4o-mini"),
        ).cache_signature()
        sig_b = RerankerConfig(
            provider="auto",
            ollama_llm=RerankerOllamaLLMConfig(model="qwen2.5:14b"),
        ).cache_signature()
        sig_c = RerankerConfig(provider="auto").cache_signature(LLMConfig(model="gpt-4o-mini"))
        sig_d = RerankerConfig(provider="auto").cache_signature(LLMConfig(model="gemini-decision-2"))
        assert sig_a != sig_b
        assert sig_c != sig_d


class TestSecretEgressFirewall:
    """Verify strict hard-blocking of private keys, tokens, and API secrets."""

    def test_blocks_private_keys_and_real_tokens(self):
        pem = "-----BEGIN " + "RSA PRIVATE KEY-----\nMIIEpAIBAAKCAQEA..."
        with pytest.raises(SecretEgressForbiddenError, match="private_key_block"):
            assert_egress_safe(pem)

        real_sk = "sk-" + "A9b8C7d6E5f4G3h2J1k0L9m8N7p6"
        with pytest.raises(SecretEgressForbiddenError, match="sk_api_key"):
            assert_egress_safe({"query": f"Why did {real_sk} fail?"})

        jwt_tok = (
            "eyJhbGciOiJIUzI1NiJ9."
            + "eyJzdWIiOiJ1c2VyMTIzIn0."
            + "SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c"
        )
        with pytest.raises(SecretEgressForbiddenError, match="jwt_or_ugate_token"):
            assert_egress_safe([jwt_tok])

        assigned = "ugate_" + 'token = "' + "9f8e7d6c5b4a392817263544abcde12345" + '"'
        with pytest.raises(SecretEgressForbiddenError, match="assigned_ugate_token"):
            assert_egress_safe(assigned)

        unquoted_hex = "api_" + "key=" + "abcdef1234567890abcdef1234567890"
        with pytest.raises(SecretEgressForbiddenError, match="assigned_api_key"):
            assert_egress_safe(unquoted_hex)

        unquoted_pwd = "pass" + "word=" + "strongpassword123"
        with pytest.raises(SecretEgressForbiddenError, match="assigned_password"):
            assert_egress_safe(unquoted_pwd)

        opaque_bearer = "Authorization: Bearer " + "Q1w2E3r4T5y6U7i8O9p0A1s2D3f4"
        with pytest.raises(SecretEgressForbiddenError, match="bearer_token"):
            assert_egress_safe(opaque_bearer)

        smuggled_mime = {"mime_type": "text/plain", "data": pem}
        with pytest.raises(SecretEgressForbiddenError, match="private_key_block"):
            assert_egress_safe(smuggled_mime)

        spoofed_png_mime = {"mime_type": "image/png", "data": pem}
        with pytest.raises(SecretEgressForbiddenError, match="private_key_block"):
            assert_egress_safe(spoofed_png_mime)

        import base64 as _b64

        png_prefixed_bearer = {
            "mime_type": "image/png",
            "data": _b64.b64encode(
                b"\x89PNG\r\n\x1a\nAuthorization: Bearer " + b"Q1w2E3r4T5y6U7i8O9p0A1s2D3f4"
            ).decode("ascii"),
        }
        with pytest.raises(SecretEgressForbiddenError, match="bearer_token"):
            assert_egress_safe(png_prefixed_bearer)

        prefixed_env = "GATEWAY_API_" + "KEY=" + "Q1w2E3r4T5y6U7i8O9p0A1s2D3f4"
        with pytest.raises(SecretEgressForbiddenError, match="assigned_api_key"):
            assert_egress_safe(prefixed_env)

        prefixed_dict = {"GATEWAY_API_" + "KEY": "Q1w2E3r4T5y6U7i8O9p0A1s2D3f4"}
        with pytest.raises(SecretEgressForbiddenError, match="assigned_api_key"):
            assert_egress_safe(prefixed_dict)

        paren_pwd = "pass" + "word=" + "Q1w2E3r4T5y6U7i8O9p0(suffix)"
        with pytest.raises(SecretEgressForbiddenError, match="assigned_password"):
            assert_egress_safe(paren_pwd)

        quoted_json = '{"pass' + 'word": "' + "A1b2C3d4E5f6G7h8J9k0" + '"}'
        with pytest.raises(SecretEgressForbiddenError, match="assigned_password"):
            assert_egress_safe(quoted_json)

        dict_cred = {"api" + "_key": "K9m8N7b6V5c4X3z2L1q0P9o8"}
        with pytest.raises(SecretEgressForbiddenError, match="assigned_api_key"):
            assert_egress_safe(dict_cred)

    def test_allows_safe_code_and_placeholders(self):
        safe_payload = {
            "query": "How to configure ${GATEWAY_API_KEY} in config.yaml?",
            "doc": "Set api_key: ${OPENAI_API_KEY} or sk-placeholder in .env.example",
        }
        assert scan_egress_secrets(safe_payload) == []
        assert_egress_safe(safe_payload)
        assert_file_path_egress_safe(".env.example")
        assert_file_path_egress_safe("/tmp/screenshot.png")

        with pytest.raises(SecretEgressForbiddenError, match="forbidden_file"):
            assert_file_path_egress_safe("/etc/ssl/server.key")
        with pytest.raises(SecretEgressForbiddenError, match="forbidden_file"):
            assert_file_path_egress_safe("~/.config/inapp-all/scripts.env")

    def test_blocks_symlink_to_forbidden_file(self, tmp_path):
        secret_target = tmp_path / "scripts.env"
        secret_target.write_text("X=1", encoding="utf-8")
        harmless_link = tmp_path / "frame.png"
        harmless_link.symlink_to(secret_target)
        with pytest.raises(SecretEgressForbiddenError, match="forbidden_file"):
            assert_file_path_egress_safe(harmless_link)

    @pytest.mark.asyncio
    async def test_decisions_and_chat_clients_never_touch_network_on_secret(self):
        mock_http = AsyncMock(spec=httpx.AsyncClient)
        dec_client = DecisionsClient(
            base_url="https://example.invalid/v1",
            model="gemini-decision-2",
            api_key="dummy",
            http_client=mock_http,
        )
        secret_input = "-----BEGIN " + "OPENSSH PRIVATE KEY-----\nb3BlbnNzaC1rZXktdjE="
        with pytest.raises(SecretEgressForbiddenError):
            await dec_client.decide(
                secret_input,
                [DecisionQuestion(name="q1", kind="boolean", instructions="Is valid?")],
            )
        # Also block secrets hidden inside question choices/levels/descriptions
        leaked_sk = "sk-" + "Q1w2E3r4T5y6U7i8O9p0A1s2D3f4"
        with pytest.raises(SecretEgressForbiddenError):
            await dec_client.decide(
                "clean input",
                [
                    DecisionQuestion(
                        name="q_choice",
                        kind="choice",
                        instructions="Pick one",
                        choices={"a": f"Use {leaked_sk}", "b": "Skip"},
                    )
                ],
            )
        mock_http.post.assert_not_called()

        chat_client = LLMClient(base_url="https://example.invalid/v1", model="gpt-4o-mini", api_key="dummy")
        with patch("httpx.AsyncClient.post", new_callable=AsyncMock) as chat_post:
            with pytest.raises(SecretEgressForbiddenError):
                await chat_client.chat("system", secret_input)
            chat_post.assert_not_called()


class TestDecisionsProtocolsAndReranker:
    """Verify Google/OpenAI schema translation, safety block handling, and reranking."""

    @pytest.mark.asyncio
    async def test_google_protocol_and_safety_block_detection(self):
        mock_http = AsyncMock(spec=httpx.AsyncClient)
        blocked_resp = MagicMock(spec=httpx.Response)
        blocked_resp.status_code = 200
        blocked_resp.raise_for_status = MagicMock()
        blocked_resp.json.return_value = {
            "prompt_feedback": {"block_reason": "SAFETY"},
            "answers": {},
            "usage": {"total_input_tokens": 77, "total_output_tokens": 0},
        }
        mock_http.post.return_value = blocked_resp

        client = DecisionsClient(
            base_url="https://example.invalid/v1",
            model="gemini-decision-2",
            http_client=mock_http,
        )
        with patch("team_memory.services.llm.decisions_client.record_usage_async") as usage_mock:
            with pytest.raises(DecisionBlockedError, match="SAFETY"):
                await client.decide(
                    "clean text",
                    [DecisionQuestion(name="q1", kind="boolean", instructions="Check?")],
                )
            usage_mock.assert_called_once()
            assert usage_mock.call_args.kwargs["success"] is False
            assert usage_mock.call_args.kwargs["prompt_tokens"] == 77

    @pytest.mark.asyncio
    async def test_openai_luna_protocol_normalization(self):
        mock_http = AsyncMock(spec=httpx.AsyncClient)
        ok_resp = MagicMock(spec=httpx.Response)
        ok_resp.status_code = 200
        ok_resp.raise_for_status = MagicMock()
        ok_resp.json.return_value = {
            "answers": [
                {"type": "predicate", "name": "is_bug", "probability": 0.92},
                {
                    "type": "choice",
                    "name": "tier",
                    "choice": "high",
                    "confidence": 0.95,
                    "probabilities": [
                        {"value": "low", "probability": 0.05},
                        {"value": "high", "probability": 0.95},
                    ],
                },
            ],
            "usage": {"input_tokens": 120, "output_tokens": 0},
        }
        mock_http.post.return_value = ok_resp

        client = DecisionsClient(
            base_url="https://example.invalid/v1",
            model="gpt-6-luna",
            http_client=mock_http,
        )
        res = await client.decide(
            "NullPointerException in module X",
            [
                DecisionQuestion(name="is_bug", kind="boolean", instructions="Is bug?"),
                DecisionQuestion(
                    name="tier",
                    kind="choice",
                    instructions="Tier?",
                    choices={"low": "Low", "high": "High"},
                ),
            ],
        )
        sent_json = mock_http.post.call_args.kwargs["json"]
        assert isinstance(sent_json["questions"], list)
        assert sent_json["questions"][0]["type"] == "predicate"
        assert res.answers["is_bug"].probability == pytest.approx(0.92)
        assert res.answers["tier"].choice == "high"
        assert res.input_tokens == 120

    @pytest.mark.asyncio
    async def test_decisions_reranker_promotes_relevant_doc_and_preserves_tail(self):
        mock_http = AsyncMock(spec=httpx.AsyncClient)
        ok_resp = MagicMock(spec=httpx.Response)
        ok_resp.status_code = 200
        ok_resp.raise_for_status = MagicMock()
        ok_resp.json.return_value = {
            "answers": {
                "doc_0": {"type": "noul", "noul": 0.05, "confidence": 0.95},
                "doc_1": {"type": "noul", "noul": 0.98, "confidence": 0.98},
            },
            "usage": {"total_input_tokens": 210, "total_output_tokens": 0},
        }
        mock_http.post.return_value = ok_resp

        client = DecisionsClient(
            base_url="https://example.invalid/v1",
            model="gemini-decision-2",
            http_client=mock_http,
        )
        reranker = DecisionsRerankerProvider(client, top_k=3, max_candidates=2, prior_blend_weight=0.1)
        ranked = await reranker.rank(
            "How to fix timeout?",
            ["Irrelevant doc 0", "Direct timeout fix doc 1", "Overflow tail doc 2"],
            top_k=3,
        )
        assert [r.index for r in ranked] == [1, 0, 2]
        assert ranked[0].score > ranked[1].score > ranked[2].score

        # Even with prior_blend_weight=0 and zero probability, unscored overflow stays behind scored docs
        zero_resp = MagicMock(spec=httpx.Response)
        zero_resp.status_code = 200
        zero_resp.raise_for_status = MagicMock()
        zero_resp.json.return_value = {
            "answers": {
                "doc_0": {"type": "noul", "noul": 0.0, "confidence": 1.0},
                "doc_1": {"type": "noul", "noul": 0.8, "confidence": 0.9},
            },
            "usage": {"total_input_tokens": 100, "total_output_tokens": 0},
        }
        mock_http.post.return_value = zero_resp
        zero_reranker = DecisionsRerankerProvider(client, top_k=3, max_candidates=2, prior_blend_weight=0.0)
        zero_ranked = await zero_reranker.rank("q", ["d0", "d1", "overflow_d2"], top_k=3)
        assert [r.index for r in zero_ranked] == [1, 0, 2]
        assert zero_ranked[1].score >= zero_ranked[2].score

    @pytest.mark.asyncio
    async def test_decisions_reranker_failure_preserves_original_pipeline_scores(self):
        mock_http = AsyncMock(spec=httpx.AsyncClient)
        blocked_resp = MagicMock(spec=httpx.Response)
        blocked_resp.status_code = 200
        blocked_resp.raise_for_status = MagicMock()
        blocked_resp.json.return_value = {
            "prompt_feedback": {"block_reason": "SAFETY"},
            "answers": {},
        }
        mock_http.post.return_value = blocked_resp

        client = DecisionsClient(
            base_url="https://example.invalid/v1",
            model="gemini-decision-2",
            http_client=mock_http,
        )
        reranker = DecisionsRerankerProvider(client, top_k=5)
        pipeline = SearchPipeline(
            embedding_provider=AsyncMock(),
            search_config=SimpleNamespace(),
            retrieval_config=SimpleNamespace(),
            cache_config=SimpleNamespace(
                max_size=10,
                ttl_seconds=60,
                embedding_cache_size=10,
                enabled=False,
                backend="memory",
                redis_url="",
            ),
            rerank_enabled=True,
            reranker_provider=reranker,
        )
        orig_candidates = [
            SearchResultItem(data={"id": str(i), "title": f"Doc {i}"}, score=0.5, similarity=0.5)
            for i in range(5)
        ]
        items, rerank_ok = await pipeline._apply_rerank(SearchRequest(query="test"), orig_candidates)
        assert rerank_ok is False
        assert [c.score for c in items] == [0.5] * 5

        # Chat reranker also returns [] on secret-bearing query so order & scores stay intact
        chat_reranker = OllamaLLMRerankerProvider(
            model="gpt-4o-mini",
            base_url="https://example.invalid/v1",
            batch_size=5,
        )
        pipeline._reranker = chat_reranker
        ten_candidates = [
            SearchResultItem(data={"id": str(i), "title": f"Doc {i}"}, score=0.5, similarity=0.5)
            for i in range(10)
        ]
        leaked_query = "GATEWAY_" + "API_KEY=" + "Q1w2E3r4T5y6U7i8O9p0A1s2D3f4"
        chat_items, chat_ok = await pipeline._apply_rerank(SearchRequest(query=leaked_query), ten_candidates)
        assert chat_ok is False
        assert [c.data["id"] for c in chat_items] == [str(i) for i in range(10)]
        assert [c.score for c in chat_items] == [0.5] * 10


class TestSmartGateAndContradictionRouting:
    """Verify smart_gate skips exact identifiers and contradiction_detector routes by model."""

    def test_smart_gate_skips_exact_identifier_winner_and_triggers_on_semantic_qa(self):
        embedding = AsyncMock()
        pipeline = SearchPipeline(
            embedding_provider=embedding,
            search_config=SimpleNamespace(),
            retrieval_config=SimpleNamespace(),
            cache_config=SimpleNamespace(
                max_size=10,
                ttl_seconds=60,
                embedding_cache_size=10,
                enabled=False,
                backend="memory",
                redis_url="",
            ),
            rerank_enabled=True,
            reranker_provider=MagicMock(),
            rerank_trigger_mode="smart_gate",
        )

        exact_candidates = [
            SearchResultItem(
                data={"id": "1", "title": "OC034 fix", "exact_title_match": "exact"},
                score=0.45,
                similarity=0.91,
            ),
            SearchResultItem(
                data={"id": "2", "title": "Other rule"},
                score=0.20,
                similarity=0.72,
            ),
        ]
        assert (
            pipeline._should_trigger_rerank(
                SearchRequest(query="OC034", intent_type="exact_identifier"),
                exact_candidates,
            )
            is False
        )

        # Tied/ambiguous identifier candidates MUST still trigger reranking
        tied_ident_candidates = [
            SearchResultItem(
                data={"id": "1", "title": "OC034 rule A", "exact_title_match": "contains", "identifier_match_score": 0.5},
                score=0.35,
                similarity=0.80,
            ),
            SearchResultItem(
                data={"id": "2", "title": "OC034 rule B", "exact_title_match": "contains", "identifier_match_score": 0.5},
                score=0.34,
                similarity=0.79,
            ),
        ]
        assert (
            pipeline._should_trigger_rerank(
                SearchRequest(query="OC034 SearchCache", intent_type="exact_identifier"),
                tied_ident_candidates,
            )
            is True
        )

        semantic_candidates = [
            SearchResultItem(data={"id": "1", "title": "Doc A"}, score=0.032, similarity=0.68),
            SearchResultItem(data={"id": "2", "title": "Doc B"}, score=0.031, similarity=0.67),
        ]
        assert (
            pipeline._should_trigger_rerank(
                SearchRequest(query="端云加密请求门禁为什么会被拦截", intent_type="general"),
                semantic_candidates,
            )
            is True
        )

    @pytest.mark.asyncio
    async def test_contradiction_detector_routes_to_decisions_when_decision_model_configured(self):
        pairs = [
            ContradictionPair(
                exp_a_id="a",
                exp_a_title="Always enable cache",
                exp_b_id="b",
                exp_b_title="Never enable cache",
                shared_entities=["SearchCache"],
            ),
            ContradictionPair(
                exp_a_id="c",
                exp_a_title="Setup DB",
                exp_b_id="d",
                exp_b_title="Configure UI",
                shared_entities=["App"],
            ),
        ]
        exp_data = {
            "a": {"description": "p1", "solution": "Always enable SearchCache"},
            "b": {"description": "p2", "solution": "Never enable SearchCache"},
            "c": {"description": "p3", "solution": "Run migrations"},
            "d": {"description": "p4", "solution": "Build static assets"},
        }
        cfg = SimpleNamespace(
            model="gemini-decision-2",
            base_url="https://example.invalid/v1",
            api_key="dummy",
            timeout=5,
        )

        fake_resp = MagicMock(spec=httpx.Response)
        fake_resp.status_code = 200
        fake_resp.raise_for_status = MagicMock()
        fake_resp.json.return_value = {
            "answers": {
                "pair_0": {"type": "noul", "noul": 0.94, "confidence": 0.94},
                "pair_1": {"type": "noul", "noul": 0.04, "confidence": 0.96},
            },
            "usage": {"total_input_tokens": 180, "total_output_tokens": 0},
        }
        with patch("httpx.AsyncClient.post", new_callable=AsyncMock, return_value=fake_resp) as post_mock:
            confirmed = await _validate_with_llm(pairs, exp_data, cfg)
            assert len(confirmed) == 1
            assert confirmed[0].exp_a_id == "a"
            assert confirmed[0].llm_confirmed is True
            assert "/decisions" in post_mock.call_args.args[0]
