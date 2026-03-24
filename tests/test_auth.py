"""Tests for loca.auth — PKCE, token storage, JWT decode, refresh logic."""

from __future__ import annotations

import base64
import hashlib
import json
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from loca.auth import (
    AUTH_STORE_PATH,
    CLIENT_ID,
    REDIRECT_URI,
    TOKEN_URL,
    OAuthTokens,
    _decode_jwt_payload,
    _get_account_id,
    _parse_code_from_input,
    build_authorization_url,
    delete_tokens,
    exchange_code,
    generate_pkce,
    get_valid_token,
    load_tokens,
    refresh_tokens,
    save_tokens,
)


# ---------------------------------------------------------------------------
# PKCE
# ---------------------------------------------------------------------------

class TestGeneratePkce:
    def test_returns_two_strings(self):
        verifier, challenge = generate_pkce()
        assert isinstance(verifier, str)
        assert isinstance(challenge, str)

    def test_verifier_is_base64url(self):
        verifier, _ = generate_pkce()
        # base64url has no +, /, or = padding
        assert "+" not in verifier
        assert "/" not in verifier
        assert "=" not in verifier

    def test_challenge_is_sha256_of_verifier(self):
        verifier, challenge = generate_pkce()
        digest = hashlib.sha256(verifier.encode()).digest()
        expected = base64.urlsafe_b64encode(digest).rstrip(b"=").decode()
        assert challenge == expected

    def test_unique_each_call(self):
        v1, _ = generate_pkce()
        v2, _ = generate_pkce()
        assert v1 != v2


# ---------------------------------------------------------------------------
# Authorization URL
# ---------------------------------------------------------------------------

class TestBuildAuthorizationUrl:
    def setup_method(self):
        self.verifier, self.challenge = generate_pkce()
        self.state = "teststate123"

    def test_correct_base_url(self):
        url = build_authorization_url(self.verifier, self.state)
        assert url.startswith("https://auth.openai.com/oauth/authorize?")

    def test_contains_client_id(self):
        url = build_authorization_url(self.verifier, self.state)
        assert f"client_id={CLIENT_ID}" in url

    def test_contains_redirect_uri(self):
        from urllib.parse import quote
        url = build_authorization_url(self.verifier, self.state)
        assert "redirect_uri=" in url
        assert "localhost%3A1455" in url or "localhost:1455" in url

    def test_contains_s256_method(self):
        url = build_authorization_url(self.verifier, self.state)
        assert "code_challenge_method=S256" in url

    def test_contains_state(self):
        url = build_authorization_url(self.verifier, self.state)
        assert f"state={self.state}" in url

    def test_contains_extra_codex_params(self):
        url = build_authorization_url(self.verifier, self.state)
        assert "codex_cli_simplified_flow=true" in url
        assert "id_token_add_organizations=true" in url
        assert "originator=loca" in url


# ---------------------------------------------------------------------------
# JWT helpers
# ---------------------------------------------------------------------------

def _make_jwt(payload: dict) -> str:
    """Build a minimal unsigned JWT string for testing."""
    header = base64.urlsafe_b64encode(b'{"alg":"RS256"}').rstrip(b"=").decode()
    body = base64.urlsafe_b64encode(json.dumps(payload).encode()).rstrip(b"=").decode()
    return f"{header}.{body}.fakesig"


class TestDecodeJwtPayload:
    def test_decodes_valid_jwt(self):
        payload = {"sub": "user123", "exp": 9999999999}
        token = _make_jwt(payload)
        decoded = _decode_jwt_payload(token)
        assert decoded == payload

    def test_returns_none_for_garbage(self):
        assert _decode_jwt_payload("not.a.jwt") is None

    def test_returns_none_for_wrong_parts(self):
        assert _decode_jwt_payload("only.two") is None


class TestGetAccountId:
    def test_extracts_account_id(self):
        claim_key = "https://api.openai.com/auth"
        payload = {claim_key: {"chatgpt_account_id": "acct_abc123"}}
        token = _make_jwt(payload)
        assert _get_account_id(token) == "acct_abc123"

    def test_returns_none_when_missing(self):
        token = _make_jwt({"sub": "user"})
        assert _get_account_id(token) is None

    def test_returns_none_for_empty_account_id(self):
        claim_key = "https://api.openai.com/auth"
        payload = {claim_key: {"chatgpt_account_id": ""}}
        token = _make_jwt(payload)
        assert _get_account_id(token) is None


# ---------------------------------------------------------------------------
# Token store
# ---------------------------------------------------------------------------

def _make_tokens(expires_offset_ms: int = 3_600_000) -> OAuthTokens:
    """Create a sample OAuthTokens dict."""
    return OAuthTokens(
        access="access-test",
        refresh="refresh-test",
        expires=int(time.time() * 1000) + expires_offset_ms,
        accountId="acct_test",
    )


class TestSaveLoadTokens:
    def test_round_trip(self, tmp_path):
        path = tmp_path / "auth.json"
        tokens = _make_tokens()
        save_tokens(tokens, path)
        loaded = load_tokens(path)
        assert loaded == tokens

    def test_creates_parent_dirs(self, tmp_path):
        path = tmp_path / "deep" / "nested" / "auth.json"
        save_tokens(_make_tokens(), path)
        assert path.exists()

    def test_load_missing_file_returns_none(self, tmp_path):
        assert load_tokens(tmp_path / "nonexistent.json") is None

    def test_load_corrupt_file_returns_none(self, tmp_path):
        path = tmp_path / "auth.json"
        path.write_text("not json", encoding="utf-8")
        assert load_tokens(path) is None

    def test_load_incomplete_json_returns_none(self, tmp_path):
        path = tmp_path / "auth.json"
        path.write_text('{"access": "tok"}', encoding="utf-8")
        assert load_tokens(path) is None


class TestDeleteTokens:
    def test_deletes_existing_file(self, tmp_path):
        path = tmp_path / "auth.json"
        save_tokens(_make_tokens(), path)
        assert delete_tokens(path) is True
        assert not path.exists()

    def test_returns_false_when_no_file(self, tmp_path):
        assert delete_tokens(tmp_path / "auth.json") is False


# ---------------------------------------------------------------------------
# get_valid_token
# ---------------------------------------------------------------------------

class TestGetValidToken:
    def test_returns_fresh_token(self, tmp_path):
        tokens = _make_tokens(expires_offset_ms=3_600_000)  # 1 hour ahead
        save_tokens(tokens, tmp_path / "auth.json")
        result = get_valid_token(tmp_path / "auth.json")
        assert result == tokens

    def test_returns_none_when_no_file(self, tmp_path):
        assert get_valid_token(tmp_path / "auth.json") is None

    def test_refreshes_expired_token(self, tmp_path):
        expired = _make_tokens(expires_offset_ms=-1000)  # already expired
        save_tokens(expired, tmp_path / "auth.json")

        fresh = _make_tokens(expires_offset_ms=3_600_000)

        with patch("loca.auth.refresh_tokens", return_value=fresh) as mock_refresh:
            result = get_valid_token(tmp_path / "auth.json")

        mock_refresh.assert_called_once_with(expired["refresh"])
        assert result == fresh
        # Should have been persisted
        assert load_tokens(tmp_path / "auth.json") == fresh

    def test_returns_none_when_refresh_fails(self, tmp_path):
        expired = _make_tokens(expires_offset_ms=-1000)
        save_tokens(expired, tmp_path / "auth.json")

        with patch("loca.auth.refresh_tokens", side_effect=RuntimeError("network error")):
            result = get_valid_token(tmp_path / "auth.json")

        assert result is None


# ---------------------------------------------------------------------------
# _parse_code_from_input
# ---------------------------------------------------------------------------

class TestParseCodeFromInput:
    def test_parses_full_redirect_url(self):
        url = "http://localhost:1455/auth/callback?code=mycode&state=mystate"
        assert _parse_code_from_input(url) == "mycode"

    def test_parses_code_hash_state(self):
        assert _parse_code_from_input("mycode#mystate") == "mycode"

    def test_returns_bare_code(self):
        assert _parse_code_from_input("barecodexyz") == "barecodexyz"

    def test_returns_none_for_empty(self):
        assert _parse_code_from_input("") is None

    def test_state_mismatch_raises(self):
        url = "http://localhost:1455/auth/callback?code=c&state=wrong"
        with pytest.raises(RuntimeError, match="State mismatch"):
            _parse_code_from_input(url, expected_state="correct")

    def test_state_match_passes(self):
        url = "http://localhost:1455/auth/callback?code=c&state=ok"
        assert _parse_code_from_input(url, expected_state="ok") == "c"
