"""Codex OAuth authentication for LOCA.

Implements the OpenAI Codex PKCE OAuth flow, mirroring the approach used by
openclaw (via @mariozechner/pi-ai/oauth). Single token store at ~/.loca/auth.json.

Reference constants extracted from @mariozechner/pi-ai@0.60.0:
  - CLIENT_ID:     app_EMoamEEZ73f0CkXaXp7hrann
  - AUTHORIZE_URL: https://auth.openai.com/oauth/authorize
  - TOKEN_URL:     https://auth.openai.com/oauth/token
  - REDIRECT_URI:  http://localhost:1455/auth/callback
  - SCOPE:         openid profile email offline_access

Token file schema (~/.loca/auth.json):
  {
    "access":    "<bearer_token>",
    "refresh":   "<refresh_token>",
    "expires":   1234567890123,   # Unix ms
    "accountId": "<chatgpt_account_id>"
  }

Typical flow:
  1. loca --login → run_login_flow() → save_tokens()
  2. loca "task"  → get_valid_token() → (refresh if needed) → Bearer token
"""

from __future__ import annotations

import base64
import hashlib
import json
import secrets
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import TypedDict
from urllib.parse import parse_qs, urlencode, urlparse
from urllib.request import Request, urlopen

# ---------------------------------------------------------------------------
# OAuth constants (from @mariozechner/pi-ai@0.60.0)
# ---------------------------------------------------------------------------

CLIENT_ID = "app_EMoamEEZ73f0CkXaXp7hrann"
AUTHORIZE_URL = "https://auth.openai.com/oauth/authorize"
TOKEN_URL = "https://auth.openai.com/oauth/token"
REDIRECT_URI = "http://localhost:1455/auth/callback"
CALLBACK_PORT = 1455
SCOPE = "openid profile email offline_access"
JWT_CLAIM_PATH = "https://api.openai.com/auth"

AUTH_STORE_PATH = Path.home() / ".loca" / "auth.json"

# Refresh 60 s before real expiry to avoid edge-case 401s
_EXPIRY_BUFFER_MS = 60_000

# ---------------------------------------------------------------------------
# Token schema
# ---------------------------------------------------------------------------

class OAuthTokens(TypedDict):
    """Stored OAuth credential object."""

    access: str
    """Bearer token used in Authorization header."""

    refresh: str
    """Refresh token used to obtain a new access token."""

    expires: int
    """Expiry as Unix timestamp in milliseconds."""

    accountId: str
    """ChatGPT account ID extracted from the JWT (ChatGPT-Account-Id header)."""


# ---------------------------------------------------------------------------
# PKCE
# ---------------------------------------------------------------------------

def generate_pkce() -> tuple[str, str]:
    """Generate a PKCE verifier / challenge pair (S256 method).

    Mirrors ``generatePKCE()`` in @mariozechner/pi-ai/oauth/pkce.js.

    Returns:
        Tuple of (verifier, challenge) both as base64url strings.
    """
    # 32 random bytes → base64url verifier (no padding)
    verifier_bytes = secrets.token_bytes(32)
    verifier = base64.urlsafe_b64encode(verifier_bytes).rstrip(b"=").decode()
    # SHA-256(verifier) → base64url challenge
    digest = hashlib.sha256(verifier.encode()).digest()
    challenge = base64.urlsafe_b64encode(digest).rstrip(b"=").decode()
    return verifier, challenge


# ---------------------------------------------------------------------------
# Authorization URL
# ---------------------------------------------------------------------------

def build_authorization_url(verifier: str, state: str) -> str:
    """Build the full OAuth authorization URL with PKCE parameters.

    Mirrors ``createAuthorizationFlow()`` in openai-codex.js, including the
    extra ``id_token_add_organizations`` and ``codex_cli_simplified_flow`` params
    that OpenAI's auth server expects from Codex CLI clients.

    Args:
        verifier: PKCE verifier string (used to derive the challenge).
        state:    Random state string for CSRF protection.

    Returns:
        Full authorization URL string.
    """
    _, challenge = generate_pkce_challenge_from_verifier(verifier)
    params = {
        "response_type": "code",
        "client_id": CLIENT_ID,
        "redirect_uri": REDIRECT_URI,
        "scope": SCOPE,
        "code_challenge": challenge,
        "code_challenge_method": "S256",
        "state": state,
        "id_token_add_organizations": "true",
        "codex_cli_simplified_flow": "true",
        "originator": "loca",
    }
    return f"{AUTHORIZE_URL}?{urlencode(params)}"


def generate_pkce_challenge_from_verifier(verifier: str) -> tuple[str, str]:
    """Derive the PKCE challenge from an existing verifier.

    Args:
        verifier: Base64url-encoded PKCE verifier.

    Returns:
        Tuple of (verifier, challenge).
    """
    digest = hashlib.sha256(verifier.encode()).digest()
    challenge = base64.urlsafe_b64encode(digest).rstrip(b"=").decode()
    return verifier, challenge


# ---------------------------------------------------------------------------
# Local callback server
# ---------------------------------------------------------------------------

class _CallbackResult:
    """Thread-safe container for the OAuth callback result."""

    def __init__(self) -> None:
        self.code: str | None = None
        self.error: str | None = None
        self._event = threading.Event()

    def set_code(self, code: str) -> None:
        """Signal success with authorization code."""
        self.code = code
        self._event.set()

    def set_error(self, error: str) -> None:
        """Signal failure."""
        self.error = error
        self._event.set()

    def wait(self, timeout: float) -> bool:
        """Block until a result arrives or timeout elapses.

        Args:
            timeout: Seconds to wait.

        Returns:
            True if a result arrived, False on timeout.
        """
        return self._event.wait(timeout=timeout)


_SUCCESS_HTML = """<!DOCTYPE html><html><body style="font-family:sans-serif;text-align:center;padding:60px">
<h2 style="color:#16a34a">&#10003; Authentication complete</h2>
<p>You can close this window and return to your terminal.</p>
</body></html>"""

_ERROR_HTML = """<!DOCTYPE html><html><body style="font-family:sans-serif;text-align:center;padding:60px">
<h2 style="color:#dc2626">&#10007; Authentication failed</h2>
<p>{message}</p>
</body></html>"""


def _make_handler(state: str, result: _CallbackResult):
    """Return an HTTP request handler class capturing state + result.

    Args:
        state:  Expected OAuth state parameter for CSRF validation.
        result: Shared result container written to on callback.

    Returns:
        HTTPRequestHandler class (not instance).
    """

    class _Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            """Handle GET /auth/callback."""
            parsed = urlparse(self.path)
            if parsed.path != "/auth/callback":
                self._respond(404, _ERROR_HTML.format(message="Not found."))
                return

            qs = parse_qs(parsed.query)
            received_state = qs.get("state", [None])[0]
            if received_state != state:
                self._respond(400, _ERROR_HTML.format(message="State mismatch — possible CSRF."))
                result.set_error("state_mismatch")
                return

            code = qs.get("code", [None])[0]
            if not code:
                self._respond(400, _ERROR_HTML.format(message="Missing authorization code."))
                result.set_error("missing_code")
                return

            self._respond(200, _SUCCESS_HTML)
            result.set_code(code)

        def _respond(self, status: int, body: str) -> None:
            encoded = body.encode()
            self.send_response(status)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def log_message(self, *args) -> None:  # noqa: ANN002
            """Suppress default access log output."""

    return _Handler


def _wait_for_callback(state: str, timeout: int = 120) -> str | None:
    """Start a local HTTP server on port 1455 and wait for the OAuth callback.

    The server runs in a daemon thread and is shut down after the code arrives
    or the timeout elapses.

    Args:
        state:   Expected OAuth ``state`` param for CSRF validation.
        timeout: Seconds to wait before giving up (default 120).

    Returns:
        Authorization code string, or ``None`` if timed out / errored.
    """
    result = _CallbackResult()
    handler_class = _make_handler(state, result)

    try:
        server = HTTPServer(("127.0.0.1", CALLBACK_PORT), handler_class)
    except OSError as exc:
        # Port already in use — fall through to manual paste
        print(f"  Warning: could not bind port {CALLBACK_PORT}: {exc}")
        return None

    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        arrived = result.wait(timeout=timeout)
    finally:
        server.shutdown()

    if not arrived or result.error:
        return None
    return result.code


# ---------------------------------------------------------------------------
# Token exchange & refresh
# ---------------------------------------------------------------------------

def _post_form(url: str, data: dict[str, str]) -> dict:
    """POST application/x-www-form-urlencoded and return parsed JSON.

    Args:
        url:  Endpoint URL.
        data: Form fields.

    Returns:
        Parsed JSON response dict.

    Raises:
        RuntimeError: On non-200 response or JSON parse failure.
    """
    body = urlencode(data).encode()
    req = Request(
        url,
        data=body,
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        method="POST",
    )
    # urllib doesn't follow 3xx automatically for POST; that's fine here
    import urllib.error

    try:
        with urlopen(req, timeout=30) as resp:
            return json.loads(resp.read().decode())
    except urllib.error.HTTPError as exc:
        body_text = exc.read().decode(errors="replace")
        raise RuntimeError(f"HTTP {exc.code} from {url}: {body_text}") from exc


def exchange_code(code: str, verifier: str) -> OAuthTokens:
    """Exchange an authorization code for access + refresh tokens.

    Mirrors ``exchangeAuthorizationCode()`` in openai-codex.js.

    Args:
        code:     Authorization code received at the callback URI.
        verifier: PKCE code verifier matching the challenge sent in the auth URL.

    Returns:
        :class:`OAuthTokens` dict with access, refresh, expires, accountId.

    Raises:
        RuntimeError: If the token response is missing required fields or
            the account ID cannot be extracted from the JWT.
    """
    data = _post_form(TOKEN_URL, {
        "grant_type": "authorization_code",
        "client_id": CLIENT_ID,
        "code": code,
        "code_verifier": verifier,
        "redirect_uri": REDIRECT_URI,
    })
    return _parse_token_response(data)


def refresh_tokens(refresh_token: str) -> OAuthTokens:
    """Use a refresh token to obtain a new access token.

    Mirrors ``refreshAccessToken()`` in openai-codex.js.

    Args:
        refresh_token: The stored refresh token.

    Returns:
        New :class:`OAuthTokens` dict.

    Raises:
        RuntimeError: On HTTP error, missing fields, or JWT decode failure.
    """
    data = _post_form(TOKEN_URL, {
        "grant_type": "refresh_token",
        "refresh_token": refresh_token,
        "client_id": CLIENT_ID,
    })
    return _parse_token_response(data)


def _parse_token_response(data: dict) -> OAuthTokens:
    """Parse and validate a token endpoint response.

    Args:
        data: Parsed JSON body from the token endpoint.

    Returns:
        :class:`OAuthTokens` dict.

    Raises:
        RuntimeError: If required fields are absent or the JWT is malformed.
    """
    access = data.get("access_token")
    refresh = data.get("refresh_token")
    expires_in = data.get("expires_in")

    if not access or not refresh or not isinstance(expires_in, (int, float)):
        raise RuntimeError(f"Token response missing required fields: {data}")

    expires_ms = int(time.time() * 1000) + int(expires_in * 1000)
    account_id = _get_account_id(access)
    if not account_id:
        raise RuntimeError("Could not extract chatgpt_account_id from access token JWT.")

    return OAuthTokens(
        access=access,
        refresh=refresh,
        expires=expires_ms,
        accountId=account_id,
    )


# ---------------------------------------------------------------------------
# JWT helpers
# ---------------------------------------------------------------------------

def _decode_jwt_payload(token: str) -> dict | None:
    """Base64url-decode the JWT payload without signature verification.

    We only need this to extract the ``chatgpt_account_id`` claim — full
    verification is handled server-side.

    Args:
        token: Raw JWT string.

    Returns:
        Decoded payload dict, or ``None`` on parse failure.
    """
    try:
        parts = token.split(".")
        if len(parts) != 3:
            return None
        # Add padding back before decoding
        payload_b64 = parts[1] + "=="
        decoded = base64.urlsafe_b64decode(payload_b64)
        return json.loads(decoded)
    except Exception:
        return None


def _get_account_id(access_token: str) -> str | None:
    """Extract the ChatGPT account ID from the access token JWT.

    The account ID lives at ``payload[JWT_CLAIM_PATH]["chatgpt_account_id"]``.
    Mirrors ``getAccountId()`` in openai-codex.js.

    Args:
        access_token: Raw bearer token string.

    Returns:
        Account ID string, or ``None`` if not found.
    """
    payload = _decode_jwt_payload(access_token)
    if not payload:
        return None
    auth_claim = payload.get(JWT_CLAIM_PATH)
    if not isinstance(auth_claim, dict):
        return None
    account_id = auth_claim.get("chatgpt_account_id")
    return account_id if isinstance(account_id, str) and account_id else None


# ---------------------------------------------------------------------------
# Token store
# ---------------------------------------------------------------------------

def save_tokens(tokens: OAuthTokens, path: Path | None = None) -> None:
    """Persist OAuth tokens to disk as JSON.

    Args:
        tokens: Token dict to save.
        path:   Destination path (defaults to ``~/.loca/auth.json``).
    """
    dest = path or AUTH_STORE_PATH
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(dict(tokens), indent=2), encoding="utf-8")


def load_tokens(path: Path | None = None) -> OAuthTokens | None:
    """Load OAuth tokens from disk.

    Args:
        path: Source path (defaults to ``~/.loca/auth.json``).

    Returns:
        :class:`OAuthTokens` dict if the file exists and is valid, else ``None``.
    """
    src = path or AUTH_STORE_PATH
    if not src.exists():
        return None
    try:
        data = json.loads(src.read_text(encoding="utf-8"))
        if all(k in data for k in ("access", "refresh", "expires", "accountId")):
            return OAuthTokens(**data)
        return None
    except Exception:
        return None


def delete_tokens(path: Path | None = None) -> bool:
    """Delete stored OAuth tokens from disk.

    Args:
        path: Token file path (defaults to ``~/.loca/auth.json``).

    Returns:
        True if the file was deleted, False if it did not exist.
    """
    dest = path or AUTH_STORE_PATH
    if dest.exists():
        dest.unlink()
        return True
    return False


def get_valid_token(path: Path | None = None) -> OAuthTokens | None:
    """Return a valid (non-expired) token, refreshing automatically if needed.

    If the stored token is within ``_EXPIRY_BUFFER_MS`` of expiry, a refresh
    is attempted and the new tokens are saved before returning.

    Args:
        path: Token file path (defaults to ``~/.loca/auth.json``).

    Returns:
        Valid :class:`OAuthTokens`, or ``None`` if no tokens are stored or
        refresh fails.
    """
    tokens = load_tokens(path)
    if tokens is None:
        return None

    now_ms = int(time.time() * 1000)
    if now_ms < tokens["expires"] - _EXPIRY_BUFFER_MS:
        return tokens  # Still fresh

    # Attempt refresh
    try:
        new_tokens = refresh_tokens(tokens["refresh"])
        save_tokens(new_tokens, path)
        return new_tokens
    except Exception as exc:
        print(f"Warning: token refresh failed ({exc}). Re-login with `loca --login`.")
        return None


# ---------------------------------------------------------------------------
# Main login flow
# ---------------------------------------------------------------------------

def run_login_flow(timeout: int = 120) -> OAuthTokens:
    """Run the full PKCE OAuth login flow and save tokens to disk.

    Steps:
        1. Generate PKCE verifier + challenge.
        2. Generate random state for CSRF protection.
        3. Build authorization URL.
        4. Start local callback server on port 1455.
        5. Open browser to the authorization URL.
        6. Wait for callback with authorization code (or prompt for manual paste).
        7. Exchange code for tokens.
        8. Save tokens to ``~/.loca/auth.json``.

    Args:
        timeout: Seconds to wait for the browser callback (default 120).

    Returns:
        Saved :class:`OAuthTokens` dict.

    Raises:
        RuntimeError: If the OAuth flow fails at any step.
    """
    verifier, _ = generate_pkce()
    state = secrets.token_hex(16)
    auth_url = build_authorization_url(verifier, state)

    print("Opening browser for OpenAI authentication…")
    print(f"  URL: {auth_url}\n")
    print("  (OpenAI OAuth uses http://localhost:1455 for the callback)")

    webbrowser.open(auth_url)

    print("Waiting for callback…")
    code = _wait_for_callback(state, timeout=timeout)

    if code is None:
        # Fallback: ask user to paste the redirect URL
        print("\nBrowser callback not received. Paste the full redirect URL below:")
        pasted = input("  Redirect URL: ").strip()
        code = _parse_code_from_input(pasted, state)
        if not code:
            raise RuntimeError("Could not extract authorization code from pasted input.")

    print("Exchanging authorization code for tokens…")
    tokens = exchange_code(code, verifier)
    save_tokens(tokens)
    print(f"Logged in. Tokens saved to {AUTH_STORE_PATH}")
    return tokens


def _parse_code_from_input(raw: str, expected_state: str | None = None) -> str | None:
    """Extract the authorization code from a pasted URL or raw code string.

    Handles three formats the user might paste:
      - Full redirect URL: ``http://localhost:1455/auth/callback?code=...&state=...``
      - ``code#state`` shorthand
      - Bare authorization code

    Args:
        raw:            User-pasted string.
        expected_state: If provided, validate the state parameter.

    Returns:
        Authorization code string, or ``None`` if parsing fails.
    """
    value = raw.strip()
    if not value:
        return None

    # Try as URL
    try:
        parsed = urlparse(value)
        qs = parse_qs(parsed.query)
        code = qs.get("code", [None])[0]
        state = qs.get("state", [None])[0]
        if code:
            if expected_state and state and state != expected_state:
                raise RuntimeError("State mismatch in pasted URL.")
            return code
    except (ValueError, AttributeError):
        pass

    # code#state shorthand
    if "#" in value:
        code, *_ = value.split("#", 1)
        return code or None

    # Bare code
    return value
