"""Boundary 1 user authentication (JWT HS256) and single-use HMAC HITL approvals."""

from __future__ import annotations

import hashlib
import hmac
import json
import secrets
import threading
import time
import uuid

import jwt
from pydantic import ValidationError

from brightsmile.config import Settings
from brightsmile.models.auth import (
    AuthContext,
    AuthenticationError,
    Role,
    UserTokenClaims,
)


class AuthTokenService:
    """Issues and verifies HMAC-SHA256 user JWTs and single-use HITL approval tokens."""

    _JWT_ALGORITHM = "HS256"
    _REQUIRED_CLAIMS = ("sub", "role", "iss", "aud", "iat", "exp", "jti")

    def __init__(
        self,
        secret: str | None = None,
        *,
        settings: Settings | None = None,
        issuer: str = "brightsmile-auth",
        audience: str = "brightsmile-suite",
    ) -> None:
        resolved_secret = (
            secret
            if secret is not None
            else (
                settings.auth_secret
                if settings is not None
                else Settings(_env_file=None).auth_secret
            )
        )
        if not isinstance(resolved_secret, str) or not resolved_secret.strip():
            raise ValueError("auth secret must be a non-empty string")
        self._secret = resolved_secret
        self._secret_bytes = resolved_secret.encode("utf-8")
        self._issuer = issuer
        self._audience = audience
        self._lock = threading.Lock()
        self._revoked_jtis: set[str] = set()
        self._consumed_approvals: set[str] = set()

    def issue_user_token(
        self,
        sub: str,
        role: Role,
        scopes: list[str] | None = None,
        ttl_seconds: int = 3600,
    ) -> str:
        """Mint a signed HS256 JWT for an authenticated patient or dentist actor."""
        if not isinstance(sub, str) or not sub.strip():
            raise ValueError("sub must be a non-empty string")
        if role not in ("patient", "dentist"):
            raise ValueError(f"Unsupported role: {role!r}")

        now = int(time.time())
        jti = f"jti_{uuid.uuid4().hex}"
        claims = UserTokenClaims(
            sub=sub.strip(),
            role=role,
            scopes=list(scopes or []),
            iss=self._issuer,
            aud=self._audience,
            iat=now,
            exp=now + int(ttl_seconds),
            jti=jti,
        )
        return jwt.encode(
            claims.model_dump(),
            self._secret,
            algorithm=self._JWT_ALGORITHM,
        )

    def verify_user_token(
        self,
        token: str | None,
        *,
        session_id: str | None = None,
    ) -> AuthContext:
        """Verify an HS256 user token and return a frozen AuthContext."""
        if not token or not isinstance(token, str) or not token.strip():
            raise AuthenticationError(
                "Missing authentication token.",
                {"reason": "missing_token"},
            )

        raw = token.strip()
        if raw.lower().startswith("bearer "):
            raw = raw[7:].strip()
            if not raw:
                raise AuthenticationError(
                    "Missing authentication token after Bearer prefix.",
                    {"reason": "missing_token"},
                )

        try:
            payload = jwt.decode(
                raw,
                self._secret,
                algorithms=[self._JWT_ALGORITHM],
                audience=self._audience,
                issuer=self._issuer,
                options={"require": list(self._REQUIRED_CLAIMS)},
            )
            claims = UserTokenClaims.model_validate(payload)
        except jwt.ExpiredSignatureError as exc:
            raise AuthenticationError(
                "Authentication token has expired.",
                {"reason": "expired"},
            ) from exc
        except jwt.InvalidSignatureError as exc:
            raise AuthenticationError(
                "Authentication token signature is invalid.",
                {"reason": "invalid_signature"},
            ) from exc
        except (jwt.PyJWTError, ValidationError) as exc:
            raise AuthenticationError(
                f"Invalid authentication token: {exc}",
                {"reason": "invalid_token"},
            ) from exc

        with self._lock:
            is_revoked = claims.jti in self._revoked_jtis
        if is_revoked:
            raise AuthenticationError(
                "Authentication token has been revoked.",
                {"reason": "revoked", "jti": claims.jti},
            )

        return AuthContext(
            actor_id=claims.sub,
            role=claims.role,
            scopes=list(claims.scopes),
            token_jti=claims.jti,
            expires_at=claims.exp,
            session_id=session_id,
        )

    def revoke_token(self, jti: str) -> None:
        """Revoke a previously issued JWT by its unique jti identifier."""
        if jti and jti.strip():
            with self._lock:
                self._revoked_jtis.add(jti.strip())

    def mint_approval_token(
        self,
        plan_id: str,
        dentist_id: str,
        ttl_seconds: int = 900,
    ) -> str:
        """Mint a single-use HMAC-SHA256 HITL approval token bound to plan and dentist."""
        if not isinstance(plan_id, str) or not plan_id.strip():
            raise ValueError("plan_id must be a non-empty string")
        if not isinstance(dentist_id, str) or not dentist_id.strip():
            raise ValueError("dentist_id must be a non-empty string")

        nonce = secrets.token_hex(8)
        expires_at = int(time.time()) + int(ttl_seconds)
        sig = self._sign_approval(plan_id.strip(), dentist_id.strip(), nonce, expires_at)
        return f"appr_{nonce}_{expires_at}_{sig}"

    def verify_approval_token(
        self,
        approval_id: str,
        plan_id: str,
        dentist_id: str,
        *,
        consume: bool = True,
    ) -> bool:
        """Verify and optionally consume a single-use HITL approval token.

        Positional signature ``(approval_id, plan_id, dentist_id)`` matches
        ``BaseDomainToolset``'s ``ApprovalVerifier`` contract directly.
        """
        if not (
            isinstance(approval_id, str)
            and approval_id.strip()
            and isinstance(plan_id, str)
            and plan_id.strip()
            and isinstance(dentist_id, str)
            and dentist_id.strip()
        ):
            return False

        token = approval_id.strip()
        parts = token.split("_")
        if len(parts) != 4 or parts[0] != "appr":
            return False

        _, nonce, exp_str, sig = parts
        if not nonce or not sig:
            return False

        try:
            expires_at = int(exp_str)
        except ValueError:
            return False

        if int(time.time()) >= expires_at:
            return False

        expected_sig = self._sign_approval(
            plan_id.strip(),
            dentist_id.strip(),
            nonce,
            expires_at,
        )
        if not hmac.compare_digest(sig, expected_sig):
            return False

        with self._lock:
            if token in self._consumed_approvals:
                return False
            if consume:
                self._consumed_approvals.add(token)
        return True

    def _sign_approval(
        self,
        plan_id: str,
        dentist_id: str,
        nonce: str,
        expires_at: int,
    ) -> str:
        canonical = json.dumps(
            {
                "plan_id": plan_id,
                "dentist_id": dentist_id,
                "nonce": nonce,
                "expires_at": expires_at,
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        payload = f"approval:{canonical}"
        return hmac.new(
            self._secret_bytes,
            payload.encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()[:32]
