from fastapi import Depends, Header

from app.utils.security import decode_access_token
from app.utils.exceptions import UnauthorizedException


class AuthenticatedUser:
    """Represents the currently authenticated user extracted from a JWT.

    Attached to every authenticated request via the get_current_user
    dependency. Provides the user_id, email, and a computed Pinecone
    namespace property that is always derived server-side for security.
    """

    def __init__(self, user_id: str, email: str):
        self.user_id = user_id
        self.email = email

    @property
    def namespace(self) -> str:
        """Return the Pinecone namespace for this user's tenant isolation.

        Format: 'user_{user_id}'. This is the ONLY place where namespace
        is derived — it is never accepted from the client to prevent
        cross-tenant data leakage.
        """
        return f"user_{self.user_id}"


async def get_current_user(authorization: str = Header(...)) -> AuthenticatedUser:
    """FastAPI dependency that extracts and validates the authenticated user.

    Reads the Authorization header, strips the 'Bearer ' prefix, decodes
    the JWT, and returns an AuthenticatedUser object. Raises 401 if the
    header is missing, malformed, expired, or contains invalid credentials.
    Injected into every protected route via Depends(get_current_user).
    """
    if not authorization.startswith("Bearer "):
        raise UnauthorizedException("Invalid authorization header format")

    token = authorization.removeprefix("Bearer ")
    try:
        payload = decode_access_token(token)
    except ValueError:
        raise UnauthorizedException("Invalid or expired token")

    user_id = payload.get("sub")
    email = payload.get("email")
    if not user_id or not email:
        raise UnauthorizedException("Invalid token payload")

    return AuthenticatedUser(user_id=user_id, email=email)
