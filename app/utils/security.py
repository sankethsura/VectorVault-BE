from datetime import datetime, timedelta, timezone

import bcrypt
from jose import JWTError, jwt

from app.config import settings


def hash_password(password: str) -> str:
    """Hash a plaintext password using bcrypt.

    Used during user registration to store a secure, salted hash
    in MongoDB instead of the raw password. Bcrypt automatically
    generates a unique salt per hash.
    """
    return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")


def verify_password(plain_password: str, hashed_password: str) -> bool:
    """Compare a plaintext password against a bcrypt hash.

    Used during login to verify the user's password matches the stored
    hash without ever decrypting it. Returns True if they match.
    """
    return bcrypt.checkpw(plain_password.encode("utf-8"), hashed_password.encode("utf-8"))


def create_access_token(user_id: str, email: str) -> str:
    """Generate a signed JWT access token for an authenticated user.

    Encodes user_id (as 'sub') and email into the payload along with
    expiration and issued-at timestamps. Token is signed with HS256
    using the app's secret key. Returned to the client after login/register.
    """
    expire = datetime.now(timezone.utc) + timedelta(hours=settings.JWT_EXPIRATION_HOURS)
    payload = {
        "sub": user_id,
        "email": email,
        "exp": expire,
        "iat": datetime.now(timezone.utc),
    }
    return jwt.encode(payload, settings.JWT_SECRET_KEY, algorithm=settings.JWT_ALGORITHM)


def decode_access_token(token: str) -> dict:
    """Decode and verify a JWT access token.

    Validates the signature and expiration. Returns the decoded payload
    containing user_id ('sub') and email. Raises ValueError if the token
    is invalid, expired, or tampered with. Used by the auth dependency
    to authenticate every protected API request.
    """
    try:
        payload = jwt.decode(
            token, settings.JWT_SECRET_KEY, algorithms=[settings.JWT_ALGORITHM]
        )
        return payload
    except JWTError as e:
        raise ValueError(f"Invalid token: {e}")
