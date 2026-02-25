import asyncio
from datetime import datetime

import structlog
from bson import ObjectId
from google.oauth2 import id_token
from google.auth.transport import requests as google_requests

from app.config import settings
from app.database import get_db
from app.utils.security import hash_password, verify_password, create_access_token
from app.utils.exceptions import UnauthorizedException, ValidationException

logger = structlog.get_logger(__name__)


async def register_user(email: str, password: str) -> dict:
    """Register a new user account and return a JWT access token.

    Checks for duplicate email, hashes the password with bcrypt,
    inserts the user document into MongoDB, and generates a signed
    JWT. Raises ValidationException if the email is already taken.

    Args:
        email: User's email address (validated as EmailStr by schema).
        password: Plaintext password (min 8 chars, enforced by schema).

    Returns:
        Dict with 'access_token' and 'token_type' for immediate login.
    """
    db = get_db()

    existing = await db.users.find_one({"email": email})
    if existing:
        raise ValidationException("Email already registered")

    user_doc = {
        "email": email,
        "password_hash": hash_password(password),
    }
    result = await db.users.insert_one(user_doc)
    user_id = str(result.inserted_id)

    logger.info("user_registered", user_id=user_id, email=email)

    token = create_access_token(user_id, email)
    return {"access_token": token, "token_type": "bearer"}


async def login_user(email: str, password: str) -> dict:
    """Authenticate a user with email and password, return a JWT token.

    Looks up the user by email, verifies the password against the stored
    bcrypt hash, and generates a fresh JWT. Raises UnauthorizedException
    with a generic message if either the email doesn't exist or the
    password is wrong (prevents user enumeration).

    Args:
        email: User's email address.
        password: Plaintext password to verify.

    Returns:
        Dict with 'access_token' and 'token_type'.
    """
    db = get_db()

    user = await db.users.find_one({"email": email})
    if not user or not verify_password(password, user["password_hash"]):
        raise UnauthorizedException("Invalid email or password")

    user_id = str(user["_id"])
    token = create_access_token(user_id, email)

    logger.info("user_logged_in", user_id=user_id)
    return {"access_token": token, "token_type": "bearer"}


async def google_auth_user(credential: str) -> dict:
    """Sign in or register a user via Google OAuth ID token.

    Verifies the Google-issued credential (ID token) against Google's public
    keys, extracts the user's email and Google subject ID, then finds or creates
    a matching user in MongoDB. Returns a VectorVault JWT on success.

    Args:
        credential: Google ID token string from the Google Sign-In button.

    Returns:
        Dict with 'access_token' and 'token_type'.
    """
    try:
        id_info = await asyncio.to_thread(
            id_token.verify_oauth2_token,
            credential,
            google_requests.Request(),
            settings.GOOGLE_CLIENT_ID or None,
        )
    except ValueError as exc:
        raise UnauthorizedException(f"Invalid Google token: {exc}")

    email = id_info.get("email")
    google_id = id_info.get("sub")

    if not email or not google_id:
        raise UnauthorizedException("Google token missing required fields")

    db = get_db()
    user = await db.users.find_one({"email": email})

    if user:
        user_id = str(user["_id"])
        if not user.get("google_id"):
            await db.users.update_one({"_id": user["_id"]}, {"$set": {"google_id": google_id}})
        logger.info("user_logged_in_google", user_id=user_id)
    else:
        result = await db.users.insert_one({
            "email": email,
            "google_id": google_id,
            "password_hash": None,
            "created_at": datetime.utcnow(),
        })
        user_id = str(result.inserted_id)
        logger.info("user_registered_google", user_id=user_id, email=email)

    token = create_access_token(user_id, email)
    return {"access_token": token, "token_type": "bearer"}


async def get_user_profile(user_id: str) -> dict:
    """Retrieve the authenticated user's profile from MongoDB.

    Fetches the user document by ObjectId and returns their public
    profile fields. Used by the GET /auth/me endpoint. Raises
    UnauthorizedException if the user_id from the JWT no longer
    exists in the database (e.g., deleted account).

    Args:
        user_id: MongoDB ObjectId string from the decoded JWT.

    Returns:
        Dict with id, email, and created_at.
    """
    db = get_db()

    user = await db.users.find_one({"_id": ObjectId(user_id)})
    if not user:
        raise UnauthorizedException("User not found")

    return {
        "id": str(user["_id"]),
        "email": user["email"],
        "created_at": user.get("created_at", user["_id"].generation_time),
    }
