from datetime import datetime
from typing import Optional

from pydantic import BaseModel, Field, EmailStr


class UserModel(BaseModel):
    """MongoDB 'users' collection schema.

    Stores registered user accounts. The email field has a unique index
    for fast login lookups and duplicate prevention. Passwords are stored
    as bcrypt hashes — the plaintext is never persisted. Google OAuth users
    have no password_hash and are identified by their google_id.
    """

    email: EmailStr
    password_hash: Optional[str] = None
    google_id: Optional[str] = None
    created_at: datetime = Field(default_factory=datetime.utcnow)

    model_config = {"collection": "users"}
