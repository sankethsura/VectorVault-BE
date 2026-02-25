from fastapi import APIRouter, Depends

from app.schemas.auth import RegisterRequest, LoginRequest, GoogleAuthRequest, TokenResponse, UserResponse
from app.services import auth_service
from app.utils.dependencies import AuthenticatedUser, get_current_user

router = APIRouter()


@router.post("/register", response_model=TokenResponse)
async def register(body: RegisterRequest) -> TokenResponse:
    """POST /auth/register — Create a new user account.

    Accepts email and password, validates uniqueness, hashes the password,
    stores the user in MongoDB, and returns a JWT for immediate login.
    No authentication required.
    """
    result = await auth_service.register_user(body.email, body.password)
    return TokenResponse(**result)


@router.post("/login", response_model=TokenResponse)
async def login(body: LoginRequest) -> TokenResponse:
    """POST /auth/login — Authenticate with email and password.

    Verifies credentials against the stored bcrypt hash and returns
    a signed JWT access token. Token expires after JWT_EXPIRATION_HOURS.
    No authentication required.
    """
    result = await auth_service.login_user(body.email, body.password)
    return TokenResponse(**result)


@router.post("/google", response_model=TokenResponse)
async def google_auth(body: GoogleAuthRequest) -> TokenResponse:
    """POST /auth/google — Sign in or register with a Google ID token.

    Accepts the credential string returned by Google Sign-In, verifies it
    server-side, and returns a VectorVault JWT. Creates a new account if the
    email has never been seen before; otherwise signs in the existing user.
    No authentication required.
    """
    result = await auth_service.google_auth_user(body.credential)
    return TokenResponse(**result)


@router.get("/me", response_model=UserResponse)
async def get_me(user: AuthenticatedUser = Depends(get_current_user)) -> UserResponse:
    """GET /auth/me — Return the authenticated user's profile.

    Requires a valid JWT in the Authorization header. Returns the
    user's id, email, and account creation date. Used by the frontend
    to display user info in the sidebar and settings page.
    """
    profile = await auth_service.get_user_profile(user.user_id)
    return UserResponse(**profile)
