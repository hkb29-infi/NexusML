from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    DATABASE_URL: str = "postgresql://nexus:dev_password@localhost:5432/nexusml"
    REDIS_URL: str = "redis://localhost:6379/0"
    SECRET_KEY: str = "local-development-secret-change-me"
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 30
    WORKER_TOKEN: str = "local-development-worker-token"

    class Config:
        env_file = ".env"

settings = Settings()
