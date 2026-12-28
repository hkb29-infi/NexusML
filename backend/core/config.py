from pydantic import Field
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    DATABASE_URL: str = "postgresql://nexus:dev_password@localhost:5432/nexusml"
    REDIS_URL: str = "redis://localhost:6379/0"
    SECRET_KEY: str = "local-development-secret-change-me"
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 30
    WORKER_TOKEN: str = "local-development-worker-token"
    JOB_HEARTBEAT_TTL_SECONDS: int = Field(default=30, ge=1)
    JOB_RECONCILIATION_INTERVAL_SECONDS: int = Field(default=15, ge=1)
    FLEET_NODE_TIMEOUT_SECONDS: int = Field(default=30, ge=1)
    SCHEDULER_INTERVAL_SECONDS: int = Field(default=2, ge=1)
    # There is no admin role, so this lets every signed-in user change nodes.
    FLEET_ACTIONS_ENABLED: bool = False

    class Config:
        env_file = ".env"

settings = Settings()
