from pydantic import BaseModel


class HealthResult(BaseModel):
    status: str
    pipeline: dict
    runtime: dict | None = None
    workers: dict | None = None
