from dependency_injector.wiring import Provide, inject
from fastapi import APIRouter, Depends

from app.api.v1.schema.health import HealthResult
from app.containers import Container
from app.services.conversation import ConversationService
from app.services.health import HealthService

router = APIRouter(tags=["health"])


@router.get("/healthz", response_model=HealthResult)
@inject
async def healthz(
    service: HealthService = Depends(Provide[Container.health_service]),
    conversations: ConversationService = Depends(Provide[Container.conversation_service]),
):
    return HealthResult(
        status=service.check(conversations),
        pipeline=service.pipeline(),
        runtime=service.runtime(conversations),
    )
