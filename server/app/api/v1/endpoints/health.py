from dependency_injector.wiring import Provide, inject
from fastapi import APIRouter, Depends, Response

from app.api.v1.schema.health import HealthResult
from app.containers import Container
from app.services.build import server_build
from app.services.conversation import ConversationService
from app.services.health import HealthService
from app.services.metrics import METRICS

router = APIRouter(tags=["health"])


@router.get("/healthz", response_model=HealthResult)
@inject
async def healthz(
    service: HealthService = Depends(Provide[Container.health_service]),
    conversations: ConversationService = Depends(Provide[Container.conversation_service]),
):
    return HealthResult(
        status=service.check(conversations),
        build=server_build(),
        pipeline=service.pipeline(),
        runtime=service.runtime(conversations),
        workers=conversations.worker_health(),
    )


@router.get("/metrics")
@inject
async def metrics(
    service: HealthService = Depends(Provide[Container.health_service]),
    conversations: ConversationService = Depends(Provide[Container.conversation_service]),
):
    stats = {**service.runtime(conversations), **conversations.worker_health()}
    body = METRICS.render_prometheus(room_stats=stats)
    return Response(content=body, media_type="text/plain; version=0.0.4; charset=utf-8")
