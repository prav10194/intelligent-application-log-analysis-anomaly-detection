
"""FastAPI entry point."""

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from src.api.dependencies import ApiState
from src.api.routes import anomaly_routes, health_routes, log_routes
from src.services.application_settings import ApplicationSettings


async def service_error(request: Request, exc: Exception) -> JSONResponse:
    return JSONResponse(status_code=500, content={"detail": "Internal service error."})


async def invalid_request(request: Request, exc: RequestValidationError) -> JSONResponse:
    issues = [{"loc": error["loc"], "type": error["type"]} for error in exc.errors()]
    return JSONResponse(status_code=422, content={"detail": issues})


def create_app(settings: ApplicationSettings | None = None) -> FastAPI:
    settings = settings or ApplicationSettings.load()
    application = FastAPI(title="Log Analysis and Anomaly Detection")
    application.state.analysis = ApiState(
        logs=settings.log_service(), anomalies=settings.anomaly_service()
    )
    application.add_exception_handler(Exception, service_error)
    application.add_exception_handler(RequestValidationError, invalid_request)
    application.include_router(health_routes.router)
    application.include_router(log_routes.router)
    application.include_router(anomaly_routes.router)
    return application


app = create_app()
