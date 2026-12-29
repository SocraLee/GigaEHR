"""FastAPI app for Prism2Service: python -m services.prism2.app"""

from __future__ import annotations

from services.prism2.service import Prism2Service
from services.prism2.settings import Settings


def create_app(service: Prism2Service | None = None):
    from fastapi import FastAPI, Header, HTTPException

    service = service or Prism2Service(Settings.from_env())
    app = FastAPI(title="Offline PRISM2 feature service", version="1.0.0")

    @app.on_event("startup")
    def startup() -> None:
        service.start()

    @app.on_event("shutdown")
    def shutdown() -> None:
        service.stop()

    @app.get("/health")
    def health():
        return {"status": "ok", "worker": "single-gpu", "offline": True}

    @app.post("/jobs")
    def submit(payload: dict, x_delivery_token: str = Header(default="")):
        try:
            return service.submit(payload, x_delivery_token).to_dict()
        except PermissionError as error:
            raise HTTPException(status_code=403, detail=str(error)) from error
        except (KeyError, TypeError, ValueError) as error:
            raise HTTPException(status_code=400, detail=str(error)) from error

    @app.get("/jobs/{job_id}")
    def job(job_id: str):
        try:
            return service.job(job_id).to_dict()
        except KeyError as error:
            raise HTTPException(status_code=404, detail="unknown job") from error

    @app.get("/jobs/{job_id}/result")
    def result(job_id: str):
        try:
            return service.result(job_id).to_dict()
        except KeyError as error:
            raise HTTPException(status_code=404, detail="unknown job") from error
        except RuntimeError as error:
            raise HTTPException(status_code=409, detail=str(error)) from error

    return app


def main() -> None:
    import uvicorn
    uvicorn.run(create_app(), host="127.0.0.1", port=8765)


if __name__ == "__main__":
    main()
