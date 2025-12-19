from fastapi import FastAPI

from api.routes import jobs

app = FastAPI(title="Video Cleanner")


@app.get("/health")
def health_check():
    return {"status":"ok"}


app.include_router(jobs.router, prefix="/jobs", tags=["jobs"])