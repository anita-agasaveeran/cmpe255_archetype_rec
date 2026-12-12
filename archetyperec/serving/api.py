"""REST API over a saved run.

    GET  /health
    GET  /model                                   run name, model, test metrics
    GET  /archetypes                              every archetype with top games and tags
    GET  /users/{user_id}/recommendations?k=10
    GET  /users/{user_id}/archetypes              the user's archetype weights
    POST /users/{user_id}/remix                   re-rank with new archetype weights
    POST /recommend                               recommendations for a visitor not in the dataset
    GET  /items/{item_id}/similar?k=10
"""
from __future__ import annotations

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from .artifacts import ServingModel, UnknownItemsError


class RecommendRequest(BaseModel):
    """"Build my library": a visitor lists games they play instead of signing in."""

    item_ids: list[str] = Field(..., description="Steam app IDs of games the visitor plays; duplicates are ignored")
    k: int = Field(10, ge=1, le=100)
    weights: list[float] | None = Field(
        None, description="one non-negative weight per archetype, for the remix sliders; omit for plain recommendations")
    explain: bool = Field(False, description="add each score's split into average player, archetypes and other")


class RemixRequest(BaseModel):
    weights: list[float] = Field(..., description="one non-negative weight per archetype; rescaled to sum to 1")
    k: int = Field(10, ge=1, le=100)
    explain: bool = Field(False, description="add each score's split into average player, archetypes and other")


def create_app(run_dir: str, model: ServingModel | None = None) -> FastAPI:
    model = model or ServingModel.load(run_dir)
    app = FastAPI(title="ArchetypeRec", version="0.1.0",
                  description="Steam game recommendations explained by player archetypes.")
    app.state.model = model

    def lookup(fn, *args):
        try:
            return fn(*args)
        except KeyError as e:
            raise HTTPException(status_code=404, detail=str(e.args[0])) from e
        except (ValueError, RuntimeError) as e:
            raise HTTPException(status_code=422, detail=str(e)) from e

    @app.get("/health")
    def health():
        return {"status": "ok", "users": len(model.user_ids), "items": len(model.item_ids),
                "archetypes": model.archetypes.k if model.archetypes else 0}

    @app.get("/model")
    def model_info():
        m = model.metrics
        return {"run_name": m.get("run_name"), "model": m.get("model"), "test": m.get("test"),
                "archetypes": m.get("archetypes")}

    @app.get("/archetypes")
    def archetypes():
        if model.archetypes is None:
            raise HTTPException(status_code=404, detail="this run has no archetypes")
        return {"variance_explained": model.archetypes.variance_explained,
                "archetypes": model.archetypes.descriptions}

    @app.get("/users/{user_id}/recommendations")
    def recommendations(user_id: str, k: int = Query(10, ge=1, le=100),
                        explain: bool = Query(False, description="add each score's archetype breakdown")):
        return {"user_id": user_id, "items": lookup(model.recommend, user_id, k, explain)}

    @app.get("/users/{user_id}/archetypes")
    def user_archetypes(user_id: str):
        return {"user_id": user_id, "weights": lookup(model.user_archetypes, user_id)}

    @app.post("/users/{user_id}/remix")
    def remix(user_id: str, body: RemixRequest):
        return {"user_id": user_id, "items": lookup(model.remix, user_id, body.weights, body.k, body.explain)}

    @app.post("/recommend")
    def recommend_for_items(body: RecommendRequest):
        """Recommendations for a visitor who is not in the dataset, from the games they list.

        Graders are not in the training data, so this is the entry point the web app uses for
        anyone who has not signed in. ``weights`` re-ranks the result with the remix sliders.
        """
        try:
            if body.weights is None:
                return model.recommend_for_items(body.item_ids, body.k, None, body.explain)
            return model.remix_for_items(body.item_ids, body.weights, body.k, None, body.explain)
        except UnknownItemsError as e:
            # Return the IDs, not a message: the app highlights the games it could not find.
            raise HTTPException(status_code=404,
                                detail={"error": "unknown items", "item_ids": e.item_ids}) from e
        except KeyError as e:
            raise HTTPException(status_code=404, detail=str(e.args[0])) from e
        except (ValueError, RuntimeError) as e:
            raise HTTPException(status_code=422, detail=str(e)) from e

    @app.get("/items/{item_id}/similar")
    def similar(item_id: str, k: int = Query(10, ge=1, le=100)):
        return {"item_id": item_id, "items": lookup(model.similar_items, item_id, k)}

    return app
