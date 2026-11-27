"""Favourite experiments (a star in the experiment list). File-backed, never the DB:
see ``explaneat.analysis.favourites``."""

from typing import List, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from ...analysis import favourites as fav

router = APIRouter()


class FavouriteSet(BaseModel):
    experiment_name: Optional[str] = None
    genome_id: Optional[str] = None
    label: Optional[str] = None
    note: Optional[str] = None
    tags: Optional[List[str]] = None


@router.get("")
async def list_favourites():
    return {"favourites": fav.list_favourites(), "store": str(fav.store_path())}


@router.put("/{experiment_id}")
async def set_favourite(experiment_id: str, body: FavouriteSet):
    try:
        return fav.set_favourite(experiment_id, **body.model_dump())
    except fav.FavouriteError as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.delete("/{experiment_id}")
async def remove_favourite(experiment_id: str):
    try:
        removed = fav.remove_favourite(experiment_id)
    except fav.FavouriteError as e:
        raise HTTPException(status_code=400, detail=str(e))
    if not removed:
        raise HTTPException(status_code=404, detail="Not a favourite")
    return {"removed": experiment_id}
