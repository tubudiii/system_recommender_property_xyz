from pydantic import BaseModel

class Rating(BaseModel):
    user_id: int
    boarding_house_id: int
    rating: int

class RequestBody(BaseModel):
    user_id: int
    ratings: list[Rating]