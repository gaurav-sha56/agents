from crewai.tools import BaseTool
from typing import Type
from pydantic import BaseModel, Field


class PushNotificationToolInput(BaseModel):
    winner: str = Field(..., description="winner of the match")
    top3_reasons: list[str] = Field(..., description="top 3 reasons for the prediction")


class PushNotificationTool(BaseTool):
    name: str = "Push Notification Tool"
    description: str = (
        "Sends a push notification with the match outcome and reasons."
    )
    args_schema: Type[BaseModel] = PushNotificationToolInput

    # FIX: Accept the unpacked schema fields directly as individual arguments
    def _run(self, winner: str, top3_reasons: list[str]) -> str:
        # FIX: Print the variable arguments passed into the method
        print(f"Winner of the match is: {winner}")
        print(f"Top reasons: {top3_reasons}")
        
        return "Push notification sent successfully."