import re
from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator


class TicketAnalysis(BaseModel):
    category: Literal["billing", "technical", "delivery", "refund", "general"]
    priority: Literal["low", "medium", "high", "urgent"]
    sentiment: Literal["positive", "neutral", "negative", "angry"]
    summary: str = Field(max_length=150, description="One-line summary of the issue")
    order_id: Optional[str] = Field(default=None, description="Order id like ORD-12345 if the customer wrote one, otherwise null")
    products: list[str] = Field(default=[], description="Product names mentioned")
    confidence: float = Field(ge=0, le=1, description="How sure you are, from 0.0 to 1.0")
    suggested_reply: str = Field(min_length=20, description="Polite reply to the customer, max 3 sentences")

    @field_validator("order_id")
    @classmethod
    def check_order_id(cls, value):
        if value is None:
            return None
        value = value.strip().upper()
        if not re.fullmatch(r"ORD-\d{5}", value):
            raise ValueError("order_id must look like ORD-12345 or be null")
        return value


class ChatReply(BaseModel):
    answer: str = Field(description="Short, friendly reply to the customer")
    answered_from_context: bool = Field(description="true if the answer is in STORE INFO, false if it is not")
    sources: list[str] = Field(default=[], description="STORE INFO section names used, e.g. ['RETURN POLICY']")
    follow_up_question: Optional[str] = Field(default=None, description="Optional question to ask the customer next")
