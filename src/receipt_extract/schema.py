from pydantic import BaseModel, Field


class LineItem(BaseModel):
    description: str
    quantity: str | None = None
    amount: str | None = Field(None, description="Line total exactly as printed, e.g. '43.636'")


class Receipt(BaseModel):
    """Amounts stay as printed text. Code normalizes them later, the same way for every pipeline."""

    merchant_name: str | None = None
    merchant_address: str | None = None
    date: str | None = Field(None, description="Exactly as printed")
    line_items: list[LineItem] = Field(default_factory=list)
    subtotal: str | None = None
    tax: str | None = None
    total: str | None = None
