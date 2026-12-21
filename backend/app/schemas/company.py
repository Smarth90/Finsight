from pydantic import BaseModel,ConfigDict

class CompanyResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")

    ticker: str
    name: str
    sector: str
    industry: str
    description: str
    market_cap: float