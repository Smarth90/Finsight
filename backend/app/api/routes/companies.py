from fastapi import APIRouter

from app.services.company_service import get_all_companies

router = APIRouter(
    prefix="/companies",
    tags=["Companies"]
)


@router.get("/")
def list_companies():
    companies = get_all_companies()

    return {
        "count": len(companies),
        "companies": companies
    }