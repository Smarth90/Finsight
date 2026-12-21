from app.database import database
from app.schemas.company import CompanyResponse


def get_all_companies():
    documents = database.companies.find(
        {"is_active": True},
        {"_id": 0}
    )

    companies = [
        CompanyResponse.model_validate(document)
        for document in documents
    ]

    return companies