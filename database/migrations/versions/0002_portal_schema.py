"""Add the CrediFlow customer-portal tables (users, sessions, applications, loans)."""

from alembic import op
from database import portal_models  # noqa: F401  (registers the tables on Base)
from database.models import Base

revision = "0002_portal_schema"
down_revision = "0001_operational_schema"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # create_all only creates tables that are missing, so this is safe on a database
    # that already ran 0001.
    Base.metadata.create_all(bind=op.get_bind())


def downgrade() -> None:
    for name in (
        "loan_installments",
        "loans",
        "loan_applications",
        "portal_sessions",
        "portal_users",
    ):
        Base.metadata.tables[name].drop(bind=op.get_bind(), checkfirst=True)
