import { ArrowRight, Plus, Wallet } from "lucide-react";
import { Link } from "react-router-dom";
import { api, type Application } from "../api";
import { useAsync } from "../hooks";
import { firstName, isoDate, mad, madExact } from "../money";
import { useAuth } from "../session";
import { ApplicationChip, LoanChip } from "../status";
import { Alert, Button, Card, Spinner } from "../ui";

export function ApplicationsTable({ rows, showReference = false }: { rows: Application[]; showReference?: boolean }) {
  return (
    <div className="table-wrap">
      <table className="table">
        <thead>
          <tr>
            <th>Date</th>
            {showReference && <th>Reference</th>}
            <th>Amount</th>
            <th>Purpose</th>
            <th>Status</th>
            <th className="right">Action</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((row) => (
            <tr key={row.id}>
              <td data-label="Date">{isoDate(row.created_at)}</td>
              {showReference && <td data-label="Reference">{row.reference}</td>}
              <td className="strong" data-label="Amount">{mad(row.amount_cents)}</td>
              <td data-label="Purpose">{row.purpose}</td>
              <td data-label="Status">
                <ApplicationChip status={row.status} />
              </td>
              <td className="right" data-label="">
                <Link className="table-link" to={`/applications/${row.id}`}>
                  View
                </Link>
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function Dashboard() {
  const { user } = useAuth();
  const apps = useAsync(() => api.applications(), []);
  const loans = useAsync(() => api.loans(), []);
  const active = loans.data?.find((loan) => loan.status === "active") ?? loans.data?.[0];

  return (
    <div className="page dashboard">
      <section className="dash-top">
        <div className="welcome">
          <h1 tabIndex={-1}>Welcome back, {firstName(user?.full_name ?? "")}!</h1>
          <p>Here's an overview of your loan applications.</p>
          <Button size="lg" to="/apply" iconAfter={<ArrowRight size={20} />}>
            New Application
          </Button>
        </div>

        {loans.loading && !loans.data ? (
          <Card className="active-loan">
            <Spinner />
          </Card>
        ) : active ? (
          <Card className="active-loan">
            <header>
              <h2>Active Loan</h2>
              <LoanChip status={active.status} />
            </header>
            <div className="loan-headline">
              <span className="wallet-icon">
                <Wallet size={34} />
              </span>
              <div>
                <strong>{mad(active.principal_cents)}</strong>
                <span>{active.purpose}</span>
              </div>
            </div>
            <div className="loan-facts">
              <div>
                <span>Monthly Payment</span>
                <strong>{madExact(active.monthly_payment_cents)}</strong>
              </div>
              <div>
                <span>Next Payment</span>
                <strong>{active.next_due_date ?? "None due"}</strong>
              </div>
              <Link className="view-details" to={`/loans/${active.id}`}>
                View Details <ArrowRight size={18} />
              </Link>
            </div>
          </Card>
        ) : (
          <Card className="active-loan empty">
            <Plus size={34} />
            <h2>No active loan yet</h2>
            <p>When you accept an offer it appears here with its repayment schedule.</p>
          </Card>
        )}
      </section>

      <Card className="apps-card">
        <header>
          <h2>My Applications</h2>
          <Button to="/applications" variant="soft" iconAfter={<ArrowRight size={16} />}>
            View All Applications
          </Button>
        </header>
        {apps.loading && !apps.data ? (
          <Spinner />
        ) : apps.error ? (
          <Alert tone="danger">{apps.error.message}</Alert>
        ) : apps.data && apps.data.length > 0 ? (
          <ApplicationsTable rows={apps.data.slice(0, 5)} />
        ) : (
          <p className="empty-note">You haven't applied for a loan yet. It takes about three minutes.</p>
        )}
      </Card>
    </div>
  );
}

export function Applications() {
  const apps = useAsync(() => api.applications(), []);
  return (
    <div className="page">
      <Card className="apps-card">
        <header>
          <h1 tabIndex={-1}>My Applications</h1>
          <Button to="/apply" iconAfter={<ArrowRight size={16} />}>
            New Application
          </Button>
        </header>
        {apps.loading && !apps.data ? (
          <Spinner />
        ) : apps.error ? (
          <Alert tone="danger">{apps.error.message}</Alert>
        ) : apps.data && apps.data.length > 0 ? (
          <ApplicationsTable rows={apps.data} showReference />
        ) : (
          <p className="empty-note">No applications yet.</p>
        )}
      </Card>
    </div>
  );
}
