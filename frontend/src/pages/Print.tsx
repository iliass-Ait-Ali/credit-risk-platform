import { ArrowLeft, Printer } from "lucide-react";
import { Link, useParams } from "react-router-dom";
import { api } from "../api";
import { useAsync } from "../hooks";
import { isoDate, longDate, mad, madExact, rate } from "../money";
import { useAuth } from "../session";
import { Alert, Logo, Spinner } from "../ui";

function Sheet({ back, title, reference, children, disclaimer }: { back: string; title: string; reference: string; children: React.ReactNode; disclaimer: string }) {
  return (
    <div className="page print-page">
      <div className="print-toolbar no-print">
        <Link to={back} className="back-link">
          <ArrowLeft size={18} /> Back
        </Link>
        <button type="button" className="btn btn-primary btn-md" onClick={() => window.print()}>
          <Printer size={18} />
          <span>Print / Save as PDF</span>
        </button>
      </div>
      <article className="sheet">
        <header>
          <Logo />
          <div>
            <h1 tabIndex={-1}>{title}</h1>
            <p>Reference {reference}</p>
          </div>
        </header>
        {children}
        <footer>
          <strong>Demonstration document.</strong> {disclaimer}
        </footer>
      </article>
    </div>
  );
}

export function PrintOffer() {
  const { id = "" } = useParams();
  const { data: application, error, loading } = useAsync(() => api.application(id), [id]);
  if (loading && !application) return <Spinner />;
  if (error || !application) return <div className="page"><Alert tone="danger">{error?.message ?? "Not found."}</Alert></div>;
  const a = application.applicant;
  return (
    <Sheet back={`/applications/${id}`} title="Loan Offer" reference={application.reference} disclaimer={application.disclaimer}>
      <p>
        Prepared for <strong>{a?.full_name}</strong> on {application.decided_at ? longDate(application.decided_at) : ""}.
        {application.offer_expires_at && <> This offer is valid until <strong>{longDate(application.offer_expires_at)}</strong>.</>}
      </p>
      <table className="sheet-table">
        <tbody>
          {[
            ["Purpose", application.purpose],
            ["Loan amount", mad(application.amount_cents)],
            ["Term", `${application.term_months} months`],
            ["Annual interest rate", application.rate_bp ? rate(application.rate_bp) : "n/a"],
            ["Monthly instalment", application.monthly_payment_cents ? madExact(application.monthly_payment_cents) : "n/a"],
            ["Total repayable", application.total_repayable_cents ? madExact(application.total_repayable_cents) : "n/a"],
            ["Status", application.status === "approved" ? "Approved, awaiting your signature" : application.status],
          ].map(([label, value]) => (
            <tr key={label}>
              <th>{label}</th>
              <td>{value}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <h2>Conditions</h2>
      <ul>
        <li>The instalment is level and falls due monthly on the payment day you choose when signing.</li>
        <li>The rate was set by your risk band at decision time and is fixed for the life of the loan.</li>
        <li>Repayment may not exceed 40% of your assessed monthly income at the offered rate.</li>
        <li>Additional income is counted at half its declared value until verified.</li>
      </ul>
    </Sheet>
  );
}

export function PrintStatement() {
  const { id = "" } = useParams();
  const { user } = useAuth();
  const { data: loan, error, loading } = useAsync(() => api.loan(id), [id]);
  if (loading && !loan) return <Spinner />;
  if (error || !loan) return <div className="page"><Alert tone="danger">{error?.message ?? "Not found."}</Alert></div>;
  return (
    <Sheet back={`/loans/${id}`} title="Loan Statement" reference={loan.id.slice(0, 8).toUpperCase()} disclaimer={loan.disclaimer}>
      <p>
        Account holder <strong>{user?.full_name}</strong>. Statement date {isoDate(new Date().toISOString())}.
      </p>
      <table className="sheet-table">
        <tbody>
          {[
            ["Loan", `${loan.purpose}, ${mad(loan.principal_cents)} over ${loan.term_months} months at ${rate(loan.rate_bp)}`],
            ["Start date", loan.start_date],
            ["Repaid to date", `${madExact(loan.repaid_cents)} (${loan.repaid_installments} instalments)`],
            ["Remaining", `${madExact(loan.remaining_cents)} (${loan.remaining_installments} instalments)`],
          ].map(([label, value]) => (
            <tr key={label}>
              <th>{label}</th>
              <td>{value}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <h2>Repayment schedule</h2>
      <table className="sheet-table grid">
        <thead>
          <tr>
            <th>#</th>
            <th>Due</th>
            <th>Instalment</th>
            <th>Principal</th>
            <th>Interest</th>
            <th>Balance</th>
            <th>Status</th>
          </tr>
        </thead>
        <tbody>
          {loan.installments.map((row) => (
            <tr key={row.number}>
              <td>{row.number}</td>
              <td>{row.due_date}</td>
              <td>{madExact(row.amount_cents)}</td>
              <td>{madExact(row.principal_cents)}</td>
              <td>{madExact(row.interest_cents)}</td>
              <td>{madExact(row.balance_after_cents)}</td>
              <td>{row.status === "paid" ? `Paid ${isoDate(row.paid_at ?? "")}` : row.status}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </Sheet>
  );
}
