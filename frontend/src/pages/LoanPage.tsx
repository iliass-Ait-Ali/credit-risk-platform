import { ArrowLeft, Calendar, CreditCard, Download, MessageCircle, PartyPopper, Wallet } from "lucide-react";
import { useState } from "react";
import { Link, useLocation, useParams } from "react-router-dom";
import { api, ApiError, type Installment, type Loan } from "../api";
import { useAsync } from "../hooks";
import { isoDate, mad, madExact, rate } from "../money";
import { useConfig } from "../session";
import { InstallmentChip, LoanChip } from "../status";
import { Alert, Button, Card, Field, Modal, Spinner } from "../ui";

type Dialog = { kind: "pay"; row: Installment } | { kind: "view"; row: Installment } | { kind: "day" } | null;

export function LoanPage() {
  const { id = "" } = useParams();
  const config = useConfig();
  const location = useLocation();
  const justSigned = Boolean((location.state as { justSigned?: boolean } | null)?.justSigned);
  const { data, error, loading, setData } = useAsync(() => api.loan(id), [id]);
  const [tab, setTab] = useState<"upcoming" | "all">("upcoming");
  const [dialog, setDialog] = useState<Dialog>(null);
  const [day, setDay] = useState(15);
  const [busy, setBusy] = useState(false);
  const [problem, setProblem] = useState<string | null>(null);

  if (loading && !data) return <Spinner label="Loading your loan" />;
  if (error || !data) {
    return (
      <div className="page">
        <Alert tone="danger">{error?.message ?? "Loan not found."}</Alert>
      </div>
    );
  }
  const loan: Loan = data;
  const rows = tab === "upcoming" ? loan.installments.filter((row) => row.status !== "paid").slice(0, 6) : loan.installments;
  const next = loan.installments.find((row) => row.payable);

  const act = async (work: () => Promise<Loan>) => {
    setBusy(true);
    setProblem(null);
    try {
      setData(await work());
      setDialog(null);
    } catch (caught) {
      setProblem(caught instanceof ApiError ? caught.message : "Something went wrong.");
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="page loan-page">
      <Link to="/applications" className="back-link">
        <ArrowLeft size={18} /> Back to Applications
      </Link>
      <div className="loan-title">
        <h1 tabIndex={-1}>Loan Details</h1>
        <LoanChip status={loan.status} />
      </div>
      {justSigned && (
        <Alert tone="success" title="Agreement signed">
          <span className="inline-icon">
            <PartyPopper size={18} /> Your simulated loan is now active. No funds were transferred: this is a demonstration.
          </span>
        </Alert>
      )}

      <Card className="loan-summary">
        <div className="loan-headline">
          <span className="wallet-icon">
            <Wallet size={34} />
          </span>
          <div>
            <strong>{mad(loan.principal_cents)}</strong>
            <span>{loan.purpose}</span>
          </div>
        </div>
        <dl className="facts-6">
          <div>
            <dt>Loan Term</dt>
            <dd>{loan.term_months} months</dd>
          </div>
          <div>
            <dt>Interest Rate</dt>
            <dd>{rate(loan.rate_bp)}</dd>
          </div>
          <div>
            <dt>Start Date</dt>
            <dd>{loan.start_date}</dd>
          </div>
          <div>
            <dt>Next Payment</dt>
            <dd>{loan.next_due_date ?? "None due"}</dd>
          </div>
          <div>
            <dt>Total Repaid</dt>
            <dd>{madExact(loan.repaid_cents)}</dd>
            <small>({loan.repaid_installments} installments)</small>
          </div>
          <div>
            <dt>Remaining Amount</dt>
            <dd>{madExact(loan.remaining_cents)}</dd>
            <small>({loan.remaining_installments} installments)</small>
          </div>
        </dl>
      </Card>

      <div className="action-bar">
        <Button size="lg" icon={<CreditCard size={20} />} disabled={!next} onClick={() => next && setDialog({ kind: "pay", row: next })}>
          Make a Payment
        </Button>
        <Button size="lg" variant="secondary" to={`/loans/${loan.id}/statement`} icon={<Download size={20} />}>
          Download Statement (PDF)
        </Button>
        <Button size="lg" variant="secondary" icon={<Calendar size={20} />} disabled={!next} onClick={() => (setDay(loan.payment_day), setDialog({ kind: "day" }))}>
          Change Payment Date
        </Button>
        <Button
          size="lg"
          variant="secondary"
          icon={<MessageCircle size={20} />}
          onClick={() => (window.location.href = `mailto:${config.support_email}?subject=Loan ${loan.id.slice(0, 8)}`)}
        >
          Contact Support
        </Button>
      </div>

      <Card className="schedule-card">
        <header>
          <h2>Payment Schedule</h2>
          <div className="tabs" role="tablist">
            <button type="button" role="tab" aria-selected={tab === "upcoming"} className={tab === "upcoming" ? "active" : ""} onClick={() => setTab("upcoming")}>
              Upcoming Installments
            </button>
            <button type="button" role="tab" aria-selected={tab === "all"} className={tab === "all" ? "active" : ""} onClick={() => setTab("all")}>
              All Installments
            </button>
          </div>
        </header>
        <div className={`table-wrap${tab === "all" ? " scroll" : ""}`}>
          <table className="table">
            <thead>
              <tr>
                <th>#</th>
                <th>Due Date</th>
                <th>Amount</th>
                <th>Status</th>
                <th className="right">Action</th>
              </tr>
            </thead>
            <tbody>
              {rows.length === 0 && (
                <tr>
                  <td colSpan={5} className="empty-note">
                    Nothing left to pay. This loan is fully repaid.
                  </td>
                </tr>
              )}
              {rows.map((row) => (
                <tr key={row.number}>
                  <td data-label="#">{row.number}</td>
                  <td data-label="Due Date">{row.due_date}</td>
                  <td data-label="Amount">{madExact(row.amount_cents)}</td>
                  <td data-label="Status">
                    <InstallmentChip status={row.status} />
                  </td>
                  <td className="right" data-label="">
                    {row.payable ? (
                      <Button onClick={() => setDialog({ kind: "pay", row })}>Pay Now</Button>
                    ) : (
                      <Button variant="secondary" onClick={() => setDialog({ kind: "view", row })}>
                        View
                      </Button>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Card>
      <p className="field-hint center-text">{loan.disclaimer}</p>

      {dialog?.kind === "pay" && (
        <Modal
          title={`Pay instalment ${dialog.row.number}`}
          onClose={() => setDialog(null)}
          actions={
            <>
              <Button variant="secondary" onClick={() => setDialog(null)}>
                Cancel
              </Button>
              <Button disabled={busy} onClick={() => act(() => api.pay(loan.id, dialog.row.number))}>
                {busy ? "Processing..." : `Pay ${madExact(dialog.row.amount_cents)}`}
              </Button>
            </>
          }
        >
          <p>
            Due <strong>{dialog.row.due_date}</strong>: {madExact(dialog.row.principal_cents)} principal + {madExact(dialog.row.interest_cents)} interest.
          </p>
          <Alert tone="warning">Simulation: confirming marks the instalment as paid. No money moves.</Alert>
          {problem && <Alert tone="danger">{problem}</Alert>}
        </Modal>
      )}
      {dialog?.kind === "view" && (
        <Modal title={`Instalment ${dialog.row.number}`} onClose={() => setDialog(null)} actions={<Button onClick={() => setDialog(null)}>Close</Button>}>
          <dl className="rows boxed">
            {[
              ["Due date", dialog.row.due_date],
              ["Amount", madExact(dialog.row.amount_cents)],
              ["of which principal", madExact(dialog.row.principal_cents)],
              ["of which interest", madExact(dialog.row.interest_cents)],
              ["Balance after payment", madExact(dialog.row.balance_after_cents)],
              ["Paid on", dialog.row.paid_at ? isoDate(dialog.row.paid_at) : "Not yet paid"],
            ].map(([label, value]) => (
              <div key={label}>
                <dt>{label}</dt>
                <dd>{value}</dd>
              </div>
            ))}
          </dl>
          {dialog.row.status !== "paid" && !dialog.row.payable && <p className="muted">Instalments are paid in order, starting with the next one due.</p>}
        </Modal>
      )}
      {dialog?.kind === "day" && (
        <Modal
          title="Change payment date"
          onClose={() => setDialog(null)}
          actions={
            <>
              <Button variant="secondary" onClick={() => setDialog(null)}>
                Cancel
              </Button>
              <Button disabled={busy || day === loan.payment_day} onClick={() => act(() => api.paymentDay(loan.id, day))}>
                {busy ? "Saving..." : "Save"}
              </Button>
            </>
          }
        >
          <Field label="Pay on day" hint="Applies to every instalment not yet paid.">
            {(props) => (
              <select {...props} value={day} onChange={(e) => setDay(Number(e.target.value))}>
                {Array.from({ length: 28 }, (_, index) => index + 1).map((value) => (
                  <option key={value} value={value}>
                    Day {value}
                  </option>
                ))}
              </select>
            )}
          </Field>
          {problem && <Alert tone="danger">{problem}</Alert>}
        </Modal>
      )}
    </div>
  );
}
