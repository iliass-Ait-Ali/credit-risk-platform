import { PenLine } from "lucide-react";
import { useState } from "react";
import { Navigate, useNavigate, useParams } from "react-router-dom";
import { api, ApiError } from "../api";
import { useAsync } from "../hooks";
import { longDate, mad, madExact, rate } from "../money";
import { useConfig } from "../session";
import { Alert, Button, Card, Field, PageTitle, Spinner } from "../ui";

export function Agreement() {
  const { id = "" } = useParams();
  const config = useConfig();
  const navigate = useNavigate();
  const { data: application, error, loading } = useAsync(() => api.application(id), [id]);
  const [name, setName] = useState("");
  const [day, setDay] = useState(15);
  const [agree, setAgree] = useState(false);
  const [busy, setBusy] = useState(false);
  const [problem, setProblem] = useState<string | null>(null);

  if (loading && !application) return <Spinner label="Loading your offer" />;
  if (error || !application) {
    return (
      <div className="page narrow">
        <Alert tone="danger">{error?.message ?? "Offer not found."}</Alert>
      </div>
    );
  }
  if (application.status === "accepted" && application.loan_id) return <Navigate to={`/loans/${application.loan_id}`} replace />;
  if (application.status !== "approved") return <Navigate to={`/applications/${id}`} replace />;

  const sign = async () => {
    setBusy(true);
    setProblem(null);
    try {
      const loan = await api.accept(application.id, name, day);
      navigate(`/loans/${loan.id}`, { replace: true, state: { justSigned: true } });
    } catch (caught) {
      setProblem(caught instanceof ApiError ? caught.message : "Something went wrong.");
      setBusy(false);
    }
  };

  return (
    <div className="page narrow">
      <Card className="agreement">
        <PageTitle sub="Read the key terms, choose your payment day and sign to accept the offer.">Your loan agreement</PageTitle>
        <dl className="rows boxed">
          {[
            ["Borrower", application.applicant?.full_name ?? ""],
            ["Purpose", application.purpose],
            ["Loan amount", mad(application.amount_cents)],
            ["Term", `${application.term_months} months`],
            ["Annual interest rate", rate(application.rate_bp ?? 0)],
            ["Monthly instalment", madExact(application.monthly_payment_cents ?? 0)],
            ["Total repayable", madExact(application.total_repayable_cents ?? 0)],
            ["Offer valid until", application.offer_expires_at ? longDate(application.offer_expires_at) : ""],
          ].map(([label, value]) => (
            <div key={label}>
              <dt>{label}</dt>
              <dd>{value}</dd>
            </div>
          ))}
        </dl>
        <Alert tone="warning" title="Demonstration only">
          {config.disclaimer} Signing creates a simulated loan and a repayment schedule; no funds are transferred.
        </Alert>
        <Field label="Payment day of the month" hint="Your instalments will fall due on this day, starting next month.">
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
        <Field label="Type your full name to sign" hint={`Exactly as in your application: ${application.applicant?.full_name ?? ""}`}>
          {(props) => <input {...props} autoComplete="off" value={name} onChange={(e) => setName(e.target.value)} />}
        </Field>
        <label className="check">
          <input type="checkbox" checked={agree} onChange={(e) => setAgree(e.target.checked)} />
          <span>I have read the terms above and accept this loan agreement.</span>
        </label>
        {problem && <Alert tone="danger">{problem}</Alert>}
        <div className="wizard-actions">
          <Button variant="secondary" to={`/applications/${application.id}`}>
            Back
          </Button>
          <Button size="lg" icon={<PenLine size={18} />} disabled={!agree || name.trim().length < 3 || busy} onClick={sign}>
            {busy ? "Signing..." : "Sign and accept"}
          </Button>
        </div>
      </Card>
    </div>
  );
}
