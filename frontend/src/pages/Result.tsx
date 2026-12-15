import { ArrowRight, CircleAlert, CircleCheck, Clock, Download, FileX, Hourglass, Lightbulb } from "lucide-react";
import { useMemo } from "react";
import { Navigate, useNavigate, useParams } from "react-router-dom";
import type { Application } from "../api";
import { useAsync } from "../hooks";
import { api } from "../api";
import { longDate, mad, madExact, rate } from "../money";
import { draftFromApplication, useAuth, useConfig, useDraft } from "../session";
import { Alert, Button, Card, PageTitle, Spinner } from "../ui";
import { lastCinKey } from "./Processing";

function Confetti() {
  const pieces = useMemo(
    () =>
      Array.from({ length: 22 }, (_, index) => ({
        left: `${(index * 37) % 100}%`,
        delay: `${(index % 7) * 0.12}s`,
        hue: ["#2fbf71", "#f5b53d", "#7cc7e8", "#cfe8d6", "#e9d9ff"][index % 5],
        rotate: `${(index * 53) % 360}deg`,
      })),
    [],
  );
  return (
    <div className="confetti" aria-hidden="true">
      {pieces.map((piece, index) => (
        <i key={index} style={{ left: piece.left, background: piece.hue, animationDelay: piece.delay, transform: `rotate(${piece.rotate})` }} />
      ))}
    </div>
  );
}

function Approved({ application }: { application: Application }) {
  const expires = application.offer_expires_at ? longDate(application.offer_expires_at) : null;
  return (
    <div className="page narrow">
      <Card className="result-card center">
        <Confetti />
        <span className="big-check" aria-hidden="true">
          <CircleCheck size={84} fill="var(--green)" stroke="#fff" strokeWidth={2} />
        </span>
        <PageTitle sub="Your application has been approved. Here are your loan details.">
          <span className="title-green">Loan Approved!</span>
        </PageTitle>
        <dl className="stat-grid">
          <div>
            <dt>Loan Amount</dt>
            <dd>{mad(application.amount_cents)}</dd>
          </div>
          <div>
            <dt>Loan Term</dt>
            <dd>{application.term_months} months</dd>
          </div>
          <div>
            <dt>Monthly Payment</dt>
            <dd>{madExact(application.monthly_payment_cents ?? 0)}</dd>
          </div>
          <div>
            <dt>Interest Rate</dt>
            <dd>{rate(application.rate_bp ?? 0)}</dd>
          </div>
        </dl>
        <p className="muted">
          Total repayable {madExact(application.total_repayable_cents ?? 0)}
          {expires ? ` · offer valid until ${expires}` : ""}
        </p>
        <div className="next-steps">
          <CircleCheck size={34} fill="var(--green)" stroke="#fff" />
          <div>
            <strong>Next Steps</strong>
            <p>Review and sign your loan agreement to receive the funds.</p>
          </div>
        </div>
        <div className="result-actions">
          <Button size="lg" to={`/applications/${application.id}/agreement`} iconAfter={<ArrowRight size={18} />}>
            View &amp; Sign Agreement
          </Button>
          <Button size="lg" variant="secondary" to={`/applications/${application.id}/offer`} icon={<Download size={18} />}>
            Download Offer (PDF)
          </Button>
        </div>
        <p className="field-hint">{application.disclaimer}</p>
      </Card>
    </div>
  );
}

function Declined({ application }: { application: Application }) {
  const { user } = useAuth();
  const config = useConfig();
  const { replace } = useDraft();
  const navigate = useNavigate();
  const suggested = application.max_affordable_amount;

  const retry = () => {
    const requested = application.amount_cents / 100;
    const lower = suggested ?? Math.max(config.min_amount, Math.floor(requested / 2 / 5000) * 5000);
    let cin = "";
    try {
      cin = (user && sessionStorage.getItem(lastCinKey(user.id))) || "";
    } catch {
      /* ask for it again */
    }
    replace(draftFromApplication(application, Math.min(lower, requested), config, user, cin));
    navigate("/apply/loan");
  };

  return (
    <div className="page narrow">
      <div className="result-plain center">
        <span className="decline-icon" aria-hidden="true">
          <FileX size={72} strokeWidth={1.5} />
        </span>
        <PageTitle sub="Based on the information provided, we cannot offer you a loan right now.">
          We're unable to approve your loan at this time
        </PageTitle>
      </div>
      <Card className="reasons-card">
        <h2>
          <CircleAlert size={26} fill="var(--red)" stroke="#fff" /> Main reasons
        </h2>
        <ul>
          {application.reasons.map((reason) => (
            <li key={reason.code}>
              <CircleAlert size={22} fill="#f28b8e" stroke="#fff" />
              <span>{reason.title}</span>
            </li>
          ))}
        </ul>
        {suggested && (
          <p className="suggestion">
            <Lightbulb size={18} style={{ flex: "none", marginTop: 3 }} />
            <span>
              Based on your income, an amount up to <strong>{mad(suggested * 100)}</strong> over this term may be possible.
            </span>
          </p>
        )}
      </Card>
      <div className="result-actions">
        <Button size="lg" onClick={retry} iconAfter={<ArrowRight size={18} />}>
          Try a Lower Amount
        </Button>
        <Button size="lg" variant="secondary" onClick={() => (window.location.href = `mailto:${config.support_email}?subject=Application ${application.reference}`)}>
          Contact Support
        </Button>
      </div>
      <Card className="todo-card">
        <h2>What can you do?</h2>
        <ul>
          {application.next_steps.map((step) => (
            <li key={step}>
              <CircleCheck size={26} fill="var(--green)" stroke="#fff" />
              <span>{step}</span>
            </li>
          ))}
        </ul>
      </Card>
      <p className="field-hint center-text">
        Reference {application.reference}. This decision was made by written rules; no model overrode it.
      </p>
    </div>
  );
}

function InReview({ application }: { application: Application }) {
  return (
    <div className="page narrow">
      <Card className="result-card center">
        <span className="review-icon" aria-hidden="true">
          <Hourglass size={64} strokeWidth={1.5} />
        </span>
        <PageTitle sub="Your application needs a closer look by a person. We'll update this page within 1 to 2 business days.">
          Your application is under review
        </PageTitle>
        <dl className="stat-grid">
          <div>
            <dt>Requested amount</dt>
            <dd>{mad(application.amount_cents)}</dd>
          </div>
          <div>
            <dt>Requested term</dt>
            <dd>{application.term_months} months</dd>
          </div>
        </dl>
        <p className="muted">Reference {application.reference}. You'll see a notification here when there's a decision.</p>
        <div className="result-actions">
          <Button size="lg" to="/dashboard">
            Back to dashboard
          </Button>
        </div>
      </Card>
    </div>
  );
}

function Expired({ application }: { application: Application }) {
  return (
    <div className="page narrow">
      <Card className="result-card center">
        <span className="review-icon" aria-hidden="true">
          <Clock size={64} strokeWidth={1.5} />
        </span>
        <PageTitle sub={`The offer for ${mad(application.amount_cents)} was valid until ${application.offer_expires_at ? longDate(application.offer_expires_at) : "a past date"}.`}>
          This offer has expired
        </PageTitle>
        <div className="result-actions">
          <Button size="lg" to="/apply" iconAfter={<ArrowRight size={18} />}>
            Start a new application
          </Button>
        </div>
      </Card>
    </div>
  );
}

export function ResultPage() {
  const { id = "" } = useParams();
  const { data, error, loading } = useAsync(() => api.application(id), [id]);
  if (loading && !data) return <Spinner label="Loading your application" />;
  if (error || !data) {
    return (
      <div className="page narrow">
        <Alert tone="danger">{error?.message ?? "Application not found."}</Alert>
        <Button to="/applications" variant="secondary">
          My Applications
        </Button>
      </div>
    );
  }
  if (data.status === "accepted" && data.loan_id) return <Navigate to={`/loans/${data.loan_id}`} replace />;
  switch (data.status) {
    case "approved":
      return <Approved application={data} />;
    case "declined":
      return <Declined application={data} />;
    case "in_review":
      return <InReview application={data} />;
    default:
      return <Expired application={data} />;
  }
}
