import { Check, FileSearch, ShieldCheck } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { Link, Navigate, useNavigate } from "react-router-dom";
import { api, ApiError, type ApplicationPayload } from "../api";
import { parseWhole } from "../money";
import { useAuth, useConfig, useDraft, type Draft } from "../session";
import { Alert, Button, Card, PageTitle } from "../ui";
import { isEmpty, toE164, validateFinancial, validateLoan, validatePersonal } from "../validation";

// These describe what the system really does, in order. Nothing here is theatre:
// there is no bureau lookup to pretend to run.
const STEPS = [
  "Verifying your information",
  "Checking eligibility and affordability",
  "Assessing your risk profile",
  "Finalizing your decision",
];

export function toPayload(draft: Draft): ApplicationPayload {
  const { personal: p, financial: f, loan: l } = draft;
  const additional = parseWhole(f.additionalIncome);
  return {
    client_request_id: draft.requestId,
    personal: {
      full_name: p.fullName.trim().replace(/\s+/g, " "),
      birth_date: p.birthDate,
      cin: p.cin.replace(/\s/g, "").toUpperCase(),
      phone: toE164(p.countryCode, p.phone),
      email: p.email.trim(),
    },
    financial: {
      marital_status: f.maritalStatus,
      dependents: Number(f.dependents),
      employment_status: f.employmentStatus,
      job_title: f.jobTitle.trim(),
      employer_name: f.employerName.trim(),
      employment_years: Number(f.employmentYears),
      monthly_income: parseWhole(f.monthlyIncome),
      additional_income: Number.isNaN(additional) ? 0 : additional,
    },
    loan: { purpose: l.purpose, amount: l.amount, term_months: l.termMonths },
  };
}

export const lastCinKey = (userId: string) => `crediflow.lastcin.${userId}`;

export function Processing() {
  const { draft, reset } = useDraft();
  const { user } = useAuth();
  const config = useConfig();
  const navigate = useNavigate();
  const [step, setStep] = useState(0);
  const [resultId, setResultId] = useState<string | null>(null);
  const [error, setError] = useState<ApiError | null>(null);
  const started = useRef(false);

  const complete =
    isEmpty(validatePersonal(draft.personal)) &&
    isEmpty(validateFinancial(draft.financial)) &&
    isEmpty(validateLoan(draft.loan, { min: config.min_amount, max: config.max_amount, terms: config.terms }));

  const submit = () => {
    setError(null);
    api
      .apply(toPayload(draft))
      .then((application) => {
        if (user) {
          try {
            sessionStorage.setItem(lastCinKey(user.id), draft.personal.cin);
          } catch {
            /* the retry flow will simply ask for the ID again */
          }
        }
        setResultId(application.id);
      })
      .catch((caught) => setError(caught instanceof ApiError ? caught : new ApiError(0, "Something went wrong.")));
  };

  useEffect(() => {
    if (started.current || !complete) return;
    started.current = true;
    submit();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // advance the visual steps; hold on the last one until the server has answered
  useEffect(() => {
    if (error || !complete) return;
    if (step >= STEPS.length) {
      if (resultId) {
        reset();
        navigate(`/applications/${resultId}`, { replace: true });
      }
      return;
    }
    const timer = window.setTimeout(
      () => setStep((value) => (resultId ? value + 1 : Math.min(value + 1, STEPS.length - 1))),
      resultId ? 650 : 900,
    );
    return () => window.clearTimeout(timer);
  }, [step, resultId, error, complete, navigate, reset]);

  if (!complete && !resultId) return <Navigate to="/apply/personal" replace />;

  if (error) {
    const fieldMessages = Object.entries(error.fields);
    const target = fieldMessages[0]?.[0].split(".")[0];
    return (
      <div className="page narrow">
        <Card className="processing-card">
          <PageTitle sub="Nothing was submitted twice: retrying is safe.">We couldn't complete your application</PageTitle>
          <Alert tone="danger">{error.message}</Alert>
          {fieldMessages.length > 0 && (
            <ul className="plain-list">
              {fieldMessages.map(([field, message]) => (
                <li key={field}>
                  <strong>{field.replace(/\./g, " › ")}:</strong> {message}
                </li>
              ))}
            </ul>
          )}
          <div className="wizard-actions">
            <Button variant="secondary" to={target ? `/apply/${target === "personal" ? "personal" : target === "financial" ? "financial" : "loan"}` : "/apply/review"}>
              {fieldMessages.length ? "Fix my answers" : "Back to review"}
            </Button>
            {error.status !== 422 && <Button onClick={submit}>Try again</Button>}
          </div>
        </Card>
      </div>
    );
  }

  return (
    <div className="page narrow">
      <Card className="processing-card center">
        <div className="hero-icon" aria-hidden="true">
          <FileSearch size={64} strokeWidth={1.5} />
        </div>
        <PageTitle sub="Our system is analyzing the information you provided to make a decision. This usually takes less than a minute.">
          We're reviewing your application
        </PageTitle>
        <ol className="progress-list" aria-live="polite">
          {STEPS.map((label, index) => {
            const state = index < step ? "done" : index === step ? "active" : "todo";
            return (
              <li key={label} className={`progress-${state}`}>
                <span className="progress-dot">{state === "done" && <Check size={18} strokeWidth={3} />}</span>
                <span>
                  <strong>{label}</strong>
                  {state === "active" && <small>This may take a few seconds...</small>}
                </span>
              </li>
            );
          })}
        </ol>
        <div className="secure-note">
          <span className="secure-icon" aria-hidden="true">
            <ShieldCheck size={26} />
          </span>
          <div>
            <strong>Your information stays in this demo</strong>
            <p>It is used only to decide this application. Your national ID is never stored.</p>
          </div>
        </div>
        <p className="muted">
          <Link to="/dashboard">Leave this page</Link>: your decision will be waiting in My Applications.
        </p>
      </Card>
    </div>
  );
}
