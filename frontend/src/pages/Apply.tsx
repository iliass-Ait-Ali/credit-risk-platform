import { ArrowLeft, ArrowRight, Banknote, Pencil } from "lucide-react";
import { useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { useNavigate, useSearchParams } from "react-router-dom";
import { api, type Quote } from "../api";
import { grouped, longDate, madExact, parseWhole, rate } from "../money";
import { useConfig, useDraft } from "../session";
import { Alert, Button, Card, Field, Modal, PageTitle, Stepper } from "../ui";
import {
  isEmpty,
  validateFinancial,
  validateLoan,
  validatePersonal,
  type Errors,
} from "../validation";

const STEPS = ["Personal Info", "Financial Info", "Loan Details", "Review"];

// short labels: the visible text of a native <select> is clipped to its width
const COUNTRIES = [
  ["+212", "MA"],
  ["+33", "FR"],
  ["+34", "ES"],
  ["+32", "BE"],
  ["+49", "DE"],
  ["+44", "GB"],
  ["+1", "US"],
];

const EMPLOYMENT_LENGTHS: [string, string][] = [
  ["0.25", "Less than 6 months"],
  ["0.75", "6 to 12 months"],
  ...[1, 2, 3, 4, 5, 6, 7, 8, 9].map((n): [string, string] => [String(n), n === 1 ? "1 year" : `${n} years`]),
  ["10", "10+ years"],
];

const DEPENDENTS: [string, string][] = [
  ...[0, 1, 2, 3, 4, 5].map((n): [string, string] => [String(n), String(n)]),
  ["6", "6 or more"],
];

/** Which fields to show errors for: after a failed Next, or once a field was left. */
function useVisibleErrors(errors: Errors) {
  const [attempted, setAttempted] = useState(false);
  const [touched, setTouched] = useState<Set<string>>(new Set());
  return {
    error: (field: string) => (attempted || touched.has(field) ? errors[field] : undefined),
    blur: (field: string) => setTouched((set) => new Set(set).add(field)),
    attempt: () => setAttempted(true),
  };
}

function Shell({ step, title, sub, children }: { step: number; title: string; sub: string; children: ReactNode }) {
  return (
    <div className="page wizard">
      <Stepper steps={STEPS} current={step} />
      <Card className="wizard-card">
        <PageTitle sub={sub}>{title}</PageTitle>
        {children}
      </Card>
    </div>
  );
}

function Actions({ back, next, nextLabel = "Next", disabled }: { back?: string; next: () => void; nextLabel?: string; disabled?: boolean }) {
  return (
    <div className="wizard-actions">
      {back ? (
        <Button to={back} variant="secondary" icon={<ArrowLeft size={18} />}>
          Back
        </Button>
      ) : (
        <span />
      )}
      <Button size="lg" iconAfter={<ArrowRight size={18} />} onClick={next} disabled={disabled}>
        {nextLabel}
      </Button>
    </div>
  );
}

/** /apply: pick up ?purpose=..., then start at step 1. */
export function ApplyEntry() {
  const [params] = useSearchParams();
  const { draft, setLoan } = useDraft();
  const config = useConfig();
  const navigate = useNavigate();
  const purpose = params.get("purpose");
  useEffect(() => {
    if (purpose && config.purposes.includes(purpose) && draft.loan.purpose !== purpose) {
      setLoan({ ...draft.loan, purpose });
    }
    navigate("/apply/personal", { replace: true });
    // run once on arrival
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);
  return null;
}

// -------------------------------------------------------------- step 1 -----

function MoroccoFlag() {
  return (
    <svg className="flag" viewBox="0 0 30 20" width="30" height="20" aria-hidden="true">
      <rect width="30" height="20" fill="#c1272d" rx="2" />
      <path
        d="M15 5.2l1.6 4.9-4.2-3h5.2l-4.2 3z"
        fill="none"
        stroke="#006233"
        strokeWidth="1.1"
        strokeLinejoin="round"
        transform="translate(0 1)"
      />
    </svg>
  );
}

const formatMoroccan = (digits: string): string => {
  const d = digits.replace(/\D/g, "").replace(/^0/, "").slice(0, 9);
  return [d.slice(0, 1), d.slice(1, 3), d.slice(3, 5), d.slice(5, 7), d.slice(7, 9)].filter(Boolean).join(" ");
};

export function PersonalStep() {
  const { draft, setPersonal } = useDraft();
  const p = draft.personal;
  const navigate = useNavigate();
  const errors = useMemo(() => validatePersonal(p), [p]);
  const visible = useVisibleErrors(errors);
  const set = (patch: Partial<typeof p>) => setPersonal({ ...p, ...patch });
  const today = new Date().toISOString().slice(0, 10);

  const next = () => {
    visible.attempt();
    if (isEmpty(errors)) navigate("/apply/financial");
  };

  return (
    <Shell step={0} title="Let's get to know you" sub="Please provide your basic information to start your loan application.">
      <Alert tone="info">
        This is a demonstration. Use fictional details: nothing you enter is verified or shared.
      </Alert>
      <div className="grid-2">
        <Field label="Full Name" error={visible.error("fullName")}>
          {(props) => (
            <input
              {...props}
              autoComplete="name"
              value={p.fullName}
              onChange={(e) => set({ fullName: e.target.value })}
              onBlur={() => visible.blur("fullName")}
            />
          )}
        </Field>
        <Field label="Date of Birth" error={visible.error("birthDate")}>
          {(props) => (
            <input
              {...props}
              type="date"
              min="1900-01-01"
              max={today}
              autoComplete="bday"
              value={p.birthDate}
              onChange={(e) => set({ birthDate: e.target.value })}
              onBlur={() => visible.blur("birthDate")}
            />
          )}
        </Field>
      </div>
      <Field label="National ID / CIN" error={visible.error("cin")}>
        {(props) => (
          <input
            {...props}
            autoComplete="off"
            maxLength={10}
            placeholder="AB123456"
            value={p.cin}
            onChange={(e) => set({ cin: e.target.value.toUpperCase() })}
            onBlur={() => visible.blur("cin")}
          />
        )}
      </Field>
      <Field label="Phone Number" error={visible.error("phone")}>
        {(props) => (
          <div className="phone-row">
            <div className="country">
              {p.countryCode === "+212" && <MoroccoFlag />}
              <select
                aria-label="Country code"
                value={p.countryCode}
                onChange={(e) => set({ countryCode: e.target.value })}
              >
                {COUNTRIES.map(([code, name]) => (
                  <option key={code} value={code}>
                    {code} {name}
                  </option>
                ))}
              </select>
            </div>
            <input
              {...props}
              type="tel"
              inputMode="tel"
              autoComplete="tel-national"
              placeholder="6 12 34 56 78"
              value={p.phone}
              onChange={(e) => set({ phone: e.target.value })}
              onBlur={() => {
                visible.blur("phone");
                if (p.countryCode === "+212") set({ phone: formatMoroccan(p.phone) });
              }}
            />
          </div>
        )}
      </Field>
      <Field label="Email Address" error={visible.error("email")}>
        {(props) => (
          <input
            {...props}
            type="email"
            inputMode="email"
            autoComplete="email"
            value={p.email}
            onChange={(e) => set({ email: e.target.value })}
            onBlur={() => visible.blur("email")}
          />
        )}
      </Field>
      <Actions next={next} />
    </Shell>
  );
}

// -------------------------------------------------------------- step 2 -----

function MoneyInput({
  value,
  onChange,
  onBlur,
  ...props
}: {
  value: string;
  onChange: (value: string) => void;
  onBlur?: () => void;
} & Record<string, unknown>) {
  return (
    <div className="input-group">
      <input
        {...props}
        inputMode="numeric"
        value={value}
        onChange={(e) => onChange(e.target.value.replace(/[^\d,\s]/g, ""))}
        onBlur={() => {
          const n = parseWhole(value);
          if (!Number.isNaN(n)) onChange(grouped(n));
          onBlur?.();
        }}
      />
      <span className="addon">MAD</span>
    </div>
  );
}

export function FinancialStep() {
  const { draft, setFinancial } = useDraft();
  const config = useConfig();
  const f = draft.financial;
  const navigate = useNavigate();
  const errors = useMemo(() => validateFinancial(f), [f]);
  const visible = useVisibleErrors(errors);
  const set = (patch: Partial<typeof f>) => setFinancial({ ...f, ...patch });

  const next = () => {
    visible.attempt();
    if (isEmpty(errors)) navigate("/apply/loan");
  };

  return (
    <Shell step={1} title="Your financial situation" sub="This information helps us assess your credit eligibility.">
      <div className="grid-2">
        <Field label="Employment Status" error={visible.error("employmentStatus")}>
          {(props) => (
            <select {...props} value={f.employmentStatus} onChange={(e) => set({ employmentStatus: e.target.value })} onBlur={() => visible.blur("employmentStatus")}>
              <option value="" disabled>
                Select...
              </option>
              {config.employment_statuses.map((status) => (
                <option key={status}>{status}</option>
              ))}
            </select>
          )}
        </Field>
        <Field label="Job Title" error={visible.error("jobTitle")}>
          {(props) => (
            <input {...props} autoComplete="organization-title" value={f.jobTitle} onChange={(e) => set({ jobTitle: e.target.value })} onBlur={() => visible.blur("jobTitle")} />
          )}
        </Field>
        <Field label="Monthly Net Income" error={visible.error("monthlyIncome")} hint="Enter your average monthly take-home income.">
          {(props) => (
            <MoneyInput {...props} value={f.monthlyIncome} onChange={(monthlyIncome) => set({ monthlyIncome })} onBlur={() => visible.blur("monthlyIncome")} />
          )}
        </Field>
        <Field label="Additional Income" optional error={visible.error("additionalIncome")} hint="Include any additional regular income (e.g. freelance, rental). Counted at half its value until verified.">
          {(props) => (
            <MoneyInput {...props} value={f.additionalIncome} onChange={(additionalIncome) => set({ additionalIncome })} onBlur={() => visible.blur("additionalIncome")} />
          )}
        </Field>
        <Field label="Employer Name" error={visible.error("employerName")}>
          {(props) => (
            <input {...props} autoComplete="organization" value={f.employerName} onChange={(e) => set({ employerName: e.target.value })} onBlur={() => visible.blur("employerName")} />
          )}
        </Field>
        <Field label="Length of Employment" error={visible.error("employmentYears")}>
          {(props) => (
            <select {...props} value={f.employmentYears} onChange={(e) => set({ employmentYears: e.target.value })} onBlur={() => visible.blur("employmentYears")}>
              <option value="" disabled>
                Select...
              </option>
              {EMPLOYMENT_LENGTHS.map(([value, label]) => (
                <option key={value} value={value}>
                  {label}
                </option>
              ))}
            </select>
          )}
        </Field>
        <Field label="Marital Status" error={visible.error("maritalStatus")}>
          {(props) => (
            <select {...props} value={f.maritalStatus} onChange={(e) => set({ maritalStatus: e.target.value })} onBlur={() => visible.blur("maritalStatus")}>
              <option value="" disabled>
                Select...
              </option>
              {config.marital_statuses.map((status) => (
                <option key={status}>{status}</option>
              ))}
            </select>
          )}
        </Field>
        <Field label="Number of Dependents" error={visible.error("dependents")}>
          {(props) => (
            <select {...props} value={f.dependents} onChange={(e) => set({ dependents: e.target.value })} onBlur={() => visible.blur("dependents")}>
              <option value="" disabled>
                Select...
              </option>
              {DEPENDENTS.map(([value, label]) => (
                <option key={value} value={value}>
                  {label}
                </option>
              ))}
            </select>
          )}
        </Field>
      </div>
      <Actions back="/apply/personal" next={next} />
    </Shell>
  );
}

// -------------------------------------------------------------- step 3 -----

function useQuote(amount: number, term: number): { quote: Quote | null; loading: boolean; failed: boolean } {
  const [quote, setQuote] = useState<Quote | null>(null);
  const [loading, setLoading] = useState(false);
  const [failed, setFailed] = useState(false);
  const config = useConfig();
  useEffect(() => {
    if (!Number.isFinite(amount) || amount < config.min_amount || amount > config.max_amount) return;
    let stale = false;
    setLoading(true);
    const timer = window.setTimeout(() => {
      api
        .quote(amount, term)
        .then((result) => !stale && (setQuote(result), setFailed(false)))
        .catch(() => !stale && setFailed(true))
        .finally(() => !stale && setLoading(false));
    }, 180);
    return () => {
      stale = true;
      window.clearTimeout(timer);
    };
  }, [amount, term, config.min_amount, config.max_amount]);
  return { quote, loading, failed };
}

export function LoanStep() {
  const { draft, setLoan } = useDraft();
  const config = useConfig();
  const l = draft.loan;
  const navigate = useNavigate();
  const [text, setText] = useState(grouped(l.amount));
  const lastTyped = useRef(l.amount);
  const limits = { min: config.min_amount, max: config.max_amount, terms: config.terms };
  const errors = useMemo(() => validateLoan(l, limits), [l, limits.min, limits.max, limits.terms]);
  const visible = useVisibleErrors(errors);
  const { quote, loading, failed } = useQuote(l.amount, l.termMonths);

  // keep the text box in step when the slider (or a restored draft) changes the amount
  useEffect(() => {
    if (lastTyped.current !== l.amount) setText(grouped(l.amount));
  }, [l.amount]);

  const commitText = (value: string) => {
    setText(value);
    const n = parseWhole(value);
    lastTyped.current = n;
    if (!Number.isNaN(n)) setLoan({ ...l, amount: n });
  };

  const next = () => {
    visible.attempt();
    if (isEmpty(errors)) navigate("/apply/review");
  };

  return (
    <Shell step={2} title="Loan details" sub="Choose the amount and term that fit your needs.">
      <div className="purpose-box">
        <span className="purpose-icon">
          <Banknote size={28} />
        </span>
        <Field label="Loan Purpose" error={visible.error("purpose")}>
          {(props) => (
            <select {...props} value={l.purpose} onChange={(e) => setLoan({ ...l, purpose: e.target.value })}>
              {config.purposes.map((purpose) => (
                <option key={purpose}>{purpose}</option>
              ))}
            </select>
          )}
        </Field>
      </div>

      <div className="amount-box">
        <Field label="Loan Amount" error={visible.error("amount")}>
          {(props) => (
            <div className="input-group">
              <input
                {...props}
                inputMode="numeric"
                value={text}
                onChange={(e) => commitText(e.target.value.replace(/[^\d,\s]/g, ""))}
                onBlur={() => {
                  visible.blur("amount");
                  const n = parseWhole(text);
                  if (!Number.isNaN(n)) {
                    const clamped = Math.min(Math.max(n, config.min_amount), config.max_amount);
                    lastTyped.current = clamped;
                    setLoan({ ...l, amount: clamped });
                    setText(grouped(clamped));
                  }
                }}
              />
              <span className="addon">MAD</span>
            </div>
          )}
        </Field>
        <input
          className="slider"
          type="range"
          aria-label="Loan amount"
          min={config.min_amount}
          max={config.max_amount}
          step={5000}
          value={Math.min(Math.max(l.amount, config.min_amount), config.max_amount)}
          onChange={(e) => {
            lastTyped.current = -1;
            setLoan({ ...l, amount: Number(e.target.value) });
          }}
          style={{ ["--fill" as string]: `${((l.amount - config.min_amount) / (config.max_amount - config.min_amount)) * 100}%` }}
        />
        <div className="slider-scale">
          <span>{grouped(config.min_amount)} MAD</span>
          <span>{grouped(config.max_amount)} MAD</span>
        </div>

        <fieldset className="term-group">
          <legend>Loan Term</legend>
          <div className="term-chips" role="radiogroup" aria-label="Loan term">
            {config.terms.map((months) => (
              <button
                key={months}
                type="button"
                role="radio"
                aria-checked={l.termMonths === months}
                className={`term-chip${l.termMonths === months ? " selected" : ""}`}
                onClick={() => setLoan({ ...l, termMonths: months })}
              >
                {months} months
              </button>
            ))}
          </div>
        </fieldset>
      </div>

      <div className={`quote-box${loading ? " loading" : ""}`} aria-live="polite">
        <div>
          <span>Estimated Monthly Payment</span>
          <strong>{quote ? madExact(quote.monthly_payment_cents) : failed ? "Unavailable" : "..."}</strong>
        </div>
        <div>
          <span>Estimated Interest Rate</span>
          <strong>{quote ? rate(quote.annual_rate_bp) : rate(config.indicative_rate_bp)}</strong>
        </div>
      </div>
      <p className="field-hint">
        Estimate only{quote ? `, total repayable ${madExact(quote.total_repayable_cents)}` : ""}. Your final rate is set when your
        application is decided.
      </p>
      <Actions back="/apply/financial" next={next} />
    </Shell>
  );
}

// -------------------------------------------------------------- step 4 -----

const money = (text: string): string => {
  const n = parseWhole(text);
  return Number.isNaN(n) ? text : grouped(n);
};

function Rows({ rows }: { rows: [string, string][] }) {
  return (
    <dl className="rows">
      {rows.map(([label, value]) => (
        <div key={label}>
          <dt>{label}</dt>
          <dd>{value}</dd>
        </div>
      ))}
    </dl>
  );
}

function ReviewCard({ title, to, children }: { title: string; to: string; children: ReactNode }) {
  return (
    <Card className="review-card">
      <header>
        <h2>{title}</h2>
        <Button to={to} variant="soft" icon={<Pencil size={15} />}>
          Edit
        </Button>
      </header>
      {children}
    </Card>
  );
}

export function ReviewStep() {
  const { draft } = useDraft();
  const config = useConfig();
  const navigate = useNavigate();
  const [agreed, setAgreed] = useState(false);
  const [terms, setTerms] = useState(false);
  const { personal: p, financial: f, loan: l } = draft;
  const { quote } = useQuote(l.amount, l.termMonths);

  const problems: [string, Errors][] = [
    ["/apply/personal", validatePersonal(p)],
    ["/apply/financial", validateFinancial(f)],
    ["/apply/loan", validateLoan(l, { min: config.min_amount, max: config.max_amount, terms: config.terms })],
  ];
  const firstBad = problems.find(([, errors]) => !isEmpty(errors));
  const lengthLabel = EMPLOYMENT_LENGTHS.find(([value]) => value === f.employmentYears)?.[1] ?? f.employmentYears;
  const dependentsLabel = DEPENDENTS.find(([value]) => value === f.dependents)?.[1] ?? f.dependents;

  return (
    <div className="page wizard wide">
      <Stepper steps={STEPS} current={3} />
      <PageTitle sub="Please verify your information before submitting.">Review your application</PageTitle>
      {firstBad && (
        <Alert tone="danger" title="Some answers need attention">
          <Button variant="secondary" to={firstBad[0]}>
            Fix them
          </Button>
        </Alert>
      )}
      <div className="review-grid">
        <ReviewCard title="Personal Information" to="/apply/personal">
          <Rows
            rows={[
              ["Full Name", p.fullName],
              ["Date of Birth", p.birthDate],
              ["CIN", p.cin],
              ["Phone", `${p.countryCode} ${p.phone}`],
              ["Email", p.email],
              ["Marital Status", f.maritalStatus],
              ["Dependents", dependentsLabel],
            ]}
          />
        </ReviewCard>
        <ReviewCard title="Loan Details" to="/apply/loan">
          <Rows
            rows={[
              ["Purpose", l.purpose],
              ["Amount", `${grouped(l.amount)} MAD`],
              ["Term", `${l.termMonths} months`],
              ["Estimated Monthly Payment", quote ? madExact(quote.monthly_payment_cents) : "..."],
              ["Estimated Interest Rate", rate(quote?.annual_rate_bp ?? config.indicative_rate_bp)],
            ]}
          />
        </ReviewCard>
        <ReviewCard title="Financial Information" to="/apply/financial">
          <Rows
            rows={[
              ["Employment Status", f.employmentStatus],
              ["Job Title", f.jobTitle],
              ["Employer", f.employerName],
              ["Monthly Income", `${money(f.monthlyIncome)} MAD`],
              ["Additional Income", `${money(f.additionalIncome || "0")} MAD`],
              ["Employment Length", lengthLabel],
            ]}
          />
        </ReviewCard>
        <div className="submit-col">
          <div className="info-box">
            <span className="info-i" aria-hidden="true">i</span>
            <div>
              <label className="check">
                <input type="checkbox" checked={agreed} onChange={(e) => setAgreed(e.target.checked)} />
                <span>
                  I confirm the information above is accurate and I agree to the{" "}
                  <button type="button" className="link-btn" onClick={() => setTerms(true)}>
                    Terms and Conditions
                  </button>
                  .
                </span>
              </label>
              <p className="field-hint">This demonstration does not perform a real credit check.</p>
            </div>
          </div>
          <Button size="lg" block disabled={!agreed || Boolean(firstBad)} onClick={() => navigate("/apply/processing")}>
            Submit Application
          </Button>
          <Button to="/apply/loan" variant="secondary" icon={<ArrowLeft size={18} />}>
            Back
          </Button>
        </div>
      </div>
      {terms && (
        <Modal title="Terms and Conditions" onClose={() => setTerms(false)} actions={<Button onClick={() => setTerms(false)}>Close</Button>}>
          <p>
            CrediFlow is a <strong>demonstration</strong>. Applications are scored and priced by a model
            trained on a public dataset; offers cannot be funded, signed agreements have no legal effect and
            no payment is ever collected.
          </p>
          <ul>
            <li>Decisions combine written affordability rules with a statistical risk model.</li>
            <li>Offers are valid for {config.offer_valid_days} days.</li>
            <li>Marital status and dependants are collected but not used in any decision.</li>
            <li>Your national ID is never stored: only its last three characters are kept as a reference.</li>
          </ul>
          <p className="muted">Offer terms shown are estimates until a decision is made ({longDate(new Date().toISOString())}).</p>
        </Modal>
      )}
    </div>
  );
}
