// Typed client for the CrediFlow API (/v1). Same-origin, cookie session, JSON only.

export interface Config {
  currency: string;
  min_amount: number;
  max_amount: number;
  terms: number[];
  purposes: string[];
  employment_statuses: string[];
  marital_statuses: string[];
  indicative_rate_bp: number;
  offer_valid_days: number;
  max_payment_to_income: number;
  support_email: string;
  disclaimer: string;
}

export interface User {
  id: string;
  email: string;
  full_name: string;
  phone: string | null;
  birth_date: string | null;
  cin_hint: string | null;
}

export interface Reason {
  code: string;
  title: string;
  advice: string;
}

export interface Applicant {
  full_name: string;
  birth_date: string;
  phone: string;
  email: string;
  cin_hint: string;
  marital_status: string;
  dependents: number;
  employment_status: string;
  job_title: string;
  employer_name: string;
  employment_years: number;
  monthly_income: number;
  additional_income: number;
}

export type ApplicationStatus = "approved" | "declined" | "in_review" | "accepted" | "expired";

export interface Application {
  id: string;
  reference: string;
  created_at: string;
  status: ApplicationStatus;
  purpose: string;
  amount_cents: number;
  term_months: number;
  rate_bp: number | null;
  monthly_payment_cents: number | null;
  total_repayable_cents: number | null;
  reasons: Reason[];
  next_steps: string[];
  max_affordable_amount: number | null;
  decided_at: string | null;
  offer_expires_at: string | null;
  loan_id: string | null;
  applicant: Applicant | null;
  disclaimer: string;
}

export interface Installment {
  number: number;
  due_date: string;
  amount_cents: number;
  principal_cents: number;
  interest_cents: number;
  balance_after_cents: number;
  paid_at: string | null;
  status: "paid" | "overdue" | "upcoming";
  payable: boolean;
}

export interface Loan {
  id: string;
  application_id: string;
  purpose: string;
  status: "active" | "closed";
  principal_cents: number;
  term_months: number;
  rate_bp: number;
  monthly_payment_cents: number;
  payment_day: number;
  start_date: string;
  signed_at: string;
  repaid_cents: number;
  repaid_installments: number;
  remaining_cents: number;
  remaining_installments: number;
  next_due_date: string | null;
  next_installment_number: number | null;
  installments: Installment[];
  disclaimer: string;
}

export interface Quote {
  amount: number;
  term_months: number;
  annual_rate_bp: number;
  monthly_payment_cents: number;
  total_repayable_cents: number;
  total_interest_cents: number;
  note: string;
}

export interface Notification {
  id: string;
  kind: "decision" | "payment_due" | "payment_overdue" | "review";
  title: string;
  body: string;
  at: string;
  link: string;
}

export interface ApplicationPayload {
  client_request_id: string;
  personal: {
    full_name: string;
    birth_date: string;
    cin: string;
    phone: string;
    email: string;
  };
  financial: {
    marital_status: string;
    dependents: number;
    employment_status: string;
    job_title: string;
    employer_name: string;
    employment_years: number;
    monthly_income: number;
    additional_income: number;
  };
  loan: { purpose: string; amount: number; term_months: number };
}

export class ApiError extends Error {
  constructor(
    public status: number,
    message: string,
    /** server-side field errors keyed like "personal.cin" */
    public fields: Record<string, string> = {},
  ) {
    super(message);
  }
}

const base = (): string => new URL("v1", document.baseURI).toString().replace(/\/$/, "");

function toApiError(status: number, data: unknown): ApiError {
  const detail = (data as { detail?: unknown } | null)?.detail;
  if (Array.isArray(detail)) {
    const fields: Record<string, string> = {};
    for (const item of detail as { loc: (string | number)[]; msg: string }[]) {
      const key = item.loc.slice(1).join(".");
      fields[key || "form"] = item.msg.replace(/^Value error, /, "");
    }
    return new ApiError(status, "Please check the highlighted fields.", fields);
  }
  if (typeof detail === "string") return new ApiError(status, detail);
  return new ApiError(status, "Something went wrong. Please try again.");
}

async function request<T>(method: string, path: string, body?: unknown): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${base()}${path}`, {
      method,
      credentials: "same-origin",
      headers: { "Content-Type": "application/json", "X-CrediFlow-Client": "web" },
      body: body === undefined ? undefined : JSON.stringify(body),
    });
  } catch {
    throw new ApiError(0, "We cannot reach the server. Check your connection and try again.");
  }
  if (response.status === 204) return undefined as T;
  const data: unknown = await response.json().catch(() => null);
  if (!response.ok) throw toApiError(response.status, data);
  return data as T;
}

export const api = {
  config: () => request<Config>("GET", "/config"),
  quote: (amount: number, termMonths: number) =>
    request<Quote>("GET", `/quote?amount=${amount}&term_months=${termMonths}`),
  me: () => request<User>("GET", "/me"),
  register: (email: string, password: string, fullName: string) =>
    request<User>("POST", "/auth/register", { email, password, full_name: fullName }),
  login: (email: string, password: string) =>
    request<User>("POST", "/auth/login", { email, password }),
  logout: () => request<void>("POST", "/auth/logout"),
  applications: () => request<Application[]>("GET", "/applications"),
  application: (id: string) => request<Application>("GET", `/applications/${id}`),
  apply: (payload: ApplicationPayload) => request<Application>("POST", "/applications", payload),
  accept: (id: string, signatureName: string, paymentDay: number) =>
    request<Loan>("POST", `/applications/${id}/accept`, {
      signature_name: signatureName,
      agree: true,
      payment_day: paymentDay,
    }),
  loans: () => request<Loan[]>("GET", "/loans"),
  loan: (id: string) => request<Loan>("GET", `/loans/${id}`),
  pay: (id: string, installmentNumber: number) =>
    request<Loan>("POST", `/loans/${id}/payments`, { installment_number: installmentNumber }),
  paymentDay: (id: string, day: number) =>
    request<Loan>("POST", `/loans/${id}/payment-day`, { day }),
  notifications: () => request<Notification[]>("GET", "/notifications"),
};
