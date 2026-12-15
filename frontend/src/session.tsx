// App-wide state: who is signed in, the product configuration, and the in-progress
// application draft. Kept in one file because they are always used together.

import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useState,
  type ReactNode,
} from "react";
import { Navigate, useLocation } from "react-router-dom";
import { api, ApiError, type Application, type Config, type User } from "./api";
import { Spinner } from "./ui";
import type { FinancialDraft, LoanDraft, PersonalDraft } from "./validation";

// ---------------------------------------------------------------- config ----

const FALLBACK_CONFIG: Config = {
  currency: "MAD",
  min_amount: 10_000,
  max_amount: 500_000,
  terms: [12, 24, 36, 48, 60],
  purposes: ["Personal Loan", "Auto Loan", "Home Improvement"],
  employment_statuses: ["Salaried Employee", "Civil Servant", "Self-employed", "Retired"],
  marital_statuses: ["Single", "Married", "Divorced", "Widowed"],
  indicative_rate_bp: 1050,
  offer_valid_days: 30,
  max_payment_to_income: 0.4,
  support_email: "support@crediflow.example",
  disclaimer:
    "Demonstration only. CrediFlow is a simulation: no credit bureau is consulted, no identity is verified, and no money is lent or moved.",
};

const ConfigContext = createContext<Config>(FALLBACK_CONFIG);
export const useConfig = () => useContext(ConfigContext);

// ------------------------------------------------------------------ auth ----

interface AuthState {
  user: User | null;
  loading: boolean;
  login: (email: string, password: string) => Promise<void>;
  register: (email: string, password: string, fullName: string) => Promise<void>;
  logout: () => Promise<void>;
  refresh: () => Promise<void>;
}

const AuthContext = createContext<AuthState | null>(null);

export function useAuth(): AuthState {
  const value = useContext(AuthContext);
  if (!value) throw new Error("useAuth outside AuthProvider");
  return value;
}

// ----------------------------------------------------------------- draft ----

export interface Draft {
  requestId: string;
  personal: PersonalDraft;
  financial: FinancialDraft;
  loan: LoanDraft;
}

const newRequestId = (): string => `web-${crypto.randomUUID()}`;

export const emptyDraft = (user: User | null, config: Config): Draft => ({
  requestId: newRequestId(),
  personal: {
    fullName: user?.full_name ?? "",
    birthDate: user?.birth_date ?? "",
    cin: "",
    countryCode: "+212",
    phone: user?.phone?.startsWith("+212") ? user.phone.slice(4) : "",
    email: user?.email ?? "",
  },
  financial: {
    employmentStatus: "",
    jobTitle: "",
    monthlyIncome: "",
    additionalIncome: "0",
    employerName: "",
    employmentYears: "",
    maritalStatus: "",
    dependents: "",
  },
  loan: { purpose: config.purposes[0] ?? "Personal Loan", amount: 100_000, termMonths: 36 },
});

/** Rebuild a draft from a past application, e.g. to retry with a lower amount. */
export function draftFromApplication(
  application: Application,
  amount: number,
  config: Config,
  user: User | null,
  cin = "",
): Draft {
  const base = emptyDraft(user, config);
  const a = application.applicant;
  if (!a) return base;
  const national = a.phone.startsWith("+212") ? a.phone.slice(4) : a.phone;
  return {
    requestId: newRequestId(),
    personal: {
      fullName: a.full_name,
      birthDate: a.birth_date,
      cin, // the full ID is never stored server-side; only what was typed in this tab
      countryCode: a.phone.startsWith("+212") ? "+212" : base.personal.countryCode,
      phone: national,
      email: a.email,
    },
    financial: {
      employmentStatus: a.employment_status,
      jobTitle: a.job_title,
      monthlyIncome: String(a.monthly_income),
      additionalIncome: String(a.additional_income),
      employerName: a.employer_name,
      employmentYears: String(a.employment_years),
      maritalStatus: a.marital_status,
      dependents: String(a.dependents),
    },
    loan: { purpose: application.purpose, amount, termMonths: application.term_months },
  };
}

interface DraftState {
  draft: Draft;
  setPersonal: (value: PersonalDraft) => void;
  setFinancial: (value: FinancialDraft) => void;
  setLoan: (value: LoanDraft) => void;
  replace: (value: Draft) => void;
  reset: () => void;
}

const DraftContext = createContext<DraftState | null>(null);

export function useDraft(): DraftState {
  const value = useContext(DraftContext);
  if (!value) throw new Error("useDraft outside DraftProvider");
  return value;
}

const draftKey = (userId: string) => `crediflow.draft.v1.${userId}`;

function loadDraft(user: User, config: Config): Draft {
  try {
    const raw = sessionStorage.getItem(draftKey(user.id));
    if (raw) return JSON.parse(raw) as Draft;
  } catch {
    /* private mode or corrupt value: start fresh */
  }
  return emptyDraft(user, config);
}

function DraftProvider({ children }: { children: ReactNode }) {
  const { user } = useAuth();
  const config = useConfig();
  const [draft, setDraft] = useState<Draft>(() => emptyDraft(null, config));
  const [owner, setOwner] = useState<string | null>(null);

  // (re)load when the signed-in user changes; the draft lives in sessionStorage, so it
  // survives a refresh but not a closed tab (it contains the national ID)
  useEffect(() => {
    if (user && owner !== user.id) {
      setDraft(loadDraft(user, config));
      setOwner(user.id);
    }
    if (!user && owner !== null) {
      setDraft(emptyDraft(null, config));
      setOwner(null);
    }
  }, [user, owner, config]);

  useEffect(() => {
    if (!user || owner !== user.id) return;
    try {
      sessionStorage.setItem(draftKey(user.id), JSON.stringify(draft));
    } catch {
      /* storage unavailable: the draft just won't survive a refresh */
    }
  }, [draft, user, owner]);

  const value = useMemo<DraftState>(
    () => ({
      draft,
      setPersonal: (personal) => setDraft((d) => ({ ...d, personal })),
      setFinancial: (financial) => setDraft((d) => ({ ...d, financial })),
      setLoan: (loan) => setDraft((d) => ({ ...d, loan })),
      replace: setDraft,
      reset: () => {
        if (user) sessionStorage.removeItem(draftKey(user.id));
        setDraft(emptyDraft(user, config));
      },
    }),
    [draft, user, config],
  );
  return <DraftContext.Provider value={value}>{children}</DraftContext.Provider>;
}

// -------------------------------------------------------------- provider ----

export function SessionProvider({ children }: { children: ReactNode }) {
  const [config, setConfig] = useState<Config>(FALLBACK_CONFIG);
  const [user, setUser] = useState<User | null>(null);
  const [loading, setLoading] = useState(true);

  const refresh = useCallback(async () => {
    try {
      setUser(await api.me());
    } catch (error) {
      if (!(error instanceof ApiError) || error.status !== 401) console.warn("session check failed", error);
      setUser(null);
    }
  }, []);

  useEffect(() => {
    api.config().then(setConfig).catch(() => undefined); // fall back to built-in defaults
    refresh().finally(() => setLoading(false));
  }, [refresh]);

  const auth = useMemo<AuthState>(
    () => ({
      user,
      loading,
      refresh,
      login: async (email, password) => setUser(await api.login(email, password)),
      register: async (email, password, fullName) => setUser(await api.register(email, password, fullName)),
      logout: async () => {
        await api.logout().catch(() => undefined);
        setUser(null);
      },
    }),
    [user, loading, refresh],
  );

  return (
    <ConfigContext.Provider value={config}>
      <AuthContext.Provider value={auth}>
        <DraftProvider>{children}</DraftProvider>
      </AuthContext.Provider>
    </ConfigContext.Provider>
  );
}

/** Redirects to sign-in, remembering where the visitor was headed. */
export function RequireAuth({ children }: { children: ReactNode }) {
  const { user, loading } = useAuth();
  const location = useLocation();
  if (loading) return <Spinner label="Checking your session" />;
  if (!user) return <Navigate to={`/signin?next=${encodeURIComponent(location.pathname + location.search)}`} replace />;
  return <>{children}</>;
}
